"""End-to-end tests for per-user AI quota enforcement across all AI entry points and QA warning footers."""

import os
from types import SimpleNamespace
from pathlib import Path
from datetime import datetime, timedelta
from unittest.mock import AsyncMock

import pytest
from sqlalchemy import select
from nextcord.components import Container

from discordbot.typings.llm import LLMConfig
from discordbot.utils.ai_ban import (
    AccessDenialRow,
    UserRestrictionRow,
    _button_spam_tracker,
    record_user_restriction,
)
from discordbot.typings.colors import DISCORD_RED
from discordbot.utils.ai_quota import UserQuotaWindowRow, ensure_anchored_window_started
from discordbot.utils.timezone import TAIWAN_TIMEZONE, database_now
from discordbot.cogs.memory.cog import MemoryCogs
from discordbot.cogs.memory.views import MemoryClearConfirmView
from discordbot.cogs.research.cog import ResearchCogs
from discordbot.utils.model_pricing import ModelPriceEntry, _LoadedTable
from discordbot.utils.sqlite_config import open_reply_session
from discordbot.cogs.gen_reply.v2_ui import SYSTEM_WARN_COLOR
from discordbot.utils.discord_embeds import DISCORD_MESSAGE_LIMIT
from discordbot.utils.llm_transcript import USAGE_FOOTER_RE
from discordbot.cogs.gen_reply.context import ReplyContext
from discordbot.cogs.gen_reply.prompts import REPLY_PROMPT
from discordbot.cogs.gen_reply.surface import TurnSurface
from discordbot.cogs.gen_reply.scheduler import TaskScheduler
from discordbot.cogs.gen_reply.streaming import ResponseStreamer
from discordbot.utils.discord_components import extract_component_text
from discordbot.cogs.gen_reply.feedback_store import ReplyTurnRow
from discordbot.cogs.gen_reply.schedule_store import list_user_schedules, apply_schedule_batch
from discordbot.cogs.gen_reply.research_bridge import maybe_launch_research

from tests.helpers.memory import make_memory_cog
from tests.helpers.casting import as_bot, as_message, as_interaction
from tests.helpers.reply_fakes import (
    FakeAuthor,
    FakeMessage,
    _cog,
    _answer,
    _recorded,
    _text_event,
    _config_stub,
    _completed_event,
)
from tests.helpers.discord_mocks import (
    FakeUser,
    FakeInteraction,
    FakeDiscordMessage,
    stub_bot,
    text_channel_granting,
)


def _write_quota_toml(path: Path, body: str) -> None:
    """Writes `body` to `path` and bumps `st_mtime_ns` so hot-reload always detects the edit."""
    prev_mtime = path.stat().st_mtime_ns if path.exists() else 0
    path.write_text(data=body, encoding="utf-8")
    st = path.stat()
    if st.st_mtime_ns <= prev_mtime:
        os.utime(path=path, ns=(st.st_atime_ns, prev_mtime + 1_000_000))


async def _seed_spend(
    user_id: int, cost_usd: float, created_at: datetime, reply_id: int = 9001
) -> None:
    """Seeds one `reply_turn` row with `cost_usd` for `user_id`."""
    async with open_reply_session() as session, session.begin():
        session.add(
            instance=ReplyTurnRow(
                reply_message_id=reply_id,
                source_message_id=reply_id + 1000,
                guild_id=100,
                channel_id=200,
                author_id=user_id,
                surface="gateway",
                route="QA",
                model="gemini-4-neon",
                effort="low",
                backend="responses",
                question="q",
                answer="a",
                cost_usd=cost_usd,
                created_at=created_at,
            )
        )


async def _enable_exceeded_rolling_quota(
    bot_config_isolated: Path, user_id: int, now: datetime | None = None
) -> None:
    """Configures a hot-reloaded rolling quota and seeds spend above limit for `user_id`."""
    _write_quota_toml(
        path=bot_config_isolated,
        body=(
            "[global.reply.quota]\n"
            "enabled = true\n"
            "window_hours = 20.0\n"
            'window_mode = "rolling"\n'
            "max_cost_usd = 5.0\n"
        ),
    )
    ts = now if now is not None else database_now()
    await _seed_spend(user_id=user_id, cost_usd=6.0, created_at=ts - timedelta(minutes=10))


@pytest.mark.usefixtures("no_memory_review")
async def test_gateway_blocks_quota_throttles_flood_and_respects_ban_precedence(
    bot_config_isolated: Path,
) -> None:
    """Gateway checks ban before quota, throttles public quota notices, and never adds strikes."""
    user_id = 7001
    await _enable_exceeded_rolling_quota(bot_config_isolated=bot_config_isolated, user_id=user_id)
    cog = _cog()
    first_msg = FakeMessage(content="<@999> hello", author=FakeAuthor(user_id=user_id))
    first_msg.channel.id = 501
    await cog.on_message(message=as_message(fake=first_msg))
    assert len(first_msg.replies) == 1
    assert first_msg.replies[0].content is None
    assert first_msg.replies[0].flags is not None
    assert first_msg.replies[0].flags.is_components_v2
    assert isinstance(first_msg.replies[0].components[0], Container)
    assert first_msg.replies[0].components[0].accent_color is not None
    assert first_msg.replies[0].components[0].accent_color == SYSTEM_WARN_COLOR
    first_content = extract_component_text(components=first_msg.replies[0].components)
    assert "額度用完了" in first_content
    assert "5.0" not in first_content
    assert "6.0" not in first_content
    assert _recorded(cog).responses.create_inputs == []

    # Second message in same (channel, user) within anti-flood window suppresses public notice.
    second_msg = FakeMessage(content="<@999> hello again", author=FakeAuthor(user_id=user_id))
    second_msg.channel.id = 501
    await cog.on_message(message=as_message(fake=second_msg))
    assert second_msg.replies == []
    assert _recorded(cog).responses.create_inputs == []

    # No cooldown/ban rows were created by quota denials; two access_denial rows were recorded.
    async with open_reply_session() as session:
        restrictions = (
            (await session.execute(statement=select(UserRestrictionRow))).scalars().all()
        )
        denials = (
            (
                await session.execute(
                    statement=select(AccessDenialRow).order_by(AccessDenialRow.id.asc())
                )
            )
            .scalars()
            .all()
        )
    assert restrictions == []
    assert [(d.restriction, d.surface, d.notice_sent) for d in denials] == [
        ("quota", "gateway", "public"),
        ("quota", "gateway", "suppressed"),
    ]

    # Ban takes precedence over quota.
    await record_user_restriction(
        target_user_id=user_id, kind="ban", source="operator", reason="test ban"
    )
    banned_msg = FakeMessage(content="<@999> hi", author=FakeAuthor(user_id=user_id))
    banned_msg.channel.id = 502
    await cog.on_message(message=as_message(fake=banned_msg))
    assert len(banned_msg.replies) == 1
    assert banned_msg.replies[0].content is None
    assert isinstance(banned_msg.replies[0].components[0], Container)
    assert banned_msg.replies[0].components[0].accent_color is not None
    assert banned_msg.replies[0].components[0].accent_color == DISCORD_RED
    assert "test ban" in extract_component_text(components=banned_msg.replies[0].components)
    async with open_reply_session() as session:
        last_denial = (
            (
                await session.execute(
                    statement=select(AccessDenialRow).order_by(AccessDenialRow.id.desc())
                )
            )
            .scalars()
            .first()
        )
    assert last_denial is not None
    assert last_denial.restriction == "ban"


@pytest.mark.usefixtures("no_memory_review")
async def test_gateway_non_blocked_turn_starts_anchored_window(bot_config_isolated: Path) -> None:
    """A non-blocked AI turn under anchored quota records the user's window anchor."""
    user_id = 7002
    _write_quota_toml(
        path=bot_config_isolated,
        body=(
            "[global.reply.quota]\n"
            "enabled = true\n"
            "window_hours = 20.0\n"
            'window_mode = "anchored"\n'
            "max_cost_usd = 10.0\n"
        ),
    )
    cog = _cog()
    _recorded(cog).responses.stream_queue = [
        [_text_event(delta="ok"), _completed_event(input_tokens=10, output_tokens=5)]
    ]
    msg = FakeMessage(content="<@999> ping", author=FakeAuthor(user_id=user_id))
    await cog.on_message(message=as_message(fake=msg))

    async with open_reply_session() as session:
        anchor = await session.get(UserQuotaWindowRow, user_id)
    assert anchor is not None


async def test_regen_button_blocks_quota_ephemerally_without_button_spam_strike(
    bot_config_isolated: Path,
) -> None:
    """Quota-exceeded regen click returns ephemeral notice and never increments button-spam tracker."""
    user_id = 7003
    await _enable_exceeded_rolling_quota(bot_config_isolated=bot_config_isolated, user_id=user_id)
    cog = _cog()
    interaction = FakeInteraction(
        user=FakeUser(user_id=user_id),
        message=FakeDiscordMessage(message_id=888),
        channel_id=601,
        guild_id=100,
    )
    await cog.regenerator.handle(interaction=as_interaction(fake=interaction))

    assert interaction.followup.sent
    sent_payload = interaction.followup.sent[-1]
    assert sent_payload["ephemeral"] is True
    assert sent_payload["flags"] is not None
    assert sent_payload["flags"].is_components_v2
    sent_components = sent_payload["components"]
    assert sent_components is not None
    assert "額度用完了" in extract_component_text(components=sent_components)
    assert len(_button_spam_tracker._press_times) == 0
    async with open_reply_session() as session:
        denials = (await session.execute(statement=select(AccessDenialRow))).scalars().all()
    assert len(denials) == 1
    assert denials[0].restriction == "quota"
    assert denials[0].surface == "regen_button"
    assert denials[0].notice_sent == "ephemeral"


async def test_scheduler_skips_recurring_and_stops_oneshot_on_quota_exceeded(
    bot_config_isolated: Path,
) -> None:
    """Scheduled turns skip cleanly on quota exceeded without running AI and record `access_denial`."""
    base = datetime(2026, 12, 20, 8, 0, tzinfo=TAIWAN_TIMEZONE)
    due = datetime(2026, 12, 20, 9, 0, tzinfo=TAIWAN_TIMEZONE)
    _write_quota_toml(
        path=bot_config_isolated,
        body=(
            "[global.reply.quota]\n"
            "enabled = true\n"
            "window_hours = 20.0\n"
            'window_mode = "rolling"\n'
            "max_cost_usd = 5.0\n"
        ),
    )
    await _seed_spend(
        user_id=7004, cost_usd=7.0, created_at=due - timedelta(hours=1), reply_id=9101
    )
    await _seed_spend(
        user_id=7005, cost_usd=7.0, created_at=due - timedelta(hours=1), reply_id=9102
    )

    daily = '{"kind":"calendar","cadence":"daily","time_of_day":"09:00","prompt":"daily check"}'
    once = '{"kind":"once","run_at":"2026-12-20T09:00","prompt":"one shot"}'
    await apply_schedule_batch(
        user_id=7004, guild_id=10, channel_id=20, source_message_id=1, set_raws=[daily], now=base
    )
    await apply_schedule_batch(
        user_id=7005, guild_id=10, channel_id=20, source_message_id=2, set_raws=[once], now=base
    )

    fired: list[int] = []

    async def _capture(surface: TurnSurface, content: str, task_id: int) -> None:
        del surface, content
        fired.append(task_id)

    scheduler = TaskScheduler(
        bot=as_bot(fake=SimpleNamespace(get_cog=lambda name: None)),
        config=_config_stub(),
        run_scheduled_turn=_capture,
    )
    await scheduler.poll_once(now=due, await_tasks=True)
    assert fired == []

    # Recurring task stays active and advances to tomorrow; one-shot stops cleanly.
    recurring = await list_user_schedules(user_id=7004, statuses=("active",))
    assert len(recurring) == 1
    assert recurring[0].next_run_at == datetime(2026, 12, 21, 9, 0, tzinfo=TAIWAN_TIMEZONE)
    assert len(await list_user_schedules(user_id=7005, statuses=("stopped",))) == 1

    async with open_reply_session() as session:
        denials = (
            (
                await session.execute(
                    statement=select(AccessDenialRow).order_by(AccessDenialRow.user_id.asc())
                )
            )
            .scalars()
            .all()
        )
    assert [(d.user_id, d.restriction, d.surface, d.notice_sent) for d in denials] == [
        (7004, "quota", "scheduled", "suppressed"),
        (7005, "quota", "scheduled", "suppressed"),
    ]


async def test_deep_research_slash_and_inline_bridge_enforce_quota(
    bot_config_isolated: Path,
) -> None:
    """`/deep_research` returns ephemeral quota notice and inline `<deep-research>` skips cleanly."""
    user_id = 7006
    await _enable_exceeded_rolling_quota(bot_config_isolated=bot_config_isolated, user_id=user_id)

    # 1. `/deep_research` slash command.
    bot = stub_bot()
    research_cog = ResearchCogs(bot=bot)
    research_cog.config = LLMConfig.model_construct(gemini_api_key="test")
    channel = text_channel_granting()
    interaction = FakeInteraction(user=FakeUser(user_id=user_id), channel=channel)
    await ResearchCogs.deep_research.callback(
        research_cog, as_interaction(fake=interaction), topic="quantum computing"
    )
    assert len(interaction.response.sent) == 1
    assert interaction.response.sent[0]["ephemeral"] is True
    assert "額度用完了" in str(interaction.response.sent[0]["content"])

    # 2. Inline `<deep-research>` bridge.
    launch_spy = AsyncMock()
    bridge_bot = SimpleNamespace(get_cog=lambda name: SimpleNamespace(launch=launch_spy))
    msg = FakeMessage(content="<@999> research this", author=FakeAuthor(user_id=user_id))
    await maybe_launch_research(
        bot=as_bot(fake=bridge_bot), message=as_message(fake=msg), anchor=None, brief="deep topic"
    )
    launch_spy.assert_not_awaited()

    async with open_reply_session() as session:
        denials = (
            (
                await session.execute(
                    statement=select(AccessDenialRow).order_by(AccessDenialRow.id.asc())
                )
            )
            .scalars()
            .all()
        )
    assert [(d.restriction, d.surface, d.notice_sent) for d in denials] == [
        ("quota", "deep_research", "ephemeral"),
        ("quota", "deep_research", "suppressed"),
    ]


@pytest.mark.usefixtures("memory_isolated_dir")
async def test_memory_ai_commands_block_quota_while_show_and_clear_stay_allowed(
    bot_config_isolated: Path,
) -> None:
    """`catchup` and `regenerate` enforce quota ephemerally; `show` and `clear` stay allowed."""
    user_id = 7007
    await _enable_exceeded_rolling_quota(bot_config_isolated=bot_config_isolated, user_id=user_id)
    cog = make_memory_cog()

    catchup_ix = FakeInteraction(user=FakeUser(user_id=user_id))
    await MemoryCogs.memory_server_catchup.callback(cog, as_interaction(fake=catchup_ix))
    assert catchup_ix.response.sent[-1]["ephemeral"] is True
    assert "額度用完了" in str(catchup_ix.response.sent[-1]["content"])

    regen_ix = FakeInteraction(user=FakeUser(user_id=user_id))
    await MemoryCogs.memory_regenerate.callback(cog, as_interaction(fake=regen_ix))
    assert regen_ix.response.sent[-1]["ephemeral"] is True
    assert "額度用完了" in str(regen_ix.response.sent[-1]["content"])

    # Read-only `show` and `clear` remain allowed.
    show_ix = FakeInteraction(user=FakeUser(user_id=user_id))
    await MemoryCogs.memory_show.callback(cog, as_interaction(fake=show_ix))
    show_sent = show_ix.response.sent[-1]
    assert show_sent["flags"] is not None
    assert show_sent["flags"].is_components_v2 is True
    assert show_sent["components"] is not None
    assert isinstance(show_sent["components"][0], Container)

    clear_ix = FakeInteraction(user=FakeUser(user_id=user_id))
    await MemoryCogs.memory_clear.callback(cog, as_interaction(fake=clear_ix))
    clear_sent = clear_ix.response.sent[-1]
    assert clear_sent["flags"] is not None
    assert clear_sent["flags"].is_components_v2 is True
    assert isinstance(clear_sent["view"], MemoryClearConfirmView)

    async with open_reply_session() as session:
        denials = (
            (
                await session.execute(
                    statement=select(AccessDenialRow).order_by(AccessDenialRow.id.asc())
                )
            )
            .scalars()
            .all()
        )
    assert [(d.restriction, d.surface, d.notice_sent) for d in denials] == [
        ("quota", "memory_catchup", "ephemeral"),
        ("quota", "memory_regenerate", "ephemeral"),
    ]


@pytest.mark.usefixtures("no_memory_review")
async def test_qa_reply_appends_near_limit_and_full_quota_warning_footer(
    bot_config_isolated: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """QA turns append a near-limit footer at >= warning_threshold and USAGE_FOOTER_RE strips it."""
    user_id = 7008
    now = database_now()
    _write_quota_toml(
        path=bot_config_isolated,
        body=(
            "[global.reply.quota]\n"
            "enabled = true\n"
            "window_hours = 20.0\n"
            'window_mode = "anchored"\n'
            "max_cost_usd = 10.0\n"
            "warning_threshold = 0.8\n"
        ),
    )
    await ensure_anchored_window_started(user_id=user_id, now=now - timedelta(hours=1))
    # Seed $7.50 prior spend; price table gives this turn $1.00 -> $8.50 total (85%).
    await _seed_spend(
        user_id=user_id, cost_usd=7.5, created_at=now - timedelta(minutes=30), reply_id=9201
    )
    monkeypatch.setattr(
        "discordbot.utils.model_pricing._LOADED_TABLE",
        _LoadedTable(
            prices={
                "test-llm-model": ModelPriceEntry(
                    input_cost_per_token=0.001, output_cost_per_token=0.0
                )
            },
            served_at=0.0,
        ),
    )

    cog = _cog()
    _recorded(cog).responses.stream_queue = [
        [_text_event(delta="Hello quota"), _completed_event(input_tokens=1000, output_tokens=10)]
    ]
    msg = FakeMessage(content="<@999> hi", author=FakeAuthor(user_id=user_id))
    await _answer(cog=cog, message=as_message(fake=msg)).stream_answer(
        system_prompt=REPLY_PROMPT, context=ReplyContext(), allow_research=False
    )

    assert len(msg.replies) == 1
    rendered = msg.replies[0].content
    assert rendered is not None
    assert "-# 本輪 AI 額度已用 85% (可用 /usage 查看重置時間)" in rendered
    assert "10.0" not in rendered
    assert USAGE_FOOTER_RE.sub("", rendered) == "Hello quota"

    # Next turn pushes spend to $10.50 (105% >= 100%) -> full-quota footer with remaining time.
    await _seed_spend(
        user_id=user_id, cost_usd=1.0, created_at=now - timedelta(minutes=5), reply_id=9202
    )
    _recorded(cog).responses.stream_queue = [
        [_text_event(delta="Last reply"), _completed_event(input_tokens=1000, output_tokens=10)]
    ]
    msg2 = FakeMessage(content="<@999> hi 2", author=FakeAuthor(user_id=user_id))
    await _answer(cog=cog, message=as_message(fake=msg2)).stream_answer(
        system_prompt=REPLY_PROMPT, context=ReplyContext(), allow_research=False
    )
    rendered2 = msg2.replies[0].content
    assert rendered2 is not None
    assert "-# 本輪 AI 額度已用滿 (距離重置還剩" in rendered2
    assert "可用 /usage 查看)" in rendered2
    assert USAGE_FOOTER_RE.sub("", rendered2) == "Last reply"


async def test_streamer_set_quota_note_respects_2000_char_limit_and_handles_chunked_replies() -> (
    None
):
    """`set_quota_note` skips when exceeding 2000 chars and edits `last_reply` on chunked replies."""
    cog = _cog()
    # 1. Single reply right at 2000 chars: adding quota warning would exceed limit, so no edit happens.
    msg_full = FakeMessage(content="<@999> long", author=FakeAuthor(user_id=7009))
    surface_full = TurnSurface.for_message(message=as_message(fake=msg_full))
    streamer_full = ResponseStreamer(
        message=as_message(fake=msg_full), surface=surface_full, media_delivery=cog.media_delivery
    )
    usage_footer = "\n\n-# gemini-4-neon · ⬆ 10 ⬇ 5"
    body_len = DISCORD_MESSAGE_LIMIT - len(usage_footer)
    streamer_full.stored_content = "x" * body_len
    streamer_full.model_name = "gemini-4-neon"
    streamer_full.input_tokens = 10
    streamer_full.output_tokens = 5
    await streamer_full.finalize_reply()
    assert streamer_full.reply is not None
    before_content = msg_full.replies[0].content
    await streamer_full.set_quota_note(line="-# 本輪 AI 額度已用 90% (可用 /usage 查看重置時間)")
    assert msg_full.replies[0].content == before_content

    # 2. Long reply (> 2,000 chars, <= 3,750 chars): single V2 card carries quota warning on edit.
    msg_v2 = FakeMessage(content="<@999> long v2", author=FakeAuthor(user_id=7010))
    surface_v2 = TurnSurface.for_message(message=as_message(fake=msg_v2))
    streamer_v2 = ResponseStreamer(
        message=as_message(fake=msg_v2), surface=surface_v2, media_delivery=cog.media_delivery
    )
    streamer_v2.stored_content = "a" * 2100
    streamer_v2.model_name = "gemini-4-neon"
    streamer_v2.input_tokens = 10
    streamer_v2.output_tokens = 5
    await streamer_v2.finalize_reply()
    assert len(streamer_v2.reply_messages) == 1
    assert streamer_v2.last_reply is streamer_v2.reply
    warning = "-# 本輪 AI 額度已用 88% (可用 /usage 查看重置時間)"
    await streamer_v2.set_quota_note(line=warning)
    assert msg_v2.replies[-1].flags is not None
    assert msg_v2.replies[-1].flags.is_components_v2
    assert warning in extract_component_text(components=msg_v2.replies[-1].components)
    assert warning not in streamer_v2.final_answer_text()

    # 3. Multi-card V2 reply (> 4,000 chars): `set_quota_note` edits `last_reply` (the tail card).
    msg_chunked = FakeMessage(content="<@999> very long", author=FakeAuthor(user_id=7011))
    surface_chunked = TurnSurface.for_message(message=as_message(fake=msg_chunked))
    streamer_chunked = ResponseStreamer(
        message=as_message(fake=msg_chunked),
        surface=surface_chunked,
        media_delivery=cog.media_delivery,
    )
    streamer_chunked.stored_content = "b" * 4300
    streamer_chunked.model_name = "gemini-4-neon"
    streamer_chunked.input_tokens = 10
    streamer_chunked.output_tokens = 5
    await streamer_chunked.finalize_reply()
    assert len(streamer_chunked.reply_messages) >= 2
    assert streamer_chunked.last_reply is not streamer_chunked.reply
    await streamer_chunked.set_quota_note(line=warning)
    tail_reply = msg_chunked.replies[-1].replies[-1]
    assert warning in extract_component_text(components=tail_reply.components)
    assert warning not in extract_component_text(components=msg_chunked.replies[-1].components)
    assert warning not in streamer_chunked.final_answer_text()
