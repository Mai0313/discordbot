"""Tests for the reply cog's listeners, restriction gates, and failure recording."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any, Literal, cast
import asyncio
from datetime import UTC, datetime, timedelta
import itertools
import contextlib

import httpx2
from openai import APIError
import pytest
from sqlalchemy import select
from nextcord.components import Container

from discordbot.typings.llm import LLMConfig
from discordbot.utils.ai_ban import AccessDenialRow, record_user_restriction
from discordbot.cogs.gen_reply import cog as gen_reply_cog
from discordbot.typings.colors import DISCORD_RED
from discordbot.typings.config import CooldownConfig
from discordbot.typings.models import SlowModelSettings, RouteClassification, RuntimeModelCatalog
from discordbot.cogs.gen_reply.cog import ReplyGeneratorCogs
from discordbot.utils.sqlite_config import open_reply_session
from discordbot.cogs.gen_reply.v2_ui import SYSTEM_WARN_COLOR
from discordbot.utils.discord_embeds import DISCORD_MESSAGE_LIMIT, utf16_length
from discordbot.cogs.gen_reply.answer import RegenOptions
from discordbot.cogs.gen_reply.context import ReplyContext, ReplyContextBuilder
from discordbot.cogs.gen_reply.routing import RouteClassifier
from discordbot.cogs.gen_reply.surface import TurnSurface
from discordbot.cogs.gen_reply.pipeline import ReplyPipeline
from discordbot.typings.context_budgets import MAX_CURRENT_TURN_TEXT_FILE_BYTES
from discordbot.cogs.gen_reply.streaming import AnswerStreamError
from discordbot.utils.discord_components import extract_component_text
from discordbot.cogs.gen_reply.turn_state import (
    dispatched_model,
    turn_diagnostics,
    current_answer_streamer,
)
from discordbot.cogs.gen_reply.status_marks import IMAGE_EMOJI
from discordbot.cogs.gen_reply.feedback_store import ReplyFailureRow, InterruptedTurnRow

from tests.helpers.casting import (
    as_bot,
    as_message,
    make_forbidden,
    make_not_found,
    make_invalid_form_body,
    make_payload_too_large,
)
from tests.helpers.reply_fakes import (
    FakeAuthor,
    FakeMessage,
    FakeSnapshot,
    FakeReference,
    FakeAttachment,
    _cog,
    _route,
    _recorded,
    _build_stub,
    _media_routes,
    _classify_stub,
    _recorded_video,
    _ready_context_task,
)
from tests.helpers.discord_mocks import FakeUser, stub_bot
from tests.helpers.logfire_capture import capture_logs, capture_levels

BOT_USER_ID = 999


async def test_gen_reply_routes_and_handlers_without_api() -> None:
    """Verifies route, video, and image handlers using fake APIs."""
    cog = _cog()
    message = FakeMessage(content="make a summary", author=FakeAuthor(user_id=1))
    _recorded(cog).responses.output_parsed = RouteClassification(decision="IMAGE")
    assert (await _route(cog=cog, message=message)).decision == "IMAGE"
    assert _recorded(cog).responses.parse_models[0] == cog.toolkit.runtime_models.triage_model.name

    await _media_routes(cog=cog, message=as_message(fake=message)).handle_video(
        user_prompt="video", context_task=_ready_context_task()
    )
    assert len(message.replies) == 1
    # Text-to-video: the fake director returns no draft, so `refine` falls back to the raw
    # request, which reaches omni as the interaction input text.
    create_input = _recorded_video(cog).create_inputs[0]
    assert [part["text"] for part in create_input if part["type"] == "text"] == ["video"]

    await _media_routes(cog=cog, message=as_message(fake=message)).handle_image(
        user_prompt="image", context_task=_ready_context_task()
    )
    assert _recorded(cog).images.generate_calls
    # The director returns no draft here either, so images.generate gets the raw request.
    assert _recorded(cog).images.generate_prompts == ["image"]
    # The image is delivered first, then a conversational reply streams onto that same
    # message via the flash fast_model with no tools.
    assert message.replies[-1].file is not None
    assert _recorded(cog).responses.create_models[-1] == cog.toolkit.runtime_models.fast_model.name
    assert _recorded(cog).responses.create_streams[-1] is True
    assert _recorded(cog).responses.create_tools[-1] is None


async def test_gen_reply_on_message_early_returns_and_errors(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verifies bot messages, unmentioned guild messages, empty prompts, and errors."""
    cog = _cog()
    bot_authored = FakeMessage(content="<@999> hi", author=FakeAuthor(bot=True))
    await cog.on_message(message=as_message(fake=bot_authored))
    assert bot_authored.replies == []

    unmentioned = FakeMessage(content="hello", author=FakeAuthor(user_id=1))
    await cog.on_message(message=as_message(fake=unmentioned))
    assert unmentioned.replies == []

    dm_empty = FakeMessage(content="<@999>", author=FakeAuthor(user_id=1))
    dm_empty.guild = None
    await cog.on_message(message=as_message(fake=dm_empty))
    assert dm_empty.replies == []
    assert dm_empty.added_reactions == []
    assert _recorded(cog).responses.parse_models == []

    monkeypatch.setattr(RouteClassifier, "classify", _classify_stub(route=RuntimeError("boom")))
    monkeypatch.setattr(ReplyContextBuilder, "build", _build_stub(context=ReplyContext()))
    failed = FakeMessage(content="<@999> fail", author=FakeAuthor(user_id=1))
    await cog.on_message(message=as_message(fake=failed))
    reply = failed.replies[0]
    assert reply.embed is None
    assert reply.flags is not None
    assert reply.flags.is_components_v2
    assert isinstance(reply.components[0], Container)
    assert reply.components[0].accent_color is not None
    assert reply.components[0].accent_color == DISCORD_RED
    assert "RuntimeError" in extract_component_text(components=reply.components)

    # Source deleted before the V2 error card lands: it falls back to an unparented send.
    deleted = FakeMessage(content="<@999> fail", author=FakeAuthor(user_id=1))
    deleted.reply_error = make_invalid_form_body()
    await cog.on_message(message=as_message(fake=deleted))
    assert deleted.replies == []
    assert deleted.channel.sent[0].embed is None
    assert deleted.channel.sent[0].flags is not None
    assert deleted.channel.sent[0].flags.is_components_v2
    assert "RuntimeError" in extract_component_text(components=deleted.channel.sent[0].components)


@pytest.mark.usefixtures("no_memory_review", "memory_isolated_dir")
async def test_image_turn_fails_cleanly_when_prompt_refine_raises() -> None:
    """A director failure fails the IMAGE turn with the error notice and renders nothing."""
    cog = _cog()
    _recorded(cog).responses.output_parsed = RouteClassification(decision="IMAGE", effort="low")

    async def _boom(*args: object, **kwargs: object) -> object:
        """Fails the prompt director call."""
        del args, kwargs
        raise RuntimeError("director boom")

    _recorded(cog).responses.__dict__["create"] = _boom
    message = FakeMessage(content="<@999> draw a cat", author=FakeAuthor(user_id=1))

    await cog.on_message(message=as_message(fake=message))

    assert len(message.replies) == 1
    reply = message.replies[0]
    assert reply.embed is None
    assert reply.flags is not None
    assert reply.flags.is_components_v2
    assert "RuntimeError" in extract_component_text(components=reply.components)
    assert reply.file is None
    assert message.added_reactions == [IMAGE_EMOJI]
    assert _recorded(cog).images.generate_calls == 0
    assert dispatched_model.get() is None
    async with open_reply_session() as session:
        (row,) = (await session.execute(select(ReplyFailureRow))).scalars()
    assert (row.model, row.error_type) == (
        cog.toolkit.runtime_models.fast_model.name,
        "RuntimeError",
    )


async def test_a_turn_without_a_proxy_key_still_reports_its_failure() -> None:
    """Reading the request builds the toolkit, whose client the SDK refuses without a key."""
    cog = ReplyGeneratorCogs(
        bot=as_bot(
            fake=SimpleNamespace(
                user=SimpleNamespace(id=999, name="bot"),
                get_cog=lambda name: None,
                is_closed=lambda: False,
            )
        )
    )
    cog.config = LLMConfig.model_construct()
    message = FakeMessage(content="<@999> hi", author=FakeAuthor(user_id=1))

    await cog.on_message(message=as_message(fake=message))

    reply = message.replies[0]
    assert reply.embed is None
    assert reply.flags is not None
    assert reply.flags.is_components_v2
    assert "OpenAIError" in extract_component_text(components=reply.components)
    assert message.added_reactions == []


async def test_an_empty_mention_is_silently_ignored() -> None:
    """A mention with nothing else in it is silently ignored with no reaction and no reply."""
    cog = _cog()
    message = FakeMessage(content="<@999>", author=FakeAuthor(user_id=1))

    await cog.on_message(message=as_message(fake=message))

    assert message.added_reactions == []
    assert message.replies == []
    assert message.channel.sent == []


@pytest.mark.parametrize(
    ("content", "in_guild", "expected_prompt"),
    [("", False, "draw a cat"), ("<@999> please", True, "please\ndraw a cat")],
    ids=["pure-dm-forward", "commented-guild-forward"],
)
async def test_on_message_folds_a_forward_into_the_prompt(
    monkeypatch: pytest.MonkeyPatch, content: str, in_guild: bool, expected_prompt: str
) -> None:
    """A forward's request reaches the pipeline as the prompt, after any comment of its own.

    A pure forward (empty content, payload only in snapshots) is not gated as an empty `?`, so an
    IMAGE/VIDEO route is not blank, and a commented one keeps the forwarded request rather than
    dropping it because the comment is non-empty. A guild forward triggers only via the mention.
    """
    cog = _cog()
    calls: list[tuple[FakeMessage, str]] = []

    async def record_pipeline(self: ReplyPipeline) -> None:
        """Records the prompt the pipeline receives."""
        calls.append((cast("FakeMessage", self.message), self.user_prompt))

    monkeypatch.setattr(ReplyPipeline, "run", record_pipeline)

    message = FakeMessage(content=content, author=FakeAuthor(user_id=1))
    if not in_guild:
        message.guild = None
    message.snapshots = [FakeSnapshot(content="draw a cat")]
    await cog.on_message(message=as_message(fake=message))

    assert message.replies == []
    assert calls == [(message, expected_prompt)]


@pytest.mark.usefixtures("no_memory_review")
async def test_a_failed_turn_records_the_model_it_dispatched(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`gen_reply failed` names the model the turn was on when it broke.

    The failure surfaces in `on_message`, frames above every place that picks a model, and a
    provider error rarely names the model it refused ("This model is currently experiencing
    high demand" names none). With many turns interleaved in one log file, re-deriving it from
    a neighbouring record means trusting that nothing else wrote between them.
    """
    cog = _cog()
    monkeypatch.setattr(
        RuntimeModelCatalog,
        "slow_candidates",
        property(lambda _self: (SlowModelSettings(name="gemini-answer-tier", effort="high"),)),
    )

    async def failing_create(**kwargs: object) -> object:
        """Fails the answer turn the way a provider outage does."""
        del kwargs
        raise RuntimeError("This model is currently experiencing high demand")

    monkeypatch.setattr(_recorded(cog).responses, "create", failing_create)
    failures = capture_logs(monkeypatch=monkeypatch, level="error")

    # The route fake answers QA, so the answer is the turn's only `responses.create`.
    message = FakeMessage(content="<@999> 幫我總結", author=FakeAuthor(user_id=1))
    await cog.on_message(message=as_message(fake=message))

    # The answer tier, not the triage tier the route ran on a moment earlier.
    assert [fields.get("model") for text, fields in failures if text == "gen_reply failed"] == [
        "gemini-answer-tier"
    ]
    assert dispatched_model.get() is None
    assert current_answer_streamer.get() is None


@pytest.mark.usefixtures("no_memory_review")
async def test_run_turn_clears_contextvars_after_success() -> None:
    """Normal turns clear `dispatched_model` and `current_answer_streamer` before returning."""
    cog = _cog()
    message = FakeMessage(content="<@999> 你好", author=FakeAuthor(user_id=1))
    await cog.on_message(message=as_message(fake=message))

    assert dispatched_model.get() is None
    assert current_answer_streamer.get() is None


def test_the_cog_builds_no_toolkit_until_a_reply_needs_one(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An unconfigured deployment never constructs a Gemini client it can never use."""
    monkeypatch.setenv(name="OPENAI_BASE_URL", value="https://example.test/v1")
    monkeypatch.setenv(name="OPENAI_API_KEY", value="test-key")
    cog = ReplyGeneratorCogs(bot=stub_bot())
    assert "toolkit" not in cog.__dict__


async def test_on_ready_resume_runs_once(monkeypatch: pytest.MonkeyPatch) -> None:
    """on_ready guards the resume and price-table loop so reconnects start each only once."""
    cog = _cog(bot_user_id=999)
    calls = 0

    async def fake_resume_after_restart(**_kwargs: object) -> None:
        nonlocal calls
        calls += 1

    monkeypatch.setattr(gen_reply_cog, "resume_after_restart", fake_resume_after_restart)
    claims = 0

    async def fake_claim_interrupted_turns() -> list[InterruptedTurnRow]:
        nonlocal claims
        claims += 1
        return []

    monkeypatch.setattr(gen_reply_cog, "claim_interrupted_turns", fake_claim_interrupted_turns)
    starts = 0
    real_start = cog.price_table_task.start

    def recording_start() -> asyncio.Task[None]:
        nonlocal starts
        starts += 1
        return real_start()

    monkeypatch.setattr(cog.price_table_task, "start", recording_start)
    try:
        await cog.on_ready()
        await cog.on_ready()
        while cog._tasks:
            await asyncio.gather(*list(cog._tasks))
        assert calls == 1
        assert claims == 1
        assert starts == 1
        assert cog.price_table_task.is_running()
        assert cog.scheduler.is_running
    finally:
        task = cog.price_table_task.get_task()
        scheduler_task = cog.scheduler._runner_task
        cog.cog_unload()
        if task is not None:
            with contextlib.suppress(asyncio.CancelledError):
                await task
        if scheduler_task is not None:
            with contextlib.suppress(asyncio.CancelledError):
                await scheduler_task
    assert not cog.price_table_task.is_running()
    assert not cog.scheduler.is_running


async def test_price_table_task_logs_error_type_on_failure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Broad catch in `price_table_task` attaches both `error_type` and `_exc_info`."""
    errors = capture_logs(monkeypatch=monkeypatch, level="error")

    def boom() -> None:
        raise ValueError("price refresh blew up")

    monkeypatch.setattr(target=gen_reply_cog, name="refresh_model_info", value=boom)

    await ReplyGeneratorCogs.price_table_task.coro(_cog(bot_user_id=999))

    assert len(errors) == 1
    _, fields = errors[0]
    assert fields["error_type"] == "ValueError"
    assert isinstance(fields["_exc_info"], ValueError)


async def test_on_message_blocks_banned_user_with_anti_flood_and_zero_llm_calls(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Banned gateway messages get one public notice per 5 min per channel, then stay silent."""
    cog = ReplyGeneratorCogs(
        bot=as_bot(
            fake=SimpleNamespace(
                user=SimpleNamespace(id=999, name="bot"), get_cog=lambda _name: None
            )
        )
    )
    cog.config = LLMConfig.model_construct(banned_user_notice="banned line 1\nbanned line 2")
    await record_user_restriction(
        target_user_id=777, kind="ban", source="operator", reason="洗頻", expires_at=None
    )
    now = 1000.0
    monkeypatch.setattr("discordbot.utils.ai_ban.monotonic", lambda: now)
    infos = capture_logs(monkeypatch=monkeypatch, level="info")

    # Unmentioned guild messages from a banned user are still ignored completely.
    unmentioned = FakeMessage(content="just chatting", author=FakeAuthor(user_id=777))
    await cog.on_message(message=as_message(fake=unmentioned))
    assert unmentioned.replies == []
    assert infos == []

    # First mention replies publicly with V2 ban card, adds no reactions, and never builds toolkit.
    first = FakeMessage(content="<@999> hi", author=FakeAuthor(user_id=777))
    await cog.on_message(message=as_message(fake=first))
    assert len(first.replies) == 1
    assert first.replies[0].content is None
    assert first.replies[0].embed is None
    assert first.replies[0].flags is not None
    assert first.replies[0].flags.is_components_v2
    assert isinstance(first.replies[0].components[0], Container)
    assert first.replies[0].components[0].accent_color is not None
    assert first.replies[0].components[0].accent_color == DISCORD_RED
    assert "banned line 1\nbanned line 2" in extract_component_text(
        components=first.replies[0].components
    )
    assert first.added_reactions == []
    assert "toolkit" not in cog.__dict__
    assert any(
        msg == "gen_reply blocked banned user" and fields.get("notice_sent") is True
        for msg, fields in infos
    )

    # Second mention in the same channel within 5 minutes is silently suppressed.
    now = 1100.0
    second = FakeMessage(content="<@999> spam", author=FakeAuthor(user_id=777))
    await cog.on_message(message=as_message(fake=second))
    assert second.replies == []
    assert second.added_reactions == []
    assert any(
        msg == "gen_reply blocked banned user" and fields.get("notice_sent") is False
        for msg, fields in infos
    )

    # A different channel still receives its own public V2 ban notice.
    other_channel = FakeMessage(content="<@999> other", author=FakeAuthor(user_id=777))
    other_channel.channel.id = 888
    await cog.on_message(message=as_message(fake=other_channel))
    assert len(other_channel.replies) == 1
    assert "banned line 1\nbanned line 2" in extract_component_text(
        components=other_channel.replies[0].components
    )

    # After 300 seconds, the original channel receives the public V2 ban notice again.
    now = 1300.0
    later = FakeMessage(content="<@999> again", author=FakeAuthor(user_id=777))
    await cog.on_message(message=as_message(fake=later))
    assert len(later.replies) == 1
    assert "banned line 1\nbanned line 2" in extract_component_text(
        components=later.replies[0].components
    )
    assert "toolkit" not in cog.__dict__

    async with open_reply_session() as session:
        denials = list(
            (await session.execute(select(AccessDenialRow).order_by(AccessDenialRow.id))).scalars()
        )
    assert [(row.surface, row.restriction, row.notice_sent, row.content) for row in denials] == [
        ("gateway", "ban", "public", "<@999> hi"),
        ("gateway", "ban", "suppressed", "<@999> spam"),
        ("gateway", "ban", "public", "<@999> other"),
        ("gateway", "ban", "public", "<@999> again"),
    ]
    assert [row.source_message_id for row in denials] == [
        first.id,
        second.id,
        other_channel.id,
        later.id,
    ]


@pytest.mark.parametrize(
    ("error", "expected_level", "expect_exc_info"),
    [
        (make_forbidden(message="missing access"), "warn", False),
        (make_not_found(message="deleted"), "info", False),
        (make_invalid_form_body(), "info", False),
    ],
    ids=["forbidden-403", "not-found", "reply-target-gone-50035"],
)
async def test_on_message_ban_notice_handles_discord_errors_without_crashing(
    monkeypatch: pytest.MonkeyPatch,
    error: Exception,
    expected_level: Literal["debug", "info", "warn", "error"],
    expect_exc_info: bool,
) -> None:
    """Ban notice reply errors (403, NotFound, 50035) log cleanly without escaping."""
    cog = _cog()
    cog.config = LLMConfig.model_construct(banned_user_notice="blocked")
    await record_user_restriction(
        target_user_id=777, kind="ban", source="operator", reason="洗頻", expires_at=None
    )
    records = capture_logs(monkeypatch=monkeypatch, level=expected_level)

    message = FakeMessage(content="<@999> hi", author=FakeAuthor(user_id=777))
    message.reply_error = error
    await cog.on_message(message=as_message(fake=message))

    assert message.replies == []
    assert message.channel.sent == []
    matching = [fields for msg, fields in records if "ban notice" in msg]
    assert len(matching) == 1
    assert matching[0]["user_id"] == 777
    assert matching[0]["message_id"] == message.id
    assert ("_exc_info" in matching[0]) is expect_exc_info

    async with open_reply_session() as session:
        denials = list((await session.execute(select(AccessDenialRow))).scalars())
    assert len(denials) == 1
    assert denials[0].surface == "gateway"
    assert denials[0].restriction == "ban"
    assert denials[0].notice_sent == "suppressed"
    assert denials[0].content == "<@999> hi"


async def test_gateway_blocks_cooled_down_user_with_anti_flood_and_zero_llm_calls(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Active cooldown blocks gateway `on_message` before LLM calls with a 5-min anti-flood window."""

    async def _never(pipeline: ReplyPipeline) -> None:
        del pipeline
        raise AssertionError("cooled-down invocation must never reach ReplyPipeline")

    now_mono = 6000.0
    monkeypatch.setattr("discordbot.utils.ai_ban.monotonic", lambda: now_mono)

    cog = _cog()
    monkeypatch.setattr(ReplyPipeline, "run", _never)
    cog.config = LLMConfig.model_construct(
        cooldown=CooldownConfig(enabled=True, notice="下去冷靜\n-# 還剩 {remaining}")
    )

    user_id = 778
    channel_id = 555
    now_utc = datetime.now(tz=UTC)
    await record_user_restriction(
        target_user_id=user_id,
        kind="cooldown",
        source="ai",
        triggered_by_user_id=user_id,
        guild_id=100,
        channel_id=channel_id,
        source_message_id=1,
        reply_message_id=2,
        model="gemini-4-neon",
        reason="spam",
        expires_at=now_utc + timedelta(seconds=600),
        created_at=now_utc,
    )

    # First gateway mention gets public V2 cooldown card with remaining duration and zero mentions.
    msg1 = FakeMessage(content="<@999> ping1", author=FakeAuthor(user_id=user_id))
    msg1.channel.id = channel_id
    await cog.on_message(message=as_message(fake=msg1))
    assert len(msg1.replies) == 1
    assert msg1.replies[0].content is None
    assert msg1.replies[0].flags is not None
    assert msg1.replies[0].flags.is_components_v2
    assert isinstance(msg1.replies[0].components[0], Container)
    assert msg1.replies[0].components[0].accent_color is not None
    assert msg1.replies[0].components[0].accent_color == SYSTEM_WARN_COLOR
    msg1_text = extract_component_text(components=msg1.replies[0].components)
    assert "下去冷靜" in msg1_text
    assert "還剩" in msg1_text

    # Second gateway mention inside 5-min window stays silent.
    now_mono = 6020.0
    msg2 = FakeMessage(content="<@999> ping2", author=FakeAuthor(user_id=user_id))
    msg2.channel.id = channel_id
    await cog.on_message(message=as_message(fake=msg2))
    assert msg2.replies == []

    # After 300 seconds, gateway answers publicly again.
    now_mono = 6310.0
    msg3 = FakeMessage(content="<@999> ping3", author=FakeAuthor(user_id=user_id))
    msg3.channel.id = channel_id
    await cog.on_message(message=as_message(fake=msg3))
    assert len(msg3.replies) == 1
    assert "下去冷靜" in extract_component_text(components=msg3.replies[0].components)


async def test_run_turn_records_pre_route_failure_on_gateway() -> None:
    """Pre-route errors persist `reply_failure` rows with `route=None` and `model=None`."""
    cog = ReplyGeneratorCogs(
        bot=as_bot(
            fake=SimpleNamespace(
                user=FakeUser(user_id=BOT_USER_ID, name="pocat", bot=True),
                get_cog=lambda name: None,
                is_closed=lambda: False,
            )
        )
    )
    cog.config = LLMConfig.model_construct(feedback_enabled=False)

    gateway_msg = FakeMessage(content=f"<@{BOT_USER_ID}> hi", author=FakeAuthor(user_id=10))
    await cog.on_message(message=as_message(fake=gateway_msg))

    async with open_reply_session() as session:
        rows = list(
            (await session.execute(select(ReplyFailureRow).order_by(ReplyFailureRow.id))).scalars()
        )
    assert len(rows) == 1
    (gw_row,) = rows

    assert gw_row.surface == "gateway"
    assert gw_row.source_message_id == gateway_msg.id
    assert gw_row.route is None
    assert gw_row.model is None
    assert gw_row.effort is None
    assert gw_row.backend is None
    assert gw_row.selected_tools is None
    assert gw_row.error_type == "OpenAIError"
    assert gw_row.had_reasoning is False
    assert gw_row.had_content is False
    assert gw_row.elapsed_seconds >= 0
    assert turn_diagnostics.get() is None


@pytest.mark.usefixtures("no_memory_review", "memory_isolated_dir")
async def test_run_turn_records_mid_thinking_and_mid_content_failures_even_with_feedback_off(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Mid-stream errors capture `had_reasoning`, `had_content`, status code, and QA diagnostics."""
    cog = _cog()
    cog.config = LLMConfig.model_construct(
        base_url="http://127.0.0.1/v1",
        api_key="test-key",
        feedback_enabled=False,
        triage_tool_selection_enabled=True,
    )
    cog.toolkit.config = cog.config
    monkeypatch.setattr(
        RuntimeModelCatalog,
        "slow_candidates",
        property(lambda _self: (SlowModelSettings(name="gemini-answer-tier", effort="high"),)),
    )
    _recorded(cog).responses.output_parsed = RouteClassification(
        decision="QA", effort="medium", select_tools=["web_search"]
    )
    request = httpx2.Request(method="POST", url="http://127.0.0.1/v1/responses")
    created_ev = SimpleNamespace(
        type="response.created", response=SimpleNamespace(model="gemini-answer-tier")
    )
    reasoning_ev = SimpleNamespace(
        type="response.reasoning_summary_text.delta", delta="thinking..."
    )
    content_ev = SimpleNamespace(type="response.output_text.delta", delta="partial answer")

    def _failing_stream(events: tuple[object, ...], exc: Exception) -> Any:  # noqa: ANN401 -- test double
        async def _create(**_kwargs: object) -> Any:  # noqa: ANN401 -- test async generator
            async def _gen() -> Any:  # noqa: ANN401 -- test async generator
                for event in events:
                    yield event
                raise exc

            return _gen()

        return _create

    monkeypatch.setattr(
        _recorded(cog).responses,
        "create",
        _failing_stream(
            events=(created_ev, reasoning_ev),
            exc=APIError(message="upstream overloaded 503", request=request, body={"code": "503"}),
        ),
    )
    msg_thinking = FakeMessage(content="<@999> explain", author=FakeAuthor(user_id=11))
    await cog.on_message(message=as_message(fake=msg_thinking))

    monkeypatch.setattr(
        _recorded(cog).responses,
        "create",
        _failing_stream(
            events=(created_ev, reasoning_ev, content_ev),
            exc=AnswerStreamError(message="rate limited", code="rate_limit_exceeded"),
        ),
    )
    msg_content = FakeMessage(content="<@999> keep going", author=FakeAuthor(user_id=12))
    await cog.on_message(message=as_message(fake=msg_content))

    async with open_reply_session() as session:
        rows = list(
            (await session.execute(select(ReplyFailureRow).order_by(ReplyFailureRow.id))).scalars()
        )
    assert len(rows) == 2
    thinking_row, content_row = rows

    assert (
        thinking_row.source_message_id,
        thinking_row.route,
        thinking_row.model,
        thinking_row.effort,
        thinking_row.backend,
        thinking_row.streaming,
        thinking_row.selected_tools,
        thinking_row.error_type,
        thinking_row.status_code,
        thinking_row.had_reasoning,
        thinking_row.had_content,
    ) == (
        msg_thinking.id,
        "QA",
        "gemini-answer-tier",
        "medium",
        "responses",
        True,
        '["web_search"]',
        "APIError",
        503,
        True,
        False,
    )
    assert "upstream overloaded 503" in thinking_row.error_message

    assert (
        content_row.source_message_id,
        content_row.route,
        content_row.model,
        content_row.error_type,
        content_row.status_code,
        content_row.error_message,
        content_row.had_reasoning,
        content_row.had_content,
    ) == (
        msg_content.id,
        "QA",
        "gemini-answer-tier",
        "AnswerStreamError",
        429,
        "rate limited",
        True,
        True,
    )
    assert (dispatched_model.get(), current_answer_streamer.get(), turn_diagnostics.get()) == (
        None,
        None,
        None,
    )


async def test_failure_telemetry_db_error_does_not_block_user_failure_notice(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A DB failure inside `record_reply_failure` logs a warning and still delivers the error embed."""
    cog = _cog()
    monkeypatch.setattr(RouteClassifier, "classify", _classify_stub(route=RuntimeError("boom")))
    monkeypatch.setattr(ReplyContextBuilder, "build", _build_stub(context=ReplyContext()))

    async def broken_record(**_kwargs: object) -> None:
        raise RuntimeError("database is locked")

    monkeypatch.setattr(gen_reply_cog, "record_reply_failure", broken_record)
    warnings = capture_logs(monkeypatch=monkeypatch, level="warn")

    message = FakeMessage(content="<@999> fail cleanly", author=FakeAuthor(user_id=15))
    await cog.on_message(message=as_message(fake=message))

    assert len(message.replies) == 1
    reply = message.replies[0]
    assert reply.embed is None
    assert reply.flags is not None
    assert reply.flags.is_components_v2
    assert "RuntimeError" in extract_component_text(components=reply.components)
    assert any(
        msg == "Failed to record reply_failure telemetry"
        and fields.get("error_type") == "RuntimeError"
        for msg, fields in warnings
    )


async def test_run_turn_records_post_route_pre_dispatch_failure_with_model_none(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Failures after triage finishes but before answer/media dispatch record `model=None`."""
    cog = _cog()
    cog.config.triage_tool_selection_enabled = True
    _recorded(cog).responses.output_parsed = RouteClassification(
        decision="QA", effort="medium", select_tools=["web_search"]
    )

    async def failing_build(self: object, **_kwargs: object) -> ReplyContext:
        del self
        raise RuntimeError("history fetch exploded")

    monkeypatch.setattr(ReplyContextBuilder, "build", failing_build)

    message = FakeMessage(content="<@999> recap", author=FakeAuthor(user_id=16))
    await cog.on_message(message=as_message(fake=message))

    async with open_reply_session() as session:
        rows = list((await session.execute(select(ReplyFailureRow))).scalars())
    assert len(rows) == 1
    row = rows[0]
    assert row.source_message_id == message.id
    assert row.route == "QA"
    assert row.effort == "medium"
    assert row.selected_tools == '["web_search"]'
    assert row.backend is None
    assert row.model is None
    assert row.error_type == "RuntimeError"
    assert row.error_message == "history fetch exploded"
    assert row.had_reasoning is False
    assert row.had_content is False


async def test_deliver_failure_notice_sends_v2_error_card() -> None:
    """Delivers a red Components V2 error card containing friendly text and error type."""
    cog = _cog()
    message = FakeMessage(content="<@999> fail", author=FakeAuthor(user_id=20))
    surface = TurnSurface.for_message(message=as_message(fake=message))

    await cog._deliver_failure_notice(
        surface=surface, friendly_error="boom", error_type="RuntimeError"
    )

    assert len(message.replies) == 1
    delivered = message.replies[0]
    assert delivered.embed is None
    assert delivered.content is None
    assert delivered.flags is not None
    assert delivered.flags.is_components_v2
    assert isinstance(delivered.components[0], Container)
    assert delivered.components[0].accent_color is not None
    assert delivered.components[0].accent_color == DISCORD_RED
    text = extract_component_text(components=delivered.components)
    assert "暫時無法產生回覆" in text
    assert "boom" in text
    assert "RuntimeError" in text


async def test_deliver_failure_notice_falls_back_to_plain_text_when_v2_card_forbidden(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Falls back from V2 error card to plain text when Discord refuses the V2 message with 403."""
    cog = _cog()
    warned = capture_logs(monkeypatch=monkeypatch, level="warn")
    message = FakeMessage(content="<@999> fail", author=FakeAuthor(user_id=21))
    surface = TurnSurface.for_message(message=as_message(fake=message))

    original_reply = message.reply
    attempt_shapes: list[tuple[bool, bool]] = []

    async def _refuse_v2(**kwargs: object) -> object:
        flags = kwargs.get("flags")
        is_v2 = bool(getattr(flags, "is_components_v2", False))
        has_content = bool(kwargs.get("content"))
        attempt_shapes.append((is_v2, has_content))
        if is_v2:
            raise make_forbidden()
        return await original_reply(**cast("dict[str, Any]", kwargs))

    monkeypatch.setattr(message, "reply", _refuse_v2)

    await cog._deliver_failure_notice(
        surface=surface, friendly_error="provider down", error_type="APIError"
    )

    # order-contract: fallback ladder is strictly V2 card -> plain text.
    assert attempt_shapes == [(True, False), (False, True)]
    assert len(message.replies) == 1
    delivered = message.replies[0]
    assert delivered.embed is None
    assert delivered.content is not None
    assert "暫時無法產生回覆" in delivered.content
    assert "provider down" in delivered.content
    assert "APIError" in delivered.content
    assert utf16_length(value=delivered.content) <= DISCORD_MESSAGE_LIMIT
    assert len(warned) == 1
    _, fields = warned[0]
    assert fields["message_id"] == message.id
    assert fields["channel_id"] == message.channel.id
    assert "_exc_info" not in fields


async def test_deliver_failure_notice_clips_long_plain_text_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """When V2 card gets 403 and the error text is huge, plain text fallback clips within 2000."""
    cog = _cog()
    message = FakeMessage(content="<@999> fail", author=FakeAuthor(user_id=22))
    surface = TurnSurface.for_message(message=as_message(fake=message))

    original_reply = message.reply

    async def _refuse_v2(**kwargs: object) -> object:
        flags = kwargs.get("flags")
        if bool(getattr(flags, "is_components_v2", False)):
            raise make_forbidden()
        return await original_reply(**cast("dict[str, Any]", kwargs))

    monkeypatch.setattr(message, "reply", _refuse_v2)

    await cog._deliver_failure_notice(
        surface=surface,
        friendly_error="A" * (DISCORD_MESSAGE_LIMIT + 500),
        error_type="RuntimeError",
    )

    assert len(message.replies) == 1
    delivered_text = message.replies[0].content or ""
    assert utf16_length(value=delivered_text) <= DISCORD_MESSAGE_LIMIT
    assert delivered_text.endswith("…")


async def test_deliver_failure_notice_swallows_forbidden_even_on_plain_text(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """When both V2 card and plain text get 403, logs warn without traceback and returns cleanly."""
    cog = _cog()
    warned = capture_logs(monkeypatch=monkeypatch, level="warn")
    message = FakeMessage(content="<@999> fail", author=FakeAuthor(user_id=23))
    message.reply_error = make_forbidden()
    surface = TurnSurface.for_message(message=as_message(fake=message))

    await cog._deliver_failure_notice(
        surface=surface, friendly_error="boom", error_type="RuntimeError"
    )

    assert message.replies == []
    assert len(warned) == 2
    assert all(
        fields["message_id"] == message.id and "_exc_info" not in fields for _, fields in warned
    )


async def test_deliver_failure_notice_falls_back_to_plain_text_when_v2_card_hits_40005(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Falls back from fresh V2 error card to plain text when Discord returns HTTP 413/40005."""
    cog = _cog()
    warned = capture_logs(monkeypatch=monkeypatch, level="warn")
    message = FakeMessage(content="<@999> fail", author=FakeAuthor(user_id=24))
    surface = TurnSurface.for_message(message=as_message(fake=message))

    original_reply = message.reply

    async def _reject_v2_with_40005(**kwargs: object) -> object:
        flags = kwargs.get("flags")
        if bool(getattr(flags, "is_components_v2", False)):
            raise make_payload_too_large()
        return await original_reply(**cast("dict[str, Any]", kwargs))

    monkeypatch.setattr(message, "reply", _reject_v2_with_40005)

    await cog._deliver_failure_notice(
        surface=surface, friendly_error="服務暫時忙碌", error_type="HTTPException"
    )

    assert len(message.replies) == 1
    delivered = message.replies[0]
    assert delivered.content is not None
    assert "服務暫時忙碌" in delivered.content
    assert "HTTPException" in delivered.content
    assert len(warned) == 1
    assert warned[0][1]["code"] == 40005


async def test_on_message_triggers_on_bot_managed_role_and_strips_prompt(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Bot's managed role triggers `on_message`, strips the role mention, and handles bare pings."""
    cog = _cog()
    prompts: list[str] = []

    async def record_pipeline(self: ReplyPipeline) -> None:
        """Records the stripped prompt handed to the pipeline."""
        prompts.append(self.user_prompt)

    monkeypatch.setattr(ReplyPipeline, "run", record_pipeline)

    roles = [
        SimpleNamespace(id=501, mentionable=False, tags=SimpleNamespace(bot_id=BOT_USER_ID)),
        SimpleNamespace(id=503, mentionable=True, tags=None),
    ]
    message = FakeMessage(content="<@&501> hello <@&503>", author=FakeAuthor(user_id=1))
    assert message.guild is not None
    monkeypatch.setattr(message.guild, "roles", roles, raising=False)
    monkeypatch.setattr(message, "role_mentions", [], raising=False)

    await cog.on_message(message=as_message(fake=message))

    assert prompts == ["hello <@&503>"]
    assert message.replies == []

    bare = FakeMessage(content="  <@&501>  ", author=FakeAuthor(user_id=1))
    assert bare.guild is not None
    monkeypatch.setattr(bare.guild, "roles", roles, raising=False)
    monkeypatch.setattr(bare, "role_mentions", [], raising=False)

    await cog.on_message(message=as_message(fake=bare))

    assert prompts == ["hello <@&503>"]
    assert bare.added_reactions == []
    assert bare.replies == []


async def test_start_turn_resolves_guild_roles_via_bot_get_guild_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """When `message.guild` lacks `.roles`, `_start_turn` falls back to `bot.get_guild`."""
    cog = _cog()
    prompts: list[str] = []

    async def record_pipeline(self: ReplyPipeline) -> None:
        """Records the stripped prompt handed to the pipeline."""
        prompts.append(self.user_prompt)

    monkeypatch.setattr(ReplyPipeline, "run", record_pipeline)

    cached_guild = SimpleNamespace(
        id=77,
        name="Cached Guild",
        roles=[
            SimpleNamespace(id=501, mentionable=False, tags=SimpleNamespace(bot_id=BOT_USER_ID))
        ],
    )
    monkeypatch.setattr(
        cog.bot, "get_guild", lambda gid: cached_guild if gid == 77 else None, raising=False
    )

    message = FakeMessage(content="<@&501> answer this", author=FakeAuthor(user_id=1))
    message.guild = cast("Any", SimpleNamespace(id=77, name="Partial Guild"))
    surface = TurnSurface.for_message(message=as_message(fake=message))

    await cog._start_turn(surface=surface, content=message.content)

    assert prompts == ["answer this"]


_SIZED_FILE_IDS = itertools.count(start=70_000)


def _sized_file(
    size: int, content_type: str | None = "text/plain", filename: str = "notes.txt"
) -> FakeAttachment:
    """Builds a file attachment whose Discord-reported size is `size` bytes."""
    return FakeAttachment(
        filename=filename,
        content_type=content_type,
        payload=b"a" * size,
        attachment_id=next(_SIZED_FILE_IDS),
    )


def _text_file_turn(layout: str) -> tuple[FakeMessage, list[FakeAttachment]]:
    """Builds a mention whose turn carries text files laid out as `layout` names."""
    message = FakeMessage(content="<@999> look at this", author=FakeAuthor(user_id=1))
    if layout == "current-over":
        message.attachments = [_sized_file(size=MAX_CURRENT_TURN_TEXT_FILE_BYTES + 1)]
    elif layout == "current-and-replied-to-over":
        message.attachments = [_sized_file(size=150_000, filename="a.py")]
        replied_to = FakeMessage(content="earlier", author=FakeAuthor(user_id=2))
        replied_to.attachments = [_sized_file(size=60_000, filename="b.py")]
        message.reference = FakeReference(resolved=replied_to)
    elif layout == "forwarded-over":
        message.snapshots = [FakeSnapshot(attachments=[_sized_file(size=250_000)])]
    elif layout == "exactly-at-limit":
        message.attachments = [
            _sized_file(size=MAX_CURRENT_TURN_TEXT_FILE_BYTES - 1, filename="a.py"),
            _sized_file(size=1, filename="b.py"),
        ]
    elif layout == "message-txt-paste":
        message.attachments = [
            _sized_file(
                size=150_000, content_type="text/plain; charset=utf-8", filename="message.txt"
            )
        ]
    elif layout == "large-media":
        message.attachments = [
            _sized_file(size=5_000_000, content_type="application/pdf", filename="paper.pdf"),
            _sized_file(size=5_000_000, content_type="image/png", filename="shot.png"),
            _sized_file(size=5_000_000, content_type="audio/mpeg", filename="clip.mp3"),
            _sized_file(size=5_000_000, content_type="video/mp4", filename="clip.mp4"),
            _sized_file(size=150_000),
        ]
    elif layout == "unreadable-binary":
        message.attachments = [
            _sized_file(size=5_000_000, content_type="application/zip", filename="src.zip"),
            _sized_file(size=150_000),
        ]
    replied_to_message = message.reference.resolved if message.reference is not None else None
    attachments = [
        *message.attachments,
        *(replied_to_message.attachments if replied_to_message is not None else []),
        *(attachment for snapshot in message.snapshots for attachment in snapshot.attachments),
    ]
    return message, attachments


def _record_pipeline_runs(monkeypatch: pytest.MonkeyPatch) -> list[int]:
    """Replaces `ReplyPipeline.run` with a recorder of the message ids it was started on."""
    runs: list[int] = []

    async def record_pipeline(self: ReplyPipeline) -> None:
        """Records that the pipeline started."""
        runs.append(self.message.id)

    monkeypatch.setattr(ReplyPipeline, "run", record_pipeline)
    return runs


@pytest.mark.parametrize(
    "layout", ["current-over", "current-and-replied-to-over", "forwarded-over"]
)
async def test_oversized_text_files_are_refused_before_any_model_call(
    monkeypatch: pytest.MonkeyPatch, layout: str
) -> None:
    """Text files over the turn cap get a plain notice, no pipeline, no download, no reaction."""
    cog = _cog()
    runs = _record_pipeline_runs(monkeypatch=monkeypatch)
    message, attachments = _text_file_turn(layout=layout)

    await cog.on_message(message=as_message(fake=message))

    assert runs == []
    assert len(message.replies) == 1
    notice = message.replies[0].content
    assert notice is not None
    assert "200 KB" in notice
    assert message.replies[0].embed is None
    assert message.added_reactions == []
    assert [attachment.read_count for attachment in attachments] == [0] * len(attachments)
    assert _recorded(cog).responses.parse_models == []
    assert _recorded(cog).responses.create_models == []


async def test_the_refusal_rounds_the_size_up_past_the_limit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A total a byte past the cap never reads as the cap itself."""
    cog = _cog()
    _record_pipeline_runs(monkeypatch=monkeypatch)
    message, _ = _text_file_turn(layout="current-over")

    await cog.on_message(message=as_message(fake=message))

    assert "200.1 KB" in str(message.replies[0].content)


@pytest.mark.parametrize(
    "layout", ["exactly-at-limit", "message-txt-paste", "large-media", "unreadable-binary"]
)
async def test_turns_within_the_text_file_cap_reach_the_pipeline(
    monkeypatch: pytest.MonkeyPatch, layout: str
) -> None:
    """The cap is inclusive and counts only text files the answer model would read."""
    cog = _cog()
    runs = _record_pipeline_runs(monkeypatch=monkeypatch)
    message, _ = _text_file_turn(layout=layout)

    await cog.on_message(message=as_message(fake=message))

    assert runs == [message.id]
    assert message.replies == []


@pytest.mark.parametrize(
    ("error", "level"),
    [(make_invalid_form_body(), "info"), (make_forbidden(), "warn")],
    ids=["message-gone", "forbidden"],
)
async def test_an_undeliverable_refusal_is_logged_not_raised(
    monkeypatch: pytest.MonkeyPatch, error: Exception, level: Literal["info", "warn"]
) -> None:
    """A refusal that cannot land is logged and sends nothing else, failure notice included."""
    cog = _cog()
    runs = _record_pipeline_runs(monkeypatch=monkeypatch)
    records = capture_levels(monkeypatch=monkeypatch, levels=("info", "warn"))
    message, _ = _text_file_turn(layout="current-over")
    message.reply_error = error

    await cog.on_message(message=as_message(fake=message))

    assert runs == []
    assert message.channel.sent == []
    assert message.added_reactions == []
    delivery_levels = [
        record_level
        for record_level, text, _ in records
        if "oversized text attachment" in text
        and text != "gen_reply refused oversized text attachments"
    ]
    assert delivery_levels == [level]


async def test_a_regen_of_oversized_text_files_posts_nothing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A regen over the cap returns None for its caller to report, posting nothing in channel."""
    cog = _cog()
    runs = _record_pipeline_runs(monkeypatch=monkeypatch)
    message, _ = _text_file_turn(layout="current-over")
    surface = TurnSurface.for_message(message=as_message(fake=message))

    result = await cog._start_turn(
        surface=surface,
        content=message.content,
        regen=RegenOptions(regen_of_reply_message_id=1, regen_count=1),
    )

    assert result is None
    assert runs == []
    assert message.replies == []
    assert message.channel.sent == []
