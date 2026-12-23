"""Tests for `🔄` reply regeneration: permissions, locks, blind-test exclusion, deletion, rollback."""

from types import SimpleNamespace
from typing import Any
import asyncio
from pathlib import Path
from datetime import UTC, datetime, timedelta
from collections.abc import AsyncIterator

import pytest
from nextcord import ChannelType, PartialMessageable
from sqlalchemy import select
from nextcord.ui import Button
from nextcord.components import Container
from openai.types.responses import ResponseStreamEvent

from discordbot.utils.ai_ban import (
    BUTTON_SPAM_COOLDOWN_REASON,
    AccessDenialRow,
    get_active_restriction,
    record_user_restriction,
    persist_button_spam_cooldown,
)
from discordbot.typings.colors import DISCORD_RED
from discordbot.typings.config import CooldownConfig, clear_bot_config_cache
from discordbot.typings.models import SlowModelSettings, RouteClassification
from discordbot.cogs.gen_reply.v2_ui import SYSTEM_WARN_COLOR
from discordbot.utils.discord_components import extract_component_text
from discordbot.cogs.gen_reply.turn_state import current_answer_streamer
from discordbot.cogs.gen_reply.feedback_store import (
    ReplyTurnRow,
    ReplyFeedbackRow,
    open_session,
    load_reply_turn,
    record_reply_turn,
    load_regen_chain_state,
    parse_reply_message_ids,
    record_downvote_with_reason,
)
from discordbot.cogs.gen_reply.feedback_views import (
    FEEDBACK_UP_CUSTOM_ID,
    FEEDBACK_DOWN_CUSTOM_ID,
    FEEDBACK_REGEN_CUSTOM_ID,
    ReplyFeedbackView,
)

from tests.helpers.casting import as_interaction, make_forbidden, make_not_found, make_server_error
from tests.helpers.reply_fakes import (
    FakeAuthor,
    FakeMessage,
    _cog,
    _recorded,
    _text_event,
    _completed_event,
    _stream_events_from,
    _stream_events_then_raise,
)
from tests.helpers.discord_mocks import FakeUser, FakeInteraction, FakeDiscordMessage


class _FakePartialMessage:
    """Partial message double recording delete attempts or raising a configured error."""

    def __init__(self, message_id: int, deleted: list[int], errors: dict[int, Exception]) -> None:
        self._message_id = message_id
        self._deleted = deleted
        self._errors = errors

    async def delete(self) -> None:
        if self._message_id in self._errors:
            raise self._errors[self._message_id]
        self._deleted.append(self._message_id)


class _FakeRegenChannel:
    """Channel double supporting positional-only `fetch_message` and `get_partial_message`."""

    def __init__(
        self,
        messages: dict[int, FakeMessage] | None = None,
        fetch_error: Exception | None = None,
        delete_errors: dict[int, Exception] | None = None,
    ) -> None:
        self.id = 555
        self._messages = messages or {}
        self._fetch_error = fetch_error
        self._delete_errors = delete_errors or {}
        self.deleted_ids: list[int] = []
        self.fetched_ids: list[int] = []

    async def fetch_message(self, message_id: int, /) -> FakeMessage:
        self.fetched_ids.append(message_id)
        if self._fetch_error is not None:
            raise self._fetch_error
        if message_id not in self._messages:
            raise make_not_found(message="source gone")
        return self._messages[message_id]

    def get_partial_message(self, message_id: int, /) -> _FakePartialMessage:
        return _FakePartialMessage(
            message_id=message_id, deleted=self.deleted_ids, errors=self._delete_errors
        )


def _regen_interaction(
    reply_message_id: int,
    user_id: int = 100,
    channel: object | None = None,
    display_name: str = "Asker Nick",
) -> FakeInteraction:
    """Builds a component interaction clicking `🔄` on `reply_message_id`."""
    message = FakeDiscordMessage()
    message.id = reply_message_id
    return FakeInteraction(
        user=FakeUser(user_id=user_id, name=f"user{user_id}", display_name=display_name),
        message=message,
        channel=channel,
        custom_id=FEEDBACK_REGEN_CUSTOM_ID,
    )


def _has_regen_button(view: object) -> bool:
    """Returns whether `view` is a `ReplyFeedbackView` carrying the `🔄` button."""
    return isinstance(view, ReplyFeedbackView) and any(
        isinstance(child, Button) and child.custom_id == FEEDBACK_REGEN_CUSTOM_ID
        for child in view.children
    )


@pytest.mark.usefixtures("no_memory_review")
async def test_regen_happy_path_guarantees_qa_reuses_effort_deletes_chunks_in_reverse_order() -> (
    None
):
    """Regen reuses effort, forces QA even if classifier returns IMAGE, records implicit feedback, and deletes chunks reversed."""
    cog = _cog()

    source = FakeMessage(content="<@999> Explain WAL", author=FakeAuthor(user_id=100))
    channel = _FakeRegenChannel(messages={source.id: source})
    await record_reply_turn(
        reply_message_id=2002,
        source_message_id=source.id,
        guild_id=1,
        channel_id=channel.id,
        author_id=100,
        surface="gateway",
        route="QA",
        model="gemini-4-neon",
        effort="high",
        backend="responses",
        question="Explain WAL",
        answer="Old chunked answer",
        reply_message_ids=[2001, 2002],
    )

    # Even if classifier picks IMAGE + low, regen forces QA + preserved effort="high".
    _recorded(cog).responses.output_parsed = RouteClassification(decision="IMAGE", effort="low")
    completed = _completed_event(input_tokens=15, output_tokens=20)
    completed.response.model = "gemini-4-neon"
    _recorded(cog).responses.stream_queue = [[_text_event(delta="Fresh answer"), completed]]

    click = _regen_interaction(reply_message_id=2002, user_id=100, channel=channel)
    await cog.regenerator.handle(interaction=as_interaction(fake=click))

    assert click.response.deferred is True
    assert click.response.deferred_ephemeral is True
    assert click.response.deferred_with_message is True
    assert [edit["content"] for edit in click.edits] == ["正在重新生成回覆中⋯", "已重新生成回覆"]
    assert channel.fetched_ids == [source.id]
    assert channel.deleted_ids == [2002, 2001]
    assert _recorded(cog).responses.create_reasonings == [{"effort": "high", "summary": "auto"}]

    assert len(source.replies) == 1
    new_reply = source.replies[0]
    assert _has_regen_button(view=new_reply.view) is False

    async with open_session() as session:
        old_turn = await session.get(entity=ReplyTurnRow, ident=2002)
        new_turn = await session.get(entity=ReplyTurnRow, ident=new_reply.id)
        implicit_vote = await session.get(entity=ReplyFeedbackRow, ident=(2002, 100))
    assert old_turn is not None
    assert new_turn is not None
    assert new_turn.regen_of_reply_message_id == 2002
    assert new_turn.effort == "high"
    assert parse_reply_message_ids(raw=new_turn.reply_message_ids, fallback_id=new_reply.id) == [
        new_reply.id
    ]
    assert implicit_vote is not None
    assert implicit_vote.vote == "down"
    assert implicit_vote.reason_tag == "regen"
    assert implicit_vote.reason_text is None


@pytest.mark.usefixtures("no_memory_review")
async def test_regen_permission_rejects_bystander_and_allows_owner(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Only the original asker or bot owner may regenerate a reply."""
    cog = _cog()

    source = FakeMessage(content="<@999> hi", author=FakeAuthor(user_id=100))
    channel = _FakeRegenChannel(messages={source.id: source})
    await record_reply_turn(
        reply_message_id=2101,
        source_message_id=source.id,
        guild_id=1,
        channel_id=channel.id,
        author_id=100,
        surface="gateway",
        route="QA",
        model="gemini-4-neon",
        effort="medium",
        backend="responses",
        question="hi",
        answer="old",
        reply_message_ids=[2101],
    )

    bystander = _regen_interaction(reply_message_id=2101, user_id=200, channel=channel)
    await cog.regenerator.handle(interaction=as_interaction(fake=bystander))
    assert bystander.edits[-1]["content"] == "只有原發問者可以重新生成這則回覆"
    assert source.replies == []
    assert channel.deleted_ids == []

    async def owner_check(user: object) -> bool:
        return getattr(user, "id", None) == 9999

    monkeypatch.setattr(cog.bot, "is_owner", owner_check)
    completed = _completed_event(input_tokens=5, output_tokens=5)
    completed.response.model = "gemini-4-neon"
    _recorded(cog).responses.stream_queue = [[_text_event(delta="owner regen"), completed]]

    owner_click = _regen_interaction(reply_message_id=2101, user_id=9999, channel=channel)
    await cog.regenerator.handle(interaction=as_interaction(fake=owner_click))
    assert owner_click.edits[-1]["content"] == "已重新生成回覆"
    assert channel.deleted_ids == [2101]


@pytest.mark.usefixtures("no_memory_review")
async def test_regen_multi_candidate_excludes_tried_models_tracks_remaining_and_caps_chain(
    bot_config_isolated: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Multi-candidate regen excludes prior chain models, shows remaining count, and caps chain."""
    bot_config_isolated.write_text(  # noqa: ASYNC240 -- a tmp_path entry, not blocking IO
        data=(
            '[global.models.slow]\ndisplay_name = "Gemini Next"\n'
            "candidates = [\n"
            '  { name = "gemini-4-neon", effort = "low" },\n'
            '  { name = "gemini-4-hydrogen", effort = "medium" },\n'
            '  { name = "gemini-4-extra", effort = "medium" },\n'
            "]\n"
        ),
        encoding="utf-8",
    )
    clear_bot_config_cache()
    cog = _cog()

    source = FakeMessage(content="<@999> compare models", author=FakeAuthor(user_id=100))
    channel = _FakeRegenChannel(messages={source.id: source})
    await record_reply_turn(
        reply_message_id=2201,
        source_message_id=source.id,
        guild_id=1,
        channel_id=channel.id,
        author_id=100,
        surface="gateway",
        route="QA",
        model="gemini-4-neon",
        effort="medium",
        backend="responses",
        question="compare models",
        answer="answer 1",
        reply_message_ids=[2201],
    )

    last_pool: tuple[str, ...] = ()
    last_weights: tuple[float, ...] = ()

    def deterministic_choices(
        population: list[SlowModelSettings], weights: list[float], k: int = 1
    ) -> list[SlowModelSettings]:
        nonlocal last_pool, last_weights
        assert k == 1
        last_pool = tuple(item.name for item in population)
        last_weights = tuple(weights)
        return [population[0]]

    monkeypatch.setattr(
        "discordbot.cogs.gen_reply.answer._SYSTEM_RANDOM.choices", deterministic_choices
    )

    # First regen (R1 -> R2): neon excluded -> picks hydrogen, remaining = 1, R2 keeps 🔄.
    c2 = _completed_event(input_tokens=5, output_tokens=5)
    c2.response.model = "gemini-4-hydrogen"
    _recorded(cog).responses.stream_queue = [[_text_event(delta="answer 2"), c2]]
    click1 = _regen_interaction(reply_message_id=2201, user_id=100, channel=channel)
    await cog.regenerator.handle(interaction=as_interaction(fake=click1))

    assert last_pool == ("gemini-4-hydrogen", "gemini-4-extra")
    assert last_weights == (1.0, 1.0)
    assert click1.edits[0]["content"] == "正在換另一個模型重新生成中⋯（本次後剩餘 1 次重抽）"
    assert click1.edits[-1]["content"] == "已重新生成回覆"
    r2 = source.replies[0]
    assert _has_regen_button(view=r2.view) is True

    # Second regen (R2 -> R3): neon & hydrogen excluded -> only extra left, R3 hides 🔄.
    c3 = _completed_event(input_tokens=5, output_tokens=5)
    c3.response.model = "gemini-4-extra"
    _recorded(cog).responses.stream_queue = [[_text_event(delta="answer 3"), c3]]
    click2 = _regen_interaction(reply_message_id=r2.id, user_id=100, channel=channel)
    await cog.regenerator.handle(interaction=as_interaction(fake=click2))

    assert _recorded(cog).responses.create_models[-1] == "gemini-4-extra"
    assert click2.edits[0]["content"] == "正在換另一個模型重新生成中⋯（最後一次重抽）"
    assert click2.edits[-1]["content"] == "已重新生成回覆"
    r3 = source.replies[1]
    assert _has_regen_button(view=r3.view) is False

    # Attempting a third regen on R3 is rejected at the chain-depth cap.
    click3 = _regen_interaction(reply_message_id=r3.id, user_id=100, channel=channel)
    await cog.regenerator.handle(interaction=as_interaction(fake=click3))
    assert click3.edits[-1]["content"] == "已達重新生成次數上限"


@pytest.mark.usefixtures("no_memory_review")
async def test_regen_serializes_concurrent_clicks_on_same_reply(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A second click arriving while the first regen runs waits on the lock and is rejected."""
    cog = _cog()

    source = FakeMessage(content="<@999> race me", author=FakeAuthor(user_id=100))
    channel = _FakeRegenChannel(messages={source.id: source})
    await record_reply_turn(
        reply_message_id=2301,
        source_message_id=source.id,
        guild_id=1,
        channel_id=channel.id,
        author_id=100,
        surface="gateway",
        route="QA",
        model="gemini-4-neon",
        effort="medium",
        backend="responses",
        question="race me",
        answer="old",
        reply_message_ids=[2301],
    )

    entered = asyncio.Event()
    release = asyncio.Event()
    calls = 0

    async def gated_create(**_kwargs: object) -> AsyncIterator[ResponseStreamEvent]:
        nonlocal calls
        calls += 1
        entered.set()
        await release.wait()
        completed = _completed_event(input_tokens=5, output_tokens=5)
        completed.response.model = "gemini-4-neon"
        return _stream_events_from(events=[_text_event(delta="winner"), completed])

    monkeypatch.setattr(cog.openai_client.responses, "create", gated_create)

    first = _regen_interaction(reply_message_id=2301, user_id=100, channel=channel)
    second = _regen_interaction(reply_message_id=2301, user_id=100, channel=channel)
    task1 = asyncio.create_task(
        coro=cog.regenerator.handle(interaction=as_interaction(fake=first))
    )
    await entered.wait()
    task2 = asyncio.create_task(
        coro=cog.regenerator.handle(interaction=as_interaction(fake=second))
    )
    await asyncio.sleep(delay=0)
    release.set()
    await asyncio.gather(task1, task2)

    assert calls == 1
    assert first.edits[-1]["content"] == "已重新生成回覆"
    assert second.edits[-1]["content"] == "這則回覆已經重新生成過了"
    assert len(source.replies) == 1
    assert channel.deleted_ids == [2301]


@pytest.mark.usefixtures("no_memory_review")
async def test_regen_failure_leaves_old_reply_and_feedback_untouched_and_cleans_dangling_preview(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """When replacement streaming fails, old chunks and feedback stay untouched and partial preview is deleted."""
    cog = _cog()

    source = FakeMessage(content="<@999> fail me", author=FakeAuthor(user_id=100))
    channel = _FakeRegenChannel(messages={source.id: source})
    await record_reply_turn(
        reply_message_id=2401,
        source_message_id=source.id,
        guild_id=1,
        channel_id=channel.id,
        author_id=100,
        surface="gateway",
        route="QA",
        model="gemini-4-neon",
        effort="medium",
        backend="responses",
        question="fail me",
        answer="keep this old answer",
        reply_message_ids=[2400, 2401],
    )

    async def failing_create(**_kwargs: object) -> AsyncIterator[ResponseStreamEvent]:
        return _stream_events_then_raise(
            events=[_text_event(delta="partial...")], error=RuntimeError("boom")
        )

    monkeypatch.setattr(cog.openai_client.responses, "create", failing_create)
    # Speed up preview flush so a partial reply message is actually sent before failing.
    monkeypatch.setattr(
        "discordbot.cogs.gen_reply.streaming.ResponseStreamer.preview_interval_seconds",
        0.0,
        raising=False,
    )

    click = _regen_interaction(reply_message_id=2401, user_id=100, channel=channel)
    await cog.regenerator.handle(interaction=as_interaction(fake=click))

    assert "重新生成失敗" in click.edits[-1]["content"]
    assert channel.deleted_ids == []
    assert current_answer_streamer.get() is None
    for preview in source.replies:
        assert preview.deleted is True

    async with open_session() as session:
        votes = list((await session.execute(select(ReplyFeedbackRow))).scalars())
        turns = list((await session.execute(select(ReplyTurnRow))).scalars())
    assert votes == []
    assert [turn.reply_message_id for turn in turns] == [2401]


@pytest.mark.usefixtures("no_memory_review")
async def test_regen_preserves_prior_explicit_downvote_reason() -> None:
    """Regenerating after an explicit thumbs-down keeps the user's original downvote reason."""
    cog = _cog()

    source = FakeMessage(content="<@999> fix it", author=FakeAuthor(user_id=100))
    channel = _FakeRegenChannel(messages={source.id: source})
    await record_reply_turn(
        reply_message_id=2501,
        source_message_id=source.id,
        guild_id=1,
        channel_id=channel.id,
        author_id=100,
        surface="gateway",
        route="QA",
        model="gemini-4-neon",
        effort="medium",
        backend="responses",
        question="fix it",
        answer="bad answer",
        reply_message_ids=[2501],
    )
    await record_downvote_with_reason(
        reply_message_id=2501, user_id=100, user_name="user100", reason_tag="inaccurate"
    )

    completed = _completed_event(input_tokens=5, output_tokens=5)
    completed.response.model = "gemini-4-neon"
    _recorded(cog).responses.stream_queue = [[_text_event(delta="fixed"), completed]]

    click = _regen_interaction(reply_message_id=2501, user_id=100, channel=channel)
    await cog.regenerator.handle(interaction=as_interaction(fake=click))

    assert click.edits[-1]["content"] == "已重新生成回覆"
    async with open_session() as session:
        row = await session.get(entity=ReplyFeedbackRow, ident=(2501, 100))
    assert row is not None
    assert row.vote == "down"
    assert row.reason_tag == "inaccurate"


@pytest.mark.usefixtures("no_memory_review")
async def test_regen_deletion_ignores_not_found_and_logs_forbidden_without_traceback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Deletion skips `NotFound`, logs `Forbidden` at `warn` with ids and no traceback, and stops."""
    cog = _cog()

    source = FakeMessage(content="<@999> long reply", author=FakeAuthor(user_id=100))
    channel = _FakeRegenChannel(
        messages={source.id: source},
        delete_errors={
            2603: make_not_found(message="already gone"),
            2602: make_forbidden(message="missing access"),
        },
    )
    await record_reply_turn(
        reply_message_id=2603,
        source_message_id=source.id,
        guild_id=1,
        channel_id=channel.id,
        author_id=100,
        surface="gateway",
        route="QA",
        model="gemini-4-neon",
        effort="medium",
        backend="responses",
        question="long reply",
        answer="old",
        reply_message_ids=[2601, 2602, 2603],
    )

    warns: list[tuple[str, dict[str, object]]] = []
    monkeypatch.setattr(
        "discordbot.cogs.gen_reply.regen.logfire.warn",
        lambda msg, **kwargs: warns.append((msg, kwargs)),
    )

    completed = _completed_event(input_tokens=5, output_tokens=5)
    completed.response.model = "gemini-4-neon"
    _recorded(cog).responses.stream_queue = [[_text_event(delta="new"), completed]]

    click = _regen_interaction(reply_message_id=2603, user_id=100, channel=channel)
    await cog.regenerator.handle(interaction=as_interaction(fake=click))

    assert click.edits[-1]["content"] == "已重新生成回覆"
    # 2603 was NotFound (ignored), 2602 raised Forbidden (logged once, broke loop before 2601).
    assert channel.deleted_ids == []
    assert len(warns) == 1
    assert warns[0][1]["channel_id"] == channel.id
    assert warns[0][1]["message_id"] == 2602
    assert warns[0][1]["code"] == 0
    assert warns[0][1]["error_type"] == "Forbidden"
    assert "_exc_info" not in warns[0][1]


async def test_regen_rejects_disabled_unknown_unsupported_and_unreachable_source(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Validation guards reject disabled feedback, unknown/non-QA/non-gateway turns, and unreachable sources."""
    cog = _cog()
    # Exercises 7 sequential rejection branches as one user without tripping button-spam cooldown.
    cog.config.cooldown = CooldownConfig(enabled=False)

    # Feedback disabled.
    cog.config.feedback_enabled = False
    disabled_click = _regen_interaction(reply_message_id=2701)
    await cog.regenerator.handle(interaction=as_interaction(fake=disabled_click))
    assert disabled_click.edits[-1]["content"] == "目前已停用重新生成功能"
    cog.config.feedback_enabled = True

    # Unknown reply_message_id.
    unknown_click = _regen_interaction(reply_message_id=2799)
    await cog.regenerator.handle(interaction=as_interaction(fake=unknown_click))
    assert unknown_click.edits[-1]["content"] == "這則回覆已超過可重新生成範圍"

    # Unsupported surfaces (`scheduled` and historical `ask`) and route (`IMAGE`).
    await record_reply_turn(
        reply_message_id=2702,
        source_message_id=8702,
        guild_id=1,
        channel_id=555,
        author_id=100,
        surface="scheduled",
        route="QA",
        model="gemini-4-neon",
        effort="medium",
        backend="responses",
        question="q",
        answer="a",
    )
    scheduled_click = _regen_interaction(reply_message_id=2702, user_id=100)
    await cog.regenerator.handle(interaction=as_interaction(fake=scheduled_click))
    assert scheduled_click.edits[-1]["content"] == "這則回覆不支援重新生成"

    # Historical `surface='ask'` rows still load cleanly and are rejected as non-gateway.
    async with open_session() as session, session.begin():
        session.add(
            instance=ReplyTurnRow(
                reply_message_id=2712,
                source_message_id=8712,
                guild_id=1,
                channel_id=555,
                author_id=100,
                surface="ask",
                route="QA",
                model="gemini-4-neon",
                effort="medium",
                backend="responses",
                question="q",
                answer="a",
            )
        )
    historical_ask_click = _regen_interaction(reply_message_id=2712, user_id=100)
    await cog.regenerator.handle(interaction=as_interaction(fake=historical_ask_click))
    assert historical_ask_click.edits[-1]["content"] == "這則回覆不支援重新生成"

    await record_reply_turn(
        reply_message_id=2703,
        source_message_id=8703,
        guild_id=1,
        channel_id=555,
        author_id=100,
        surface="gateway",
        route="IMAGE",
        model="gemini-nano-banana-2.1",
        effort="",
        backend="responses",
        question="draw",
        answer="done",
    )
    img_click = _regen_interaction(reply_message_id=2703, user_id=100)
    await cog.regenerator.handle(interaction=as_interaction(fake=img_click))
    assert img_click.edits[-1]["content"] == "這則回覆不支援重新生成"

    # Source fetch NotFound, Forbidden (warn with no traceback), and 5xx HTTPException.
    await record_reply_turn(
        reply_message_id=2704,
        source_message_id=8704,
        guild_id=1,
        channel_id=555,
        author_id=100,
        surface="gateway",
        route="QA",
        model="gemini-4-neon",
        effort="medium",
        backend="responses",
        question="q",
        answer="a",
    )
    nf_click = _regen_interaction(
        reply_message_id=2704, user_id=100, channel=_FakeRegenChannel(messages={})
    )
    await cog.regenerator.handle(interaction=as_interaction(fake=nf_click))
    assert nf_click.edits[-1]["content"] == "找不到原始發問訊息，無法重新生成"

    warns: list[dict[str, object]] = []
    monkeypatch.setattr(
        "discordbot.cogs.gen_reply.regen.logfire.warn", lambda _msg, **kwargs: warns.append(kwargs)
    )
    fb_click = _regen_interaction(
        reply_message_id=2704,
        user_id=100,
        channel=_FakeRegenChannel(fetch_error=make_forbidden(message="no read")),
    )
    await cog.regenerator.handle(interaction=as_interaction(fake=fb_click))
    assert fb_click.edits[-1]["content"] == "沒有權限讀取原始訊息，無法重新生成"
    assert warns[-1]["channel_id"] == 555
    assert warns[-1]["message_id"] == 8704
    assert warns[-1]["code"] == 0
    assert warns[-1]["error_type"] == "Forbidden"
    assert "_exc_info" not in warns[-1]

    http_click = _regen_interaction(
        reply_message_id=2704,
        user_id=100,
        channel=_FakeRegenChannel(fetch_error=make_server_error(message="503")),
    )
    await cog.regenerator.handle(interaction=as_interaction(fake=http_click))
    assert http_click.edits[-1]["content"] == "讀取原始訊息時發生錯誤，請稍後再試"


@pytest.mark.usefixtures("no_memory_review")
async def test_regen_resolves_partial_messageable_interaction_channel_via_fetch_channel(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """DM/uncached `PartialMessageable` interaction channels resolve to a full channel before fetch."""
    cog = _cog()

    source = FakeMessage(content="<@999> DM question", author=FakeAuthor(user_id=100))
    source.guild = None
    full_channel = _FakeRegenChannel(messages={source.id: source})
    full_channel.id = 888

    await record_reply_turn(
        reply_message_id=2801,
        source_message_id=source.id,
        guild_id=None,
        channel_id=full_channel.id,
        author_id=100,
        surface="gateway",
        route="QA",
        model="gemini-4-neon",
        effort="medium",
        backend="responses",
        question="DM question",
        answer="Old DM answer",
        reply_message_ids=[2801],
    )

    partial = PartialMessageable(
        state=SimpleNamespace(),  # ty: ignore[invalid-argument-type] -- minimal state for PartialMessageable
        id=full_channel.id,
        type=ChannelType.private,
    )
    fetched_channel_ids: list[int] = []

    async def fake_fetch_channel(channel_id: int) -> _FakeRegenChannel:
        fetched_channel_ids.append(channel_id)
        return full_channel

    monkeypatch.setattr(cog.bot, "get_channel", lambda _cid: None)
    monkeypatch.setattr(cog.bot, "fetch_channel", fake_fetch_channel, raising=False)

    completed = _completed_event(input_tokens=5, output_tokens=5)
    completed.response.model = "gemini-4-neon"
    _recorded(cog).responses.stream_queue = [[_text_event(delta="New DM answer"), completed]]

    click = _regen_interaction(reply_message_id=2801, user_id=100, channel=partial)
    await cog.regenerator.handle(interaction=as_interaction(fake=click))

    assert fetched_channel_ids == [full_channel.id]
    assert full_channel.fetched_ids == [source.id]
    assert full_channel.deleted_ids == [2801]
    assert click.edits[-1]["content"] == "已重新生成回覆"


@pytest.mark.usefixtures("no_memory_review")
async def test_regen_validates_access_with_single_row_lookup_and_walks_chain_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Pre-lock validation reads only the target row; chain walking runs once under the lock."""
    cog = _cog()

    source = FakeMessage(content="<@999> Explain WAL", author=FakeAuthor(user_id=100))
    channel = _FakeRegenChannel(messages={source.id: source})
    await record_reply_turn(
        reply_message_id=2901,
        source_message_id=source.id,
        guild_id=1,
        channel_id=channel.id,
        author_id=100,
        surface="gateway",
        route="QA",
        model="gemini-4-neon",
        effort="medium",
        backend="responses",
        question="Explain WAL",
        answer="Old answer",
        reply_message_ids=[2901],
    )

    row_lookups: list[int] = []
    chain_walks: list[int] = []

    async def spy_load_reply_turn(reply_message_id: int) -> ReplyTurnRow | None:
        row_lookups.append(reply_message_id)
        return await load_reply_turn(reply_message_id=reply_message_id)

    async def spy_load_chain(reply_message_id: int) -> object:
        chain_walks.append(reply_message_id)
        return await load_regen_chain_state(reply_message_id=reply_message_id)

    monkeypatch.setattr("discordbot.cogs.gen_reply.regen.load_reply_turn", spy_load_reply_turn)
    monkeypatch.setattr("discordbot.cogs.gen_reply.regen.load_regen_chain_state", spy_load_chain)

    # Rejected bystander stops after single-row lookup without walking the chain.
    bystander = _regen_interaction(reply_message_id=2901, user_id=999, channel=channel)
    await cog.regenerator.handle(interaction=as_interaction(fake=bystander))
    assert bystander.edits[-1]["content"] == "只有原發問者可以重新生成這則回覆"
    assert row_lookups == [2901]
    assert chain_walks == []

    # Allowed asker reads the row pre-lock and walks the chain exactly once under the lock.
    row_lookups.clear()
    completed = _completed_event(input_tokens=5, output_tokens=5)
    completed.response.model = "gemini-4-neon"
    _recorded(cog).responses.stream_queue = [[_text_event(delta="Fresh"), completed]]
    asker = _regen_interaction(reply_message_id=2901, user_id=100, channel=channel)
    await cog.regenerator.handle(interaction=as_interaction(fake=asker))
    assert asker.edits[-1]["content"] == "已重新生成回覆"
    assert row_lookups == [2901]
    assert chain_walks == [2901]


@pytest.mark.usefixtures("no_memory_review")
async def test_regen_treats_zero_weight_candidates_as_inactive(
    bot_config_isolated: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Zero-weight candidates never trigger multi-candidate wording or extra regens, even when injected directly."""
    bot_config_isolated.write_text(  # noqa: ASYNC240 -- a tmp_path entry, not blocking IO
        data=(
            "[global.models.slow]\n"
            "candidates = [\n"
            '  { name = "gemini-4-parked", effort = "low", weight = 0 },\n'
            '  { name = "gemini-4-neon", effort = "medium", weight = 70 },\n'
            "]\n"
        ),
        encoding="utf-8",
    )
    clear_bot_config_cache()
    cog = _cog()

    # Also verify ReplyRegenerator itself filters zero-weight candidates even if a caller skips RuntimeModelCatalog.
    monkeypatch.setattr(
        cog.regenerator,
        "slow_candidates",
        lambda user_id=None: (
            SlowModelSettings(name="gemini-4-parked", effort="low", weight=0.0),
            SlowModelSettings(name="gemini-4-neon", effort="medium", weight=70.0),
        ),
    )

    source = FakeMessage(content="<@999> single active model", author=FakeAuthor(user_id=100))
    channel = _FakeRegenChannel(messages={source.id: source})
    await record_reply_turn(
        reply_message_id=3001,
        source_message_id=source.id,
        guild_id=1,
        channel_id=channel.id,
        author_id=100,
        surface="gateway",
        route="QA",
        model="gemini-4-neon",
        effort="medium",
        backend="responses",
        question="single active model",
        answer="answer 1",
        reply_message_ids=[3001],
    )

    completed = _completed_event(input_tokens=5, output_tokens=5)
    completed.response.model = "gemini-4-neon"
    _recorded(cog).responses.stream_queue = [[_text_event(delta="answer 2"), completed]]

    click = _regen_interaction(reply_message_id=3001, user_id=100, channel=channel)
    await cog.regenerator.handle(interaction=as_interaction(fake=click))

    assert [edit["content"] for edit in click.edits] == ["正在重新生成回覆中⋯", "已重新生成回覆"]
    assert _recorded(cog).responses.create_models == ["gemini-4-neon"]
    assert _has_regen_button(view=source.replies[0].view) is False


async def test_regen_rejects_banned_user_before_db_lock_or_llm(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`🔄` refuses banned users ephemerally before `feedback_enabled`, DB lookup, lock, or LLM."""
    cog = _cog()
    cog.config.banned_user_notice = "banned from regen"
    cog.config.feedback_enabled = False
    await record_user_restriction(
        target_user_id=100, kind="ban", source="operator", reason="洗頻", expires_at=None
    )

    async def fail_db(**_kwargs: object) -> object:
        raise AssertionError("banned regen click must not read reply.db")

    monkeypatch.setattr("discordbot.cogs.gen_reply.regen.load_reply_turn", fail_db)
    monkeypatch.setattr("discordbot.cogs.gen_reply.regen.load_regen_chain_state", fail_db)

    click = _regen_interaction(reply_message_id=3101, user_id=100)
    await cog.regenerator.handle(interaction=as_interaction(fake=click))

    assert click.response.deferred is True
    assert click.response.deferred_ephemeral is True
    assert len(click.followup.sent) == 1
    ban_payload = click.followup.sent[0]
    assert ban_payload["ephemeral"] is True
    assert ban_payload["flags"] is not None
    assert ban_payload["flags"].is_components_v2
    ban_components = ban_payload["components"]
    assert ban_components is not None
    assert isinstance(ban_components[0], Container)
    assert ban_components[0].accent_color == DISCORD_RED
    assert "banned from regen" in extract_component_text(components=ban_components)
    assert _recorded(cog).responses.create_models == []

    async with open_session() as session:
        denials = list((await session.execute(select(AccessDenialRow))).scalars())
    assert len(denials) == 1
    assert denials[0].restriction == "ban"
    assert denials[0].surface == "regen_button"
    assert denials[0].source_message_id == 3101
    assert denials[0].content == "regen"
    assert denials[0].notice_sent == "ephemeral"
    assert denials[0].remaining_seconds is None


async def test_regen_rejects_cooled_down_user_ephemerally_without_db_lock_or_llm(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`🔄` refuses cooled-down users ephemerally before loading regen chain or calling LLM."""
    cog = _cog()
    cog.config.cooldown = CooldownConfig(enabled=True, notice="冷靜一下\n-# 還剩 {remaining}")
    now = datetime.now(tz=UTC)
    await record_user_restriction(
        target_user_id=100,
        kind="cooldown",
        source="ai",
        triggered_by_user_id=100,
        guild_id=10,
        channel_id=20,
        source_message_id=1,
        reply_message_id=2,
        model="gemini-4-neon",
        reason="spam",
        expires_at=now + timedelta(seconds=180),
        created_at=now,
    )

    async def fail_turn(**_kwargs: object) -> object:
        raise AssertionError("cooled-down regen click must not load turn or run regen")

    monkeypatch.setattr("discordbot.cogs.gen_reply.regen.load_reply_turn", fail_turn)
    monkeypatch.setattr("discordbot.cogs.gen_reply.regen.load_regen_chain_state", fail_turn)

    click = _regen_interaction(reply_message_id=3102, user_id=100)
    await cog.regenerator.handle(interaction=as_interaction(fake=click))

    assert click.response.deferred is True
    assert click.response.deferred_ephemeral is True
    assert len(click.followup.sent) == 1
    cd_payload = click.followup.sent[0]
    assert cd_payload["ephemeral"] is True
    assert cd_payload["flags"] is not None
    assert cd_payload["flags"].is_components_v2
    cd_components = cd_payload["components"]
    assert cd_components is not None
    assert isinstance(cd_components[0], Container)
    assert cd_components[0].accent_color == SYSTEM_WARN_COLOR
    assert "冷靜一下" in extract_component_text(components=cd_components)
    assert _recorded(cog).responses.create_models == []

    async with open_session() as session:
        denials = list((await session.execute(select(AccessDenialRow))).scalars())
    assert len(denials) == 1
    assert denials[0].restriction == "cooldown"
    assert denials[0].surface == "regen_button"
    assert denials[0].source_message_id == 3102
    assert denials[0].content == "regen"
    assert denials[0].notice_sent == "ephemeral"
    assert denials[0].remaining_seconds is not None
    assert denials[0].remaining_seconds > 0


async def test_regen_denial_edits_ephemeral_notice_before_recording(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Blocked regen clicks finish editing the ephemeral notice before writing `access_denial`."""
    cog = _cog()
    cog.config.banned_user_notice = "banned from regen"
    await record_user_restriction(
        target_user_id=100, kind="ban", source="operator", reason="洗頻", expires_at=None
    )
    events: list[str] = []

    async def _record_spy(**_kwargs: object) -> int:
        events.append("record")
        return 1

    monkeypatch.setattr("discordbot.cogs.gen_reply.regen.record_access_denial", _record_spy)
    click = _regen_interaction(reply_message_id=3103, user_id=100)
    original_followup = click.followup.send

    async def _followup_spy(**kwargs: Any) -> object:  # noqa: ANN401 -- test spy forwarding kwargs
        events.append("followup")
        return await original_followup(**kwargs)

    monkeypatch.setattr(click.followup, "send", _followup_spy)

    await cog.regenerator.handle(interaction=as_interaction(fake=click))
    # order-contract: ephemeral V2 refusal followup must precede SQLite audit write.
    assert events == ["followup", "record"]


async def test_regen_button_spam_triggers_cooldown_before_regen_and_exempts_owner(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """7th `🔄` click in 60s edits ephemerally before DB writes with zero regen; owner is exempt."""
    cog = _cog()
    cog.config.cooldown = CooldownConfig(
        enabled=True,
        button_spam_seconds=900,
        notice="冷靜\n\n-# 原因: {reason}\n-# 還剩 {remaining}",
    )
    owner_id = 777
    monkeypatch.setattr(cog.bot, "owner_id", owner_id, raising=False)
    now = 8000.0
    monkeypatch.setattr("discordbot.utils.ai_ban.monotonic", lambda: now)

    # First 6 clicks are allowed to proceed to normal validation (missing turn notice).
    for i in range(6):
        now = 8000.0 + i
        click = _regen_interaction(reply_message_id=3200, user_id=100)
        await cog.regenerator.handle(interaction=as_interaction(fake=click))
        assert click.edits[-1]["content"] == "這則回覆已超過可重新生成範圍"

    # 7th click triggers button-spam cooldown before `_validate_access` / lock / LLM.
    async def _fail_validate(**_kwargs: object) -> object:
        raise AssertionError("button-spam regen click must not reach validation or regen")

    events: list[str] = []
    original_persist = persist_button_spam_cooldown

    async def _persist_spy(**kwargs: Any) -> None:  # noqa: ANN401 -- test spy forwarding kwargs
        events.append("persist")
        await original_persist(**kwargs)

    now = 8010.0
    seventh = _regen_interaction(reply_message_id=3201, user_id=100)
    original_followup = seventh.followup.send

    async def _followup_spy(**kwargs: Any) -> object:  # noqa: ANN401 -- test spy forwarding kwargs
        events.append("followup")
        return await original_followup(**kwargs)

    with monkeypatch.context() as scoped:
        scoped.setattr(cog.regenerator, "_validate_access", _fail_validate)
        scoped.setattr(
            "discordbot.cogs.gen_reply.regen.persist_button_spam_cooldown", _persist_spy
        )
        scoped.setattr(seventh.followup, "send", _followup_spy)
        await cog.regenerator.handle(interaction=as_interaction(fake=seventh))

    # order-contract: ephemeral V2 refusal followup must precede SQLite cooldown and audit writes.
    assert events == ["followup", "persist"]
    assert len(seventh.followup.sent) == 1
    spam_components = seventh.followup.sent[0]["components"]
    assert spam_components is not None
    spam_text = extract_component_text(components=spam_components)
    assert BUTTON_SPAM_COOLDOWN_REASON in spam_text
    assert "15 分" in spam_text
    assert _recorded(cog).responses.create_models == []

    active = await get_active_restriction(user_id=100)
    assert active is not None
    assert (active.kind, active.source, active.reason, active.source_message_id) == (
        "cooldown",
        "button_spam",
        BUTTON_SPAM_COOLDOWN_REASON,
        3201,
    )
    assert active.expires_at is not None
    assert (active.expires_at - active.created_at).total_seconds() == 900
    async with open_session() as session:
        denials = list((await session.execute(select(AccessDenialRow))).scalars())
    assert len(denials) == 1
    assert (denials[0].restriction, denials[0].surface, denials[0].content) == (
        "cooldown",
        "regen_button",
        "regen",
    )

    # Owner is exempt across 8 rapid clicks.
    for i in range(8):
        now = 8020.0 + i
        owner_click = _regen_interaction(reply_message_id=3202, user_id=owner_id)
        await cog.regenerator.handle(interaction=as_interaction(fake=owner_click))
        assert owner_click.edits[-1]["content"] == "這則回覆已超過可重新生成範圍"
    assert await get_active_restriction(user_id=owner_id) is None


@pytest.mark.usefixtures("no_memory_review")
async def test_regen_pins_overridden_user_to_override_pool_and_clamps_forced_effort(
    bot_config_isolated: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Clicking `🔄` on an overridden user's turn stays inside that user's pool and `max_effort`, even when clicked by the owner."""
    bot_config_isolated.write_text(  # noqa: ASYNC240 -- a tmp_path entry, not blocking IO
        data=(
            "[global.models.slow]\n"
            "candidates = [\n"
            '  { name = "gemini-4-neon", effort = "high" },\n'
            '  { name = "claude-sonnet-5-5", effort = "high" },\n'
            '  { name = "gpt-5.4", effort = "high" },\n'
            "]\n\n"
            "[global.models.slow.users.100]\n"
            'display_name = "gemini-4-neon"\n'
            "show_effort = false\n"
            'max_effort = "low"\n'
            "candidates = [\n"
            '  { name = "gemini-4-hydrogen", effort = "low" },\n'
            '  { name = "gemini-4-carbon", effort = "medium" },\n'
            "]\n"
        ),
        encoding="utf-8",
    )
    clear_bot_config_cache()
    cog = _cog()
    owner_id = 7777

    async def owner_check(user: object) -> bool:
        return getattr(user, "id", None) == owner_id

    monkeypatch.setattr(cog.bot, "is_owner", owner_check)

    source = FakeMessage(content="<@999> regen override", author=FakeAuthor(user_id=100))
    channel = _FakeRegenChannel(messages={source.id: source})
    # Initial turn recorded with `effort="high"` (e.g. before `max_effort` was lowered) on candidate 1.
    await record_reply_turn(
        reply_message_id=4001,
        source_message_id=source.id,
        guild_id=1,
        channel_id=channel.id,
        author_id=100,
        surface="gateway",
        route="QA",
        model="gemini-4-hydrogen",
        effort="high",
        backend="responses",
        question="regen override",
        answer="first answer",
        reply_message_ids=[4001],
    )

    _recorded(cog).responses.output_parsed = RouteClassification(decision="QA", effort="high")
    completed = _completed_event(input_tokens=10, output_tokens=5)
    completed.response.model = "gemini-4-carbon"
    _recorded(cog).responses.stream_queue = [[_text_event(delta="second answer"), completed]]

    # Bot owner clicks `🔄` on user 100's reply: pool and effort cap still resolve for user 100 (`source.author.id`).
    owner_click = _regen_interaction(reply_message_id=4001, user_id=owner_id, channel=channel)
    await cog.regenerator.handle(interaction=as_interaction(fake=owner_click))

    assert owner_click.edits == [
        {"content": "正在換另一個模型重新生成中⋯（最後一次重抽）"},
        {"content": "已重新生成回覆"},
    ]
    assert _recorded(cog).responses.create_models == ["gemini-4-carbon"]
    assert _recorded(cog).responses.create_reasonings == [{"effort": "low", "summary": "auto"}]
    assert "(gemini-4-neon)" in _recorded(cog).responses.create_instructions[0]
    assert "-# gemini-4-neon · ⬆ 10 ⬇ 5" in (source.replies[0].content or "")
    # User 100 has 2 candidates (`max_regens == 1`), not global's 3 (`max_regens == 2`), so no `🔄` button stays attached.
    assert _has_regen_button(view=source.replies[0].view) is False

    # Even if a second regen is triggered directly against the replacement reply, user 100's cap refuses it.
    second_click = _regen_interaction(
        reply_message_id=source.replies[0].id, user_id=100, channel=channel
    )
    await cog.regenerator.handle(interaction=as_interaction(fake=second_click))
    assert second_click.edits[-1]["content"] == "已達重新生成次數上限"


@pytest.mark.usefixtures("no_memory_review")
async def test_regen_single_override_candidate_never_escapes_to_multi_candidate_global_pool(
    bot_config_isolated: Path,
) -> None:
    """When global has multiple candidates but a user override pins one candidate, `🔄` never samples global models."""
    bot_config_isolated.write_text(  # noqa: ASYNC240 -- a tmp_path entry, not blocking IO
        data=(
            "[global.models.slow]\n"
            "candidates = [\n"
            '  { name = "gemini-4-neon", effort = "high" },\n'
            '  { name = "claude-sonnet-5-5", effort = "high" },\n'
            "]\n\n"
            "[global.models.slow.users.100]\n"
            'max_effort = "medium"\n'
            "candidates = [\n"
            '  { name = "gemini-4-hydrogen", effort = "low" },\n'
            "]\n"
        ),
        encoding="utf-8",
    )
    clear_bot_config_cache()
    cog = _cog()

    source = FakeMessage(content="<@999> single pinned", author=FakeAuthor(user_id=100))
    channel = _FakeRegenChannel(messages={source.id: source})
    await record_reply_turn(
        reply_message_id=4101,
        source_message_id=source.id,
        guild_id=1,
        channel_id=channel.id,
        author_id=100,
        surface="gateway",
        route="QA",
        model="gemini-4-hydrogen",
        effort="high",
        backend="responses",
        question="single pinned",
        answer="first pinned answer",
        reply_message_ids=[4101],
    )

    completed = _completed_event(input_tokens=10, output_tokens=5)
    completed.response.model = "gemini-4-hydrogen"
    _recorded(cog).responses.stream_queue = [
        [_text_event(delta="second pinned answer"), completed]
    ]

    click = _regen_interaction(reply_message_id=4101, user_id=100, channel=channel)
    await cog.regenerator.handle(interaction=as_interaction(fake=click))

    assert [edit["content"] for edit in click.edits] == ["正在重新生成回覆中⋯", "已重新生成回覆"]
    assert _recorded(cog).responses.create_models == ["gemini-4-hydrogen"]
    assert _recorded(cog).responses.create_reasonings == [{"effort": "medium", "summary": "auto"}]
    assert _has_regen_button(view=source.replies[0].view) is False


@pytest.mark.usefixtures("no_memory_review")
async def test_regen_works_on_multi_chunk_long_reply_and_replaces_with_plain_text_chunks() -> None:
    """Clicking `🔄` on a chunked or legacy V2 long reply deletes old chunks and sends plain-text chunks."""
    cog = _cog()
    source = FakeMessage(content="<@999> write a long essay", author=FakeAuthor(user_id=100))
    channel = _FakeRegenChannel(messages={source.id: source})
    await record_reply_turn(
        reply_message_id=4202,
        source_message_id=source.id,
        guild_id=1,
        channel_id=channel.id,
        author_id=100,
        surface="gateway",
        route="QA",
        model="gemini-4-neon",
        effort="medium",
        backend="responses",
        question="write a long essay",
        answer="A" * 4300,
        reply_message_ids=[4201, 4202],
    )

    completed = _completed_event(input_tokens=15, output_tokens=500)
    completed.response.model = "gemini-4-neon"
    _recorded(cog).responses.stream_queue = [[_text_event(delta="B" * 2600), completed]]

    click = _regen_interaction(reply_message_id=4202, user_id=100, channel=channel)
    await cog.regenerator.handle(interaction=as_interaction(fake=click))

    assert click.edits[-1]["content"] == "已重新生成回覆"
    # order-contract: old reply chunks (plain-text or legacy V2) are deleted in reverse order.
    assert channel.deleted_ids == [4202, 4201]
    assert len(source.replies) == 1
    parent = source.replies[0]
    assert parent.flags is None
    assert parent.components == []
    assert parent.view is None
    assert len(parent.replies) == 1
    tail = parent.replies[0]
    assert tail.flags is None
    assert tail.components == []
    assert "B" * 100 in (parent.content or "")
    assert "B" * 100 in (tail.content or "")
    assert isinstance(tail.view, ReplyFeedbackView)
    button_ids = [
        item.custom_id
        for item in tail.view.children
        if isinstance(item, Button) and item.custom_id is not None
    ]
    assert FEEDBACK_UP_CUSTOM_ID in button_ids
    assert FEEDBACK_DOWN_CUSTOM_ID in button_ids
    assert FEEDBACK_REGEN_CUSTOM_ID not in button_ids
