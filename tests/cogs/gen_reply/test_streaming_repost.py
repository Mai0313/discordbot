"""Tests for moving a buried thinking preview below newer channel messages."""

from __future__ import annotations

from types import SimpleNamespace
from typing import TYPE_CHECKING, cast
import asyncio
from datetime import UTC, datetime

import pytest

from discordbot.utils.llm_transcript import USAGE_FOOTER_RE
from discordbot.cogs.gen_reply.surface import TurnSurface, ScheduledTurnTrigger
from discordbot.cogs.gen_reply.streaming import ResponseStreamer, stream_answer
from discordbot.cogs.gen_reply.feedback_views import (
    FEEDBACK_UP_CUSTOM_ID,
    FEEDBACK_DOWN_CUSTOM_ID,
    ReplyFeedbackView,
)

from tests.helpers.casting import (
    as_message,
    make_forbidden,
    make_not_found,
    make_server_error,
    make_invalid_form_body,
)
from tests.helpers.reply_fakes import (
    FakeReply,
    FakeMessage,
    _streamer,
    _text_event,
    _completed_event,
)
from tests.helpers.link_sources import hosting_off_planner
from tests.helpers.logfire_capture import capture_logs

if TYPE_CHECKING:
    from collections.abc import AsyncIterator

    import nextcord
    from openai.types.responses import ResponseStreamEvent


async def _show_thinking(streamer: ResponseStreamer, message: FakeMessage) -> FakeReply:
    """Posts the thinking preview and returns the message it landed on."""
    streamer.reasoning_content = "weighing both options"
    await streamer._write_preview_snapshot()
    return message.replies[-1] if message.replies else message.channel.sent[-1]


async def _start_answer(streamer: ResponseStreamer, text: str = "the answer") -> None:
    """Writes the first answer snapshot, as the cadence editor does once content starts."""
    streamer.content_started = True
    streamer.stored_content = text
    await streamer._write_preview_snapshot()


async def test_a_buried_preview_moves_to_the_bottom_when_the_answer_starts() -> None:
    """The answer goes out as a fresh reply first, then the buried preview is deleted."""
    message = FakeMessage()
    streamer = _streamer(message=message, repost_buried_preview=True)
    preview = await _show_thinking(streamer=streamer, message=message)
    message.channel.last_message_id = preview.id + 1

    await _start_answer(streamer=streamer)

    assert len(message.replies) == 2
    fresh = message.replies[1]
    assert fresh.content == "the answer"
    assert streamer.reply is as_message(fake=fresh)
    assert preview.deleted
    assert preview.edits == []

    # Later snapshots keep editing the fresh reply and never repost again.
    message.channel.last_message_id = fresh.id + 1
    streamer.stored_content = "the answer, continued"
    await streamer._write_preview_snapshot()
    assert len(message.replies) == 2
    assert fresh.content == "the answer, continued"


@pytest.mark.parametrize(
    ("last_message_offset", "repost_buried_preview"),
    [
        pytest.param(None, True, id="nothing-cached"),
        pytest.param(0, True, id="preview-is-newest"),
        pytest.param(-1, True, id="preview-not-yet-cached"),
        pytest.param(1, False, id="regen-or-persona"),
    ],
)
async def test_a_preview_stays_in_place_unless_newer_messages_bury_it(
    last_message_offset: int | None, repost_buried_preview: bool
) -> None:
    """Nobody spoke after the preview, the gateway has not cached it yet, or the turn opted out."""
    message = FakeMessage()
    streamer = _streamer(message=message, repost_buried_preview=repost_buried_preview)
    preview = await _show_thinking(streamer=streamer, message=message)
    if last_message_offset is not None:
        message.channel.last_message_id = preview.id + last_message_offset

    await _start_answer(streamer=streamer)

    assert len(message.replies) == 1
    assert preview.content == "the answer"
    assert not preview.deleted


async def test_a_buried_preview_still_thinking_stays_in_place() -> None:
    """Only the answer's arrival moves the preview; more thinking keeps editing it."""
    message = FakeMessage()
    streamer = _streamer(message=message, repost_buried_preview=True)
    preview = await _show_thinking(streamer=streamer, message=message)
    message.channel.last_message_id = preview.id + 1

    streamer.reasoning_content = "weighing both options\nleaning towards the second"
    await streamer._write_preview_snapshot()

    assert len(message.replies) == 1
    assert "leaning towards the second" in cast("str", preview.content)


async def test_a_dm_preview_is_never_reposted() -> None:
    """A DM has no crowd to bury the preview, so the answer edits it in place."""
    message = FakeMessage()
    message.guild = None
    streamer = _streamer(message=message, repost_buried_preview=True)
    preview = await _show_thinking(streamer=streamer, message=message)
    message.channel.last_message_id = preview.id + 1

    await _start_answer(streamer=streamer)

    assert len(message.replies) == 1
    assert preview.content == "the answer"


async def test_a_scheduled_preview_is_never_reposted() -> None:
    """A scheduled turn posts unparented and keeps its one message."""
    message = FakeMessage()
    typed_message = as_message(fake=message)
    streamer = ResponseStreamer(
        message=typed_message,
        surface=TurnSurface.for_scheduled(
            message=typed_message,
            trigger=ScheduledTurnTrigger(
                task_id=1,
                owner_id=2,
                schedule_summary="daily at 09:00",
                scheduled_for=datetime(year=2026, month=12, day=21, hour=9, tzinfo=UTC),
            ),
            guild_id=1,
            is_direct_message=False,
        ),
        repost_buried_preview=True,
        media_delivery=hosting_off_planner(),
    )
    preview = await _show_thinking(streamer=streamer, message=message)
    message.channel.last_message_id = preview.id + 1

    await _start_answer(streamer=streamer)

    assert message.channel.sent == [preview]
    assert preview.content == "the answer"


async def test_an_answer_with_no_thinking_preview_is_never_reposted() -> None:
    """A reply whose first write was already the answer stays where it landed."""
    message = FakeMessage()
    streamer = _streamer(message=message, repost_buried_preview=True)
    await _start_answer(streamer=streamer)
    first = message.replies[0]
    message.channel.last_message_id = first.id + 1

    streamer.stored_content = "the answer, continued"
    await streamer._write_preview_snapshot()

    assert len(message.replies) == 1
    assert first.content == "the answer, continued"


@pytest.mark.parametrize(
    "failure", [make_forbidden(), make_server_error()], ids=["forbidden", "server-error"]
)
async def test_a_refused_repost_falls_back_to_editing_the_preview(
    monkeypatch: pytest.MonkeyPatch, failure: nextcord.HTTPException
) -> None:
    """The answer is never lost: a refused send leaves it on the old preview, which stays."""
    warned = capture_logs(monkeypatch=monkeypatch, level="warn")
    message = FakeMessage()
    streamer = _streamer(message=message, repost_buried_preview=True)
    preview = await _show_thinking(streamer=streamer, message=message)
    message.channel.last_message_id = preview.id + 1
    message.reply_error = failure

    await _start_answer(streamer=streamer)

    assert len(message.replies) == 1
    assert preview.content == "the answer"
    assert not preview.deleted
    assert streamer.reply is as_message(fake=preview)
    assert [text for text, _ in warned] == [
        "Could not repost the buried preview; editing it in place"
    ]


async def test_a_deleted_source_reposts_unparented() -> None:
    """A source message deleted mid-think still gets the answer below the newer messages."""
    message = FakeMessage()
    streamer = _streamer(message=message, repost_buried_preview=True)
    preview = await _show_thinking(streamer=streamer, message=message)
    message.channel.last_message_id = preview.id + 1
    message.reply_error = make_invalid_form_body()

    await _start_answer(streamer=streamer)

    assert len(message.channel.sent) == 1
    assert message.channel.sent[0].content == "the answer"
    assert streamer.reply is as_message(fake=message.channel.sent[0])
    assert preview.deleted


@pytest.mark.parametrize(
    ("failure", "expected_warnings"),
    [
        pytest.param(make_not_found(), [], id="already-gone"),
        pytest.param(
            make_forbidden(), ["Could not delete the buried thinking preview"], id="forbidden"
        ),
    ],
)
async def test_a_failed_preview_delete_never_fails_the_turn(
    monkeypatch: pytest.MonkeyPatch, failure: nextcord.HTTPException, expected_warnings: list[str]
) -> None:
    """A preview someone already deleted is silent; a refused delete is a warning."""
    warned = capture_logs(monkeypatch=monkeypatch, level="warn")
    message = FakeMessage()
    streamer = _streamer(message=message, repost_buried_preview=True)
    preview = await _show_thinking(streamer=streamer, message=message)
    message.channel.last_message_id = preview.id + 1
    preview.delete_error = failure

    await _start_answer(streamer=streamer)

    assert streamer.reply is as_message(fake=message.replies[1])
    assert message.replies[1].content == "the answer"
    assert [text for text, _ in warned] == expected_warnings


async def test_the_final_write_reposts_a_preview_no_answer_snapshot_reached() -> None:
    """An answer that finished between editor ticks lands, with its buttons, on the fresh reply."""
    message = FakeMessage()
    view = ReplyFeedbackView(allow_regen=False)
    streamer = _streamer(message=message, repost_buried_preview=True, feedback_view=view)
    preview = await _show_thinking(streamer=streamer, message=message)
    message.channel.last_message_id = preview.id + 1
    streamer.content_started = True
    streamer.stored_content = "the whole answer"

    result = await streamer.finalize_reply()

    fresh = message.replies[1]
    assert preview.deleted
    assert fresh.view is view
    assert fresh.content == result
    assert USAGE_FOOTER_RE.sub("", result) == "the whole answer"
    assert streamer.reply_messages == [as_message(fake=fresh)]
    assert streamer.last_reply is as_message(fake=fresh)


async def test_a_streamed_turn_moves_its_buried_preview_and_finishes_on_the_fresh_reply() -> None:
    """Across a retry, the reply the answer, footer and overflow land on is the fresh one."""
    message = FakeMessage()
    view = ReplyFeedbackView(allow_regen=False)
    streamer = _streamer(
        message=message,
        repost_buried_preview=True,
        feedback_view=view,
        preview_interval_seconds=0.01,
    )
    opened = 0
    long_answer = "word " * 900

    async def first_attempt() -> AsyncIterator[SimpleNamespace]:
        yield SimpleNamespace(type="response.reasoning_summary_text.delta", delta="thinking")
        await asyncio.sleep(0.05)
        yield SimpleNamespace(
            type="response.failed",
            response=SimpleNamespace(
                model="m",
                usage=None,
                error=SimpleNamespace(code="server_error", message="503 overloaded"),
            ),
        )

    async def second_attempt() -> AsyncIterator[SimpleNamespace]:
        yield SimpleNamespace(type="response.reasoning_summary_text.delta", delta="again")
        await asyncio.sleep(0.05)
        # Someone speaks while the bot is still thinking.
        message.channel.last_message_id = message.replies[0].id + 1
        yield _text_event(delta=long_answer)
        await asyncio.sleep(0.05)
        yield _completed_event(input_tokens=10, output_tokens=5)

    async def open_stream() -> AsyncIterator[ResponseStreamEvent]:
        nonlocal opened
        opened += 1
        events = first_attempt() if opened == 1 else second_attempt()
        return cast("AsyncIterator[ResponseStreamEvent]", events)

    await stream_answer(streamer=streamer, open_stream=open_stream)

    assert opened == 2
    # 1) Thinking preview is buried and replaced by a fresh plain-text streaming preview;
    # 2) At finalization (> 2,000 chars), the streaming preview upgrades to a chained V2 card.
    thinking_preview, stream_preview, v2_parent = message.replies
    assert thinking_preview.deleted
    assert stream_preview.deleted
    assert not v2_parent.deleted
    assert v2_parent.flags is not None
    assert v2_parent.flags.is_components_v2
    assert streamer.reply is as_message(fake=v2_parent)
    assert streamer.reply_messages[0] is as_message(fake=v2_parent)
    assert len(streamer.reply_messages) == 2
    assert v2_parent.replies == [streamer.reply_messages[1]]
    assert streamer.last_reply is streamer.reply_messages[1]
    tail = v2_parent.replies[0]
    assert tail.flags is not None
    assert tail.flags.is_components_v2
    tail_serialized = str([component.to_dict() for component in tail.components])
    assert FEEDBACK_UP_CUSTOM_ID in tail_serialized
    assert FEEDBACK_DOWN_CUSTOM_ID in tail_serialized


async def test_a_streamed_turn_with_nobody_speaking_keeps_one_reply() -> None:
    """With no newer message, the answer replaces the preview in place as before."""
    message = FakeMessage()
    streamer = _streamer(
        message=message, repost_buried_preview=True, preview_interval_seconds=0.01
    )

    async def events() -> AsyncIterator[SimpleNamespace]:
        yield SimpleNamespace(type="response.reasoning_summary_text.delta", delta="thinking")
        await asyncio.sleep(0.05)
        message.channel.last_message_id = message.replies[0].id
        yield _text_event(delta="answer")
        yield _completed_event(input_tokens=1, output_tokens=1)

    async def open_stream() -> AsyncIterator[ResponseStreamEvent]:
        return cast("AsyncIterator[ResponseStreamEvent]", events())

    await stream_answer(streamer=streamer, open_stream=open_stream)

    assert len(message.replies) == 1
    assert not message.replies[0].deleted
    assert streamer.reply is as_message(fake=message.replies[0])
