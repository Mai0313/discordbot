"""Tests for the research progress streamer: V2 progress card, legacy resume, and cleanup."""

from types import SimpleNamespace
from typing import TYPE_CHECKING, NoReturn, cast
import asyncio

import pytest
from nextcord import Thread, Message, MessageFlags, AllowedMentions
from nextcord.components import Separator, TextDisplay

from discordbot.cogs.research import streaming as research_streaming
from discordbot.typings.colors import NEUTRAL_BLUE
from discordbot.utils.discord_embeds import DISCORD_MESSAGE_LIMIT
from discordbot.cogs.research.streaming import (
    RESEARCHING_PREFIX,
    DISCORD_V2_TEXT_LIMIT,
    V2_RESEARCHING_HEADING,
    StaticV2View,
    ResearchProgressStreamer,
    dismiss_status_message,
    build_progress_container,
    is_research_status_message,
)

from tests.helpers.casting import (
    as_message,
    make_forbidden,
    make_not_found,
    make_server_error,
    as_interaction_event_stream,
)
from tests.helpers.research import (
    _v2_text,
    _as_event,
    _RunStatus,
    _RunThread,
    _FakeStream,
    _v2_container,
    _FakeV2Message,
    _created_event,
    _thought_event,
)
from tests.helpers.discord_mocks import FakeDiscordMessage
from tests.helpers.logfire_capture import capture_logs

if TYPE_CHECKING:
    from nextcord import TextChannel
    from nextcord.state import ConnectionState
    from nextcord.components import Container


def _container_text(container: "Container") -> str:
    return "\n\n".join(
        child.content for child in container.components if isinstance(child, TextDisplay)
    )


def test_streamer_feed_accumulates_only_thought_summaries() -> None:
    streamer = ResearchProgressStreamer(status=None, label="Antigravity")
    streamer._feed(event=_as_event(_thought_event("searching...")))
    text_delta = SimpleNamespace(
        event_type="step.delta", event_id="x", delta=SimpleNamespace(type="text", text="body")
    )
    streamer._feed(
        event=_as_event(text_delta)
    )  # report text is delivered separately, not reasoning
    streamer._feed(event=_as_event(_created_event()))  # non-delta events are ignored
    assert streamer.reasoning == "searching..."


def test_build_progress_container_renders_v2_card_windows_and_escapes_mentions() -> None:
    empty = build_progress_container(label="Antigravity", elapsed_seconds=0, reasoning="")
    assert empty.accent_color == NEUTRAL_BLUE
    assert isinstance(empty.components[0], TextDisplay)
    assert isinstance(empty.components[1], Separator)
    assert isinstance(empty.components[2], TextDisplay)
    assert empty.components[0].content.startswith(f"{V2_RESEARCHING_HEADING} · Antigravity")
    assert "0m00s" in empty.components[0].content
    assert empty.components[2].content.startswith("> -# ")

    card = build_progress_container(
        label="Antigravity",
        elapsed_seconds=134,
        reasoning="first line\n@everyone please\nlast line",
    )
    rendered = _container_text(container=card)
    assert "2m14s" in rendered
    assert "@everyone" not in rendered  # agent text is escaped so thinking can never ping
    assert "> -# last line" in rendered

    # Long thinking is windowed by character tail and per-line budget well under Discord's 4000 cap.
    lines = [f"t{index:03d}" for index in range(500)]
    long_reasoning = "\n".join(["oldest thought", *lines])
    long_card = build_progress_container(
        label="Antigravity", elapsed_seconds=65, reasoning=long_reasoning
    )
    long_text = _container_text(container=long_card)
    assert "oldest thought" not in long_text
    assert f"> -# {lines[-1]}" in long_text
    assert len(long_text) <= DISCORD_V2_TEXT_LIMIT
    assert 0 < long_text.count("> -# ") < len(long_reasoning[-1500:].splitlines())


def test_streamer_legacy_preview_windows_and_escapes_mentions() -> None:
    streamer = ResearchProgressStreamer(status=None, label="Antigravity")
    streamer.reasoning = "first line\n@everyone please\nlast line"
    preview = streamer._render_legacy_preview()
    assert preview.startswith(RESEARCHING_PREFIX)
    assert "@everyone" not in preview
    assert "last line" in preview

    lines = [f"t{index:03d}" for index in range(500)]
    streamer.reasoning = "\n".join(["oldest thought", *lines])
    preview = streamer._render_legacy_preview()
    assert "oldest thought" not in preview
    assert lines[-1] in preview
    assert len(preview) <= DISCORD_MESSAGE_LIMIT
    assert 0 < preview.count("\n-# ") < len(streamer.reasoning[-1500:].splitlines())


async def test_streamer_write_snapshot_edits_v2_status_and_skips_unchanged(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        target=research_streaming, name="time", value=SimpleNamespace(monotonic=lambda: 100.0)
    )
    thread = _RunThread()
    status = _RunStatus(thread=thread, flags=MessageFlags(is_components_v2=True))
    streamer = ResearchProgressStreamer(
        status=status, label="Antigravity", reasoning="thinking", started_at=100.0
    )

    await streamer._write_preview_snapshot()
    assert len(thread.writes) == 1
    first = thread.writes[0]
    assert "content" not in first
    assert cast("AllowedMentions", first["allowed_mentions"]).everyone is False
    assert _v2_container(write=first).accent_color == NEUTRAL_BLUE
    assert "> -# thinking" in _v2_text(write=first)
    view = cast("StaticV2View", first["view"])
    assert view.prevent_update is False
    assert view.to_components()[0]["type"] == 17

    # Identical snapshot is a no-op, so the editor never spams edits.
    await streamer._write_preview_snapshot()
    assert len(thread.writes) == 1

    streamer.reasoning += " more"
    await streamer._write_preview_snapshot()
    assert len(thread.writes) == 2
    assert "> -# thinking more" in _v2_text(write=thread.writes[1])


async def test_streamer_write_snapshot_keeps_legacy_plain_text_for_resumed_non_v2_status(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Discord forbids editing a legacy non-V2 message into V2, so resumed legacy stays text."""
    monkeypatch.setattr(
        target=research_streaming, name="time", value=SimpleNamespace(monotonic=lambda: 100.0)
    )
    thread = _RunThread()
    legacy_status = _RunStatus(thread=thread, flags=MessageFlags())
    streamer = ResearchProgressStreamer(
        status=legacy_status, label="Antigravity", reasoning="thinking", started_at=100.0
    )

    await streamer._write_preview_snapshot()
    assert len(thread.writes) == 1
    assert "view" not in thread.writes[0]
    assert str(thread.writes[0]["content"]).startswith(RESEARCHING_PREFIX)
    assert "-# thinking" in str(thread.writes[0]["content"])

    await streamer._write_preview_snapshot()
    assert len(thread.writes) == 1


def test_is_research_status_message_detects_both_v2_and_legacy_cards() -> None:
    # Real nextcord.Message parsed from gateway JSON with IS_COMPONENTS_V2 flag + Container.
    container = build_progress_container(label="Antigravity", elapsed_seconds=12)
    state = SimpleNamespace(
        self_id=999,
        user=None,
        _get_guild=lambda _gid: None,
        store_user=lambda d: SimpleNamespace(id=int(d["id"])),
        http=None,
    )
    raw_v2 = Message(
        state=cast("ConnectionState", state),
        channel=cast("TextChannel", SimpleNamespace(id=1, guild=None)),
        data={
            "id": "100",
            "channel_id": "1",
            "author": {"id": "999", "username": "bot", "discriminator": "0", "avatar": None},
            "content": "",
            "timestamp": "2026-12-18T00:00:00+00:00",
            "edited_timestamp": None,
            "tts": False,
            "mention_everyone": False,
            "mentions": [],
            "mention_roles": [],
            "attachments": [],
            "embeds": [],
            "pinned": False,
            "type": 0,
            "flags": MessageFlags(is_components_v2=True).value,
            "components": [container.to_dict()],
        },
    )
    assert is_research_status_message(message=raw_v2) is True

    # Legacy plain-text status message.
    legacy = FakeDiscordMessage(content=f"{RESEARCHING_PREFIX} (Antigravity, 5m00s)")
    assert is_research_status_message(message=as_message(fake=legacy)) is True

    # Non-status messages: legacy failure, normal text, and completed V2 card.
    legacy_failed = FakeDiscordMessage(content="-# Research failed (Antigravity)")
    assert is_research_status_message(message=as_message(fake=legacy_failed)) is False

    completed_v2 = _FakeV2Message(
        components=[
            research_streaming._build_terminal_status_container(label="Antigravity", failed=False)
        ]
    )
    assert is_research_status_message(message=as_message(fake=completed_v2)) is False


async def test_dismiss_status_message_falls_back_to_same_format_edit_on_5xx(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """If deleting fails transiently, fallback edit preserves the message's V2 or legacy mode."""
    warns = capture_logs(monkeypatch=monkeypatch, level="warn")
    thread = _RunThread()

    class _DeleteFailsStatus:
        def __init__(self, v2: bool) -> None:
            self.flags = MessageFlags(is_components_v2=v2)
            self.edits: list[dict[str, object]] = []

        async def delete(self) -> NoReturn:
            raise make_server_error()

        async def edit(self, **kwargs: object) -> None:
            self.edits.append(kwargs)

    v2_status = _DeleteFailsStatus(v2=True)
    await dismiss_status_message(
        status=as_message(fake=v2_status),
        thread=cast("Thread", thread),
        label="Antigravity",
        failed=True,
    )
    assert len(v2_status.edits) == 1
    assert "content" not in v2_status.edits[0]
    assert "深度研究已終止" in _v2_text(write=v2_status.edits[0])

    legacy_status = _DeleteFailsStatus(v2=False)
    await dismiss_status_message(
        status=as_message(fake=legacy_status),
        thread=cast("Thread", thread),
        label="Antigravity",
        failed=True,
    )
    assert len(legacy_status.edits) == 1
    assert "view" not in legacy_status.edits[0]
    assert legacy_status.edits[0]["content"] == "-# Research failed (Antigravity)"
    assert len(warns) == 2


async def test_dismiss_status_message_swallows_not_found_and_warns_forbidden(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    warns = capture_logs(monkeypatch=monkeypatch, level="warn")
    thread = _RunThread()

    class _StatusWithError:
        flags = MessageFlags(is_components_v2=True)

        def __init__(self, error: Exception) -> None:
            self.error = error
            self.edited = False

        async def delete(self) -> NoReturn:
            raise self.error

        async def edit(self, **_kwargs: object) -> None:
            self.edited = True

    gone = _StatusWithError(error=make_not_found(message="Unknown Message"))
    await dismiss_status_message(
        status=as_message(fake=gone), thread=cast("Thread", thread), label="Antigravity"
    )
    assert gone.edited is False
    assert warns == []

    refused = _StatusWithError(error=make_forbidden(message="Missing Access"))
    await dismiss_status_message(
        status=as_message(fake=refused), thread=cast("Thread", thread), label="Antigravity"
    )
    assert refused.edited is False
    assert [fields for _, fields in warns] == [
        {"thread_id": thread.id, "code": 0, "error_type": "Forbidden"}
    ]


async def test_streamer_stream_accumulates_and_stops_editor_cleanly() -> None:
    status = _RunStatus(thread=_RunThread(), flags=MessageFlags(is_components_v2=True))
    streamer = ResearchProgressStreamer(
        status=status, label="Antigravity", preview_interval_seconds=0.01
    )
    await streamer.stream(
        events=as_interaction_event_stream(
            fake=_FakeStream([_thought_event("aaa"), _thought_event("bbb")])
        )
    )
    assert streamer.reasoning == "aaabbb"
    assert streamer._editor is not None
    assert not streamer._editor.is_running  # the cadence editor is always stopped in finally


class _FailingStatusMessage:
    """A status message every edit of which fails with `error`, counting the attempts."""

    id = 7
    flags = MessageFlags(is_components_v2=True)

    def __init__(self, error: Exception, attempts_seen: int = 1) -> None:
        """Initializes the failure and the attempt count that sets `seen`."""
        self.error = error
        self.attempts = 0
        self.attempts_seen = attempts_seen
        self.seen = asyncio.Event()

    async def edit(self, **_kwargs: object) -> NoReturn:
        """Fails the edit the way Discord does."""
        self.attempts += 1
        if self.attempts >= self.attempts_seen:
            self.seen.set()
        raise self.error


@pytest.mark.parametrize(
    ("failure", "level"),
    [(make_not_found(message="Unknown Message"), "info"), (make_forbidden(), "warn")],
    ids=["status_deleted", "shut_out"],
)
async def test_a_status_message_that_can_no_longer_be_edited_stops_the_preview(
    monkeypatch: pytest.MonkeyPatch, failure: Exception, level: str
) -> None:
    """Neither failure clears on a retry, so the editor stops at once and says why, untraced."""
    status = _FailingStatusMessage(error=failure)
    streamer = ResearchProgressStreamer(
        status=status, label="Antigravity", reasoning="thinking", preview_interval_seconds=0.01
    )
    records = {
        name: capture_logs(monkeypatch=monkeypatch, level=name) for name in ("info", "warn")
    }

    editor = streamer._preview_editor()
    assert editor is not None
    await asyncio.wait_for(editor.run(), timeout=5)

    assert status.attempts == 1
    assert [(name, fields) for name, found in records.items() for _, fields in found] == [
        (level, {"message_id": 7})
    ]


async def test_a_failing_preview_edit_is_logged_once_and_the_editor_keeps_going(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A transient failure may clear, so the editor retries, but the log names it only once."""
    status = _FailingStatusMessage(error=make_server_error(), attempts_seen=3)
    streamer = ResearchProgressStreamer(
        status=status, label="Antigravity", reasoning="thinking", preview_interval_seconds=0.01
    )
    warns = capture_logs(monkeypatch=monkeypatch, level="warn")

    editor = streamer._preview_editor()
    assert editor is not None
    editor.start()
    await asyncio.wait_for(status.seen.wait(), timeout=5)
    await editor.stop()

    assert [fields["error_type"] for _, fields in warns] == ["HTTPException"]
    assert warns[0][1]["_exc_info"] is not None
