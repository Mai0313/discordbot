"""Tests for the turn surface: where a reply goes and how history is read."""

from __future__ import annotations

from io import BytesIO
from types import SimpleNamespace
from typing import Any, cast
from datetime import UTC, datetime

import pytest
from nextcord import File
from nextcord.iterators import history_iterator

from discordbot.cogs.gen_reply.surface import (
    TurnSurface,
    ScheduledTurnTrigger,
    extract_guild_member_count,
)

from tests.helpers.casting import as_message, make_server_error, make_invalid_form_body
from tests.helpers.reply_fakes import FakeGuild, FakeAuthor, FakeChannel, FakeMessage


async def test_channel_history_ends_at_the_message_just_before_past_one_page() -> None:
    """History longer than one 100-message page still reads oldest first, up to this message.

    Runs nextcord's own pagination, whose `oldest_first=True` reverses each page on its own and
    so put the newest page first, leaving a reply read against messages hundreds back.
    """
    channel_ids = list(range(1, 251))

    class FakeHttp:
        async def logs_from(
            self, channel_id: int, limit: int, before: int | None, after: None, around: None
        ) -> list[dict[str, str]]:
            """Discord's messages endpoint: the `limit` newest before `before`, newest first."""
            del channel_id, after, around
            older = [i for i in channel_ids if before is None or i < before]
            return [{"id": str(i)} for i in reversed(older[-limit:])]

    class FakeState:
        http = FakeHttp()

        def create_message(self, channel: object, data: dict[str, str]) -> int:
            """Stands a message in by its id."""
            del channel
            return int(data["id"])

    class FakeMessageable:
        id = 555
        _state = FakeState()

        async def _get_channel(self) -> FakeMessageable:
            """Resolves to itself, as a text channel does."""
            return self

    current = FakeMessage(content="current", author=FakeAuthor(user_id=1))
    current.id = 251
    current.channel = FakeChannel(
        history=lambda **kwargs: history_iterator(
            messageable=cast("Any", FakeMessageable()), **kwargs
        )
    )

    history = await TurnSurface.for_message(message=as_message(fake=current)).fetch_history(
        limit=250
    )

    assert history == channel_ids


async def test_turn_surface_kind_and_reactions_distinguish_gateway_from_scheduled() -> None:
    """Gateway turns add persistent marks; scheduled turns skip them and report `scheduled`."""
    message = FakeMessage(content="hi", author=FakeAuthor(user_id=1))
    gateway = TurnSurface.for_message(message=as_message(fake=message))
    assert gateway.kind == "gateway"
    assert gateway.is_scheduled is False
    await gateway.mark(emoji="💬")
    assert message.added_reactions == ["💬"]

    trigger = ScheduledTurnTrigger(
        task_id=1,
        owner_id=1,
        schedule_summary="daily at 09:00",
        scheduled_for=datetime(2026, 12, 14, 9, 0, tzinfo=UTC),
    )
    scheduled_msg = FakeMessage(content="hi", author=FakeAuthor(user_id=1))
    scheduled = TurnSurface.for_scheduled(
        message=as_message(fake=scheduled_msg),
        trigger=trigger,
        guild_id=None,
        is_direct_message=True,
    )
    assert scheduled.kind == "scheduled"
    assert scheduled.is_scheduled is True
    assert scheduled.is_direct_message is True
    await scheduled.mark(emoji="💬")
    assert scheduled_msg.added_reactions == []


def test_turn_surface_extracts_valid_guild_member_count_and_ignores_invalid() -> None:
    """Gateway and scheduled surfaces carry positive integer `member_count` and drop invalid values."""
    assert extract_guild_member_count(guild=None) is None
    assert extract_guild_member_count(guild=SimpleNamespace()) is None
    assert extract_guild_member_count(guild=SimpleNamespace(member_count=0)) is None
    assert extract_guild_member_count(guild=SimpleNamespace(member_count=-2)) is None
    assert extract_guild_member_count(guild=SimpleNamespace(member_count=True)) is None
    assert extract_guild_member_count(guild=SimpleNamespace(member_count=3)) == 3

    msg = FakeMessage(content="hi", author=FakeAuthor(user_id=1))
    msg.guild = FakeGuild(guild_id=77, member_count=3)
    gateway = TurnSurface.for_message(message=as_message(fake=msg))
    assert gateway.guild_id == 77
    assert gateway.guild_member_count == 3

    trigger = ScheduledTurnTrigger(
        task_id=2,
        owner_id=1,
        schedule_summary="daily at 09:00",
        scheduled_for=datetime(2026, 12, 16, 9, 0, tzinfo=UTC),
    )
    scheduled_fallback = TurnSurface.for_scheduled(
        message=as_message(fake=msg), trigger=trigger, guild_id=77, is_direct_message=False
    )
    assert scheduled_fallback.guild_member_count == 3

    scheduled_explicit = TurnSurface.for_scheduled(
        message=as_message(fake=msg),
        trigger=trigger,
        guild_id=77,
        is_direct_message=False,
        guild_member_count=42,
    )
    assert scheduled_explicit.guild_member_count == 42

    for invalid_count in (0, -5, True):
        scheduled_invalid = TurnSurface.for_scheduled(
            message=as_message(fake=msg),
            trigger=trigger,
            guild_id=77,
            is_direct_message=False,
            guild_member_count=invalid_count,
        )
        assert scheduled_invalid.guild_member_count is None

    scheduled_dm = TurnSurface.for_scheduled(
        message=as_message(fake=msg),
        trigger=trigger,
        guild_id=None,
        is_direct_message=True,
        guild_member_count=42,
    )
    assert scheduled_dm.guild_member_count is None


def _sent_files(kwargs: dict[str, object]) -> list[File]:
    """Extracts any `File` objects passed via `file` or `files` kwargs."""
    items: list[object] = []
    if (single := kwargs.get("file")) is not None:
        items.append(single)
    if isinstance(multi := kwargs.get("files"), list):
        items.extend(multi)
    return [item for item in items if isinstance(item, File)]


async def test_send_or_unparented_rebuilds_file_factories_and_reraises_other_errors(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Deleted-target fallback rebuilds file factories after `File.close()` and re-raises 5xx."""
    reply_gone = make_invalid_form_body()
    channel_payloads: list[bytes] = []

    async def record_channel_send(**kwargs: object) -> SimpleNamespace:
        channel_payloads.extend(item.fp.read() for item in _sent_files(kwargs=kwargs))
        return SimpleNamespace(content=kwargs.get("content"))

    async def fail_reply_closing_files(**kwargs: object) -> object:
        # Mirror real `nextcord.abc.Messageable.send` closing file handles in `finally`.
        for item in _sent_files(kwargs=kwargs):
            item.fp.read()
            item.close()
        raise reply_gone

    # Case 1: single-file factory builds a fresh File per attempt.
    built_single = 0

    def _make_file() -> File:
        nonlocal built_single
        built_single += 1
        return File(fp=BytesIO(b"hello-factory"), filename="a.txt")

    msg1 = FakeMessage()
    monkeypatch.setattr(msg1.channel, "send", record_channel_send)
    monkeypatch.setattr(msg1, "reply", fail_reply_closing_files)
    surface1 = TurnSurface.for_message(message=as_message(fake=msg1))
    await surface1.send_or_unparented(content="hi", file=_make_file)
    assert built_single == 2
    assert channel_payloads[-1] == b"hello-factory"

    # Case 2: multi-file factory builds fresh Files per attempt.
    built_multi = 0

    def _make_files() -> list[File]:
        nonlocal built_multi
        built_multi += 1
        return [File(fp=BytesIO(b"hello-multi"), filename="b.txt")]

    msg2 = FakeMessage()
    monkeypatch.setattr(msg2.channel, "send", record_channel_send)
    monkeypatch.setattr(msg2, "reply", fail_reply_closing_files)
    surface2 = TurnSurface.for_message(message=as_message(fake=msg2))
    await surface2.send_or_unparented(content="hi", files=_make_files)
    assert built_multi == 2
    assert channel_payloads[-1] == b"hello-multi"

    # Case 3: non-deleted HTTP error propagates instead of sending unparented.
    msg3 = FakeMessage()
    msg3.reply_error = make_server_error()
    surface3 = TurnSurface.for_message(message=as_message(fake=msg3))
    with pytest.raises(type(msg3.reply_error)):
        await surface3.send_or_unparented(content="hi")
