"""Tests for answering again, at the next start, a text turn a shutdown cut off."""

from __future__ import annotations

from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, cast
import asyncio
from datetime import timedelta
import contextlib

import pytest
from aiohttp import ServerDisconnectedError

from discordbot.typings.models import RouteClassification
from discordbot.utils.timezone import database_now
from discordbot.cogs.gen_reply.streaming import ResponseStreamer
from discordbot.cogs.gen_reply.media_reply import MediaReplyRoutes
from discordbot.cogs.gen_reply.feedback_store import (
    InterruptedTurnRow,
    open_session,
    save_interrupted_turn,
    claim_interrupted_turns,
)

from tests.helpers.casting import as_message, make_not_found
from tests.helpers.reply_fakes import FakeReply, FakeAuthor, FakeMessage, _cog, _recorded
from tests.helpers.logfire_capture import capture_logs

if TYPE_CHECKING:
    from collections.abc import AsyncIterator

    from discordbot.cogs.gen_reply.cog import ReplyGeneratorCogs

pytestmark = pytest.mark.usefixtures("no_memory_review")


class _AskedMessage(FakeMessage):
    """A question that says when a reply to it lands."""

    def __init__(self, content: str) -> None:
        """Initializes the question with no reply yet."""
        super().__init__(content=content, author=FakeAuthor(user_id=7))
        self.replied = asyncio.Event()

    async def reply(self, *args: Any, **kwargs: Any) -> FakeReply:  # noqa: ANN401 -- passes `FakeMessage.reply` through
        """Records the reply and wakes whoever waits for it."""
        reply = await super().reply(*args, **kwargs)
        self.replied.set()
        return reply


def _hang_mid_thinking(cog: ReplyGeneratorCogs, monkeypatch: pytest.MonkeyPatch) -> None:
    """Makes the answer stream think once and then never finish."""

    async def _create(**_kwargs: object) -> Any:  # noqa: ANN401 -- test async generator
        async def _gen() -> Any:  # noqa: ANN401 -- test async generator
            yield SimpleNamespace(type="response.reasoning_summary_text.delta", delta="thinking")
            await asyncio.Event().wait()

        return _gen()

    monkeypatch.setattr(_recorded(cog).responses, "create", _create)


async def _shut_down_at(turn: asyncio.Task[None], point: asyncio.Event) -> None:
    """Cancels `turn` once it reaches `point`, as `Client.run` does to every task on SIGTERM."""
    async with asyncio.timeout(delay=30):
        await point.wait()
    turn.cancel()
    with contextlib.suppress(asyncio.CancelledError):
        await turn


def _on_screen(message: FakeMessage, author: object) -> list[SimpleNamespace]:
    """Returns the undeleted replies under `message`, chunks included, as Discord lists them."""
    shown: list[SimpleNamespace] = []

    def _add(parent_id: int, replies: list[FakeReply]) -> None:
        for reply in replies:
            if not reply.deleted:
                shown.append(
                    SimpleNamespace(
                        id=reply.id,
                        author=author,
                        content=reply.content,
                        reference=SimpleNamespace(message_id=parent_id),
                        delete=reply.delete,
                    )
                )
            _add(parent_id=reply.id, replies=reply.replies)

    _add(parent_id=message.id, replies=message.replies)
    return shown


def _reachable(cog: ReplyGeneratorCogs, message: FakeMessage) -> list[FakeReply]:
    """Lets `cog` read `message` and what is under it, returning replies it must leave alone."""
    card, stranger = FakeReply(), FakeReply()

    async def history(
        limit: int, before: object = None, after: object = None, oldest_first: bool | None = None
    ) -> AsyncIterator[SimpleNamespace]:
        del limit, before, oldest_first
        if after is None:
            return
        for reply in _on_screen(message=message, author=cog.bot.user):
            yield reply
        reference = SimpleNamespace(message_id=message.id)
        yield SimpleNamespace(
            id=card.id, author=cog.bot.user, content="", reference=reference, delete=card.delete
        )
        yield SimpleNamespace(
            id=stranger.id,
            author=FakeAuthor(user_id=8),
            content="真的",
            reference=reference,
            delete=stranger.delete,
        )

    async def fetch_message(message_id: int) -> FakeMessage:
        if message_id != message.id:
            raise make_not_found()
        return message

    message.channel.history = history
    message.channel.fetch_message = fetch_message
    cast("Any", cog.bot).get_channel = lambda _channel_id: message.channel
    return [card, stranger]


def _cog_reaching(message: FakeMessage) -> ReplyGeneratorCogs:
    """Builds the next process's cog, able to read `message` and its channel."""
    cog = _cog()
    _reachable(cog=cog, message=message)
    return cog


async def _next_start(cog: ReplyGeneratorCogs) -> None:
    """Runs the startup pass to the end, the turns it spawns included."""
    await cog._answer_interrupted_turns()
    while cog._tasks:
        await asyncio.gather(*list(cog._tasks))


async def test_a_turn_cut_off_mid_answer_is_answered_once_at_the_next_start(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The stuck preview goes, the message gets its answer, and a later start finds nothing left."""
    message = _AskedMessage(content="<@999> 真的嗎")
    old = _cog()
    _hang_mid_thinking(cog=old, monkeypatch=monkeypatch)
    turn = asyncio.create_task(old.on_message(message=as_message(fake=message)))
    await _shut_down_at(turn=turn, point=message.replied)
    [preview] = message.replies

    new = _cog()
    untouched = _reachable(cog=new, message=message)
    await _next_start(cog=new)

    assert preview.deleted
    assert not any(reply.deleted for reply in untouched)
    assert len(message.replies) == 2
    assert (message.replies[1].content or "").startswith("done")

    await _next_start(cog=new)
    assert len(message.replies) == 2


async def test_a_turn_cut_off_before_its_preview_is_answered_too(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A shutdown while the model has yet to say anything leaves no preview to delete."""
    message = FakeMessage(content="<@999> 在嗎", author=FakeAuthor(user_id=7))
    old = _cog()
    waiting = asyncio.Event()

    async def _create(**_kwargs: object) -> None:
        waiting.set()
        await asyncio.Event().wait()

    monkeypatch.setattr(_recorded(old).responses, "create", _create)
    turn = asyncio.create_task(old.on_message(message=as_message(fake=message)))
    await _shut_down_at(turn=turn, point=waiting)

    new = _cog()
    _reachable(cog=new, message=message)
    await _next_start(cog=new)
    assert [(reply.content or "")[:4] for reply in message.replies] == ["done"]


async def test_a_second_shutdown_gives_up_and_clears_the_screen(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A restart loop must not pay for the same message over and over, nor leave its previews."""
    message = _AskedMessage(content="<@999> 真的嗎")
    cog = _cog()
    _hang_mid_thinking(cog=cog, monkeypatch=monkeypatch)
    turn = asyncio.create_task(cog.on_message(message=as_message(fake=message)))
    await _shut_down_at(turn=turn, point=message.replied)

    _reachable(cog=cog, message=message)
    message.replied.clear()
    await cog._answer_interrupted_turns()
    [rerun] = cog._tasks
    await _shut_down_at(turn=rerun, point=message.replied)

    await _next_start(cog=_cog_reaching(message=message))
    assert [reply.deleted for reply in message.replies] == [True, True]
    assert await claim_interrupted_turns() == []


async def test_a_turn_failing_on_the_closed_connection_is_answered_too(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The client drops its connection before it cancels turns, so some fail instead."""
    message = _AskedMessage(content="<@999> 真的嗎")
    old = _cog()

    async def _create(**_kwargs: object) -> None:
        cast("Any", old.bot).is_closed = lambda: True
        raise ServerDisconnectedError

    monkeypatch.setattr(_recorded(old).responses, "create", _create)
    warnings = capture_logs(monkeypatch=monkeypatch, level="warn")
    await old.on_message(message=as_message(fake=message))
    assert message.replies == []
    assert "gen_reply turn failed during shutdown" in [text for text, _fields in warnings]

    await _next_start(cog=_cog_reaching(message=message))
    assert [(reply.content or "")[:4] for reply in message.replies] == ["done"]


async def test_an_answer_that_landed_as_the_bot_went_down_is_kept() -> None:
    """Discord can take the last send without the bot ever hearing back.

    A buried preview is reposted as a new reply, so the dead one can still be next to the answer.
    """
    message = _AskedMessage(content="<@999> 真的嗎")
    await message.reply(content="Thinking...")
    await _cog().on_message(message=as_message(fake=message))
    await save_interrupted_turn(
        source_message_id=message.id, channel_id=message.channel.id, is_rerun=False
    )
    await _next_start(cog=_cog_reaching(message=message))
    assert [reply.deleted for reply in message.replies] == [True, False]


async def test_a_long_answer_cut_between_chunks_is_cleared_whole() -> None:
    """Only the last chunk carries the usage footer, so without it no chunk may stay."""
    message = _AskedMessage(content="<@999> 說長一點")
    first = await message.reply(content="第一段")
    second = await first.reply(content="第二段")
    await save_interrupted_turn(
        source_message_id=message.id, channel_id=message.channel.id, is_rerun=False
    )
    await _next_start(cog=_cog_reaching(message=message))
    assert first.deleted
    assert second.deleted
    assert len(message.replies) == 2


async def test_a_delivered_answer_is_not_answered_again(monkeypatch: pytest.MonkeyPatch) -> None:
    """A shutdown during the inline media render finds the text already on screen."""
    message = FakeMessage(content="<@999> 畫一張", author=FakeAuthor(user_id=7))
    cog = _cog()
    rendering = asyncio.Event()

    async def _render(self: ResponseStreamer) -> list[str]:
        del self
        rendering.set()
        await asyncio.Event().wait()
        return []

    monkeypatch.setattr(ResponseStreamer, "_attach_generated_media", _render)
    turn = asyncio.create_task(cog.on_message(message=as_message(fake=message)))
    await _shut_down_at(turn=turn, point=rendering)
    assert len(message.replies) == 1
    assert await claim_interrupted_turns() == []


async def test_a_media_turn_is_left_alone(monkeypatch: pytest.MonkeyPatch) -> None:
    """Only text turns are answered again; an image render is not paid for twice."""
    message = FakeMessage(content="<@999> 畫貓", author=FakeAuthor(user_id=7))
    cog = _cog()
    _recorded(cog).responses.output_parsed = RouteClassification(decision="IMAGE")
    rendering = asyncio.Event()

    async def _render(self: MediaReplyRoutes, **_kwargs: object) -> None:
        del self
        rendering.set()
        await asyncio.Event().wait()

    monkeypatch.setattr(MediaReplyRoutes, "handle_image", _render)
    turn = asyncio.create_task(cog.on_message(message=as_message(fake=message)))
    await _shut_down_at(turn=turn, point=rendering)
    assert await claim_interrupted_turns() == []


async def test_a_long_downtime_clears_the_preview_without_a_late_answer() -> None:
    """Past the limit the dead preview still goes, but nobody gets an answer out of nowhere."""
    message = _AskedMessage(content="<@999> 真的嗎")
    preview = await message.reply(content="Thinking...")
    async with open_session() as session, session.begin():
        session.add(
            instance=InterruptedTurnRow(
                source_message_id=message.id,
                channel_id=message.channel.id,
                is_rerun=False,
                created_at=database_now() - timedelta(minutes=11),
            )
        )
    await _next_start(cog=_cog_reaching(message=message))
    assert message.replies == [preview]
    assert preview.deleted


async def test_a_deleted_question_is_not_answered() -> None:
    """Removing the question withdraws it, and its dead preview goes with it."""
    message = _AskedMessage(content="<@999> 收回")
    preview = await message.reply(content="Thinking...")
    cog = _cog_reaching(message=message)

    async def gone(_message_id: int) -> FakeMessage:
        raise make_not_found()

    message.channel.fetch_message = gone
    await save_interrupted_turn(
        source_message_id=message.id, channel_id=message.channel.id, is_rerun=False
    )
    await _next_start(cog=cog)
    assert message.replies == [preview]
    assert preview.deleted
