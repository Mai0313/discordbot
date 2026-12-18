"""Doubles for the deep-research tests: scripted Interactions streams and a logging thread."""

from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, cast

from nextcord import MessageFlags
from nextcord.components import Component, Container, TextDisplay

from discordbot.cogs.research.streaming import StaticV2View

from tests.helpers.gen_reply import FakeGeminiClient
from tests.helpers.discord_mocks import FakeDiscordMessage

if TYPE_CHECKING:
    from collections.abc import Sequence, AsyncIterator

    from google.genai.interactions import InteractionSSEEvent


class _FakeStream:
    """Async iterator over scripted SSE events; can raise after a prefix to simulate a drop."""

    def __init__(self, events: list[object], raise_after: int | None = None) -> None:
        self._events = list(events)
        self._raise_after = raise_after
        self._yielded = 0

    def __aiter__(self) -> "_FakeStream":
        return self

    async def __anext__(self) -> object:
        if self._raise_after is not None and self._yielded >= self._raise_after:
            raise RuntimeError("stream dropped")
        if not self._events:
            raise StopAsyncIteration
        self._yielded += 1
        return self._events.pop(0)


class _FakeInteractions:
    """Fakes `client.aio.interactions`: `create`/`get(stream=True)` yield scripted streams.

    A non-stream `get(id=...)` returns the terminal interaction (the authoritative final read).
    """

    def __init__(self, streams: list[_FakeStream], terminal: object) -> None:
        self._streams = list(streams)
        self._terminal = terminal
        self.create_kwargs: dict[str, object] = {}
        self.stream_get_calls: list[dict[str, object]] = []

    async def create(self, **kwargs: object) -> _FakeStream:
        self.create_kwargs = kwargs
        return self._streams.pop(0)

    async def get(self, **kwargs: object) -> object:
        if kwargs.get("stream"):
            self.stream_get_calls.append(kwargs)
            return self._streams.pop(0)
        return self._terminal


def _fake_client(streams: list[_FakeStream], terminal: object) -> FakeGeminiClient:
    return FakeGeminiClient(interactions=_FakeInteractions(streams=streams, terminal=terminal))


def _as_event(fake: object) -> "InteractionSSEEvent":
    """Views a fabricated SSE event double as the real SDK union a production signature expects.

    Production discriminates on `.event_type`, not isinstance, so a SimpleNamespace event is safe.
    """
    return cast("InteractionSSEEvent", fake)


def _created_event(interaction_id: str = "int_9", event_id: str = "e1") -> SimpleNamespace:
    return SimpleNamespace(
        event_type="interaction.created",
        event_id=event_id,
        interaction=SimpleNamespace(id=interaction_id, model="m"),
    )


def _thought_event(text: str, event_id: str = "e2") -> SimpleNamespace:
    return SimpleNamespace(
        event_type="step.delta",
        event_id=event_id,
        delta=SimpleNamespace(type="thought_summary", content=SimpleNamespace(text=text)),
    )


def _completed_event(event_id: str = "e9") -> SimpleNamespace:
    return SimpleNamespace(
        event_type="interaction.completed", event_id=event_id, interaction=SimpleNamespace()
    )


def _terminal_interaction(
    status: str = "completed", input_tokens: int = 10, output_tokens: int = 5
) -> SimpleNamespace:
    return SimpleNamespace(
        id="int_9",
        status=status,
        output_text="# Report\nbody",
        usage=SimpleNamespace(total_input_tokens=input_tokens, total_output_tokens=output_tokens),
        steps=[],
    )


def _v2_container(write: dict[str, object]) -> Container:
    """Extracts the single V2 `Container` from a recorded `send`/`edit` payload."""
    view = write["view"]
    assert isinstance(view, StaticV2View)
    assert len(view.v2_components) == 1
    container = view.v2_components[0]
    assert isinstance(container, Container)
    return container


def _v2_text(write: dict[str, object]) -> str:
    """Returns all `TextDisplay` contents from a recorded V2 `send`/`edit` payload, joined."""
    container = _v2_container(write=write)
    return "\n\n".join(
        child.content for child in container.components if isinstance(child, TextDisplay)
    )


class _FakeV2Message(FakeDiscordMessage):
    """Fake Discord message carrying Components V2 flags and resolved components."""

    def __init__(
        self, components: "Sequence[Component]", author: object | None = None, content: str = ""
    ) -> None:
        """Initializes a V2 message stub with `IS_COMPONENTS_V2` and `components`."""
        super().__init__(author=cast("Any", author), content=content)
        self.flags = MessageFlags(is_components_v2=True)
        self.components: list[Component] = list(components)


# The `_Anchor` author owns every run below, and each run lands in this thread.
_OWNER_ID = 300
_THREAD_ID = 50


class _RunStatus:
    """A run's opening status message, whose edits and deletion land on its thread."""

    id = 2

    def __init__(
        self,
        thread: "_RunThread",
        flags: MessageFlags | None = None,
        components: "Sequence[Component]" = (),
    ) -> None:
        """Binds the status to the thread whose write log and failure it shares."""
        self.thread = thread
        self.flags = flags if flags is not None else MessageFlags()
        self.components: list[Component] = list(components)
        self.deleted = False
        self.edits: list[dict[str, object]] = []

    async def edit(self, **kwargs: object) -> None:
        """Records the edit, or fails it the way its thread fails every later write."""
        if self.thread.error is not None:
            raise self.thread.error
        view = kwargs.get("view")
        if isinstance(view, StaticV2View):
            self.components = list(view.v2_components)
        self.edits.append(kwargs)
        self.thread.writes.append(kwargs)

    async def delete(self) -> None:
        """Records message deletion, or fails it the way its thread fails every later write."""
        if self.thread.error is not None:
            raise self.thread.error
        self.deleted = True


class _RunThread:
    """A research thread logging every write of a run in order, status edits included.

    With `error` set, every write fails with it except the opening status post while
    `status_posts` holds.
    """

    id = _THREAD_ID

    def __init__(
        self,
        error: Exception | None = None,
        status_posts: bool = True,
        earlier: list[FakeDiscordMessage] | None = None,
        name: str = "research",
    ) -> None:
        """Initializes the write log, the guild upload limit, how writes fail, and the history."""
        self.name = name
        self.guild = SimpleNamespace(filesize_limit=10 * 1024 * 1024)
        self.writes: list[dict[str, object]] = []
        self.sent_messages: list[_RunStatus] = []
        self.error = error
        self.status_posts = status_posts
        self.sends = 0
        self.deleted = False
        self.earlier = earlier or []

    async def history(self, **kwargs: object) -> "AsyncIterator[FakeDiscordMessage]":
        """Hands back what the thread held before the restart, oldest first."""
        del kwargs
        for message in self.earlier:
            yield message

    async def send(self, **kwargs: object) -> _RunStatus:
        """Records a post and answers with the message it created, as Discord does."""
        self.sends += 1
        if self.error is not None and not (self.sends == 1 and self.status_posts):
            raise self.error
        self.writes.append(kwargs)
        raw_flags = kwargs.get("flags")
        flags = raw_flags if isinstance(raw_flags, MessageFlags) else MessageFlags()
        view = kwargs.get("view")
        components = view.v2_components if isinstance(view, StaticV2View) else ()
        posted = _RunStatus(thread=self, flags=flags, components=components)
        self.sent_messages.append(posted)
        return posted

    async def delete(self) -> None:
        """Records the thread's deletion, or fails it the way every later write fails."""
        if self.error is not None:
            raise self.error
        self.deleted = True
