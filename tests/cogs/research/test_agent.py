"""Tests for the deep-research agent driver: streaming, reconnects, polling, result mapping."""

from types import SimpleNamespace
import base64
from typing import TYPE_CHECKING
import asyncio

from google import genai
import httpx2
import pytest
from google.genai import types

from discordbot.cogs.research import agent
from discordbot.typings.models import RuntimeModelCatalog
from discordbot.cogs.research.streaming import ResearchProgressStreamer

from tests.helpers.casting import as_client
from tests.helpers.research import (
    _as_event,
    _FakeStream,
    _fake_client,
    _created_event,
    _thought_event,
    _completed_event,
    _terminal_interaction,
)
from tests.helpers.logfire_capture import capture_logs

if TYPE_CHECKING:
    from collections.abc import Callable


async def test_stream_antigravity_persists_id_streams_and_returns_terminal_result() -> None:
    client = _fake_client(
        streams=[_FakeStream([_created_event(), _thought_event("searching"), _completed_event()])],
        terminal=_terminal_interaction(),
    )
    streamer = ResearchProgressStreamer(
        status=None, label="Antigravity", preview_interval_seconds=0.01
    )
    persisted: list[str] = []

    async def _persist(interaction_id: str) -> None:
        persisted.append(interaction_id)

    result = await agent.stream_antigravity(
        client=as_client(fake=client),
        agent="antigravity-preview-09-2026",
        brief="b",
        system_instruction="sys",
        streamer=streamer,
        on_created=_persist,
    )
    kwargs = client.aio.interactions.create_kwargs
    # The id is persisted on the first event (before the long wait) and the built-in grounding
    # tool set rides every streaming create; the final result comes from the terminal get.
    assert persisted == ["int_9"]
    assert kwargs["stream"] is True
    assert kwargs["background"] is True
    assert kwargs["tools"] is agent.RESEARCH_TOOLS
    # The config block names the agent's own family and the catalog's reasoning model; a
    # `deep-research` one here would be the removed tiers' `collaborative_planning` coming back, and
    # nothing upstream rejects a mismatched family, so the discriminator is pinned here instead.
    assert kwargs["agent_config"] == agent.research_agent_config()
    assert kwargs["agent_config"]["type"] == "antigravity"
    assert (
        kwargs["agent_config"]["model"] == RuntimeModelCatalog().antigravity_reasoning_model.name
    )
    assert streamer.reasoning == "searching"
    assert result.ok is True
    assert result.report_text.startswith("# Report")
    assert result.input_tokens == 10
    assert result.output_tokens == 5
    assert result.cached_tokens == 0

    cached_interaction = SimpleNamespace(
        id="int_cached",
        status="completed",
        output_text="# Cached",
        usage=SimpleNamespace(
            total_input_tokens=100,
            total_tool_use_tokens=40,
            total_output_tokens=20,
            total_thought_tokens=15,
            total_cached_tokens=60,
        ),
        steps=[],
    )
    cached_result = agent._to_result(interaction=cached_interaction)
    assert cached_result.input_tokens == 140
    assert cached_result.output_tokens == 35
    assert cached_result.cached_tokens == 60


async def test_stream_antigravity_honors_explicit_reasoning_model_override() -> None:
    """`stream_antigravity` forwards an explicit `reasoning_model` rather than baking one at import."""
    client = _fake_client(
        streams=[_FakeStream([_created_event(), _completed_event()])],
        terminal=_terminal_interaction(),
    )
    streamer = ResearchProgressStreamer(status=None, label="Antigravity")

    await agent.stream_antigravity(
        client=as_client(fake=client),
        agent="antigravity-preview-09-2026",
        brief="b",
        system_instruction="sys",
        streamer=streamer,
        on_created=agent._noop_created,
        reasoning_model="gemini-4-neon",
    )

    assert client.aio.interactions.create_kwargs["agent_config"] == {
        "type": "antigravity",
        "model": "gemini-4-neon",
    }


async def test_stream_reconnects_when_stream_ends_without_terminal(monkeypatch) -> None:  # noqa: ANN001 -- pytest monkeypatch fixture
    # The SDK can close a bounded request mid-run; ending WITHOUT a terminal event must re-attach
    # (from the last event id), not be mistaken for completion.
    monkeypatch.setattr(agent, "RESEARCH_POLL_INTERVAL_SECONDS", 0.0)
    client = _fake_client(
        streams=[
            _FakeStream([_created_event(event_id="e1"), _thought_event("part1", event_id="e2")]),
            _FakeStream([_completed_event(event_id="e3")]),
        ],
        terminal=_terminal_interaction(),
    )
    streamer = ResearchProgressStreamer(status=None, label="Antigravity")

    result = await agent.stream_antigravity(
        client=as_client(fake=client),
        agent="a",
        brief="b",
        system_instruction="s",
        streamer=streamer,
        on_created=agent._noop_created,
    )
    stream_gets = client.aio.interactions.stream_get_calls
    assert stream_gets
    assert stream_gets[0]["last_event_id"] == "e2"
    assert result.ok is True


async def test_stream_reconnects_after_a_mid_stream_drop(monkeypatch) -> None:  # noqa: ANN001 -- pytest monkeypatch fixture
    monkeypatch.setattr(agent, "RESEARCH_POLL_INTERVAL_SECONDS", 0.0)
    client = _fake_client(
        streams=[
            _FakeStream(
                [_created_event(event_id="e1"), _thought_event("x", event_id="e2")], raise_after=2
            ),
            _FakeStream([_completed_event(event_id="e3")]),
        ],
        terminal=_terminal_interaction(),
    )
    streamer = ResearchProgressStreamer(status=None, label="Antigravity")

    result = await agent.stream_antigravity(
        client=as_client(fake=client),
        agent="a",
        brief="b",
        system_instruction="s",
        streamer=streamer,
        on_created=agent._noop_created,
    )
    assert client.aio.interactions.stream_get_calls[0]["last_event_id"] == "e2"
    assert result.ok is True


async def test_stream_falls_back_to_poll_when_streaming_gives_up(monkeypatch) -> None:  # noqa: ANN001 -- pytest monkeypatch fixture
    monkeypatch.setattr(agent, "RESEARCH_POLL_INTERVAL_SECONDS", 0.0)
    monkeypatch.setattr(agent, "MAX_STREAM_RECONNECTS", 2)
    # More dead streams than the bound allows, so running out of them cannot pass for giving up.
    client = _fake_client(
        streams=[
            _FakeStream([_created_event(event_id="e1")], raise_after=1),
            *(_FakeStream([], raise_after=0) for _ in range(10)),
        ],
        terminal=_terminal_interaction(),
    )
    streamer = ResearchProgressStreamer(status=None, label="Antigravity")
    warns = capture_logs(monkeypatch=monkeypatch, level="warn")

    # Streaming exhausts its reconnects, so the driver degrades to the poll and still returns the
    # authoritative terminal result.
    result = await agent.stream_antigravity(
        client=as_client(fake=client),
        agent="a",
        brief="b",
        system_instruction="s",
        streamer=streamer,
        on_created=agent._noop_created,
    )
    # The bound's worth of re-attaches that made no progress, plus the one that gave up.
    assert len(client.aio.interactions.stream_get_calls) == agent.MAX_STREAM_RECONNECTS + 1
    assert result.ok is True
    assert [
        (fields["interaction_id"], fields["error_type"])
        for message, fields in warns
        if message == "research stream failed; polling for the terminal result"
    ] == [("int_9", "RuntimeError")]


async def test_stream_antigravity_reraises_when_create_never_yields_an_id() -> None:
    client = _fake_client(
        streams=[_FakeStream([], raise_after=0)], terminal=_terminal_interaction()
    )
    streamer = ResearchProgressStreamer(status=None, label="Antigravity")

    # No interaction.created ever arrived, so there is no id to resume: the error propagates to the
    # cog's failure path instead of being swallowed into a poll.
    raised = False
    try:
        await agent.stream_antigravity(
            client=as_client(fake=client),
            agent="a",
            brief="b",
            system_instruction="s",
            streamer=streamer,
            on_created=agent._noop_created,
        )
    except RuntimeError:
        raised = True
    assert raised is True


async def test_resume_research_stream_drives_from_get_stream() -> None:
    client = _fake_client(
        streams=[_FakeStream([_completed_event(event_id="e1")])], terminal=_terminal_interaction()
    )
    streamer = ResearchProgressStreamer(status=None, label="Antigravity")
    result = await agent.resume_research_stream(
        client=as_client(fake=client), interaction_id="int_9", streamer=streamer
    )
    # Resume re-attaches via get(stream=True) and never calls create.
    assert client.aio.interactions.create_kwargs == {}
    assert result.ok is True


_POLLED_TERMINAL = {
    "id": "int_9",
    "status": "completed",
    "steps": [{"type": "model_output", "content": [{"type": "text", "text": "# Report"}]}],
}


class _PolledInteraction:
    """A real Gemini client whose first `failures` poll requests each meet `failure`.

    Every later request answers the completed interaction. The SDK's own re-sends count as
    requests, so `polls` is what actually went over the wire.
    """

    def __init__(
        self, failure: "Callable[[httpx2.Request], httpx2.Response]", failures: int
    ) -> None:
        self.failure = failure
        self.failures = failures
        self.polls = 0
        self.client = genai.Client(
            api_key="test",
            http_options=types.HttpOptions(
                httpx_async_client=httpx2.AsyncClient(
                    transport=httpx2.MockTransport(handler=self._respond)
                ),
                # Keeps the SDK's own re-sends but makes them sleepless.
                retry_options=types.HttpRetryOptions(initial_delay=0),
            ),
        )

    def _respond(self, request: httpx2.Request) -> httpx2.Response:
        self.polls += 1
        if self.polls <= self.failures:
            return self.failure(request)
        return httpx2.Response(status_code=200, json=_POLLED_TERMINAL)


def _poll_answered(status: int) -> "Callable[[httpx2.Request], httpx2.Response]":
    """A poll the API answers with `status`."""

    def respond(request: httpx2.Request) -> httpx2.Response:
        return httpx2.Response(
            status_code=status,
            json={"error": {"code": status, "message": f"provider answered {status}"}},
        )

    return respond


def _poll_connection_refused(request: httpx2.Request) -> httpx2.Response:
    """A poll that fails before any response arrives."""
    raise httpx2.ConnectError("connection refused", request=request)


@pytest.mark.parametrize("status", [400, 403, 404])
async def test_a_poll_the_api_refuses_ends_the_run_at_once(
    monkeypatch: pytest.MonkeyPatch, status: int
) -> None:
    monkeypatch.setattr(agent, "RESEARCH_POLL_INTERVAL_SECONDS", 0.0)
    warns = capture_logs(monkeypatch=monkeypatch, level="warn")
    polled = _PolledInteraction(failure=_poll_answered(status=status), failures=100)

    # Asking again cannot change a refusal, so the first one ends the poll.
    with pytest.raises(Exception, match=f"provider answered {status}"):
        await agent._poll_until_terminal(client=polled.client, interaction_id="int_9")
    assert polled.polls == 1
    assert warns == []


@pytest.mark.parametrize(
    "failure",
    [
        pytest.param(_poll_answered(status=503), id="http-503"),
        pytest.param(_poll_answered(status=429), id="http-429"),
        pytest.param(_poll_connection_refused, id="connection-refused"),
    ],
)
async def test_a_transient_poll_error_is_still_retried(
    monkeypatch: pytest.MonkeyPatch, failure: "Callable[[httpx2.Request], httpx2.Response]"
) -> None:
    monkeypatch.setattr(agent, "RESEARCH_POLL_INTERVAL_SECONDS", 0.0)
    warns = capture_logs(monkeypatch=monkeypatch, level="warn")
    # More failures than one request's own SDK re-sends absorb, so only the poll's retry gets past.
    polled = _PolledInteraction(failure=failure, failures=10)

    interaction = await agent._poll_until_terminal(client=polled.client, interaction_id="int_9")

    assert interaction.status == "completed"
    assert any(message == "research poll error; retrying" for message, _ in warns)


def test_is_terminal_event_classifies_statuses() -> None:
    assert agent._is_terminal_event(event=_as_event(_completed_event())) is True
    assert (
        agent._is_terminal_event(
            event=_as_event(
                SimpleNamespace(event_type="error", error=SimpleNamespace(message="boom"))
            )
        )
        is True
    )
    running = SimpleNamespace(event_type="interaction.status_update", status="in_progress")
    assert agent._is_terminal_event(event=_as_event(running)) is False
    # `requires_action` stays non-terminal: it is a generic Interactions status, not a leftover of
    # the removed plan-approval flow, and calling it terminal would end a live stream early.
    waiting = SimpleNamespace(event_type="interaction.status_update", status="requires_action")
    assert agent._is_terminal_event(event=_as_event(waiting)) is False
    failed = SimpleNamespace(event_type="interaction.status_update", status="budget_exceeded")
    assert agent._is_terminal_event(event=_as_event(failed)) is True
    assert agent._is_terminal_event(event=_as_event(_thought_event("x"))) is False


def test_to_result_extracts_text_image_and_usage() -> None:
    image_b64 = base64.b64encode(b"PNGBYTES").decode()
    interaction = SimpleNamespace(
        id="int_123",
        status="completed",
        output_text="# Report\nbody",
        usage=SimpleNamespace(total_input_tokens=250000, total_output_tokens=60000),
        steps=[
            SimpleNamespace(
                type="model_output", content=[SimpleNamespace(type="image", data=image_b64)]
            )
        ],
    )
    result = agent._to_result(interaction=interaction)
    assert result.ok is True
    assert result.report_text.startswith("# Report")
    assert result.image_bytes == b"PNGBYTES"
    assert result.input_tokens == 250000
    assert result.output_tokens == 60000


def test_to_result_handles_failure_and_missing_fields() -> None:
    # Every field the SDK leaves unset on a failed run comes back None, not absent.
    interaction = SimpleNamespace(
        id="int_x", status="failed", output_text=None, usage=None, steps=None
    )
    result = agent._to_result(interaction=interaction)
    assert result.ok is False
    assert result.report_text == ""
    assert result.image_bytes is None
    assert result.input_tokens == 0


def test_extract_image_returns_none_and_warns_on_corrupt_base64(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Corrupt chart base64 is dropped with a warning so the text report still delivers."""
    warns = capture_logs(monkeypatch=monkeypatch, level="warn")
    interaction = SimpleNamespace(
        id="int_bad",
        status="completed",
        output_text="# Report",
        usage=None,
        steps=[
            SimpleNamespace(
                type="thought", content=[SimpleNamespace(type="image", data="ignored")]
            ),
            SimpleNamespace(
                type="model_output",
                content=[
                    SimpleNamespace(type="text", text="hello"),
                    SimpleNamespace(type="image", data="!!!not-base64!!!"),
                ],
            ),
        ],
    )

    result = agent._to_result(interaction=interaction)

    assert result.image_bytes is None
    assert [fields["interaction_id"] for _, fields in warns] == ["int_bad"]


async def test_poll_until_terminal_retries_per_rpc_timeout(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A hung `interactions.get` poll trips the per-RPC timeout and retries to completion."""
    monkeypatch.setattr(agent, "RESEARCH_POLL_INTERVAL_SECONDS", 0.0)
    monkeypatch.setattr(agent, "RESEARCH_RPC_TIMEOUT_SECONDS", 0.01)
    warns = capture_logs(monkeypatch=monkeypatch, level="warn")
    attempts = 0

    async def slow_then_ok(**_kwargs: object) -> SimpleNamespace:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            await asyncio.sleep(delay=1.0)
        return _terminal_interaction()

    fake = SimpleNamespace(aio=SimpleNamespace(interactions=SimpleNamespace(get=slow_then_ok)))
    interaction = await agent._poll_until_terminal(client=as_client(fake=fake), interaction_id="i")

    assert attempts == 2
    assert interaction.status == "completed"
    assert any(fields.get("error_type") == "TimeoutError" for _, fields in warns)


async def test_stream_retries_failed_reopen_inside_the_reconnect_loop(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A failing or timed-out `_reopen()` is retried instead of aborting streaming on attempt 1."""
    monkeypatch.setattr(agent, "RESEARCH_POLL_INTERVAL_SECONDS", 0.0)
    monkeypatch.setattr(agent, "RESEARCH_RPC_TIMEOUT_SECONDS", 0.01)
    reopen_attempts = 0

    class _FlakyReopenInteractions:
        async def create(self, **_kwargs: object) -> _FakeStream:
            return _FakeStream([_created_event(event_id="e1")], raise_after=1)

        async def get(self, **kwargs: object) -> object:
            nonlocal reopen_attempts
            if kwargs.get("stream"):
                reopen_attempts += 1
                if reopen_attempts == 1:
                    raise RuntimeError("transient 503 on reopen")
                if reopen_attempts == 2:
                    await asyncio.sleep(delay=1.0)
                return _FakeStream([_completed_event(event_id="e2")])
            return _terminal_interaction()

    fake = SimpleNamespace(aio=SimpleNamespace(interactions=_FlakyReopenInteractions()))
    streamer = ResearchProgressStreamer(status=None, label="Antigravity")

    result = await agent.stream_antigravity(
        client=as_client(fake=fake),
        agent="a",
        brief="b",
        system_instruction="s",
        streamer=streamer,
        on_created=agent._noop_created,
    )

    assert reopen_attempts == 3
    assert result.ok is True


async def test_stream_does_not_persist_empty_interaction_id() -> None:
    """An `interaction.created` event with empty/missing id must never call `on_created`."""
    persisted: list[str] = []

    async def _persist(interaction_id: str) -> None:
        persisted.append(interaction_id)

    client = _fake_client(
        streams=[_FakeStream([_created_event(interaction_id=""), _completed_event()])],
        terminal=_terminal_interaction(),
    )
    streamer = ResearchProgressStreamer(status=None, label="Antigravity")

    await agent.stream_antigravity(
        client=as_client(fake=client),
        agent="a",
        brief="b",
        system_instruction="s",
        streamer=streamer,
        on_created=_persist,
    )

    assert persisted == []


async def test_stream_create_times_out_when_initial_handshake_hangs(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`stream_antigravity` bounds the initial `interactions.create` handshake."""
    monkeypatch.setattr(agent, "RESEARCH_RPC_TIMEOUT_SECONDS", 0.01)

    async def hung_create(**_kwargs: object) -> None:
        await asyncio.sleep(delay=1.0)

    fake = SimpleNamespace(aio=SimpleNamespace(interactions=SimpleNamespace(create=hung_create)))
    streamer = ResearchProgressStreamer(status=None, label="Antigravity")

    with pytest.raises(TimeoutError):
        await agent.stream_antigravity(
            client=as_client(fake=fake),
            agent="a",
            brief="b",
            system_instruction="s",
            streamer=streamer,
            on_created=agent._noop_created,
        )


async def test_stream_reopen_fails_fast_on_permanent_api_refusal(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A permanent 400/404 API refusal on `_reopen()` falls back to polling immediately."""
    monkeypatch.setattr(agent, "RESEARCH_POLL_INTERVAL_SECONDS", 0.0)
    reopen_attempts = 0

    class _BadRequestError(Exception):
        status_code = 400

    class _RefusingReopenInteractions:
        async def create(self, **_kwargs: object) -> _FakeStream:
            return _FakeStream([_created_event(event_id="e1")], raise_after=1)

        async def get(self, **kwargs: object) -> object:
            nonlocal reopen_attempts
            if kwargs.get("stream"):
                reopen_attempts += 1
                raise _BadRequestError("invalid last_event_id")
            return _terminal_interaction()

    fake = SimpleNamespace(aio=SimpleNamespace(interactions=_RefusingReopenInteractions()))
    streamer = ResearchProgressStreamer(status=None, label="Antigravity")

    result = await agent.stream_antigravity(
        client=as_client(fake=fake),
        agent="a",
        brief="b",
        system_instruction="s",
        streamer=streamer,
        on_created=agent._noop_created,
    )

    assert reopen_attempts == 1
    assert result.ok is True
