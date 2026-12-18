"""Direct Gemini Interactions call layer for the deep-research cog.

Runs `RuntimeModelCatalog.antigravity_model` directly against Google with `background=True`,
`store=True`, and `stream=True`, re-attaching SSE streams via `last_event_id` on mid-run drops.
Reads the authoritative final result via `_poll_until_terminal` (`interactions.get`) with no
job-level wall-clock timeout; individual RPC handshakes and polls are bounded by
`RESEARCH_RPC_TIMEOUT_SECONDS`.
"""

import base64
from typing import TYPE_CHECKING, Protocol, cast
import asyncio

from google import genai
import logfire
from pydantic import Field, BaseModel, ConfigDict, SkipValidation
from google.genai.interactions import (
    URLContext,
    GoogleSearch,
    EnvironmentParam,
    AllowlistEntryParam,
    AntigravityAgentConfigParam,
    EnvironmentNetworkEgressAllowlistParam,
)

from discordbot.typings.models import RuntimeModelCatalog
from discordbot.typings.timeouts import RESEARCH_RPC_TIMEOUT_SECONDS
from discordbot.utils.llm_errors import llm_status_code, is_retryable_llm_error

if TYPE_CHECKING:
    from collections.abc import Callable, Awaitable, AsyncIterator

    from google.genai.interactions import Step, InteractionSSEEvent

    from discordbot.cogs.research.streaming import ResearchProgressStreamer

# Explicit grounding tools only; code execution is omitted because bash/python tool calls leak
# raw `call:default_api:bash{...}` text into `output_text`.
RESEARCH_TOOLS = [
    URLContext(type="url_context"),
    GoogleSearch(search_types=["web_search"], type="google_search"),
]


# `interactions.get` can return `agent_config=None` even after a 200 create; do not read it back.
def research_agent_config(model: str | None = None) -> AntigravityAgentConfigParam:
    """Returns the Antigravity agent config pointing at `model` (or the catalog's reasoning tier)."""
    return AntigravityAgentConfigParam(
        type="antigravity", model=model or RuntimeModelCatalog().antigravity_reasoning_model.name
    )


# Poll-fallback interval and re-attach backoff.
RESEARCH_POLL_INTERVAL_SECONDS = 15.0


class _InteractionUsage(Protocol):
    """Structural view of token counts on a terminal interaction."""

    @property
    def total_input_tokens(self) -> int | None: ...

    @property
    def total_output_tokens(self) -> int | None: ...


class _ResearchInteraction(Protocol):
    """Structural view of a terminal interaction (see `generation.py::_InteractionResult`)."""

    @property
    def id(self) -> str | None: ...

    @property
    def status(self) -> str: ...

    @property
    def output_text(self) -> str | None: ...

    @property
    def usage(self) -> _InteractionUsage | None: ...

    @property
    def steps(self) -> "list[Step] | None": ...


class ResearchResult(BaseModel):
    """The terminal outcome of a research run."""

    status: str = Field(
        ..., description="Terminal interaction status (completed / failed / cancelled / ...)."
    )
    report_text: str = Field(
        default="", description="The final report markdown; empty on a non-completed status."
    )
    image_bytes: bytes | None = Field(
        default=None, description="First generated chart/visualization image, if any."
    )
    input_tokens: int = Field(default=0, description="Reported input tokens for the interaction.")
    output_tokens: int = Field(
        default=0, description="Reported output tokens for the interaction."
    )
    cached_tokens: int = Field(
        default=0, description="Reported cached input tokens for the interaction."
    )

    @property
    def ok(self) -> bool:
        """Returns whether the research finished with status `"completed"`."""
        return self.status == "completed"


def _extract_image(interaction: _ResearchInteraction) -> bytes | None:
    """Returns the first decoded image from `interaction`'s `model_output` steps, if any."""
    encoded = next(
        (
            data
            for step in interaction.steps or []
            if getattr(step, "type", None) == "model_output"
            for item in getattr(step, "content", None) or []
            if getattr(item, "type", None) == "image" and (data := getattr(item, "data", None))
        ),
        None,
    )
    if encoded is None:
        return None
    try:
        return base64.b64decode(encoded)
    except Exception as exc:
        # Broad: corrupt chart bytes only drop the image; the report still delivers.
        logfire.warn(
            "research chart image could not be decoded; delivering without it",
            interaction_id=interaction.id,
            error_type=type(exc).__name__,
            _exc_info=exc,
        )
        return None


def _to_result(interaction: _ResearchInteraction) -> ResearchResult:
    """Maps a terminal interaction to a `ResearchResult`, reading absent token counts as zero.

    Includes Interactions `total_tool_use_tokens` in `input_tokens` and `total_thought_tokens`
    in `output_tokens` so billed tool-prompt and thinking tokens are not dropped.
    """
    usage = interaction.usage
    if usage is None:
        input_tokens = 0
        output_tokens = 0
        cached_tokens = 0
    else:
        input_tokens = int(usage.total_input_tokens or 0) + int(
            getattr(usage, "total_tool_use_tokens", None) or 0
        )
        output_tokens = int(usage.total_output_tokens or 0) + int(
            getattr(usage, "total_thought_tokens", None) or 0
        )
        cached_tokens = int(getattr(usage, "total_cached_tokens", None) or 0)
    return ResearchResult(
        status=str(interaction.status),
        report_text=(interaction.output_text or ""),
        image_bytes=_extract_image(interaction=interaction),
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        cached_tokens=cached_tokens,
    )


async def _poll_until_terminal(client: genai.Client, interaction_id: str) -> _ResearchInteraction:
    """Polls `interactions.get` until leaving `in_progress`, retrying transient errors."""
    max_consecutive_errors = 30
    consecutive_errors = 0
    while True:
        try:
            async with asyncio.timeout(delay=RESEARCH_RPC_TIMEOUT_SECONDS):
                interaction = cast(
                    "_ResearchInteraction", await client.aio.interactions.get(id=interaction_id)
                )
        except Exception as exc:
            if not isinstance(exc, TimeoutError) and not is_retryable_llm_error(exc=exc):
                raise
            consecutive_errors += 1
            logfire.warn(
                "research poll error; retrying",
                interaction_id=interaction_id,
                consecutive_errors=consecutive_errors,
                error_type=type(exc).__name__,
                _exc_info=exc,
            )
            if consecutive_errors >= max_consecutive_errors:
                raise
            await asyncio.sleep(RESEARCH_POLL_INTERVAL_SECONDS)
            continue
        consecutive_errors = 0
        if interaction.status != "in_progress":
            return interaction
        await asyncio.sleep(RESEARCH_POLL_INTERVAL_SECONDS)


# Caps consecutive zero-progress SSE reconnects after the SDK closes a long-lived stream mid-run.
MAX_STREAM_RECONNECTS = 20

# Invoked on interaction.created so the cog persists the ID before the run proceeds.
type CreatedCallback = Callable[[str], Awaitable[None]]


async def _noop_created(_interaction_id: str) -> None:
    """A `CreatedCallback` that persists nothing (a resume does not re-store the id)."""
    return


def _is_terminal_event(event: "InteractionSSEEvent") -> bool:
    """Returns whether `event` marks the interaction as settled."""
    if event.event_type in ("interaction.completed", "error"):
        return True
    if event.event_type == "interaction.status_update":
        return event.status not in ("in_progress", "requires_action")
    return False


class _StreamDriver(BaseModel):
    """Drives a research SSE stream, capturing IDs and reconnecting on mid-run drops."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    client: SkipValidation[genai.Client] = Field(
        ..., description="Direct-to-Google Gemini client the stream is opened on."
    )
    interaction_id: str = Field(
        default="", description="Captured on interaction.created; empty until the first event."
    )
    last_event_id: str | None = Field(
        default=None, description="Resume token of the last received event for a re-attach."
    )

    async def _reopen(self) -> "AsyncIterator[InteractionSSEEvent]":
        """Re-attaches a live stream to the running interaction from the last resume token."""
        async with asyncio.timeout(delay=RESEARCH_RPC_TIMEOUT_SECONDS):
            responses = await self.client.aio.interactions.get(
                id=self.interaction_id, stream=True, last_event_id=self.last_event_id
            )
        return cast("AsyncIterator[InteractionSSEEvent]", responses)

    async def _persist_created(self, interaction_id: str, on_created: "CreatedCallback") -> None:
        """Records the captured interaction id and hands it to the caller's persist callback."""
        self.interaction_id = interaction_id
        try:
            await on_created(interaction_id)
        except Exception as exc:
            # Broad: failing to persist the ID forfeits restart resume, not the live run.
            logfire.error(
                "failed to persist research interaction id",
                interaction_id=interaction_id,
                error_type=type(exc).__name__,
                _exc_info=exc,
            )

    async def _record_event(
        self, event: "InteractionSSEEvent", on_created: "CreatedCallback"
    ) -> bool:
        """Records event bookkeeping and returns whether `event` marks a terminal state."""
        event_id = getattr(event, "event_id", None)
        if event_id:
            self.last_event_id = event_id
        if event.event_type == "interaction.created" and not self.interaction_id:
            created_id = getattr(getattr(event, "interaction", None), "id", None)
            if created_id:
                await self._persist_created(interaction_id=str(created_id), on_created=on_created)
        return _is_terminal_event(event=event)

    async def events(
        self,
        open_initial: "Callable[[], Awaitable[AsyncIterator[InteractionSSEEvent]]]",
        on_created: "CreatedCallback",
    ) -> "AsyncIterator[InteractionSSEEvent]":
        """Yields events across reconnects until the interaction reaches a terminal event."""
        stream: AsyncIterator[InteractionSSEEvent] | None = await open_initial()
        empty_reconnects = 0
        while True:
            terminal = False
            progressed = False
            try:
                if stream is None:
                    stream = await self._reopen()
                async for event in stream:
                    progressed = True
                    terminal |= await self._record_event(event=event, on_created=on_created)
                    yield event
            except Exception as exc:
                # Permanent API refusals (e.g. HTTP 400 expired last_event_id, 403, 404) won't
                # heal on reconnect; propagate to `_drive` so it falls back to polling immediately.
                if llm_status_code(exc=exc) is not None and not is_retryable_llm_error(exc=exc):
                    raise
                # Broad: SDK surfaces transport/SSE drops arbitrarily; reconnect handles them.
                logfire.warn(
                    "research stream dropped; will reconnect",
                    interaction_id=self.interaction_id,
                    error_type=type(exc).__name__,
                    _exc_info=exc,
                )
            if terminal:
                return
            if not self.interaction_id:
                # Stream ended before interaction.created, so there is no ID to reconnect to.
                raise RuntimeError("research stream ended before interaction.created")
            empty_reconnects = 0 if progressed else empty_reconnects + 1
            if empty_reconnects > MAX_STREAM_RECONNECTS:
                raise RuntimeError("research stream reconnect gave up")
            stream = None
            await asyncio.sleep(RESEARCH_POLL_INTERVAL_SECONDS)


async def _drive(
    driver: _StreamDriver,
    streamer: "ResearchProgressStreamer",
    open_initial: "Callable[[], Awaitable[AsyncIterator[InteractionSSEEvent]]]",
    on_created: "CreatedCallback",
) -> _ResearchInteraction:
    """Streams events through `streamer`, then polls for the terminal interaction."""
    try:
        await streamer.stream(
            events=driver.events(open_initial=open_initial, on_created=on_created)
        )
    except Exception as exc:
        if not driver.interaction_id:
            raise
        logfire.warn(
            "research stream failed; polling for the terminal result",
            interaction_id=driver.interaction_id,
            error_type=type(exc).__name__,
            _exc_info=exc,
        )
    return await _poll_until_terminal(client=driver.client, interaction_id=driver.interaction_id)


async def stream_antigravity(  # noqa: PLR0913 -- the streaming create inputs plus the streamer + id callback
    client: genai.Client,
    agent: str,
    brief: str,
    system_instruction: str,
    streamer: "ResearchProgressStreamer",
    on_created: "CreatedCallback",
    reasoning_model: str | None = None,
) -> ResearchResult:
    """Returns the terminal `ResearchResult` after streaming an Antigravity research run.

    Args:
        client (genai.Client): Direct-to-Google Gemini client.
        agent (str): Managed-agent identifier to invoke.
        brief (str): User research brief passed as interaction input.
        system_instruction (str): System instruction for the research agent.
        streamer (ResearchProgressStreamer): Live progress streamer for reasoning deltas.
        on_created (CreatedCallback): Callback invoked with the interaction ID on creation.
        reasoning_model (str | None): Optional reasoning model for `agent_config.model`; defaults
            to `RuntimeModelCatalog().antigravity_reasoning_model.name`.
    """
    environment = EnvironmentParam(
        type="remote",
        network=EnvironmentNetworkEgressAllowlistParam(
            allowlist=[AllowlistEntryParam(domain="*")]
        ),
    )
    agent_config = research_agent_config(model=reasoning_model)
    driver = _StreamDriver(client=client)

    async def _open() -> "AsyncIterator[InteractionSSEEvent]":
        async with asyncio.timeout(delay=RESEARCH_RPC_TIMEOUT_SECONDS):
            responses = await client.aio.interactions.create(
                agent=agent,
                input=brief,
                system_instruction=system_instruction,
                environment=environment,
                agent_config=agent_config,
                tools=RESEARCH_TOOLS,
                background=True,
                store=True,
                stream=True,
            )
        return cast("AsyncIterator[InteractionSSEEvent]", responses)

    logfire.info("research antigravity streaming", agent=agent)
    interaction = await _drive(
        driver=driver, streamer=streamer, open_initial=_open, on_created=on_created
    )
    return _to_result(interaction=interaction)


async def resume_research_stream(
    client: genai.Client, interaction_id: str, streamer: "ResearchProgressStreamer"
) -> ResearchResult:
    """Returns the terminal `ResearchResult` after re-attaching to a running interaction.

    Args:
        client (genai.Client): Direct-to-Google Gemini client.
        interaction_id (str): ID of the running interaction to resume.
        streamer (ResearchProgressStreamer): Live progress streamer for reasoning deltas.
    """
    driver = _StreamDriver(client=client, interaction_id=interaction_id)

    async def _open() -> "AsyncIterator[InteractionSSEEvent]":
        async with asyncio.timeout(delay=RESEARCH_RPC_TIMEOUT_SECONDS):
            responses = await client.aio.interactions.get(id=interaction_id, stream=True)
        return cast("AsyncIterator[InteractionSSEEvent]", responses)

    interaction = await _drive(
        driver=driver, streamer=streamer, open_initial=_open, on_created=_noop_created
    )
    return _to_result(interaction=interaction)
