"""Gemini Interactions API answer path for QA turns watching a YouTube video.

Translates OpenAI Responses input into Interactions steps with the YouTube `VideoContentParam`
appended, calls Gemini directly via `genai.Client`, re-attaches to the same interaction when its
stream ends before the interaction settles, and adapts Interactions SSE events into the
`ResponseStreamEvent` shapes `ResponseStreamer._consume` reads.
"""

from types import SimpleNamespace
from typing import TYPE_CHECKING, Literal, Protocol, cast
import asyncio
from collections.abc import Sequence, AsyncIterator

from google import genai
import logfire
from pydantic import Field, BaseModel
from google.genai.errors import APIError
from openai.types.responses import ResponseStreamEvent
from google.genai.interactions import (
    Step,
    StepParam,
    Annotation,
    URLContext,
    ContentParam,
    GoogleSearch,
    StepDeltaData,
    ThinkingLevel,
    EnvironmentParam,
    TextContentParam,
    VideoContentParam,
    UserInputStepParam,
    AllowlistEntryParam,
    InteractionSSEEvent,
    ModelOutputStepParam,
    GenerationConfigParam,
    EnvironmentNetworkEgressAllowlistParam,
)
from openai.types.shared.reasoning_effort import ReasoningEffort
from openai.types.responses.response_input_param import ResponseInputParam, EasyInputMessageParam
from openai.types.responses.response_input_content_param import ResponseInputContentParam

from discordbot.typings.models import ANSWER_TOOL_NAMES, AnswerToolName
from discordbot.typings.timeouts import (
    YOUTUBE_ANSWER_MAX_REATTACHES,
    YOUTUBE_ANSWER_REATTACH_TIMEOUT_SECONDS,
)
from discordbot.utils.llm_errors import llm_status_code, is_retryable_llm_error
from discordbot.cogs.gen_reply.tool_use import AnswerToolUse

if TYPE_CHECKING:
    from openai.types.responses.response_input_file_param import ResponseInputFileParam
    from openai.types.responses.response_input_text_param import ResponseInputTextParam
    from openai.types.responses.response_input_image_param import ResponseInputImageParam


def _kind_from_filename(filename: str) -> Literal["image", "video", "audio", "document"]:
    """Infers the Interactions content kind from `filename`'s extension, defaulting to `"document"`.

    Must stay aligned with `InlineRenderer`'s file MIME types.
    """
    suffix = filename.rsplit(".", 1)[-1].lower() if "." in filename else ""
    if suffix in {"mp4", "mov", "webm", "avi", "mpeg", "mpg", "flv", "wmv", "3gp", "3gpp", "mkv"}:
        return "video"
    if suffix in {"png", "jpg", "jpeg", "webp", "gif", "bmp", "tiff", "heic", "heif"}:
        return "image"
    if suffix in {"mp3", "wav", "ogg", "m4a", "aac", "flac", "opus", "aiff", "weba"}:
        return "audio"
    return "document"


def _media_content(
    kind: Literal["image", "video", "audio", "document"], reference: str
) -> ContentParam | None:
    """Builds a media `ContentParam` from a Files URI or `data:` base64 string, or None."""
    inline_prefix = "data:"
    base64_marker = ";base64"
    if not reference.startswith(inline_prefix):
        return cast("ContentParam", {"type": kind, "uri": reference})
    header, _, payload = reference[len(inline_prefix) :].partition(",")
    mime_type = header.removesuffix(base64_marker).split(";")[0].strip()
    if not header.endswith(base64_marker) or not mime_type or not payload:
        logfire.warn(
            "dropping an inlined attachment the Interactions turn cannot carry",
            kind=kind,
            header=header[:100],
            payload_length=len(payload),
        )
        return None
    # Cast bypasses Literal mime_type checking; invalid attachment MIME types fail server-side.
    return cast("ContentParam", {"type": kind, "data": payload, "mime_type": mime_type})


def _translate_part(part: ResponseInputContentParam) -> ContentParam | None:
    """Translates one OpenAI input part into an Interactions `ContentParam`, or None."""
    part_type = part["type"]
    if part_type == "input_text":
        text = cast("ResponseInputTextParam", part)["text"]
        return TextContentParam(type="text", text=text) if text else None
    if part_type == "input_image":
        image_part = cast("ResponseInputImageParam", part)
        reference = image_part.get("image_url") or image_part.get("file_id")
        return _media_content(kind="image", reference=reference) if reference else None
    if part_type == "input_file":
        file_part = cast("ResponseInputFileParam", part)
        # `file_data` carries inlined files (e.g. PDFs when the Files API is off).
        reference = (
            file_part.get("file_url") or file_part.get("file_id") or file_part.get("file_data")
        )
        if not reference:
            return None
        return _media_content(
            kind=_kind_from_filename(filename=file_part.get("filename") or ""), reference=reference
        )
    return None


def _translate_content(content: "str | object") -> list[ContentParam]:
    """Translates an OpenAI message's content (string shorthand or part list) into params."""
    if isinstance(content, str):
        return [TextContentParam(type="text", text=content)] if content else []
    parts: list[ContentParam] = []
    for part in cast("list[ResponseInputContentParam]", content):
        translated = _translate_part(part=part)
        if translated is not None:
            parts.append(translated)
    return parts


def to_interactions_input(answer_input: ResponseInputParam, youtube_url: str) -> list[StepParam]:
    """Returns `answer_input` translated into Interactions steps with `youtube_url` on the final user step.

    Folds system/developer blocks into user steps, coalesces consecutive same-role steps, and
    appends `youtube_url` as a `VideoContentParam` to the trailing user step.

    Args:
        answer_input (ResponseInputParam): Assembled OpenAI Responses input messages.
        youtube_url (str): YouTube URL to attach to the current user message step.
    """
    entries: list[tuple[str, list[ContentParam]]] = []
    for raw in answer_input:
        item = cast("EasyInputMessageParam", raw)
        out_role = "model" if item.get("role", "user") == "assistant" else "user"
        parts = _translate_content(content=item.get("content", ""))
        if not parts:
            continue
        if entries and entries[-1][0] == out_role:
            entries[-1][1].extend(parts)
        else:
            entries.append((out_role, parts))
    # Agentic processing loads only needed segments/transcript instead of sampling 1 FPS.
    video_part = VideoContentParam(type="video", uri=youtube_url, processing="agentic")
    if entries and entries[-1][0] == "user":
        entries[-1][1].append(video_part)
    else:
        entries.append(("user", [video_part]))
    steps: list[StepParam] = []
    for out_role, parts in entries:
        if out_role == "user":
            steps.append(UserInputStepParam(type="user_input", content=parts))
        else:
            steps.append(ModelOutputStepParam(type="model_output", content=parts))
    return steps


class _InteractionFailure(Protocol):
    """Minimal structural view of an Interactions error entry."""

    @property
    def code(self) -> str | None: ...

    @property
    def message(self) -> str | None: ...


def interactions_api_error(failure: _InteractionFailure | None, fallback_message: str) -> APIError:
    """Builds a classifiable `APIError` from an Interactions error entry.

    SDK `Error.code` is a URI rather than an HTTP status, so only ASCII decimal codes map to an
    HTTP status; everything else stays `code=0` (unretried).

    Args:
        failure (_InteractionFailure | None): Error payload from an SSE event or interaction.
        fallback_message (str): Message used when `failure` carries none.
    """
    code = failure.code if failure is not None else None
    return APIError(
        code=int(code) if code is not None and code.isascii() and code.isdecimal() else 0,
        response_json={
            "error": {
                "message": (failure.message if failure is not None else None) or fallback_message,
                "code": code,
            }
        },
    )


def interactions_answer_options(
    effort: ReasoningEffort, selected_tools: Sequence[AnswerToolName] | None = None
) -> tuple[EnvironmentParam, GenerationConfigParam, list[URLContext | GoogleSearch]]:
    """Returns shared `(environment, generation_config, tools)` for YouTube QA Interactions calls.

    Args:
        effort (ReasoningEffort): Reasoning effort grade (`"low"`, `"medium"`, or `"high"`).
        selected_tools (Sequence[AnswerToolName] | None): Triage-selected built-in answer tools,
            or None to include both `url_fetch` and `web_search`.
    """
    # Ad-hoc remote sandbox (a bare "remote" string is treated as an environment ID); "*"
    # allows server-side tools and YouTube fetches to reach any domain.
    environment = EnvironmentParam(
        type="remote",
        network=EnvironmentNetworkEgressAllowlistParam(
            allowlist=[AllowlistEntryParam(domain="*")]
        ),
    )
    generation_config = GenerationConfigParam(
        # Direct to Google refuses unsupported thinking_level values; effort must stay within
        # the supported set of slow_model, and of fast_model while it answers scheduled turns.
        thinking_level=cast("ThinkingLevel", effort),
        thinking_summaries="auto",
    )
    active = ANSWER_TOOL_NAMES if selected_tools is None else tuple(dict.fromkeys(selected_tools))
    tools: list[URLContext | GoogleSearch] = []
    if "url_fetch" in active:
        tools.append(URLContext(type="url_context"))
    if "web_search" in active:
        tools.append(GoogleSearch(search_types=["web_search"], type="google_search"))
    return environment, generation_config, tools


def _note_url_citations(
    annotations: Sequence[Annotation] | None, citations: list[tuple[str, str]]
) -> None:
    """Appends `(url, title)` pairs for every `url_citation` annotation in `annotations`."""
    citations.extend(
        (annotation.url or "", annotation.title or "")
        for annotation in annotations or []
        if annotation.type == "url_citation"
    )


def _note_tool_use(
    part: Step | StepDeltaData, queries: set[str], urls: set[str], citations: list[tuple[str, str]]
) -> None:
    """Adds what `part` carries if it is a search or URL context call or a text annotation."""
    if part.type == "google_search_call":
        queries.update(part.arguments.queries or [])
    elif part.type == "url_context_call":
        urls.update(part.arguments.urls or [])
    elif part.type == "text_annotation_delta":
        _note_url_citations(annotations=part.annotations, citations=citations)


async def _record_tool_use(
    stream: "AsyncIterator[InteractionSSEEvent]", tool_use: AnswerToolUse
) -> "AsyncIterator[InteractionSSEEvent]":
    """Yields `stream` unchanged, writing tool calls and citations to `tool_use` on completion."""
    # Tool arguments may arrive on step.start, step.delta, or both, so deduplicate with sets.
    queries: set[str] = set()
    urls: set[str] = set()
    citations: list[tuple[str, str]] = []
    async for event in stream:
        if event.event_type == "step.start":
            _note_tool_use(part=event.step, queries=queries, urls=urls, citations=citations)
        elif event.event_type == "step.delta":
            _note_tool_use(part=event.delta, queries=queries, urls=urls, citations=citations)
        elif (
            event.event_type == "interaction.completed" and event.interaction.status == "completed"
        ):
            tool_use.web_search_queries = len(queries)
            tool_use.url_fetches = len(urls)
            tool_use.record_citations(citations=citations)
        yield event


# Pause before each re-attach to an answer whose stream ended early.
STREAM_REATTACH_DELAY_SECONDS = 2.0


class _StreamCursor(BaseModel):
    """Where an answer's event stream has got to, so a re-attach can pick it up from there."""

    interaction_id: str = Field(
        default="", description="Latest `interaction.created` id; empty until one arrives."
    )
    last_event_id: str = Field(
        default="", description="Resume token of the latest event that carried one."
    )
    settled: bool = Field(
        default=False,
        description=(
            "Whether the latest event ends the interaction. Only the latest counts: the SDK's "
            "automatic continuation follows a `requires_continuation` completion with the next "
            "hop on the same stream."
        ),
    )

    @property
    def resumable(self) -> bool:
        """Returns whether the stream stopped short of a settled interaction it can re-attach to."""
        return not self.settled and bool(self.interaction_id) and bool(self.last_event_id)

    def observe(self, event: InteractionSSEEvent) -> None:
        """Records `event`'s interaction id, resume token and whether it settles the interaction."""
        if event.event_type == "interaction.created":
            self.interaction_id = getattr(event.interaction, "id", None) or self.interaction_id
        self.last_event_id = getattr(event, "event_id", None) or self.last_event_id
        # `interaction.status_update` statuses after which the interaction produces nothing more.
        settled_statuses = {"completed", "failed", "cancelled", "incomplete", "budget_exceeded"}
        self.settled = event.event_type in ("interaction.completed", "error") or (
            event.event_type == "interaction.status_update" and event.status in settled_statuses
        )


async def _reattaching(
    client: genai.Client, stream: "AsyncIterator[InteractionSSEEvent]", message_id: int
) -> "AsyncIterator[InteractionSSEEvent]":
    """Yields `stream`, then the same interaction's later events if `stream` ends before it settles.

    A clean end short of a settled interaction re-attaches with `interactions.get` from the last
    event received instead of leaving the answer cut off. A failure raised by `stream` itself
    propagates unchanged. Re-attaching gives up, ending the stream so the answer fails as cut off,
    when the API refuses it outright (the interaction is gone) or after
    `YOUTUBE_ANSWER_MAX_REATTACHES` consecutive re-attaches deliver nothing.

    Args:
        client (genai.Client): Direct-to-Google Gemini client the interaction runs on.
        stream (AsyncIterator[InteractionSSEEvent]): The answer's `interactions.create` stream.
        message_id (int): Discord id of the message being answered, for the re-attach records.
    """
    cursor = _StreamCursor()
    async for event in stream:
        cursor.observe(event=event)
        yield event
    idle_reattaches = 0
    while cursor.resumable:
        if idle_reattaches == YOUTUBE_ANSWER_MAX_REATTACHES:
            logfire.warn(
                "gen_reply answer stream re-attach gave up",
                message_id=message_id,
                interaction_id=cursor.interaction_id,
                idle_reattaches=idle_reattaches,
            )
            return
        logfire.warn(
            "gen_reply answer stream ended early; re-attaching",
            message_id=message_id,
            interaction_id=cursor.interaction_id,
            idle_reattaches=idle_reattaches,
        )
        await asyncio.sleep(STREAM_REATTACH_DELAY_SECONDS)
        progressed = False
        try:
            async with asyncio.timeout(delay=YOUTUBE_ANSWER_REATTACH_TIMEOUT_SECONDS):
                responses = await client.aio.interactions.get(
                    id=cursor.interaction_id, stream=True, last_event_id=cursor.last_event_id
                )
            async for event in cast("AsyncIterator[InteractionSSEEvent]", responses):
                progressed = True
                cursor.observe(event=event)
                yield event
        except Exception as exc:
            # Broad: the SDK surfaces a dropped or hung stream in many types; only a refusal is final.
            if llm_status_code(exc=exc) is not None and not is_retryable_llm_error(exc=exc):
                logfire.warn(
                    "gen_reply answer stream re-attach refused",
                    message_id=message_id,
                    interaction_id=cursor.interaction_id,
                    error_type=type(exc).__name__,
                    _exc_info=exc,
                )
                return
            logfire.warn(
                "gen_reply answer stream re-attach failed",
                message_id=message_id,
                interaction_id=cursor.interaction_id,
                error_type=type(exc).__name__,
                _exc_info=exc,
            )
        idle_reattaches = 0 if progressed else idle_reattaches + 1


async def adapt_interactions_stream(
    stream: "AsyncIterator[InteractionSSEEvent]",
) -> AsyncIterator[ResponseStreamEvent]:
    """Yields `ResponseStreamEvent`-shaped namespaces adapted from `stream` for `ResponseStreamer._consume`.

    Remaps text and reasoning deltas, emits token usage once on `interaction.completed`, maps
    non-`completed` terminal statuses to `response.incomplete`, and converts `"error"` events into
    `APIError`.

    Args:
        stream (AsyncIterator[InteractionSSEEvent]): Raw Gemini Interactions SSE stream.

    Raises:
        APIError: The Interactions stream emitted an `"error"` event.
    """
    model_name = ""
    # Fallback when interaction.completed omits usage and only step.delta reported total_usage.
    streamed_usage = None
    # Branch on event.event_type directly so ty narrows the discriminated union.
    async for event in stream:
        if event.event_type == "interaction.created":
            model_name = event.interaction.model or ""
            yield cast(
                "ResponseStreamEvent",
                SimpleNamespace(
                    type="response.created",
                    response=SimpleNamespace(model=model_name, usage=None, output=None),
                ),
            )
        elif event.event_type == "step.delta":
            if event.metadata is not None and event.metadata.total_usage is not None:
                streamed_usage = event.metadata.total_usage
            delta = event.delta
            if delta.type == "text":
                yield cast(
                    "ResponseStreamEvent",
                    SimpleNamespace(type="response.output_text.delta", delta=delta.text),
                )
            elif delta.type == "thought_summary" and (
                text := getattr(delta.content, "text", "") if delta.content is not None else ""
            ):
                yield cast(
                    "ResponseStreamEvent",
                    SimpleNamespace(type="response.reasoning_summary_text.delta", delta=text),
                )
        elif event.event_type == "interaction.completed":
            usage = event.interaction.usage or streamed_usage
            usage_ns = (
                SimpleNamespace(
                    input_tokens=usage.total_input_tokens or 0,
                    output_tokens=usage.total_output_tokens or 0,
                    input_tokens_details=SimpleNamespace(
                        cached_tokens=getattr(usage, "total_cached_tokens", None) or 0
                    ),
                )
                if usage is not None
                else None
            )
            # Interactions carries no finish_reason; non-completed status stands in for it.
            completed = event.interaction.status == "completed"
            yield cast(
                "ResponseStreamEvent",
                SimpleNamespace(
                    type="response.completed" if completed else "response.incomplete",
                    response=SimpleNamespace(
                        model=(event.interaction.model or model_name),
                        usage=usage_ns,
                        # None (not []) so ResponseStreamer keeps tool_use from _record_tool_use.
                        output=None,
                        incomplete_details=None
                        if completed
                        else SimpleNamespace(reason=event.interaction.status),
                    ),
                ),
            )
        elif event.event_type == "error":
            raise interactions_api_error(
                failure=event.error,
                fallback_message=f"Gemini interactions stream error: {event!r}",
            )


async def create_interactions_answer_stream(  # noqa: PLR0913 -- the request inputs plus the streamer's tool-use record
    client: genai.Client,
    model: str,
    system_instruction: str,
    steps: list[StepParam],
    effort: ReasoningEffort,
    tool_use: AnswerToolUse,
    message_id: int,
    selected_tools: Sequence[AnswerToolName] | None = None,
) -> AsyncIterator[ResponseStreamEvent]:
    """Yields adapted `ResponseStreamEvent` items for a YouTube-aware QA answer on the Gemini Interactions API.

    Calls Gemini directly with the selected `url_context` / `google_search` grounding tools (or
    no `tools` field when none are selected) and `effort` mapped to `thinking_level`, and
    re-attaches to the interaction if its stream ends before it settles.

    Args:
        client (genai.Client): Direct-to-Google Gemini client.
        model (str): Gemini model name to dispatch.
        system_instruction (str): Runtime developer instructions for the turn.
        steps (list[StepParam]): Translated conversation and YouTube input steps.
        effort (ReasoningEffort): Reasoning effort grade (`"low"`, `"medium"` or `"high"`).
        tool_use (AnswerToolUse): The streamer's record of the answer's tool use.
        message_id (int): Discord id of the message being answered.
        selected_tools (Sequence[AnswerToolName] | None): Triage-selected built-in answer tools,
            or None to attach both `url_fetch` and `web_search`.
    """
    environment, generation_config, tools = interactions_answer_options(
        effort=effort, selected_tools=selected_tools
    )
    if tools:
        responses = await client.aio.interactions.create(
            model=model,
            system_instruction=system_instruction,
            input=steps,
            environment=environment,
            generation_config=generation_config,
            tools=tools,
            stream=True,
        )
    else:
        responses = await client.aio.interactions.create(
            model=model,
            system_instruction=system_instruction,
            input=steps,
            environment=environment,
            generation_config=generation_config,
            stream=True,
        )
    # Overload still returns Interaction | AsyncStream even with stream=True.
    stream = _reattaching(
        client=client,
        stream=cast("AsyncIterator[InteractionSSEEvent]", responses),
        message_id=message_id,
    )
    async for event in adapt_interactions_stream(
        stream=_record_tool_use(stream=stream, tool_use=tool_use)
    ):
        yield event
