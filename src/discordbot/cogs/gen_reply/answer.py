"""The answer turn: the request one reply streams from, and the memory it schedules after.

`stream_answer` streams the QA reply, carrying the capability reference, inline markers, and
memory write scheduling. `stream_media_persona_reply` streams the short persona follow-up onto
media delivered by the `IMAGE` and `VIDEO` routes, without scheduling memory or owning a status
surface.
"""

import json
from typing import Literal, cast
import asyncio
import secrets
from datetime import UTC, datetime, timedelta
import contextlib
from collections.abc import Callable, Sequence, Awaitable, AsyncIterator

from openai import Timeout, omit
import logfire
from nextcord import Message, AllowedMentions
from pydantic import Field, BaseModel, ConfigDict
from openai.types.responses import ResponseStreamEvent
from openai.types.responses.response_input_param import ResponseInputParam, EasyInputMessageParam
from openai.types.responses.response_input_file_param import ResponseInputFileParam
from openai.types.responses.response_input_text_param import ResponseInputTextParam
from openai.types.responses.response_input_image_param import ResponseInputImageParam

from discordbot.typings.llm import LLMConfig
from discordbot.utils.ai_ban import (
    is_bot_owner,
    get_active_restriction,
    record_user_restriction,
    count_recent_ai_cooldowns,
    format_remaining_cooldown,
    resolve_ai_cooldown_seconds,
)
from discordbot.typings.config import load_bot_config
from discordbot.typings.memory import MemoryWriteSummary
from discordbot.typings.models import (
    ModelSettings,
    AnswerToolName,
    SlowModelSettings,
    clamp_slow_effort,
)
from discordbot.utils.ai_quota import get_user_quota_status, format_quota_warning_footer
from discordbot.typings.timeouts import (
    ANSWER_STREAM_MAX_RETRIES,
    ANSWER_STREAM_READ_TIMEOUT_SECONDS,
)
from discordbot.utils.reply_users import extract_reply_user_identity
from discordbot.utils.discord_errors import report_discord_failure
from discordbot.utils.llm_transcript import (
    USAGE_FOOTER_RE,
    marker_block,
    render_author_identity,
    render_server_identity,
)
from discordbot.utils.media_delivery import MediaItem, MediaDeliveryPlanner
from discordbot.services.memory.store import user_scope, server_scope
from discordbot.cogs.gen_reply.context import ReplyContext
from discordbot.cogs.gen_reply.markers import (
    IMAGE_OPEN,
    MUSIC_OPEN,
    REACT_OPEN,
    VIDEO_OPEN,
    VOICE_OPEN,
    COOLDOWN_OPEN,
    VOICE_STYLE_OPEN,
    SET_SCHEDULE_OPEN,
    WRITE_MEMORY_OPEN,
    DEEP_RESEARCH_OPEN,
    FORGET_MEMORY_OPEN,
    STOP_SCHEDULE_OPEN,
    REMOVE_SCHEDULE_OPEN,
    WRITE_SERVER_MEMORY_OPEN,
)
from discordbot.cogs.gen_reply.prompts import inline_tags_section, format_identity_model
from discordbot.cogs.gen_reply.routing import TriageTelemetry
from discordbot.cogs.gen_reply.surface import TurnSurface
from discordbot.cogs.gen_reply.toolkit import ReplyToolkit
from discordbot.services.memory.writer import (
    user_subject,
    server_subject,
    target_centered_memory_messages,
)
from discordbot.cogs.gen_reply.scheduler import format_schedule_outcomes_note
from discordbot.cogs.gen_reply.streaming import (
    MEMORY_PENDING_NOTE,
    ResponseStreamer,
    stream_answer,
)
from discordbot.services.memory.pipeline import schedule_memory_update
from discordbot.utils.channel_visibility import channel_is_public
from discordbot.cogs.gen_reply.generation import MediaRenderTelemetry
from discordbot.cogs.gen_reply.turn_state import dispatched_model, set_turn_diagnostics
from discordbot.cogs.gen_reply.interactions import (
    to_interactions_input,
    create_interactions_answer_stream,
)
from discordbot.cogs.gen_reply.recap_bridge import (
    trigger_recap_prewarm,
    consume_recap_ready_footer,
)
from discordbot.cogs.gen_reply.status_marks import (
    YOUTUBE_EMOJI,
    MEMORY_WRITE_EMOJI,
    AUTO_BAN_NOTE_EMOJI,
    COOLDOWN_NOTE_EMOJI,
    MEMORY_FORGET_EMOJI,
)
from discordbot.cogs.gen_reply.feedback_store import (
    ReplyRoute,
    ReplyTurnTelemetry,
    record_reply_turn,
    add_reply_turn_cost,
    update_reply_message_ids,
)
from discordbot.cogs.gen_reply.feedback_views import ReplyFeedbackView
from discordbot.cogs.gen_reply.schedule_store import apply_schedule_batch
from discordbot.cogs.gen_reply.research_bridge import maybe_launch_research


class RegenOptions(BaseModel):
    """Parameters carried into `ReplyPipeline` and `AnswerTurn` when regenerating an earlier QA reply."""

    regen_of_reply_message_id: int = Field(
        ..., description="Discord message id of the reply being replaced."
    )
    regen_count: int = Field(
        ..., description="1-based regeneration depth of the new reply in its chain."
    )
    excluded_models: frozenset[str] = Field(
        default_factory=frozenset,
        description="Models already tried earlier in this regen chain, excluded when others remain.",
    )
    forced_effort: Literal["low", "medium", "high"] | None = Field(
        default=None, description="Reasoning effort preserved from the replaced turn, when valid."
    )


_SYSTEM_RANDOM = secrets.SystemRandom()

# Shortened per-read timeout for streaming QA and media-persona Responses calls (connect=5s,
# write/pool=60s, read=240s), leaving non-streaming calls on the client's 600s default.
_ANSWER_STREAM_TIMEOUT = Timeout(60.0, connect=5.0, read=ANSWER_STREAM_READ_TIMEOUT_SECONDS)


def select_slow_model(
    candidates: Sequence[SlowModelSettings], excluded_models: frozenset[str] = frozenset()
) -> SlowModelSettings:
    """Draws one active QA candidate weighted by `weight`, excluding tried models while others remain.

    Args:
        candidates (Sequence[SlowModelSettings]): Pool of configured QA candidates; entries with
            `weight <= 0` are ignored.
        excluded_models (frozenset[str]): Model names already tried earlier in a regen chain.

    Raises:
        ValueError: If `candidates` contains no entry with positive weight.
    """
    active = [candidate for candidate in candidates if candidate.weight > 0]
    if not active:
        raise ValueError("candidates must contain at least one entry with positive weight")
    remaining = [candidate for candidate in active if candidate.name not in excluded_models]
    pool = remaining or active
    if len(pool) == 1:
        return pool[0]
    return _SYSTEM_RANDOM.choices(
        population=pool, weights=[candidate.weight for candidate in pool], k=1
    )[0]


def max_regens_for(candidates: Sequence[ModelSettings]) -> int:
    """Returns the maximum number of regenerations allowed for one QA reply chain."""
    active_count = sum(
        1
        for candidate in candidates
        if (candidate.weight > 0 if isinstance(candidate, SlowModelSettings) else True)
    )
    return max(1, active_count - 1)


def _is_non_empty_input_item(item: EasyInputMessageParam) -> bool:
    """Returns whether `item` carries non-empty text or content parts."""
    return bool(item.get("content", ""))


def _last_non_empty_index(items: ResponseInputParam, start: int, end: int) -> int | None:
    """Returns the last index in `[start, end)` whose input item carries non-empty content."""
    for idx in range(min(len(items), end) - 1, start - 1, -1):
        if _is_non_empty_input_item(item=cast("EasyInputMessageParam", items[idx])):
            return idx
    return None


def _anthropic_cache_breakpoint_indices(
    items: ResponseInputParam, context: ReplyContext, include_capabilities: bool
) -> set[int]:
    """Returns up to 3 prefix-boundary indices in `items` for Anthropic ephemeral caching."""
    mark_indices: set[int] = set()
    offset = 0
    if include_capabilities:
        cap_mark = _last_non_empty_index(items=items, start=0, end=1)
        if cap_mark is not None:
            mark_indices.add(cap_mark)
        offset = 1

        if context.server_memory_block is not None:
            server_mark = _last_non_empty_index(items=items, start=offset, end=offset + 1)
            if server_mark is not None:
                mark_indices.add(server_mark)
            offset += 1

    hist_end = offset + len(context.hist_messages)
    hist_mark = _last_non_empty_index(items=items, start=offset, end=hist_end)
    if hist_mark is not None:
        mark_indices.add(hist_mark)
    offset = hist_end

    user_mem_count = int(context.memory_block is not None) + int(context.tone_block is not None)
    user_mem_mark = _last_non_empty_index(items=items, start=offset, end=offset + user_mem_count)
    if user_mem_mark is not None and len(mark_indices) < 3:
        mark_indices.add(user_mem_mark)

    return mark_indices


def apply_anthropic_cache_control(
    items: ResponseInputParam, context: ReplyContext, include_capabilities: bool = True
) -> ResponseInputParam:
    """Returns a shallow-copied input list with up to 3 Anthropic ephemeral cache breakpoints.

    Marks prefix boundaries without mutating `context`'s stored items:
    - QA (`include_capabilities=True`): (1) `capabilities` (`items[0]`) with a 1-hour TTL
      (`{"type": "ephemeral", "ttl": "1h"}`) because the global static prefix is shared across all
      channels and users, (2) `server_memory_block` if present (5-minute TTL), (3) the last
      non-empty item in `hist_messages` if present (5-minute TTL), and (4) when fewer than 3
      marks were placed (no server memory or empty history), the last non-empty item of
      `(memory_block, tone_block)` (5-minute TTL).
    - Media persona (`include_capabilities=False`): up to 2 5-minute marks on the last non-empty
      `hist_messages` item and the last non-empty item of `(memory_block, tone_block)`.

    Combined with top-level `extra_body={"cache_control": {"type": "ephemeral"}}`, this stays
    within Anthropic's 4-breakpoint cap and satisfies longer-TTL-before-shorter-TTL ordering.

    Args:
        items (ResponseInputParam): Assembled input items from `answer_input` or `persona_input`.
        context (ReplyContext): Context describing the section counts in `items`.
        include_capabilities (bool): True for `answer_input`, False for `persona_input`.
    """
    mark_indices = _anthropic_cache_breakpoint_indices(
        items=items, context=context, include_capabilities=include_capabilities
    )
    result: list[object] = []
    for idx, raw_item in enumerate(items):
        if idx in mark_indices and _is_non_empty_input_item(
            item=cast("EasyInputMessageParam", raw_item)
        ):
            cache_control: dict[str, str] = (
                {"type": "ephemeral", "ttl": "1h"}
                if include_capabilities and idx == 0
                else {"type": "ephemeral"}
            )
            result.append({**cast("dict[str, object]", raw_item), "cache_control": cache_control})
        else:
            result.append(raw_item)
    return cast("ResponseInputParam", result)


def _turn_context_with_turn_status(
    turn_context_block: EasyInputMessageParam | None,
    available_tools: Sequence[AnswerToolName],
    available_tags: Sequence[str] = (),
) -> EasyInputMessageParam:
    """Returns a non-mutating turn-context block carrying per-turn tool and tag availability."""
    tools_label = ", ".join(available_tools) if available_tools else "none"
    tags_label = ", ".join(available_tags) if available_tags else "none"
    status_text = f"Available tools: {tools_label}\nAvailable tags: {tags_label}"
    if turn_context_block is None:
        return marker_block(text=f"==== Current Turn Context ====\n{status_text}")
    content = turn_context_block.get("content", "")
    if isinstance(content, str):
        return EasyInputMessageParam(
            role=turn_context_block["role"], content=f"{content}\n{status_text}"
        )
    parts = list(content)
    if parts and parts[-1]["type"] == "input_text":
        last = parts[-1]
        parts[-1] = ResponseInputTextParam(
            text=f"{last['text']}\n{status_text}", type="input_text"
        )
        return EasyInputMessageParam(role=turn_context_block["role"], content=parts)
    return EasyInputMessageParam(
        role=turn_context_block["role"],
        content=[*parts, ResponseInputTextParam(text=status_text, type="input_text")],
    )


def count_media_parts(answer_input: ResponseInputParam) -> int:
    """Returns the number of `input_file` and `input_image` parts in `answer_input`.

    Args:
        answer_input (ResponseInputParam): Assembled input items for the answer request.
    """
    total = 0
    for item in answer_input:
        content = cast("EasyInputMessageParam", item).get("content", "")
        if isinstance(content, str):
            continue
        total += sum(1 for part in content if part["type"] in ("input_file", "input_image"))
    return total


def _write_clauses(summary: MemoryWriteSummary) -> list[str]:
    """Returns the named and private-count clauses for one scope's remembered observations."""
    clauses: list[str] = []
    if summary.remembered:
        clauses.append("、".join(summary.remembered))
    if summary.private:
        # Counted, never quoted, and phrased as a standalone clause when nothing else recorded.
        clauses.append(f"另外私下記了 {summary.private} 則")
    return clauses


def _forget_line(summary: MemoryWriteSummary) -> str:
    """Returns the forget subtext line for `summary`, or empty when no forget ran."""
    if summary.forgotten:
        return f"-# {MEMORY_FORGET_EMOJI} 不再記得 {'、'.join(summary.forgotten)}"
    if summary.forget_outcome == "not_found":
        return f"-# {MEMORY_FORGET_EMOJI} 沒有找到可刪除的對應記憶"
    if summary.forget_outcome == "failed":
        return f"-# {MEMORY_FORGET_EMOJI} 這次沒有刪掉任何記憶"
    return ""


def _window_label(window_hours: int) -> str:
    """Returns `window_hours` as whole days when it divides evenly, else as hours."""
    days, hours = divmod(window_hours, 24)
    return f"{window_hours} 小時" if hours else f"{days} 天"


def format_cooldown_note(
    duration_seconds: int, strike_count: int, window_hours: int, escalated: bool
) -> str:
    """Returns the `🧊` footer line announcing an applied model-triggered AI cooldown.

    Args:
        duration_seconds (int): Applied cooldown duration.
        strike_count (int): This cooldown's position among the target's AI cooldowns in the window.
        window_hours (int): Rolling escalation window in hours.
        escalated (bool): Whether the duration exceeds the first ladder step.
    """
    line = f"-# {COOLDOWN_NOTE_EMOJI} 已套用 AI 冷靜 {format_remaining_cooldown(seconds=duration_seconds)}"
    if strike_count <= 1:
        return line
    suffix = "，累犯加重" if escalated else ""
    return f"{line}（{_window_label(window_hours=window_hours)}內第 {strike_count} 次{suffix}）"


def format_auto_ban_note(strike_count: int, window_hours: int) -> str:
    """Returns the `⛔` footer line announcing a repeat-offense automatic permanent ban.

    Args:
        strike_count (int): This strike's position among the target's AI cooldowns in the window.
        window_hours (int): Rolling auto-ban window in hours.
    """
    label = _window_label(window_hours=window_hours)
    return f"-# {AUTO_BAN_NOTE_EMOJI} 已達累犯上限（{label}內第 {strike_count} 次），永久禁止使用機器人功能"


def render_memory_note(
    user: MemoryWriteSummary | None = None,
    server: MemoryWriteSummary | None = None,
    pending: bool = False,
) -> str:
    """Renders the Discord subtext lines for settled (and optional pending) memory scopes.

    Args:
        user (MemoryWriteSummary | None): Settled personal memory write summary, if any.
        server (MemoryWriteSummary | None): Settled server memory write summary, if any.
        pending (bool): Whether another scheduled scope is still running.
    """
    lines: list[str] = []
    write_parts: list[str] = _write_clauses(summary=user) if user is not None else []
    server_clauses = _write_clauses(summary=server) if server is not None else []
    if server_clauses:
        write_parts.append(f"群組記憶：{'；'.join(server_clauses)}")
    if write_parts:
        lines.append(f"-# {MEMORY_WRITE_EMOJI} 記下了 {'；'.join(write_parts)}")
    if user is not None and (forget := _forget_line(summary=user)):
        lines.append(forget)
    if pending:
        lines.append(MEMORY_PENDING_NOTE)
    elif not lines:
        lines.append(f"-# {MEMORY_WRITE_EMOJI} 這次沒有記下什麼")
    return "\n".join(lines)


def memory_reports_for(
    streamer: ResponseStreamer, expect_user: bool, expect_server: bool
) -> tuple[
    Callable[[MemoryWriteSummary], Awaitable[None]] | None,
    Callable[[MemoryWriteSummary], Awaitable[None]] | None,
]:
    """Returns coordinated per-scope report callbacks that merge user and server outcomes.

    When both scopes are scheduled, each callback updates its own slot under a per-turn lock and
    keeps `MEMORY_PENDING_NOTE` visible until every scheduled scope settles, showing
    `這次沒有記下什麼` only when all scheduled scopes recorded nothing.

    Args:
        streamer (ResponseStreamer): Streamer that owns the reply message and footer.
        expect_user (bool): Whether a personal memory update is scheduled for this turn.
        expect_server (bool): Whether a server memory update is scheduled for this turn.
    """
    if not expect_user and not expect_server:
        return None, None

    # Per-turn lock (never module-global) so concurrent user/server completions edit in order.
    lock = asyncio.Lock()
    slots: dict[Literal["user", "server"], MemoryWriteSummary | None] = {}
    if expect_user:
        slots["user"] = None
    if expect_server:
        slots["server"] = None

    def _callback_for(
        slot: Literal["user", "server"],
    ) -> Callable[[MemoryWriteSummary], Awaitable[None]]:
        async def report(summary: MemoryWriteSummary) -> None:
            """Records `summary` for `slot` and re-renders the reply's memory note."""
            async with lock:
                slots[slot] = summary
                still_pending = any(value is None for value in slots.values())
                line = render_memory_note(
                    user=slots.get("user"), server=slots.get("server"), pending=still_pending
                )
                await streamer.set_memory_note(line=line)

        return report

    return (
        _callback_for(slot="user") if expect_user else None,
        _callback_for(slot="server") if expect_server else None,
    )


def memory_report_for(
    streamer: ResponseStreamer,
) -> Callable[[MemoryWriteSummary], Awaitable[None]]:
    """Returns the callback that updates `streamer`'s memory note after review completes.

    `source_only` observations are counted rather than quoted in the channel, and an empty
    summary still replaces the pending `正在整理記憶⋯` placeholder.

    Args:
        streamer (ResponseStreamer): Streamer that owns the reply message and footer.
    """

    async def report(summary: MemoryWriteSummary) -> None:
        """Replaces the reply's memory note with what this turn actually recorded."""
        await streamer.set_memory_note(line=render_memory_note(user=summary))

    return report


class AnswerTurn(BaseModel):
    """Streams one reply's prose, on the QA path or onto delivered media."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    config: LLMConfig = Field(
        ..., description="Runtime LLM config, read for the inline-marker kill-switches."
    )
    media_delivery: MediaDeliveryPlanner = Field(
        ..., description="Attach-vs-host-vs-drop planner handed to the streamer."
    )
    toolkit: ReplyToolkit = Field(
        ..., description="The reply toolkit: the bot, its clients, generators and model catalog."
    )
    surface: TurnSurface = Field(
        ..., description="Where this turn's replies go, and which guild it is really happening in."
    )
    triage: TriageTelemetry | None = Field(
        default=None,
        description="Optional triage telemetry from `ReplyPipeline` recorded onto `reply_turn`.",
    )
    pre_answer_seconds: float | None = Field(
        default=None,
        description="Elapsed seconds from pipeline start to answer or media dispatch, when measured.",
    )

    @property
    def message(self) -> Message:
        """Returns the message being answered, read off `self.surface`."""
        return self.surface.message

    async def _record_feedback_turn(  # noqa: PLR0913 -- maps directly to reply_turn columns
        self,
        streamer: ResponseStreamer,
        route: ReplyRoute,
        model: str,
        effort: str,
        backend: str,
        question: str,
        regen_of_reply_message_id: int | None = None,
        answer_seconds: float | None = None,
        telemetry: ReplyTurnTelemetry | None = None,
    ) -> None:
        """Persists a best-effort `reply_turn` snapshot for feedback buttons when enabled."""
        if not self.config.feedback_enabled or streamer.last_reply is None:
            return
        recorded_question = question or self.message.content
        if not recorded_question and (self.message.attachments or self.message.stickers):
            recorded_question = "[attachment]"
        recorded_answer = USAGE_FOOTER_RE.sub(repl="", string=streamer.final_answer_text()).strip()
        chunk_ids = [msg.id for msg in streamer.reply_messages] or [streamer.last_reply.id]
        author_identity = extract_reply_user_identity(user=self.message.author)
        try:
            await record_reply_turn(
                reply_message_id=streamer.last_reply.id,
                source_message_id=self.message.id,
                guild_id=self.surface.guild_id,
                channel_id=self.message.channel.id,
                author_id=self.message.author.id,
                author_name=self.message.author.name,
                author_display_name=self.message.author.display_name,
                author_global_name=author_identity.global_name,
                author_avatar_url=author_identity.avatar_url,
                surface=self.surface.kind,
                route=route,
                model=model,
                effort=effort,
                backend=backend,
                question=recorded_question,
                answer=recorded_answer,
                reply_message_ids=chunk_ids,
                regen_of_reply_message_id=regen_of_reply_message_id,
                answer_seconds=answer_seconds,
                telemetry=telemetry,
            )
        except Exception as exc:
            # Broad on purpose: best-effort feedback snapshot must never fail a delivered reply.
            logfire.warn(
                "Failed to record reply_turn snapshot for feedback",
                message_id=self.message.id,
                reply_message_id=streamer.last_reply.id,
                route=route,
                error_type=type(exc).__name__,
                _exc_info=exc,
            )

    def _feedback_hook(  # noqa: PLR0913 -- carries per-turn metadata into the streamer callback
        self,
        route: ReplyRoute,
        default_model: str,
        effort: str,
        backend: str,
        question: str,
        model_override: str | None = None,
        regen_of_reply_message_id: int | None = None,
        answer_seconds: float | None = None,
        build_telemetry: Callable[[ResponseStreamer], ReplyTurnTelemetry] | None = None,
    ) -> Callable[[ResponseStreamer], Awaitable[None]] | None:
        """Returns the `on_final_message` hook when feedback is enabled, else None."""
        if not self.config.feedback_enabled:
            return None

        async def record(active: ResponseStreamer) -> None:
            resolved_seconds = (
                answer_seconds
                if answer_seconds is not None
                else (active.answer_seconds if route == "QA" else None)
            )
            await self._record_feedback_turn(
                streamer=active,
                route=route,
                model=model_override or active.model_name or default_model,
                effort=effort,
                backend=backend,
                question=question,
                regen_of_reply_message_id=regen_of_reply_message_id,
                answer_seconds=resolved_seconds,
                telemetry=build_telemetry(active) if build_telemetry is not None else None,
            )

        return record

    async def stream_media_persona_reply(  # noqa: PLR0913 -- media route passes prompt, pixels, noun, model, question, duration, telemetry
        self,
        reply: Message | None,
        context_task: asyncio.Task[ReplyContext],
        system_prompt: str,
        focus_part: ResponseInputFileParam | ResponseInputImageParam,
        media_noun: str,
        media_model: str = "",
        question: str = "",
        answer_seconds: float | None = None,
        media_telemetry: MediaRenderTelemetry | None = None,
    ) -> None:
        """Streams a best-effort persona follow-up onto an already-delivered image or video.

        Awaits `context_task`, appends `focus_part` as the focus, and edits `reply` (or a fresh
        reply when the media was hosted as a separate URL). Swallows errors and deletes an
        unstarted hosted-case base message.

        Args:
            reply (Message | None): Delivered attachment message, or None when hosted as a URL.
            context_task (asyncio.Task[ReplyContext]): Speculative context build task.
            system_prompt (str): Persona instructions for the media route.
            focus_part (ResponseInputFileParam | ResponseInputImageParam): Uploaded or inline
                part representing the generated media.
            media_noun (str): Media label (`"image"` or `"video"`) for the prompt and span.
            media_model (str): Generator model name recorded on the feedback snapshot.
            question (str): Mention-stripped user prompt recorded on the feedback snapshot.
            answer_seconds (float | None): Media generation and delivery duration in seconds.
            media_telemetry (MediaRenderTelemetry | None): Optional usage and USD cost reported
                by the media generator for this turn's primary render.
        """
        model = self.toolkit.runtime_models.fast_model
        base: Message | None = None
        streamer: ResponseStreamer | None = None
        try:
            context = await context_task
            base = await self.persona_base_reply(reply=reply)
            response_input = context.persona_input()
            response_input.append(
                EasyInputMessageParam(
                    role="user",
                    content=[
                        ResponseInputTextParam(
                            text=(
                                f"This is the {media_noun} you just made for them in response "
                                "to the request above. Reply to them about it."
                            ),
                            type="input_text",
                        ),
                        focus_part,
                    ],
                )
            )

            triage = self.triage
            serialized_link_sources = (
                json.dumps(obj=list(triage.link_context_sources)) if triage is not None else None
            )
            serialized_recall_ids = (
                json.dumps(obj=list(triage.recall_user_ids)) if triage is not None else None
            )
            streamer = ResponseStreamer(
                message=self.message,
                surface=self.surface,
                reply=base,
                # Renders onto the delivered media message; turn notices must not edit it.
                carries_turn_notices=False,
                memory_lookups=context.memory_credits,
                model_effort=model.effort or "",
                media_delivery=self.media_delivery,
                feedback_view=(
                    ReplyFeedbackView(allow_regen=False) if self.config.feedback_enabled else None
                ),
                on_final_message=self._feedback_hook(
                    route="IMAGE" if media_noun == "image" else "VIDEO",
                    default_model=model.name,
                    effort="",
                    backend="interactions" if media_noun == "video" else "responses",
                    question=question,
                    model_override=media_model or None,
                    answer_seconds=answer_seconds,
                    build_telemetry=lambda active: ReplyTurnTelemetry(
                        requested_model=media_model or None,
                        streaming=active.streaming,
                        input_tokens=(
                            media_telemetry.input_tokens if media_telemetry is not None else None
                        ),
                        output_tokens=(
                            media_telemetry.output_tokens if media_telemetry is not None else None
                        ),
                        cached_tokens=(
                            media_telemetry.cached_tokens if media_telemetry is not None else None
                        ),
                        cost_usd=media_telemetry.cost_usd if media_telemetry is not None else None,
                        history_count=context.history_message_count,
                        anchor_reused=context.anchor_reused,
                        has_user_memory=context.memory_block is not None,
                        has_tone=context.tone_block is not None,
                        triage_model=triage.model if triage is not None else None,
                        triage_seconds=triage.elapsed_seconds if triage is not None else None,
                        triage_fallback=triage.fallback if triage is not None else None,
                        watch_video=triage.watch_video if triage is not None else None,
                        link_context_sources=serialized_link_sources,
                        recall_user_ids=serialized_recall_ids,
                        pre_answer_seconds=self.pre_answer_seconds,
                    ),
                ),
            )
            instructions = format_identity_model(
                system_prompt=system_prompt, model_label=model.name
            )
            if model.is_claude:
                response_input = apply_anthropic_cache_control(
                    items=response_input, context=context, include_capabilities=False
                )
            with logfire.span(
                f"gen_reply {media_noun} reply", model=model.name, message_id=self.message.id
            ):

                async def open_stream() -> AsyncIterator[ResponseStreamEvent]:
                    """Issues the persona-reply request inside the stream helper."""
                    return await self._create_persona_stream(
                        model=model, instructions=instructions, response_input=response_input
                    )

                await stream_answer(streamer=streamer, open_stream=open_stream)
        except Exception as exc:
            report_discord_failure(
                error=exc,
                not_found_message=(
                    "Media persona reply failed; leaving the delivered media without a reply"
                ),
                not_found_level="warn",
                not_found_exc_info=True,
                forbidden_message=(
                    "Media persona reply failed; leaving the delivered media without a reply"
                ),
                other_message=(
                    "Media persona reply failed; leaving the delivered media without a reply"
                ),
                media=media_noun,
                message_id=self.message.id,
                model=model.name,
            )
            # Delete an unstarted hosted-case base ping so it never lingers without reply text.
            if (
                reply is None
                and base is not None
                and (streamer is None or not streamer.content_started)
            ):
                with contextlib.suppress(Exception):
                    await base.delete()

    async def persona_base_reply(self, reply: Message | None) -> Message:
        """Returns `reply` when present, or sends a fresh non-pinging reply for a hosted media URL.

        Args:
            reply (Message | None): Delivered media attachment message, or None when hosted.
        """
        if reply is not None:
            return reply
        return await self.reply_or_send(
            content=self.message.author.mention, allowed_mentions=AllowedMentions.none()
        )

    async def reply_or_send(
        self,
        content: str,
        media: MediaItem | None = None,
        allowed_mentions: AllowedMentions | None = None,
    ) -> Message:
        """Returns a reply to the source message, or an unparented message if it was deleted.

        Args:
            content (str): Message text to send.
            media (MediaItem | None): Optional attachment item, converted to a fresh `File` per attempt.
            allowed_mentions (AllowedMentions | None): Mention policy for the sent message.

        Raises:
            HTTPException: Sending failed for a reason other than a deleted reply target.
        """
        return await self.surface.send_or_unparented(
            content=content,
            file=media.to_file if media else None,
            allowed_mentions=allowed_mentions,
            unparented_log="Source message deleted before the media reply; sending unparented",
        )

    def _resolve_qa_model(
        self,
        effort: Literal["low", "medium", "high"] | None,
        system_prompt: str,
        slow_model: SlowModelSettings | None = None,
        excluded_models: frozenset[str] = frozenset(),
    ) -> tuple[SlowModelSettings, str, str]:
        """Returns `(slow_model, system_prompt, model_display_name)` for one QA turn.

        Uses `slow_model` when already selected by the pipeline, otherwise samples one from
        `slow_candidates_for(user_id=...)` (excluding `excluded_models` while untried models
        remain). Clamps the resolved effort against any per-user `max_effort` ceiling, and
        substitutes the visible identity label (`slow_display_name_for(user_id=...)` when
        configured, else the real model name) into `system_prompt` while leaving pricing, logs,
        and `reply_turn.model` on the real model.
        """
        runtime_models = self.toolkit.runtime_models
        user_id = self.message.author.id
        chosen = (
            slow_model
            if slow_model is not None
            else select_slow_model(
                candidates=runtime_models.slow_candidates_for(user_id=user_id),
                excluded_models=excluded_models,
            )
        )
        resolved_effort = clamp_slow_effort(
            effort=effort if effort is not None else chosen.effort,
            max_effort=runtime_models.slow_max_effort_for(user_id=user_id),
        )
        # The label masks the slow pool, so a scheduled turn on the fast tier shows its real model.
        display_name = (
            ""
            if self.surface.is_scheduled and runtime_models.scheduled_tier == "fast"
            else runtime_models.slow_display_name_for(user_id=user_id)
        )
        formatted_prompt = format_identity_model(
            system_prompt=system_prompt, model_label=display_name or chosen.name
        )
        return (
            chosen.model_copy(update={"effort": resolved_effort}),
            formatted_prompt,
            display_name,
        )

    def _interactions_decline_reason(self, slow_model: ModelSettings) -> str | None:
        """Returns why the Interactions YouTube backend cannot run for `slow_model`, or None."""
        if not slow_model.is_gemini:
            return "model"
        if not self.config.gemini_key_configured:
            return "no-gemini-key"
        return None

    async def _create_persona_stream(
        self, model: ModelSettings, instructions: str, response_input: ResponseInputParam
    ) -> AsyncIterator[ResponseStreamEvent]:
        """Issues a streaming media-persona Responses call with provider-gated prompt caching."""
        client = self.toolkit.openai_client.with_options(
            timeout=_ANSWER_STREAM_TIMEOUT, max_retries=ANSWER_STREAM_MAX_RETRIES
        )
        headers = {"x-litellm-end-user-id": self.message.author.name}
        if model.is_claude:
            return await client.responses.create(
                model=model.name,
                instructions=instructions,
                input=response_input,
                reasoning=model.reasoning,
                stream=True,
                service_tier="auto",
                extra_headers=headers,
                extra_body={"cache_control": {"type": "ephemeral"}},
            )
        if model.is_openai:
            return await client.responses.create(
                model=model.name,
                instructions=instructions,
                input=response_input,
                reasoning=model.reasoning,
                stream=True,
                service_tier="auto",
                extra_headers=headers,
                prompt_cache_key=f"discordbot:ch:{self.message.channel.id}",
            )
        return await client.responses.create(
            model=model.name,
            instructions=instructions,
            input=response_input,
            reasoning=model.reasoning,
            stream=True,
            service_tier="auto",
            extra_headers=headers,
        )

    async def _create_qa_stream(
        self,
        model: ModelSettings,
        instructions: str,
        answer_input: ResponseInputParam,
        selected_tools: Sequence[AnswerToolName],
    ) -> AsyncIterator[ResponseStreamEvent]:
        """Issues a streaming QA Responses call with provider-gated prompt caching."""
        client = self.toolkit.openai_client.with_options(
            timeout=_ANSWER_STREAM_TIMEOUT, max_retries=ANSWER_STREAM_MAX_RETRIES
        )
        headers = {"x-litellm-end-user-id": self.message.author.name}
        tools = model.tools_for(selected=selected_tools) or omit
        if model.is_claude:
            return await client.responses.create(
                model=model.name,
                instructions=instructions,
                input=answer_input,
                reasoning=model.reasoning,
                tools=tools,
                stream=True,
                service_tier="auto",
                extra_headers=headers,
                extra_body={"cache_control": {"type": "ephemeral"}},
            )
        if model.is_openai:
            return await client.responses.create(
                model=model.name,
                instructions=instructions,
                input=answer_input,
                reasoning=model.reasoning,
                tools=tools,
                stream=True,
                service_tier="auto",
                extra_headers=headers,
                prompt_cache_key=f"discordbot:ch:{self.message.channel.id}",
            )
        return await client.responses.create(
            model=model.name,
            instructions=instructions,
            input=answer_input,
            reasoning=model.reasoning,
            tools=tools,
            stream=True,
            service_tier="auto",
            extra_headers=headers,
        )

    async def _deliver_qa_answer(  # noqa: PLR0913 -- transports streamer, model, prompt, input, YouTube URL, and tools
        self,
        streamer: ResponseStreamer,
        slow_model: ModelSettings,
        instructions: str,
        answer_input: ResponseInputParam,
        yt_url: str | None,
        selected_tools: Sequence[AnswerToolName],
    ) -> str:
        """Streams the QA answer request on the active backend and finalizes `streamer`."""

        async def open_stream() -> AsyncIterator[ResponseStreamEvent]:
            """Issues the streaming answer request for the active backend."""
            if yt_url is not None:
                return create_interactions_answer_stream(
                    client=self.toolkit.gemini_client,
                    model=slow_model.name,
                    system_instruction=instructions,
                    steps=to_interactions_input(answer_input=answer_input, youtube_url=yt_url),
                    effort=slow_model.effort,
                    tool_use=streamer.tool_use,
                    message_id=self.message.id,
                    selected_tools=selected_tools,
                )
            return await self._create_qa_stream(
                model=slow_model,
                instructions=instructions,
                answer_input=answer_input,
                selected_tools=selected_tools,
            )

        return await stream_answer(streamer=streamer, open_stream=open_stream)

    def _qa_available_tags(  # noqa: PLR0913 -- combines per-turn marker eligibility flags
        self,
        music_enabled: bool,
        video_enabled: bool,
        research_offered: bool,
        memory_writes_allowed: bool,
        server_memory_enabled: bool,
        schedules_offered: bool,
        cooldown_offered: bool,
        react_offered: bool,
    ) -> tuple[str, ...]:
        """Returns the ordered `Available tags:` list for one QA turn."""
        return tuple(
            tag
            for tag, offered in (
                (VOICE_OPEN, True),
                (VOICE_STYLE_OPEN, True),
                (IMAGE_OPEN, True),
                (MUSIC_OPEN, music_enabled),
                (VIDEO_OPEN, video_enabled),
                (DEEP_RESEARCH_OPEN, research_offered),
                (WRITE_MEMORY_OPEN, memory_writes_allowed),
                (FORGET_MEMORY_OPEN, memory_writes_allowed),
                (WRITE_SERVER_MEMORY_OPEN, server_memory_enabled),
                (SET_SCHEDULE_OPEN, schedules_offered),
                (STOP_SCHEDULE_OPEN, schedules_offered),
                (REMOVE_SCHEDULE_OPEN, schedules_offered),
                (COOLDOWN_OPEN, cooldown_offered),
                (REACT_OPEN, react_offered),
            )
            if offered
        )

    async def stream_answer(  # noqa: PLR0913 -- QA turn parameters from pipeline
        self,
        system_prompt: str,
        context: ReplyContext,
        effort: Literal["low", "medium", "high"] | None = None,
        allow_research: bool = False,
        yt_url: str | None = None,
        question: str = "",
        regen: RegenOptions | None = None,
        slow_model: SlowModelSettings | None = None,
        selected_tools: Sequence[AnswerToolName] | None = None,
    ) -> int | None:
        """Streams the QA answer from `context`, launches any research brief, and schedules memory updates.

        Offers direct-to-Google inline markers (`<generate-music>`, `<generate-video>`, and
        `<deep-research>`) only when `GEMINI_API_KEY` is configured, and swaps the answer request
        onto the Gemini Interactions API when `yt_url` is set and the Gemini video gates pass.

        Args:
            system_prompt (str): Base QA system prompt before marker instructions are applied.
            context (ReplyContext): Pre-built conversation, link, and memory context.
            effort (Literal["low", "medium", "high"] | None): Reasoning effort selected by the
                router, or None to fall back to the selected candidate's default effort.
            allow_research (bool): Whether the channel supports opening a deep-research thread.
            yt_url (str | None): YouTube URL to watch via the Interactions API, or None.
            question (str): Mention-stripped user prompt recorded on the feedback snapshot.
            regen (RegenOptions | None): Regeneration depth, parent reply id, and excluded models.
            slow_model (SlowModelSettings | None): Preselected QA candidate for this turn, or
                None to sample from `runtime_models.slow_candidates`.
            selected_tools (Sequence[AnswerToolName] | None): Triage-selected built-in answer
                tools, or None to attach every tool supported by the chosen QA model.

        Returns:
            int | None: Discord message id of the final landed reply chunk, or None if not sent.
        """
        toolkit = self.toolkit
        # The TTS client refuses an empty key at construction, unlike the lazy proxy client.
        voice_generator = toolkit.voice_generator if self.config.api_key else None
        image_generator = toolkit.image_generator
        music_generator = toolkit.music_generator if self.config.gemini_key_configured else None
        video_generator = toolkit.video_generator if self.config.gemini_key_configured else None
        is_scheduled = self.surface.is_scheduled
        research_offered = (
            not is_scheduled and allow_research and self.config.gemini_key_configured
        )
        memory_writes_allowed = not is_scheduled
        server_memory_enabled = not is_scheduled and channel_is_public(
            guild=self.message.guild, channel=self.message.channel
        )
        cooldown_offered = self.config.cooldown.enabled and not is_scheduled
        schedules_offered = self.config.schedules_enabled and self.surface.kind == "gateway"
        # Keep `instructions` 100% deployment-static across DM, scheduled turns, threads,
        # private channels, and public guild channels for prefix caching; per-turn tool and tag
        # eligibility ride in `turn_context_block`.
        system_prompt = (
            f"{system_prompt}\n"
            f"{inline_tags_section(gemini_key_configured=self.config.gemini_key_configured, cooldown_enabled=self.config.cooldown.enabled, schedules_enabled=self.config.schedules_enabled)}"
        )
        available_tags = self._qa_available_tags(
            music_enabled=music_generator is not None,
            video_enabled=video_generator is not None,
            research_offered=research_offered,
            memory_writes_allowed=memory_writes_allowed,
            server_memory_enabled=server_memory_enabled,
            schedules_offered=schedules_offered,
            cooldown_offered=cooldown_offered,
            react_offered=not is_scheduled,
        )
        regen_count = regen.regen_count if regen is not None else 0
        regen_of_reply_message_id = regen.regen_of_reply_message_id if regen is not None else None
        resolved_slow_model, system_prompt, model_display_name = self._resolve_qa_model(
            effort=effort if effort is not None else (regen.forced_effort if regen else None),
            system_prompt=system_prompt,
            slow_model=slow_model,
            excluded_models=regen.excluded_models if regen is not None else frozenset(),
        )
        resolved_tools = resolved_slow_model.normalize_selected_tools(
            selected=(
                resolved_slow_model.available_tool_names
                if selected_tools is None
                else selected_tools
            )
        )
        dispatched_model.set(resolved_slow_model.name)
        answer_context = context.model_copy(
            update={
                "turn_context_block": _turn_context_with_turn_status(
                    turn_context_block=context.turn_context_block,
                    available_tools=resolved_tools,
                    available_tags=available_tags,
                )
            }
        )
        answer_input = answer_context.answer_input(config=self.config)

        decline_reason = (
            self._interactions_decline_reason(slow_model=resolved_slow_model)
            if yt_url is not None
            else None
        )
        use_interactions = yt_url is not None and decline_reason is None
        if resolved_slow_model.is_claude and not use_interactions:
            answer_input = apply_anthropic_cache_control(
                items=answer_input, context=context, include_capabilities=True
            )
        backend: Literal["responses", "interactions"] = (
            "interactions" if use_interactions else "responses"
        )
        set_turn_diagnostics(
            route="QA",
            effort=resolved_slow_model.effort,
            backend=backend,
            selected_tools=resolved_tools,
        )
        if decline_reason is not None:
            logfire.info(
                "gen_reply youtube watch declined; answering on the responses backend",
                message_id=self.message.id,
                reason=decline_reason,
                model=resolved_slow_model.name,
            )
        if use_interactions:
            # Persistent reaction outside the status chain; added before `ResponseStreamer` so
            # this REST round trip does not inflate answer latency measured from `created_at`.
            await self.surface.mark(emoji=YOUTUBE_EMOJI)

        user_id = self.message.author.id
        allow_regen = self.surface.kind == "gateway" and regen_count < max_regens_for(
            candidates=toolkit.runtime_models.slow_candidates_for(user_id=user_id)
        )
        media_parts_count = count_media_parts(answer_input=answer_input)
        triage = self.triage
        streamer = ResponseStreamer(
            message=self.message,
            surface=self.surface,
            server_memory_enabled=server_memory_enabled,
            memory_writes_allowed=memory_writes_allowed,
            repost_buried_preview=regen is None,
            memory_lookups=context.memory_credits,
            model_display_name=model_display_name,
            model_effort=resolved_slow_model.effort,
            show_effort=toolkit.runtime_models.slow_show_effort_for(user_id=user_id),
            backend=backend,
            voice_generator=voice_generator,
            image_generator=image_generator,
            music_generator=music_generator,
            video_generator=video_generator,
            media_delivery=self.media_delivery,
            input_builder=toolkit.input_builder_for(model=resolved_slow_model),
            feedback_view=(
                ReplyFeedbackView(allow_regen=allow_regen)
                if self.config.feedback_enabled
                else None
            ),
            on_final_message=self._feedback_hook(
                route="QA",
                default_model=resolved_slow_model.name,
                effort=resolved_slow_model.effort,
                backend=backend,
                question=question,
                regen_of_reply_message_id=regen_of_reply_message_id,
                build_telemetry=lambda active: ReplyTurnTelemetry(
                    requested_model=resolved_slow_model.name,
                    streaming=active.streaming,
                    input_tokens=active.input_tokens,
                    output_tokens=active.output_tokens,
                    cached_tokens=active.cached_tokens,
                    cache_write_tokens=active.cache_write_tokens,
                    cost_usd=active.cost_usd,
                    first_reasoning_seconds=active.first_reasoning_seconds,
                    first_token_seconds=active.first_token_seconds,
                    reasoning_chars=len(active.reasoning_content),
                    history_count=context.history_message_count,
                    anchor_reused=context.anchor_reused,
                    media_parts=media_parts_count,
                    link_blocks=len(context.link_blocks),
                    has_server_memory=context.server_memory_block is not None,
                    has_user_memory=context.memory_block is not None,
                    has_tone=context.tone_block is not None,
                    memory_users_count=context.memory_credits.total,
                    web_search_queries=active.tool_use.web_search_queries,
                    url_fetches=active.tool_use.url_fetches,
                    url_citations=active.tool_use.url_citations,
                    inline_voice=active.markers.voice_requested,
                    inline_images=active.markers.image_requests,
                    inline_music=bool(active.markers.music_prompt),
                    inline_video=bool(active.markers.video_prompt),
                    inline_research=bool(research_offered and active.markers.research_brief),
                    selected_tools=json.dumps(obj=list(resolved_tools)),
                    triage_model=triage.model if triage is not None else None,
                    triage_seconds=triage.elapsed_seconds if triage is not None else None,
                    triage_fallback=triage.fallback if triage is not None else None,
                    watch_video=triage.watch_video if triage is not None else None,
                    link_context_sources=(
                        json.dumps(obj=list(triage.link_context_sources))
                        if triage is not None
                        else None
                    ),
                    recall_user_ids=(
                        json.dumps(obj=list(triage.recall_user_ids))
                        if triage is not None
                        else None
                    ),
                    pre_answer_seconds=self.pre_answer_seconds,
                    cited_domains=(
                        json.dumps(obj=list(dict.fromkeys(active.tool_use.cited_domains)))
                        if active.tool_use.cited_domains is not None
                        else None
                    ),
                    inline_memory_writes=(
                        (len(active.markers.memory_notes) if memory_writes_allowed else 0)
                        + (len(active.markers.server_memory_notes) if server_memory_enabled else 0)
                    ),
                    inline_memory_forgets=(
                        len(active.markers.forget_notes) if memory_writes_allowed else 0
                    ),
                    inline_cooldown=bool(cooldown_offered and active.markers.cooldown is not None),
                ),
            ),
        )
        logfire.info(
            "gen_reply answer dispatch",
            message_id=self.message.id,
            model=resolved_slow_model.name,
            backend=backend,
            streaming=True,
            effort=resolved_slow_model.effort,
            input_blocks=len(answer_input),
            history=len(context.hist_messages),
            reference=len(context.reference_messages),
            link_blocks=len(context.link_blocks),
            media_parts=media_parts_count,
            server_memory=context.server_memory_block is not None,
            user_memory=context.memory_block is not None,
            tone=context.tone_block is not None,
            # Joined string avoids multi-line list formatting in the console exporter.
            markers=(
                ",".join(tag.strip("<>") for tag in available_tags) if available_tags else "none"
            ),
            tools=",".join(resolved_tools) if resolved_tools else "none",
        )
        with logfire.span(
            "gen_reply answer",
            model=resolved_slow_model.name,
            backend=backend,
            message_id=self.message.id,
        ):
            full_reply = await self._deliver_qa_answer(
                streamer=streamer,
                slow_model=resolved_slow_model,
                instructions=system_prompt,
                answer_input=answer_input,
                yt_url=yt_url if use_interactions else None,
                selected_tools=resolved_tools,
            )
        await self._sync_post_stream_reply(streamer=streamer)
        if not is_scheduled and streamer.markers.reaction_emoji:
            await self.surface.mark(emoji=streamer.markers.reaction_emoji)
        if schedules_offered:
            await self._apply_schedule_markers(streamer=streamer)
        if cooldown_offered:
            await self._apply_cooldown_marker(
                context=context,
                streamer=streamer,
                model_name=streamer.model_name or resolved_slow_model.name,
            )
        # Launch after streaming finishes so thread creation never races the reply's media edit.
        if research_offered and streamer.markers.research_brief:
            await maybe_launch_research(
                bot=self.toolkit.bot,
                message=self.message,
                anchor=streamer.reply,
                brief=streamer.markers.research_brief,
            )
        if memory_writes_allowed:
            self._schedule_memory_updates(
                context=context, full_reply=full_reply, streamer=streamer
            )
        return streamer.last_reply.id if streamer.last_reply is not None else None

    async def _sync_post_stream_reply(self, streamer: ResponseStreamer) -> None:
        """Persists extra chunk IDs and inline-media cost, then applies quota and recap hooks."""
        await self._sync_extra_reply_chunk_ids(streamer=streamer)
        await self._sync_inline_media_cost(streamer=streamer)
        await self._apply_quota_warning_footer(streamer=streamer)
        await self._apply_recap_hooks(streamer=streamer)

    async def _apply_recap_hooks(self, streamer: ResponseStreamer) -> None:
        """Appends a best-effort recap ready footer and triggers background prewarm on QA turns."""
        if self.surface.is_scheduled:
            return
        user_id = self.message.author.id
        can_append = getattr(streamer, "can_append_footer_line", None)
        if streamer.last_reply is not None and (can_append is None or can_append()):
            recap_line = await consume_recap_ready_footer(bot=self.toolkit.bot, user_id=user_id)
            if recap_line is not None:
                await streamer.set_recap_note(line=recap_line)
        trigger_recap_prewarm(bot=self.toolkit.bot, user_id=user_id)

    async def _apply_quota_warning_footer(self, streamer: ResponseStreamer) -> None:
        """Appends a near-limit AI quota warning line after QA and inline-media cost is saved."""
        user_id = self.message.author.id
        policy = load_bot_config().global_config.reply.quota.for_user(user_id=user_id)
        if not policy.enabled or policy.warning_threshold <= 0.0:
            return
        try:
            status = await get_user_quota_status(user_id=user_id)
        except Exception as exc:
            # Broad on purpose: best-effort quota warning must never fail a delivered reply.
            logfire.warn(
                "Failed to compute post-turn AI quota warning footer",
                message_id=self.message.id,
                user_id=user_id,
                error_type=type(exc).__name__,
                _exc_info=exc,
            )
            return
        warning_line = format_quota_warning_footer(status=status)
        if warning_line is not None:
            await streamer.set_quota_note(line=warning_line)

    async def _apply_schedule_markers(self, streamer: ResponseStreamer) -> None:
        """Persists inline schedule markers after QA finalization and writes the `⏰` status footer."""
        markers = streamer.markers
        if not (markers.set_schedules or markers.stop_schedules or markers.remove_schedules):
            return
        try:
            outcomes = await apply_schedule_batch(
                user_id=self.message.author.id,
                guild_id=self.surface.guild_id,
                channel_id=self.message.channel.id,
                source_message_id=self.message.id,
                remove_raws=markers.remove_schedules,
                stop_raws=markers.stop_schedules,
                set_raws=markers.set_schedules,
                allow_all_compartments=self.surface.is_direct_message,
                source_created_at=self.message.created_at,
                min_lead_exempt=await is_bot_owner(
                    bot=self.toolkit.bot, user_id=self.message.author.id
                ),
            )
        except Exception as exc:
            # Broad on purpose: best-effort schedule persistence must never fail a delivered reply.
            logfire.warn(
                "Failed to apply inline schedule markers",
                message_id=self.message.id,
                user_id=self.message.author.id,
                error_type=type(exc).__name__,
                _exc_info=exc,
            )
            return
        if any(item.ok for item in outcomes) and self.toolkit.on_schedule_change is not None:
            self.toolkit.on_schedule_change()
        note = format_schedule_outcomes_note(outcomes=outcomes)
        if note:
            await streamer.set_schedule_note(line=note)
        logfire.info(
            "gen_reply schedule markers applied",
            message_id=self.message.id,
            user_id=self.message.author.id,
            guild_id=self.surface.guild_id,
            channel_id=self.message.channel.id,
            succeeded=sum(1 for item in outcomes if item.ok),
            failed=sum(1 for item in outcomes if not item.ok),
        )

    async def _apply_cooldown_marker(
        self, context: ReplyContext, streamer: ResponseStreamer, model_name: str
    ) -> None:
        """Persists a `<cooldown>` marker after QA finalization if every guardrail passes."""
        cooldown = streamer.markers.cooldown
        if not self.config.cooldown.enabled or cooldown is None:
            return
        target_id = cooldown.target_user_id or self.message.author.id
        bot_user = self.toolkit.bot.user
        if target_id not in context.scoped_user_ids:
            logfire.info(
                "gen_reply user cooldown skipped",
                reason="not_in_scope",
                target_user_id=target_id,
                triggered_by_user_id=self.message.author.id,
                message_id=self.message.id,
            )
            return
        if bot_user is not None and target_id == bot_user.id:
            logfire.info(
                "gen_reply user cooldown skipped",
                reason="self",
                target_user_id=target_id,
                triggered_by_user_id=self.message.author.id,
                message_id=self.message.id,
            )
            return
        if await is_bot_owner(bot=self.toolkit.bot, user_id=target_id):
            logfire.info(
                "gen_reply user cooldown skipped",
                reason="owner",
                target_user_id=target_id,
                triggered_by_user_id=self.message.author.id,
                message_id=self.message.id,
            )
            return
        now = datetime.now(tz=UTC)
        try:
            existing = await get_active_restriction(
                user_id=target_id, include_cooldown=True, now=now
            )
            if existing is not None:
                if existing.kind == "ban":
                    logfire.info(
                        "gen_reply user cooldown skipped",
                        reason="banned",
                        target_user_id=target_id,
                        triggered_by_user_id=self.message.author.id,
                        message_id=self.message.id,
                    )
                else:
                    logfire.info(
                        "gen_reply user cooldown skipped",
                        reason="already_active",
                        target_user_id=target_id,
                        triggered_by_user_id=self.message.author.id,
                        message_id=self.message.id,
                        remaining_seconds=existing.remaining_seconds,
                    )
                return
            settings = self.config.cooldown
            ladder = settings.durations_seconds
            window_hours = settings.window_hours
            prior_count = (
                await count_recent_ai_cooldowns(
                    user_id=target_id, window_hours=window_hours, now=now
                )
                if window_hours > 0
                else 0
            )
            strike_count = prior_count + 1
            auto_banned = settings.auto_ban_after_ladder and strike_count > len(ladder)
            duration_seconds = resolve_ai_cooldown_seconds(prior_count=prior_count, ladder=ladder)
            escalated = duration_seconds > ladder[0]
            reply_message_id = streamer.last_reply.id if streamer.last_reply is not None else None
            await record_user_restriction(
                target_user_id=target_id,
                kind="ban" if auto_banned else "cooldown",
                source="ai",
                reason=cooldown.reason,
                triggered_by_user_id=self.message.author.id,
                guild_id=self.surface.guild_id,
                channel_id=self.message.channel.id,
                source_message_id=self.message.id,
                reply_message_id=reply_message_id,
                model=model_name,
                expires_at=None if auto_banned else now + timedelta(seconds=duration_seconds),
                created_at=now,
            )
            logfire.info(
                "gen_reply user cooldown applied",
                target_user_id=target_id,
                triggered_by_user_id=self.message.author.id,
                guild_id=self.surface.guild_id,
                channel_id=self.message.channel.id,
                message_id=self.message.id,
                reply_message_id=reply_message_id,
                model=model_name,
                kind="ban" if auto_banned else "cooldown",
                auto_banned=auto_banned,
                cooldown_seconds=None if auto_banned else duration_seconds,
                strike_count=strike_count,
                window_hours=window_hours,
                escalated=escalated,
                reason=cooldown.reason,
            )
        except Exception as exc:
            # Broad on purpose: best-effort cooldown persistence must never fail a delivered reply.
            logfire.warn(
                "Failed to persist user cooldown",
                target_user_id=target_id,
                message_id=self.message.id,
                error_type=type(exc).__name__,
                _exc_info=exc,
            )
            return
        if auto_banned:
            note = format_auto_ban_note(strike_count=strike_count, window_hours=window_hours)
        else:
            note = format_cooldown_note(
                duration_seconds=duration_seconds,
                strike_count=strike_count,
                window_hours=window_hours,
                escalated=escalated,
            )
        await streamer.set_cooldown_note(line=note)

    async def _sync_extra_reply_chunk_ids(self, streamer: ResponseStreamer) -> None:
        """Persists all chunk ids if hosted-link media appended a follow-up after `on_final_message`."""
        if (
            not self.config.feedback_enabled
            or streamer.last_reply is None
            or not streamer.reply_messages
            or streamer.reply_messages[-1].id == streamer.last_reply.id
        ):
            return
        try:
            await update_reply_message_ids(
                reply_message_id=streamer.last_reply.id,
                reply_message_ids=[msg.id for msg in streamer.reply_messages],
            )
        except Exception as exc:
            # Broad on purpose: best-effort chunk-id update must not fail a delivered reply.
            logfire.warn(
                "Failed to update reply_message_ids after hosted-link follow-up",
                message_id=self.message.id,
                reply_message_id=streamer.last_reply.id,
                error_type=type(exc).__name__,
                _exc_info=exc,
            )

    async def _sync_inline_media_cost(self, streamer: ResponseStreamer) -> None:
        """Adds inline media USD spend onto `reply_turn.cost_usd` after inline media finishes."""
        inline_cost = streamer.inline_media_telemetry.cost_usd
        if not self.config.feedback_enabled or streamer.last_reply is None or inline_cost is None:
            return
        try:
            await add_reply_turn_cost(
                reply_message_id=streamer.last_reply.id, additional_cost_usd=inline_cost
            )
        except Exception as exc:
            # Broad on purpose: best-effort cost sync must not fail a delivered reply.
            logfire.warn(
                "Failed to add inline media cost onto reply_turn",
                message_id=self.message.id,
                reply_message_id=streamer.last_reply.id,
                inline_media_cost=inline_cost,
                error_type=type(exc).__name__,
                _exc_info=exc,
            )

    def _schedule_memory_updates(
        self, context: ReplyContext, full_reply: str, streamer: ResponseStreamer
    ) -> None:
        """Schedules per-author and per-server memory reviews using message and surface scopes."""
        message = self.message
        memory_message_list = target_centered_memory_messages(
            hist_messages=context.hist_messages,
            reference_messages=context.reference_messages,
            current_message=context.current_message,
            target_user_id=message.author.id,
        )
        # Server memory requires a real guild and `@everyone` visibility so private channels
        # never leak into shared memory.
        guild = message.guild
        server_eligible = guild is not None and channel_is_public(
            guild=guild, channel=message.channel
        )
        remember_notes = tuple(streamer.markers.memory_notes)
        forget_notes = tuple(streamer.markers.forget_notes)
        server_notes = tuple(streamer.markers.server_memory_notes) if server_eligible else ()
        user_report, server_report = memory_reports_for(
            streamer=streamer,
            expect_user=bool(remember_notes or forget_notes),
            expect_server=bool(server_notes),
        )
        # Use `surface.guild_id` so source compartments match what reads look up.
        schedule_memory_update(
            scope=user_scope(user_id=message.author.id),
            subject=user_subject(user_id=message.author.id, guild_id=self.surface.guild_id),
            message_list=memory_message_list,
            full_reply=full_reply,
            writer=self.toolkit.memory_writer,
            identity=render_author_identity(
                display_name=message.author.display_name,
                username=message.author.name,
                user_id=message.author.id,
            ),
            remember_notes=remember_notes,
            forget_notes=forget_notes,
            report=user_report,
        )
        if guild is None or not server_eligible:
            return
        schedule_memory_update(
            scope=server_scope(server_id=guild.id),
            subject=server_subject(server_id=guild.id),
            message_list=context.message_list,
            full_reply=full_reply,
            writer=self.toolkit.memory_writer,
            identity=render_server_identity(server_name=guild.name, server_id=guild.id),
            remember_notes=server_notes,
            report=server_report,
        )
