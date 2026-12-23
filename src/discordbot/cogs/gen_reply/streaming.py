"""Streams a Responses API reply onto a Discord message."""

import re
from http import HTTPStatus
import time
from typing import Final, Literal, NoReturn, TypedDict
from collections.abc import Callable, Sequence, Awaitable, AsyncIterator

from openai import APITimeoutError
import logfire
from nextcord import Message, NotFound, MessageFlags, HTTPException, AllowedMentions
from pydantic import Field, BaseModel, ConfigDict, PrivateAttr, SkipValidation
from nextcord.ui import View
from nextcord.utils import escape_mentions
from nextcord.components import Container
from openai.types.responses import Response, ResponseUsage, ResponseStreamEvent

from discordbot.typings.memory import MemoryCredits
from discordbot.utils.llm_errors import (
    InteractionsTimeoutError,
    llm_status_code,
    is_retryable_llm_error,
)
from discordbot.cogs.gen_reply.input import MessageInputBuilder
from discordbot.cogs.gen_reply.v2_ui import (
    DISCORD_V2_TEXT_LIMIT,
    DISCORD_V2_MAX_COMPONENTS,
    V2StaticView,
    v2_message_flags,
    count_v2_components,
    build_v2_reply_container,
    container_text_utf16_length,
    failure_notice_overhead_bytes,
    failure_notice_overhead_utf16,
    build_failure_notice_container,
)
from discordbot.utils.discord_embeds import DISCORD_MESSAGE_LIMIT, DISCORD_V2_BYTE_LIMIT
from discordbot.utils.discord_errors import is_payload_too_large, report_discord_failure
from discordbot.utils.llm_transcript import render_usage_footer
from discordbot.utils.media_delivery import MediaDeliveryPlanner
from discordbot.utils.preview_editor import CadencePreviewEditor
from discordbot.cogs.gen_reply.markers import (
    InlineMarkers,
    extract_inline_markers,
    scrub_markers_for_preview,
)
from discordbot.cogs.gen_reply.surface import TurnSurface
from discordbot.utils.discord_markdown import sanitize_discord_markdown
from discordbot.cogs.gen_reply.chunking import split_reply_for_discord, split_reply_for_v2_cards
from discordbot.cogs.gen_reply.tool_use import AnswerToolUse
from discordbot.utils.discord_components import v2_tree_utf8_bytes, v2_components_utf8_bytes
from discordbot.cogs.gen_reply.generation import (
    ImageGenerator,
    MusicGenerator,
    VideoGenerator,
    VoiceGenerator,
    MediaRenderTelemetry,
    speechify_discord_markup,
)
from discordbot.cogs.gen_reply.turn_state import current_answer_streamer
from discordbot.cogs.gen_reply.inline_media import InlineMediaAttacher
from discordbot.cogs.gen_reply.status_marks import (
    ANSWER_EMOJI,
    MEMORY_READ_EMOJI,
    MEMORY_WRITE_EMOJI,
)
from discordbot.cogs.gen_reply.feedback_views import FEEDBACK_POLICY_NOTE

# Unwrap backticked Discord mentions (`<@id>`, `<@&id>`, `<#id>`) that Gemini sometimes emits.
CODED_MENTION_RE = re.compile(r"`(<(?:@[!&]?|#)\d+>)`")

# Shown before background memory review finishes, then replaced in place.
MEMORY_PENDING_NOTE = f"-# {MEMORY_WRITE_EMOJI} 正在整理記憶⋯"

# Window caps for the live thinking preview; char budget bounds wrapped paragraphs.
REASONING_PREVIEW_MAX_LINES = 4
REASONING_PREVIEW_MAX_CHARS = 320

# An answer that took at least this long gets `SLOW_REPLY_NOTICE` in its footer.
SLOW_REPLY_NOTICE_SECONDS: Final[float] = 120.0
SLOW_REPLY_NOTICE = "-# ⏳ 當前為尖峰時段, 回應慢屬正常現象"


class _EditKwargs(TypedDict, total=False):
    """Typed optional kwargs forwarded to `Message.edit` without passing None sentinels."""

    content: str
    view: View


class IncompleteAnswerError(Exception):
    """An answer stream that ended without completing; its message is user-facing."""

    def __init__(self, reason: str) -> None:
        """Creates an incomplete-answer error with a user-facing notice for `reason`.

        Args:
            reason (str): Backend reason (`content_filter`, `max_output_tokens`, Interactions
                status, `incomplete`, or `no_terminal_event`).
        """
        if reason == "content_filter":
            notice = "這則回覆被模型供應商的內容審查攔截了，換個說法再試一次看看。"
        elif reason == "max_output_tokens":
            notice = "這則回覆超過單次輸出長度上限而被截斷了。"
        else:
            notice = f"這次回覆還沒寫完就中斷了（{reason}），請再試一次。"
        super().__init__(notice)
        self.reason = reason


class AnswerStreamError(Exception):
    """A stream-level error emitted via `response.failed` or `error` SSE events."""

    def __init__(self, message: str, code: str | None = None) -> None:
        """Creates an answer stream error carrying the upstream message and mapped status.

        Args:
            message (str): Upstream error message from the failed response or error event.
            code (str | None): OpenAI Responses error code or decimal HTTP status string.
        """
        super().__init__(message)
        status_codes = {
            "server_error": HTTPStatus.INTERNAL_SERVER_ERROR.value,
            "rate_limit_exceeded": HTTPStatus.TOO_MANY_REQUESTS.value,
            "request_timeout": HTTPStatus.REQUEST_TIMEOUT.value,
            "insufficient_quota": HTTPStatus.PAYMENT_REQUIRED.value,
            "authentication_error": HTTPStatus.UNAUTHORIZED.value,
            "permission_error": HTTPStatus.FORBIDDEN.value,
            "not_found_error": HTTPStatus.NOT_FOUND.value,
            "invalid_request_error": HTTPStatus.BAD_REQUEST.value,
            "invalid_prompt": HTTPStatus.BAD_REQUEST.value,
        }
        if code is None:
            status_code: int | None = None
        elif code in status_codes:
            status_code = status_codes[code]
        elif code.isascii() and code.isdecimal():
            status_code = int(code)
        else:
            status_code = None
        self.code = code
        self.status_code = status_code


class ResponseStreamer(BaseModel):
    """Renders one streaming Responses API reply onto a Discord message.

    `consume` reads the stream while a background task edits Discord on a fixed cadence;
    `finalize_reply` writes the usage footer, optional memory credits, and inline generated media.
    """

    model_config = ConfigDict(arbitrary_types_allowed=True)

    message: SkipValidation[Message] = Field(
        ..., description="The Discord message being answered and replied to."
    )
    surface: TurnSurface = Field(
        ..., description="Where this reply goes, and where its status reactions land."
    )
    stored_content: str = Field(default="", description="The accumulated reply text.")
    reasoning_content: str = Field(
        default="", description="The accumulated reasoning-summary text shown before content."
    )
    reply: SkipValidation[Message | None] = Field(
        default=None, description="The Discord reply message, created lazily on the first delta."
    )
    last_reply: SkipValidation[Message | None] = Field(
        default=None,
        description="Final Discord message written for this reply (last chunk when chunked).",
    )
    reply_messages: SkipValidation[list[Message]] = Field(
        default_factory=list,
        description="All Discord messages written for this reply in send order (parent plus follow-ups).",
    )
    feedback_view: SkipValidation[View | None] = Field(
        default=None,
        description="Optional persistent feedback view attached to the final reply message.",
    )
    on_final_message: Callable[["ResponseStreamer"], Awaitable[None]] | None = Field(
        default=None,
        description=(
            "Optional async hook called immediately after the final message lands (with feedback "
            "buttons attached) and before inline media generation starts."
        ),
    )
    carries_turn_notices: bool = Field(
        default=True,
        description=(
            "Whether `reply` is the turn's own surface, so the pending memory note, V2 long-reply "
            "upgrade, and failure notice belong on it. False for a media persona reply, which "
            "renders onto the DELIVERED image or video -- the deliverable itself must never be "
            "replaced or overwritten by an error."
        ),
    )
    server_memory_enabled: bool = Field(
        default=False,
        description=(
            "Whether `<write-server-memory>` notes from this turn will be scheduled (public "
            "guild channels only), gating the pending memory note."
        ),
    )
    repost_buried_preview: bool = Field(
        default=False,
        description=(
            "Whether a thinking preview that newer channel messages buried is re-sent at the "
            "bottom when the answer starts, so the answer does not land out of sight. False on "
            "regenerations and media persona replies; DMs and scheduled turns never repost."
        ),
    )
    memory_writes_allowed: bool = Field(
        default=True,
        description=(
            "Whether personal `<write-memory>` / `<forget-memory>` notes from this turn will be "
            "scheduled (False on schedule-triggered turns), gating the pending memory note."
        ),
    )
    displayed_content: str = Field(
        default="", description="The text last written to the Discord reply."
    )
    content_started: bool = Field(
        default=False, description="Whether the stream has seen its first non-newline text delta."
    )
    preview_interval_seconds: float = Field(
        default=1.0, description="Cadence of the snapshot editor's Discord edits while streaming."
    )
    model_name: str = Field(
        default="", description="The model name reported by the stream, for the usage footer."
    )
    model_display_name: str = Field(
        default="",
        description=(
            "Optional display label shown in the Discord usage footer in place of `model_name`; "
            "pricing, logs, and `reply_turn` still read the real `model_name`."
        ),
    )
    model_effort: str = Field(
        default="",
        description=(
            "Route-decided reasoning effort recorded in logs and optionally shown next to the "
            "model label in the footer when `show_effort` is true."
        ),
    )
    show_effort: bool = Field(
        default=True,
        description=(
            "Whether to append `(<model_effort>)` to the visible model label in the Discord "
            "usage footer; logs and `reply_turn` always record the real `model_effort`."
        ),
    )
    backend: Literal["responses", "interactions"] = Field(
        default="responses",
        description="Which answer surface produced this stream, logged so a metric only one of "
        "them reports is not read as an absence on the other.",
        examples=["responses", "interactions"],
    )
    streaming: bool = Field(
        default=True,
        description=(
            "Whether this reply streamed from the model; logged on finalization for telemetry."
        ),
    )
    tool_use: AnswerToolUse = Field(
        default_factory=AnswerToolUse,
        description=(
            "What the answer's search and URL tools did, filled from the completed response on "
            "the Responses backend and by the stream adapter on the Interactions one."
        ),
    )
    input_tokens: int = Field(default=0, description="Input tokens reported by the stream.")
    output_tokens: int = Field(default=0, description="Output tokens reported by the stream.")
    cached_tokens: int = Field(
        default=0, description="Cached input read tokens reported by the stream."
    )
    cache_write_tokens: int = Field(
        default=0, description="Cache-creation input tokens reported by the stream."
    )
    cost_usd: float | None = Field(
        default=None,
        description="Estimated USD cost computed during finalization, or None when unpriced.",
    )
    inline_media_telemetry: MediaRenderTelemetry = Field(
        default_factory=MediaRenderTelemetry,
        description="Accumulated token usage and USD cost across inline media rendered for this reply.",
    )
    first_reasoning_seconds: float | None = Field(
        default=None,
        description="Elapsed seconds from streamer creation to the first non-empty reasoning delta.",
    )
    first_token_seconds: float | None = Field(
        default=None,
        description="Elapsed seconds from streamer creation to the first non-empty content delta.",
    )
    memory_lookups: MemoryCredits = Field(
        default_factory=MemoryCredits,
        description="Credits for the users whose stored memory was injected, for the footer.",
    )
    markers: InlineMarkers = Field(
        default_factory=lambda: InlineMarkers(cleaned_text=""),
        description=(
            "What the finished reply's inline markers asked for, extracted once the stream "
            "ends. The streamer renders the media itself; the research brief and the memory "
            "notes are the caller's, which launches research only after the reply's one media "
            "edit and owns whose memory each note is written to. A media persona reply never "
            "sees the marker instructions, so those stay empty there."
        ),
    )
    voice_generator: SkipValidation[VoiceGenerator | None] = Field(
        default=None,
        description="TTS engine for spoken replies; None disables voice for this reply.",
    )
    voice_text: str = Field(
        default="",
        description="Speechified text of the <generate-voice> segment used as the spoken-clip input.",
    )
    image_generator: SkipValidation[ImageGenerator | None] = Field(
        default=None,
        description="Inline-image renderer; None disables inline <generate-image> for this reply.",
    )
    input_builder: SkipValidation[MessageInputBuilder | None] = Field(
        default=None,
        description=(
            "Loads the message's uploaded images so an inline <generate-image> edits them and an "
            "inline <generate-video> references them."
        ),
    )
    music_generator: SkipValidation[MusicGenerator | None] = Field(
        default=None,
        description="Inline-music renderer; None disables inline <generate-music> for this reply.",
    )
    video_generator: SkipValidation[VideoGenerator | None] = Field(
        default=None,
        description="Inline-video renderer; None disables inline <generate-video> for this reply.",
    )
    media_delivery: MediaDeliveryPlanner = Field(
        ..., description="Decides attach-vs-host-vs-drop for generated media."
    )
    created_at: float = Field(
        default_factory=time.monotonic,
        description=(
            "Monotonic creation time; the streamer is constructed right before the answer "
            "request, so the first-content-delta log measures answer-call-to-first-token."
        ),
    )
    _editor: CadencePreviewEditor | None = PrivateAttr(default=None)
    # Final cleaned reply body before any hosted-link, hint, memory, or footer lines.
    _body_text: str = PrivateAttr(default="")
    # Hosted media URL block spliced above hint/memory/footer when it fits DISCORD_MESSAGE_LIMIT.
    _hosted_block: str = PrivateAttr(default="")
    # Appended footer, kept so media and memory edits splice above it for USAGE_FOOTER_RE.
    _usage_footer: str = PrivateAttr(default="")
    # Active memory footnote on reply, replaced in place and stripped from returned text.
    _memory_note: str = PrivateAttr(default="")
    # Active schedule status footnote on reply, replaced in place and stripped from returned text.
    _schedule_note: str = PrivateAttr(default="")
    # Active AI cooldown/auto-ban footnote on reply, stripped from returned text like _schedule_note.
    _cooldown_note: str = PrivateAttr(default="")
    # Active near-limit AI quota warning line rendered after `_usage_footer` so USAGE_FOOTER_RE strips it.
    _quota_note: str = PrivateAttr(default="")
    # Final chunk content before `_quota_note`, used to append quota warnings on chunked replies.
    _last_chunk_content: str = PrivateAttr(default="")
    # Active inline-media failure notice lines, stripped from returned text like _memory_note.
    _hint_line: str = PrivateAttr(default="")
    # True if reply was deleted mid-stream or its schedule was cancelled before delivery,
    # suppressing inline-media attachment and notices.
    _reply_deleted: bool = PrivateAttr(default=False)
    # True while `reply` shows only the thinking preview, before any answer text landed on it.
    _thinking_shown: bool = PrivateAttr(default=False)
    # True once the finalized reply (or landed failure) is rendered as a Components V2 Container.
    _is_v2_reply: bool = PrivateAttr(default=False)
    # Body markdown carried on the final V2 card (`last_reply`) for post-finalization re-renders.
    _v2_final_card_body: str = PrivateAttr(default="")
    # Native attachment filenames landed on the final V2 card so note edits keep MediaGallery/FileDisplay.
    _v2_attached_filenames: list[str] = PrivateAttr(default_factory=list)
    _answer_seconds: float = PrivateAttr(default=0.0)

    @property
    def answer_seconds(self) -> float:
        """Returns elapsed seconds from streamer creation through stream completion."""
        return self._answer_seconds

    def _render_preview(self) -> str:
        """Returns the preview text: scrubbed content once started, else a reasoning tail."""
        if self.content_started:
            return sanitize_discord_markdown(
                text=scrub_markers_for_preview(text=self.stored_content)
            )[:DISCORD_MESSAGE_LIMIT]
        if not self.reasoning_content:
            return ""
        # Escape mentions so transient thinking text never pings.
        tail = escape_mentions(self.reasoning_content[-1500:])
        lines = [line for line in tail.splitlines() if line.strip()]
        header = f"-# {ANSWER_EMOJI} Thinking..."
        budget = REASONING_PREVIEW_MAX_CHARS
        kept: list[str] = []
        for line in reversed(lines[-REASONING_PREVIEW_MAX_LINES:]):
            if len(line) > budget:
                if not kept:
                    kept.append(f"…{line[-budget:]}")
                break
            kept.append(line)
            budget -= len(line) + 1
        kept.reverse()
        return "\n".join([header, *(f"-# {line}" for line in kept)])

    async def _write_preview_snapshot(self) -> None:
        """Writes the latest preview snapshot to the Discord reply, skipping no-ops."""
        preview = self._render_preview()
        if not preview or preview == self.displayed_content:
            return
        if self.reply is None:
            self.reply = await self.surface.send_or_unparented(
                content=preview,
                unparented_log="Source message deleted before reply; sending unparented",
            )
        elif not (self.content_started and await self._repost_buried_preview(content=preview)):
            try:
                await self.reply.edit(content=preview)
            except NotFound:
                self._reply_deleted = True
                self.reply = None
                raise
        self.displayed_content = preview
        self._thinking_shown = not self.content_started

    async def _replace_reply_message(  # noqa: PLR0913 -- unifies buried-preview repost, V2 upgrade, and V2 failure landing
        self,
        content: str | None = None,
        view: View | None = None,
        flags: MessageFlags | None = None,
        allowed_mentions: AllowedMentions | None = None,
        unparented_log: str | None = None,
        replaced_log: str | None = None,
        send_failure_message: str = "Could not replace the reply message",
        send_not_found_level: Literal["info", "warn"] = "warn",
        delete_failure_message: str = "Could not delete the previous reply message",
        reraise_send_error: bool = False,
    ) -> Message | None:
        """Sends a fresh reply first, then best-effort deletes the previous `self.reply`.

        Sending before deleting ensures a failed send leaves the previous reply intact. Shared by
        buried-preview reposts, plain-text -> Components V2 finalization upgrades, and V2 failure
        landings (and cleanly extensible if live previews later migrate to V2).
        """
        previous = self.reply
        try:
            replacement = await self.surface.send_or_unparented(
                content=content,
                view=view,
                flags=flags,
                allowed_mentions=allowed_mentions,
                unparented_log=unparented_log,
            )
        except HTTPException as exc:
            if reraise_send_error:
                raise
            report_discord_failure(
                error=exc,
                not_found_message=send_failure_message,
                not_found_level=send_not_found_level,
                forbidden_message=send_failure_message,
                other_message=send_failure_message,
                message_id=self.message.id,
                reply_id=previous.id if previous is not None else None,
            )
            return None
        self.reply = replacement
        if replaced_log is not None:
            logfire.info(
                replaced_log,
                message_id=self.message.id,
                old_reply_id=previous.id if previous is not None else None,
                reply_id=replacement.id,
            )
        if previous is not None:
            try:
                await previous.delete()
            except HTTPException as exc:
                report_discord_failure(
                    error=exc,
                    forbidden_message=delete_failure_message,
                    other_message=delete_failure_message,
                    message_id=self.message.id,
                    reply_id=previous.id,
                )
        return replacement

    async def _repost_buried_preview(self, content: str, view: View | None = None) -> bool:
        """Returns whether `content` went out as a fresh reply replacing a buried thinking preview.

        Sends the new reply before deleting the old preview, so a refused send leaves the caller
        editing the preview in place and the answer is never lost.
        """
        preview = self.reply
        if (
            preview is None
            or not self._thinking_shown
            or not self.repost_buried_preview
            or self.surface.guild_id is None
            or self.surface.is_scheduled
        ):
            return False
        # Compare snowflakes, not identity: the gateway caches the preview only after its REST send
        # returns, so `last_message_id` can still name an older message that does not bury it.
        last_message_id = getattr(self.message.channel, "last_message_id", None)
        if last_message_id is None or last_message_id <= preview.id:
            return False
        replacement = await self._replace_reply_message(
            content=content,
            view=view,
            unparented_log="Source message deleted before reposting; sending unparented",
            replaced_log="gen_reply reposted a buried thinking preview",
            send_failure_message="Could not repost the buried preview; editing it in place",
            send_not_found_level="warn",
            delete_failure_message="Could not delete the buried thinking preview",
        )
        return replacement is not None

    def _preview_editor(self) -> CadencePreviewEditor:
        """Returns the cadence editor driving live Discord preview edits for this streamer."""
        if self._editor is None:
            self._editor = CadencePreviewEditor(
                write_snapshot=self._write_preview_snapshot,
                interval_seconds=self.preview_interval_seconds,
                message_id=self.message.id,
                channel_id=self.message.channel.id,
                deleted_log="Reply deleted while streaming; stopping preview edits",
                forbidden_log="Channel refused a preview write; stopping preview edits",
                error_log="Preview snapshot edit failed; continuing to stream",
                crash_log=(
                    "Preview editor task crashed; the reply still finalizes without live preview"
                ),
            )
        return self._editor

    async def _write_final_message(self, content: str, footer: str) -> None:
        """Writes the final reply and overflow chunks via `surface`; no-ops if deleted."""
        parent_content, follow_up_chunks = split_reply_for_discord(content=content, footer=footer)
        parent_view = self.feedback_view if not follow_up_chunks else None
        # Record reply here when no preview ran so later media edits target it.
        if self.reply is None:
            self.reply = await self.surface.send_or_unparented(
                content=parent_content,
                view=parent_view,
                unparented_log="Source message deleted before reply; sending unparented",
            )
        elif not await self._repost_buried_preview(content=parent_content, view=parent_view):
            edit_kwargs: _EditKwargs = {"content": parent_content}
            if parent_view is not None:
                edit_kwargs["view"] = parent_view
            try:
                await self.reply.edit(**edit_kwargs)
            except NotFound:
                logfire.info(
                    "Reply deleted while streaming; finishing without the final edit",
                    message_id=self.message.id,
                    reply_id=self.reply.id,
                )
                self.reply = None
                self.last_reply = None
                self.reply_messages = []
                self._reply_deleted = True
                return
        self.reply_messages = [self.reply]
        previous = self.reply
        for index, chunk in enumerate(follow_up_chunks):
            chunk_view = self.feedback_view if index == len(follow_up_chunks) - 1 else None
            previous = await self.surface.follow_up(
                previous=previous, content=chunk, view=chunk_view
            )
            self.reply_messages.append(previous)
        self.last_reply = previous
        self._last_chunk_content = follow_up_chunks[-1] if follow_up_chunks else parent_content

    def _v2_status_notes(
        self,
        hint_line: str | None = None,
        schedule_note: str | None = None,
        cooldown_note: str | None = None,
        memory_note: str | None = None,
    ) -> list[str]:
        """Returns active `-#` status lines in canonical display order for a V2 reply card."""
        hint = self._hint_line if hint_line is None else hint_line
        schedule = self._schedule_note if schedule_note is None else schedule_note
        cooldown = self._cooldown_note if cooldown_note is None else cooldown_note
        memory = self._memory_note if memory_note is None else memory_note
        return [note for note in (hint, schedule, cooldown, memory) if note]

    def _v2_footer_lines(self, quota_note: str | None = None) -> str:
        """Returns the combined usage footer and optional near-limit quota warning for a V2 card."""
        quota = self._quota_note if quota_note is None else quota_note
        footer = self._usage_footer.lstrip("\n")
        if quota:
            return f"{footer}\n{quota}" if footer else quota
        return footer

    def _build_v2_final_container(  # noqa: PLR0913 -- mirrors independent V2 reply card sections
        self,
        body: str | None = None,
        attached_filenames: Sequence[str] | None = None,
        hosted_block: str | None = None,
        hint_line: str | None = None,
        schedule_note: str | None = None,
        cooldown_note: str | None = None,
        memory_note: str | None = None,
        quota_note: str | None = None,
    ) -> Container:
        """Builds the final Components V2 `Container` carrying body, media, controls, and footer."""
        return build_v2_reply_container(
            body=self._v2_final_card_body if body is None else body,
            media_filenames=self._v2_attached_filenames
            if attached_filenames is None
            else attached_filenames,
            hosted_block=self._hosted_block if hosted_block is None else hosted_block,
            status_notes=self._v2_status_notes(
                hint_line=hint_line,
                schedule_note=schedule_note,
                cooldown_note=cooldown_note,
                memory_note=memory_note,
            ),
            footer_lines=self._v2_footer_lines(quota_note=quota_note),
            feedback_view=self.feedback_view,
        )

    @staticmethod
    def _v2_container_fits(container: Container) -> bool:
        """Returns whether `container` stays within Discord's UTF-16, byte, and component caps."""
        payload = [container.to_dict()]
        return (
            container_text_utf16_length(container=container) <= DISCORD_V2_TEXT_LIMIT
            and count_v2_components(components=payload) <= DISCORD_V2_MAX_COMPONENTS
            and v2_components_utf8_bytes(components=payload) <= DISCORD_V2_BYTE_LIMIT
        )

    async def _edit_v2_final_card(
        self, container: Container, failure: str, rendered_content: str
    ) -> bool:
        """Edits the final V2 reply card best-effort, updating `stored_content` if it lands."""
        target = self.last_reply
        if target is None:
            return False
        try:
            await target.edit(
                view=V2StaticView(components=[container]), allowed_mentions=AllowedMentions.none()
            )
        except Exception as exc:
            # Broad: reply may be deleted; footnote edits never surface failures.
            report_discord_failure(
                error=exc,
                not_found_message=failure,
                not_found_level="warn",
                not_found_exc_info=True,
                forbidden_message=failure,
                other_message=failure,
                message_id=self.message.id,
            )
            return False
        self.stored_content = rendered_content
        return True

    async def _write_final_v2_messages(self) -> None:
        """Finalizes a long reply (`> 2,000` chars) as one or more Components V2 `Container` cards.

        Upgrades any existing plain-text live preview by sending the new V2 card first and deleting
        the old preview second (Discord rejects flipping message flags in place via `edit()`).
        """
        footer_utf16 = container_text_utf16_length(
            container=self._build_v2_final_container(body="")
        )
        # Measure with a 1-byte space body so the body TextDisplay and Separator are included.
        footer_bytes = (
            v2_tree_utf8_bytes(components=[self._build_v2_final_container(body=" ")]) - 1
        )
        cards = split_reply_for_v2_cards(
            content=self._body_text, footer_utf16=footer_utf16, footer_bytes=footer_bytes
        )
        self._v2_final_card_body = cards[-1]
        first_container = (
            self._build_v2_final_container()
            if len(cards) == 1
            else build_v2_reply_container(body=cards[0])
        )
        first_view = V2StaticView(components=[first_container])
        if self.reply is None:
            self.reply = await self.surface.send_or_unparented(
                view=first_view,
                flags=v2_message_flags(),
                unparented_log="Source message deleted before reply; sending unparented",
            )
        else:
            await self._replace_reply_message(
                view=first_view,
                flags=v2_message_flags(),
                unparented_log="Source message deleted before V2 reply upgrade; sending unparented",
                delete_failure_message="Could not delete the streaming preview after V2 reply upgrade",
                reraise_send_error=True,
            )
        if self.reply is None:
            return
        self.reply_messages = [self.reply]
        previous = self.reply
        for index, card_body in enumerate(cards[1:], start=1):
            container = (
                self._build_v2_final_container()
                if index == len(cards) - 1
                else build_v2_reply_container(body=card_body)
            )
            previous = await self.surface.follow_up(
                previous=previous,
                view=V2StaticView(components=[container]),
                flags=v2_message_flags(),
            )
            self.reply_messages.append(previous)
        self.last_reply = previous
        self._is_v2_reply = True

    def _on_reasoning_delta(self, delta: str) -> None:
        """Accumulates one reasoning-summary delta, logging the first one's latency."""
        if not self.reasoning_content:
            # Gemini may prepend newlines to the first reasoning delta too.
            delta = delta.lstrip("\n")
            if not delta:
                return
            elapsed = time.monotonic() - self.created_at
            self.first_reasoning_seconds = elapsed
            logfire.info(
                "gen_reply first reasoning delta",
                elapsed_seconds=elapsed,
                model=self.model_name,
                message_id=self.message.id,
            )
        self.reasoning_content += delta
        if not self.surface.is_scheduled:
            self._preview_editor().start()

    def _on_content_delta(self, delta: str) -> None:
        """Accumulates one content delta, logging the first one's latency."""
        if not self.content_started:
            delta = delta.lstrip("\n")
            if not delta:
                return
            self.content_started = True
            elapsed = time.monotonic() - self.created_at
            self.first_token_seconds = elapsed
            logfire.info(
                "gen_reply first content delta",
                elapsed_seconds=elapsed,
                model=self.model_name,
                message_id=self.message.id,
            )
        self.stored_content += delta
        if not self.surface.is_scheduled:
            self._preview_editor().start()

    async def _send_failure_first_card(self, reply: Message, container: Container) -> Message:
        """Edits or replaces `reply` with the first failure card, raising on Discord refusal."""
        first_view = V2StaticView(components=[container])
        if self._is_v2_reply:
            await reply.edit(view=first_view, allowed_mentions=AllowedMentions.none())
            return reply
        replacement = await self._replace_reply_message(
            view=first_view,
            flags=v2_message_flags(),
            allowed_mentions=AllowedMentions.none(),
            unparented_log="Source message deleted before landing failure; sending unparented",
            delete_failure_message="Could not delete the preview after landing failure",
            reraise_send_error=True,
        )
        if replacement is None:
            raise RuntimeError("Replacing reply message unexpectedly returned None")
        return replacement

    def _report_failure_landing_error(self, error: HTTPException, reply_id: int) -> None:
        """Logs a failed failure-card landing with the standard Discord severity policy."""
        report_discord_failure(
            error=error,
            not_found_message="The streamed reply is gone; posting the failure fresh",
            forbidden_message="Could not land the failure on the streamed reply; posting it fresh",
            other_message="Could not land the failure on the streamed reply; posting it fresh",
            message_id=self.message.id,
            reply_id=reply_id,
        )

    async def land_failure(self, friendly_error: str, error_type: str) -> bool:
        """Returns whether a red Components V2 failure card landed on or replaced the active `reply`.

        Preserves any partial answer text (splitting across V2 cards when long, with the red error
        notice on the final card), replaces a plain-text preview by sending the V2 card first and
        deleting the preview second, drops `partial_body` if Discord still refuses with HTTP 413 /
        `40005`, and returns False when no `reply` exists or Discord rejects the delivery.

        Args:
            friendly_error (str): User-facing explanation returned by `extract_friendly_error`.
            error_type (str): Exception class name displayed in the card's footer subtext.
        """
        if self.reply is None:
            return False
        partial = (
            sanitize_discord_markdown(text=scrub_markers_for_preview(text=self.stored_content))
            if self.content_started
            else ""
        )
        error_only = build_failure_notice_container(
            friendly_error=friendly_error, error_type=error_type
        )
        overhead_utf16 = failure_notice_overhead_utf16(
            friendly_error=friendly_error, error_type=error_type
        )
        overhead_bytes = failure_notice_overhead_bytes(
            friendly_error=friendly_error, error_type=error_type
        )
        # Keep partial text only when the error notice leaves real room on the final card,
        # avoiding degenerate tiny chunks when `friendly_error` nearly fills the cap.
        has_partial = (
            bool(partial)
            and DISCORD_V2_TEXT_LIMIT - overhead_utf16 >= 64
            and DISCORD_V2_BYTE_LIMIT - overhead_bytes >= 192
        )
        if not has_partial:
            containers = [error_only]
        else:
            chunks = split_reply_for_v2_cards(
                content=partial,
                footer_utf16=overhead_utf16,
                footer_bytes=overhead_bytes,
                note_headroom=0,
                note_byte_headroom=0,
            )
            containers = [
                build_failure_notice_container(
                    friendly_error=friendly_error, error_type=error_type, partial_body=chunk
                )
                if index == len(chunks) - 1
                else build_v2_reply_container(body=chunk)
                for index, chunk in enumerate(chunks)
            ]

        reply_id = self.reply.id
        try:
            first_message = await self._send_failure_first_card(
                reply=self.reply, container=containers[0]
            )
        except HTTPException as exc:
            if not (has_partial and is_payload_too_large(error=exc)):
                self._report_failure_landing_error(error=exc, reply_id=reply_id)
                return False
            report_discord_failure(
                error=exc,
                forbidden_message="Partial failure card refused; retrying without partial body",
                other_message=(
                    "Partial failure card exceeded Discord payload limit; retrying without "
                    "partial body"
                ),
                message_id=self.message.id,
                reply_id=reply_id,
            )
            containers = [error_only]
            has_partial = False
            try:
                first_message = await self._send_failure_first_card(
                    reply=self.reply, container=error_only
                )
            except HTTPException as fallback_exc:
                self._report_failure_landing_error(error=fallback_exc, reply_id=reply_id)
                return False

        messages = [first_message]
        previous = first_message
        try:
            for container in containers[1:]:
                previous = await self.surface.follow_up(
                    previous=previous,
                    view=V2StaticView(components=[container]),
                    flags=v2_message_flags(),
                    allowed_mentions=AllowedMentions.none(),
                )
                messages.append(previous)
        except HTTPException as exc:
            if not (has_partial and is_payload_too_large(error=exc)):
                self._report_failure_landing_error(error=exc, reply_id=first_message.id)
                return False
            report_discord_failure(
                error=exc,
                forbidden_message="Partial failure follow-up refused; retrying without partial body",
                other_message=(
                    "Partial failure follow-up exceeded Discord payload limit; posting error-only "
                    "follow-up"
                ),
                message_id=self.message.id,
                reply_id=first_message.id,
            )
            try:
                previous = await self.surface.follow_up(
                    previous=previous,
                    view=V2StaticView(components=[error_only]),
                    flags=v2_message_flags(),
                    allowed_mentions=AllowedMentions.none(),
                )
                messages.append(previous)
            except HTTPException as fallback_exc:
                self._report_failure_landing_error(error=fallback_exc, reply_id=first_message.id)
                return False
        self.reply_messages = messages
        self.last_reply = previous
        self._is_v2_reply = True
        return True

    def _record_usage(self, usage: ResponseUsage | None) -> None:
        """Accumulates billed token counts (including prompt-cache counters) from a terminal event."""
        if usage is not None:
            self.input_tokens += usage.input_tokens
            self.output_tokens += usage.output_tokens
            details = getattr(usage, "input_tokens_details", None)
            self.cached_tokens += getattr(details, "cached_tokens", None) or 0
            self.cache_write_tokens += getattr(details, "cache_write_tokens", None) or 0

    def _raise_failed_response(self, response: Response) -> NoReturn:
        """Records model and usage from a failed response event and raises `AnswerStreamError`."""
        if response.model:
            self.model_name = response.model
        self._record_usage(usage=response.usage)
        error = response.error
        code = error.code if error is not None else None
        message = (
            error.message
            if error is not None and error.message
            else "The model failed to generate a response."
        )
        raise AnswerStreamError(message=message, code=code)

    async def _consume(self, responses: AsyncIterator[ResponseStreamEvent]) -> str | None:
        """Consumes `responses` into state, returning the incomplete reason or None."""
        incomplete: str | None = "no_terminal_event"
        # Match response.type, not isinstance: adapt_interactions_stream yields SimpleNamespaces.
        async for response in responses:
            if response.type == "response.created":
                # Capture model on created too so incomplete streams still report a model name.
                self.model_name = response.response.model
            elif response.type == "response.completed":
                incomplete = None
                self.model_name = response.response.model
                self._record_usage(usage=response.response.usage)
                # output is None on the Interactions path, whose adapter populates tool_use.
                if response.response.output is not None:
                    self.tool_use.record_response(response=response.response)
            elif response.type == "response.incomplete":
                self.model_name = response.response.model
                self._record_usage(usage=response.response.usage)
                details = response.response.incomplete_details
                incomplete = (
                    details.reason if details is not None and details.reason else "incomplete"
                )
            elif response.type == "response.failed":
                self._raise_failed_response(response=response.response)
            elif response.type == "error":
                raise AnswerStreamError(
                    message=response.message or "The model failed to generate a response.",
                    code=response.code,
                )
            elif response.type == "response.reasoning_summary_text.delta":
                self._on_reasoning_delta(delta=response.delta)
            elif response.type == "response.output_text.delta":
                self._on_content_delta(delta=response.delta)
        return incomplete

    async def finalize_reply(self) -> str:
        """Returns the finalized reply text after extracting inline markers, writing the footer, and attaching media."""
        # Price using the stream's reported model so LiteLLM fallbacks reflect what answered;
        # `model_display_name` and `show_effort` control only the visible footer label (cost stays
        # visible by design).
        base_label = self.model_display_name or self.model_name
        label = (
            f"{base_label} ({self.model_effort})"
            if self.show_effort and self.model_effort
            else base_label
        )
        usage_line, cost = render_usage_footer(
            model_name=self.model_name,
            label=label,
            input_tokens=self.input_tokens,
            output_tokens=self.output_tokens,
            cached_tokens=self.cached_tokens,
            cache_write_tokens=self.cache_write_tokens,
        )
        self.cost_usd = cost

        self.stored_content = CODED_MENTION_RE.sub(r"\1", self.stored_content)
        self.markers = extract_inline_markers(text=self.stored_content)
        self._body_text = sanitize_discord_markdown(text=self.markers.cleaned_text)
        self.stored_content = self._body_text
        self.voice_text = (
            speechify_discord_markup(
                text=self.markers.voice_text, resolve_name=self._resolve_mention_name
            )
            if self.markers.voice_requested
            else ""
        )
        # Credit recalled memory owners; past two names or any unnamed, collapse to "等 N 人".
        memory_line = ""
        names = list(dict.fromkeys(self.memory_lookups.named))
        read_count = len(names) + self.memory_lookups.unnamed
        if not names and read_count:
            memory_line = f"\n-# {MEMORY_READ_EMOJI} 讀了 {read_count} 人的記憶"
        elif read_count > len(names) or read_count > 2:
            memory_line = (
                f"\n-# {MEMORY_READ_EMOJI} 讀了 {', '.join(names[:2])} 等 {read_count} 人的記憶"
            )
        elif names:
            memory_line = f"\n-# {MEMORY_READ_EMOJI} 讀了 {', '.join(names)} 的記憶"
        policy_line = f"\n{FEEDBACK_POLICY_NOTE}" if self.feedback_view is not None else ""
        # Nobody waited for a scheduled answer that is ready before its time.
        slow_line = (
            f"\n{SLOW_REPLY_NOTICE}"
            if self._answer_seconds >= SLOW_REPLY_NOTICE_SECONDS
            and not self.surface.is_ahead_of_schedule
            else ""
        )
        # `utils/llm_transcript.py::USAGE_FOOTER_RE` anchors on the blank line opening the footer.
        usage_footer = f"\n\n{usage_line}{slow_line}{memory_line}{policy_line}"

        reply_chars = len(self._body_text)
        use_v2 = self.carries_turn_notices and (
            reply_chars + len(usage_footer) > DISCORD_MESSAGE_LIMIT
        )
        self._usage_footer = usage_footer
        if self._wants_pending_memory_note(footer_chars=len(usage_footer), use_v2=use_v2):
            self._memory_note = MEMORY_PENDING_NOTE
        if self.surface.claim_delivery is not None and not await self.surface.claim_delivery():
            self._reply_deleted = True
        if not self._reply_deleted:
            if use_v2:
                await self._write_final_v2_messages()
            else:
                await self._write_final_message(
                    content=self._render_reply_content(include_footer=False), footer=usage_footer
                )
        chunked = len(self.reply_messages) > 1
        self.stored_content = self._render_reply_content()
        # Persist feedback turn rows before slow inline media / research runs so live buttons
        # already have a backing row as soon as the message appears in Discord.
        if self.on_final_message is not None and self.last_reply is not None:
            await self.on_final_message(self)
        # Release failure-landing target before media attach: an error replacement would drop
        # already-delivered reply text or attachments.
        if self.carries_turn_notices:
            current_answer_streamer.set(None)

        failure_notices = await self._attach_generated_media()
        await self._write_hint_line(notices=failure_notices)
        domains = self.tool_use.cited_domains
        shown_domains = 10
        logfire.info(
            "gen_reply reply finalized",
            message_id=self.message.id,
            model=self.model_name,
            backend=self.backend,
            streaming=self.streaming,
            effort=self.model_effort,
            answer_seconds=self._answer_seconds,
            input_tokens=self.input_tokens,
            output_tokens=self.output_tokens,
            cached_tokens=self.cached_tokens,
            cache_write_tokens=self.cache_write_tokens,
            cost=cost,
            inline_media_cost=self.inline_media_telemetry.cost_usd,
            web_search_queries=self.tool_use.web_search_queries,
            url_fetches=self.tool_use.url_fetches,
            url_citations=self.tool_use.url_citations,
            # Joined rather than a list, which the console exporter prints one element per line.
            cited_domains=None
            if domains is None
            else ",".join(
                domains[:shown_domains]
                + ([f"+{len(domains) - shown_domains}"] if len(domains) > shown_domains else [])
            ),
            reasoning_chars=len(self.reasoning_content),
            reply_chars=reply_chars,
            voice_requested=self.markers.voice_requested,
            image_count=self.markers.image_requests,
            music_requested=bool(self.markers.music_prompt),
            video_requested=bool(self.markers.video_prompt),
            memory_lookups=self.memory_lookups.total,
            chunked=chunked,
            v2_card=use_v2,
        )
        return self.final_answer_text()

    def _render_reply_content(  # noqa: PLR0913 -- mirrors the independent footnote slots on a reply
        self,
        hosted_block: str | None = None,
        hint_line: str | None = None,
        schedule_note: str | None = None,
        cooldown_note: str | None = None,
        memory_note: str | None = None,
        quota_note: str | None = None,
        include_added_lines: bool = True,
        include_footer: bool = True,
    ) -> str:
        """Renders reply text from `_body_text`, hosted links, hint, schedule/cooldown/memory notes, footer, and quota warning."""
        hosted = self._hosted_block if hosted_block is None else hosted_block
        hint = self._hint_line if hint_line is None else hint_line
        schedule = self._schedule_note if schedule_note is None else schedule_note
        cooldown = self._cooldown_note if cooldown_note is None else cooldown_note
        memory = self._memory_note if memory_note is None else memory_note
        quota = self._quota_note if quota_note is None else quota_note
        text = self._body_text
        if hosted:
            text = f"{text}\n{hosted}"
        if include_added_lines:
            if hint:
                text = f"{text}\n{hint}"
            if schedule:
                text = f"{text}\n{schedule}"
            if cooldown:
                text = f"{text}\n{cooldown}"
            if memory:
                text = f"{text}\n{memory}"
        if include_footer:
            text = f"{text}{self._usage_footer}"
            if include_added_lines and quota:
                text = f"{text}\n{quota}"
        return text

    def final_answer_text(self) -> str:
        """Returns the finalized reply text with memory, schedule, cooldown, and media notes stripped."""
        return self._render_reply_content(include_added_lines=False)

    def _wants_pending_memory_note(self, footer_chars: int, use_v2: bool = False) -> bool:
        """Returns whether `reply` should show `MEMORY_PENDING_NOTE` within Discord's cap."""
        if not self.carries_turn_notices:
            return False
        has_personal = self.memory_writes_allowed and bool(
            self.markers.memory_notes or self.markers.forget_notes
        )
        has_server = self.server_memory_enabled and bool(self.markers.server_memory_notes)
        if not (has_personal or has_server):
            return False
        if use_v2:
            # V2 cards split to reserve footer + pending-note budget on the final card.
            return True
        spliced = len(self._body_text) + 1 + len(MEMORY_PENDING_NOTE) + footer_chars
        return spliced <= DISCORD_MESSAGE_LIMIT

    async def set_memory_note(self, line: str) -> None:
        """Replaces the memory status line on `reply` (or the final V2 card) above `_usage_footer`.

        No-ops when `reply` is absent, `line` matches the current note, or adding a first note
        exceeds Discord's limit; withdraws an existing pending note if its replacement overflows.

        Args:
            line (str): Formatted memory subtext line to display.
        """
        if self.reply is None or not self._usage_footer or line == self._memory_note:
            return
        if self._is_v2_reply:
            container = self._build_v2_final_container(memory_note=line)
            if not self._v2_container_fits(container=container):
                if not self._memory_note:
                    return
                line = ""
                container = self._build_v2_final_container(memory_note="")
            if not await self._edit_v2_final_card(
                container=container,
                failure="Failed to write the memory note onto the reply",
                rendered_content=self._render_reply_content(memory_note=line),
            ):
                return
            self._memory_note = line
            return
        updated = self._render_reply_content(memory_note=line)
        if len(updated) > DISCORD_MESSAGE_LIMIT:
            if not self._memory_note:
                return
            line = ""
            updated = self._render_reply_content(memory_note="")
        if not await self._edit_reply_text(
            reply=self.reply,
            content=updated,
            failure="Failed to write the memory note onto the reply",
        ):
            # Keep prior _memory_note recorded on failed edit so a later edit still replaces it.
            return
        self._memory_note = line

    async def set_schedule_note(self, line: str) -> None:
        """Writes or updates the schedule status line on `reply` (or the final V2 card).

        No-ops when `reply` is absent, `line` matches the current note, or adding it would exceed
        Discord's limit.

        Args:
            line (str): Formatted schedule subtext line(s), each prefixed with `-# ⏰ `.
        """
        if self.reply is None or not self._usage_footer or line == self._schedule_note:
            return
        if self._is_v2_reply:
            container = self._build_v2_final_container(schedule_note=line)
            if not self._v2_container_fits(container=container):
                if not self._schedule_note:
                    return
                line = ""
                container = self._build_v2_final_container(schedule_note="")
            if not await self._edit_v2_final_card(
                container=container,
                failure="Failed to write the schedule note onto the reply",
                rendered_content=self._render_reply_content(schedule_note=line),
            ):
                return
            self._schedule_note = line
            return
        updated = self._render_reply_content(schedule_note=line)
        if len(updated) > DISCORD_MESSAGE_LIMIT:
            if not self._schedule_note:
                return
            line = ""
            updated = self._render_reply_content(schedule_note="")
        if not await self._edit_reply_text(
            reply=self.reply,
            content=updated,
            failure="Failed to write the schedule note onto the reply",
        ):
            return
        self._schedule_note = line

    async def set_cooldown_note(self, line: str) -> None:
        """Writes the AI restriction status line on `reply` (or the final V2 card).

        No-ops when `reply` is absent, `line` matches the current note, or adding it would exceed
        Discord's limit.

        Args:
            line (str): Formatted subtext line, prefixed with `-# 🧊 ` (cooldown) or `-# ⛔ ` (auto-ban).
        """
        if self.reply is None or not self._usage_footer or line == self._cooldown_note:
            return
        if self._is_v2_reply:
            container = self._build_v2_final_container(cooldown_note=line)
            if not self._v2_container_fits(container=container):
                return
            if await self._edit_v2_final_card(
                container=container,
                failure="Failed to write the cooldown note onto the reply",
                rendered_content=self._render_reply_content(cooldown_note=line),
            ):
                self._cooldown_note = line
            return
        updated = self._render_reply_content(cooldown_note=line)
        if len(updated) > DISCORD_MESSAGE_LIMIT:
            return
        if await self._edit_reply_text(
            reply=self.reply,
            content=updated,
            failure="Failed to write the cooldown note onto the reply",
        ):
            self._cooldown_note = line

    async def set_quota_note(self, line: str) -> None:
        """Appends a near-limit AI quota warning subtext line after `_usage_footer`.

        No-ops when no delivered reply or usage footer exists, when `line` matches the active note,
        or when appending it would exceed Discord's limit.

        Args:
            line (str): Formatted Discord subtext warning line starting with `-# `.
        """
        if (
            self.last_reply is None
            or not self._usage_footer
            or not line
            or line == self._quota_note
        ):
            return
        if self._is_v2_reply:
            container = self._build_v2_final_container(quota_note=line)
            if self._v2_container_fits(container=container) and await self._edit_v2_final_card(
                container=container,
                failure="Failed to write the quota warning onto the reply",
                rendered_content=self._render_reply_content(quota_note=line),
            ):
                self._quota_note = line
            return
        if self.last_reply is self.reply:
            updated = self._render_reply_content(quota_note=line)
            if len(updated) <= DISCORD_MESSAGE_LIMIT and await self._edit_reply_text(
                reply=self.reply,
                content=updated,
                failure="Failed to write the quota warning onto the reply",
            ):
                self._quota_note = line
            return
        updated = f"{self._last_chunk_content}\n{line}"
        if len(updated) > DISCORD_MESSAGE_LIMIT:
            return
        try:
            await self.last_reply.edit(content=updated, allowed_mentions=AllowedMentions.none())
        except Exception as exc:
            # Broad: reply may be deleted; footnote edits never surface failures.
            report_discord_failure(
                error=exc,
                not_found_message="Failed to write the quota warning onto the reply",
                not_found_level="warn",
                not_found_exc_info=True,
                forbidden_message="Failed to write the quota warning onto the reply",
                other_message="Failed to write the quota warning onto the reply",
                message_id=self.message.id,
            )
            return
        self._quota_note = line

    async def _edit_reply_text(self, reply: Message, content: str, failure: str) -> bool:
        """Edits `reply` to `content` best-effort, updating `stored_content` if it lands."""
        try:
            await reply.edit(content=content, allowed_mentions=AllowedMentions.none())
        except Exception as exc:
            # Broad: reply may be deleted; footnote edits never surface failures.
            report_discord_failure(
                error=exc,
                not_found_message=failure,
                not_found_level="warn",
                not_found_exc_info=True,
                forbidden_message=failure,
                other_message=failure,
                message_id=self.message.id,
            )
            return False
        self.stored_content = content
        return True

    def _resolve_mention_name(self, target_id: int) -> str | None:
        """Looks up a member/role/channel display name for the spoken-clip mention rewrite."""
        guild = self.message.guild
        if guild is None:
            return None
        member = guild.get_member(target_id)
        if member is not None:
            return member.display_name
        role = guild.get_role(target_id)
        if role is not None:
            return role.name
        channel = guild.get_channel(target_id)
        return getattr(channel, "name", None) if channel is not None else None

    async def _write_hint_line(self, notices: Sequence[str]) -> None:
        """Writes inline-media failure notices onto `reply` (or final V2 card) above notes/footer."""
        unique = list(dict.fromkeys(notice for notice in notices if notice))
        if not unique or self.reply is None or not self._usage_footer:
            return
        line = "\n".join(f"-# {notice}" for notice in unique)
        if self._is_v2_reply:
            container = self._build_v2_final_container(hint_line=line)
            if not self._v2_container_fits(container=container):
                logfire.warn(
                    "No room left on the reply for the media failure notices",
                    message_id=self.message.id,
                    notices=", ".join(unique),
                )
                return
            if await self._edit_v2_final_card(
                container=container,
                failure="Failed to write the media failure notices onto the reply",
                rendered_content=self._render_reply_content(hint_line=line),
            ):
                self._hint_line = line
            return
        updated = self._render_reply_content(hint_line=line)
        if len(updated) > DISCORD_MESSAGE_LIMIT:
            logfire.warn(
                "No room left on the reply for the media failure notices",
                message_id=self.message.id,
                notices=", ".join(unique),
            )
            return
        if await self._edit_reply_text(
            reply=self.reply,
            content=updated,
            failure="Failed to write the media failure notices onto the reply",
        ):
            self._hint_line = line

    async def _attach_generated_media(self) -> list[str]:
        """Builds inline media, attaches or hosts it, and returns failure notices."""

        def _render_v2_media(filenames: Sequence[str], hosted_block: str) -> tuple[View, bool]:
            container = self._build_v2_final_container(
                attached_filenames=[*self._v2_attached_filenames, *filenames],
                hosted_block=hosted_block,
            )
            return V2StaticView(components=[container]), self._v2_container_fits(
                container=container
            )

        target_reply = self.last_reply if self._is_v2_reply else self.reply
        result = await InlineMediaAttacher(
            message=self.message,
            surface=self.surface,
            markers=self.markers,
            media_delivery=self.media_delivery,
            voice_text=self.voice_text,
            voice_generator=self.voice_generator,
            image_generator=self.image_generator,
            input_builder=self.input_builder,
            music_generator=self.music_generator,
            video_generator=self.video_generator,
        ).attach(
            reply=target_reply,
            reply_deleted=self._reply_deleted,
            render_with_hosted=lambda hosted_block: self._render_reply_content(
                hosted_block=hosted_block
            ),
            render_v2_view=_render_v2_media if self._is_v2_reply else None,
        )
        self.inline_media_telemetry = result.telemetry
        if self._is_v2_reply and result.attached_filenames:
            self._v2_attached_filenames.extend(result.attached_filenames)
        if result.hosted_block is not None:
            self._hosted_block = result.hosted_block
            if self._is_v2_reply:
                self.stored_content = self._render_reply_content()
            elif result.updated_content is not None:
                self.stored_content = result.updated_content
        if result.follow_up_message is not None:
            self.reply_messages.append(result.follow_up_message)
        return result.failure_notices

    def reset_for_retry(self) -> None:
        """Clears per-attempt stream state while preserving the reply handle and turn start time."""
        self.stored_content = ""
        self.reasoning_content = ""
        self.content_started = False
        self.model_name = ""
        self.tool_use = AnswerToolUse()
        self.input_tokens = 0
        self.output_tokens = 0
        self.cached_tokens = 0
        self.cache_write_tokens = 0
        self.cost_usd = None
        self.inline_media_telemetry = MediaRenderTelemetry()
        self.first_reasoning_seconds = None
        self.first_token_seconds = None
        self.markers = InlineMarkers(cleaned_text="")
        self.voice_text = ""
        self._editor = None
        self._body_text = ""
        self._hosted_block = ""
        self._usage_footer = ""
        self._memory_note = ""
        self._schedule_note = ""
        self._cooldown_note = ""
        self._quota_note = ""
        self._last_chunk_content = ""
        self._hint_line = ""
        self._is_v2_reply = False
        self._v2_final_card_body = ""
        self._v2_attached_filenames = []
        self._answer_seconds = 0.0

    async def consume(self, responses: AsyncIterator[ResponseStreamEvent]) -> None:
        """Consumes `responses` into this streamer and stops the live preview editor when done.

        Args:
            responses (AsyncIterator[ResponseStreamEvent]): Stream of Responses API events.

        Raises:
            AnswerStreamError: The stream emitted a `response.failed` or `error` event.
            IncompleteAnswerError: The stream ended without `response.completed`.
        """
        if self.carries_turn_notices:
            current_answer_streamer.set(self)
        try:
            incomplete = await self._consume(responses=responses)
        finally:
            # Stamp before finalize_reply so inline media renders do not inflate answer_seconds.
            self._answer_seconds = time.monotonic() - self.created_at
            if self._editor is not None:
                await self._editor.stop()
        if incomplete is not None:
            logfire.warn(
                "gen_reply answer stream incomplete",
                message_id=self.message.id,
                model=self.model_name,
                backend=self.backend,
                reason=incomplete,
                reply_chars=len(self.stored_content),
                reasoning_chars=len(self.reasoning_content),
            )
            raise IncompleteAnswerError(reason=incomplete)


type AnswerStreamFactory = Callable[[], Awaitable[AsyncIterator[ResponseStreamEvent]]]


def _is_pre_content_retryable(exc: BaseException) -> bool:
    """Returns whether `exc` is a transient non-timeout failure eligible for one pre-content retry."""
    if isinstance(
        exc, (IncompleteAnswerError, TimeoutError, APITimeoutError, InteractionsTimeoutError)
    ):
        return False
    if isinstance(exc, AnswerStreamError):
        status = llm_status_code(exc=exc)
        return status is not None and (status >= 500 or status in {408, 409, 429})
    return is_retryable_llm_error(exc=exc)


async def stream_answer(streamer: ResponseStreamer, open_stream: AnswerStreamFactory) -> str:
    """Returns the finalized reply text after streaming `open_stream` into `streamer`.

    Retries once on a retryable non-timeout failure when no answer content has started yet,
    reusing the in-progress Discord reply message if a reasoning preview was already posted.

    Args:
        streamer (ResponseStreamer): Streamer rendering this reply onto Discord.
        open_stream (AnswerStreamFactory): Factory that issues the request and returns its event
            stream.

    Raises:
        AnswerStreamError: The stream emitted a `response.failed` or `error` event.
        IncompleteAnswerError: The stream ended without completing, or ran out of output budget.
        Exception: Any unwrapped provider failure raised while opening or consuming the stream.
    """
    try:
        await streamer.consume(responses=await open_stream())
    except Exception as exc:
        # Broad: retryable stream failures span AnswerStreamError, OpenAI, and Interactions SDKs.
        if streamer.content_started or not _is_pre_content_retryable(exc=exc):
            raise
        logfire.warn(
            "gen_reply answer stream failed before content; retrying once",
            message_id=streamer.message.id,
            model=streamer.model_name,
            backend=streamer.backend,
            error_type=type(exc).__name__,
            status_code=llm_status_code(exc=exc),
            had_reasoning=bool(streamer.reasoning_content),
            _exc_info=exc,
        )
        streamer.reset_for_retry()
        await streamer.consume(responses=await open_stream())
    return await streamer.finalize_reply()
