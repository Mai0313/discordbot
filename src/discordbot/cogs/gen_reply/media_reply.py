"""The IMAGE and VIDEO routes: generate media, deliver it, then stream a best-effort persona reply.

Media generation runs on the hard error path; once delivered, the persona reply (`answer.py`) is
best-effort and leaves the media on screen.
"""

import json
import math
import time
from typing import Final, Literal
import asyncio
from pathlib import Path
import contextlib
from collections.abc import AsyncGenerator

import logfire
from nextcord import Thread, Message, Forbidden, ClientException
from pydantic import Field, BaseModel, ConfigDict, SkipValidation
from openai.types.responses.response_input_image_param import ResponseInputImageParam

from discordbot.typings.media import INLINE_IMAGE_FILENAME, INLINE_VIDEO_FILENAME
from discordbot.typings.config import load_persona_reference_image
from discordbot.typings.timeouts import (
    VIDEO_DURATION_PROBE_TIMEOUT_SECONDS,
    GENERATED_VIDEO_ACTIVATION_TIMEOUT_SECONDS,
)
from discordbot.utils.scratch_dir import scratch_directory
from discordbot.cogs.gen_reply.input import MessageInputBuilder
from discordbot.utils.discord_errors import report_discord_failure
from discordbot.utils.llm_transcript import without_usage_footer, defuse_separator_fences
from discordbot.utils.media_delivery import MediaItem, upload_limit_for
from discordbot.cogs.gen_reply.answer import AnswerTurn
from discordbot.cogs.gen_reply.images import to_data_uri, append_video_reference
from discordbot.cogs.gen_reply.context import ReplyContext
from discordbot.cogs.gen_reply.prompts import (
    IMAGE_PROMPT,
    VIDEO_PROMPT,
    IMAGE_REPLY_PROMPT,
    VIDEO_REPLY_PROMPT,
)
from discordbot.typings.context_budgets import (
    MAX_VIDEO_REFERENCE_IMAGES,
    MEDIA_REFINE_HISTORY_LIMIT,
    MEDIA_REFINE_CONTEXT_MAX_CHARS,
)
from discordbot.cogs.gen_reply.files_api import upload_as_input_file
from discordbot.cogs.gen_reply.generation import (
    MAX_VIDEO_EDIT_SOURCE_DURATION_SECONDS,
    MediaRenderTelemetry,
)
from discordbot.cogs.gen_reply.references import replied_to_message
from discordbot.cogs.gen_reply.turn_state import dispatched_model, set_turn_diagnostics
from discordbot.cogs.gen_reply.speculation import discard_task

MISSING_ATTACH_FILES_NOTICE: Final[str] = (
    "我在這個頻道沒有「附加檔案」權限，沒辦法傳送生成的圖片或影片，請管理員開啟後再試一次。"
)


def _video_too_long_notice(duration_seconds: float) -> str:
    """Returns the user-facing notice when a source video exceeds the edit duration limit."""
    limit_seconds = int(MAX_VIDEO_EDIT_SOURCE_DURATION_SECONDS)
    return (
        f"這部影片長度約 {duration_seconds:.1f} 秒，超過影片編輯上限（{limit_seconds} 秒），沒辦法直接編輯。"
        f"請先剪輯到 {limit_seconds} 秒以內再試，或不要回覆影片、直接用文字重新傳訊息讓我從頭生成。"
    )


def _parse_positive_finite_float(value: object) -> float | None:
    """Returns `value` as a positive finite float, or None when absent, non-numeric, or <= 0."""
    if isinstance(value, bool) or not isinstance(value, (int, float, str)):
        return None
    try:
        parsed = float(value)
    except ValueError:
        return None
    return parsed if math.isfinite(parsed) and parsed > 0.0 else None


def _parse_ffprobe_duration(raw_json: bytes) -> float | None:
    """Extracts container duration (or max valid stream duration) from `ffprobe -of json` output."""
    try:
        payload = json.loads(raw_json.decode("utf-8", errors="replace"))
    except ValueError:
        return None
    if not isinstance(payload, dict):
        return None
    fmt = payload.get("format")
    if isinstance(fmt, dict):
        format_duration = _parse_positive_finite_float(value=fmt.get("duration"))
        if format_duration is not None:
            return format_duration
    streams = payload.get("streams")
    if not isinstance(streams, list):
        return None
    stream_durations = [
        duration
        for stream in streams
        if isinstance(stream, dict)
        and (duration := _parse_positive_finite_float(value=stream.get("duration"))) is not None
    ]
    return max(stream_durations) if stream_durations else None


async def probe_video_duration_seconds(data: bytes, suffix: str = ".mp4") -> float | None:
    """Returns `data`'s duration in seconds via `ffprobe`, or None when probing is unavailable.

    Prefers the container's `format.duration` and falls back to the longest positive finite
    stream duration. Returns None if `ffprobe` is missing, exits non-zero, times out, or
    reports no positive finite duration.

    Args:
        data (bytes): Raw encoded video bytes.
        suffix (str): Temporary filename suffix (defaults to `.mp4`).
    """
    if not data:
        return None
    with scratch_directory(prefix="video-probe-") as probe_dir:
        clip_path = Path(probe_dir) / f"clip{suffix}"
        await asyncio.to_thread(clip_path.write_bytes, data)
        try:
            proc = await asyncio.create_subprocess_exec(
                "ffprobe",
                "-v",
                "error",
                "-show_entries",
                "format=duration:stream=duration",
                "-of",
                "json",
                str(clip_path),
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )
        except OSError:
            return None
        try:
            async with asyncio.timeout(delay=VIDEO_DURATION_PROBE_TIMEOUT_SECONDS):
                stdout, _stderr = await proc.communicate()
        except TimeoutError:
            with contextlib.suppress(ProcessLookupError):
                proc.kill()
            with contextlib.suppress(OSError):
                await proc.wait()
            return None
        except BaseException:
            with contextlib.suppress(ProcessLookupError):
                proc.kill()
            with contextlib.suppress(OSError):
                await proc.wait()
            raise
    if proc.returncode != 0:
        return None
    return _parse_ffprobe_duration(raw_json=stdout)


class _DeliveryOutcome(BaseModel):
    """Result of attempting to deliver generated media to Discord."""

    model_config = ConfigDict(arbitrary_types_allowed=True, frozen=True)

    delivered: bool = Field(
        ..., description="Whether the generated media reached the channel natively or as a URL."
    )
    reply: SkipValidation[Message | None] = Field(
        default=None,
        description="Delivered attachment message, or None when hosted as a URL or refused.",
    )


def _extract_refine_message_line(
    input_builder: MessageInputBuilder, msg: Message, prefix: str = ""
) -> str | None:
    """Renders one Discord message as a single text line for prompt refinement, or None if empty."""
    text = input_builder.get_cleaned_content(message=msg)
    if text:
        # Strip usage footers even when bot.user is unset or author id differs in synthetic tests.
        text = without_usage_footer(text=text)
    if not text:
        return None
    safe_author = " ".join(defuse_separator_fences(text=msg.author.display_name).split()) or "User"
    safe_text = defuse_separator_fences(text=text)
    return f"{prefix}{safe_author}: {safe_text}"


def _format_refine_context(lines: list[str], max_chars: int) -> str | None:
    """Joins the newest `lines` that fit within `max_chars`, or None when `lines` is empty."""
    if not lines:
        return None
    kept: list[str] = []
    spent = 0
    for line in reversed(lines):
        separator = 1 if kept else 0
        if spent + separator + len(line) <= max_chars:
            kept.append(line)
            spent += separator + len(line)
            continue
        if not kept:
            # Keep the newest message truncated at the tail so long numbered lists stay usable.
            kept.append(
                f"{line[: max_chars - 1].rstrip()}…" if max_chars > 1 else line[:max_chars]
            )
        break
    kept.reverse()
    return "\n".join(kept)


class MediaReplyRoutes(BaseModel):
    """Runs the IMAGE and VIDEO routes for one message."""

    answer: AnswerTurn = Field(
        ...,
        description=(
            "Streams the best-effort persona reply about the delivered media, and carries the "
            "config, toolkit, surface and media planner this route renders and delivers through."
        ),
    )

    @property
    def message(self) -> Message:
        """Returns the message that triggered the media route."""
        return self.answer.message

    def _can_attach_files(self) -> bool:
        """Returns False only when the bot is known to lack `attach_files` in this channel."""
        if self.answer.surface.is_direct_message:
            return True
        guild = self.message.guild
        if (
            guild is None
            or not hasattr(guild, "me")
            or guild.me is None
            or getattr(guild, "unavailable", False)
        ):
            return True
        perm_target: object = self.message.channel
        if isinstance(perm_target, Thread) and perm_target.parent is None:
            parent_id = perm_target.parent_id
            get_channel = getattr(guild, "get_channel", None)
            if parent_id is not None and callable(get_channel):
                parent = get_channel(parent_id)
                if parent is not None:
                    perm_target = parent
        permissions_for = getattr(perm_target, "permissions_for", None)
        if not callable(permissions_for):
            return True
        try:
            perms = permissions_for(guild.me)
        except ClientException:
            return True
        return bool(getattr(perms, "attach_files", True))

    async def _send_missing_attach_files_notice(self) -> None:
        """Replies with the plain-text permission notice, reporting `Forbidden` without traceback."""
        try:
            await self.answer.reply_or_send(content=MISSING_ATTACH_FILES_NOTICE)
        except Forbidden as exc:
            report_discord_failure(
                error=exc,
                forbidden_message="Cannot send missing attach_files notice in this channel",
                other_message="Failed to send missing attach_files notice",
                message_id=self.message.id,
                channel_id=self.message.channel.id,
                guild_id=self.answer.surface.guild_id,
            )

    async def _send_video_too_long_notice(self, duration_seconds: float) -> None:
        """Replies with the plain-text duration-limit notice, reporting `Forbidden` without traceback."""
        try:
            await self.answer.reply_or_send(
                content=_video_too_long_notice(duration_seconds=duration_seconds)
            )
        except Forbidden as exc:
            report_discord_failure(
                error=exc,
                forbidden_message="Cannot send video duration limit notice in this channel",
                other_message="Failed to send video duration limit notice",
                message_id=self.message.id,
                channel_id=self.message.channel.id,
                guild_id=self.answer.surface.guild_id,
            )

    async def _skip_if_missing_attach_files(
        self, route: Literal["IMAGE", "VIDEO"], context_task: asyncio.Task[ReplyContext]
    ) -> bool:
        """Skips media generation when the bot lacks `attach_files`, draining `context_task`."""
        if self._can_attach_files():
            return False
        await discard_task(task=context_task, label="prep", message_id=self.message.id)
        logfire.warn(
            "gen_reply media skipped: missing attach_files permission",
            message_id=self.message.id,
            channel_id=self.message.channel.id,
            guild_id=self.answer.surface.guild_id,
            route=route,
        )
        await self._send_missing_attach_files_notice()
        return True

    async def _deliver(self, data: bytes, filename: str) -> _DeliveryOutcome:
        """Delivers generated media, degrading cleanly if Discord refuses the attachment with 403."""
        item = MediaItem(source=data, filename=filename)
        plan = await self.answer.media_delivery.plan(
            items=[item], upload_limit=upload_limit_for(guild=self.message.guild)
        )
        native_item: MediaItem | None = None
        if plan.native:
            native_item = plan.native[0]
        elif not plan.hosted_urls:
            # Hosting unavailable: try native upload so oversize raises on the outer error path.
            native_item = item
        if native_item is not None:
            try:
                sent = await self.answer.reply_or_send(
                    content=self.message.author.mention, media=native_item
                )
            except Forbidden as exc:
                report_discord_failure(
                    error=exc,
                    forbidden_message="Cannot attach generated media in this channel",
                    other_message="Failed to attach generated media",
                    message_id=self.message.id,
                    channel_id=self.message.channel.id,
                    guild_id=self.answer.surface.guild_id,
                    filename=filename,
                )
                await self._send_missing_attach_files_notice()
                return _DeliveryOutcome(delivered=False)
            return _DeliveryOutcome(delivered=True, reply=sent)
        # Hosted URL is the deliverable; return reply=None so the persona reply uses a fresh message.
        await self.answer.reply_or_send(
            content=f"{self.message.author.mention}\n{plan.hosted_urls[0]}"
        )
        return _DeliveryOutcome(delivered=True, reply=None)

    @contextlib.asynccontextmanager
    async def _drain_context_on_error(
        self, context_task: asyncio.Task[ReplyContext]
    ) -> AsyncGenerator[None]:
        """Drains `context_task` when media generation or delivery raises before the persona reply."""
        try:
            yield
        except Exception:
            await discard_task(task=context_task, label="prep", message_id=self.message.id)
            raise

    async def _load_refine_context(self) -> str | None:
        """Fetches recent text-only history and replied-to text for prompt refinement.

        Best-effort: logs and degrades to whatever replied-to text is already on `message` if
        channel history cannot be read, and never awaits `parts_task` or attachment uploads.
        """
        message = self.message
        input_builder = self.answer.toolkit.input_builder
        replied_to = replied_to_message(message=message)
        try:
            history = await self.answer.surface.fetch_history(limit=MEDIA_REFINE_HISTORY_LIMIT)
        except Exception as exc:
            # Broad: history read is best-effort enrichment; never fail media generation over it.
            report_discord_failure(
                error=exc,
                not_found_message="Channel missing during media prompt refinement history read",
                forbidden_message=(
                    "Cannot read channel history for media prompt refinement; continuing without history"
                ),
                other_message=(
                    "Failed to read channel history for media prompt refinement; continuing without history"
                ),
                message_id=message.id,
                channel_id=message.channel.id,
            )
            history = []

        replied_line = (
            _extract_refine_message_line(
                input_builder=input_builder, msg=replied_to, prefix="[Replied-to] "
            )
            if replied_to is not None
            else None
        )
        replied_id = replied_to.id if replied_to is not None and replied_line is not None else None
        lines: list[str] = []
        for hist_msg in history:
            if replied_id is not None and hist_msg.id == replied_id:
                continue
            line = _extract_refine_message_line(input_builder=input_builder, msg=hist_msg)
            if line is not None:
                lines.append(line)
        if replied_line is not None:
            lines.append(replied_line)
        return _format_refine_context(lines=lines, max_chars=MEDIA_REFINE_CONTEXT_MAX_CHARS)

    async def handle_image(
        self, user_prompt: str, context_task: asyncio.Task[ReplyContext]
    ) -> None:
        """Generates or edits an image, delivers it, and streams a best-effort persona reply.

        Awaits `context_task` only after delivery; `_drain_context_on_error` drains it on error.

        Args:
            user_prompt (str): Mention-stripped request text from the user.
            context_task (asyncio.Task[ReplyContext]): Speculative reply context task for the
                persona reply.
        """
        message = self.message
        if await self._skip_if_missing_attach_files(route="IMAGE", context_task=context_task):
            return
        toolkit = self.answer.toolkit
        started = time.monotonic()
        async with self._drain_context_on_error(context_task=context_task):
            image_bytes_list = [
                loaded.data
                for loaded in await toolkit.input_builder.get_turn_image_sources(
                    message=message,
                    replied_to=replied_to_message(message=message),
                    guild_id=self.answer.surface.guild_id,
                )
            ]
            # Logged after loading sources so has_source_images reflects edit vs fresh render.
            logfire.info(
                "gen_reply image generation start",
                message_id=message.id,
                model=toolkit.runtime_models.image_model.name,
                has_source_images=bool(image_bytes_list),
            )
            conversation_context = await self._load_refine_context()
            # A refine failure fails the turn and is attributed to the director on Responses.
            dispatched_model.set(toolkit.prompt_generator.prompt_model.name)
            set_turn_diagnostics(backend="responses")
            refined = await toolkit.prompt_generator.refine(
                user_prompt=user_prompt,
                instructions=IMAGE_PROMPT,
                end_user_id=message.author.name,
                image_bytes_list=image_bytes_list or None,
                conversation_context=conversation_context,
            )
            render_images = list(image_bytes_list)
            if refined.include_self_reference:
                persona_ref = load_persona_reference_image()
                if persona_ref is not None:
                    render_images.append(persona_ref.data)
            # Failures past refinement belong to image_model.
            dispatched_model.set(toolkit.runtime_models.image_model.name)
            rendered = await toolkit.image_generator.render(
                prompt=refined.prompt,
                end_user_id=message.author.name,
                image_bytes_list=render_images or None,
            )
            image_bytes = rendered.data
            delivery = await self._deliver(data=image_bytes, filename=INLINE_IMAGE_FILENAME)
            if not delivery.delivered:
                await discard_task(task=context_task, label="prep", message_id=message.id)
                return
            reply = delivery.reply
            elapsed_seconds = time.monotonic() - started
            logfire.info(
                "gen_reply image delivered",
                message_id=message.id,
                model=toolkit.runtime_models.image_model.name,
                elapsed_seconds=elapsed_seconds,
                input_tokens=rendered.telemetry.input_tokens,
                output_tokens=rendered.telemetry.output_tokens,
                cached_tokens=rendered.telemetry.cached_tokens,
                cost=rendered.telemetry.cost_usd,
            )

        # Inline base64 keeps the image persona reply provider-agnostic.
        await self.answer.stream_media_persona_reply(
            reply=reply,
            context_task=context_task,
            system_prompt=IMAGE_REPLY_PROMPT,
            focus_part=ResponseInputImageParam(
                image_url=to_data_uri(data=image_bytes), detail="auto", type="input_image"
            ),
            media_noun="image",
            media_model=toolkit.runtime_models.image_model.name,
            question=user_prompt,
            answer_seconds=elapsed_seconds,
            media_telemetry=rendered.telemetry,
        )

    async def handle_video(
        self, user_prompt: str, context_task: asyncio.Task[ReplyContext]
    ) -> None:
        """Generates or edits a video via the Gemini Interactions API, delivers it, and replies.

        When the current or replied-to message carries a video, edits that clip in place without
        prompt refinement; otherwise refines `user_prompt` and passes up to
        `MAX_VIDEO_REFERENCE_IMAGES` source images as references. `context_task` is consumed after
        delivery (or drained on error).

        Args:
            user_prompt (str): Mention-stripped request text from the user.
            context_task (asyncio.Task[ReplyContext]): Speculative reply context task for the
                persona reply.
        """
        message = self.message
        if await self._skip_if_missing_attach_files(route="VIDEO", context_task=context_task):
            return
        toolkit = self.answer.toolkit
        started = time.monotonic()
        logfire.info(
            "gen_reply video generation start",
            message_id=message.id,
            model=toolkit.runtime_models.video_model.name,
        )
        async with self._drain_context_on_error(context_task=context_task):
            replied_to = replied_to_message(message=message)
            # Check for a source video first (current, then replied-to) before fetching images.
            source_video = await toolkit.input_builder.get_turn_video_source(
                message=message, replied_to=replied_to, guild_id=self.answer.surface.guild_id
            )
            if source_video is not None:
                duration = await probe_video_duration_seconds(data=source_video.data)
                if duration is not None and duration > MAX_VIDEO_EDIT_SOURCE_DURATION_SECONDS:
                    await discard_task(task=context_task, label="prep", message_id=message.id)
                    logfire.info(
                        "gen_reply video edit skipped: source video exceeds max duration",
                        message_id=message.id,
                        channel_id=message.channel.id,
                        guild_id=self.answer.surface.guild_id,
                        duration_seconds=duration,
                        max_duration_seconds=MAX_VIDEO_EDIT_SOURCE_DURATION_SECONDS,
                    )
                    await self._send_video_too_long_notice(duration_seconds=duration)
                    return
            dispatched_model.set(toolkit.runtime_models.video_model.name)
            set_turn_diagnostics(backend="interactions")
            if source_video is not None:
                # task="edit" skips refinement (director sees images only) and drops reference
                # images (omni takes one video input).
                rendered = await toolkit.video_generator.render(
                    prompt=user_prompt, reference_image_sources=[], source_video=source_video
                )
            else:
                # Cap reference images before refinement so the director sees the exact frames
                # passed to render.
                images = (
                    await toolkit.input_builder.get_turn_image_sources(
                        message=message,
                        replied_to=replied_to,
                        guild_id=self.answer.surface.guild_id,
                    )
                )[:MAX_VIDEO_REFERENCE_IMAGES]
                conversation_context = await self._load_refine_context()
                # A refine failure fails the turn and is attributed to the director on Responses.
                dispatched_model.set(toolkit.prompt_generator.prompt_model.name)
                set_turn_diagnostics(backend="responses")
                refined = await toolkit.prompt_generator.refine(
                    user_prompt=user_prompt,
                    instructions=VIDEO_PROMPT,
                    end_user_id=message.author.name,
                    image_bytes_list=[loaded.data for loaded in images] or None,
                    conversation_context=conversation_context,
                )
                render_images = list(images)
                if refined.include_self_reference:
                    persona_ref = load_persona_reference_image()
                    if persona_ref is not None:
                        render_images = append_video_reference(
                            sources=images, reference=persona_ref
                        )
                dispatched_model.set(toolkit.runtime_models.video_model.name)
                set_turn_diagnostics(backend="interactions")
                rendered = await toolkit.video_generator.render(
                    prompt=refined.prompt, reference_image_sources=render_images
                )
            video_bytes = rendered.data
            delivery = await self._deliver(data=video_bytes, filename=INLINE_VIDEO_FILENAME)
            if not delivery.delivered:
                await discard_task(task=context_task, label="prep", message_id=message.id)
                return
            reply = delivery.reply
            elapsed_seconds = time.monotonic() - started
            logfire.info(
                "gen_reply video delivered",
                message_id=message.id,
                model=toolkit.runtime_models.video_model.name,
                total_elapsed_seconds=elapsed_seconds,
                bytes=len(video_bytes),
                input_tokens=rendered.telemetry.input_tokens,
                output_tokens=rendered.telemetry.output_tokens,
                cached_tokens=rendered.telemetry.cached_tokens,
                cost=rendered.telemetry.cost_usd,
            )

        await self._reply_about_video(
            reply=reply,
            video_bytes=video_bytes,
            context_task=context_task,
            media_model=toolkit.runtime_models.video_model.name,
            question=user_prompt,
            answer_seconds=elapsed_seconds,
            media_telemetry=rendered.telemetry,
        )

    async def _reply_about_video(  # noqa: PLR0913 -- video upload + persona reply inputs
        self,
        reply: Message | None,
        video_bytes: bytes,
        context_task: asyncio.Task[ReplyContext],
        media_model: str = "",
        question: str = "",
        answer_seconds: float | None = None,
        media_telemetry: MediaRenderTelemetry | None = None,
    ) -> None:
        """Uploads `video_bytes` for a persona reply, draining `context_task` on upload failure."""
        video_part = await upload_as_input_file(
            client=self.answer.toolkit.gemini_client,
            source=video_bytes,
            mime_type="video/mp4",
            filename=INLINE_VIDEO_FILENAME,
            timeout_seconds=GENERATED_VIDEO_ACTIVATION_TIMEOUT_SECONDS,
            file_api_enabled=self.answer.config.file_api_enabled,
        )
        if video_part is None:
            await discard_task(task=context_task, label="prep", message_id=self.message.id)
            return
        await self.answer.stream_media_persona_reply(
            reply=reply,
            context_task=context_task,
            system_prompt=VIDEO_REPLY_PROMPT,
            focus_part=video_part,
            media_noun="video",
            media_model=media_model,
            question=question,
            answer_seconds=answer_seconds,
            media_telemetry=media_telemetry,
        )
