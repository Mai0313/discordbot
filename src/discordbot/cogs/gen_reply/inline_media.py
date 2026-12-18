"""Inline-marker media synthesis and attachment onto streamed Discord replies."""

from typing import Final, TypedDict
import asyncio
from collections.abc import Callable, Sequence

import logfire
from nextcord import File, Message, AllowedMentions
from pydantic import Field, BaseModel, ConfigDict, PrivateAttr, SkipValidation
from nextcord.ui import View

from discordbot.typings.media import (
    VOICE_REPLY_FILENAME,
    INLINE_IMAGE_FILENAME,
    INLINE_VIDEO_FILENAME,
    LoadedMedia,
    music_filename,
)
from discordbot.cogs.gen_reply.input import MessageInputBuilder
from discordbot.utils.discord_embeds import DISCORD_MESSAGE_LIMIT
from discordbot.utils.discord_errors import report_discord_failure
from discordbot.utils.media_delivery import (
    MEDIA_ENVELOPE_MARGIN,
    MediaItem,
    MediaDeliveryPlanner,
    upload_limit_for,
)
from discordbot.cogs.gen_reply.markers import MAX_INLINE_IMAGES, InlineMarkers
from discordbot.cogs.gen_reply.surface import TurnSurface
from discordbot.cogs.gen_reply.generation import (
    ImageGenerator,
    MusicGenerator,
    VideoGenerator,
    VoiceGenerator,
    MediaRenderTelemetry,
)
from discordbot.cogs.gen_reply.references import replied_to_message
from discordbot.cogs.gen_reply.status_marks import (
    IMAGE_EMOJI,
    MUSIC_EMOJI,
    VIDEO_EMOJI,
    VOICE_EMOJI,
)

VOICE_TIMEOUT_NOTICE: Final[str] = "語音生成逾時"
VOICE_FAILURE_NOTICE: Final[str] = "語音生成失敗"
IMAGE_FAILURE_NOTICE: Final[str] = "圖片生成失敗"
MUSIC_FAILURE_NOTICE: Final[str] = "音樂生成失敗"
VIDEO_FAILURE_NOTICE: Final[str] = "影片生成失敗"
MEDIA_ATTACH_FAILURE_NOTICE: Final[str] = "媒體附加失敗"
MEDIA_OVERSIZE_FAILURE_NOTICE: Final[str] = "媒體過大無法傳送"


class _MediaEditKwargs(TypedDict, total=False):
    """Typed optional kwargs forwarded to `Message.edit` for media attachments."""

    content: str
    files: list[File]
    view: View
    allowed_mentions: AllowedMentions


type V2MediaViewRenderer = Callable[[Sequence[str], str], tuple[View, bool]]


class InlineMediaResult(BaseModel):
    """State changes produced when attaching or hosting inline generated media onto a reply."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    landed: bool = Field(
        default=True,
        description="Whether every requested edit or hosted-link follow-up succeeded.",
    )
    hosted_block: str | None = Field(
        default=None,
        description="Hosted media URL block spliced into the reply, or None when not spliced.",
    )
    updated_content: str | None = Field(
        default=None,
        description="Full reply text after splicing `hosted_block`, or None when unchanged.",
    )
    attached_filenames: list[str] = Field(
        default_factory=list,
        description="Native Discord filenames landed onto the reply (for V2 container tracking).",
    )
    follow_up_message: SkipValidation[Message | None] = Field(
        default=None,
        description="Follow-up message carrying hosted URLs when they did not fit the main reply.",
    )
    failure_notices: list[str] = Field(
        default_factory=list,
        description="Deduplicated Traditional Chinese notices for failed, timed-out, or dropped media.",
    )
    telemetry: MediaRenderTelemetry = Field(
        default_factory=MediaRenderTelemetry,
        description="Accumulated token usage and USD cost across all rendered inline media items.",
    )


class InlineMediaAttacher(BaseModel):
    """Synthesizes and attaches inline-marker media (voice, image, music, video) onto a reply.

    Runs requested generators concurrently, plans native attachments vs URL hosting through
    `media_delivery`, and lands files or hosted links best-effort without raising into the reply
    pipeline.
    """

    model_config = ConfigDict(arbitrary_types_allowed=True)

    message: SkipValidation[Message] = Field(
        ..., description="Triggering Discord message providing author, guild, and log correlation."
    )
    surface: TurnSurface = Field(
        ..., description="Turn surface carrying status reactions and follow-ups."
    )
    markers: InlineMarkers = Field(
        ..., description="Extracted inline markers deciding which media types to generate."
    )
    media_delivery: MediaDeliveryPlanner = Field(
        ..., description="Decides attach-vs-host-vs-drop for generated media."
    )
    voice_text: str = Field(
        default="", description="Speechified text of `<generate-voice>` for TTS synthesis."
    )
    voice_generator: SkipValidation[VoiceGenerator | None] = Field(
        default=None, description="TTS engine for spoken replies; None disables voice."
    )
    image_generator: SkipValidation[ImageGenerator | None] = Field(
        default=None, description="Inline-image renderer; None disables `<generate-image>`."
    )
    input_builder: SkipValidation[MessageInputBuilder | None] = Field(
        default=None,
        description="Loads turn source images for inline image editing and video references.",
    )
    music_generator: SkipValidation[MusicGenerator | None] = Field(
        default=None, description="Inline-music renderer; None disables `<generate-music>`."
    )
    video_generator: SkipValidation[VideoGenerator | None] = Field(
        default=None, description="Inline-video renderer; None disables `<generate-video>`."
    )
    _failure_notices: list[str] = PrivateAttr(default_factory=list)
    _media_telemetry: list[MediaRenderTelemetry] = PrivateAttr(default_factory=list)

    def _record_failure(self, notice: str) -> None:
        """Records `notice` once while preserving first-seen order."""
        if notice not in self._failure_notices:
            self._failure_notices.append(notice)

    def _combined_telemetry(self) -> MediaRenderTelemetry:
        """Returns accumulated usage and USD cost across every inline media item rendered so far."""
        return MediaRenderTelemetry.combine(items=self._media_telemetry)

    async def _build_voice_candidate(self) -> MediaItem | None:
        """Synthesizes `<generate-voice>` to a WAV `MediaItem`, recording a failure notice on error."""
        if not self.markers.voice_requested:
            logfire.debug("Voice not requested by the answer model", message_id=self.message.id)
            return None
        if self.voice_generator is None:
            logfire.info(
                "Voice requested but disabled for this turn; replying without audio",
                message_id=self.message.id,
            )
            return None
        await self.surface.mark(emoji=VOICE_EMOJI)
        logfire.info(
            "Synthesizing voice reply", message_id=self.message.id, text_chars=len(self.voice_text)
        )
        clip = await self.voice_generator.generate(
            text=self.voice_text,
            end_user_id=self.message.author.name,
            style=self.markers.voice_style,
        )
        if clip.outcome == "empty":
            return None
        if clip.outcome == "timeout":
            self._record_failure(notice=VOICE_TIMEOUT_NOTICE)
            return None
        if clip.audio is None:
            self._record_failure(notice=VOICE_FAILURE_NOTICE)
            return None
        self._media_telemetry.append(clip.telemetry)
        return MediaItem(source=clip.audio, filename=VOICE_REPLY_FILENAME)

    async def _load_marker_source_images(self) -> list[LoadedMedia]:
        """Loads source images from the current and replied-to messages best-effort."""
        if self.input_builder is None:
            return []
        try:
            return await self.input_builder.get_turn_image_sources(
                message=self.message,
                replied_to=replied_to_message(message=self.message),
                guild_id=self.surface.guild_id,
            )
        except Exception as exc:  # Broad: best-effort source load; degrade to fresh generation.
            logfire.warn(
                "Inline image source load failed; generating without source pixels",
                message_id=self.message.id,
                error_type=type(exc).__name__,
                _exc_info=exc,
            )
            return []

    async def _build_image_candidates(
        self, source_images_task: asyncio.Task[list[LoadedMedia]] | None
    ) -> list[MediaItem]:
        """Renders `<generate-image>` prompts concurrently to PNG `MediaItem`s."""
        if not self.markers.image_prompts:
            return []
        if self.image_generator is None:
            logfire.info(
                "Inline image requested but disabled for this turn; replying without an image",
                message_id=self.message.id,
            )
            return []
        if self.markers.image_requests > MAX_INLINE_IMAGES:
            logfire.info(
                "Inline image requests exceed the per-reply cap; dropping the extras",
                message_id=self.message.id,
                requested=self.markers.image_requests,
                cap=MAX_INLINE_IMAGES,
            )
        await self.surface.mark(emoji=IMAGE_EMOJI)
        logfire.info(
            "Generating inline image reply",
            message_id=self.message.id,
            image_count=len(self.markers.image_prompts),
        )
        source_images = await source_images_task if source_images_task is not None else []
        source_bytes = [loaded.data for loaded in source_images]
        tasks = []
        for prompt in self.markers.image_prompts:
            tasks.append(
                self.image_generator.generate_with_telemetry(
                    user_prompt=prompt,
                    end_user_id=self.message.author.name,
                    image_bytes_list=source_bytes or None,
                )
            )
        rendered_images = await asyncio.gather(*tasks)
        candidates: list[MediaItem] = []
        dropped = False
        for index, rendered in enumerate(rendered_images, start=1):
            if rendered is None:
                dropped = True
                continue
            self._media_telemetry.append(rendered.telemetry)
            # Use distinct names for multiple images; Discord collides on duplicate filenames.
            filename = (
                INLINE_IMAGE_FILENAME
                if len(self.markers.image_prompts) == 1
                else f"generated_{index}.png"
            )
            candidates.append(MediaItem(source=rendered.data, filename=filename))
        if dropped:
            self._record_failure(notice=IMAGE_FAILURE_NOTICE)
        return candidates

    async def _build_music_candidate(self) -> MediaItem | None:
        """Renders `<generate-music>` to an audio `MediaItem`, recording a failure notice on error."""
        if self.markers.music_prompt is None:
            logfire.debug("Music not requested by the answer model", message_id=self.message.id)
            return None
        if self.music_generator is None:
            logfire.info(
                "Inline music requested but disabled for this turn; replying without music",
                message_id=self.message.id,
            )
            return None
        await self.surface.mark(emoji=MUSIC_EMOJI)
        logfire.info("Generating inline music reply", message_id=self.message.id)
        clip = await self.music_generator.generate(user_prompt=self.markers.music_prompt)
        if clip is None:
            self._record_failure(notice=MUSIC_FAILURE_NOTICE)
            return None
        self._media_telemetry.append(clip.telemetry)
        return MediaItem(source=clip.audio, filename=music_filename(mime_type=clip.mime_type))

    async def _build_video_candidate(
        self, source_images_task: asyncio.Task[list[LoadedMedia]] | None
    ) -> MediaItem | None:
        """Renders `<generate-video>` to an MP4 `MediaItem`, recording a failure notice on error."""
        if self.markers.video_prompt is None:
            logfire.debug("Video not requested by the answer model", message_id=self.message.id)
            return None
        if self.video_generator is None:
            logfire.info(
                "Inline video requested but disabled for this turn; replying without video",
                message_id=self.message.id,
            )
            return None
        await self.surface.mark(emoji=VIDEO_EMOJI)
        logfire.info("Generating inline video reply", message_id=self.message.id)
        source_images = await source_images_task if source_images_task is not None else []
        rendered = await self.video_generator.generate_with_telemetry(
            user_prompt=self.markers.video_prompt, reference_image_sources=source_images or None
        )
        if rendered is None:
            self._record_failure(notice=VIDEO_FAILURE_NOTICE)
            return None
        self._media_telemetry.append(rendered.telemetry)
        return MediaItem(source=rendered.data, filename=INLINE_VIDEO_FILENAME)

    def _take_media_result[ResultT](
        self,
        task: asyncio.Task[ResultT],
        completed: bool,
        default: ResultT,
        media: str,
        failure_notice: str,
    ) -> ResultT:
        """Extracts one finished media task's result, recording `failure_notice` on unexpected error."""
        if not completed:
            return default
        try:
            return task.result()
        except Exception as exc:
            # Broad: best-effort inline media builders must not escape `finalize_reply`.
            logfire.warn(
                "Inline media builder raised unexpectedly; dropping it",
                message_id=self.message.id,
                media=media,
                error_type=type(exc).__name__,
                _exc_info=exc,
            )
            self._record_failure(notice=failure_notice)
            return default

    async def _collect_generated_media(self) -> list[MediaItem]:
        """Runs inline media builders concurrently, cancelling stragglers on cancellation."""
        # Share one source-image fetch across inline image and video builders.
        source_images_task = (
            asyncio.ensure_future(self._load_marker_source_images())
            if (self.image_generator is not None and self.markers.image_prompts)
            or (self.video_generator is not None and self.markers.video_prompt is not None)
            else None
        )
        voice_task = asyncio.ensure_future(self._build_voice_candidate())
        music_task = asyncio.ensure_future(self._build_music_candidate())
        video_task = asyncio.ensure_future(
            self._build_video_candidate(source_images_task=source_images_task)
        )
        image_task = asyncio.ensure_future(
            self._build_image_candidates(source_images_task=source_images_task)
        )
        # Cancel and drain pending builds and `source_images_task` in finally because
        # `asyncio.wait` does not cancel on outer cancellation.
        builds: set[asyncio.Task[MediaItem | None] | asyncio.Task[list[MediaItem]]] = {
            voice_task,
            music_task,
            video_task,
            image_task,
        }
        try:
            done, _ = await asyncio.wait(builds)
        finally:
            to_drain: list[asyncio.Task[object]] = []
            for task in builds:
                if not task.done():
                    task.cancel()
                    to_drain.append(task)
            if source_images_task is not None and not source_images_task.done():
                source_images_task.cancel()
                to_drain.append(source_images_task)
            if to_drain:
                await asyncio.gather(*to_drain, return_exceptions=True)
        voice_candidate = self._take_media_result(
            task=voice_task,
            completed=voice_task in done,
            default=None,
            media="voice",
            failure_notice=VOICE_FAILURE_NOTICE,
        )
        music_candidate = self._take_media_result(
            task=music_task,
            completed=music_task in done,
            default=None,
            media="music",
            failure_notice=MUSIC_FAILURE_NOTICE,
        )
        video_candidate = self._take_media_result(
            task=video_task,
            completed=video_task in done,
            default=None,
            media="video",
            failure_notice=VIDEO_FAILURE_NOTICE,
        )
        image_candidates = self._take_media_result(
            task=image_task,
            completed=image_task in done,
            default=[],
            media="image",
            failure_notice=IMAGE_FAILURE_NOTICE,
        )
        return [
            item
            for item in (voice_candidate, music_candidate, video_candidate, *image_candidates)
            if item is not None
        ]

    async def _send_hosted_follow_up(
        self, reply: Message, follow_up: str, hosted_count: int, file_count: int
    ) -> Message | None:
        """Posts hosted media links as a follow-up message when appending them overflows `reply`."""
        try:
            return await self.surface.follow_up(
                previous=reply, content=follow_up, allowed_mentions=AllowedMentions.none()
            )
        except Exception as exc:
            # Broad: best-effort hosted-link follow-up must not raise into the reply pipeline.
            report_discord_failure(
                error=exc,
                not_found_message="Hosted media link follow-up failed; the media URL was never posted",
                not_found_level="warn",
                not_found_exc_info=True,
                forbidden_message="Hosted media link follow-up failed; the media URL was never posted",
                other_message="Hosted media link follow-up failed; the media URL was never posted",
                message_id=self.message.id,
                hosted_url_count=hosted_count,
                file_count=file_count,
            )
            self._record_failure(notice=MEDIA_ATTACH_FAILURE_NOTICE)
            return None

    @staticmethod
    def _plan_media_edit_payload(
        filenames: Sequence[str],
        hosted_urls: Sequence[str],
        render_with_hosted: Callable[[str], str],
        render_v2_view: V2MediaViewRenderer | None,
    ) -> tuple[str | None, View | None, str | None, str | None]:
        """Computes `(content, v2_view, spliced_hosted, follow_up)` for one media attachment edit."""
        hosted_block = "-# 媒體過大，改用連結\n" + "\n".join(hosted_urls) if hosted_urls else ""
        if render_v2_view is not None:
            if hosted_block:
                candidate_view, fits = render_v2_view(filenames, hosted_block)
                if fits:
                    return None, candidate_view, hosted_block, None
                fallback_view = render_v2_view(filenames, "")[0] if filenames else None
                return None, fallback_view, None, hosted_block
            return None, (render_v2_view(filenames, "")[0] if filenames else None), None, None
        if not hosted_block:
            return None, None, None, None
        candidate = render_with_hosted(hosted_block)
        if len(candidate) <= DISCORD_MESSAGE_LIMIT:
            return candidate, None, hosted_block, None
        return None, None, None, hosted_block

    async def apply_media_edit(
        self,
        reply: Message,
        files: list[File],
        hosted_urls: list[str],
        render_with_hosted: Callable[[str], str],
        render_v2_view: V2MediaViewRenderer | None = None,
    ) -> InlineMediaResult:
        """Edits `files` and `hosted_urls` onto `reply` (or follow-up), returning state updates.

        Args:
            reply (Message): Target Discord reply message to attach media onto.
            files (list[File]): Native Discord file attachments to upload.
            hosted_urls (list[str]): Hosted media URLs for oversized items.
            render_with_hosted (Callable[[str], str]): Renders the full plain-text reply with a
                candidate hosted-URL block spliced above notes and footer.
            render_v2_view (V2MediaViewRenderer | None): When `reply` is a Components V2 card,
                builds `(view, fits)` for candidate native filenames and hosted-URL block.
        """
        if not files and not hosted_urls:
            return InlineMediaResult(
                failure_notices=list(self._failure_notices), telemetry=self._combined_telemetry()
            )
        filenames = [file.filename for file in files if file.filename is not None]
        content, v2_view, spliced_hosted, follow_up = self._plan_media_edit_payload(
            filenames=filenames,
            hosted_urls=hosted_urls,
            render_with_hosted=render_with_hosted,
            render_v2_view=render_v2_view,
        )

        if files or content is not None or v2_view is not None:
            edit_kwargs: _MediaEditKwargs = {"allowed_mentions": AllowedMentions.none()}
            if content is not None:
                edit_kwargs["content"] = content
            if v2_view is not None:
                edit_kwargs["view"] = v2_view
            if files:
                edit_kwargs["files"] = files
            try:
                await reply.edit(**edit_kwargs)
            except Exception as exc:
                # Broad: best-effort media attach must not raise into the reply pipeline.
                report_discord_failure(
                    error=exc,
                    not_found_message="Failed to attach generated media onto the reply",
                    not_found_level="warn",
                    not_found_exc_info=True,
                    forbidden_message="Failed to attach generated media onto the reply",
                    other_message="Failed to attach generated media onto the reply",
                    message_id=self.message.id,
                    file_count=len(files),
                    hosted_count=len(hosted_urls),
                )
                self._record_failure(notice=MEDIA_ATTACH_FAILURE_NOTICE)
                return InlineMediaResult(
                    landed=False,
                    failure_notices=list(self._failure_notices),
                    telemetry=self._combined_telemetry(),
                )
        follow_up_message: Message | None = None
        if follow_up is not None:
            follow_up_message = await self._send_hosted_follow_up(
                reply=reply,
                follow_up=follow_up,
                hosted_count=len(hosted_urls),
                file_count=len(files),
            )
            if follow_up_message is None:
                return InlineMediaResult(
                    landed=False,
                    failure_notices=list(self._failure_notices),
                    telemetry=self._combined_telemetry(),
                )
        return InlineMediaResult(
            landed=True,
            hosted_block=spliced_hosted,
            updated_content=content,
            attached_filenames=filenames if files else [],
            follow_up_message=follow_up_message,
            failure_notices=list(self._failure_notices),
            telemetry=self._combined_telemetry(),
        )

    async def attach(
        self,
        reply: Message | None,
        reply_deleted: bool,
        render_with_hosted: Callable[[str], str],
        render_v2_view: V2MediaViewRenderer | None = None,
    ) -> InlineMediaResult:
        """Builds inline media and attaches or hosts them in one edit.

        Args:
            reply (Message | None): Target reply message, or None when no reply landed.
            reply_deleted (bool): Whether the user deleted `reply` mid-stream.
            render_with_hosted (Callable[[str], str]): Renders reply content with a hosted-URL block.
            render_v2_view (V2MediaViewRenderer | None): Optional Components V2 view renderer when
                `reply` is a V2 card.
        """
        self._failure_notices.clear()
        self._media_telemetry.clear()
        if reply_deleted:
            # User deleted the reply; skip inline media and failure notices.
            return InlineMediaResult()
        if reply is None:
            if self.markers.media_requested:
                logfire.warn(
                    "Media requested but the reply was never sent; dropping it",
                    message_id=self.message.id,
                )
            return InlineMediaResult()
        items = await self._collect_generated_media()
        if not items:
            return InlineMediaResult(
                failure_notices=list(self._failure_notices), telemetry=self._combined_telemetry()
            )
        plan = await self.media_delivery.plan(
            items=items,
            upload_limit=upload_limit_for(guild=self.message.guild),
            envelope_margin=MEDIA_ENVELOPE_MARGIN,
        )
        if plan.dropped_items or plan.clamped_items:
            self._record_failure(notice=MEDIA_OVERSIZE_FAILURE_NOTICE)
        files = [item.to_file() for item in plan.native]
        result = await self.apply_media_edit(
            reply=reply,
            files=files,
            hosted_urls=plan.hosted_urls,
            render_with_hosted=render_with_hosted,
            render_v2_view=render_v2_view,
        )
        if not result.landed:
            return result
        if files or plan.hosted_urls:
            logfire.info(
                "Generated media attached",
                message_id=self.message.id,
                file_count=len(files),
                hosted_count=len(plan.hosted_urls),
            )
        return result
