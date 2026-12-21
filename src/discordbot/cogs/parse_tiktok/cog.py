"""Expands TikTok video URLs into Discord Components V2 cards and video attachments.

Lifecycle and reactions live in `utils/expansion_cog.py`; this cog provides best-effort TikTok
video reading via `services/platforms/ytdlp.py::VideoDownloader` (throttled by
`services/platforms/tiktok.py`) and 3B frameless Components V2 delivery. Unsupported items
(`/photo/` redirects, live streams, playlists) and failures withdraw the placeholder silently.
"""

import asyncio
from pathlib import Path
import contextlib
from collections.abc import Sequence

import logfire
from nextcord import Message
from pydantic import Field, BaseModel
from nextcord.ext import commands
from yt_dlp.utils import YoutubeDLError
from nextcord.components import Component, TextDisplay

from discordbot.typings.emojis import LINK_SOURCE_EMOJIS
from discordbot.typings.timeouts import TIKTOK_EXPAND_TIMEOUT_SECONDS
from discordbot.utils.link_errors import LinkReadError
from discordbot.utils.scratch_dir import scratch_directory
from discordbot.utils.expansion_cog import (
    TRUNCATION_NOTICE,
    DISCORD_V2_TEXT_LIMIT,
    ExpansionCog,
    ExpansionDelivery,
    ConversationExpansionCog,
    v2_text_length,
    build_bottom_bar,
    format_post_header,
    build_post_top_block,
    build_media_galleries,
    build_link_button_rows,
)
from discordbot.utils.discord_embeds import (
    DISCORD_V2_BYTE_LIMIT,
    utf16_length,
    clip_to_v2_limits,
    target_allows_file_uploads,
)
from discordbot.utils.file_downloads import DownloadTooLargeError
from discordbot.utils.media_delivery import (
    MEDIA_ENVELOPE_MARGIN,
    MediaItem,
    upload_limit_for,
    build_media_delivery_planner,
)
from discordbot.services.platforms.ytdlp import (
    VideoMetadata,
    DownloadResult,
    VideoDownloader,
    download_with_stop_signal,
)
from discordbot.utils.discord_components import v2_tree_utf8_bytes
from discordbot.services.platforms.tiktok import (
    TIKTOK_POST_LINK,
    tiktok_url_locks,
    is_tiktok_photo_url,
    strip_tiktok_url_query,
    tiktok_fetch_semaphore,
)

_OPEN_LABEL = "在 TikTok 開啟 ↗"
_FALLBACK_FOOTER = "TikTok"


class TikTokPost(BaseModel):
    """A parsed TikTok video together with its downloaded file, or `None` when skipped."""

    metadata: VideoMetadata = Field(
        ..., description="The video's uploader, caption, and canonical URL."
    )
    download: DownloadResult | None = Field(
        default=None,
        description=(
            "The downloaded clip in a scratch directory removed once the expansion is on screen, "
            "or None when the link resolved to an unsupported item."
        ),
    )


class TikTokCogs(ExpansionCog[TikTokPost]):
    """Expands TikTok video links into Discord Components V2 cards and video attachments.

    Attributes:
        media_delivery: Planner deciding whether the clip attaches natively or is hosted as a URL.
        downloader_factory: Per-invocation yt-dlp downloader constructor, one per scratch directory.
    """

    SOURCE = "tiktok"
    PLATFORM = "TikTok"
    POST_LINK = TIKTOK_POST_LINK
    PLACEHOLDER_TEXT = "-# 正在讀取 TikTok 影片⋯"

    def __init__(self, bot: commands.Bot) -> None:
        """Initializes the TikTokCogs instance.

        Args:
            bot (commands.Bot): The Discord bot instance.
        """
        super().__init__(bot=bot)
        self.media_delivery = build_media_delivery_planner()
        self.downloader_factory = VideoDownloader

    def _log_url(self, url: str) -> str:
        """Strips tracking query and fragment parameters so logs and audits stay clean."""
        return strip_tiktok_url_query(url=url)

    def _hosting_available(self) -> bool:
        """Returns whether external media hosting is configured and its serve dir exists."""
        config = self.media_delivery.media_hosting.config
        return config.available and Path(config.serve_dir).is_dir()

    def _video_download_cap(self, message: Message) -> int:
        """Returns the max bytes worth downloading for `message`, or 0 when nothing can deliver."""
        if self._hosting_available():
            return ConversationExpansionCog.VIDEO_DOWNLOAD_MAX_BYTES
        if not target_allows_file_uploads(target=message):
            return 0
        native_cap = max(upload_limit_for(guild=message.guild) - MEDIA_ENVELOPE_MARGIN, 0)
        return min(ConversationExpansionCog.VIDEO_DOWNLOAD_MAX_BYTES, native_cap)

    async def read(
        self, message: Message, url: str, stack: contextlib.AsyncExitStack
    ) -> TikTokPost:
        """Returns the parsed video metadata and downloaded clip in a scratch directory on `stack`.

        The per-URL lock and fetch semaphore (`services/platforms/tiktok.py`) cover only the
        TikTok-facing yt-dlp work, never the Discord upload that follows. Live streams, playlists,
        `/photo/` redirects, zero-capacity destinations, and oversize clips return `download=None`
        so the expansion skips silently.

        Args:
            message (Message): The message carrying the link, recorded on skip logs.
            url (str): The TikTok URL to read.
            stack (contextlib.AsyncExitStack): Holds the scratch directory until delivery finishes.
        """
        clean_url = strip_tiktok_url_query(url=url)
        byte_cap = self._video_download_cap(message=message)
        if byte_cap <= 0:
            logfire.info(
                "Skipping TikTok expansion with no deliverable attachment or hosting capacity",
                url=clean_url,
                message_id=message.id,
            )
            return TikTokPost(metadata=VideoMetadata(), download=None)

        download_dir = stack.enter_context(scratch_directory(prefix="parse-tiktok-"))
        downloader = self.downloader_factory(output_folder=download_dir)
        async with (
            tiktok_url_locks.hold(key=clean_url),
            tiktok_fetch_semaphore.get(),
            asyncio.timeout(delay=TIKTOK_EXPAND_TIMEOUT_SECONDS),
        ):
            try:
                metadata = await asyncio.to_thread(downloader.parse_metadata, url=url)
            except (YoutubeDLError, RuntimeError) as error:
                raise LinkReadError(str(error)) from error
            if (
                metadata.is_live
                or metadata.from_playlist
                or is_tiktok_photo_url(url=metadata.webpage_url)
            ):
                logfire.info(
                    "Skipping unsupported TikTok item during expansion",
                    url=clean_url,
                    resolved_url=strip_tiktok_url_query(url=metadata.webpage_url),
                    message_id=message.id,
                    is_live=metadata.is_live,
                    from_playlist=metadata.from_playlist,
                )
                return TikTokPost(metadata=metadata, download=None)
            try:
                download = await download_with_stop_signal(
                    downloader=downloader, url=url, quality="best", max_items=1, max_bytes=byte_cap
                )
            except DownloadTooLargeError as error:
                logfire.warn(
                    "TikTok video exceeds the byte cap; skipping expansion",
                    url=clean_url,
                    message_id=message.id,
                    max_bytes=byte_cap,
                    reason=str(error),
                )
                return TikTokPost(metadata=metadata, download=None)
            except (YoutubeDLError, RuntimeError) as error:
                raise LinkReadError(str(error)) from error
        return TikTokPost(metadata=metadata, download=download)

    async def build_delivery(
        self, message: Message, url: str, parsed: TikTokPost
    ) -> ExpansionDelivery | None:
        """Returns the expansion card and video attachment, or `None` when skipped or undeliverable.

        Args:
            message (Message): The message carrying the link.
            url (str): The TikTok URL that was read.
            parsed (TikTokPost): The probed metadata and optional downloaded clip.
        """
        if parsed.download is None:
            return None
        logged_url = self._log_url(url=url)
        if not parsed.download.filenames:
            logfire.info(
                "TikTok download returned no files; skipping expansion",
                url=logged_url,
                message_id=message.id,
            )
            return None

        items = [MediaItem(source=path, filename=path.name) for path in parsed.download.filenames]
        total_mb = sum(item.size for item in items) / 1024 / 1024
        upload_limit = (
            upload_limit_for(guild=message.guild)
            if target_allows_file_uploads(target=message)
            else 0
        )
        plan = await self.media_delivery.plan(
            items=items, upload_limit=upload_limit, envelope_margin=MEDIA_ENVELOPE_MARGIN
        )
        if not plan.native and not plan.hosted_urls:
            logfire.warn(
                "TikTok media could not be attached or hosted; refusing the post",
                url=logged_url,
                message_id=message.id,
                total_mb=total_mb,
            )
            return None

        post_url = strip_tiktok_url_query(url=parsed.metadata.webpage_url or url) or logged_url
        components = self._build_components(
            metadata=parsed.metadata,
            url=post_url,
            total_mb=total_mb,
            native=plan.native,
            hosted_urls=plan.hosted_urls,
        )
        return ExpansionDelivery(components=components, media=plan.native)

    @classmethod
    def _build_components(
        cls,
        metadata: VideoMetadata,
        url: str,
        total_mb: float,
        native: Sequence[MediaItem],
        hosted_urls: Sequence[str],
    ) -> list[Component]:
        """Builds the 3B frameless Components V2 card for a TikTok video clip."""
        stats = f"影片 · {total_mb:.1f} MB" if total_mb > 0 else _FALLBACK_FOOTER
        bottom_bar = build_bottom_bar(
            stats=stats, open_label=_OPEN_LABEL, post_url=url, fallback_label=_FALLBACK_FOOTER
        )
        hosted_rows, overflow_lines = build_link_button_rows(
            urls=hosted_urls, single_label="🎬 觀看影片 ↗", numbered_prefix="🎬 觀看影片"
        )
        notice_component = (
            TextDisplay(content="\n".join(overflow_lines)) if overflow_lines else None
        )

        header = format_post_header(
            platform_emoji=LINK_SOURCE_EMOJIS[cls.SOURCE], author=metadata.uploader
        )
        galleries = build_media_galleries(
            media_urls=[f"attachment://{item.filename}" for item in native]
        )
        fixed_text = (
            utf16_length(value=header)
            + v2_text_length(components=[bottom_bar])
            + (
                v2_text_length(components=[notice_component])
                if notice_component is not None
                else 0
            )
        )
        caption_limit = max(DISCORD_V2_TEXT_LIMIT - fixed_text - 1, 0)
        skeleton: list[Component] = [build_post_top_block(header=header, body=""), *galleries]
        if notice_component is not None:
            skeleton.append(notice_component)
        skeleton.extend((bottom_bar, *hosted_rows))
        caption_byte_limit = max(
            DISCORD_V2_BYTE_LIMIT - v2_tree_utf8_bytes(components=skeleton) - 2, 0
        )
        raw_caption = (metadata.description or metadata.title).strip()
        caption = clip_to_v2_limits(
            text=raw_caption,
            max_utf16=caption_limit,
            max_bytes=caption_byte_limit,
            notice=TRUNCATION_NOTICE,
        )

        components: list[Component] = [
            build_post_top_block(header=header, body=caption),
            *galleries,
        ]
        if notice_component is not None:
            components.append(notice_component)
        components.append(bottom_bar)
        components.extend(hosted_rows)
        return components


def setup(bot: commands.Bot) -> None:
    """Adds the TikTokCogs to the bot.

    Args:
        bot (commands.Bot): The Discord bot instance.
    """
    bot.add_cog(TikTokCogs(bot), override=True)
