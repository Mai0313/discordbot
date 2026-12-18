"""Slash command cog that downloads a video, or a Douyin gallery, and sends it back."""

from typing import Final
import asyncio
from pathlib import Path

import logfire
import nextcord
from nextcord import Locale, ButtonStyle, Interaction, SlashOption, AllowedMentions
from nextcord.ext import commands
from nextcord.components import Button as V2Button
from nextcord.components import (
    Section,
    ActionRow,
    Component,
    Container,
    Separator,
    FileDisplay,
    TextDisplay,
    MediaGallery,
    UnfurledMedia,
    MediaGalleryItem,
    SeparatorSpacingSize,
)

from discordbot.utils.urls import extract_first_url
from discordbot.typings.video import VideoQuality
from discordbot.typings.colors import DISCORD_RED, NEUTRAL_BLUE
from discordbot.typings.commands import INSTALL_CONTEXTS, INTERACTION_CONTEXTS
from discordbot.typings.timeouts import VIDEO_DOWNLOAD_TIMEOUT_SECONDS
from discordbot.utils.scratch_dir import scratch_directory
from discordbot.utils.discord_embeds import DISCORD_ATTACHMENT_LIMIT
from discordbot.utils.media_delivery import (
    MEDIA_ENVELOPE_MARGIN,
    MediaItem,
    upload_limit_for,
    build_media_delivery_planner,
)
from discordbot.utils.douyin_delivery import plan_douyin_delivery, douyin_delivery_lines
from discordbot.services.platforms.ytdlp import (
    DownloadResult,
    VideoDownloader,
    download_with_stop_signal,
)
from discordbot.services.platforms.douyin import (
    DOUYIN_URL_RE,
    DouyinDownload,
    DouyinDownloader,
    DouyinBlockedError,
    DouyinTransferError,
    DouyinUnavailableError,
    is_douyin_url,
)

# Slash-option labels mapped to `VideoQuality` presets.
QUALITY_CHOICES: dict[str, VideoQuality] = {
    "Best Quality": "best",
    "High (1080p)": "high",
    "Medium (720p)": "medium",
    "Low (480p, 540p on Douyin)": "low",
}

_QUALITY_LABELS: Final[dict[VideoQuality, str]] = {
    preset: label for label, preset in QUALITY_CHOICES.items()
}

_DOWNLOAD_FAILED = "-# 檔案無法下載"
_VIDEO_SUFFIXES: Final[frozenset[str]] = frozenset({".mp4", ".mov", ".webm", ".mkv", ".m4v"})
_IMAGE_SUFFIXES: Final[frozenset[str]] = frozenset({".jpg", ".jpeg", ".png", ".webp", ".gif"})
_MAX_BUTTON_URL_LEN: Final[int] = 512
_ACTION_ROW_BUTTON_LIMIT: Final[int] = 5


def douyin_failure_message(error: Exception) -> str:
    """Returns the user-facing status line for a Douyin download failure.

    Distinguishes `DouyinUnavailableError`, `DouyinBlockedError`, `DouyinTransferError`, and
    `TimeoutError`, falling back to `_DOWNLOAD_FAILED`.

    Args:
        error (Exception): Exception raised during Douyin download.
    """
    if isinstance(error, DouyinUnavailableError):
        return "-# 這則貼文已被刪除或設為私人"
    if isinstance(error, DouyinBlockedError):
        return "-# 抖音暫時擋住了請求，請稍後再試"
    if isinstance(error, DouyinTransferError):
        return "-# 這次沒有抓到,稍後再試一次"
    if isinstance(error, TimeoutError):
        return "-# 抖音回應太慢,這次沒有抓到;稍後再試一次"
    return _DOWNLOAD_FAILED


def _is_valid_link_url(url: str) -> bool:
    """Returns whether `url` is accepted by Discord link buttons."""
    return url.startswith(("http://", "https://")) and len(url) <= _MAX_BUTTON_URL_LEN


def _is_video_filename(filename: str) -> bool:
    """Returns whether `filename` carries a video extension Discord renders inline."""
    return Path(filename).suffix.lower() in _VIDEO_SUFFIXES


def _is_image_filename(filename: str) -> bool:
    """Returns whether `filename` carries an image extension suitable for `MediaGallery`."""
    return Path(filename).suffix.lower() in _IMAGE_SUFFIXES


def _build_header(
    title: str, subtitle: str, button_label: str | None = None, button_url: str | None = None
) -> Component:
    """Builds the top header as a link-button `Section` when a valid URL is given, else `TextDisplay`."""
    header_text = TextDisplay(content=f"### {title}\n-# {subtitle}")
    if button_label and button_url and _is_valid_link_url(url=button_url):
        return Section(
            accessory=V2Button(style=ButtonStyle.link, label=button_label, url=button_url),
            components=[header_text],
        )
    return header_text


def _build_error_container(message: str) -> Container:
    """Wraps a failure or refusal notice in a red Components V2 `Container`."""
    return Container(accent_color=DISCORD_RED, components=[TextDisplay(content=message)])


def _build_hosted_button_rows(hosted_urls: list[str]) -> list[ActionRow]:
    """Packs hosted download URLs into link-button `ActionRow`s (at most five per row)."""
    valid_urls = [url for url in hosted_urls if _is_valid_link_url(url=url)]
    if not valid_urls:
        return []
    rows: list[ActionRow] = []
    single = len(valid_urls) == 1
    for start in range(0, len(valid_urls), _ACTION_ROW_BUTTON_LIMIT):
        chunk = valid_urls[start : start + _ACTION_ROW_BUTTON_LIMIT]
        buttons: list[Component] = [
            V2Button(
                style=ButtonStyle.link,
                label="↗ 開啟外部檔案" if single else f"↗ 開啟外部檔案 {start + offset + 1}",
                url=hosted_url,
            )
            for offset, hosted_url in enumerate(chunk)
        ]
        rows.append(ActionRow(components=buttons))
    return rows


def build_delivery_container(  # noqa: PLR0913 -- card header, media, hosted URLs, and notices
    title: str,
    quality: VideoQuality,
    file_size_mb: float,
    source_url: str,
    native: list[MediaItem],
    hosted_urls: list[str],
    notices: list[str],
) -> Container:
    """Builds the Components V2 delivery `Container` for attached and/or hosted downloads.

    Single video or image-gallery attachments use `MediaGallery` for native inline playback;
    multi-video or non-video attachments use `FileDisplay` blocks inside the container.

    Args:
        title (str): Card heading text.
        quality (VideoQuality): Requested quality preset.
        file_size_mb (float): Combined download size in megabytes.
        source_url (str): Original URL for the header link button.
        native (list[MediaItem]): Attachments uploaded directly with the message.
        hosted_urls (list[str]): External URLs for oversize items.
        notices (list[str]): Optional omitted/dropped status lines.
    """
    quality_label = _QUALITY_LABELS[quality]
    subtitle = f"畫質 {quality_label} · 檔案大小 {file_size_mb:.1f} MB"
    items: list[Component] = [
        _build_header(
            title=title, subtitle=subtitle, button_label="↗ 原始連結", button_url=source_url
        )
    ]

    if native:
        use_gallery = (
            len(native) == 1
            and (
                _is_video_filename(filename=native[0].filename)
                or _is_image_filename(filename=native[0].filename)
            )
        ) or all(_is_image_filename(filename=item.filename) for item in native)
        if use_gallery:
            items.append(
                MediaGallery(
                    items=[
                        MediaGalleryItem(media=UnfurledMedia(url=f"attachment://{item.filename}"))
                        for item in native
                    ]
                )
            )
        else:
            for item in native:
                items.append(FileDisplay(file=UnfurledMedia(url=f"attachment://{item.filename}")))

    if notices:
        items.append(TextDisplay(content="\n".join(notices)))

    hosted_rows = _build_hosted_button_rows(hosted_urls=hosted_urls)
    if hosted_rows:
        items.append(Separator(divider=True, spacing=SeparatorSpacingSize.small))
        items.extend(hosted_rows)

    return Container(accent_color=NEUTRAL_BLUE, components=items)


def build_hosted_url_container(
    quality: VideoQuality, file_size_mb: float, public_url: str
) -> Container:
    """Builds the Components V2 `Container` for a single oversize file served via hosted URL.

    Args:
        quality (VideoQuality): Requested quality preset.
        file_size_mb (float): File size in megabytes.
        public_url (str): Hosted download URL opened by the header link button.
    """
    quality_label = _QUALITY_LABELS[quality]
    subtitle = f"畫質 {quality_label} · 檔案大小 {file_size_mb:.1f} MB (過大，改用外部連結)"
    return Container(
        accent_color=NEUTRAL_BLUE,
        components=[
            _build_header(
                title="🎬 影片下載完成",
                subtitle=subtitle,
                button_label="↗ 開啟影片",
                button_url=public_url,
            )
        ],
    )


class VideoCogs(commands.Cog):
    """Downloads videos from slash command requests.

    Attributes:
        bot (commands.Bot): The Discord bot instance that owns this cog.
        media_delivery (MediaDeliveryPlanner): Planner deciding which files attach and which are
            hosted as a URL.
    """

    def __init__(self, bot: commands.Bot):
        """Initializes the cog.

        Args:
            bot (commands.Bot): The Discord bot instance.
        """
        self.bot = bot
        self.media_delivery = build_media_delivery_planner()

    @nextcord.slash_command(
        name="download_video",
        description="Download a video from various platforms and send it back.",
        name_localizations={Locale.zh_TW: "下載影片", Locale.ja: "動画ダウンロード"},
        description_localizations={
            Locale.zh_TW: "從多種平台下載影片並傳送 (支援 YouTube, Facebook, Instagram, X, Tiktok, 抖音 等)",
            Locale.ja: "YouTube, Facebook, Instagram, X, Tiktok, 抖音 などから動画をダウンロードして送信します。",
        },
        nsfw=False,
        integration_types=INSTALL_CONTEXTS,
        contexts=INTERACTION_CONTEXTS,
    )
    async def download_video(
        self,
        interaction: Interaction[commands.Bot],
        url: str = SlashOption(
            description="Video URL, or the share text containing it (YouTube, Instagram, X, Douyin, etc.)",
            description_localizations={
                Locale.zh_TW: "影片連結,或含有連結的分享文字 (YouTube, Instagram, X, 抖音 等)",
                Locale.ja: "動画のリンク、またはそれを含む共有テキスト (YouTube, Instagram, X, 抖音 など)",
            },
            required=True,
        ),
        quality: VideoQuality = SlashOption(
            description="Video quality (higher quality = larger file size)",
            description_localizations={
                Locale.zh_TW: "影片畫質 (畫質越高,檔案越大)",
                Locale.ja: "動画の画質 (高画質ほどファイルサイズが大きくなります)",
            },
            required=False,
            default="best",
            choices=QUALITY_CHOICES,
        ),
    ) -> None:
        """Downloads a video or Douyin gallery from `url` and sends it back.

        Args:
            interaction (Interaction[commands.Bot]): The interaction that triggered the command.
            url (str): Video URL or share text containing one.
            quality (VideoQuality): Desired video quality preset.
        """
        await interaction.response.defer()
        await interaction.edit_original_message(
            components=[TextDisplay(content="-# 正在下載影片...")]
        )

        # Run `DOUYIN_URL_RE` first so share text glued to CJK characters is not swallowed.
        url = extract_first_url(text=url, patterns=(DOUYIN_URL_RE,))

        upload_limit = upload_limit_for(guild=interaction.guild, interaction=interaction)

        # Douyin never reaches yt-dlp: `services/platforms/douyin.py` has why.
        if is_douyin_url(url=url):
            await self._download_douyin(
                interaction=interaction, url=url, quality=quality, upload_limit=upload_limit
            )
            return

        try:
            with scratch_directory(prefix="download-video-") as download_dir:
                downloader = VideoDownloader(output_folder=download_dir)
                # Wall-clock bound; yt-dlp's `socket_timeout` multiplies across retries.
                async with asyncio.timeout(delay=VIDEO_DOWNLOAD_TIMEOUT_SECONDS):
                    result = await download_with_stop_signal(
                        downloader=downloader,
                        url=url,
                        quality=quality,
                        max_items=DISCORD_ATTACHMENT_LIMIT,
                    )
                try:
                    await self._deliver_download(
                        interaction=interaction,
                        url=url,
                        quality=quality,
                        result=result,
                        upload_limit=upload_limit,
                    )
                except Exception as error:
                    # Broad on purpose: anything narrower falls through to the handler below
                    # and is logged as a download failure.
                    logfire.warn(
                        "Video delivery failed",
                        url=url,
                        error_type=type(error).__name__,
                        _exc_info=error,
                    )
                    await self._edit_quietly(interaction=interaction, message=_DOWNLOAD_FAILED)
        except Exception as error:
            # Broad on purpose: the command error handler cannot take "正在下載影片..." down, so
            # anything escaping here would leave it up forever.
            logfire.warn(
                "Video download failed",
                url=url,
                quality=quality,
                error_type=type(error).__name__,
                _exc_info=error,
            )
            await self._edit_quietly(interaction=interaction, message=_DOWNLOAD_FAILED)

    async def _deliver_download(
        self,
        interaction: Interaction[commands.Bot],
        url: str,
        quality: VideoQuality,
        result: DownloadResult,
        upload_limit: int,
    ) -> None:
        """Attaches, hosts, or refuses a finished yt-dlp download."""
        # Measure sizes before planning: external hosting unlinks the source files on disk.
        total_mb = sum(path.stat().st_size for path in result.filenames) / 1024 / 1024
        items = [MediaItem(source=path, filename=path.name) for path in result.filenames]
        plan = await self.media_delivery.plan(
            items=items,
            upload_limit=upload_limit,
            envelope_margin=MEDIA_ENVELOPE_MARGIN if len(items) > 1 else 0,
        )

        if not plan.native and not plan.hosted_urls:
            await self._refuse_oversize(
                interaction=interaction, file_size_mb=total_mb, upload_limit=upload_limit
            )
            return

        if len(result.filenames) == 1 and not result.omitted_items:
            if plan.native:
                await self._deliver(
                    interaction=interaction,
                    quality=quality,
                    file_size_mb=total_mb,
                    item=plan.native[0],
                    url=url,
                )
                return
            await self._deliver_url(
                interaction=interaction,
                quality=quality,
                file_size_mb=total_mb,
                public_url=plan.hosted_urls[0],
            )
            return

        notices: list[str] = []
        omitted_count = result.omitted_items + len(plan.clamped_items)
        if omitted_count:
            notices.append(
                f"-# 已省略 {omitted_count} 個檔案 (Discord 單則訊息最多 "
                f"{DISCORD_ATTACHMENT_LIMIT} 個附件)"
            )
        if plan.dropped_items:
            logfire.warn(
                "Video download dropped some media",
                url=url,
                dropped_count=len(plan.dropped_items),
                native_count=len(plan.native),
                hosted_count=len(plan.hosted_urls),
                hosting_available=self.media_delivery.media_hosting.config.available,
            )
            notices.append(f"-# 有 {len(plan.dropped_items)} 個檔案傳送失敗")
        container = build_delivery_container(
            title="🎬 影片下載完成",
            quality=quality,
            file_size_mb=total_mb,
            source_url=url,
            native=plan.native,
            hosted_urls=plan.hosted_urls,
            notices=notices,
        )
        await self._edit_delivery(interaction=interaction, container=container, native=plan.native)

    async def _download_douyin(
        self,
        interaction: Interaction[commands.Bot],
        url: str,
        quality: VideoQuality,
        upload_limit: int,
    ) -> None:
        """Downloads a Douyin video or photo gallery and delivers it to `interaction`."""
        with scratch_directory(prefix="download-video-douyin-") as download_dir:
            downloader = DouyinDownloader(output_folder=download_dir)
            try:
                # Cap images at attachment limit and bound total time across per-file retries.
                async with asyncio.timeout(delay=VIDEO_DOWNLOAD_TIMEOUT_SECONDS):
                    result = await asyncio.to_thread(
                        downloader.download,
                        url=url,
                        quality=quality,
                        max_images=DISCORD_ATTACHMENT_LIMIT,
                    )
            except Exception as error:
                # Deliberately catches everything, not just DouyinError: this runs outside the
                # command's own try block and the command error handler cannot take
                # "正在下載影片..." down, so anything escaping here would leave it up forever.
                logfire.warn(
                    "Douyin download failed",
                    url=url,
                    quality=quality,
                    error_type=type(error).__name__,
                    _exc_info=error,
                )
                await self._edit_quietly(
                    interaction=interaction, message=douyin_failure_message(error=error)
                )
                return

            try:
                await self._deliver_douyin(
                    interaction=interaction,
                    result=result,
                    url=url,
                    quality=quality,
                    upload_limit=upload_limit,
                )
            except Exception as error:
                # Broad on purpose, for the same reason as the download step above: an escape
                # leaves the placeholder up.
                logfire.warn(
                    "Douyin delivery failed",
                    url=url,
                    error_type=type(error).__name__,
                    _exc_info=error,
                )
                await self._edit_quietly(interaction=interaction, message=_DOWNLOAD_FAILED)

    async def _deliver_douyin(
        self,
        interaction: Interaction[commands.Bot],
        result: DouyinDownload,
        url: str,
        quality: VideoQuality,
        upload_limit: int,
    ) -> None:
        """Attaches, hosts, or refuses a finished Douyin download."""
        delivery = await plan_douyin_delivery(
            planner=self.media_delivery, result=result, upload_limit=upload_limit
        )
        plan = delivery.plan
        if not plan.native and not plan.hosted_urls:
            await self._refuse_oversize(
                interaction=interaction, file_size_mb=delivery.total_mb, upload_limit=upload_limit
            )
            return

        if not plan.native and len(result.filenames) == 1:
            await self._deliver_url(
                interaction=interaction,
                quality=quality,
                file_size_mb=delivery.total_mb,
                public_url=plan.hosted_urls[0],
            )
            return

        extra_lines = douyin_delivery_lines(
            result=result,
            plan=plan,
            hosting_available=self.media_delivery.media_hosting.config.available,
            url=url,
            dropped_event="Douyin download dropped some media",
        )
        hosted_set = set(plan.hosted_urls)
        notices = [line for line in extra_lines if line not in hosted_set]
        title = "🖼️ 媒體下載完成" if result.is_photo else "🎬 影片下載完成"
        container = build_delivery_container(
            title=title,
            quality=quality,
            file_size_mb=delivery.total_mb,
            source_url=url,
            native=plan.native,
            hosted_urls=plan.hosted_urls,
            notices=notices,
        )
        await self._edit_delivery(interaction=interaction, container=container, native=plan.native)

    async def _edit_delivery(
        self, interaction: Interaction[commands.Bot], container: Container, native: list[MediaItem]
    ) -> None:
        """Edits the deferred placeholder with `container` and optional native attachments."""
        # Omit `files` when an all-hosted batch has no native attachments.
        if native:
            await interaction.edit_original_message(
                components=[container],
                files=[item.to_file() for item in native],
                allowed_mentions=AllowedMentions.none(),
            )
            return
        await interaction.edit_original_message(
            components=[container], allowed_mentions=AllowedMentions.none()
        )

    async def _edit_quietly(self, interaction: Interaction[commands.Bot], message: str) -> None:
        """Edits the deferred message with an error container best-effort without raising."""
        try:
            await interaction.edit_original_message(
                components=[_build_error_container(message=message)]
            )
        except Exception as error:
            logfire.warn(
                "Could not report the failure to the user",
                interaction_id=interaction.id,
                error_type=type(error).__name__,
                _exc_info=error,
            )

    async def _refuse_oversize(
        self, interaction: Interaction[commands.Bot], file_size_mb: float, upload_limit: int
    ) -> None:
        """Tells the user a file too big to attach could not be hosted either."""
        await self._edit_quietly(
            interaction=interaction,
            message=(
                f"### ⚠️ 下載失敗\n檔案大小 {file_size_mb:.1f}MB，"
                f"超過上傳上限 {upload_limit / 1024 / 1024:.0f}MB"
            ),
        )

    async def _deliver(
        self,
        interaction: Interaction[commands.Bot],
        quality: VideoQuality,
        file_size_mb: float,
        item: MediaItem,
        url: str,
    ) -> None:
        """Edits the deferred placeholder into the final downloaded single-file V2 card."""
        container = build_delivery_container(
            title="🎬 影片下載完成",
            quality=quality,
            file_size_mb=file_size_mb,
            source_url=url,
            native=[item],
            hosted_urls=[],
            notices=[],
        )
        await interaction.edit_original_message(
            components=[container], file=item.to_file(), allowed_mentions=AllowedMentions.none()
        )

    async def _deliver_url(
        self,
        interaction: Interaction[commands.Bot],
        quality: VideoQuality,
        file_size_mb: float,
        public_url: str,
    ) -> None:
        """Edits the placeholder into a hosted-URL V2 container with a direct link button."""
        container = build_hosted_url_container(
            quality=quality, file_size_mb=file_size_mb, public_url=public_url
        )
        await interaction.edit_original_message(
            components=[container], allowed_mentions=AllowedMentions.none()
        )


def setup(bot: commands.Bot) -> None:
    """Adds `VideoCogs` to the bot.

    Args:
        bot (commands.Bot): The Discord bot instance.
    """
    bot.add_cog(VideoCogs(bot), override=True)
