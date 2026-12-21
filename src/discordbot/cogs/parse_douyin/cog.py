"""Expands Douyin post URLs into Discord Components V2 cards and media attachments.

Lifecycle and reactions live in `utils/expansion_cog.py`; this cog provides Douyin reading
(throttled by `services/platforms/douyin.py`) and card/media delivery.
"""

import asyncio
import contextlib
from collections.abc import Sequence

import logfire
from nextcord import Message
from pydantic import Field, BaseModel
from nextcord.ext import commands
from nextcord.components import Component, TextDisplay

from discordbot.typings.emojis import LINK_SOURCE_EMOJIS
from discordbot.typings.timeouts import DOUYIN_EXPAND_TIMEOUT_SECONDS
from discordbot.utils.scratch_dir import scratch_directory
from discordbot.utils.expansion_cog import (
    TRUNCATION_NOTICE,
    DISCORD_V2_TEXT_LIMIT,
    ExpansionCog,
    ExpansionDelivery,
    v2_text_length,
    build_bottom_bar,
    format_post_header,
    build_post_top_block,
    build_media_galleries,
    build_link_button_rows,
)
from discordbot.utils.discord_embeds import (
    DISCORD_V2_BYTE_LIMIT,
    DISCORD_ATTACHMENT_LIMIT,
    utf16_length,
    clip_to_v2_limits,
    target_allows_file_uploads,
)
from discordbot.utils.media_delivery import (
    MediaItem,
    upload_limit_for,
    build_media_delivery_planner,
)
from discordbot.utils.douyin_delivery import plan_douyin_delivery, douyin_delivery_lines
from discordbot.utils.discord_components import v2_tree_utf8_bytes
from discordbot.services.platforms.douyin import (
    DOUYIN_POST_LINK,
    DouyinDownload,
    DouyinMetadata,
    DouyinDownloader,
    douyin_url_locks,
    douyin_fetch_semaphore,
)

_OPEN_LABEL = "在抖音開啟 ↗"
_FALLBACK_FOOTER = "抖音"


class DouyinPost(BaseModel):
    """A parsed Douyin post together with the files downloaded for it."""

    metadata: DouyinMetadata = Field(
        ..., description="The post's caption and author, for the card."
    )
    download: DouyinDownload = Field(
        ...,
        description=(
            "The downloaded clip or gallery, in a scratch directory removed once the expansion "
            "is on screen."
        ),
    )


class DouyinCogs(ExpansionCog[DouyinPost]):
    """Expands Douyin links into Discord attachments.

    Attributes:
        media_delivery: Planner deciding which files attach and which are hosted as a URL.
        downloader_factory: Per-invocation downloader constructor, one per scratch directory.
    """

    SOURCE = "douyin"
    PLATFORM = "Douyin"
    POST_LINK = DOUYIN_POST_LINK
    PLACEHOLDER_TEXT = "-# 正在讀取抖音貼文⋯"

    def __init__(self, bot: commands.Bot):
        """Initializes the DouyinCogs instance.

        Args:
            bot (commands.Bot): The Discord bot instance.
        """
        super().__init__(bot=bot)
        self.media_delivery = build_media_delivery_planner()
        self.downloader_factory = DouyinDownloader

    async def read(
        self, message: Message, url: str, stack: contextlib.AsyncExitStack
    ) -> DouyinPost:
        """Returns the parsed post and its media downloaded into a scratch directory on `stack`.

        The per-URL lock and fetch semaphore (`services/platforms/douyin.py`) cover only the
        Douyin-facing requests, never the Discord upload that follows.

        Args:
            message (Message): Unused; required by the `ExpansionCog` hook signature.
            url (str): The post URL to read.
            stack (contextlib.AsyncExitStack): Holds the scratch directory until delivery finishes.
        """
        del message
        download_dir = stack.enter_context(scratch_directory(prefix="parse-douyin-"))
        downloader = self.downloader_factory(output_folder=download_dir)
        async with (
            douyin_url_locks.hold(key=url),
            douyin_fetch_semaphore.get(),
            asyncio.timeout(delay=DOUYIN_EXPAND_TIMEOUT_SECONDS),
        ):
            metadata = await asyncio.to_thread(downloader.parse_metadata, url=url)
            download = await asyncio.to_thread(
                downloader.download, url=url, post=metadata, max_images=DISCORD_ATTACHMENT_LIMIT
            )
        return DouyinPost(metadata=metadata, download=download)

    async def build_delivery(
        self, message: Message, url: str, parsed: DouyinPost
    ) -> ExpansionDelivery | None:
        """Returns the expansion card and media files, or `None` when no media can be delivered.

        Args:
            message (Message): The message carrying the link.
            url (str): The post URL that was read.
            parsed (DouyinPost): The post metadata and downloaded media.
        """
        upload_limit = (
            upload_limit_for(guild=message.guild)
            if target_allows_file_uploads(target=message)
            else 0
        )
        delivery = await plan_douyin_delivery(
            planner=self.media_delivery, result=parsed.download, upload_limit=upload_limit
        )
        plan = delivery.plan
        if not plan.native and not plan.hosted_urls:
            # Log `total_mb` here; the channel receives only the refusal reaction.
            logfire.warn(
                "Douyin media could not be attached or hosted; refusing the post",
                url=url,
                message_id=message.id,
                total_mb=delivery.total_mb,
            )
            return None

        lines = douyin_delivery_lines(
            result=parsed.download,
            plan=plan,
            hosting_available=self.media_delivery.media_hosting.config.available,
            url=url,
            dropped_event="Douyin expansion dropped some media",
        )
        hosted_set = set(plan.hosted_urls)
        notices = [line for line in lines if line not in hosted_set]
        components = self._build_components(
            post=parsed.metadata,
            download=parsed.download,
            url=url,
            total_mb=delivery.total_mb,
            native=plan.native,
            hosted_urls=plan.hosted_urls,
            notices=notices,
        )
        return ExpansionDelivery(components=components, media=plan.native)

    @classmethod
    def _build_components(  # noqa: PLR0913 -- post metadata, media plan, hosted links, and notices
        cls,
        post: DouyinMetadata,
        download: DouyinDownload,
        url: str,
        total_mb: float,
        native: Sequence[MediaItem],
        hosted_urls: Sequence[str],
        notices: Sequence[str],
    ) -> list[Component]:
        """Builds the 3B frameless Components V2 card for a Douyin clip or photo gallery."""
        if download.is_photo:
            count = len(download.filenames)
            stats = (
                f"圖文 · {count} 張 · {total_mb:.1f} MB" if total_mb > 0 else f"圖文 · {count} 張"
            )
        else:
            stats = f"影片 · {total_mb:.1f} MB" if total_mb > 0 else _FALLBACK_FOOTER

        bottom_bar = build_bottom_bar(
            stats=stats, open_label=_OPEN_LABEL, post_url=url, fallback_label=_FALLBACK_FOOTER
        )
        single_label = "↗ 開啟外部檔案" if download.is_photo else "🎬 觀看影片 ↗"
        numbered_prefix = "↗ 開啟外部檔案" if download.is_photo else "🎬 觀看影片"
        hosted_rows, overflow_lines = build_link_button_rows(
            urls=hosted_urls, single_label=single_label, numbered_prefix=numbered_prefix
        )
        all_notices = [*notices, *overflow_lines]
        notice_component = TextDisplay(content="\n".join(all_notices)) if all_notices else None

        header = format_post_header(
            platform_emoji=LINK_SOURCE_EMOJIS[cls.SOURCE], author=post.author_name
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
        caption = clip_to_v2_limits(
            text=post.title,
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
    """Adds the DouyinCogs to the bot.

    Args:
        bot (commands.Bot): The Discord bot instance.
    """
    bot.add_cog(DouyinCogs(bot), override=True)
