"""Expands public Xiaohongshu / RedNote URLs into Discord Components V2 cards via `ConversationExpansionCog`."""

from nextcord.ext import commands

from discordbot.typings.timeouts import XIAOHONGSHU_EXPAND_TIMEOUT_SECONDS
from discordbot.utils.expansion_cog import ConversationExpansionCog
from discordbot.services.platforms.xiaohongshu import (
    XIAOHONGSHU_POST_LINK,
    XiaohongshuOutput,
    XiaohongshuDownloader,
    XiaohongshuConversation,
    strip_url_query,
)


class XiaohongshuCogs(ConversationExpansionCog[XiaohongshuOutput, XiaohongshuConversation]):
    """Expands Xiaohongshu / RedNote links into Discord Components V2 cards."""

    SOURCE = "xiaohongshu"
    PLATFORM = "Xiaohongshu"
    POST_LINK = XIAOHONGSHU_POST_LINK
    PLACEHOLDER_TEXT = "-# 正在讀取小紅書筆記⋯"
    READ_TIMEOUT_SECONDS = XIAOHONGSHU_EXPAND_TIMEOUT_SECONDS
    OPEN_LABEL = "在小紅書開啟 ↗"
    FALLBACK_FOOTER = "小紅書"
    DOWNLOAD_VIDEOS = True
    downloader_factory = XiaohongshuDownloader

    def _log_url(self, url: str) -> str:
        """Strips query and fragment components so `xsec_token` and sharer params stay out of logs."""
        return strip_url_query(url=url)

    def _video_link(self, post: XiaohongshuOutput, index: int = 0) -> str:
        """Returns `post.url` instead of `video_urls`; CDN video URLs can expire."""
        del index
        return post.url

    def _footer_text(self, post: XiaohongshuOutput, shown_images: int) -> str:
        """Returns the footer line with positive engagement counts and omitted-media notes."""
        parts: list[str] = []
        if post.like_count > 0:
            parts.append(f"❤️ {post.like_count:,}")
        if post.collected_count > 0:
            parts.append(f"⭐ {post.collected_count:,}")
        if post.comment_count > 0:
            parts.append(f"💬 {post.comment_count:,}")
        parts.extend(self._omitted_media_notes(post=post, shown_images=shown_images))
        return " · ".join(parts)


def setup(bot: commands.Bot) -> None:
    """Adds the XiaohongshuCogs to the bot.

    Args:
        bot (commands.Bot): The Discord bot instance.
    """
    bot.add_cog(XiaohongshuCogs(bot), override=True)
