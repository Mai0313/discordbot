"""Expands Twitter (x.com) post URLs into Discord Components V2 cards via `ConversationExpansionCog`.

Renders the ancestor chain, frameless target post with top-right author avatar (stills and
downloaded videos in `MediaGallery`, falling back to video poster and link button on failure),
and borderless quoted-post `Container`; skips replies (left to `gen_reply`) and flags truncated
note tweets when FxTwitter is unavailable.
"""

from functools import partial
from collections.abc import Sequence

from nextcord.ext import commands
from nextcord.components import Component, Separator, TextDisplay, SeparatorSpacingSize

from discordbot.typings.emojis import LINK_SOURCE_EMOJIS
from discordbot.typings.timeouts import TWITTER_EXPAND_TIMEOUT_SECONDS
from discordbot.utils.expansion_cog import (
    VIDEO_HINT,
    TRUNCATION_NOTICE,
    POST_CARD_MAX_IMAGES,
    DISCORD_V2_TEXT_LIMIT,
    DISCORD_V2_COMPONENT_LIMIT,
    ConversationExpansionCog,
    v2_text_length,
    build_bottom_bar,
    is_valid_http_url,
    format_post_header,
    omitted_posts_note,
    v2_component_count,
    omitted_videos_note,
    build_post_top_block,
    build_media_galleries,
    build_link_button_rows,
    build_nested_container,
)
from discordbot.utils.discord_embeds import utf16_length, clip_to_utf16_limit
from discordbot.utils.media_delivery import MediaItem
from discordbot.services.platforms.twitter import (
    TWITTER_POST_LINK,
    TwitterOutput,
    TwitterDownloader,
    TwitterConversation,
)

# Per-context-card text reserve, capped so the target post keeps at least 1,200 UTF-16 units.
_CONTEXT_RESERVE = 600
_CONTEXT_RESERVE_CAP = DISCORD_V2_TEXT_LIMIT - 1600

# Appended when `is_truncated` is set because syndication cuts bodies with no ellipsis.
_TRUNCATED_NOTICE = "\n\n-# ⋯這則貼文較長，Twitter 只提供開頭"
_PARENT_PREFIX = "↩️ 回覆"
_THREAD_PREFIX = "🧵"
_QUOTED_HEADER = "💬 **引用的貼文**"


class TwitterCogs(ConversationExpansionCog[TwitterOutput, TwitterConversation]):
    """Expands Twitter links into Discord Components V2 cards."""

    SOURCE = "twitter"
    PLATFORM = "Twitter"
    POST_LINK = TWITTER_POST_LINK
    PLACEHOLDER_TEXT = "-# 正在讀取 Twitter 貼文⋯"
    READ_TIMEOUT_SECONDS = TWITTER_EXPAND_TIMEOUT_SECONDS
    OPEN_LABEL = "在 X 開啟 ↗"
    FALLBACK_FOOTER = "Twitter / X"
    DOWNLOAD_VIDEOS = True
    # Skipping the replies spares a short first post that quotes nothing the FxTwitter request.
    # `staticmethod` because a `partial` on a class turns into a method from Python 3.14 on.
    downloader_factory = staticmethod(partial(TwitterDownloader, read_replies=False))

    def _author_label(self, post: TwitterOutput) -> str:
        """Returns the handle, which is the only name a post carries here."""
        return f"@{post.author_name}" if post.author_name else ""

    def _footer_text(self, post: TwitterOutput, shown_images: int) -> str:
        """Returns the counters and omitted-media notes."""
        parts = [f"♥ {post.like_count:,}", f"💬 {post.comment_count:,}"]
        parts.extend(self._omitted_media_notes(post=post, shown_images=shown_images))
        return " · ".join(parts)

    def _ancestor_blocks(
        self, post: TwitterOutput, is_parent: bool, budget: int, allow_media: bool
    ) -> list[Component]:
        """Builds concise V2 components for one ancestor post in the thread."""
        author = self._author_label(post=post)
        prefix = _PARENT_PREFIX if is_parent else _THREAD_PREFIX
        head_parts = [f"-# {prefix} **{author}**" if author else f"-# {prefix}"]
        if post.url and is_valid_http_url(url=post.url):
            head_parts.append(f"[原文]({post.url})")
        header = " · ".join(head_parts)

        hint = VIDEO_HINT.format(url=self._video_link(post=post)) if post.video_urls else ""
        overhead = utf16_length(value=header) + utf16_length(value=hint) + 1
        body = clip_to_utf16_limit(
            text=post.text, limit=max(budget - overhead, 0), notice=TRUNCATION_NOTICE
        )
        text = "\n".join(part for part in (header, f"{body}{hint}".strip()) if part)
        blocks: list[Component] = [TextDisplay(content=text)]
        if allow_media:
            image = next((url for url in (*post.image_urls, *post.video_poster_urls) if url), "")
            if image:
                blocks.extend(build_media_galleries(media_urls=[image]))
        blocks.append(Separator(divider=True, spacing=SeparatorSpacingSize.small))
        return blocks

    def _quoted_container(self, post: TwitterOutput, budget: int, allow_media: bool) -> Component:
        """Builds a borderless `Container(accent_color=None)` for the quoted tweet."""
        author = self._author_label(post=post)
        head_parts = [f"💬 **{author}**" if author else _QUOTED_HEADER]
        if post.url and is_valid_http_url(url=post.url):
            head_parts.append(f"[原文]({post.url})")
        header = " · ".join(head_parts)

        body = clip_to_utf16_limit(
            text=post.text,
            limit=max(budget - utf16_length(value=header) - 1, 0),
            notice=TRUNCATION_NOTICE,
        )
        media_urls = post.image_urls[:POST_CARD_MAX_IMAGES] if allow_media else []
        return build_nested_container(header=header, body=body, media_urls=media_urls)

    @staticmethod
    def _select_ancestors(
        ancestors: list[TwitterOutput], component_room: int
    ) -> list[tuple[TwitterOutput, bool]]:
        """Selects the nearest contiguous ancestors fitting within `component_room` slots."""
        selected: list[tuple[TwitterOutput, bool]] = []
        remaining = component_room
        for ancestor in reversed(ancestors):
            has_media = bool(
                next(
                    (url for url in (*ancestor.image_urls, *ancestor.video_poster_urls) if url), ""
                )
            )
            needed = 3 if has_media else 2
            if needed <= remaining:
                selected.append((ancestor, has_media))
                remaining -= needed
            elif remaining >= 2:
                selected.append((ancestor, False))
                remaining -= 2
            else:
                break
        selected.reverse()
        return selected

    def _build_components(
        self,
        conversation: TwitterConversation,
        native_media: Sequence[MediaItem] = (),
        hosted_urls: Sequence[str] = (),
        notices: Sequence[str] = (),
        undelivered_video_indices: list[int] | None = None,
    ) -> list[Component]:
        """Builds the 3B frameless card with ancestor thread, target post, media, and quote."""
        post = conversation.target
        if post is None:
            return []

        missing_videos = (
            list(range(len(post.video_urls)))
            if undelivered_video_indices is None
            else undelivered_video_indices
        )
        first_missing = missing_videos[0] if missing_videos else None
        video_urls = [*hosted_urls]
        if first_missing is not None:
            video_urls.append(self._video_link(post=post, index=first_missing))
        video_rows, overflow_video_lines = build_link_button_rows(
            urls=video_urls, single_label="🎬 觀看影片 ↗", numbered_prefix="🎬 觀看影片"
        )

        shown = post.image_urls[:POST_CARD_MAX_IMAGES]
        # Fall back to the first undelivered clip's poster frame when there are no stills.
        poster = (
            post.video_poster_urls[first_missing]
            if first_missing is not None and first_missing < len(post.video_poster_urls)
            else ""
        )
        images = shown or ([poster] if poster else [])
        target_galleries = build_media_galleries(
            media_urls=[*images, *(f"attachment://{item.filename}" for item in native_media)]
        )
        all_notices = [*notices, *overflow_video_lines]
        notice_component = TextDisplay(content="\n".join(all_notices)) if all_notices else None

        # Reserve component slots for target, quote, notices, bottom bar, and video button rows.
        base_components = (
            (3 if post.author_icon_url and is_valid_http_url(url=post.author_icon_url) else 1)
            + len(target_galleries)
            + (1 if notice_component is not None else 0)
            + (3 if post.url else 1)
            + v2_component_count(components=video_rows)
        )
        quoted = post.quoted
        quoted_has_media = bool(quoted and quoted.image_urls)
        quoted_slots = (3 if quoted_has_media else 2) if quoted is not None else 0
        if base_components + quoted_slots > DISCORD_V2_COMPONENT_LIMIT and quoted_has_media:
            quoted_has_media = False
            quoted_slots = 2

        selected_ancestors = self._select_ancestors(
            ancestors=conversation.chain[:-1],
            component_room=max(DISCORD_V2_COMPONENT_LIMIT - base_components - quoted_slots, 0),
        )
        omitted = len(conversation.chain) - 1 - len(selected_ancestors)
        footer_parts = [
            part
            for part in (
                self._footer_text(post=post, shown_images=len(shown)),
                omitted_videos_note(count=len(missing_videos) - 1)
                if len(missing_videos) > 1
                else "",
                omitted_posts_note(count=omitted) if omitted else "",
            )
            if part
        ]
        bottom_bar = build_bottom_bar(
            stats=" · ".join(footer_parts),
            open_label=self.OPEN_LABEL,
            post_url=post.url,
            fallback_label=self.FALLBACK_FOOTER,
        )

        header = format_post_header(
            platform_emoji=LINK_SOURCE_EMOJIS[self.SOURCE],
            author=self._author_label(post=post),
            taken_at=post.taken_at,
        )
        truncated = _TRUNCATED_NOTICE if post.is_truncated else ""
        notice_len = v2_text_length(components=[notice_component]) if notice_component else 0
        bottom_len = v2_text_length(components=[bottom_bar])
        remaining = max(
            DISCORD_V2_TEXT_LIMIT
            - utf16_length(value=header)
            - utf16_length(value=truncated)
            - bottom_len
            - notice_len,
            0,
        )
        context_count = len(selected_ancestors) + (1 if quoted is not None else 0)
        reserve = min(_CONTEXT_RESERVE * context_count, _CONTEXT_RESERVE_CAP)
        clipped_body = (
            clip_to_utf16_limit(
                text=post.text, limit=max(remaining - reserve - 1, 0), notice=TRUNCATION_NOTICE
            )
            + truncated
        )
        top_block = build_post_top_block(
            header=header, body=clipped_body, author_icon_url=post.author_icon_url
        )

        target_text_used = v2_text_length(components=[top_block])
        non_context_text = target_text_used + bottom_len + notice_len
        per_context_budget = max(DISCORD_V2_TEXT_LIMIT - non_context_text, 0) // max(
            context_count, 1
        )

        components: list[Component] = []
        for index, (ancestor, allow_media) in enumerate(selected_ancestors):
            components.extend(
                self._ancestor_blocks(
                    post=ancestor,
                    is_parent=index == len(selected_ancestors) - 1,
                    budget=per_context_budget,
                    allow_media=allow_media,
                )
            )
        components.extend((top_block, *target_galleries))
        if quoted is not None:
            # Give the quoted post whatever UTF-16 budget the ancestors left unused.
            spent_so_far = (
                non_context_text + v2_text_length(components=components) - target_text_used
            )
            components.append(
                self._quoted_container(
                    post=quoted,
                    budget=max(DISCORD_V2_TEXT_LIMIT - spent_so_far, 0),
                    allow_media=quoted_has_media,
                )
            )
        if notice_component is not None:
            components.append(notice_component)
        components.extend((bottom_bar, *video_rows))
        return components


def setup(bot: commands.Bot) -> None:
    """Adds the TwitterCogs to the bot.

    Args:
        bot (commands.Bot): The Discord bot instance.
    """
    bot.add_cog(TwitterCogs(bot), override=True)
