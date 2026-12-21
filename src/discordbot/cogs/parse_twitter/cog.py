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
from discordbot.utils.discord_embeds import DISCORD_V2_BYTE_LIMIT, utf16_length, clip_to_v2_limits
from discordbot.utils.media_delivery import MediaItem
from discordbot.utils.discord_components import v2_tree_utf8_bytes
from discordbot.services.platforms.twitter import (
    TWITTER_POST_LINK,
    TwitterOutput,
    TwitterDownloader,
    TwitterConversation,
)

# Per-context-card text and byte reserves, keeping room for the target post.
_CONTEXT_RESERVE = 600
_CONTEXT_RESERVE_CAP = DISCORD_V2_TEXT_LIMIT - 1600
_MIN_ANCESTOR_BUDGET = 260
_REMAINDER_RESERVE = 64
_CONTEXT_BYTE_RESERVE = 1_500
_CONTEXT_BYTE_RESERVE_CAP = DISCORD_V2_BYTE_LIMIT - 4_000
_MIN_ANCESTOR_BYTE_BUDGET = 600
_REMAINDER_BYTE_RESERVE = 128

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
        self,
        post: TwitterOutput,
        is_parent: bool,
        budget: int,
        byte_budget: int,
        allow_media: bool,
    ) -> list[Component]:
        """Builds concise V2 components for one ancestor post in the thread."""
        author = self._author_label(post=post)
        prefix = _PARENT_PREFIX if is_parent else _THREAD_PREFIX
        head_parts = [f"-# {prefix} **{author}**" if author else f"-# {prefix}"]
        if post.url and is_valid_http_url(url=post.url):
            head_parts.append(f"[原文]({post.url})")
        header = " · ".join(head_parts)

        hint = VIDEO_HINT.format(url=self._video_link(post=post)) if post.video_urls else ""
        media_blocks: list[Component] = []
        if allow_media:
            image = next((url for url in (*post.image_urls, *post.video_poster_urls) if url), "")
            if image:
                media_blocks.extend(build_media_galleries(media_urls=[image]))
        skeleton_text = "\n".join(part for part in (header, hint.strip()) if part)
        skeleton: list[Component] = [
            TextDisplay(content=skeleton_text),
            *media_blocks,
            Separator(divider=True, spacing=SeparatorSpacingSize.small),
        ]
        body_byte_budget = max(byte_budget - v2_tree_utf8_bytes(components=skeleton) - 2, 0)
        overhead = utf16_length(value=header) + utf16_length(value=hint) + 1
        body = clip_to_v2_limits(
            text=post.text,
            max_utf16=max(budget - overhead, 0),
            max_bytes=body_byte_budget,
            notice=TRUNCATION_NOTICE,
        )
        text = "\n".join(part for part in (header, f"{body}{hint}".strip()) if part)
        return [
            TextDisplay(content=text),
            *media_blocks,
            Separator(divider=True, spacing=SeparatorSpacingSize.small),
        ]

    def _quoted_container(
        self, post: TwitterOutput, budget: int, byte_budget: int, allow_media: bool
    ) -> Component | None:
        """Builds a borderless `Container(accent_color=None)` for the quoted tweet within budgets."""
        author = self._author_label(post=post)
        head_parts = [f"💬 **{author}**" if author else _QUOTED_HEADER]
        if post.url and is_valid_http_url(url=post.url):
            head_parts.append(f"[原文]({post.url})")
        header = " · ".join(head_parts)
        header_len = utf16_length(value=header)
        media_urls = post.image_urls[:POST_CARD_MAX_IMAGES] if allow_media else []
        skeleton = build_nested_container(header=header, body="", media_urls=media_urls)
        skeleton_bytes = v2_tree_utf8_bytes(components=[skeleton])
        if header_len > budget or skeleton_bytes > byte_budget:
            return None

        body = clip_to_v2_limits(
            text=post.text,
            max_utf16=max(budget - header_len - 1, 0),
            max_bytes=max(byte_budget - skeleton_bytes - 2, 0),
            notice=TRUNCATION_NOTICE,
        )
        return build_nested_container(header=header, body=body, media_urls=media_urls)

    def _fit_ancestors(
        self,
        ancestors: list[TwitterOutput],
        component_room: int,
        text_budget: int,
        byte_budget: int,
    ) -> tuple[list[Component], int]:
        """Builds the nearest contiguous ancestors fitting within component, UTF-16, and byte budgets."""
        if not ancestors or component_room < 2 or text_budget <= 0 or byte_budget <= 0:
            return [], len(ancestors)

        # Cap candidate count by component slots first so per-ancestor text sharing is realistic.
        candidates: list[tuple[TwitterOutput, bool]] = []
        remaining_comps = component_room
        for ancestor in reversed(ancestors):
            has_media = bool(
                next(
                    (url for url in (*ancestor.image_urls, *ancestor.video_poster_urls) if url), ""
                )
            )
            needed = 3 if has_media else 2
            if needed <= remaining_comps:
                candidates.append((ancestor, has_media))
                remaining_comps -= needed
            elif remaining_comps >= 2:
                candidates.append((ancestor, False))
                remaining_comps -= 2
            else:
                break

        per_slot = max(text_budget // max(len(candidates), 1), _MIN_ANCESTOR_BUDGET)
        per_slot_bytes = max(byte_budget // max(len(candidates), 1), _MIN_ANCESTOR_BYTE_BUDGET)
        remaining_text = text_budget
        remaining_bytes = byte_budget
        built: list[list[Component]] = []
        for idx, (ancestor, allow_media) in enumerate(candidates):
            blocks = self._ancestor_blocks(
                post=ancestor,
                is_parent=idx == 0,
                budget=min(remaining_text, per_slot),
                byte_budget=min(remaining_bytes, per_slot_bytes),
                allow_media=allow_media,
            )
            block_text = v2_text_length(components=blocks)
            block_bytes = v2_tree_utf8_bytes(components=blocks)
            if block_text > remaining_text or block_bytes > remaining_bytes:
                break
            built.append(blocks)
            remaining_text -= block_text
            remaining_bytes -= block_bytes

        built.reverse()
        return [block for group in built for block in group], len(ancestors) - len(built)

    def _build_bottom(
        self, post: TwitterOutput, shown_images: int, missing_videos: int, omitted_posts: int
    ) -> Component:
        """Builds the unified 3B bottom bar with counters and remainder notes."""
        footer_parts = [
            part
            for part in (
                self._footer_text(post=post, shown_images=shown_images),
                omitted_videos_note(count=missing_videos - 1) if missing_videos > 1 else "",
                omitted_posts_note(count=omitted_posts) if omitted_posts else "",
            )
            if part
        ]
        return build_bottom_bar(
            stats=" · ".join(footer_parts),
            open_label=self.OPEN_LABEL,
            post_url=post.url,
            fallback_label=self.FALLBACK_FOOTER,
        )

    def _target_media_and_notices(
        self,
        post: TwitterOutput,
        native_media: Sequence[MediaItem],
        hosted_urls: Sequence[str],
        notices: Sequence[str],
        first_missing: int | None,
    ) -> tuple[Sequence[Component], Sequence[Component], TextDisplay | None, int]:
        """Builds target `MediaGallery` blocks, video Link Button rows, and optional notice block."""
        video_urls = [
            *hosted_urls,
            *(
                [self._video_link(post=post, index=first_missing)]
                if first_missing is not None
                else []
            ),
        ]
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
        galleries = build_media_galleries(
            media_urls=[*images, *(f"attachment://{item.filename}" for item in native_media)]
        )
        all_notices = [*notices, *overflow_video_lines]
        notice_component = TextDisplay(content="\n".join(all_notices)) if all_notices else None
        return galleries, video_rows, notice_component, len(shown)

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
        target_galleries, video_rows, notice_component, shown_count = (
            self._target_media_and_notices(
                post=post,
                native_media=native_media,
                hosted_urls=hosted_urls,
                notices=notices,
                first_missing=missing_videos[0] if missing_videos else None,
            )
        )

        quoted = post.quoted
        quoted_has_media = bool(quoted and quoted.image_urls)
        quoted_slots = (3 if quoted_has_media else 2) if quoted is not None else 0
        base_components = (
            (3 if post.author_icon_url and is_valid_http_url(url=post.author_icon_url) else 1)
            + len(target_galleries)
            + (1 if notice_component is not None else 0)
            + (3 if post.url else 1)
            + v2_component_count(components=video_rows)
        )
        if base_components + quoted_slots > DISCORD_V2_COMPONENT_LIMIT and quoted_has_media:
            quoted_has_media, quoted_slots = False, 2

        ancestors = conversation.chain[:-1]
        remainder_reserve = _REMAINDER_RESERVE if ancestors else 0
        remainder_byte_reserve = _REMAINDER_BYTE_RESERVE if ancestors else 0
        bottom_bar = self._build_bottom(
            post=post,
            shown_images=shown_count,
            missing_videos=len(missing_videos),
            omitted_posts=0,
        )
        notice_blocks: list[Component] = [notice_component] if notice_component is not None else []
        tail: list[Component] = [*notice_blocks, bottom_bar, *video_rows]
        header = format_post_header(
            platform_emoji=LINK_SOURCE_EMOJIS[self.SOURCE],
            author=self._author_label(post=post),
            taken_at=post.taken_at,
        )
        truncated = _TRUNCATED_NOTICE if post.is_truncated else ""
        tail_text_len = v2_text_length(components=tail)
        remaining = max(
            DISCORD_V2_TEXT_LIMIT
            - utf16_length(value=header)
            - utf16_length(value=truncated)
            - tail_text_len
            - remainder_reserve,
            0,
        )
        target_skeleton: list[Component] = [
            build_post_top_block(
                header=header, body=truncated, author_icon_url=post.author_icon_url
            ),
            *target_galleries,
            *tail,
        ]
        remaining_bytes = max(
            DISCORD_V2_BYTE_LIMIT
            - v2_tree_utf8_bytes(components=target_skeleton)
            - remainder_byte_reserve,
            0,
        )
        context_count = len(ancestors) + (1 if quoted is not None else 0)
        reserve = min(_CONTEXT_RESERVE * context_count, _CONTEXT_RESERVE_CAP)
        byte_reserve = min(_CONTEXT_BYTE_RESERVE * context_count, _CONTEXT_BYTE_RESERVE_CAP)
        top_block = build_post_top_block(
            header=header,
            body=(
                clip_to_v2_limits(
                    text=post.text,
                    max_utf16=max(remaining - reserve - 1, 0),
                    max_bytes=max(remaining_bytes - byte_reserve - 2, 0),
                    notice=TRUNCATION_NOTICE,
                )
                + truncated
            ),
            author_icon_url=post.author_icon_url,
        )

        target_text_used = v2_text_length(components=[top_block])
        non_context_text = target_text_used + tail_text_len
        context_budget = max(DISCORD_V2_TEXT_LIMIT - non_context_text - remainder_reserve, 0)
        context_byte_budget = max(
            DISCORD_V2_BYTE_LIMIT
            - v2_tree_utf8_bytes(components=[top_block, *target_galleries, *tail])
            - remainder_byte_reserve,
            0,
        )
        quoted_reserve = min(_CONTEXT_RESERVE, context_budget // 2) if quoted is not None else 0
        quoted_byte_reserve = (
            min(_CONTEXT_BYTE_RESERVE, context_byte_budget // 2) if quoted is not None else 0
        )
        components, omitted = self._fit_ancestors(
            ancestors=ancestors,
            component_room=max(DISCORD_V2_COMPONENT_LIMIT - base_components - quoted_slots, 0),
            text_budget=max(context_budget - quoted_reserve, 0),
            byte_budget=max(context_byte_budget - quoted_byte_reserve, 0),
        )
        components.extend((top_block, *target_galleries))

        if quoted is not None:
            # Give the quoted post whatever UTF-16 and byte budgets the ancestors left unused.
            spent_so_far = (
                non_context_text
                + (remainder_reserve if omitted else 0)
                + v2_text_length(components=components)
                - target_text_used
            )
            quoted_byte_budget = max(
                DISCORD_V2_BYTE_LIMIT
                - v2_tree_utf8_bytes(components=[*components, *tail])
                - (remainder_byte_reserve if omitted else 0),
                0,
            )
            quoted_block = self._quoted_container(
                post=quoted,
                budget=max(DISCORD_V2_TEXT_LIMIT - spent_so_far, 0),
                byte_budget=quoted_byte_budget,
                allow_media=quoted_has_media,
            )
            if quoted_block is not None:
                components.append(quoted_block)
        components.extend(notice_blocks)
        if omitted > 0:
            updated_bottom = self._build_bottom(
                post=post,
                shown_images=shown_count,
                missing_videos=len(missing_videos),
                omitted_posts=omitted,
            )
            candidate_components = [*components, updated_bottom, *video_rows]
            if (
                v2_text_length(components=candidate_components) <= DISCORD_V2_TEXT_LIMIT
                and v2_tree_utf8_bytes(components=candidate_components) <= DISCORD_V2_BYTE_LIMIT
            ):
                bottom_bar = updated_bottom
        components.extend((bottom_bar, *video_rows))
        return components


def setup(bot: commands.Bot) -> None:
    """Adds the TwitterCogs to the bot.

    Args:
        bot (commands.Bot): The Discord bot instance.
    """
    bot.add_cog(TwitterCogs(bot), override=True)
