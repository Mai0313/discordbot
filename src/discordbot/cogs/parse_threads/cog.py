"""Expands Threads post URLs into Discord Components V2 cards and media."""

import asyncio
import contextlib
from collections.abc import Sequence

import logfire
from nextcord import Message
from nextcord.ext import commands
from nextcord.components import Component, Container, Separator, TextDisplay, SeparatorSpacingSize

from discordbot.typings.emojis import LINK_SOURCE_EMOJIS
from discordbot.typings.timeouts import THREADS_EXPAND_TIMEOUT_SECONDS
from discordbot.utils.scratch_dir import scratch_directory
from discordbot.utils.expansion_cog import (
    VIDEO_HINT,
    POST_CARD_MAX_IMAGES,
    DISCORD_V2_TEXT_LIMIT,
    DISCORD_V2_COMPONENT_LIMIT,
    ExpansionCog,
    ExpansionDelivery,
    v2_text_length,
    build_bottom_bar,
    is_valid_http_url,
    format_post_header,
    omitted_posts_note,
    v2_component_count,
    omitted_images_note,
    build_post_top_block,
    build_media_galleries,
    build_link_button_rows,
    build_nested_container,
)
from discordbot.utils.discord_embeds import (
    DISCORD_V2_BYTE_LIMIT,
    DISCORD_ATTACHMENT_LIMIT,
    target_allows_file_uploads,
)
from discordbot.utils.media_delivery import (
    MEDIA_ENVELOPE_MARGIN,
    MediaItem,
    upload_limit_for,
    build_media_delivery_planner,
)
from discordbot.utils.discord_components import v2_tree_utf8_bytes
from discordbot.services.platforms.threads import (
    THREADS_POST_LINK,
    ThreadsOutput,
    ThreadsDownloader,
    ThreadsConversation,
)

# Stands in for the quote block; tombstones lack username/shortcode and deletion-vs-privacy info.
_QUOTED_UNAVAILABLE_LINE = "-# 🔗 引用的貼文目前無法瀏覽(可能已刪除或改為私人)"
_OPEN_LABEL = "在 Threads 開啟 ↗"
_FALLBACK_FOOTER = "Threads"
_QUOTED_HEADER = "💬 **引用的貼文**"

# UTF-16 budget reserved for omitted-post footer notes appended after ancestor selection.
_REMAINDER_RESERVE = 64


def _remainder_notes(omitted_posts: int, omitted_images: int) -> list[str]:
    """Returns footer notes counting posts and target images that did not fit the V2 card."""
    notes = []
    if omitted_images > 0:
        notes.append(omitted_images_note(count=omitted_images))
    if omitted_posts > 0:
        notes.append(omitted_posts_note(count=omitted_posts))
    return notes


class ThreadsCogs(ExpansionCog[ThreadsConversation]):
    """Expands Threads links into Discord Components V2 cards and media attachments.

    Attributes:
        downloader_factory: Per-invocation downloader constructor, one per scratch directory.
        media_delivery: Planner deciding whether a downloaded video is attached, hosted or dropped.
    """

    SOURCE = "threads"
    PLATFORM = "Threads"
    POST_LINK = THREADS_POST_LINK
    PLACEHOLDER_TEXT = "-# 正在讀取 Threads 貼文⋯"

    def __init__(self, bot: commands.Bot):
        """Initializes the ThreadsCogs instance.

        Args:
            bot (commands.Bot): The Discord bot instance.
        """
        super().__init__(bot=bot)
        self.downloader_factory = ThreadsDownloader
        self.media_delivery = build_media_delivery_planner()

    async def read(
        self, message: Message, url: str, stack: contextlib.AsyncExitStack
    ) -> ThreadsConversation:
        """Returns the parsed conversation with the target's media downloaded into a scratch directory.

        Uses a per-invocation scratch directory on `stack`; removing it on timeout aborts a
        stalled `asyncio.to_thread` download on its next write.

        Args:
            message (Message): Unused; required by the `ExpansionCog` hook signature.
            url (str): The post URL to read.
            stack (contextlib.AsyncExitStack): Holds the scratch directory until delivery finishes.
        """
        del message
        download_dir = stack.enter_context(scratch_directory(prefix="parse-threads-"))
        downloader = self.downloader_factory(output_folder=download_dir)
        async with asyncio.timeout(delay=THREADS_EXPAND_TIMEOUT_SECONDS):
            conversation = await asyncio.to_thread(downloader.parse, url=url)
        return conversation

    async def build_delivery(
        self, message: Message, url: str, parsed: ThreadsConversation
    ) -> ExpansionDelivery | None:
        """Returns the expansion V2 components and media files, or `None` when undeliverable.

        Args:
            message (Message): The message carrying the link.
            url (str): The post URL that was read.
            parsed (ThreadsConversation): The parsed conversation.
        """
        # Expand the ancestor chain only; replies belong to `gen_reply`.
        results = parsed.chain
        if not results:
            logfire.info("Threads parse returned no post; treating as unavailable", url=url)
            return None

        target = results[-1]
        if target.quoted_unavailable:
            logfire.info("A Threads post quotes a post Threads no longer serves", url=url)

        upload_limit = (
            upload_limit_for(guild=message.guild)
            if target_allows_file_uploads(target=message)
            else 0
        )
        items = [MediaItem(source=path, filename=path.name) for path in target.video_paths]
        plan = await self.media_delivery.plan(
            items=items, upload_limit=upload_limit, envelope_margin=MEDIA_ENVELOPE_MARGIN
        )
        if plan.dropped_items:
            # Refuse the whole post if any video cannot be attached or hosted.
            logfire.warn(
                "Threads videos could not be hosted; refusing the whole post",
                url=url,
                message_id=message.id,
                dropped=len(plan.dropped_items),
            )
            return None

        notices: list[str] = []
        if plan.clamped_items:
            notices.append(
                f"-# 已省略 {len(plan.clamped_items)} 部影片 (Discord 單則訊息最多 "
                f"{DISCORD_ATTACHMENT_LIMIT} 個附件)"
            )

        components = self._build_components(
            results=results,
            native_media=plan.native,
            hosted_urls=plan.hosted_urls,
            notices=notices,
        )
        if components is None:
            logfire.info(
                "Threads post exceeds the Components V2 limit; skipping expansion", url=url
            )
            return None

        return ExpansionDelivery(components=components, media=plan.native)

    @staticmethod
    def _author_handle(output: ThreadsOutput) -> str:
        """Formats a Threads handle with a leading `@` when present."""
        return f"@{output.author_name}" if output.author_name else ""

    @classmethod
    def _build_quoted_container(cls, output: ThreadsOutput, show_images: bool) -> Container | None:
        """Builds a borderless `Container(accent_color=None)` for `output`'s quoted post, if any."""
        quoted = output.quoted
        if quoted is None:
            if output.quoted_unavailable:
                return Container(
                    accent_color=None, components=[TextDisplay(content=_QUOTED_UNAVAILABLE_LINE)]
                )
            return None

        handle = cls._author_handle(output=quoted)
        head_parts = [f"💬 **{handle}**" if handle else _QUOTED_HEADER]
        if quoted.url and is_valid_http_url(url=quoted.url):
            head_parts.append(f"[原文]({quoted.url})")
        header = " · ".join(head_parts)

        body_parts = [quoted.text] if quoted.text else []
        if quoted.url and quoted.image_urls and not show_images:
            body_parts.append(f"🖼️ [{len(quoted.image_urls)} 張圖片]({quoted.url})")
        if quoted.url and quoted.video_urls:
            body_parts.append(VIDEO_HINT.strip().format(url=quoted.url))

        quoted_images = quoted.image_urls[:POST_CARD_MAX_IMAGES] if show_images else []
        return build_nested_container(
            header=header, body="\n".join(body_parts), media_urls=quoted_images
        )

    @classmethod
    def _ancestor_quote_lines(cls, output: ThreadsOutput) -> str:
        """Formats an ancestor's own quote inline as a compact blockquote."""
        quoted = output.quoted
        if quoted is None:
            return _QUOTED_UNAVAILABLE_LINE if output.quoted_unavailable else ""
        lines: list[str] = []
        handle = cls._author_handle(output=quoted)
        if quoted.url and handle:
            lines.append(f"[{handle}]({quoted.url})")
        elif handle:
            lines.append(handle)
        lines.extend(quoted.text.splitlines())
        if quoted.url and quoted.image_urls:
            lines.append(f"🖼️ [{len(quoted.image_urls)} 張圖片]({quoted.url})")
        if quoted.url and quoted.video_urls:
            lines.append(VIDEO_HINT.strip().format(url=quoted.url))
        return "\n".join(f"> {line}" for line in lines)

    @classmethod
    def _build_ancestor_blocks(
        cls, output: ThreadsOutput, is_parent: bool, allow_media: bool
    ) -> list[Component]:
        """Builds concise V2 components for one ancestor post in the Threads chain."""
        handle = cls._author_handle(output=output)
        prefix = "↩️ 回覆" if is_parent else "🧵"
        head_parts = [f"-# {prefix} **{handle}**" if handle else f"-# {prefix}"]
        if output.url and is_valid_http_url(url=output.url):
            head_parts.append(f"[原文]({output.url})")
        header = " · ".join(head_parts)

        quote_block = cls._ancestor_quote_lines(output=output)
        body = "\n\n".join(part for part in (quote_block, output.text) if part)
        if output.video_urls and output.url:
            body = f"{body}{VIDEO_HINT.format(url=output.url)}"

        text = "\n".join(part for part in (header, body) if part)
        blocks: list[Component] = [TextDisplay(content=text)]
        if allow_media and output.image_urls:
            blocks.extend(
                build_media_galleries(media_urls=output.image_urls[:POST_CARD_MAX_IMAGES])
            )
        blocks.append(Separator(divider=True, spacing=SeparatorSpacingSize.small))
        return blocks

    @classmethod
    def _build_bottom(
        cls, target: ThreadsOutput, omitted_posts: int, omitted_images: int
    ) -> Component:
        """Builds the unified 3B bottom bar with counters and remainder notes."""
        notes = _remainder_notes(omitted_posts=omitted_posts, omitted_images=omitted_images)
        parts = [part for part in (target.counters_line(), *notes) if part]
        return build_bottom_bar(
            stats=" · ".join(parts),
            open_label=_OPEN_LABEL,
            post_url=target.url,
            fallback_label=_FALLBACK_FOOTER,
        )

    @classmethod
    def _fit_ancestors(
        cls, ancestors: list[ThreadsOutput], text_budget: int, comp_budget: int, byte_budget: int
    ) -> tuple[list[Component], int]:
        """Selects the nearest contiguous ancestors fitting within text, component, and byte budgets."""
        selected: list[tuple[int, list[Component]]] = []
        for index in reversed(range(len(ancestors))):
            ancestor = ancestors[index]
            is_parent = index == len(ancestors) - 1
            blocks = cls._build_ancestor_blocks(
                output=ancestor, is_parent=is_parent, allow_media=True
            )
            block_comps = v2_component_count(components=blocks)
            if block_comps > comp_budget and ancestor.image_urls:
                blocks = cls._build_ancestor_blocks(
                    output=ancestor, is_parent=is_parent, allow_media=False
                )
                block_comps = v2_component_count(components=blocks)
            block_text = v2_text_length(components=blocks)
            block_bytes = v2_tree_utf8_bytes(components=blocks)
            if block_comps > comp_budget or block_text > text_budget or block_bytes > byte_budget:
                break
            selected.append((index, blocks))
            comp_budget -= block_comps
            text_budget -= block_text
            byte_budget -= block_bytes

        selected.sort(key=lambda pair: pair[0])
        components = [block for _index, blocks in selected for block in blocks]
        return components, len(ancestors) - len(selected)

    def _build_components(
        self,
        results: list[ThreadsOutput],
        native_media: Sequence[MediaItem] = (),
        hosted_urls: Sequence[str] = (),
        notices: Sequence[str] = (),
    ) -> list[Component] | None:
        """Builds Components V2 blocks for `[root, ..., parent, target]`, or `None` if target exceeds limits."""
        target = results[-1]
        ancestors = results[:-1]

        shown_images = target.image_urls[:POST_CARD_MAX_IMAGES]
        omitted_images = max(len(target.image_urls) - len(shown_images), 0)
        target_galleries = build_media_galleries(
            media_urls=[*shown_images, *(f"attachment://{item.filename}" for item in native_media)]
        )
        hosted_rows, overflow_lines = build_link_button_rows(
            urls=hosted_urls, single_label="🎬 觀看影片 ↗", numbered_prefix="🎬 觀看影片"
        )
        all_notices = [*notices, *overflow_lines]
        notice_component = TextDisplay(content="\n".join(all_notices)) if all_notices else None

        target_header = format_post_header(
            platform_emoji=LINK_SOURCE_EMOJIS[self.SOURCE],
            author=self._author_handle(output=target),
            taken_at=target.taken_at,
        )
        top_block = build_post_top_block(
            header=target_header, body=target.text, author_icon_url=target.author_icon_url
        )
        quoted_container = self._build_quoted_container(output=target, show_images=True)
        bottom_bar = self._build_bottom(
            target=target, omitted_posts=0, omitted_images=omitted_images
        )

        target_blocks: list[Component] = [top_block, *target_galleries]
        if quoted_container is not None:
            target_blocks.append(quoted_container)
        if notice_component is not None:
            target_blocks.append(notice_component)
        target_blocks.extend((bottom_bar, *hosted_rows))

        target_text_len = v2_text_length(components=target_blocks)
        target_comp_count = v2_component_count(components=target_blocks)
        target_bytes = v2_tree_utf8_bytes(components=target_blocks)
        if (
            target_text_len > DISCORD_V2_TEXT_LIMIT
            or target_comp_count > DISCORD_V2_COMPONENT_LIMIT
            or target_bytes > DISCORD_V2_BYTE_LIMIT
        ):
            return None

        # Prioritize nearest ancestors within remaining UTF-16, component, and byte budgets.
        components, omitted_posts = self._fit_ancestors(
            ancestors=ancestors,
            text_budget=(
                DISCORD_V2_TEXT_LIMIT - target_text_len - (_REMAINDER_RESERVE if ancestors else 0)
            ),
            comp_budget=DISCORD_V2_COMPONENT_LIMIT - target_comp_count,
            byte_budget=(DISCORD_V2_BYTE_LIMIT - target_bytes - (128 if ancestors else 0)),
        )
        if omitted_posts > 0:
            updated_bottom = self._build_bottom(
                target=target, omitted_posts=omitted_posts, omitted_images=omitted_images
            )
            extra_text = v2_text_length(components=[updated_bottom]) - v2_text_length(
                components=[bottom_bar]
            )
            current_total = v2_text_length(components=components) + target_text_len
            bottom_idx = target_blocks.index(bottom_bar)
            candidate_target = [*target_blocks]
            candidate_target[bottom_idx] = updated_bottom
            if (
                current_total + extra_text <= DISCORD_V2_TEXT_LIMIT
                and v2_tree_utf8_bytes(components=[*components, *candidate_target])
                <= DISCORD_V2_BYTE_LIMIT
            ):
                target_blocks[bottom_idx] = updated_bottom

        components.extend(target_blocks)
        return components


def setup(bot: commands.Bot) -> None:
    """Adds the ThreadsCogs to the bot.

    Args:
        bot (commands.Bot): The Discord bot instance.
    """
    bot.add_cog(ThreadsCogs(bot), override=True)
