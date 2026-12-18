"""Expands Threads post URLs into Discord embeds and media."""

import asyncio
import contextlib

import logfire
from nextcord import Color, Embed, Message
from nextcord.ext import commands

from discordbot.typings.timeouts import THREADS_EXPAND_TIMEOUT_SECONDS
from discordbot.utils.scratch_dir import scratch_directory
from discordbot.utils.expansion_cog import (
    VIDEO_HINT,
    ExpansionCog,
    ExpansionDelivery,
    with_gallery,
    omitted_posts_note,
    omitted_images_note,
)
from discordbot.utils.discord_embeds import (
    DISCORD_ATTACHMENT_LIMIT,
    DISCORD_EMBED_COUNT_LIMIT,
    DISCORD_EMBED_TOTAL_LIMIT,
    DISCORD_EMBED_DESCRIPTION_LIMIT,
    utf16_length,
    embed_text_length,
    target_allows_file_uploads,
)
from discordbot.utils.media_delivery import (
    MEDIA_ENVELOPE_MARGIN,
    MediaItem,
    upload_limit_for,
    build_media_delivery_planner,
)
from discordbot.services.platforms.threads import (
    THREADS_POST_LINK,
    ThreadsOutput,
    ThreadsDownloader,
    ThreadsConversation,
)

# Off the greyscale chain gradient (`0x40`-`0xC0`) so the quoted post's images read as out-of-chain.
_QUOTED_POST_COLOR = Color.blurple()

# Stands in for the quote block; tombstones lack username/shortcode and deletion-vs-privacy info.
_QUOTED_UNAVAILABLE_LINE = "> 🔗 *引用的貼文目前無法瀏覽(可能已刪除或改為私人)*"

# UTF-16 budget reserved for remainder footer notes appended after slot allocation.
_REMAINDER_RESERVE = 64


def _allocate_embed_slots(
    image_counts: list[int], priority: list[int], text_posts: list[int]
) -> list[int]:
    """Allocates Discord's ten embed slots in relevance order.

    `priority[0]` (the target) always keeps its card; images then go out in `priority` order, and
    each of `text_posts` still without a slot gets its card. An index outside `text_posts` is an
    image-only gallery, which needs no slot for text.
    """
    slots = [0] * len(image_counts)
    slots[priority[0]] = 1
    budget = DISCORD_EMBED_COUNT_LIMIT - 1

    for index in priority:
        take = min(max(image_counts[index] - slots[index], 0), budget)
        slots[index] += take
        budget -= take

    for index in text_posts:
        if budget <= 0:
            break
        if slots[index] == 0:
            slots[index] = 1
            budget -= 1
    return slots


def _remainder_notes(omitted_posts: int, omitted_images: int) -> list[str]:
    """Returns footer notes counting posts and target images that did not fit the ten embed slots."""
    notes = []
    if omitted_images > 0:
        notes.append(omitted_images_note(count=omitted_images))
    if omitted_posts > 0:
        notes.append(omitted_posts_note(count=omitted_posts))
    return notes


class ThreadsCogs(ExpansionCog[ThreadsConversation]):
    """Expands Threads links into Discord embeds and media attachments.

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
        """Returns the expansion embeds and media files, or `None` when nothing can be delivered.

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
        embeds = self._build_embeds(results=results)
        # Check rendered descriptions (with suffixes) against Discord's 4096-char limit.
        longest_text = max(
            (utf16_length(value=embed.description or "") for embed in embeds), default=0
        )
        if longest_text > DISCORD_EMBED_DESCRIPTION_LIMIT:
            logfire.info(
                "Threads post exceeds the embed description limit; skipping expansion",
                url=url,
                text_length=longest_text,
            )
            return None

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

        lines: list[str] = []
        if plan.clamped_items:
            lines.append(
                f"-# 已省略 {len(plan.clamped_items)} 部影片 (Discord 單則訊息最多 "
                f"{DISCORD_ATTACHMENT_LIMIT} 個附件)"
            )
        lines.extend(plan.hosted_urls)
        return ExpansionDelivery(
            content="\n".join(lines) if lines else None, embeds=embeds, media=plan.native
        )

    @staticmethod
    def _gradient_color(index: int, total: int) -> Color:
        """Returns a greyscale shade from root (lightest) to leaf (darkest), or default solo."""
        if total <= 1:
            return Color.default()
        # Stay inside [0x40, 0xC0]; default/black is reserved for solo posts.
        light = 0xC0
        dark = 0x40
        shade = round(light + (dark - light) * index / (total - 1))
        return Color.from_rgb(r=shade, g=shade, b=shade)

    @staticmethod
    def _quote_block(output: ThreadsOutput, quoted_images_shown: int) -> str:
        """Returns the blockquote standing for the post `output` quotes, or "" when it quotes none.

        Every line carries its own `> `: Discord's `>>>` would swallow the quoting post's text too.
        Quoted images are linked from the block only when no embed of the card shows them.
        """
        quoted = output.quoted
        if quoted is None:
            return _QUOTED_UNAVAILABLE_LINE if output.quoted_unavailable else ""
        lines: list[str] = []
        if quoted.url:
            lines.append(f"[@{quoted.author_name}]({quoted.url})")
        elif quoted.author_name:
            lines.append(f"@{quoted.author_name}")
        lines.extend(quoted.text.splitlines())
        if quoted.url and quoted.image_urls and quoted_images_shown == 0:
            lines.append(f"🖼️ [{len(quoted.image_urls)} 張圖片]({quoted.url})")
        # Quoted videos are never downloaded, so they are linked.
        if quoted.url and quoted.video_urls:
            lines.append(VIDEO_HINT.strip().format(url=quoted.url))
        return "\n".join(f"> {line}" for line in lines)

    def _build_post_embed(
        self, output: ThreadsOutput, color: Color, quoted_images_shown: int
    ) -> Embed:
        """Builds an embed for a single Threads post, the post it quotes shown above its text."""
        quote = self._quote_block(output=output, quoted_images_shown=quoted_images_shown)
        description = "\n\n".join(part for part in (quote, output.text) if part)
        embed = Embed(
            description=description, url=output.url, color=color, timestamp=output.taken_at
        )
        if output.author_name:
            embed.set_author(
                name=output.author_name, url=output.url, icon_url=output.author_icon_url or None
            )
        embed.set_footer(text=output.counters_line())
        return embed

    def _build_post_embeds(
        self,
        output: ThreadsOutput,
        color: Color,
        image_count: int,
        is_target: bool,
        quoted_images_shown: int = 0,
    ) -> list[Embed]:
        """Builds the main embed plus gallery embeds for one post, showing `image_count` images.

        `quoted_images_shown` of the quoted post's images ride after the post's own gallery, as
        image-only embeds under the quoted post's URL.
        """
        main_embed = self._build_post_embed(
            output=output, color=color, quoted_images_shown=quoted_images_shown
        )
        embeds = with_gallery(card=main_embed, images=output.image_urls[:image_count])
        # Ancestor videos are not downloaded; add a link hint so embeds stay non-empty.
        if not is_target and output.video_urls and output.url:
            hint = VIDEO_HINT.format(url=output.url)
            main_embed.description = (main_embed.description or "") + hint
        if output.quoted is not None and quoted_images_shown > 0:
            gallery = Embed(url=output.quoted.url, color=_QUOTED_POST_COLOR)
            embeds.extend(
                with_gallery(card=gallery, images=output.quoted.image_urls[:quoted_images_shown])
            )
        return embeds

    def _select_posts_within_text_limit(
        self, posts: list[ThreadsOutput], priority: list[int]
    ) -> set[int]:
        """Selects complete posts within the message text budget; always keeps the target."""
        selected: set[int] = set()
        text_budget = DISCORD_EMBED_TOTAL_LIMIT - _REMAINDER_RESERVE
        chain_depth = len(posts)
        for index in priority:
            # Measured with no quoted image shown, the longest the quote block gets.
            main_embed = self._build_post_embeds(
                output=posts[index],
                color=self._gradient_color(index=index, total=chain_depth),
                image_count=0,
                is_target=index == chain_depth - 1,
            )[0]
            length = embed_text_length(embed=main_embed)
            if index != chain_depth - 1 and length > text_budget:
                continue
            selected.add(index)
            text_budget -= length
        return selected

    def _build_embeds(self, results: list[ThreadsOutput]) -> list[Embed]:
        """Builds at most ten embeds for the ordered reply chain `[root, ..., direct_parent, target]`."""
        # Keep at most 10 newest posts; prioritize target, its quoted images, then nearest ancestors.
        trimmed = 0
        if len(results) > DISCORD_EMBED_COUNT_LIMIT:
            trimmed = len(results) - DISCORD_EMBED_COUNT_LIMIT
            results = results[-DISCORD_EMBED_COUNT_LIMIT:]
        chain_depth = len(results)
        target_index = chain_depth - 1

        # Allocation order (target, nearest ancestors) differs from emission order (root first).
        priority = [target_index, *reversed(range(target_index))]
        selected = self._select_posts_within_text_limit(posts=results, priority=priority)
        text_posts = [index for index in priority if index in selected]

        # The target's quoted images get an image-only gallery, allocated after the target's own.
        quoted = results[-1].quoted
        quoted_index = chain_depth
        image_counts = [len(output.image_urls) for output in results]
        image_counts.append(len(quoted.image_urls) if quoted is not None else 0)
        slots = _allocate_embed_slots(
            image_counts=image_counts,
            priority=[target_index, quoted_index, *text_posts[1:]],
            text_posts=text_posts,
        )

        embeds: list[Embed] = []
        target_embed: Embed | None = None
        for index, output in enumerate(results):
            if slots[index] == 0:
                continue
            is_target = index == target_index
            built = self._build_post_embeds(
                output=output,
                color=self._gradient_color(index=index, total=chain_depth),
                image_count=min(slots[index], len(output.image_urls)),
                is_target=is_target,
                quoted_images_shown=slots[quoted_index] if is_target else 0,
            )
            if is_target:
                target_embed = built[0]
            embeds.extend(built)

        # Count only omitted posts and omitted target images (ancestor images are best-effort).
        if target_embed is not None:
            notes = _remainder_notes(
                omitted_posts=trimmed + sum(1 for slot in slots[:chain_depth] if slot == 0),
                omitted_images=len(results[target_index].image_urls) - slots[target_index],
            )
            if notes:
                carried = [part for part in (target_embed.footer.text, *notes) if part]
                target_embed.set_footer(text=" | ".join(carried))
        return embeds


def setup(bot: commands.Bot) -> None:
    """Adds the ThreadsCogs to the bot.

    Args:
        bot (commands.Bot): The Discord bot instance.
    """
    bot.add_cog(ThreadsCogs(bot), override=True)
