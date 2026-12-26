"""Builds Responses API input messages from Discord messages."""

from typing import TYPE_CHECKING, Literal
import asyncio
from datetime import UTC, datetime, timedelta
from mimetypes import guess_type
from urllib.parse import urlsplit

import logfire
from nextcord import Embed, Guild, Message, Attachment, StickerItem, MessageSnapshot
from pydantic import Field, BaseModel, ConfigDict, PrivateAttr, SkipValidation
from nextcord.ext import commands
from openai.types.responses.response_input_param import EasyInputMessageParam
from openai.types.responses.response_input_text_param import ResponseInputTextParam

from discordbot.utils.lru import BoundedLRU
from discordbot.typings.media import (
    USAGE_BAR_FILENAME,
    VOICE_REPLY_FILENAME,
    LoadedMedia,
    RenderedPart,
    RenderedAttachment,
)
from discordbot.typings.models import RuntimeModelCatalog
from discordbot.utils.mentions import bot_mention_pattern, bot_managed_role_ids
from discordbot.utils.model_pricing import get_supported_modalities
from discordbot.cogs.gen_reply.v2_ui import extract_component_text_without_usage_footer
from discordbot.utils.discord_embeds import DEFAULT_EMBED_SPACER_FILENAME, is_embed_spacer_url
from discordbot.utils.llm_transcript import (
    FORWARDED_MESSAGE_MARKER,
    without_usage_footer,
    render_author_identity,
    defuse_separator_fences,
)
from discordbot.typings.context_budgets import (
    MAX_SUPPLEMENTARY_EMBED_CHARS,
    HISTORY_EARLIER_REPLY_MAX_CHARS,
)
from discordbot.utils.discord_components import (
    ComponentMedia,
    extract_component_text,
    extract_component_media,
)
from discordbot.cogs.gen_reply.link_sources import defuse_markers
from discordbot.cogs.gen_reply.attachment.base import (
    AttachmentSource,
    AttachmentRenderer,
    loggable_cache_key,
)
from discordbot.cogs.gen_reply.attachment.archive import AttachmentArchiveMeta
from discordbot.cogs.gen_reply.attachment.loaders import (
    attachment_mime,
    load_image_bytes,
    load_attachment_bytes,
    resolve_source_filename,
)

if TYPE_CHECKING:
    from collections.abc import Sequence, Coroutine

    from nextcord.components import Component

type AttachmentCache = BoundedLRU[
    tuple[int, datetime | None, tuple[int | str, ...]], tuple[datetime, list[RenderedPart]]
]


def _url_basename(url: str) -> str:
    """Returns the final path segment of `url` (stripped of query/fragment), or `""`."""
    return urlsplit(url=url).path.rsplit("/", 1)[-1]


def _resolve_component_media(
    media: ComponentMedia, is_own_message: bool, seen_attachment_ids: set[int], seen_urls: set[str]
) -> AttachmentSource | None:
    """Classifies one `ComponentMedia` into an `AttachmentSource`, or `None` when skipped."""
    candidates = [candidate for candidate in (media.proxy_url, media.url) if candidate]
    # Skip bot UI chrome (decorative V2 thumbnails, transparent spacers) and already-seen items.
    if (
        (is_own_message and media.source == "thumbnail")
        or (media.attachment_id is not None and media.attachment_id in seen_attachment_ids)
        or any(candidate in seen_urls for candidate in candidates)
        or (is_own_message and any(is_embed_spacer_url(url=candidate) for candidate in candidates))
    ):
        return None

    filename = _url_basename(url=media.url) or (
        _url_basename(url=media.proxy_url) if media.proxy_url else ""
    )
    if is_own_message and filename in {VOICE_REPLY_FILENAME, USAGE_BAR_FILENAME}:
        return None

    content_type = (
        media.content_type
        or guess_type(urlsplit(url=media.url).path)[0]
        or (guess_type(urlsplit(url=media.proxy_url).path)[0] if media.proxy_url else None)
        or ("image/png" if media.source in {"thumbnail", "media_gallery"} else "")
    ).lower()
    kind: Literal["image", "file"] = "image" if content_type.startswith("image/") else "file"

    # Prefer Discord's proxy URL for images (matching embeds), and the direct CDN URL for
    # non-image files/videos so raw bytes are downloaded rather than a transcoded preview.
    ordered_urls = (
        (media.proxy_url, media.url) if kind == "image" else (media.url, media.proxy_url)
    )
    chosen_url = next(
        (
            candidate
            for candidate in ordered_urls
            if candidate and candidate.startswith(("http://", "https://"))
        ),
        None,
    )
    if chosen_url is None:
        return None

    if media.attachment_id is not None:
        seen_attachment_ids.add(media.attachment_id)
    seen_urls.update(candidates)

    return AttachmentSource(
        handle=chosen_url,
        kind=kind,
        content_type=content_type,
        cache_key=media.attachment_id if media.attachment_id is not None else chosen_url,
        filename=filename or ("image.png" if kind == "image" else "file"),
    )


def _snowflake_int(value: object) -> int | None:
    """Returns `value` when it is a plain `int` (not `bool`), else `None`."""
    if isinstance(value, int) and not isinstance(value, bool):
        return value
    return None


def _record_attachment_identities(
    attachment: Attachment, seen_attachment_ids: set[int], seen_urls: set[str]
) -> None:
    """Records `attachment`'s snowflake ID and URLs so V2 component media does not duplicate it."""
    attachment_id = _snowflake_int(value=getattr(attachment, "id", None))
    if attachment_id is not None:
        seen_attachment_ids.add(attachment_id)
    for candidate in (getattr(attachment, "url", None), getattr(attachment, "proxy_url", None)):
        if isinstance(candidate, str) and candidate:
            seen_urls.add(candidate)


def _embed_sources(
    embeds: list[Embed], is_own_message: bool, seen_urls: set[str]
) -> list[AttachmentSource]:
    """Classifies `embeds`' image (and non-bot thumbnail) URLs while recording them in `seen_urls`."""
    sources: list[AttachmentSource] = []
    for embed in embeds:
        media_items = (embed.image,) if is_own_message else (embed.image, embed.thumbnail)
        for media in media_items:
            if media and (url := media.proxy_url or media.url):
                candidates = [c for c in (media.proxy_url, media.url) if c]
                if is_own_message and any(is_embed_spacer_url(url=c) for c in candidates):
                    continue
                seen_urls.update(candidates)
                sources.append(
                    AttachmentSource(
                        handle=url,
                        kind="image",
                        content_type=guess_type(url)[0] or "image/png",
                        cache_key=url,
                        filename="image.png",
                    )
                )
    return sources


def _component_sources(
    components: "Sequence[Component]",
    is_own_message: bool,
    seen_attachment_ids: set[int],
    seen_urls: set[str],
) -> list[AttachmentSource]:
    """Classifies deduplicated Components V2 media sources from `components`."""
    sources: list[AttachmentSource] = []
    for component_media in extract_component_media(
        components=components, exclude_embed_spacer=is_own_message
    ):
        source = _resolve_component_media(
            media=component_media,
            is_own_message=is_own_message,
            seen_attachment_ids=seen_attachment_ids,
            seen_urls=seen_urls,
        )
        if source is not None:
            sources.append(source)
    return sources


def _build_archive_meta(
    attachment: Attachment,
    message: Message,
    content_type: str,
    guild_id: int | None,
    is_forwarded: bool,
) -> AttachmentArchiveMeta | None:
    """Builds `AttachmentArchiveMeta` for a Discord image or video attachment, or None."""
    if content_type.startswith("image/"):
        media_kind: Literal["image", "video"] = "image"
    elif content_type.startswith("video/"):
        media_kind = "video"
    else:
        return None
    attachment_id = _snowflake_int(value=getattr(attachment, "id", None))
    discord_message_id = _snowflake_int(value=getattr(message, "id", None))
    channel_id = _snowflake_int(value=getattr(getattr(message, "channel", None), "id", None))
    author_id = _snowflake_int(value=getattr(getattr(message, "author", None), "id", None))
    if (
        attachment_id is None
        or discord_message_id is None
        or channel_id is None
        or author_id is None
    ):
        return None
    msg_guild = getattr(message, "guild", None)
    resolved_guild_id = _snowflake_int(value=getattr(msg_guild, "id", None))
    if resolved_guild_id is None:
        resolved_guild_id = _snowflake_int(value=guild_id)
    raw_url = getattr(attachment, "url", "")
    cdn_url = raw_url.split("?", 1)[0] if isinstance(raw_url, str) else ""
    raw_created_at = getattr(message, "created_at", None)
    message_created_at = raw_created_at if isinstance(raw_created_at, datetime) else None
    return AttachmentArchiveMeta(
        attachment_id=attachment_id,
        discord_message_id=discord_message_id,
        guild_id=resolved_guild_id,
        channel_id=channel_id,
        author_id=author_id,
        is_forwarded=is_forwarded,
        media_kind=media_kind,
        filename=attachment.filename,
        content_type=content_type,
        cdn_url=cdn_url,
        message_created_at=message_created_at,
    )


def _format_text_only_marker(source: AttachmentSource, detailed: bool) -> str:
    """Formats the `[attachment: ...]` text marker for `source`.

    Routing (`detailed=False`) emits bare `[attachment: image|sticker|file]` to match
    `ROUTE_PROMPT`; degraded passive history (`detailed=True`) appends a sanitized label when
    the sticker name or filename is non-generic.
    """
    if not detailed:
        return f"[attachment: {source.marker_kind}]"
    raw_detail = source.marker_detail
    if not raw_detail:
        return f"[attachment: {source.marker_kind}]"
    safe_detail = " ".join(defuse_separator_fences(text=defuse_markers(text=raw_detail)).split())
    if len(safe_detail) > 80:
        safe_detail = f"{safe_detail[:79].rstrip()}…"
    if not safe_detail:
        return f"[attachment: {source.marker_kind}]"
    return f"[attachment: {source.marker_kind}: {safe_detail}]"


def shorten_earlier_reply(text: str) -> str:
    """Returns `text` cut to `HISTORY_EARLIER_REPLY_MAX_CHARS` with a mark saying so, or unchanged when it fits.

    Args:
        text (str): An earlier bot reply's cleaned text.
    """
    if len(text) <= HISTORY_EARLIER_REPLY_MAX_CHARS:
        return text
    return f"{text[:HISTORY_EARLIER_REPLY_MAX_CHARS].rstrip()} [… rest of this reply omitted]"


def _extract_supplementary_embed_text(embeds: "Sequence[Embed]", content: str) -> str:
    """Returns bounded, sanitized, non-redundant author/title/description text from `embeds`.

    Omits `embed.url`, fields, and footer so captioned messages keep link preview titles and
    summaries without re-introducing embed-only URLs or verbose card chrome.
    """
    seen_folded = " ".join(content.split()).casefold()
    embed_summaries: list[str] = []
    for embed in embeds:
        author = getattr(embed, "author", None)
        author_name = getattr(author, "name", None) if author is not None else None
        title = getattr(embed, "title", None)
        description = getattr(embed, "description", None)
        raw_fields = (
            author_name if isinstance(author_name, str) else "",
            title if isinstance(title, str) else "",
            description if isinstance(description, str) else "",
        )
        pieces: list[str] = []
        for raw in raw_fields:
            cleaned = " ".join(defuse_separator_fences(text=defuse_markers(text=raw)).split())
            if not cleaned:
                continue
            folded = cleaned.casefold()
            if folded in seen_folded:
                continue
            pieces.append(cleaned)
            seen_folded = f"{seen_folded} {folded}"
        if pieces:
            embed_summaries.append(" | ".join(pieces))
    if not embed_summaries:
        return ""
    summary = " ; ".join(embed_summaries)
    if len(summary) > MAX_SUPPLEMENTARY_EMBED_CHARS:
        summary = f"{summary[: MAX_SUPPLEMENTARY_EMBED_CHARS - 1].rstrip()}…"
    return f"[embed: {summary}]"


class MessageInputBuilder(BaseModel):
    """Converts Discord messages into Responses API input parts."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    bot: SkipValidation[commands.Bot] = Field(
        ..., description="The Discord bot instance, used to detect the bot's own messages."
    )
    runtime_models: RuntimeModelCatalog = Field(
        ..., description="Catalog whose slow model gates attachment modalities."
    )
    attachment_handler: SkipValidation[AttachmentRenderer] = Field(
        ..., description="Strategy that renders each attachment source to a content part."
    )
    model_name: str | None = Field(
        default=None,
        description=(
            "Explicit answer model name gating attachment modalities; defaults to "
            "`runtime_models.slow_model.name`."
        ),
    )
    # Per-message rendered parts keyed on (message_id, edited_at, source_keys) with earliest
    # handle expiry, so edits and late embed unfurls re-render and handles refresh before expiry.
    _attachment_cache: AttachmentCache = PrivateAttr(default_factory=BoundedLRU)

    def bind_attachment_cache(self, cache: AttachmentCache) -> None:
        """Replaces the rendered-part cache with `cache` to share uploads across same-provider models."""
        self._attachment_cache = cache

    def get_user_prompt(self, content: str, guild: Guild | None = None) -> str:
        """Returns `content` with bot and managed-role mention syntax removed and whitespace stripped.

        Args:
            content (str): Raw message text.
            guild (Guild | None): Guild used to resolve the bot's managed role mentions, or None.
        """
        if self.bot.user:
            role_ids = bot_managed_role_ids(guild=guild, bot_user=self.bot.user)
            content = bot_mention_pattern(bot_id=self.bot.user.id, role_ids=role_ids).sub(
                repl="", string=content
            )
        return content.strip()

    @staticmethod
    def extract_embed_text(embeds: list[Embed]) -> str:
        """Returns author, title, link, description, fields, and footer text joined from `embeds`.

        Includes each embed's `url` so the answer model and URL detectors see the same link
        target.

        Args:
            embeds (list[Embed]): Discord embeds to extract text from.
        """
        embed_parts: list[str] = []
        for embed in embeds:
            parts: list[str] = []
            if embed.author and embed.author.name:
                parts.append(f"Author: {embed.author.name}")
            if embed.title:
                parts.append(f"Title: {embed.title}")
            if embed.url:
                parts.append(f"Link: {embed.url}")
            if embed.description:
                parts.append(embed.description)
            for field in embed.fields:
                parts.append(f"{field.name}: {field.value}")
            if embed.footer and embed.footer.text:
                parts.append(f"Footer: {embed.footer.text}")
            if parts:
                embed_parts.append("\n".join(parts))
        return "\n\n".join(embed_parts)

    @staticmethod
    def snapshot_text(snapshot: MessageSnapshot) -> str:
        """Returns the rendered text of `snapshot`: content (minus usage footer), embed, or V2 text.

        Strips the usage footer unconditionally (snapshots carry no `author`). Appends bounded,
        non-redundant embed text when human content is present alongside embeds.

        Args:
            snapshot (MessageSnapshot): Forwarded message snapshot to render.
        """
        raw_stripped = snapshot.content.strip()
        content_present = bool(raw_stripped)
        text = without_usage_footer(text=snapshot.content)
        if content_present and text and text == raw_stripped and snapshot.embeds:
            supplementary = _extract_supplementary_embed_text(embeds=snapshot.embeds, content=text)
            if supplementary:
                text = f"{text}\n{supplementary}"
        if not content_present and snapshot.embeds:
            text = MessageInputBuilder.extract_embed_text(embeds=list(snapshot.embeds))
        if not content_present and not text and snapshot.components:
            text = extract_component_text_without_usage_footer(components=snapshot.components)
        return text

    def _forwarded_snapshot_text(self, message: Message) -> str:
        """Renders `message.snapshots` with each snapshot prefixed by `[forwarded message]`."""
        blocks: list[str] = []
        for snapshot in message.snapshots:
            text = self.snapshot_text(snapshot=snapshot)
            blocks.append(
                f"{FORWARDED_MESSAGE_MARKER}: {text}" if text else FORWARDED_MESSAGE_MARKER
            )
        return "\n".join(blocks)

    def forwarded_request_text(self, message: Message) -> str:
        """Returns the concatenated raw forwarded text across `message.snapshots` without tags.

        Args:
            message (Message): Message whose forwarded snapshots are read.
        """
        texts = [
            text
            for snapshot in message.snapshots
            if (text := self.snapshot_text(snapshot=snapshot))
        ]
        return "\n".join(texts)

    def get_cleaned_content(self, message: Message, shorten: bool = False) -> str:
        """Returns `message`'s cleaned text, with embed/system fallbacks and forwarded snapshots.

        Strips the usage footer from the bot's own messages.

        Args:
            message (Message): Message whose text content is extracted.
            shorten (bool): Whether to cut the text to its opening (`shorten_earlier_reply`).
        """
        content = message.content
        content_present = bool(content.strip())
        is_own_message = bool(self.bot.user and message.author.id == self.bot.user.id)
        is_bot_author = is_own_message or bool(getattr(message.author, "bot", False))
        if content and is_own_message:
            content = without_usage_footer(text=content)
        content = content.strip()
        if content_present and content and not is_bot_author and message.embeds:
            supplementary = _extract_supplementary_embed_text(
                embeds=message.embeds, content=content
            )
            if supplementary:
                content = f"{content}\n{supplementary}"
        if not content_present and message.embeds:
            content = self.extract_embed_text(embeds=list(message.embeds))
        if not content_present and not content and message.components:
            content = (
                extract_component_text_without_usage_footer(components=message.components)
                if is_own_message
                else extract_component_text(components=message.components)
            )
        if not content and message.is_system():
            content = message.system_content
        # A forward can also carry the forwarder's own comment, so append rather than replace.
        forwarded = self._forwarded_snapshot_text(message=message)
        if forwarded:
            content = f"{content}\n{forwarded}".strip() if content else forwarded
        return shorten_earlier_reply(text=content) if shorten else content

    def collect_attachment_sources(
        self, message: Message, guild_id: int | None = None
    ) -> list[AttachmentSource]:
        """Returns every renderable attachment source classified from `message` and its snapshots.

        Performs metadata-only classification with no network I/O, preferring embed `proxy_url`
        over origin URLs. Populates `archive_meta` only for human-sent or human-forwarded Discord
        image and video attachments.

        Args:
            message (Message): Message whose attachments, stickers, embeds, and snapshots are
                inspected.
            guild_id (int | None): Fallback guild ID from `TurnSurface` when `message.guild` is None.
        """
        is_own_message = bool(self.bot.user and message.author.id == self.bot.user.id)
        archive_message = (
            message
            if not is_own_message and not bool(getattr(message.author, "bot", False))
            else None
        )
        sources = self._sources_from_parts(
            attachments=list(message.attachments),
            stickers=list(message.stickers),
            embeds=list(message.embeds),
            components=list(message.components),
            is_own_message=is_own_message,
            archive_message=archive_message,
            guild_id=guild_id,
            is_forwarded=False,
        )
        # Snapshots carry no author, so is_own_message stays False; stickers live on sticker_items.
        for snapshot in message.snapshots:
            sources.extend(
                self._sources_from_parts(
                    attachments=list(snapshot.attachments),
                    stickers=list(snapshot.sticker_items),
                    embeds=list(snapshot.embeds),
                    components=list(snapshot.components),
                    is_own_message=False,
                    archive_message=archive_message,
                    guild_id=guild_id,
                    is_forwarded=True,
                )
            )
        return sources

    def _sources_from_parts(  # noqa: PLR0913 -- classifies one message/snapshot payload plus archive context
        self,
        attachments: list[Attachment],
        stickers: list[StickerItem],
        embeds: list[Embed],
        components: "Sequence[Component]",
        is_own_message: bool,
        archive_message: Message | None = None,
        guild_id: int | None = None,
        is_forwarded: bool = False,
    ) -> list[AttachmentSource]:
        """Classifies one message or snapshot's attachments, stickers, embeds, and V2 media."""
        sources: list[AttachmentSource] = []
        seen_attachment_ids: set[int] = set()
        seen_urls: set[str] = set()
        for attachment in attachments:
            _record_attachment_identities(
                attachment=attachment, seen_attachment_ids=seen_attachment_ids, seen_urls=seen_urls
            )
            # Skip the bot's own voice clip (already in transcript), embed spacer, and /usage bar.
            if is_own_message and attachment.filename in {
                VOICE_REPLY_FILENAME,
                DEFAULT_EMBED_SPACER_FILENAME,
                USAGE_BAR_FILENAME,
            }:
                continue
            content_type = attachment_mime(attachment=attachment)
            archive_meta = (
                _build_archive_meta(
                    attachment=attachment,
                    message=archive_message,
                    content_type=content_type,
                    guild_id=guild_id,
                    is_forwarded=is_forwarded,
                )
                if archive_message is not None
                else None
            )
            sources.append(
                AttachmentSource(
                    handle=attachment,
                    kind="image" if content_type.startswith("image/") else "file",
                    content_type=content_type,
                    cache_key=attachment.id,
                    filename=attachment.filename,
                    size=attachment.size,
                    archive_meta=archive_meta,
                )
            )
        for sticker in stickers:
            sources.append(
                AttachmentSource(
                    handle=sticker,
                    kind="image",
                    is_sticker=True,
                    content_type=guess_type(sticker.url)[0] or "image/png",
                    cache_key=sticker.id,
                    filename=resolve_source_filename(source=sticker, url_fallback="image.png"),
                )
            )
        sources.extend(
            _embed_sources(embeds=embeds, is_own_message=is_own_message, seen_urls=seen_urls)
        )
        sources.extend(
            _component_sources(
                components=components,
                is_own_message=is_own_message,
                seen_attachment_ids=seen_attachment_ids,
                seen_urls=seen_urls,
            )
        )
        return sources

    def _split_on_modality(
        self, sources: list[AttachmentSource], model_name: str
    ) -> tuple[list[AttachmentSource], list[tuple[AttachmentSource, str, bool]]]:
        """Splits `sources` into accepted items and rejected `(source, modality, carried)`."""
        modalities = (
            get_supported_modalities(model_name=model_name)
            - self.attachment_handler.dropped_modalities
        )
        accepted: list[AttachmentSource] = []
        rejected: list[tuple[AttachmentSource, str, bool]] = []
        for source in sources:
            required = self.required_modality(content_type=source.content_type)
            carried = self.attachment_handler.carries(source=source)
            if required in modalities and carried:
                accepted.append(source)
            else:
                rejected.append((source, required, carried))
        return accepted, rejected

    def _effective_model_name(self) -> str:
        """Returns the model name gating attachment modalities for this builder."""
        return self.model_name or self.runtime_models.slow_model.name

    def accepted_sources(
        self, message: Message, guild_id: int | None = None
    ) -> list[AttachmentSource]:
        """Returns the attachment sources on `message` accepted by the slow model and renderer.

        Metadata only, like `collect_attachment_sources`, and logs no skips.

        Args:
            message (Message): Message whose attachment sources are classified and filtered.
            guild_id (int | None): Fallback guild ID from `TurnSurface` when `message.guild` is None.
        """
        sources = self.collect_attachment_sources(message=message, guild_id=guild_id)
        if not sources:
            return []
        accepted, _ = self._split_on_modality(
            sources=sources, model_name=self._effective_model_name()
        )
        return accepted

    def count_supported_sources(self, message: Message) -> int:
        """Returns the number of attachment sources on `message` accepted by the slow model and renderer.

        Args:
            message (Message): Message whose supported attachment sources are counted.
        """
        return len(self.accepted_sources(message=message))

    def _supported_sources(
        self, sources: list[AttachmentSource], message_id: int
    ) -> list[AttachmentSource]:
        """Returns the subset of `sources` accepted by the slow model and renderer, logging skips."""
        if not sources:
            return []
        model_name = self._effective_model_name()
        accepted, rejected = self._split_on_modality(sources=sources, model_name=model_name)
        for source, required, carried in rejected:
            logfire.info(
                "gen_reply skipping unsupported attachment",
                modality=required,
                carried=carried,
                model=model_name,
                renderer=type(self.attachment_handler).__name__,
                cache_key=loggable_cache_key(cache_key=source.cache_key),
                content_type=source.content_type,
                size_bytes=source.size,
                message_id=message_id,
            )
        return accepted

    def supported_sources(
        self, message: Message, guild_id: int | None = None
    ) -> list[AttachmentSource]:
        """Returns the modality- and renderer-accepted attachment sources for `message`, logging skips.

        Args:
            message (Message): Message whose attachment sources are classified and filtered.
            guild_id (int | None): Fallback guild ID from `TurnSurface` when `message.guild` is None.
        """
        return self._supported_sources(
            sources=self.collect_attachment_sources(message=message, guild_id=guild_id),
            message_id=message.id,
        )

    async def get_image_sources_with_mime(
        self, message: Message, guild_id: int | None = None
    ) -> list[LoadedMedia]:
        """Returns downscaled `(bytes, mime_type)` `LoadedMedia` items for `message`'s image sources.

        Loads raw pixels directly for image/video generation and editing without applying the
        slow model's modality gate.

        Args:
            message (Message): Message whose image sources are downloaded and downscaled.
            guild_id (int | None): Fallback guild ID from `TurnSurface` when `message.guild` is None.
        """
        tasks: list[Coroutine[object, object, LoadedMedia]] = []
        for source in self.collect_attachment_sources(message=message, guild_id=guild_id):
            if source.kind == "image":
                tasks.append(
                    load_image_bytes(source=source.handle, archive_meta=source.archive_meta)
                )
        loaded = await asyncio.gather(*tasks, return_exceptions=True)
        for item in loaded:
            if isinstance(item, BaseException) and not isinstance(item, Exception):
                raise item
        for item in loaded:
            if isinstance(item, BaseException):
                logfire.warn(
                    "failed to load a source image; generating without it",
                    message_id=message.id,
                    error_type=type(item).__name__,
                    _exc_info=item,
                )
        return [item for item in loaded if isinstance(item, LoadedMedia)]

    async def get_turn_image_sources(
        self, message: Message, replied_to: Message | None, guild_id: int | None = None
    ) -> list[LoadedMedia]:
        """Returns a turn's source images: `message`'s own followed by `replied_to`'s.

        Args:
            message (Message): Current message being answered.
            replied_to (Message | None): Referenced message being replied to, or None.
            guild_id (int | None): Fallback guild ID from `TurnSurface` when `message.guild` is None.
        """
        messages = [message] if replied_to is None else [message, replied_to]
        groups = await asyncio.gather(
            *(
                self.get_image_sources_with_mime(message=source, guild_id=guild_id)
                for source in messages
            )
        )
        return [loaded for group in groups for loaded in group]

    async def get_turn_video_source(
        self, message: Message, replied_to: Message | None, guild_id: int | None = None
    ) -> LoadedMedia | None:
        """Returns the first readable direct video attachment on `message` or `replied_to`, or None.

        Checks `message` before `replied_to` so a newly attached clip takes precedence, skipping
        failed reads and trying the next video attachment.

        Args:
            message (Message): Current message being answered.
            replied_to (Message | None): Referenced message being replied to, or None.
            guild_id (int | None): Fallback guild ID from `TurnSurface` when `message.guild` is None.
        """
        messages = [message] if replied_to is None else [message, replied_to]
        for source_message in messages:
            for source in self.collect_attachment_sources(
                message=source_message, guild_id=guild_id
            ):
                if (
                    source.kind == "file"
                    and source.content_type.startswith("video/")
                    and isinstance(source.handle, (Attachment, str))
                ):
                    try:
                        return await load_attachment_bytes(
                            attachment=source.handle,
                            archive_meta=source.archive_meta,
                            content_type=source.content_type,
                        )
                    except Exception as exc:
                        # Broad: a Discord/transport read failure degrades to trying the next clip.
                        logfire.warn(
                            "failed to read a source video attachment; trying the next",
                            message_id=source_message.id,
                            filename=source.filename,
                            error_type=type(exc).__name__,
                            _exc_info=exc,
                        )
        return None

    @staticmethod
    def required_modality(content_type: str) -> Literal["image", "video", "audio", "unknown"]:
        """Returns the input modality required by `content_type`, or `"unknown"` for unsupported binaries.

        Maps supported documents and text to `"image"` (the LiteLLM proxy modality for
        `input_file`), and maps empty types, archives, executables, and Office/OpenDocument
        binaries to `"unknown"`.

        Args:
            content_type (str): Normalized MIME type of the attachment source.
        """
        unsupported_binary_mimes = frozenset({
            "application/octet-stream",
            "application/zip",
            "application/x-zip-compressed",
            "application/x-rar-compressed",
            "application/vnd.rar",
            "application/x-7z-compressed",
            "application/x-tar",
            "application/gzip",
            "application/x-gzip",
            "application/x-bzip",
            "application/x-bzip2",
            "application/x-xz",
            "application/java-archive",
            "application/x-msdownload",
            "application/x-dosexec",
            "application/x-executable",
            "application/x-mach-binary",
            "application/x-sharedlib",
            "application/wasm",
            # Office/OpenDocument binaries upload to Files API but Gemini 400s at generation time.
            "application/msword",
            "application/vnd.ms-excel",
            "application/vnd.ms-powerpoint",
            "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
            "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            "application/vnd.openxmlformats-officedocument.presentationml.presentation",
            "application/vnd.oasis.opendocument.text",
            "application/vnd.oasis.opendocument.spreadsheet",
            "application/vnd.oasis.opendocument.presentation",
        })
        if not content_type or content_type in unsupported_binary_mimes:
            return "unknown"
        if content_type.startswith("video/"):
            return "video"
        if content_type.startswith("audio/"):
            return "audio"
        if content_type.startswith("image/"):
            return "image"
        # Remaining types proxy as input_file; each renderer applies its own final support check.
        return "image"

    async def _render_attachment_parts(
        self, sources: list[AttachmentSource], allow_dead_cache: bool = False
    ) -> list[RenderedAttachment | None]:
        """Renders supported `sources` concurrently with expiries, returning None per failure."""
        tasks: list[Coroutine[object, object, RenderedAttachment | None]] = []
        for source in sources:
            if source.kind == "image":
                tasks.append(
                    self.attachment_handler.render_image(
                        source=source, allow_dead_cache=allow_dead_cache
                    )
                )
            else:
                tasks.append(
                    self.attachment_handler.render_file(
                        source=source, allow_dead_cache=allow_dead_cache
                    )
                )
        return list(await asyncio.gather(*tasks))

    async def get_attachment_parts(
        self, message: Message, sources: list[AttachmentSource], allow_dead_cache: bool = False
    ) -> list[RenderedPart]:
        """Returns rendered attachment content parts for `message`, using the per-message cache when fresh.

        A source that failed to download or upload keeps its slot as a text notice saying so.

        Args:
            message (Message): Message whose attachment sources are rendered.
            sources (list[AttachmentSource]): Modality-filtered attachment sources for `message`.
            allow_dead_cache (bool): Whether permanently dead CDN URLs may be skipped via cache.
        """
        if not sources:
            return []
        source_keys = tuple(source.cache_key for source in sources)
        cache_key = (message.id, message.edited_at, source_keys)
        # Refresh handles before expiry; a borderline-expired URI 400s the whole answer.
        cache_safety_margin = timedelta(hours=2)
        cached = self._attachment_cache.peek(key=cache_key)
        if cached is not None and datetime.now(tz=UTC) < cached[0] - cache_safety_margin:
            self._attachment_cache.touch(key=cache_key)
            logfire.debug(
                "gen_reply attachment cache hit", message_id=message.id, source_count=len(sources)
            )
            # Shallow copies prevent callers from mutating cached part dicts.
            return [part.copy() for part in cached[1]]

        logfire.debug(
            "gen_reply attachment render", message_id=message.id, source_count=len(sources)
        )
        rendered = await self._render_attachment_parts(
            sources=sources, allow_dead_cache=allow_dead_cache
        )
        resolved = [item.part for item in rendered if item is not None]
        logfire.debug(
            "gen_reply attachment render done",
            message_id=message.id,
            resolved=len(resolved),
            dropped=len(sources) - len(resolved),
        )
        # Skip caching if any source failed so the next turn retries; expire at earliest handle.
        if None not in rendered:
            expires_at = min(item.expires_at for item in rendered if item is not None)
            self._attachment_cache.set(
                key=cache_key, value=(expires_at, [part.copy() for part in resolved])
            )
        # Keep a placeholder so an attachment-only message does not read as blank.
        return [
            item.part
            if item is not None
            else ResponseInputTextParam(
                text=f"[attachment: {source.marker_kind} (failed to load; content unavailable)]",
                type="input_text",
            )
            for source, item in zip(sources, rendered, strict=True)
        ]

    def _assemble_input_message(
        self,
        message: Message,
        content: str,
        parts: "Sequence[RenderedPart]",
        has_attachments: bool,
    ) -> EasyInputMessageParam:
        """Assembles one input message using shared role and author-prefix rules.

        `has_attachments` comes from sources so text-only and full renders agree on role.
        """
        is_bot = bool(self.bot.user and message.author.id == self.bot.user.id)
        content = defuse_separator_fences(text=content)

        # Drop sender prefix on bot history without attachments so it does not mimic headers.
        if is_bot and not has_attachments:
            return EasyInputMessageParam(role="assistant", content=content)

        author = render_author_identity(
            display_name=message.author.display_name,
            username=message.author.name,
            user_id=message.author.id,
        )
        prefixed = f"{author}: {content}"

        if not has_attachments:
            return EasyInputMessageParam(role="user", content=prefixed)

        # role=assistant forbids input_file; bot messages with attachments use role=user + prefix.
        return EasyInputMessageParam(
            role="user", content=[ResponseInputTextParam(text=prefixed, type="input_text"), *parts]
        )

    def render_text_only(
        self,
        message: Message,
        sources: list[AttachmentSource],
        shorten: bool = False,
        extra_text: str = "",
        detailed_markers: bool = False,
    ) -> EasyInputMessageParam:
        """Returns `message` rendered as cleaned text plus `[attachment: ...]` markers without uploading.

        Names stickers `[attachment: sticker]` rather than `[attachment: image]`. Keeps bare
        markers by default so `ROUTE_PROMPT` stays unaffected, and appends sanitized sticker names
        or non-generic filenames only when `detailed_markers=True` (degraded passive history).

        Args:
            message (Message): Message to render.
            sources (list[AttachmentSource]): Modality-filtered attachment sources for `message`.
            shorten (bool): Whether to cut the text to its opening (`shorten_earlier_reply`).
            extra_text (str): Optional notice appended after cleaned text (e.g. omitted history files).
            detailed_markers (bool): Whether to append sanitized sticker/filename details to markers.
        """
        content = self.get_cleaned_content(message=message, shorten=shorten)
        if extra_text:
            content = f"{content}\n{extra_text}" if content else extra_text
        markers: list[ResponseInputTextParam] = [
            ResponseInputTextParam(
                text=_format_text_only_marker(source=source, detailed=detailed_markers),
                type="input_text",
            )
            for source in sources
        ]
        return self._assemble_input_message(
            message=message, content=content, parts=markers, has_attachments=bool(sources)
        )

    async def process_single_message(  # noqa: PLR0913 -- rendering options and pre-classified sources
        self,
        message: Message,
        text_only: bool = False,
        allow_dead_cache: bool = False,
        shorten: bool = False,
        supported_sources: list[AttachmentSource] | None = None,
        guild_id: int | None = None,
        extra_text: str = "",
        detailed_markers: bool = False,
    ) -> EasyInputMessageParam:
        """Returns `message` rendered as a Responses API input message, degrading to empty text on error.

        Args:
            message (Message): Discord message to render.
            text_only (bool): Whether to emit `[attachment: ...]` markers without uploading.
            allow_dead_cache (bool): Whether permanently dead CDN URLs may be skipped via cache
                (set on history scrollback only).
            shorten (bool): Whether to cut the text to its opening (`shorten_earlier_reply`); set
                on an earlier bot reply in history only.
            supported_sources (list[AttachmentSource] | None): Pre-classified supported sources for
                `message` when the caller already classified it, avoiding duplicate skip logs.
            guild_id (int | None): Fallback guild ID from `TurnSurface` when `message.guild` is None.
            extra_text (str): Optional notice appended after cleaned text (e.g. omitted history files).
            detailed_markers (bool): Whether `text_only=True` appends sanitized sticker/filename
                details (enabled for degraded passive history only, never for routing).
        """
        try:
            sources = (
                self.supported_sources(message=message, guild_id=guild_id)
                if supported_sources is None
                else supported_sources
            )
            if text_only:
                return self.render_text_only(
                    message=message,
                    sources=sources,
                    shorten=shorten,
                    extra_text=extra_text,
                    detailed_markers=detailed_markers,
                )
            content = self.get_cleaned_content(message=message, shorten=shorten)
            if extra_text:
                content = f"{content}\n{extra_text}" if content else extra_text
            attachment_parts = await self.get_attachment_parts(
                message=message, sources=sources, allow_dead_cache=allow_dead_cache
            )
            return self._assemble_input_message(
                message=message,
                content=content,
                parts=attachment_parts,
                has_attachments=bool(sources),
            )
        except Exception as exc:
            # Broad: degrade one failing message to empty text rather than aborting the whole reply
            # (per-attachment download/upload errors already degrade to None inside the renderers).
            if text_only:
                logfire.warn(
                    "gen_reply failed to render message for routing",
                    message_id=message.id,
                    error_type=type(exc).__name__,
                    _exc_info=exc,
                )
            else:
                logfire.warn(
                    "gen_reply failed to process message",
                    message_id=message.id,
                    error_type=type(exc).__name__,
                    _exc_info=exc,
                )
            return EasyInputMessageParam(role="user", content="")
