"""Reply-chain resolution and URL extraction over model-visible message text.

Every scanner here reads the text a message renders to the model rather than raw nextcord
fields, so URL detection never triggers on a link the answer model cannot see.
"""

from typing import Protocol, runtime_checkable
from collections.abc import Sequence

from nextcord import Message, HTTPException, MessageReferenceType, DeletedReferencedMessage
from pydantic import Field, BaseModel, ConfigDict
from nextcord.ext import commands
from openai.types.responses.response_input_param import EasyInputMessageParam

from discordbot.utils.urls import PostLink
from discordbot.cogs.gen_reply.input import MessageInputBuilder
from discordbot.cogs.gen_reply.v2_ui import extract_component_text_without_usage_footer
from discordbot.utils.discord_errors import report_discord_failure
from discordbot.utils.llm_transcript import (
    marker_block,
    without_usage_footer,
    defuse_separator_fences,
)
from discordbot.typings.context_budgets import LINK_REPLY_CHAIN_MAX_DEPTH
from discordbot.utils.discord_components import extract_component_text
from discordbot.services.platforms.youtube import YOUTUBE_URL_RE
from discordbot.cogs.gen_reply.link_sources import LinkContextSource


@runtime_checkable
class _MessageFetchable(Protocol):
    """Channel protocol supporting positional-only `fetch_message`."""

    async def fetch_message(self, id: int, /) -> Message:  # noqa: A002 -- nextcord's own name
        """Fetches one message by Discord snowflake id."""
        ...


class AncestorLinkHint(BaseModel):
    """One matched platform link found on a reply-chain ancestor not already visible to triage."""

    model_config = ConfigDict(frozen=True)

    source: str = Field(
        ..., description="Matched platform name (`youtube` or a registered `LinkSourceName`)."
    )
    hop: int = Field(
        ...,
        description="1-based reply-chain distance above the triggering message where this link sat.",
    )
    url: str = Field(
        ..., description="First readable URL for `source` extracted from that ancestor message."
    )


def replied_to_message(message: Message) -> Message | None:
    """Returns the message `message` directly replies to, or None when it is not a reply.

    Resolves one hop synchronously from `message.reference.resolved` for callers that need only
    the immediate parent.

    Args:
        message (Message): Triggering Discord message.
    """
    reference = message.reference
    if reference is None:
        return None
    if getattr(reference, "type", MessageReferenceType.default) == MessageReferenceType.forward:
        return None
    resolved = reference.resolved
    return resolved if isinstance(resolved, Message) else None


def _lookup_cached_message(
    bot: commands.Bot | None, channel: object, message_id: int
) -> Message | None:
    """Returns a cached message matching `message_id` in `channel` without any Discord API call."""
    channel_id = getattr(channel, "id", None)
    cached_messages = getattr(bot, "cached_messages", ()) if bot is not None else ()
    for candidate in reversed(cached_messages):
        if not isinstance(candidate, Message) or candidate.id != message_id:
            continue
        candidate_channel_id = getattr(getattr(candidate, "channel", None), "id", None)
        if (
            channel_id is not None
            and candidate_channel_id is not None
            and candidate_channel_id != channel_id
        ):
            continue
        return candidate
    last_message = getattr(channel, "last_message", None)
    if isinstance(last_message, Message) and last_message.id == message_id:
        return last_message
    return None


def _fetch_channel_for(message: Message, current: Message) -> _MessageFetchable | None:
    """Returns the channel supporting `fetch_message` for a same-channel reply-chain walk."""
    for channel in (message.channel, current.channel):
        if isinstance(channel, _MessageFetchable) and callable(
            getattr(channel, "fetch_message", None)
        ):
            return channel
    return None


async def _resolve_next_parent(  # noqa: PLR0911 -- single-hop resolver with explicit early stops
    message: Message, current: Message, bot: commands.Bot | None, seen_ids: set[int], hop: int
) -> Message | None:
    """Resolves the immediate parent of `current` via `resolved`, cache, or `fetch_message`."""
    reference = current.reference
    if reference is None:
        return None
    if getattr(reference, "type", MessageReferenceType.default) == MessageReferenceType.forward:
        return None
    resolved = reference.resolved
    if isinstance(resolved, Message):
        return resolved
    if isinstance(resolved, DeletedReferencedMessage):
        return None
    target_id = reference.message_id
    if target_id is None or target_id in seen_ids:
        return None
    channel = getattr(message, "channel", None) or getattr(current, "channel", None)
    channel_id = getattr(channel, "id", None)
    ref_channel_id = getattr(reference, "channel_id", None)
    if ref_channel_id is not None and channel_id is not None and ref_channel_id != channel_id:
        return None
    cached = _lookup_cached_message(bot=bot, channel=channel, message_id=target_id)
    if cached is not None:
        return cached
    fetch_channel = _fetch_channel_for(message=message, current=current)
    if fetch_channel is None:
        return None
    try:
        fetched = await fetch_channel.fetch_message(target_id)
    except HTTPException as exc:
        report_discord_failure(
            error=exc,
            not_found_message="Reply-chain ancestor message was deleted before lookup",
            forbidden_message="Channel refused reply-chain ancestor message lookup",
            other_message="Failed to fetch reply-chain ancestor message",
            message_id=message.id,
            channel_id=channel_id,
            ancestor_message_id=target_id,
            hop=hop,
        )
        return None
    return fetched if isinstance(fetched, Message) else None


async def resolve_reply_chain(
    message: Message, bot: commands.Bot | None = None, max_depth: int = LINK_REPLY_CHAIN_MAX_DEPTH
) -> list[Message]:
    """Resolves up to `max_depth` reply-chain ancestors `[hop1, hop2, ...]` above `message`.

    Checks `reference.resolved`, then `bot.cached_messages` / `channel.last_message`, and falls
    back to `channel.fetch_message` only when unresolved. Stops immediately on non-replies,
    forwards, deleted or cross-channel references, cycles, or Discord HTTP errors (reported via
    `report_discord_failure`, never raised).

    Args:
        message (Message): Triggering Discord message (hop 0).
        bot (commands.Bot | None): Optional bot instance supplying `cached_messages`.
        max_depth (int): Maximum reply-chain hops to walk above `message`.
    """
    ancestors: list[Message] = []
    if max_depth <= 0:
        return ancestors
    seen_ids: set[int] = {message.id}
    current = message
    for hop in range(1, max_depth + 1):
        parent = await _resolve_next_parent(
            message=message, current=current, bot=bot, seen_ids=seen_ids, hop=hop
        )
        if parent is None or parent.id in seen_ids:
            break
        seen_ids.add(parent.id)
        ancestors.append(parent)
        current = parent
    return ancestors


def _default_ancestors(message: Message) -> tuple[Message, ...]:
    """Returns the synchronously resolved 1-hop parent as a tuple for callers without a chain."""
    replied_to = replied_to_message(message=message)
    return (replied_to,) if replied_to is not None else ()


def message_link_texts(message: Message, strip_usage_footer: bool) -> list[str]:
    """Returns the text spans `message` renders to the model, for URL scanning.

    Matches `MessageInputBuilder`: `content` takes precedence, embeds or Components V2 text are
    included only when `content` is empty, and forwarded messages contribute `snapshot_text` from
    `message.snapshots`.

    Args:
        message (Message): Discord message to extract rendered text spans from.
        strip_usage_footer (bool): Whether to strip the bot's usage footer from each span.
    """
    content = message.content or ""
    content_present = bool(content.strip())
    # `content_present` is read before stripping so a footer-only message still counts as having
    # content and skips embeds and components.
    texts = [content.strip()]
    if not content_present:
        embed_text = MessageInputBuilder.extract_embed_text(embeds=list(message.embeds))
        if embed_text:
            texts.append(embed_text)
        elif message.components:
            texts.append(
                extract_component_text_without_usage_footer(components=message.components)
                if strip_usage_footer
                else extract_component_text(components=message.components)
            )
        else:
            texts.append("")
    for snapshot in message.snapshots:
        texts.append(MessageInputBuilder.snapshot_text(snapshot=snapshot))
    if strip_usage_footer:
        return [without_usage_footer(text=text) for text in texts]
    return texts


def authored_link_texts(message: Message) -> list[str]:
    """Returns the human-authored text spans of `message` with usage footers stripped.

    Excludes embeds and Components V2 on both `message` and `message.snapshots` so scanning a
    reply-chain ancestor skips auto-expansion card chrome and lands on the original human-authored
    link message.

    Args:
        message (Message): Reply-chain ancestor Discord message to scan.
    """
    spans = [message.content or "", *(snapshot.content for snapshot in message.snapshots)]
    return [without_usage_footer(text=span) for span in spans]


def link_url_for_source(
    source: LinkContextSource, message: Message, ancestors: Sequence[Message] | None = None
) -> str | None:
    """Returns the first readable URL for `source` in `message` or its reply-chain ancestors.

    Scans `message` (hop 0) via `message_link_texts` without stripping usage footers, then walks
    `ancestors` (defaulting to the synchronously resolved 1-hop parent when omitted) via
    `authored_link_texts`. Matches rejected by `source.post_link` are skipped.

    Args:
        source (LinkContextSource): Link-context source definition with its `PostLink` rules.
        message (Message): Triggering Discord message.
        ancestors (Sequence[Message] | None): Pre-resolved reply-chain ancestors `[hop1, hop2, ...]`,
            or None to fall back to `replied_to_message(message)`.
    """
    found = source.post_link.first_in(
        texts=message_link_texts(message=message, strip_usage_footer=False)
    )
    if found is not None:
        return found
    resolved_ancestors = _default_ancestors(message=message) if ancestors is None else ancestors
    for ancestor in resolved_ancestors:
        found = source.post_link.first_in(texts=authored_link_texts(message=ancestor))
        if found is not None:
            return found
    return None


def _youtube_url_in_message(message: Message, strip_usage_footer: bool) -> str | None:
    """Returns the first YouTube URL in a message's text, embeds, or forwarded snapshots, if any."""
    return PostLink(pattern=YOUTUBE_URL_RE).first_in(
        texts=message_link_texts(message=message, strip_usage_footer=strip_usage_footer)
    )


def find_youtube_url(message: Message, ancestors: Sequence[Message] | None = None) -> str | None:
    """Returns the first YouTube URL in `message` or its reply-chain ancestors, or None.

    Scans embeds and components on ancestors (with usage footers stripped) as well as `content`,
    so YouTube embed cards on hop 1 and 2-hop chains both match.

    Args:
        message (Message): Triggering Discord message.
        ancestors (Sequence[Message] | None): Pre-resolved reply-chain ancestors `[hop1, hop2, ...]`,
            or None to fall back to `replied_to_message(message)`.
    """
    found = _youtube_url_in_message(message=message, strip_usage_footer=False)
    if found is not None:
        return found
    resolved_ancestors = _default_ancestors(message=message) if ancestors is None else ancestors
    for ancestor in resolved_ancestors:
        found = _youtube_url_in_message(message=ancestor, strip_usage_footer=True)
        if found is not None:
            return found
    return None


def _unseen_youtube_hint(
    message: Message, ancestors: Sequence[Message], visible_hop1: Message | None
) -> AncestorLinkHint | None:
    """Returns a YouTube hint when the winning YouTube URL sits outside triage's visible messages."""
    if _youtube_url_in_message(message=message, strip_usage_footer=False) is not None:
        return None
    for hop, ancestor in enumerate(ancestors, start=1):
        yt_url = _youtube_url_in_message(message=ancestor, strip_usage_footer=True)
        if yt_url is not None:
            if hop == 1 and ancestor is visible_hop1:
                return None
            return AncestorLinkHint(source="youtube", hop=hop, url=yt_url)
    return None


def _unseen_source_hint(
    source: LinkContextSource,
    current_texts: Sequence[str],
    ancestors: Sequence[Message],
    ancestor_authored: Sequence[list[str]],
    visible_hop1: Message | None,
) -> AncestorLinkHint | None:
    """Returns a hint for `source` when its winning URL sits outside triage's visible messages."""
    if source.post_link.first_in(texts=current_texts) is not None:
        return None
    for hop, (ancestor, texts) in enumerate(
        zip(ancestors, ancestor_authored, strict=True), start=1
    ):
        found = source.post_link.first_in(texts=texts)
        if found is not None:
            if hop == 1 and ancestor is visible_hop1:
                return None
            return AncestorLinkHint(source=source.name, hop=hop, url=found)
    return None


def collect_triage_ancestor_links(
    message: Message, ancestors: Sequence[Message], sources: Sequence[LinkContextSource]
) -> list[AncestorLinkHint]:
    """Returns matched platform links on `ancestors` that triage cannot already see.

    A source already matched in `message` (hop 0) or in the synchronously visible hop-1 parent
    (`replied_to_message(message)`) is omitted because triage already receives both blocks.

    Args:
        message (Message): Triggering Discord message (hop 0).
        ancestors (Sequence[Message]): Pre-resolved reply-chain ancestors `[hop1, hop2, ...]`.
        sources (Sequence[LinkContextSource]): Registered link-context sources to check.
    """
    if not ancestors:
        return []
    visible_hop1 = replied_to_message(message=message)
    hints: list[AncestorLinkHint] = []
    yt_hint = _unseen_youtube_hint(message=message, ancestors=ancestors, visible_hop1=visible_hop1)
    if yt_hint is not None:
        hints.append(yt_hint)
    current_texts = message_link_texts(message=message, strip_usage_footer=False)
    ancestor_authored = [authored_link_texts(message=ancestor) for ancestor in ancestors]
    for source in sources:
        hint = _unseen_source_hint(
            source=source,
            current_texts=current_texts,
            ancestors=ancestors,
            ancestor_authored=ancestor_authored,
            visible_hop1=visible_hop1,
        )
        if hint is not None:
            hints.append(hint)
    return hints


def render_ancestor_links_block(hints: Sequence[AncestorLinkHint]) -> EasyInputMessageParam | None:
    """Returns a compact triage-only marker block listing links found on earlier reply-chain ancestors.

    Args:
        hints (Sequence[AncestorLinkHint]): Unseen ancestor link hints from `collect_triage_ancestor_links`.
    """
    if not hints:
        return None
    lines = "\n".join(
        f"- {hint.source} ({hint.hop} {'hop' if hint.hop == 1 else 'hops'} up): "
        f"{' '.join(defuse_separator_fences(text=hint.url).split())}"
        for hint in hints
    )
    return marker_block(
        text=(
            "==== Linked posts found earlier in the reply chain "
            "(for `watch_video` and `link_context_sources` only) ====\n"
            f"{lines}"
        )
    )
