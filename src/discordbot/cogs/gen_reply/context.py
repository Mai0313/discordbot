"""The reply context: what one turn hands the answer model, and how it is built.

`ReplyContext` is the value; `ReplyContextBuilder` is the single speculative build that produces
it while the route call is still in flight. Every route consumes it, the `IMAGE` / `VIDEO` routes
once their media is on screen. Everything the builder does only reads channel history and memory
files, so a turn that fails before consuming it can discard it safely. Whose memory the turn may
carry is settled before the route call (`plan_recall`), since that call picks the optional
members.
"""

import time
from typing import TYPE_CHECKING
import asyncio
from datetime import UTC, datetime

import logfire
from nextcord import Message
from pydantic import Field, BaseModel, ConfigDict, SkipValidation
from openai.types.responses.response_input_param import ResponseInputParam, EasyInputMessageParam

from discordbot.typings.llm import LLMConfig
from discordbot.utils.ai_ban import (
    ActiveRestriction,
    is_bot_owner,
    load_active_restrictions_for_users,
)
from discordbot.typings.config import load_bot_config
from discordbot.typings.memory import MemoryCredits
from discordbot.typings.models import ModelSettings
from discordbot.utils.ai_quota import (
    QuotaStatus,
    used_percent,
    format_compact_tokens,
    get_user_quota_status,
)
from discordbot.utils.timezone import TAIWAN_TIMEZONE, as_taipei
from discordbot.cogs.gen_reply.input import MessageInputBuilder, shorten_earlier_reply
from discordbot.utils.llm_transcript import (
    USAGE_FOOTER_RE,
    marker_block,
    sanitize_identity,
    render_author_identity,
    defuse_separator_fences,
)
from discordbot.cogs.gen_reply.recall import (
    NO_STORED_MEMORY,
    UserMemory,
    RecallContext,
    RecallCandidate,
    render_tone_block,
    build_recall_context,
    recall_user_memories,
    memory_lookup_credits,
    build_recall_allowlist,
    render_server_memory_block,
    render_memory_context_block,
    widen_allowlist_with_aliases,
    allowlist_ids_from_server_memory,
)
from discordbot.services.memory.store import (
    GLOBAL_COMPARTMENT,
    read_tone,
    user_scope,
    server_scope,
    read_memory_document,
)
from discordbot.cogs.gen_reply.surface import TurnSurface, ScheduledTurnTrigger
from discordbot.cogs.gen_reply.toolkit import ReplyToolkit, HistoryWindowAnchor
from discordbot.typings.context_budgets import (
    HISTORY_CHAR_BUDGET,
    HISTORY_MESSAGE_LIMIT,
    MAX_HISTORY_FILE_BYTES,
    MAX_HISTORY_MEDIA_PARTS,
    HISTORY_ANCHOR_MAX_CHARS,
    MAX_HISTORY_INLINE_BYTES,
    MEMORY_CONTEXT_TARGET_USERS,
    HISTORY_PER_MESSAGE_OVERHEAD,
    MAX_RESTRICTION_REASON_CHARS,
    MAX_HISTORY_MEDIA_AGE_SECONDS,
    MAX_RESTRICTION_CONTEXT_USERS,
    MAX_HISTORY_ANCHOR_MEDIA_PARTS,
    MAX_SCHEDULE_PROMPT_CONTEXT_CHARS,
)
from discordbot.utils.channel_visibility import channel_is_public
from discordbot.cogs.gen_reply.references import replied_to_message
from discordbot.cogs.gen_reply.capabilities import render_capabilities_block
from discordbot.cogs.gen_reply.link_sources import defuse_markers
from discordbot.cogs.gen_reply.schedule_spec import (
    MIN_FIRST_RUN_LEAD_MINUTES,
    format_schedule_english,
)
from discordbot.cogs.gen_reply.feedback_store import (
    ParticipantFeedbackSummary,
    load_participant_feedback_summaries,
)
from discordbot.cogs.gen_reply.schedule_store import ScheduledTask, list_user_schedules
from discordbot.cogs.gen_reply.attachment.base import AttachmentSource

if TYPE_CHECKING:
    from collections.abc import Sequence, Awaitable

    from nextcord import User, Member

type MessageParts = tuple[list[EasyInputMessageParam], list[EasyInputMessageParam]]


class ReplyContext(BaseModel):
    """Reply inputs built once per message and shared across pipeline phases.

    Built speculatively by `ReplyContextBuilder.build` while the route decision is
    still in flight; it carries everything the answer phase needs so that phase adds
    no further context work.
    """

    model_config = ConfigDict(arbitrary_types_allowed=True)

    hist_messages: SkipValidation[list[EasyInputMessageParam]] = Field(
        default_factory=list, description="Rendered channel-history context blocks."
    )
    reference_messages: SkipValidation[list[EasyInputMessageParam]] = Field(
        default_factory=list,
        description="Rendered blocks for the message being replied to; empty when it is not a reply.",
    )
    current_message: SkipValidation[list[EasyInputMessageParam]] = Field(
        default_factory=list,
        description="Header plus the processed current message; stays last in the answer input.",
    )
    server_memory_block: SkipValidation[EasyInputMessageParam | None] = Field(
        default=None, description="Rendered server-memory context block, if any."
    )
    memory_block: SkipValidation[EasyInputMessageParam | None] = Field(
        default=None, description="Rendered deterministic and optional user-memory block."
    )
    tone_block: SkipValidation[EasyInputMessageParam | None] = Field(
        default=None, description="Rendered tone-preference block for the message author, if any."
    )
    link_blocks: SkipValidation[list[EasyInputMessageParam]] = Field(
        default_factory=list,
        description=(
            "Rendered linked-post context blocks in LINK_CONTEXT_SOURCES order, "
            "injected before the current turn context and current message."
        ),
    )
    turn_context_block: SkipValidation[EasyInputMessageParam | None] = Field(
        default=None,
        description=(
            "Per-turn location, current time, optional feedback, active restriction, speaker AI "
            "quota, and schedule lines, plus optional trailing history gap marker placed right "
            "before the current message so the earlier prefix stays cacheable."
        ),
    )
    memory_credits: MemoryCredits = Field(
        default_factory=MemoryCredits,
        description="Footer credits for the users whose memory was injected.",
    )
    history_message_count: int = Field(
        default=0,
        description="Actual Discord messages kept in history, excluding header and gap markers.",
    )
    anchor_reused: bool | None = Field(
        default=None,
        description=(
            "True when the history prefix-cache anchor was reused, False on a fresh snap, "
            "or None when raw channel history was empty."
        ),
    )
    scoped_user_ids: frozenset[int] = Field(
        default_factory=frozenset,
        description=(
            "Unified participant whitelist for this turn: current speaker plus recalled-memory "
            "users, excluding the bot and permanently banned users."
        ),
    )

    @property
    def message_list(self) -> list[EasyInputMessageParam]:
        """Returns history, reference, and current blocks in transcript order."""
        return [*self.hist_messages, *self.reference_messages, *self.current_message]

    def answer_input(self, config: LLMConfig) -> ResponseInputParam:
        """Returns the QA answer's input in prefix-stability order, current message last.

        Places the byte-static capability reference first, then server memory and channel history
        (shared across speakers in a channel), followed by per-turn user/tone memory, the reference
        message, linked posts, per-turn context, and the current message last.

        Args:
            config (LLMConfig): Deployment switches passed to `render_capabilities_block`.
        """
        server_memory = (self.server_memory_block,) if self.server_memory_block is not None else ()
        user_memory = (self.memory_block, self.tone_block)
        turn_context = (self.turn_context_block,) if self.turn_context_block is not None else ()
        return [
            render_capabilities_block(config=config),
            *server_memory,
            *self.hist_messages,
            *(block for block in user_memory if block is not None),
            *self.reference_messages,
            *self.link_blocks,
            *turn_context,
            *self.current_message,
        ]

    def persona_input(self) -> ResponseInputParam:
        """Returns the media persona reply's input, omitting capabilities, server memory, and link blocks."""
        user_memory = (self.memory_block, self.tone_block)
        turn_context = (self.turn_context_block,) if self.turn_context_block is not None else ()
        return [
            *self.hist_messages,
            *(block for block in user_memory if block is not None),
            *self.reference_messages,
            *turn_context,
            *self.current_message,
        ]


class RecallPlan(BaseModel):
    """Whose memory one turn may carry, settled before the route call so the route can pick.

    Built by `ReplyContextBuilder.plan_recall`; the route reads `optional_candidates` and the
    server memory block, and `ReplyContextBuilder.build` joins the route's picks to `memories`.
    """

    model_config = ConfigDict(arbitrary_types_allowed=True)

    server_memory_block: SkipValidation[EasyInputMessageParam | None] = Field(
        ..., description="Rendered server-memory block, or None outside a guild or without one."
    )
    recall_context: RecallContext = Field(
        ..., description="Where the turn happens, which decides the compartments every read opens."
    )
    memories: list[UserMemory] = Field(
        ..., description="Stored memory of the deterministic participants, in resolution order."
    )
    optional_candidates: dict[int, RecallCandidate] = Field(
        ...,
        description=(
            "Absent nickname-table members the route may pick from; empty in a private channel, "
            "without a table, or when the deterministic participants fill the budget."
        ),
    )
    remaining_slots: int = Field(
        ..., description="How many optional memories still fit the per-reply budget."
    )


def latest_reply_ids(messages: list[Message], bot_user_id: int | None) -> set[int]:
    """Returns the ids of the bot's most recent reply in `messages`, every message of it.

    Identifies the reply by its usage footer (excluding commands, link expansions, and hosted
    media links) and walks `reference` back through the bot's own messages.

    Args:
        messages (list[Message]): History messages ordered oldest-first.
        bot_user_id (int | None): The bot's user id, or None before it has logged in.
    """
    own = {message.id: message for message in messages if message.author.id == bot_user_id}
    # The blank line put back in front: a footer that followed its answer in a message of its own
    # lost the one it anchors on to Discord's trim (`chunking.split_reply_for_discord`).
    current = next(
        (
            message
            for message in reversed(messages)
            if message.id in own and USAGE_FOOTER_RE.search(f"\n\n{message.content}")
        ),
        None,
    )
    ids: set[int] = set()
    while current is not None:
        ids.add(current.id)
        reference = current.reference
        current = own.get(reference.message_id) if reference is not None else None
    return ids


def gap_separator(earlier: datetime, later: datetime) -> str | None:
    """Returns the separator naming the time between two messages, or None under half an hour.

    Args:
        earlier (datetime): When the earlier message was sent.
        later (datetime): When the later message was sent.
    """
    minutes = round((later - earlier).total_seconds() / 60)
    if minutes < 30:
        return None
    if minutes < 60:
        span = f"{minutes} minutes"
    elif minutes < 48 * 60:
        hours = round(minutes / 60)
        span = "1 hour" if hours == 1 else f"{hours} hours"
    else:
        span = f"{round(minutes / (24 * 60))} days"
    return f"==== {span} later ===="


def trim_history_to_budget(
    messages: list[Message],
    bot_user_id: int | None,
    current_at: datetime,
    max_messages: int = HISTORY_MESSAGE_LIMIT,
) -> list[Message]:
    """Returns the newest history messages that fit `HISTORY_CHAR_BUDGET` and `max_messages`.

    Counts what `ReplyContextBuilder.render_history` renders: an earlier bot reply at its shortened
    length, and the gap separator after a message. Always keeps the newest message even when it
    alone exceeds the budget, and never cuts into the bot's most recent reply once part of it is
    kept, so that reply can overshoot either cap.

    Args:
        messages (list[Message]): Candidate history messages ordered oldest-first.
        bot_user_id (int | None): The bot's user id, or None before it has logged in.
        current_at (datetime): When the message being answered was sent.
        max_messages (int): Maximum number of messages kept on a fresh snap.
    """
    latest = latest_reply_ids(messages=messages, bot_user_id=bot_user_id)
    kept: list[Message] = []
    spent = 0
    later = current_at
    for candidate in reversed(messages):
        text = candidate.content or ""
        if candidate.author.id == bot_user_id and candidate.id not in latest:
            text = shorten_earlier_reply(text=text)
        separator = gap_separator(earlier=candidate.created_at, later=later) or ""
        spent += len(text) + len(separator) + HISTORY_PER_MESSAGE_OVERHEAD
        if (
            (spent > HISTORY_CHAR_BUDGET or len(kept) >= max_messages)
            and kept
            and not (candidate.id in latest and kept[-1].id in latest)
        ):
            break
        kept.append(candidate)
        later = candidate.created_at
    kept.reverse()
    return kept


def _normalize_utc(value: datetime) -> datetime:
    """Returns `value` as timezone-aware UTC, treating naive datetimes as UTC."""
    return value.replace(tzinfo=UTC) if value.tzinfo is None else value.astimezone(tz=UTC)


def _is_history_media_expired(created_at: datetime, current_at: datetime | None) -> bool:
    """Returns whether a history message's attachments are older than `MAX_HISTORY_MEDIA_AGE_SECONDS`."""
    if current_at is None:
        return False
    age_seconds = (
        _normalize_utc(value=current_at) - _normalize_utc(value=created_at)
    ).total_seconds()
    return age_seconds > MAX_HISTORY_MEDIA_AGE_SECONDS


def is_history_omitted_doc(source: AttachmentSource) -> bool:
    """Returns whether `source` is a document/text file omitted from passive channel history.

    Passive history keeps images (including stickers and embeds), video, and audio while omitting
    other `kind == "file"` sources (PDF, Markdown, plain text, source code, etc.) so earlier
    documents are only attached when explicitly replied to.
    """
    if source.kind != "file":
        return False
    mime = source.content_type.split(";")[0].strip().lower()
    return not mime.startswith(("video/", "audio/"))


def _split_history_sources(
    sources: "Sequence[AttachmentSource]",
) -> tuple[list[AttachmentSource], list[AttachmentSource]]:
    """Splits `sources` into `(kept_media, omitted_docs)` for passive channel history."""
    kept: list[AttachmentSource] = []
    omitted: list[AttachmentSource] = []
    for source in sources:
        if is_history_omitted_doc(source=source):
            omitted.append(source)
        else:
            kept.append(source)
    return kept, omitted


def _format_attachment_size(size: int | None) -> str:
    """Returns a compact human-readable size string for an attachment, or `""` when unknown."""
    if size is None or size < 0:
        return ""
    if size < 1024:
        return f"{size} B"
    kib = round(size / 1024)
    if kib < 1024:
        return f"{kib} KB"
    return f"{size / (1024 * 1024):.1f} MB"


def format_omitted_history_files(sources: "Sequence[AttachmentSource]") -> str:
    """Returns a concise placeholder naming document/text files omitted from passive history."""
    if not sources:
        return ""
    entries: list[str] = []
    for source in sources:
        safe_name = " ".join(defuse_separator_fences(text=source.filename).split()) or "file"
        size_label = _format_attachment_size(size=source.size)
        entries.append(f"{safe_name} ({size_label})" if size_label else safe_name)
    listing = ", ".join(entries)
    if len(entries) == 1:
        return f"[earlier file omitted: {listing}; reply to that message to include it]"
    return f"[earlier files omitted: {listing}; reply to that message to include them]"


def _source_file_bytes(sources: "Sequence[AttachmentSource]") -> int:
    """Returns total raw bytes across `kind == "file"` items in `sources`.

    Measures Discord-reported `AttachmentSource.size` so Files API URI handles (only ~65 bytes
    rendered) cannot bypass `MAX_HISTORY_FILE_BYTES`.
    """
    total_file_bytes = 0
    for source in sources:
        if source.kind != "file" or not source.size or source.size < 0:
            continue
        total_file_bytes += source.size
    return total_file_bytes


def current_turn_text_file_bytes(
    builder: MessageInputBuilder, message: Message, guild_id: int | None = None
) -> int:
    """Returns the raw text/code file bytes the turn would read from `message` and its replied-to message.

    Counts non-PDF document/text/code `kind == "file"` attachments (`is_history_omitted_doc`
    excluding `application/pdf`) across `message`, its replied-to message, and their forwarded
    snapshots from metadata only, so the turn can be refused before anything is downloaded.

    Args:
        builder (MessageInputBuilder): Input builder whose accepted sources are measured.
        message (Message): The message being answered.
        guild_id (int | None): Fallback guild ID from `TurnSurface` when `message.guild` is None.
    """
    total = 0
    for turn_message in (message, replied_to_message(message=message)):
        if turn_message is None:
            continue
        for source in builder.accepted_sources(message=turn_message, guild_id=guild_id):
            if not is_history_omitted_doc(source=source) or not source.size or source.size < 0:
                continue
            mime = source.content_type.split(";")[0].strip().lower()
            if mime != "application/pdf":
                total += source.size
    return total


def history_media_over_budget(
    builder: MessageInputBuilder,
    hist_messages: list[Message],
    supported_by_id: dict[int, list[AttachmentSource]] | None = None,
    current_at: datetime | None = None,
) -> dict[int, int]:
    """Returns a mapping of over-budget history message ids to their kept media attachment counts.

    Excludes document/text files omitted from passive history (`is_history_omitted_doc`), then
    walks newest-first against `MAX_HISTORY_MEDIA_AGE_SECONDS` (when `current_at` is provided),
    `MAX_HISTORY_FILE_BYTES`, and `MAX_HISTORY_MEDIA_PARTS` using `supported_by_id` when
    pre-classified, else `builder.supported_sources`. A single fresh post within raw-byte caps is
    exempt from the part-count cap, while stale or byte-oversized posts are never exempt. Once any
    message overflows, it and every earlier media-bearing message render as text-only markers so
    kept media forms an unbroken suffix.

    Args:
        builder (MessageInputBuilder): Input builder used when `supported_by_id` is omitted.
        hist_messages (list[Message]): History messages ordered oldest-first.
        supported_by_id (dict[int, list[AttachmentSource]] | None): Pre-classified supported
            sources keyed by message id; messages absent from it are skipped so their later render
            fails and logs once.
        current_at (datetime | None): Timestamp of the current message for 24h attachment age
            decay, or None to skip age decay.
    """
    over: dict[int, int] = {}
    spent = 0
    spent_file_bytes = 0
    for candidate in reversed(hist_messages):
        if supported_by_id is not None:
            sources = supported_by_id.get(candidate.id)
            if sources is None:
                continue
        else:
            try:
                sources = builder.supported_sources(message=candidate)
            except Exception:  # noqa: S112
                # Broad on purpose: runs inside `build`'s unguarded gather, so an unexpected nextcord
                # shape must not abort the reply. Silent (S112) because leaving the message out lets
                # `process_single_message` re-fail and log it once with id and traceback.
                continue
        media_sources, _ = _split_history_sources(sources=sources)
        count = len(media_sources)
        if not count:
            continue
        msg_file_bytes = _source_file_bytes(sources=media_sources)
        expired = _is_history_media_expired(created_at=candidate.created_at, current_at=current_at)
        exceeds_bytes = spent_file_bytes + msg_file_bytes > MAX_HISTORY_FILE_BYTES
        exceeds_parts = bool(spent) and spent + count > MAX_HISTORY_MEDIA_PARTS
        if over or expired or exceeds_bytes or exceeds_parts:
            over[candidate.id] = count
            continue
        spent += count
        spent_file_bytes += msg_file_bytes
    return over


def history_payload_overflow(rendered: list[EasyInputMessageParam]) -> int:
    """Returns the count of oldest rendered history messages that overflow `MAX_HISTORY_INLINE_BYTES`.

    Walks newest-first without exempting the newest message, returning `index + 1` at the first
    message that pushes cumulative inline bytes past `MAX_HISTORY_INLINE_BYTES`.

    Args:
        rendered (list[EasyInputMessageParam]): Rendered history messages ordered oldest-first.
    """
    spent = 0
    for index in range(len(rendered) - 1, -1, -1):
        content = rendered[index]["content"]
        if isinstance(content, str):
            continue
        spent += sum(
            len(value.encode())
            for part in content
            for value in part.values()
            if isinstance(value, str)
        )
        if spent > MAX_HISTORY_INLINE_BYTES:
            return index + 1
    return 0


def reference_header(ref: Message) -> EasyInputMessageParam:
    """Returns the marker block that precedes the message being replied to.

    Args:
        ref (Message): The referenced message being replied to.
    """
    author = render_author_identity(
        display_name=ref.author.display_name, username=ref.author.name, user_id=ref.author.id
    )
    return marker_block(
        text=(
            f"==== Reference Message from {author}. "
            "The user is directly replying to this message; it is the primary context for "
            "the Current Message below. When the Current Message points at something "
            "without naming it, that something is here, this message's attachments "
            "included. ===="
        )
    )


class _RestrictionCandidate(BaseModel):
    """Raw identity fields collected for a guild participant before restriction lookup."""

    model_config = ConfigDict(frozen=True)

    display_name: str | None = Field(
        default=None, description="Discord display name when collected from a Discord user object."
    )
    username: str | None = Field(
        default=None, description="Discord username when collected from a Discord user object."
    )
    label: str | None = Field(
        default=None, description="Recall label when collected without a Discord user object."
    )


class ActiveRestrictionEntry(BaseModel):
    """One participant paired with their active AI restriction for `Current Turn Context`."""

    model_config = ConfigDict(frozen=True)

    user_id: int = Field(..., description="Discord user ID of the restricted participant.")
    display_name: str | None = Field(
        default=None, description="Discord display name or nickname when a User object was seen."
    )
    username: str | None = Field(
        default=None, description="Discord username handle when a User object was seen."
    )
    label: str | None = Field(
        default=None,
        description="Fallback recall label when no Discord User object was available.",
    )
    restriction: ActiveRestriction = Field(
        ..., description="Highest-priority active `ban` or `cooldown` row for this participant."
    )


def _sanitize_turn_context_snippet(text: str, max_chars: int) -> str:
    """Flattens whitespace, defuses markers and separator fences, and truncates to `max_chars`."""
    collapsed = " ".join(text.split())
    defused = defuse_separator_fences(text=defuse_markers(text=collapsed))
    if len(defused) > max_chars:
        return f"{defused[: max_chars - 1]}…"
    return defused


def _sanitize_identity_part(text: str, max_chars: int = 80) -> str:
    """Sanitizes one identity field against `[id:`, markers, separator fences, and newlines."""
    return _sanitize_turn_context_snippet(text=sanitize_identity(value=text), max_chars=max_chars)


def _format_restriction_identity(
    user_id: int,
    display_name: str | None = None,
    username: str | None = None,
    label: str | None = None,
) -> str:
    """Formats a sanitized participant identity with `[id: user_id]` for restriction lines."""
    safe_display = _sanitize_identity_part(text=display_name) if display_name else ""
    safe_username = _sanitize_identity_part(text=username) if username else ""
    if safe_display and safe_username:
        return f"{safe_display} ({safe_username}) [id: {user_id}]"
    if safe_display:
        return f"{safe_display} [id: {user_id}]"
    if safe_username:
        return f"{safe_username} [id: {user_id}]"
    safe_label = _sanitize_identity_part(text=label) if label else ""
    if safe_label:
        return f"{safe_label} [id: {user_id}]"
    return f"user-{user_id} [id: {user_id}]"


def _add_restriction_user(
    candidates: dict[int, _RestrictionCandidate],
    user: "User | Member",
    excluded_ids: frozenset[int],
) -> None:
    """Records a non-bot Discord user into `candidates` on first appearance."""
    uid = user.id
    if uid in candidates or uid in excluded_ids or getattr(user, "bot", False):
        return
    candidates[uid] = _RestrictionCandidate(display_name=user.display_name, username=user.name)


def _add_restriction_recall_candidates(
    candidates: dict[int, _RestrictionCandidate],
    recall: RecallPlan,
    picked_ids: "Sequence[str]",
    excluded_ids: frozenset[int],
) -> None:
    """Appends Tier 3a deterministic memories and Tier 3b validated route-picked candidates."""
    for memory in recall.memories:
        if not memory.user_id.isdigit():
            continue
        uid = int(memory.user_id)
        if uid not in candidates and uid not in excluded_ids:
            candidates[uid] = _RestrictionCandidate(
                label=memory.credit_label or memory.prompt_label
            )

    for raw in picked_ids:
        cleaned = raw.strip().lstrip("<@!").rstrip(">")
        if not cleaned.isdigit():
            continue
        uid = int(cleaned)
        candidate = recall.optional_candidates.get(uid)
        if candidate is None or uid in candidates or uid in excluded_ids:
            continue
        candidates[uid] = _RestrictionCandidate(
            label=candidate.credit_label or candidate.prompt_label
        )


def _collect_restriction_candidates(  # noqa: PLR0913 -- collects ordered candidates across turn inputs
    message: Message,
    guild_id: int | None,
    bot_user_id: int | None,
    recall: RecallPlan,
    picked_ids: "Sequence[str]",
    kept_history: "Sequence[Message]",
) -> dict[int, _RestrictionCandidate]:
    """Collects non-bot, non-speaker guild participant candidates in strict relevance order.

    Returns an empty mapping outside a guild (`guild_id is None`) so DM turns never probe global
    ban state for arbitrary mentioned user IDs.
    """
    if guild_id is None:
        return {}
    candidates: dict[int, _RestrictionCandidate] = {}
    excluded_ids = (
        frozenset({message.author.id, bot_user_id})
        if bot_user_id is not None
        else frozenset({message.author.id})
    )

    # Tier 1: direct mentions in the current message.
    for mentioned in sorted(message.mentions, key=lambda user: user.id):
        _add_restriction_user(candidates=candidates, user=mentioned, excluded_ids=excluded_ids)

    # Tier 2: replied-to message author and mentions.
    replied_to = replied_to_message(message=message)
    if replied_to is not None:
        _add_restriction_user(
            candidates=candidates, user=replied_to.author, excluded_ids=excluded_ids
        )
        for mentioned in sorted(replied_to.mentions, key=lambda user: user.id):
            _add_restriction_user(candidates=candidates, user=mentioned, excluded_ids=excluded_ids)

    # Tier 3: deterministic recalled memories and validated route-picked optional candidates.
    _add_restriction_recall_candidates(
        candidates=candidates, recall=recall, picked_ids=picked_ids, excluded_ids=excluded_ids
    )

    # Tier 4: visible channel history, newest message first.
    for hist_msg in reversed(kept_history):
        _add_restriction_user(
            candidates=candidates, user=hist_msg.author, excluded_ids=excluded_ids
        )
        for mentioned in sorted(hist_msg.mentions, key=lambda user: user.id):
            _add_restriction_user(candidates=candidates, user=mentioned, excluded_ids=excluded_ids)

    return candidates


def format_active_restriction_lines(
    entries: "Sequence[ActiveRestrictionEntry]", guild_id: int | None
) -> list[str]:
    """Formats sanitized active AI restriction lines for `Current Turn Context`.

    Uses absolute `Asia/Taipei` ISO-8601 seconds timestamps, redacts cooldown and AI auto-ban
    reasons that originated in another guild or DM, and omits internal audit metadata such as `comment` and
    `model`.

    Args:
        entries (Sequence[ActiveRestrictionEntry]): Ordered participant restriction entries.
        guild_id (int | None): Current Discord guild id, or None in a direct message.
    """
    if not entries:
        return []
    source_labels = {"operator": "by operator", "ai": "by AI", "button_spam": "button spam"}
    lines = ["Active AI restrictions for relevant participants:"]
    for entry in entries:
        restriction = entry.restriction
        identity = _format_restriction_identity(
            user_id=entry.user_id,
            display_name=entry.display_name,
            username=entry.username,
            label=entry.label,
        )
        source_label = source_labels[restriction.source]
        if restriction.kind == "ban":
            if restriction.expires_at is None:
                created_taipei = restriction.created_at.astimezone(tz=TAIWAN_TIMEZONE).isoformat(
                    timespec="seconds"
                )
                status_text = (
                    f"permanently banned from the bot ({source_label}, since {created_taipei})"
                )
            else:
                expires_taipei = restriction.expires_at.astimezone(tz=TAIWAN_TIMEZONE).isoformat(
                    timespec="seconds"
                )
                status_text = (
                    f"temporarily banned from the bot ({source_label}, until {expires_taipei})"
                )
            # Operator bans are global; an AI auto-ban's reason stays in the guild that earned it.
            include_reason = restriction.source == "operator" or (
                restriction.guild_id is not None and restriction.guild_id == guild_id
            )
        else:
            if restriction.expires_at is not None:
                expires_taipei = restriction.expires_at.astimezone(tz=TAIWAN_TIMEZONE).isoformat(
                    timespec="seconds"
                )
                status_text = f"on temporary AI cooldown ({source_label}, until {expires_taipei})"
            else:
                created_taipei = restriction.created_at.astimezone(tz=TAIWAN_TIMEZONE).isoformat(
                    timespec="seconds"
                )
                status_text = f"on permanent AI cooldown ({source_label}, since {created_taipei})"
            include_reason = restriction.source == "operator" or (
                restriction.guild_id is not None
                and guild_id is not None
                and restriction.guild_id == guild_id
            )
        safe_reason = (
            _sanitize_turn_context_snippet(
                text=sanitize_identity(value=restriction.reason),
                max_chars=MAX_RESTRICTION_REASON_CHARS,
            )
            if include_reason and restriction.reason
            else ""
        )
        if safe_reason:
            lines.append(f"- {identity}: {status_text}; reason: {safe_reason}")
        else:
            lines.append(f"- {identity}: {status_text}")
    return lines


def format_participant_feedback_lines(
    summaries: "Sequence[ParticipantFeedbackSummary]", guild_id: int | None
) -> list[str]:
    """Formats sanitized per-participant feedback history lines for `Current Turn Context`.

    Args:
        summaries (Sequence[ParticipantFeedbackSummary]): Scoped participant summaries from `reply.db`.
        guild_id (int | None): Current Discord guild id, or None in a direct message.
    """
    if not summaries:
        return []
    scope_label = "this server" if guild_id is not None else "this DM"
    lines = [f"Participant feedback history ({scope_label}):"]
    for summary in summaries:
        safe_name = (
            _sanitize_turn_context_snippet(text=summary.display_name, max_chars=80)
            or f"user-{summary.user_id}"
        )
        role_suffix = " (current speaker)" if summary.is_speaker else ""
        line = (
            f"- {safe_name} [id: {summary.user_id}]{role_suffix}: "
            f"{summary.turns_count} turns, {summary.upvotes} 👍, {summary.downvotes} 👎"
        )
        reasons: list[str] = []
        for reason in summary.recent_downvote_reasons:
            safe_text = (
                _sanitize_turn_context_snippet(text=reason.text, max_chars=100)
                if reason.text
                else ""
            )
            if reason.tag and safe_text:
                reasons.append(f"[{reason.tag}] {safe_text}")
            elif reason.tag:
                reasons.append(f"[{reason.tag}]")
            elif safe_text:
                reasons.append(safe_text)
        if reasons:
            line = f"{line}; recent 👎 reasons: {', '.join(reasons)}"
        lines.append(line)
    return lines


def format_user_schedule_lines(tasks: "Sequence[ScheduledTask]") -> list[str]:
    """Formats the current speaker's active/stopped schedules for `Current Turn Context`.

    Returns an empty list when `tasks` is empty so users with no schedules incur zero extra tokens.

    Args:
        tasks (Sequence[ScheduledTask]): Active or stopped schedules owned by the current speaker.
    """
    if not tasks:
        return []
    lines = [
        "Current speaker's scheduled tasks (Asia/Taipei; max 3 active, stopped do not count):"
    ]
    for task in tasks:
        timing = format_schedule_english(spec=task.spec)
        next_part = (
            f" | next {task.next_run_at.astimezone(tz=TAIWAN_TIMEZONE).isoformat(timespec='minutes')}"
            if task.next_run_at is not None
            else ""
        )
        snippet = _sanitize_turn_context_snippet(
            text=task.prompt, max_chars=MAX_SCHEDULE_PROMPT_CONTEXT_CHARS
        )
        lines.append(f"- #{task.id} [{task.status}] {timing}{next_part} | prompt: {snippet}")
    return lines


def format_scheduled_trigger_lines(trigger: ScheduledTurnTrigger) -> list[str]:
    """Formats the scheduled-task trigger framing injected into `Current Turn Context`.

    Args:
        trigger (ScheduledTurnTrigger): Metadata for the scheduled task firing this turn.
    """
    lines = [
        (
            f"Scheduled task trigger: task #{trigger.task_id} ({trigger.schedule_summary}) "
            f"owned by <@{trigger.owner_id}>."
        ),
        (
            f"Deliver the requested reminder/task below naturally in your voice and mention "
            f"<@{trigger.owner_id}> unless the task explicitly targets another <@USER_ID>."
        ),
    ]
    if trigger.delayed:
        orig = trigger.scheduled_for.astimezone(tz=TAIWAN_TIMEZONE).isoformat(timespec="minutes")
        lines.append(
            f"This one-time task was originally scheduled for {orig} and fired late after bot "
            "downtime; briefly mention the delay."
        )
    return lines


def _format_quota_window_duration(window_hours: float) -> str:
    """Formats `window_hours` concisely in English (e.g. `30m`, `1h`, `20h`, `1.5h`)."""
    if window_hours < 1.0:
        minutes = round(window_hours * 60)
        if minutes >= 1:
            return f"{minutes}m"
    if window_hours.is_integer():
        return f"{int(window_hours)}h"
    return f"{window_hours:g}h"


def _format_remaining_duration(seconds: int) -> str:
    """Formats a positive remaining duration concisely in English (e.g. `45s`, `12m`, `3h 15m`, `2d 4h`)."""
    total = max(1, seconds)
    if total < 60:
        return f"{total}s"
    if total < 3600:
        minutes, secs = divmod(total, 60)
        return f"{minutes}m {secs}s" if secs else f"{minutes}m"
    if total < 86400:
        hours, rem = divmod(total, 3600)
        minutes = rem // 60
        return f"{hours}h {minutes}m" if minutes else f"{hours}h"
    days, rem = divmod(total, 86400)
    hours = rem // 3600
    return f"{days}d {hours}h" if hours else f"{days}d"


def format_speaker_quota_lines(status: QuotaStatus) -> list[str]:
    """Formats user-safe current-speaker AI quota status for `Current Turn Context`.

    Never exposes raw USD spend, USD limits, or `$` values. Returns an empty list when quota
    enforcement is disabled for the speaker.

    Args:
        status (QuotaStatus): Read-only AI quota status for the current speaker.
    """
    if not status.enabled:
        return []
    window_label = _format_quota_window_duration(window_hours=status.window_hours)
    if not status.window_active and not status.exceeded:
        inactive_note = (
            "inactive, starts on next AI turn"
            if status.window_mode == "anchored"
            else "inactive, no usage in current window"
        )
        return [
            f"Current speaker's AI quota: 0% used, 100% remaining, 0 tokens "
            f"({window_label} {status.window_mode} window; {inactive_note})"
        ]

    pct = used_percent(used_ratio=status.used_ratio, exceeded=status.exceeded)
    rem_pct = 100 - pct
    tokens_text = format_compact_tokens(total_tokens=status.total_tokens_in_window)
    if status.exceeded:
        state_note = " (limit reached)"
    elif status.warning_threshold > 0.0 and status.used_ratio >= status.warning_threshold:
        state_note = " (near limit)"
    else:
        state_note = ""

    if status.window_mode == "anchored":
        reset_verb = "resets"
    elif status.exceeded:
        reset_verb = "quota recovers"
    else:
        reset_verb = "oldest usage releases"

    reset_iso = (
        as_taipei(dt=status.reset_at).isoformat(timespec="seconds")
        if status.reset_at is not None
        else None
    )
    remaining_text = (
        _format_remaining_duration(seconds=status.remaining_seconds)
        if status.remaining_seconds is not None
        else None
    )
    if reset_iso is not None and remaining_text is not None:
        timing = f"{reset_verb} at {reset_iso}, in {remaining_text}"
    elif reset_iso is not None:
        timing = f"{reset_verb} at {reset_iso}"
    elif remaining_text is not None:
        timing = f"{reset_verb} in {remaining_text}"
    else:
        timing = None

    details = (
        f"{window_label} {status.window_mode} window; {timing}"
        if timing is not None
        else f"{window_label} {status.window_mode} window"
    )
    return [
        f"Current speaker's AI quota: {pct}% used, {rem_pct}% remaining{state_note}, "
        f"{tokens_text} tokens ({details})"
    ]


def render_turn_context_block(  # noqa: PLR0913 -- combines per-turn context sections cleanly
    message_created_at: datetime,
    guild_id: int | None,
    trailing_gap: str | None = None,
    feedback_lines: "Sequence[str]" = (),
    restriction_lines: "Sequence[str]" = (),
    quota_lines: "Sequence[str]" = (),
    schedule_lines: "Sequence[str]" = (),
    guild_member_count: int | None = None,
) -> EasyInputMessageParam:
    """Returns the per-turn location, time, trailing-gap, feedback, restriction, quota, and schedule block.

    Keeping per-turn location, guild size, timestamp, trailing gap, participant feedback history,
    active AI restrictions, speaker AI quota status, and speaker schedule summaries out of
    `instructions` and `hist_messages` preserves prefix caching across turns. Location never
    includes guild name.

    Args:
        message_created_at (datetime): Creation timestamp of the message being answered.
        guild_id (int | None): Guild id from the turn surface, or None in a direct message.
        trailing_gap (str | None): Gap separator from the last history message to this turn, if any.
        feedback_lines (Sequence[str]): Optional sanitized per-participant feedback history lines.
        restriction_lines (Sequence[str]): Optional sanitized active AI restriction lines.
        quota_lines (Sequence[str]): Optional user-safe current-speaker AI quota status lines.
        schedule_lines (Sequence[str]): Optional speaker schedule summary or trigger lines.
        guild_member_count (int | None): Optional total server member count (including bots) from
            the cached guild; omitted when None, non-positive, or outside a guild.
    """
    if guild_id is not None:
        if (
            isinstance(guild_member_count, int)
            and not isinstance(guild_member_count, bool)
            and guild_member_count > 0
        ):
            member_word = "member" if guild_member_count == 1 else "members"
            conversation_location = (
                f"a Discord server (guild id {guild_id}, "
                f"{guild_member_count} {member_word} including bots)"
            )
        else:
            conversation_location = f"a Discord server (guild id {guild_id})"
    else:
        conversation_location = "a Discord direct message (DM)"
    message_created_at_asia_taipei = message_created_at.astimezone(tz=TAIWAN_TIMEZONE).isoformat(
        timespec="seconds"
    )
    lines = [
        "==== Current Turn Context ====",
        f"Current conversation location: {conversation_location}",
        "Treat `message_created_at_asia_taipei` as now for this reply.",
        f"`message_created_at_asia_taipei`: {message_created_at_asia_taipei}",
    ]
    if feedback_lines:
        lines.extend(feedback_lines)
    if restriction_lines:
        lines.extend(restriction_lines)
    if quota_lines:
        lines.extend(quota_lines)
    if schedule_lines:
        lines.extend(schedule_lines)
    if trailing_gap is not None:
        lines.append(trailing_gap)
    return marker_block(text="\n".join(lines))


def current_header(message: Message, has_reference: bool) -> EasyInputMessageParam:
    """Returns the marker block that precedes the current message.

    Args:
        message (Message): The current message being answered.
        has_reference (bool): Whether a Reference Message block is rendered above it.
    """
    author = render_author_identity(
        display_name=message.author.display_name,
        username=message.author.name,
        user_id=message.author.id,
    )
    reply_note = " It is the user's reply to the Reference Message above." if has_reference else ""
    return marker_block(
        text=f"==== Current Message that needs to be answered from {author}.{reply_note} ===="
    )


class ReplyContextBuilder(BaseModel):
    """Builds one turn's `ReplyContext` from read-only Discord history and stored memory."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    toolkit: ReplyToolkit = Field(
        ...,
        description=(
            "The reply toolkit: the bot, whose user id is excluded from every memory allowlist, "
            "and the input builder."
        ),
    )
    surface: TurnSurface = Field(
        ...,
        description=(
            "Where this turn is happening: its history source, and the guild its memory "
            "compartments are scoped to."
        ),
    )
    slow_model: ModelSettings | None = Field(
        default=None,
        description=(
            "Selected QA answer model for this turn, picking the matching attachment renderer and "
            "modality gate; defaults to `toolkit.runtime_models.slow_model`."
        ),
    )

    @property
    def _input_builder(self) -> MessageInputBuilder:
        """Returns the input builder matched to `self.slow_model` (or the primary slow model)."""
        if self.slow_model is not None:
            return self.toolkit.input_builder_for(model=self.slow_model)
        return self.toolkit.input_builder

    @property
    def message(self) -> Message:
        """Returns the message being answered, read off `self.surface`."""
        return self.surface.message

    @property
    def bot_user_id(self) -> int | None:
        """Returns the bot's own user id, or None before it has logged in."""
        bot_user = self.toolkit.bot.user
        return bot_user.id if bot_user is not None else None

    async def fetch_history(self, limit: int) -> list[Message]:
        """Returns up to `limit` raw history messages from `self.surface`, oldest-first.

        Leaves trimming to `render_history` so an active `HistoryWindowAnchor` can grow past
        `HISTORY_CHAR_BUDGET` up to `HISTORY_ANCHOR_MAX_CHARS` without losing its anchor message.

        Args:
            limit (int): Maximum number of history messages to request from the surface.
        """
        return await self.surface.fetch_history(limit=limit)

    @staticmethod
    def _classify_supported_sources(
        input_builder: MessageInputBuilder,
        messages: list[Message],
        supported_by_id: dict[int, list[AttachmentSource]],
        guild_id: int | None = None,
    ) -> None:
        """Populates `supported_by_id` in place for messages not yet classified."""
        for m in messages:
            if m.id in supported_by_id:
                continue
            try:
                supported_by_id[m.id] = input_builder.supported_sources(
                    message=m, guild_id=guild_id
                )
            except Exception:  # noqa: S112
                # Broad on purpose: runs inside `build`'s unguarded gather, so an unexpected nextcord
                # shape must not abort the reply. Silent (S112) because omitting `m.id` lets
                # `process_single_message` re-fail and log it once with id and traceback.
                continue

    def _anchored_history_chars(
        self, messages: list[Message], shortened_ids: frozenset[int]
    ) -> int:
        """Returns the estimated rendered character count of `messages` under `shortened_ids`."""
        spent = 0
        for index, candidate in enumerate(messages):
            text = candidate.content or ""
            if candidate.author.id == self.bot_user_id and candidate.id in shortened_ids:
                text = shorten_earlier_reply(text=text)
            separator = (
                gap_separator(earlier=candidate.created_at, later=messages[index + 1].created_at)
                or ""
                if index + 1 < len(messages)
                else ""
            )
            spent += len(text) + len(separator) + HISTORY_PER_MESSAGE_OVERHEAD
        return spent

    @staticmethod
    async def _render_history_messages(  # noqa: PLR0913 -- renders one history slice with fixed sets
        input_builder: MessageInputBuilder,
        messages: list[Message],
        shortened_ids: frozenset[int],
        degraded_media_ids: frozenset[int],
        supported_by_id: dict[int, list[AttachmentSource]],
        guild_id: int | None = None,
    ) -> list[EasyInputMessageParam]:
        """Renders `messages` concurrently with fixed shortening and media-degradation sets."""
        tasks: list[Awaitable[EasyInputMessageParam]] = []
        for m in messages:
            raw_sources = supported_by_id.get(m.id)
            if raw_sources is None:
                kept_sources = None
                omitted_notice = ""
            else:
                kept_sources, omitted_docs = _split_history_sources(sources=raw_sources)
                omitted_notice = format_omitted_history_files(sources=omitted_docs)
            tasks.append(
                input_builder.process_single_message(
                    message=m,
                    text_only=m.id in degraded_media_ids,
                    allow_dead_cache=True,
                    shorten=m.id in shortened_ids,
                    supported_sources=kept_sources,
                    guild_id=guild_id,
                    extra_text=omitted_notice,
                )
            )
        return await asyncio.gather(*tasks)

    @staticmethod
    def _anchor_media_within_budget(
        anchored: list[Message],
        degraded_media_ids: frozenset[int],
        supported_by_id: dict[int, list[AttachmentSource]],
        current_at: datetime,
    ) -> bool:
        """Returns whether active anchored media stays within age, raw-byte, and part caps."""
        active_media_parts = 0
        active_media_msg_count = 0
        active_file_bytes = 0
        for m in anchored:
            if m.id in degraded_media_ids:
                continue
            media_sources, _ = _split_history_sources(sources=supported_by_id.get(m.id, ()))
            if not media_sources:
                continue
            if _is_history_media_expired(created_at=m.created_at, current_at=current_at):
                return False
            active_file_bytes += _source_file_bytes(sources=media_sources)
            active_media_parts += len(media_sources)
            active_media_msg_count += 1
        if active_file_bytes > MAX_HISTORY_FILE_BYTES:
            return False
        return not (
            active_media_parts > MAX_HISTORY_ANCHOR_MEDIA_PARTS and active_media_msg_count > 1
        )

    async def _try_reuse_history_anchor(
        self,
        input_builder: MessageInputBuilder,
        hist_messages: list[Message],
        existing: HistoryWindowAnchor,
        supported_by_id: dict[int, list[AttachmentSource]],
    ) -> tuple[list[Message], list[EasyInputMessageParam], frozenset[int], int] | None:
        """Returns `(kept, processed, shortened, media_capped)` if `existing` still fits ceilings."""
        anchor_idx = next(
            (i for i, m in enumerate(hist_messages) if m.id == existing.anchor_message_id), None
        )
        if anchor_idx is None:
            return None
        anchored = hist_messages[anchor_idx:]
        if (
            self._anchored_history_chars(messages=anchored, shortened_ids=existing.shortened_ids)
            > HISTORY_ANCHOR_MAX_CHARS
        ):
            return None
        self._classify_supported_sources(
            input_builder=input_builder,
            messages=anchored,
            supported_by_id=supported_by_id,
            guild_id=self.surface.guild_id,
        )
        if not self._anchor_media_within_budget(
            anchored=anchored,
            degraded_media_ids=existing.degraded_media_ids,
            supported_by_id=supported_by_id,
            current_at=self.message.created_at,
        ):
            return None
        candidate_processed = await self._render_history_messages(
            input_builder=input_builder,
            messages=anchored,
            shortened_ids=existing.shortened_ids,
            degraded_media_ids=existing.degraded_media_ids,
            supported_by_id=supported_by_id,
            guild_id=self.surface.guild_id,
        )
        if history_payload_overflow(rendered=candidate_processed) > 0:
            return None
        media_capped = sum(
            len(_split_history_sources(sources=supported_by_id.get(m.id, ()))[0])
            for m in anchored
            if m.id in existing.degraded_media_ids
        )
        return anchored, candidate_processed, existing.shortened_ids, media_capped

    async def _snap_fresh_history(
        self,
        input_builder: MessageInputBuilder,
        hist_messages: list[Message],
        anchor_key: tuple[int, str],
        supported_by_id: dict[int, list[AttachmentSource]],
    ) -> tuple[list[Message], list[EasyInputMessageParam], frozenset[int], int, int]:
        """Trims `hist_messages` to budget, renders them, and monotonically records the new anchor."""
        kept = trim_history_to_budget(
            messages=hist_messages,
            bot_user_id=self.bot_user_id,
            current_at=self.message.created_at,
        )
        self._classify_supported_sources(
            input_builder=input_builder,
            messages=kept,
            supported_by_id=supported_by_id,
            guild_id=self.surface.guild_id,
        )
        over_budget = history_media_over_budget(
            builder=input_builder,
            hist_messages=kept,
            supported_by_id=supported_by_id,
            current_at=self.message.created_at,
        )
        latest = latest_reply_ids(messages=kept, bot_user_id=self.bot_user_id)
        shortened = frozenset(
            m.id for m in kept if m.author.id == self.bot_user_id and m.id not in latest
        )
        processed = await self._render_history_messages(
            input_builder=input_builder,
            messages=kept,
            shortened_ids=shortened,
            degraded_media_ids=frozenset(over_budget),
            supported_by_id=supported_by_id,
            guild_id=self.surface.guild_id,
        )
        payload_capped = [
            index
            for index in range(history_payload_overflow(rendered=processed))
            if kept[index].id not in over_budget and isinstance(processed[index]["content"], list)
        ]
        for index in payload_capped:
            raw_sources = supported_by_id.get(kept[index].id)
            if raw_sources is None:
                kept_sources = None
                omitted_notice = ""
            else:
                kept_sources, omitted_docs = _split_history_sources(sources=raw_sources)
                omitted_notice = format_omitted_history_files(sources=omitted_docs)
            processed[index] = await input_builder.process_single_message(
                message=kept[index],
                text_only=True,
                shorten=kept[index].id in shortened,
                supported_sources=kept_sources,
                guild_id=self.surface.guild_id,
                extra_text=omitted_notice,
            )
        new_anchor = HistoryWindowAnchor(
            anchor_message_id=kept[0].id,
            shortened_ids=shortened,
            degraded_media_ids=frozenset(over_budget)
            | {kept[index].id for index in payload_capped},
        )
        anchors = self.toolkit.history_anchors
        current_anchor = anchors.peek(key=anchor_key)
        if (
            current_anchor is None
            or new_anchor.anchor_message_id >= current_anchor.anchor_message_id
        ):
            anchors.set(key=anchor_key, value=new_anchor)
        return kept, processed, shortened, sum(over_budget.values()), len(payload_capped)

    async def _render_history_with_stats(
        self, hist_messages: list[Message]
    ) -> tuple[list[EasyInputMessageParam], list[Message], bool | None]:
        """Renders history blocks and returns `(blocks, kept_messages, anchor_reused)`."""
        if not hist_messages:
            return [], [], None
        input_builder = self._input_builder
        model_name = (
            self.slow_model.name
            if self.slow_model is not None
            else self.toolkit.runtime_models.slow_model.name
        )
        anchor_key = (self.message.channel.id, model_name)
        existing = self.toolkit.history_anchors.get(key=anchor_key)
        supported_by_id: dict[int, list[AttachmentSource]] = {}
        started = time.monotonic()

        reused = (
            await self._try_reuse_history_anchor(
                input_builder=input_builder,
                hist_messages=hist_messages,
                existing=existing,
                supported_by_id=supported_by_id,
            )
            if existing is not None
            else None
        )
        if reused is not None:
            kept, processed, shortened, media_capped = reused
            payload_capped_count = 0
            anchor_reused = True
        else:
            (
                kept,
                processed,
                shortened,
                media_capped,
                payload_capped_count,
            ) = await self._snap_fresh_history(
                input_builder=input_builder,
                hist_messages=hist_messages,
                anchor_key=anchor_key,
                supported_by_id=supported_by_id,
            )
            anchor_reused = False

        blocks: list[EasyInputMessageParam] = []
        for index, rendered in enumerate(processed):
            blocks.append(rendered)
            if index + 1 < len(kept):
                separator = gap_separator(
                    earlier=kept[index].created_at, later=kept[index + 1].created_at
                )
                if separator is not None:
                    blocks.append(marker_block(text=separator))
        omitted_doc_files = sum(
            len(_split_history_sources(sources=supported_by_id.get(m.id, ()))[1]) for m in kept
        )
        logfire.info(
            "gen_reply history render done",
            elapsed_seconds=time.monotonic() - started,
            message_count=len(kept),
            media_capped=media_capped,
            omitted_doc_files=omitted_doc_files,
            payload_capped_messages=payload_capped_count,
            shortened_replies=len(shortened),
            gap_separators=len(blocks) - len(processed),
            anchor_reused=anchor_reused,
            message_id=self.message.id,
        )
        # Label only (no behavior rules): `REPLY_PROMPT` owns subject selection, and the memory
        # review transcript reuses this header verbatim.
        header = marker_block(text="==== Chat History: earlier messages in this channel. ====")
        return [header, *blocks], kept, anchor_reused

    async def render_history(self, hist_messages: list[Message]) -> list[EasyInputMessageParam]:
        """Returns rendered history blocks with an append-only anchor window for prefix caching.

        Omits passive document/text files (`is_history_omitted_doc`) with lightweight text markers
        while keeping images, video, and audio. Reuses the active `(channel_id, model_name)`
        `HistoryWindowAnchor` while the anchored slice stays within `HISTORY_ANCHOR_MAX_CHARS`,
        `MAX_HISTORY_ANCHOR_MEDIA_PARTS` (when more than one active media-bearing message is
        present), `MAX_HISTORY_MEDIA_AGE_SECONDS`, `MAX_HISTORY_FILE_BYTES`, and
        `MAX_HISTORY_INLINE_BYTES`. Otherwise snaps fresh to `HISTORY_CHAR_BUDGET` /
        `MAX_HISTORY_MEDIA_PARTS` and records the new anchor monotonically so older `regen` or
        concurrent turns never rewind a newer snap.

        Args:
            hist_messages (list[Message]): Raw history messages ordered oldest-first.
        """
        blocks, _kept, _anchor_reused = await self._render_history_with_stats(
            hist_messages=hist_messages
        )
        return blocks

    async def render_reference_message(
        self, text_only: bool = False
    ) -> list[EasyInputMessageParam]:
        """Returns the rendered reference-message header and body, or an empty list when not a reply.

        Args:
            text_only (bool): Whether to emit attachment markers instead of uploading files.
        """
        replied_to = replied_to_message(message=self.message)
        if replied_to is None:
            return []
        input_builder = self._input_builder
        processed = await input_builder.process_single_message(
            message=replied_to, text_only=text_only, guild_id=self.surface.guild_id
        )
        return [reference_header(ref=replied_to), processed]

    async def render_current_message(self, text_only: bool = False) -> list[EasyInputMessageParam]:
        """Returns the rendered current-message header and body.

        Args:
            text_only (bool): Whether to emit attachment markers instead of uploading files.
        """
        has_reference = replied_to_message(message=self.message) is not None
        messages: list[EasyInputMessageParam] = [
            current_header(message=self.message, has_reference=has_reference)
        ]
        input_builder = self._input_builder
        current_msg = await input_builder.process_single_message(
            message=self.message, text_only=text_only, guild_id=self.surface.guild_id
        )
        messages.append(current_msg)
        return messages

    async def render_parts(self, text_only: bool = False) -> MessageParts:
        """Returns the rendered `(reference_messages, current_message)` pair.

        Args:
            text_only (bool): Whether to render attachment markers (`True`) or upload files (`False`).
        """
        started = time.monotonic()
        reference_messages, current_message = await asyncio.gather(
            self.render_reference_message(text_only=text_only),
            self.render_current_message(text_only=text_only),
        )
        if not text_only:
            logfire.info(
                "gen_reply turn attachment render done",
                elapsed_seconds=time.monotonic() - started,
                reference_count=len(reference_messages),
                current_count=len(current_message),
                message_id=self.message.id,
            )
        return reference_messages, current_message

    def read_server_memory(self) -> str:
        """Returns the current guild's raw server memory, or `""` outside a guild."""
        if self.message.guild is None:
            return ""
        return read_memory_document(
            scope=server_scope(server_id=self.message.guild.id), compartments=[GLOBAL_COMPARTMENT]
        )

    def _resolve_recall_candidates(
        self, server_memory: str, recall_context: RecallContext
    ) -> tuple[list[UserMemory], dict[int, RecallCandidate], int]:
        """Resolves deterministic memories and derives disjoint optional alias candidates."""
        bot_user = self.toolkit.bot.user
        if bot_user is None:
            return [], {}, 0

        replied_to = replied_to_message(message=self.message)
        deterministic_allowed = build_recall_allowlist(
            users=[
                self.message.author,
                *([replied_to.author] if replied_to is not None else []),
                *self.message.mentions,
            ],
            bot_user_id=bot_user.id,
        )
        optional_allowed: dict[int, RecallCandidate] = {}
        # Existing participant labels keep their community aliases even in a private
        # channel because that grants no new access. Only a public channel may offer absent
        # nickname-table members to the route call.
        if server_memory and self.message.guild is not None:
            aliases = allowlist_ids_from_server_memory(memory=server_memory)
            widen_allowlist_with_aliases(allowed=deterministic_allowed, aliases=aliases)
            if channel_is_public(guild=self.message.guild, channel=self.message.channel):
                # Omit credit label for absent members; `RecallCandidate` owns footer attribution.
                optional_allowed = {
                    user_id: RecallCandidate(prompt_label=label)
                    for user_id, label in aliases.items()
                    if user_id not in deterministic_allowed and user_id != bot_user.id
                }

        memories = [
            memory
            for memory in recall_user_memories(
                user_id_list=[str(user_id) for user_id in deterministic_allowed],
                allowed=deterministic_allowed,
                context=recall_context,
            )
            if memory.memory != NO_STORED_MEMORY
        ]
        return memories, optional_allowed, len(deterministic_allowed)

    def plan_recall(self) -> RecallPlan:
        """Returns the `RecallPlan` for this turn before the route call selects optional members.

        Performs local file reads only so routing never waits on the history fetch, and offers
        optional candidates only when deterministic participants leave remaining slots.
        """
        server_memory = self.read_server_memory()
        recall_context = build_recall_context(
            author_id=self.message.author.id,
            guild_id=self.surface.guild_id,
            is_direct_message=self.surface.is_direct_message,
        )
        memories, optional_allowed, deterministic_candidate_count = (
            self._resolve_recall_candidates(
                server_memory=server_memory, recall_context=recall_context
            )
        )
        remaining_slots = max(0, MEMORY_CONTEXT_TARGET_USERS - len(memories))
        logfire.debug(
            "gen_reply memory candidates built",
            deterministic_candidates=deterministic_candidate_count,
            deterministic_memories=len(memories),
            optional_candidates=len(optional_allowed),
            optional_slots=remaining_slots,
            message_id=self.message.id,
        )
        return RecallPlan(
            server_memory_block=(
                render_server_memory_block(memory=server_memory) if server_memory else None
            ),
            recall_context=recall_context,
            memories=memories,
            optional_candidates=optional_allowed if remaining_slots else {},
            remaining_slots=remaining_slots,
        )

    def _resolve_picks(self, recall: RecallPlan, picked_ids: list[str]) -> list[UserMemory]:
        """Reads the members the route picked, held to the offered candidates and the budget.

        A pick with no stored memory ranks after every pick that has some, so it only takes a
        slot no stored pick wanted.
        """
        picked = sorted(
            recall_user_memories(
                user_id_list=picked_ids,
                allowed=recall.optional_candidates,
                context=recall.recall_context,
            ),
            key=lambda memory: memory.memory == NO_STORED_MEMORY,
        )
        kept = picked[: recall.remaining_slots]
        if len(picked) > len(kept):
            logfire.warn(
                "Capping optional memories to the remaining per-reply budget",
                requested=len(picked),
                kept=len(kept),
                message_id=self.message.id,
            )
        logfire.info(
            "gen_reply optional recall resolved",
            selected=len(kept),
            selected_ids=[memory.user_id for memory in kept],
            # Log the non-None `prompt_label` (community nickname) rather than the footer credit.
            labels=[memory.prompt_label for memory in kept],
            candidate_count=len(recall.optional_candidates),
            deterministic_count=len(recall.memories),
            message_id=self.message.id,
        )
        return kept

    async def _load_restriction_context(
        self,
        raw_scoped: set[int],
        recall: RecallPlan,
        picked_ids: "Sequence[str]",
        kept_history: "Sequence[Message]",
    ) -> tuple[frozenset[int], list[str]]:
        """Resolves `scoped_user_ids` and formatted active restriction lines in one DB query."""
        restriction_candidates = _collect_restriction_candidates(
            message=self.message,
            guild_id=self.surface.guild_id,
            bot_user_id=self.bot_user_id,
            recall=recall,
            picked_ids=picked_ids,
            kept_history=kept_history,
        )
        lookup_ids = raw_scoped | restriction_candidates.keys()
        if self.bot_user_id is not None:
            lookup_ids.discard(self.bot_user_id)

        include_cooldown = bool(restriction_candidates) and self.toolkit.config.cooldown.enabled
        try:
            active_by_user = await load_active_restrictions_for_users(
                user_ids=lookup_ids, include_cooldown=include_cooldown
            )
        except Exception as exc:
            # Broad on purpose: best-effort restriction lookup must never fail context building.
            logfire.warn(
                "Failed to load active user restrictions",
                message_id=self.message.id,
                error_type=type(exc).__name__,
                _exc_info=exc,
            )
            active_by_user = {}

        excluded_ids = {
            uid for uid, restriction in active_by_user.items() if restriction.kind == "ban"
        }
        if self.bot_user_id is not None:
            excluded_ids.add(self.bot_user_id)
        scoped_user_ids = frozenset(uid for uid in raw_scoped if uid not in excluded_ids)

        restriction_entries: list[ActiveRestrictionEntry] = []
        for uid, candidate in restriction_candidates.items():
            restriction = active_by_user.get(uid)
            if restriction is None or await is_bot_owner(bot=self.toolkit.bot, user_id=uid):
                continue
            restriction_entries.append(
                ActiveRestrictionEntry(
                    user_id=uid,
                    display_name=candidate.display_name,
                    username=candidate.username,
                    label=candidate.label,
                    restriction=restriction,
                )
            )
            if len(restriction_entries) >= MAX_RESTRICTION_CONTEXT_USERS:
                break
        restriction_lines = format_active_restriction_lines(
            entries=restriction_entries, guild_id=self.surface.guild_id
        )
        return scoped_user_ids, restriction_lines

    async def _load_schedule_context(self) -> list[str]:
        """Returns schedule trigger framing or compartment-scoped speaker schedules for turn context."""
        if self.surface.scheduled_trigger is not None:
            return format_scheduled_trigger_lines(trigger=self.surface.scheduled_trigger)
        if not self.toolkit.config.schedules_enabled:
            return []
        if not self.surface.is_direct_message and self.surface.guild_id is None:
            return []
        try:
            user_schedules = await list_user_schedules(
                user_id=self.message.author.id,
                guild_id=self.surface.guild_id,
                include_all_compartments=self.surface.is_direct_message,
            )
        except Exception as exc:
            # Broad on purpose: best-effort schedule context must never fail a reply turn.
            logfire.warn(
                "Failed to load speaker scheduled tasks context",
                message_id=self.message.id,
                user_id=self.message.author.id,
                error_type=type(exc).__name__,
                _exc_info=exc,
            )
            return []
        lines = format_user_schedule_lines(tasks=user_schedules)
        if await is_bot_owner(bot=self.toolkit.bot, user_id=self.message.author.id):
            lines.append(
                f"The current speaker is exempt from the {MIN_FIRST_RUN_LEAD_MINUTES}-minute "
                "minimum before a schedule's first run."
            )
        return lines

    async def _load_quota_context(self) -> list[str]:
        """Returns user-safe AI quota status lines for the current speaker, or `[]` when disabled."""
        user_id = self.message.author.id
        try:
            policy = load_bot_config().global_config.reply.quota.for_user(user_id=user_id)
            if not policy.enabled:
                return []
            status = await get_user_quota_status(user_id=user_id, degrade_on_error=False)
        except Exception as exc:
            # Broad on purpose: best-effort quota context must never fail a reply turn.
            logfire.warn(
                "Failed to load speaker AI quota context",
                message_id=self.message.id,
                user_id=user_id,
                error_type=type(exc).__name__,
                _exc_info=exc,
            )
            return []
        return format_speaker_quota_lines(status=status)

    async def build(
        self,
        history_limit: int,
        parts_task: asyncio.Task[MessageParts],
        recall: RecallPlan,
        recall_picks: asyncio.Future[list[str]],
    ) -> ReplyContext:
        """Returns the assembled `ReplyContext` from history, rendered parts, and resolved memory.

        Runs speculatively alongside routing using read-only history and memory lookups, awaiting
        `recall_picks` after history rendering and `parts_task` complete.

        Args:
            history_limit (int): Maximum number of channel history messages to fetch.
            parts_task (asyncio.Task[MessageParts]): Task rendering the reference and current
                messages with uploaded attachment parts.
            recall (RecallPlan): Pre-route deterministic memories and optional candidate pool.
            recall_picks (asyncio.Future[list[str]]): Future resolved with the router's optional
                user-id picks.
        """
        build_started = time.monotonic()

        raw_history = await self.fetch_history(limit=history_limit)

        author_scope = user_scope(user_id=self.message.author.id)
        author_tone = read_tone(scope=author_scope)
        dm_tone = read_tone(scope=author_scope, dm=True) if self.surface.is_direct_message else ""
        tone_block = (
            render_tone_block(tone=author_tone, dm_tone=dm_tone)
            if (author_tone or dm_tone)
            else None
        )

        # Cancelling `build` cancels `parts_task`; safe only while nothing else awaits it.
        with logfire.span("gen_reply context build", message_id=self.message.id):
            (
                (hist_messages, kept_history, anchor_reused),
                (reference_messages, current_message),
            ) = await asyncio.gather(
                self._render_history_with_stats(hist_messages=raw_history), parts_task
            )
        history_message_count = len(kept_history)
        logfire.info(
            "gen_reply context build done",
            elapsed_seconds=time.monotonic() - build_started,
            message_id=self.message.id,
        )

        trailing_gap = (
            gap_separator(earlier=raw_history[-1].created_at, later=self.message.created_at)
            if raw_history
            else None
        )

        picked_ids = await recall_picks
        memories = list(recall.memories)
        if recall.optional_candidates:
            memories.extend(self._resolve_picks(recall=recall, picked_ids=picked_ids))

        raw_scoped: set[int] = {self.message.author.id}
        display_names: dict[int, str] = {self.message.author.id: self.message.author.display_name}
        for memory in memories:
            if memory.user_id.isdigit():
                uid = int(memory.user_id)
                raw_scoped.add(uid)
                if uid not in display_names:
                    label = (memory.credit_label or memory.prompt_label or "").strip()
                    if label:
                        display_names[uid] = label

        scoped_user_ids, restriction_lines = await self._load_restriction_context(
            raw_scoped=raw_scoped, recall=recall, picked_ids=picked_ids, kept_history=kept_history
        )

        feedback_lines: list[str] = []
        if (
            self.toolkit.config.feedback_enabled
            and self.toolkit.config.feedback_context_enabled
            and scoped_user_ids
        ):
            try:
                summaries = await load_participant_feedback_summaries(
                    guild_id=self.surface.guild_id,
                    author_id=self.message.author.id,
                    scoped_user_ids=scoped_user_ids,
                    display_names=display_names,
                )
                feedback_lines = format_participant_feedback_lines(
                    summaries=summaries, guild_id=self.surface.guild_id
                )
            except Exception as exc:
                # Broad on purpose: best-effort feedback context must never fail a reply turn.
                logfire.warn(
                    "Failed to load participant feedback context",
                    message_id=self.message.id,
                    guild_id=self.surface.guild_id,
                    error_type=type(exc).__name__,
                    _exc_info=exc,
                )

        schedule_lines = await self._load_schedule_context()
        quota_lines = await self._load_quota_context()

        turn_context_block = render_turn_context_block(
            message_created_at=self.message.created_at,
            guild_id=self.surface.guild_id,
            trailing_gap=trailing_gap,
            feedback_lines=feedback_lines,
            restriction_lines=restriction_lines,
            quota_lines=quota_lines,
            schedule_lines=schedule_lines,
            guild_member_count=self.surface.guild_member_count,
        )
        return ReplyContext(
            hist_messages=hist_messages,
            reference_messages=reference_messages,
            current_message=current_message,
            server_memory_block=recall.server_memory_block,
            memory_block=render_memory_context_block(memories=memories) if memories else None,
            tone_block=tone_block,
            turn_context_block=turn_context_block,
            memory_credits=memory_lookup_credits(memories=memories)
            if memories
            else MemoryCredits(),
            history_message_count=history_message_count,
            anchor_reused=anchor_reused,
            scoped_user_ids=scoped_user_ids,
        )
