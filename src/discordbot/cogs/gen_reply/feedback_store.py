"""Reply turn snapshots and user feedback stored in `data/database/reply.db`.

Owns its own `Base` metadata on `reply.db` and omits `from __future__ import annotations` so
SQLAlchemy resolves `Mapped[datetime]` at class-build time without ruff's TC rules hiding
`datetime` under `TYPE_CHECKING`.
"""

import json
from typing import Literal
from datetime import datetime
from contextlib import AbstractAsyncContextManager
from collections.abc import Mapping, Sequence

from pydantic import Field, BaseModel
from sqlalchemy import (
    Text,
    Float,
    Index,
    Boolean,
    Integer,
    DateTime,
    ForeignKey,
    or_,
    and_,
    func,
    select,
    update,
)
from sqlalchemy.orm import Mapped, DeclarativeBase, mapped_column
from sqlalchemy.ext.asyncio import AsyncSession

from discordbot.utils.timezone import database_now as _database_now
from discordbot.utils.reply_users import upsert_reply_user_in_session
from discordbot.utils.sqlite_config import open_reply_session

FeedbackVote = Literal["up", "down"]
DownvoteReasonTag = Literal["off_topic", "inaccurate", "tone", "verbose", "other"]
FeedbackReasonTag = DownvoteReasonTag | Literal["regen"]
ReplyRoute = Literal["QA", "IMAGE", "VIDEO"]
ReplySurface = Literal["gateway", "scheduled"]
FeedbackAction = Literal["set", "change", "clear"]
FAILURE_ERROR_MESSAGE_MAX_CHARS = 1000


class Base(DeclarativeBase):
    """Base class for the reply-turn snapshot and feedback models."""


class ReplyTurnRow(Base):
    """Snapshot of one finalized bot reply, keyed by the message holding its feedback buttons."""

    __tablename__ = "reply_turn"

    reply_message_id: Mapped[int] = mapped_column(Integer, primary_key=True)
    source_message_id: Mapped[int] = mapped_column(Integer, nullable=False)
    guild_id: Mapped[int | None] = mapped_column(Integer, nullable=True)
    channel_id: Mapped[int] = mapped_column(Integer, nullable=False)
    author_id: Mapped[int] = mapped_column(Integer, nullable=False)
    author_name: Mapped[str | None] = mapped_column(Text, nullable=True)
    author_display_name: Mapped[str | None] = mapped_column(Text, nullable=True)
    surface: Mapped[str] = mapped_column(Text, nullable=False)
    route: Mapped[str] = mapped_column(Text, nullable=False)
    model: Mapped[str] = mapped_column(Text, nullable=False)
    effort: Mapped[str] = mapped_column(Text, nullable=False)
    backend: Mapped[str] = mapped_column(Text, nullable=False)
    question: Mapped[str] = mapped_column(Text, nullable=False)
    answer: Mapped[str] = mapped_column(Text, nullable=False)
    regen_of_reply_message_id: Mapped[int | None] = mapped_column(
        Integer,
        ForeignKey(
            "reply_turn.reply_message_id",
            name="fk_reply_turn_regen_of_reply_message_id",
            ondelete="SET NULL",
        ),
        nullable=True,
    )
    reply_message_ids: Mapped[str | None] = mapped_column(Text, nullable=True)
    answer_seconds: Mapped[float | None] = mapped_column(Float, nullable=True)
    requested_model: Mapped[str | None] = mapped_column(Text, nullable=True)
    streaming: Mapped[bool | None] = mapped_column(Boolean, nullable=True)
    input_tokens: Mapped[int | None] = mapped_column(Integer, nullable=True)
    output_tokens: Mapped[int | None] = mapped_column(Integer, nullable=True)
    cached_tokens: Mapped[int | None] = mapped_column(Integer, nullable=True)
    cache_write_tokens: Mapped[int | None] = mapped_column(Integer, nullable=True)
    cost_usd: Mapped[float | None] = mapped_column(Float, nullable=True)
    first_reasoning_seconds: Mapped[float | None] = mapped_column(Float, nullable=True)
    first_token_seconds: Mapped[float | None] = mapped_column(Float, nullable=True)
    reasoning_chars: Mapped[int | None] = mapped_column(Integer, nullable=True)
    history_count: Mapped[int | None] = mapped_column(Integer, nullable=True)
    anchor_reused: Mapped[bool | None] = mapped_column(Boolean, nullable=True)
    media_parts: Mapped[int | None] = mapped_column(Integer, nullable=True)
    link_blocks: Mapped[int | None] = mapped_column(Integer, nullable=True)
    has_server_memory: Mapped[bool | None] = mapped_column(Boolean, nullable=True)
    has_user_memory: Mapped[bool | None] = mapped_column(Boolean, nullable=True)
    has_tone: Mapped[bool | None] = mapped_column(Boolean, nullable=True)
    memory_users_count: Mapped[int | None] = mapped_column(Integer, nullable=True)
    web_search_queries: Mapped[int | None] = mapped_column(Integer, nullable=True)
    url_fetches: Mapped[int | None] = mapped_column(Integer, nullable=True)
    url_citations: Mapped[int | None] = mapped_column(Integer, nullable=True)
    inline_voice: Mapped[bool | None] = mapped_column(Boolean, nullable=True)
    inline_images: Mapped[int | None] = mapped_column(Integer, nullable=True)
    inline_music: Mapped[bool | None] = mapped_column(Boolean, nullable=True)
    inline_video: Mapped[bool | None] = mapped_column(Boolean, nullable=True)
    inline_research: Mapped[bool | None] = mapped_column(Boolean, nullable=True)
    selected_tools: Mapped[str | None] = mapped_column(Text, nullable=True)
    triage_model: Mapped[str | None] = mapped_column(Text, nullable=True)
    triage_seconds: Mapped[float | None] = mapped_column(Float, nullable=True)
    triage_fallback: Mapped[bool | None] = mapped_column(Boolean, nullable=True)
    watch_video: Mapped[bool | None] = mapped_column(Boolean, nullable=True)
    link_context_sources: Mapped[str | None] = mapped_column(Text, nullable=True)
    recall_user_ids: Mapped[str | None] = mapped_column(Text, nullable=True)
    pre_answer_seconds: Mapped[float | None] = mapped_column(Float, nullable=True)
    cited_domains: Mapped[str | None] = mapped_column(Text, nullable=True)
    inline_memory_writes: Mapped[int | None] = mapped_column(Integer, nullable=True)
    inline_memory_forgets: Mapped[int | None] = mapped_column(Integer, nullable=True)
    inline_cooldown: Mapped[bool | None] = mapped_column(Boolean, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_database_now)

    __table_args__ = (
        Index("ix_reply_turn_source_message_id", "source_message_id"),
        Index("ix_reply_turn_model_created_at", "model", "created_at"),
        Index("ix_reply_turn_regen_of_reply_message_id", "regen_of_reply_message_id", unique=True),
        Index("ix_reply_turn_author_created_at", "author_id", "created_at"),
        Index("ix_reply_turn_channel_created_at", "channel_id", "created_at"),
    )


class ReplyFeedbackRow(Base):
    """One user's current feedback vote (and optional downvote reason) on a finalized reply."""

    __tablename__ = "reply_feedback"

    reply_message_id: Mapped[int] = mapped_column(
        Integer, ForeignKey("reply_turn.reply_message_id", ondelete="CASCADE"), primary_key=True
    )
    user_id: Mapped[int] = mapped_column(Integer, primary_key=True)
    user_name: Mapped[str] = mapped_column(Text, nullable=False)
    user_display_name: Mapped[str | None] = mapped_column(Text, nullable=True)
    vote: Mapped[str] = mapped_column(Text, nullable=False)
    reason_tag: Mapped[str | None] = mapped_column(Text, nullable=True)
    reason_text: Mapped[str | None] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_database_now)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_database_now)


class ReplyFailureRow(Base):
    """One unhandled turn failure captured in `reply.db` for error-rate and outage diagnostics."""

    __tablename__ = "reply_failure"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    source_message_id: Mapped[int] = mapped_column(Integer, nullable=False)
    guild_id: Mapped[int | None] = mapped_column(Integer, nullable=True)
    channel_id: Mapped[int] = mapped_column(Integer, nullable=False)
    author_id: Mapped[int] = mapped_column(Integer, nullable=False)
    author_name: Mapped[str | None] = mapped_column(Text, nullable=True)
    author_display_name: Mapped[str | None] = mapped_column(Text, nullable=True)
    surface: Mapped[str] = mapped_column(Text, nullable=False)
    route: Mapped[str | None] = mapped_column(Text, nullable=True)
    model: Mapped[str | None] = mapped_column(Text, nullable=True)
    effort: Mapped[str | None] = mapped_column(Text, nullable=True)
    backend: Mapped[str | None] = mapped_column(Text, nullable=True)
    streaming: Mapped[bool] = mapped_column(Boolean, nullable=False)
    selected_tools: Mapped[str | None] = mapped_column(Text, nullable=True)
    error_type: Mapped[str] = mapped_column(Text, nullable=False)
    status_code: Mapped[int | None] = mapped_column(Integer, nullable=True)
    error_message: Mapped[str] = mapped_column(Text, nullable=False)
    elapsed_seconds: Mapped[float] = mapped_column(Float, nullable=False)
    had_reasoning: Mapped[bool] = mapped_column(Boolean, nullable=False)
    had_content: Mapped[bool] = mapped_column(Boolean, nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_database_now)

    __table_args__ = (
        Index("ix_reply_failure_created_at", "created_at"),
        Index("ix_reply_failure_source_message_id", "source_message_id"),
        Index("ix_reply_failure_author_created_at", "author_id", "created_at"),
    )


class FeedbackVoteLookup(BaseModel):
    """Read-only lookup of a reply turn's author and one voter's current vote before acking."""

    author_id: int = Field(..., description="Discord user id who originally asked the prompt.")
    existing_vote: FeedbackVote | None = Field(
        default=None, description="Voter's existing vote on this reply, or None if not yet rated."
    )


class DownvoteReasonExcerpt(BaseModel):
    """One explicit downvote reason entry surfaced in per-participant feedback history."""

    tag: str | None = Field(
        default=None, description="Optional explicit downvote reason tag (never `regen`)."
    )
    text: str | None = Field(
        default=None, description="Optional raw free-text downvote reason supplied by the user."
    )


class ParticipantFeedbackSummary(BaseModel):
    """Per-participant turn and explicit feedback totals scoped to one guild or DM."""

    user_id: int = Field(..., description="Discord user id of the participant.")
    display_name: str = Field(
        ..., description="Best available display name for the participant in this scope."
    )
    is_speaker: bool = Field(
        ..., description="Whether this participant is the current turn's speaker."
    )
    turns_count: int = Field(
        default=0, ge=0, description="Number of recorded AI reply turns authored by this user."
    )
    upvotes: int = Field(
        default=0, ge=0, description="Explicit thumbs-up votes cast by this user in scope."
    )
    downvotes: int = Field(
        default=0,
        ge=0,
        description="Explicit thumbs-down votes cast by this user in scope (excluding `regen`).",
    )
    recent_downvote_reasons: tuple[DownvoteReasonExcerpt, ...] = Field(
        default=(),
        description="Most recent explicit downvote reasons (up to 3 for speaker, 2 for others).",
    )


class FeedbackVoteResult(BaseModel):
    """Outcome of pressing thumbs-up or thumbs-down on a reply."""

    action: FeedbackAction = Field(
        ..., description="Whether the press created, switched, or cleared the user's vote."
    )
    vote: FeedbackVote | None = Field(
        ..., description="The user's resulting vote, or None when cleared."
    )
    source_message_id: int = Field(
        ..., description="Triggering Discord message or interaction id for log correlation."
    )
    model: str = Field(..., description="Actual model recorded on the reply turn.")
    effort: str = Field(..., description="Reasoning effort recorded on the reply turn.")
    route: str = Field(..., description="Pipeline route recorded on the reply turn.")
    is_asker: bool = Field(
        ..., description="Whether the voter is the original author of the prompt."
    )


class FeedbackReasonResult(BaseModel):
    """Outcome of selecting a downvote reason tag or submitting free-text reason details."""

    updated: bool = Field(
        ..., description="False when the user no longer holds an active downvote on this reply."
    )
    reason_tag: DownvoteReasonTag | None = Field(
        default=None, description="Resulting reason tag on the downvote row, or None when cleared."
    )
    reason_text: str | None = Field(
        default=None, description="Resulting free-text detail for `other`, or None."
    )
    source_message_id: int | None = Field(
        default=None, description="Triggering Discord message id when the turn exists."
    )
    model: str | None = Field(
        default=None, description="Actual model recorded on the reply turn, when found."
    )
    effort: str | None = Field(
        default=None, description="Reasoning effort recorded on the reply turn, when found."
    )
    route: str | None = Field(
        default=None, description="Pipeline route recorded on the reply turn, when found."
    )
    is_asker: bool = Field(
        default=False, description="Whether the voter is the original author of the prompt."
    )


class RegenChainState(BaseModel):
    """Target turn metadata and ancestry state for one regeneration check."""

    reply_message_id: int = Field(
        ..., description="Discord message id of the reply targeted for regeneration."
    )
    source_message_id: int = Field(
        ..., description="Triggering Discord source message id to re-answer."
    )
    channel_id: int = Field(..., description="Discord channel id where the reply lives.")
    author_id: int = Field(..., description="Discord user id who originally asked the prompt.")
    surface: str = Field(
        ..., description="Surface that ran the turn (`gateway`, `scheduled`, or historical `ask`)."
    )
    route: str = Field(..., description="Pipeline route (`QA`, `IMAGE`, or `VIDEO`).")
    effort: str = Field(..., description="Reasoning effort recorded on the reply turn.")
    reply_message_ids: str | None = Field(
        default=None, description="JSON-encoded list of Discord chunk message ids for this reply."
    )
    already_regenerated: bool = Field(
        ..., description="Whether another `reply_turn` row already regenerates this reply."
    )
    chain_depth: int = Field(
        ..., description="Number of ancestor turns before this reply in its regen chain."
    )
    tried_models: tuple[str, ...] = Field(
        ..., description="Models already tried across this reply and its regen ancestors."
    )


class ReplyTurnTelemetry(BaseModel):
    """Optional per-turn AI usage, latency, context, tool-use, and inline-media telemetry."""

    requested_model: str | None = Field(
        default=None, description="Model requested before any proxy fallback."
    )
    streaming: bool | None = Field(
        default=None, description="Whether the reply streamed from the model."
    )
    input_tokens: int | None = Field(
        default=None, description="Billed input tokens reported by the model."
    )
    output_tokens: int | None = Field(
        default=None, description="Billed output tokens reported by the model."
    )
    cached_tokens: int | None = Field(
        default=None, description="Cached input read tokens reported by the model."
    )
    cache_write_tokens: int | None = Field(
        default=None, description="Cache-creation input tokens reported by the model."
    )
    cost_usd: float | None = Field(
        default=None,
        description="Estimated USD cost for this turn's primary answer or media generation call.",
    )
    first_reasoning_seconds: float | None = Field(
        default=None, description="Seconds from answer dispatch to the first reasoning delta."
    )
    first_token_seconds: float | None = Field(
        default=None, description="Seconds from answer dispatch to the first content delta."
    )
    reasoning_chars: int | None = Field(
        default=None, description="Character count of accumulated reasoning-summary text."
    )
    history_count: int | None = Field(
        default=None, description="Discord history messages included in the context window."
    )
    anchor_reused: bool | None = Field(
        default=None, description="Whether the history prefix-cache anchor was reused."
    )
    media_parts: int | None = Field(
        default=None, description="Count of input_file and input_image parts in the request."
    )
    link_blocks: int | None = Field(
        default=None, description="Count of rendered linked-post context blocks."
    )
    has_server_memory: bool | None = Field(
        default=None, description="Whether server memory was injected into the turn."
    )
    has_user_memory: bool | None = Field(
        default=None, description="Whether user memory was injected into the turn."
    )
    has_tone: bool | None = Field(
        default=None, description="Whether an author tone block was injected into the turn."
    )
    memory_users_count: int | None = Field(
        default=None, description="Number of users whose memory was credited on this turn."
    )
    web_search_queries: int | None = Field(
        default=None, description="Number of web search queries issued by the model."
    )
    url_fetches: int | None = Field(
        default=None, description="Number of URL fetches issued by the model."
    )
    url_citations: int | None = Field(
        default=None, description="Number of URL citations returned by the model."
    )
    inline_voice: bool | None = Field(
        default=None, description="Whether an inline voice clip was requested."
    )
    inline_images: int | None = Field(
        default=None, description="Count of inline images requested."
    )
    inline_music: bool | None = Field(
        default=None, description="Whether an inline music clip was requested."
    )
    inline_video: bool | None = Field(
        default=None, description="Whether an inline video clip was requested."
    )
    inline_research: bool | None = Field(
        default=None, description="Whether an inline deep-research launch was triggered."
    )
    selected_tools: str | None = Field(
        default=None,
        description=(
            "JSON array string of normalized tool names offered on this QA turn, or None on "
            "non-QA routes."
        ),
    )
    triage_model: str | None = Field(
        default=None, description="Model name that ran the triage call for this turn."
    )
    triage_seconds: float | None = Field(
        default=None, description="Elapsed seconds spent in the triage call."
    )
    triage_fallback: bool | None = Field(
        default=None,
        description=(
            "True when triage fell back to default QA on empty, parse, or retryable API error, "
            "False on normal triage."
        ),
    )
    watch_video: bool | None = Field(
        default=None, description="Triage `watch_video` decision for linked YouTube playback."
    )
    link_context_sources: str | None = Field(
        default=None, description="JSON array string of triage-selected link context sources."
    )
    recall_user_ids: str | None = Field(
        default=None, description="JSON array string of triage-selected oblique-recall user ids."
    )
    pre_answer_seconds: float | None = Field(
        default=None,
        description="Elapsed seconds from pipeline start to answer or media dispatch.",
    )
    cited_domains: str | None = Field(
        default=None,
        description="JSON array string of unique cited domains when reported by the backend.",
    )
    inline_memory_writes: int | None = Field(
        default=None,
        description="Count of personal plus eligible-server memory write notes emitted in the reply.",
    )
    inline_memory_forgets: int | None = Field(
        default=None, description="Count of forget-memory notes emitted in the reply."
    )
    inline_cooldown: bool | None = Field(
        default=None,
        description="Whether `cooldown.enabled` was active and a `<cooldown>` marker was emitted.",
    )


def parse_reply_message_ids(raw: str | None, fallback_id: int) -> list[int]:
    """Returns ordered, deduplicated chunk message ids decoded from `raw`, falling back to `fallback_id`."""
    if not raw:
        return [fallback_id]
    try:
        parsed = json.loads(s=raw)
    except ValueError:
        return [fallback_id]
    if not isinstance(parsed, list):
        return [fallback_id]
    ids: list[int] = []
    for item in parsed:
        if isinstance(item, int) and not isinstance(item, bool) and item not in ids:
            ids.append(item)
    if not ids:
        return [fallback_id]
    if fallback_id not in ids:
        ids.append(fallback_id)
    return ids


def open_session() -> AbstractAsyncContextManager[AsyncSession]:
    """Returns an async session context manager on the shared `reply.db` engine."""
    return open_reply_session()


async def record_reply_turn(  # noqa: PLR0913 -- one snapshot row's columns are all per-turn inputs
    reply_message_id: int,
    source_message_id: int,
    guild_id: int | None,
    channel_id: int,
    author_id: int,
    surface: ReplySurface,
    route: ReplyRoute,
    model: str,
    effort: str,
    backend: str,
    question: str,
    answer: str,
    author_name: str | None = None,
    author_display_name: str | None = None,
    author_global_name: str | None = None,
    author_avatar_url: str | None = None,
    reply_message_ids: Sequence[int] | None = None,
    regen_of_reply_message_id: int | None = None,
    answer_seconds: float | None = None,
    telemetry: ReplyTurnTelemetry | None = None,
) -> None:
    """Persists one finalized reply snapshot, updating in place if the reply id already exists.

    Args:
        reply_message_id (int): Discord message id carrying the feedback buttons.
        source_message_id (int): Triggering Discord message id.
        guild_id (int | None): Guild id from the turn surface, or None in a DM.
        channel_id (int): Channel id where the turn ran.
        author_id (int): Discord user id who asked the prompt.
        surface (ReplySurface): `"gateway"` or `"scheduled"`.
        route (ReplyRoute): `"QA"`, `"IMAGE"`, or `"VIDEO"`.
        model (str): Actual model name (post-fallback for QA; media generator for IMAGE/VIDEO).
        effort (str): Reasoning effort string, or empty for non-reasoning media routes.
        backend (str): Backend label (`"responses"` or `"interactions"`).
        question (str): Snapshot of the user's request text.
        answer (str): Snapshot of the finalized reply text without the usage footer.
        author_name (str | None): Write-time username of the prompt author, if available.
        author_display_name (str | None): Write-time display name or guild nick of the author.
        author_global_name (str | None): Write-time global display name of the author, if available.
        author_avatar_url (str | None): Write-time global or default avatar URL of the author.
        reply_message_ids (Sequence[int] | None): Ordered Discord chunk message ids for this reply.
        regen_of_reply_message_id (int | None): Parent reply message id replaced by this regen turn.
        answer_seconds (float | None): Total answer/media generation latency in seconds, if measured.
        telemetry (ReplyTurnTelemetry | None): Optional per-turn usage, latency, and context metrics.
    """
    serialized_ids = json.dumps(obj=list(reply_message_ids)) if reply_message_ids else None
    metrics = telemetry or ReplyTurnTelemetry()
    now = _database_now()
    async with open_session() as session, session.begin():
        await session.merge(
            instance=ReplyTurnRow(
                reply_message_id=reply_message_id,
                source_message_id=source_message_id,
                guild_id=guild_id,
                channel_id=channel_id,
                author_id=author_id,
                author_name=author_name,
                author_display_name=author_display_name,
                surface=surface,
                route=route,
                model=model,
                effort=effort,
                backend=backend,
                question=question,
                answer=answer,
                regen_of_reply_message_id=regen_of_reply_message_id,
                reply_message_ids=serialized_ids,
                answer_seconds=answer_seconds,
                requested_model=metrics.requested_model,
                streaming=metrics.streaming,
                input_tokens=metrics.input_tokens,
                output_tokens=metrics.output_tokens,
                cached_tokens=metrics.cached_tokens,
                cache_write_tokens=metrics.cache_write_tokens,
                cost_usd=metrics.cost_usd,
                first_reasoning_seconds=metrics.first_reasoning_seconds,
                first_token_seconds=metrics.first_token_seconds,
                reasoning_chars=metrics.reasoning_chars,
                history_count=metrics.history_count,
                anchor_reused=metrics.anchor_reused,
                media_parts=metrics.media_parts,
                link_blocks=metrics.link_blocks,
                has_server_memory=metrics.has_server_memory,
                has_user_memory=metrics.has_user_memory,
                has_tone=metrics.has_tone,
                memory_users_count=metrics.memory_users_count,
                web_search_queries=metrics.web_search_queries,
                url_fetches=metrics.url_fetches,
                url_citations=metrics.url_citations,
                inline_voice=metrics.inline_voice,
                inline_images=metrics.inline_images,
                inline_music=metrics.inline_music,
                inline_video=metrics.inline_video,
                inline_research=metrics.inline_research,
                selected_tools=metrics.selected_tools,
                triage_model=metrics.triage_model,
                triage_seconds=metrics.triage_seconds,
                triage_fallback=metrics.triage_fallback,
                watch_video=metrics.watch_video,
                link_context_sources=metrics.link_context_sources,
                recall_user_ids=metrics.recall_user_ids,
                pre_answer_seconds=metrics.pre_answer_seconds,
                cited_domains=metrics.cited_domains,
                inline_memory_writes=metrics.inline_memory_writes,
                inline_memory_forgets=metrics.inline_memory_forgets,
                inline_cooldown=metrics.inline_cooldown,
            )
        )
        await upsert_reply_user_in_session(
            session=session,
            user_id=author_id,
            username=author_name,
            global_name=author_global_name,
            avatar_url=author_avatar_url,
            seen_at=now,
        )


async def record_reply_failure(  # noqa: PLR0913 -- failure row captures full turn and error context
    source_message_id: int,
    guild_id: int | None,
    channel_id: int,
    author_id: int,
    surface: ReplySurface,
    streaming: bool,
    error_type: str,
    error_message: str,
    elapsed_seconds: float,
    had_reasoning: bool,
    had_content: bool,
    author_name: str | None = None,
    author_display_name: str | None = None,
    author_global_name: str | None = None,
    author_avatar_url: str | None = None,
    route: ReplyRoute | None = None,
    model: str | None = None,
    effort: str | None = None,
    backend: str | None = None,
    selected_tools: Sequence[str] | None = None,
    status_code: int | None = None,
) -> None:
    """Persists one unhandled turn failure row in `reply.db` for error-rate diagnostics.

    Args:
        source_message_id (int): Triggering Discord message id.
        guild_id (int | None): Guild id from the turn surface, or None in a DM.
        channel_id (int): Channel id where the turn ran.
        author_id (int): Discord user id who asked the prompt.
        surface (ReplySurface): `"gateway"` or `"scheduled"`.
        streaming (bool): Whether the turn streamed its answer from the model.
        error_type (str): Exception class name of the unhandled failure.
        error_message (str): Raw exception string; truncated to `FAILURE_ERROR_MESSAGE_MAX_CHARS`.
        elapsed_seconds (float): Elapsed seconds from turn start until failure.
        had_reasoning (bool): Whether the active streamer had emitted reasoning before failing.
        had_content (bool): Whether the active streamer had emitted content before failing.
        author_name (str | None): Write-time username of the prompt author, if available.
        author_display_name (str | None): Write-time display name or guild nick of the author.
        author_global_name (str | None): Write-time global display name of the author, if available.
        author_avatar_url (str | None): Write-time global or default avatar URL of the author.
        route (ReplyRoute | None): Resolved route (`"QA"`, `"IMAGE"`, `"VIDEO"`), or None if unrouted.
        model (str | None): Dispatched model at failure time, or None before dispatch.
        effort (str | None): Reasoning effort at failure time, when resolved.
        backend (str | None): Backend label (`"responses"` or `"interactions"`), when resolved.
        selected_tools (Sequence[str] | None): Normalized QA tools when resolved, else None.
        status_code (int | None): HTTP/LLM status code extracted from the error, if any.
    """
    serialized_tools = json.dumps(obj=list(selected_tools)) if selected_tools is not None else None
    truncated_message = error_message[:FAILURE_ERROR_MESSAGE_MAX_CHARS]
    now = _database_now()
    async with open_session() as session, session.begin():
        session.add(
            instance=ReplyFailureRow(
                source_message_id=source_message_id,
                guild_id=guild_id,
                channel_id=channel_id,
                author_id=author_id,
                author_name=author_name,
                author_display_name=author_display_name,
                surface=surface,
                route=route,
                model=model,
                effort=effort,
                backend=backend,
                streaming=streaming,
                selected_tools=serialized_tools,
                error_type=error_type,
                status_code=status_code,
                error_message=truncated_message,
                elapsed_seconds=elapsed_seconds,
                had_reasoning=had_reasoning,
                had_content=had_content,
                created_at=now,
            )
        )
        await upsert_reply_user_in_session(
            session=session,
            user_id=author_id,
            username=author_name,
            global_name=author_global_name,
            avatar_url=author_avatar_url,
            seen_at=now,
        )


async def update_reply_message_ids(
    reply_message_id: int, reply_message_ids: Sequence[int]
) -> None:
    """Updates `reply_message_ids` on an existing `reply_turn` row (e.g. after hosted-link follow-up)."""
    if not reply_message_ids:
        return
    async with open_session() as session, session.begin():
        turn = await session.get(entity=ReplyTurnRow, ident=reply_message_id)
        if turn is None:
            return
        turn.reply_message_ids = json.dumps(obj=list(reply_message_ids))


async def add_reply_turn_cost(reply_message_id: int, additional_cost_usd: float) -> None:
    """Atomically adds `additional_cost_usd` onto an existing `reply_turn.cost_usd`.

    Initializes a NULL `cost_usd` to `additional_cost_usd` so an unpriced QA turn still records
    incurred inline media spend. No-ops when no row matches `reply_message_id`.

    Args:
        reply_message_id (int): Primary-key Discord message id of the `reply_turn` row.
        additional_cost_usd (float): Non-negative USD spend to add onto the turn's recorded cost.
    """
    if additional_cost_usd < 0:
        raise ValueError(f"additional_cost_usd must be non-negative, got {additional_cost_usd}")
    async with open_session() as session, session.begin():
        await session.execute(
            statement=update(ReplyTurnRow)
            .where(ReplyTurnRow.reply_message_id == reply_message_id)
            .values(cost_usd=func.coalesce(ReplyTurnRow.cost_usd, 0.0) + additional_cost_usd)
        )


async def load_reply_turn(reply_message_id: int) -> ReplyTurnRow | None:
    """Returns the single `ReplyTurnRow` for `reply_message_id`, or None when absent."""
    async with open_session() as session:
        return await session.get(entity=ReplyTurnRow, ident=reply_message_id)


async def load_feedback_vote_context(
    reply_message_id: int, user_id: int
) -> FeedbackVoteLookup | None:
    """Performs a fast read-only WAL lookup of the reply author and `user_id`'s current vote.

    Returns None when no `reply_turn` row exists for `reply_message_id`.

    Args:
        reply_message_id (int): Discord message id carrying the feedback buttons.
        user_id (int): Discord user id pressing the button.
    """
    async with open_session() as session:
        turn = await session.get(entity=ReplyTurnRow, ident=reply_message_id)
        if turn is None:
            return None
        existing = await session.get(entity=ReplyFeedbackRow, ident=(reply_message_id, user_id))
        existing_vote: FeedbackVote | None = None
        if existing is not None:
            if existing.vote == "up":
                existing_vote = "up"
            elif existing.vote == "down":
                existing_vote = "down"
        return FeedbackVoteLookup(author_id=turn.author_id, existing_vote=existing_vote)


async def record_downvote_with_reason(  # noqa: PLR0913 -- maps downvote modal fields plus global user profile metadata
    reply_message_id: int,
    user_id: int,
    user_name: str,
    reason_text: str,
    user_display_name: str | None = None,
    user_global_name: str | None = None,
    user_avatar_url: str | None = None,
) -> FeedbackVoteResult | None:
    """Upserts an explicit `"down"` vote with `reason_tag="other"` and `reason_text`.

    Returns None when no `reply_turn` row exists for `reply_message_id`.

    Args:
        reply_message_id (int): Discord message id carrying the feedback buttons.
        user_id (int): Discord user id submitting the downvote modal.
        user_name (str): Write-time username snapshot for reports.
        reason_text (str): Validated non-empty free-text downvote explanation.
        user_display_name (str | None): Write-time display name or guild nick of the voter.
        user_global_name (str | None): Write-time global display name of the voter, if available.
        user_avatar_url (str | None): Write-time global or default avatar URL of the voter.
    """
    cleaned = reason_text.strip()
    async with open_session() as session, session.begin():
        turn = await session.get(entity=ReplyTurnRow, ident=reply_message_id)
        if turn is None:
            return None
        existing = await session.get(entity=ReplyFeedbackRow, ident=(reply_message_id, user_id))
        now = _database_now()
        action: FeedbackAction
        if existing is None:
            session.add(
                instance=ReplyFeedbackRow(
                    reply_message_id=reply_message_id,
                    user_id=user_id,
                    user_name=user_name,
                    user_display_name=user_display_name,
                    vote="down",
                    reason_tag="other",
                    reason_text=cleaned,
                    created_at=now,
                    updated_at=now,
                )
            )
            action = "set"
        else:
            action = "change" if existing.vote != "down" else "set"
            existing.vote = "down"
            existing.user_name = user_name
            existing.user_display_name = user_display_name
            existing.reason_tag = "other"
            existing.reason_text = cleaned
            existing.updated_at = now
        await upsert_reply_user_in_session(
            session=session,
            user_id=user_id,
            username=user_name,
            global_name=user_global_name,
            avatar_url=user_avatar_url,
            seen_at=now,
        )
        return FeedbackVoteResult(
            action=action,
            vote="down",
            source_message_id=turn.source_message_id,
            model=turn.model,
            effort=turn.effort,
            route=turn.route,
            is_asker=user_id == turn.author_id,
        )


def _aggregate_feedback_rows(
    feedback_rows: Sequence[tuple[int, str | None, str, str, str | None, str | None]],
    author_id: int,
    fallback_names: dict[int, str],
) -> tuple[dict[int, int], dict[int, int], dict[int, list[DownvoteReasonExcerpt]]]:
    """Aggregates explicit upvote/downvote counts and capped recent downvote reasons per user."""
    upvotes_by_user: dict[int, int] = {}
    downvotes_by_user: dict[int, int] = {}
    reasons_by_user: dict[int, list[DownvoteReasonExcerpt]] = {}
    for uid, user_display_name, user_name, vote, reason_tag, reason_text in feedback_rows:
        if uid not in fallback_names and (fallback := user_display_name or user_name):
            fallback_names[uid] = fallback
        if vote == "up":
            upvotes_by_user[uid] = upvotes_by_user.get(uid, 0) + 1
            continue
        downvotes_by_user[uid] = downvotes_by_user.get(uid, 0) + 1
        max_reasons = 3 if uid == author_id else 2
        cleaned_text = reason_text.strip() if reason_text else None
        if (reason_tag or cleaned_text) and len(reasons_by_user.get(uid, ())) < max_reasons:
            reasons_by_user.setdefault(uid, []).append(
                DownvoteReasonExcerpt(tag=reason_tag, text=cleaned_text)
            )
    return upvotes_by_user, downvotes_by_user, reasons_by_user


async def load_participant_feedback_summaries(
    guild_id: int | None,
    author_id: int,
    scoped_user_ids: Sequence[int] | frozenset[int],
    display_names: Mapping[int, str] | None = None,
) -> list[ParticipantFeedbackSummary]:
    """Returns per-participant turn and explicit feedback summaries strictly within `guild_id`.

    In DMs (`guild_id is None`), queries only `guild_id IS NULL` rows and only `author_id`.
    In guilds, queries only `ReplyTurnRow.guild_id == guild_id`, includes `author_id` whenever
    they have any turns or explicit feedback in scope, and includes other scoped members only
    when they have at least one explicit feedback vote in this guild. Excludes implicit
    `reason_tag == "regen"` downvotes and never exposes model names or aggregate scores.

    Args:
        guild_id (int | None): Current Discord guild id, or None in a direct message.
        author_id (int): Current turn's speaker user id.
        scoped_user_ids (Sequence[int] | frozenset[int]): Allowed participant user ids for this turn.
        display_names (Mapping[int, str] | None): Preferred display names from the current turn.
    """
    scoped_set = set(scoped_user_ids)
    speaker_slot = [author_id] if author_id in scoped_set else []
    target_ids = (
        speaker_slot
        if guild_id is None
        else [*speaker_slot, *sorted(uid for uid in scoped_set if uid != author_id)]
    )
    if not target_ids:
        return []

    scope_filter = (
        ReplyTurnRow.guild_id.is_(None) if guild_id is None else ReplyTurnRow.guild_id == guild_id
    )
    async with open_session() as session:
        turn_rows = (
            await session.execute(
                statement=select(
                    ReplyTurnRow.author_id,
                    func.count(ReplyTurnRow.reply_message_id),
                    func.max(ReplyTurnRow.author_display_name),
                    func.max(ReplyTurnRow.author_name),
                )
                .where(scope_filter, ReplyTurnRow.author_id.in_(target_ids))
                .group_by(ReplyTurnRow.author_id)
            )
        ).all()
        feedback_rows = (
            await session.execute(
                statement=select(
                    ReplyFeedbackRow.user_id,
                    ReplyFeedbackRow.user_display_name,
                    ReplyFeedbackRow.user_name,
                    ReplyFeedbackRow.vote,
                    ReplyFeedbackRow.reason_tag,
                    ReplyFeedbackRow.reason_text,
                )
                .join(
                    ReplyTurnRow,
                    ReplyFeedbackRow.reply_message_id == ReplyTurnRow.reply_message_id,
                )
                .where(
                    scope_filter,
                    ReplyFeedbackRow.user_id.in_(target_ids),
                    or_(
                        ReplyFeedbackRow.vote == "up",
                        and_(
                            ReplyFeedbackRow.vote == "down",
                            or_(
                                ReplyFeedbackRow.reason_tag.is_(None),
                                ReplyFeedbackRow.reason_tag != "regen",
                            ),
                        ),
                    ),
                )
                .order_by(
                    ReplyFeedbackRow.updated_at.desc(), ReplyFeedbackRow.reply_message_id.desc()
                )
            )
        ).all()

    turns_by_user: dict[int, int] = {}
    fallback_names: dict[int, str] = {}
    for uid, count, author_display_name, author_name in turn_rows:
        turns_by_user[uid] = int(count)
        if fallback := (author_display_name or author_name):
            fallback_names[uid] = fallback

    upvotes_by_user, downvotes_by_user, reasons_by_user = _aggregate_feedback_rows(
        feedback_rows=[tuple(row) for row in feedback_rows],
        author_id=author_id,
        fallback_names=fallback_names,
    )

    preferred_names = display_names or {}
    summaries: list[ParticipantFeedbackSummary] = []
    for uid in target_ids:
        is_speaker = uid == author_id
        turns = turns_by_user.get(uid, 0)
        ups = upvotes_by_user.get(uid, 0)
        downs = downvotes_by_user.get(uid, 0)
        if (turns == 0 and ups == 0 and downs == 0) or (
            not is_speaker and ups == 0 and downs == 0
        ):
            continue
        name = (preferred_names.get(uid) or "").strip() or fallback_names.get(uid) or f"user-{uid}"
        summaries.append(
            ParticipantFeedbackSummary(
                user_id=uid,
                display_name=name,
                is_speaker=is_speaker,
                turns_count=turns,
                upvotes=ups,
                downvotes=downs,
                recent_downvote_reasons=tuple(reasons_by_user.get(uid, ())),
            )
        )
    return summaries


async def load_regen_chain_state(reply_message_id: int) -> RegenChainState | None:
    """Loads regeneration target metadata, whether it was already regenerated, and chain ancestry."""
    async with open_session() as session:
        turn = await session.get(entity=ReplyTurnRow, ident=reply_message_id)
        if turn is None:
            return None
        child_id = (
            await session.execute(
                statement=select(ReplyTurnRow.reply_message_id)
                .where(ReplyTurnRow.regen_of_reply_message_id == reply_message_id)
                .limit(limit=1)
            )
        ).scalar_one_or_none()
        tried_models: list[str] = [turn.model]
        seen: set[int] = {turn.reply_message_id}
        parent_id = turn.regen_of_reply_message_id
        chain_depth = 0
        while parent_id is not None and parent_id not in seen:
            seen.add(parent_id)
            parent = await session.get(entity=ReplyTurnRow, ident=parent_id)
            if parent is None:
                break
            chain_depth += 1
            tried_models.append(parent.model)
            parent_id = parent.regen_of_reply_message_id
        return RegenChainState(
            reply_message_id=turn.reply_message_id,
            source_message_id=turn.source_message_id,
            channel_id=turn.channel_id,
            author_id=turn.author_id,
            surface=turn.surface,
            route=turn.route,
            effort=turn.effort,
            reply_message_ids=turn.reply_message_ids,
            already_regenerated=child_id is not None,
            chain_depth=chain_depth,
            tried_models=tuple(tried_models),
        )


async def record_regen_feedback(  # noqa: PLR0913 -- maps regen feedback fields plus global user profile metadata
    reply_message_id: int,
    user_id: int,
    user_name: str,
    user_display_name: str | None = None,
    user_global_name: str | None = None,
    user_avatar_url: str | None = None,
) -> None:
    """Records implicit `reason_tag='regen'` downvote on a replaced reply without clobbering explicit downvotes.

    Inserts a new `vote='down', reason_tag='regen'` row when absent, overwrites an existing
    `vote='up'` row, and preserves any existing `vote='down'` row (and its explicit reason).
    """
    async with open_session() as session, session.begin():
        turn = await session.get(entity=ReplyTurnRow, ident=reply_message_id)
        if turn is None:
            return
        existing = await session.get(entity=ReplyFeedbackRow, ident=(reply_message_id, user_id))
        now = _database_now()
        if existing is None:
            session.add(
                instance=ReplyFeedbackRow(
                    reply_message_id=reply_message_id,
                    user_id=user_id,
                    user_name=user_name,
                    user_display_name=user_display_name,
                    vote="down",
                    reason_tag="regen",
                    reason_text=None,
                    created_at=now,
                    updated_at=now,
                )
            )
        elif existing.vote == "up":
            existing.vote = "down"
            existing.user_name = user_name
            existing.user_display_name = user_display_name
            existing.reason_tag = "regen"
            existing.reason_text = None
            existing.updated_at = now
        await upsert_reply_user_in_session(
            session=session,
            user_id=user_id,
            username=user_name,
            global_name=user_global_name,
            avatar_url=user_avatar_url,
            seen_at=now,
        )


async def toggle_feedback_vote(  # noqa: PLR0913 -- maps feedback vote fields plus global user profile metadata
    reply_message_id: int,
    user_id: int,
    user_name: str,
    vote: FeedbackVote,
    user_display_name: str | None = None,
    user_global_name: str | None = None,
    user_avatar_url: str | None = None,
) -> FeedbackVoteResult | None:
    """Creates, switches, or clears `user_id`'s vote on `reply_message_id`.

    Pressing the same vote again removes the row; pressing the opposite vote overwrites it in
    place and clears any prior downvote reason. Returns None when no `reply_turn` row exists for
    `reply_message_id`.

    Args:
        reply_message_id (int): Discord message id carrying the feedback buttons.
        user_id (int): Discord user id pressing the button.
        user_name (str): Write-time username snapshot for readability in reports.
        vote (FeedbackVote): `"up"` or `"down"`.
        user_display_name (str | None): Write-time display name or guild nick of the voter.
        user_global_name (str | None): Write-time global display name of the voter, if available.
        user_avatar_url (str | None): Write-time global or default avatar URL of the voter.
    """
    async with open_session() as session, session.begin():
        turn = await session.get(entity=ReplyTurnRow, ident=reply_message_id)
        if turn is None:
            return None
        existing = await session.get(entity=ReplyFeedbackRow, ident=(reply_message_id, user_id))
        now = _database_now()
        action: FeedbackAction
        resulting_vote: FeedbackVote | None
        if existing is None:
            session.add(
                instance=ReplyFeedbackRow(
                    reply_message_id=reply_message_id,
                    user_id=user_id,
                    user_name=user_name,
                    user_display_name=user_display_name,
                    vote=vote,
                    created_at=now,
                    updated_at=now,
                )
            )
            action = "set"
            resulting_vote = vote
        elif existing.vote == vote:
            await session.delete(instance=existing)
            action = "clear"
            resulting_vote = None
        else:
            existing.vote = vote
            existing.user_name = user_name
            existing.user_display_name = user_display_name
            existing.reason_tag = None
            existing.reason_text = None
            existing.updated_at = now
            action = "change"
            resulting_vote = vote
        await upsert_reply_user_in_session(
            session=session,
            user_id=user_id,
            username=user_name,
            global_name=user_global_name,
            avatar_url=user_avatar_url,
            seen_at=now,
        )
        return FeedbackVoteResult(
            action=action,
            vote=resulting_vote,
            source_message_id=turn.source_message_id,
            model=turn.model,
            effort=turn.effort,
            route=turn.route,
            is_asker=user_id == turn.author_id,
        )


async def clear_feedback_vote(
    reply_message_id: int, user_id: int, expected_vote: FeedbackVote
) -> FeedbackVoteResult | None:
    """Deletes `user_id`'s vote on `reply_message_id` only when it still matches `expected_vote`.

    Returns `FeedbackVoteResult` with `action="clear"` and `vote=None` when cleared, or None when
    the turn is missing or the user already changed or cleared their vote.

    Args:
        reply_message_id (int): Discord message id carrying the feedback buttons.
        user_id (int): Discord user id cancelling their vote.
        expected_vote (FeedbackVote): Vote (`"up"` or `"down"`) that this confirmation belongs to.
    """
    async with open_session() as session, session.begin():
        turn = await session.get(entity=ReplyTurnRow, ident=reply_message_id)
        if turn is None:
            return None
        existing = await session.get(entity=ReplyFeedbackRow, ident=(reply_message_id, user_id))
        if existing is None or existing.vote != expected_vote:
            return None
        await session.delete(instance=existing)
        return FeedbackVoteResult(
            action="clear",
            vote=None,
            source_message_id=turn.source_message_id,
            model=turn.model,
            effort=turn.effort,
            route=turn.route,
            is_asker=user_id == turn.author_id,
        )


async def set_feedback_reason(
    reply_message_id: int,
    user_id: int,
    reason_tag: DownvoteReasonTag,
    reason_text: str | None = None,
) -> FeedbackReasonResult:
    """Sets, switches, or toggles off the downvote reason on an active downvote row.

    Re-clicking the already selected preset tag clears it; submitting `"other"` always stores
    `reason_text`. Returns `updated=False` when the user no longer holds a `"down"` vote.

    Args:
        reply_message_id (int): Discord message id carrying the feedback buttons.
        user_id (int): Discord user id supplying the reason.
        reason_tag (DownvoteReasonTag): Selected reason category.
        reason_text (str | None): Optional free-text detail when `reason_tag == "other"`.
    """
    async with open_session() as session, session.begin():
        turn = await session.get(entity=ReplyTurnRow, ident=reply_message_id)
        existing = await session.get(entity=ReplyFeedbackRow, ident=(reply_message_id, user_id))
        if turn is None or existing is None or existing.vote != "down":
            return FeedbackReasonResult(updated=False)
        cleaned_text = reason_text.strip() if reason_text else None
        resulting_tag: DownvoteReasonTag | None
        resulting_text: str | None
        if reason_tag != "other" and existing.reason_tag == reason_tag:
            resulting_tag = None
            resulting_text = None
        elif reason_tag == "other":
            resulting_tag = "other"
            resulting_text = cleaned_text
        else:
            resulting_tag = reason_tag
            resulting_text = None
        existing.reason_tag = resulting_tag
        existing.reason_text = resulting_text
        existing.updated_at = _database_now()
        return FeedbackReasonResult(
            updated=True,
            reason_tag=resulting_tag,
            reason_text=resulting_text,
            source_message_id=turn.source_message_id,
            model=turn.model,
            effort=turn.effort,
            route=turn.route,
            is_asker=user_id == turn.author_id,
        )
