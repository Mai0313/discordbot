"""Unified bot-wide ban and AI-cooldown persistence, refusal notices, button-spam tracking, and access-denial audit log.

Owns the `user_restriction` and `access_denial` tables in `data/database/reply.db` so every root
gate and cog enforcing restrictions can read active bans/cooldowns and record blocked attempts
without importing across peer cogs. Omits `from __future__ import annotations` so SQLAlchemy
resolves `Mapped[datetime]` at class-build time without ruff's `TC` rules hiding `datetime` under
`TYPE_CHECKING`.
"""

import re
import math
from time import monotonic
from typing import Any, Final, Literal, cast
from datetime import UTC, datetime, timedelta
from contextlib import suppress
from collections import deque
from collections.abc import Mapping, Sequence, Collection

import logfire
from nextcord import (
    User,
    Object,
    Interaction,
    HTTPException,
    AllowedMentions,
    ApplicationCommandOptionType,
)
from pydantic import Field, BaseModel, PrivateAttr
from sqlalchemy import Case, Text, Index, Integer, DateTime, or_, and_, case, func, select
from nextcord.ext import commands
from sqlalchemy.exc import OperationalError
from sqlalchemy.orm import Mapped, DeclarativeBase, mapped_column

from discordbot.utils.lru import BoundedLRU
from discordbot.typings.llm import LLMConfig
from discordbot.typings.config import load_bot_config
from discordbot.utils.timezone import database_now as _database_now
from discordbot.utils.reply_users import extract_reply_user_identity, upsert_reply_user_in_session
from discordbot.utils.sqlite_config import open_reply_session
from discordbot.utils.discord_errors import report_discord_failure

BAN_PUBLIC_NOTICE_COOLDOWN_SECONDS: Final[float] = 300.0
BAN_NOTICE_CACHE_MAX_ENTRIES: Final[int] = 4096
BUTTON_SPAM_WINDOW_SECONDS: Final[float] = 60.0
BUTTON_SPAM_MAX_PRESSES: Final[int] = 6
BUTTON_SPAM_CACHE_MAX_ENTRIES: Final[int] = 4096
BUTTON_SPAM_COOLDOWN_REASON: Final[str] = "短時間狂戳評分按鈕洗頻"
ACCESS_DENIAL_CONTENT_MAX_CHARS: Final[int] = 2000

_NOTICE_PLACEHOLDER_RE: Final[re.Pattern[str]] = re.compile(r"\{reason\}|\{remaining\}")

RestrictionKind = Literal["ban", "cooldown"]
RestrictionSource = Literal["operator", "ai", "button_spam"]
RestrictionStatus = Literal["active", "expired", "revoked"]
AccessRestriction = Literal["ban", "cooldown", "quota"]
AccessDenialSurface = Literal[
    "gateway",
    "deep_research",
    "memory_regenerate",
    "memory_catchup",
    "feedback_button",
    "regen_button",
    "scheduled",
    "slash_command",
    "ui_component",
    "modal_submit",
    "link_expand",
]
AccessDenialNotice = Literal["public", "ephemeral", "suppressed"]


def _utc_now() -> datetime:
    """Returns the current UTC timestamp for `user_restriction` ORM defaults."""
    return datetime.now(tz=UTC)


class Base(DeclarativeBase):
    """Base class for AI access-restriction tables stored in `reply.db`."""


class UserRestrictionRow(Base):
    """One bot-wide ban (permanent or temporary) or AI cooldown (permanent or temporary) in `reply.db`."""

    __tablename__ = "user_restriction"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    target_user_id: Mapped[int] = mapped_column(Integer, nullable=False)
    kind: Mapped[str] = mapped_column(Text, nullable=False)
    source: Mapped[str] = mapped_column(Text, nullable=False)
    reason: Mapped[str | None] = mapped_column(Text, nullable=True)
    comment: Mapped[str | None] = mapped_column(Text, nullable=True)
    triggered_by_user_id: Mapped[int | None] = mapped_column(Integer, nullable=True)
    guild_id: Mapped[int | None] = mapped_column(Integer, nullable=True)
    channel_id: Mapped[int | None] = mapped_column(Integer, nullable=True)
    source_message_id: Mapped[int | None] = mapped_column(Integer, nullable=True)
    reply_message_id: Mapped[int | None] = mapped_column(Integer, nullable=True)
    model: Mapped[str | None] = mapped_column(Text, nullable=True)
    expires_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    revoked_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=_utc_now, nullable=False
    )

    __table_args__ = (
        Index("ix_user_restriction_target_active", "target_user_id", "revoked_at", "expires_at"),
        Index("ix_user_restriction_kind_active", "kind", "revoked_at", "expires_at"),
    )


class AccessDenialRow(Base):
    """Audit row for one blocked ban or cooldown attempt across any bot or AI entry point."""

    __tablename__ = "access_denial"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    restriction: Mapped[str] = mapped_column(Text, nullable=False)
    surface: Mapped[str] = mapped_column(Text, nullable=False)
    user_id: Mapped[int] = mapped_column(Integer, nullable=False)
    user_name: Mapped[str | None] = mapped_column(Text, nullable=True)
    user_display_name: Mapped[str | None] = mapped_column(Text, nullable=True)
    guild_id: Mapped[int | None] = mapped_column(Integer, nullable=True)
    channel_id: Mapped[int] = mapped_column(Integer, nullable=False)
    source_message_id: Mapped[int | None] = mapped_column(Integer, nullable=True)
    content: Mapped[str | None] = mapped_column(Text, nullable=True)
    notice_sent: Mapped[str] = mapped_column(Text, nullable=False)
    remaining_seconds: Mapped[int | None] = mapped_column(Integer, nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=_database_now, nullable=False
    )

    __table_args__ = (
        Index("ix_access_denial_user_created_at", "user_id", "created_at"),
        Index("ix_access_denial_created_at", "created_at"),
    )


class ActiveRestriction(BaseModel):
    """A `user_restriction` row normalized to UTC with computed status and remaining duration."""

    id: int = Field(..., description="Primary key of the `user_restriction` row.")
    target_user_id: int = Field(..., description="Discord user ID targeted by this restriction.")
    kind: RestrictionKind = Field(..., description="Restriction category (`ban` or `cooldown`).")
    source: RestrictionSource = Field(
        ..., description="Origin of the restriction (`operator`, `ai`, or `button_spam`)."
    )
    reason: str | None = Field(
        default=None, description="Public short reason rendered in Discord refusal notices."
    )
    comment: str | None = Field(
        default=None,
        description="Internal operator audit memo (never displayed in Discord notices).",
    )
    triggered_by_user_id: int | None = Field(
        default=None, description="Discord user ID whose message triggered an AI cooldown."
    )
    guild_id: int | None = Field(
        default=None, description="Discord guild ID where the restriction was issued, or None."
    )
    channel_id: int | None = Field(
        default=None, description="Discord channel ID where the restriction was issued, or None."
    )
    source_message_id: int | None = Field(
        default=None, description="Triggering Discord message ID, if any."
    )
    reply_message_id: int | None = Field(
        default=None, description="Bot reply message ID that carried `<cooldown>`, if any."
    )
    model: str | None = Field(
        default=None, description="Answer model name that emitted `<cooldown>`, if any."
    )
    expires_at: datetime | None = Field(
        default=None, description="UTC expiry timestamp, or None for a permanent restriction."
    )
    revoked_at: datetime | None = Field(
        default=None, description="UTC timestamp when manually revoked, or None."
    )
    created_at: datetime = Field(..., description="UTC timestamp when the restriction was issued.")
    status: RestrictionStatus = Field(
        default="active",
        description="Computed lifecycle state at lookup time (`active`, `expired`, or `revoked`).",
    )
    remaining_seconds: int | None = Field(
        default=None,
        ge=1,
        description=(
            "Whole seconds remaining until `expires_at` (rounded up, at least 1) while active "
            "and timed, or None for permanent, expired, or revoked restrictions."
        ),
    )


class AIAccessDenial(BaseModel):
    """Result of checking whether a user is blocked by an active ban, cooldown, or quota."""

    kind: AccessRestriction = Field(
        ...,
        description="Whether the refusal came from a bot-wide ban, an AI cooldown, or an AI spend quota.",
    )
    notice: str = Field(..., description="Rendered user-facing refusal notice.")
    remaining_seconds: int | None = Field(
        default=None,
        description=(
            "Whole seconds remaining for a temporary ban, cooldown, or quota window, or None for "
            "a permanent restriction."
        ),
    )


def _as_utc(dt: datetime) -> datetime:
    """Returns `dt` normalized to UTC, interpreting naive SQLite timestamps as UTC."""
    if dt.tzinfo is None:
        return dt.replace(tzinfo=UTC)
    return dt.astimezone(tz=UTC)


def _clean_optional_text(value: str | None) -> str | None:
    """Strips surrounding whitespace and normalizes empty strings to None."""
    if value is None:
        return None
    cleaned = value.strip()
    return cleaned or None


def _row_to_restriction(row: UserRestrictionRow, current_utc: datetime) -> ActiveRestriction:
    """Converts an ORM `UserRestrictionRow` to a UTC-normalized `ActiveRestriction`."""
    expires_utc = _as_utc(dt=row.expires_at) if row.expires_at is not None else None
    revoked_utc = _as_utc(dt=row.revoked_at) if row.revoked_at is not None else None
    created_utc = _as_utc(dt=row.created_at)
    if revoked_utc is not None:
        status: RestrictionStatus = "revoked"
        remaining: int | None = None
    elif expires_utc is not None and expires_utc <= current_utc:
        status = "expired"
        remaining = None
    else:
        status = "active"
        remaining = (
            max(1, math.ceil((expires_utc - current_utc).total_seconds()))
            if expires_utc is not None
            else None
        )
    return ActiveRestriction(
        id=row.id,
        target_user_id=row.target_user_id,
        kind=cast("RestrictionKind", row.kind),
        source=cast("RestrictionSource", row.source),
        reason=row.reason,
        comment=row.comment,
        triggered_by_user_id=row.triggered_by_user_id,
        guild_id=row.guild_id,
        channel_id=row.channel_id,
        source_message_id=row.source_message_id,
        reply_message_id=row.reply_message_id,
        model=row.model,
        expires_at=expires_utc,
        revoked_at=revoked_utc,
        created_at=created_utc,
        status=status,
        remaining_seconds=remaining,
    )


def format_remaining_cooldown(seconds: float) -> str:
    """Formats a remaining restriction duration in Traditional Chinese.

    Args:
        seconds (int | float): Remaining duration in seconds.
    """
    total = max(1, math.ceil(seconds))
    if total < 60:
        return f"{total} 秒"
    if total < 3600:
        minutes, secs = divmod(total, 60)
        return f"{minutes} 分 {secs} 秒" if secs else f"{minutes} 分"
    if total < 86400:
        hours, rem = divmod(total, 3600)
        minutes = rem // 60
        return f"{hours} 小時 {minutes} 分" if minutes else f"{hours} 小時"
    days, rem = divmod(total, 86400)
    hours = rem // 3600
    return f"{days} 天 {hours} 小時" if hours else f"{days} 天"


def resolve_ai_cooldown_seconds(prior_count: int, ladder: Sequence[int]) -> int:
    """Returns the duration of the next model-triggered AI cooldown.

    Args:
        prior_count (int): Unrevoked AI cooldowns the target already received within the window.
        ladder (Sequence[int]): Non-empty durations by strike; the last entry caps every later strike.
    """
    return ladder[min(prior_count, len(ladder) - 1)]


async def count_recent_ai_cooldowns(user_id: int, window_hours: int, now: datetime) -> int:
    """Counts unrevoked model-triggered cooldowns `user_id` received within the rolling window.

    Cooldowns created at or before the user's latest ban revocation are skipped, so an operator
    pardon wipes the slate.

    Args:
        user_id (int): Discord user ID targeted by the cooldowns.
        window_hours (int): Rolling window in hours ending at `now`.
        now (datetime): End of the window (normalized to UTC).
    """
    since = _as_utc(dt=now) - timedelta(hours=window_hours)
    pardoned_at = (
        select(func.max(UserRestrictionRow.revoked_at))
        .where(
            UserRestrictionRow.target_user_id == user_id,
            UserRestrictionRow.kind == "ban",
            UserRestrictionRow.revoked_at.is_not(None),
        )
        .scalar_subquery()
    )
    stmt = select(func.count()).where(
        UserRestrictionRow.target_user_id == user_id,
        UserRestrictionRow.kind == "cooldown",
        UserRestrictionRow.source == "ai",
        UserRestrictionRow.revoked_at.is_(None),
        UserRestrictionRow.created_at >= since,
        or_(pardoned_at.is_(None), UserRestrictionRow.created_at > pardoned_at),
    )
    async with open_reply_session() as session:
        return int((await session.execute(statement=stmt)).scalar_one())


def render_restriction_notice(
    template: str, reason: str | None = None, remaining_seconds: float | None = None
) -> str:
    """Substitutes `{reason}` and `{remaining}` safely, omitting lines whose placeholder is absent.

    Args:
        template (str): Notice template from `[global.reply]`.
        reason (str | None): Optional public reason text; None/blank drops lines holding `{reason}`.
        remaining_seconds (float | None): Optional remaining seconds; None drops lines holding
            `{remaining}`.
    """
    cleaned_reason = reason.strip() if reason is not None else ""
    formatted_remaining = (
        format_remaining_cooldown(seconds=remaining_seconds)
        if remaining_seconds is not None
        else None
    )
    replacements: dict[str, str] = {}
    if cleaned_reason:
        replacements["{reason}"] = cleaned_reason
    if formatted_remaining is not None:
        replacements["{remaining}"] = formatted_remaining

    output_lines: list[str] = []
    for line in template.splitlines():
        if "{reason}" in line and not cleaned_reason:
            continue
        if "{remaining}" in line and formatted_remaining is None:
            continue
        rendered_line = (
            _NOTICE_PLACEHOLDER_RE.sub(
                repl=lambda match: replacements.get(match.group(0), match.group(0)), string=line
            )
            if replacements
            else line
        )
        output_lines.append(rendered_line)
    rendered = "\n".join(output_lines)
    rendered = re.sub(pattern=r"\n{3,}", repl="\n\n", string=rendered)
    return rendered.strip()


async def record_user_restriction(  # noqa: PLR0913 -- maps directly to user_restriction columns
    target_user_id: int,
    kind: RestrictionKind,
    source: RestrictionSource,
    reason: str | None = None,
    comment: str | None = None,
    triggered_by_user_id: int | None = None,
    guild_id: int | None = None,
    channel_id: int | None = None,
    source_message_id: int | None = None,
    reply_message_id: int | None = None,
    model: str | None = None,
    expires_at: datetime | None = None,
    created_at: datetime | None = None,
    replace_active: bool = False,
) -> int:
    """Persists one `user_restriction` row in UTC and returns its autoincrement ID.

    When `replace_active` is True, any prior active rows of the same `kind` for `target_user_id`
    are marked `revoked_at = created_utc` inside the same transaction so audit history stays
    intact without overlapping active restrictions of that kind.

    Args:
        target_user_id (int): Discord user ID placed under restriction.
        kind (RestrictionKind): `"ban"` or `"cooldown"`.
        source (RestrictionSource): `"operator"`, `"ai"`, or `"button_spam"`.
        reason (str | None): Short public reason shown in Discord notices.
        comment (str | None): Internal operator audit memo (never shown in Discord).
        triggered_by_user_id (int | None): Author user ID for AI-triggered cooldowns.
        guild_id (int | None): Discord guild ID where issued, or None.
        channel_id (int | None): Discord channel ID where issued, or None.
        source_message_id (int | None): Triggering Discord message ID, if any.
        reply_message_id (int | None): Bot reply message ID carrying `<cooldown>`, if any.
        model (str | None): Answer model name that emitted `<cooldown>`, if any.
        expires_at (datetime | None): Expiry timestamp (normalized to UTC), or None for permanent.
        created_at (datetime | None): Creation timestamp (normalized to UTC); defaults to UTC now.
        replace_active (bool): Whether to revoke prior active rows of the same `kind` first.
    """
    created_utc = _as_utc(dt=created_at if created_at is not None else datetime.now(tz=UTC))
    expires_utc = _as_utc(dt=expires_at) if expires_at is not None else None
    row = UserRestrictionRow(
        target_user_id=target_user_id,
        kind=kind,
        source=source,
        reason=_clean_optional_text(value=reason),
        comment=_clean_optional_text(value=comment),
        triggered_by_user_id=triggered_by_user_id,
        guild_id=guild_id,
        channel_id=channel_id,
        source_message_id=source_message_id,
        reply_message_id=reply_message_id,
        model=model,
        expires_at=expires_utc,
        revoked_at=None,
        created_at=created_utc,
    )
    async with open_reply_session() as session, session.begin():
        if replace_active:
            prior_rows = (
                await session.execute(
                    statement=select(UserRestrictionRow).where(
                        UserRestrictionRow.target_user_id == target_user_id,
                        UserRestrictionRow.kind == kind,
                        UserRestrictionRow.revoked_at.is_(None),
                        or_(
                            UserRestrictionRow.expires_at.is_(None),
                            UserRestrictionRow.expires_at > created_utc,
                        ),
                    )
                )
            ).scalars()
            for prior in prior_rows:
                prior.revoked_at = created_utc
        session.add(instance=row)
        await session.flush()
        return row.id


async def revoke_user_restrictions(
    user_id: int, kind: RestrictionKind | None = None, now: datetime | None = None
) -> int:
    """Marks matching active restrictions for `user_id` as revoked, returning the count revoked.

    Args:
        user_id (int): Discord user ID whose active restrictions should be revoked.
        kind (RestrictionKind | None): Optional filter (`"ban"` or `"cooldown"`); None revokes all.
        now (datetime | None): Revocation timestamp (normalized to UTC); defaults to UTC now.
    """
    current_utc = _as_utc(dt=now if now is not None else datetime.now(tz=UTC))
    conditions = [
        UserRestrictionRow.target_user_id == user_id,
        UserRestrictionRow.revoked_at.is_(None),
        or_(UserRestrictionRow.expires_at.is_(None), UserRestrictionRow.expires_at > current_utc),
    ]
    if kind is not None:
        conditions.append(UserRestrictionRow.kind == kind)
    async with open_reply_session() as session, session.begin():
        rows = list(
            (
                await session.execute(statement=select(UserRestrictionRow).where(*conditions))
            ).scalars()
        )
        for row in rows:
            row.revoked_at = current_utc
        return len(rows)


async def list_user_restrictions(
    include_inactive: bool = False,
    kind: RestrictionKind | None = None,
    now: datetime | None = None,
) -> list[ActiveRestriction]:
    """Lists active (or all) `user_restriction` rows ordered newest first.

    Args:
        include_inactive (bool): When True, includes expired and revoked history rows.
        kind (RestrictionKind | None): Optional kind filter (`"ban"` or `"cooldown"`); None lists
            both.
        now (datetime | None): Comparison timestamp (normalized to UTC); defaults to UTC now.
    """
    current_utc = _as_utc(dt=now if now is not None else datetime.now(tz=UTC))
    stmt = select(UserRestrictionRow)
    if kind is not None:
        stmt = stmt.where(UserRestrictionRow.kind == kind)
    if not include_inactive:
        stmt = stmt.where(
            UserRestrictionRow.revoked_at.is_(None),
            or_(
                UserRestrictionRow.expires_at.is_(None),
                UserRestrictionRow.expires_at > current_utc,
            ),
        )
    stmt = stmt.order_by(UserRestrictionRow.id.desc())
    async with open_reply_session() as session:
        rows = list((await session.execute(statement=stmt)).scalars())
    restrictions = [_row_to_restriction(row=row, current_utc=current_utc) for row in rows]
    if not include_inactive:
        return [item for item in restrictions if item.status == "active"]
    return restrictions


def _active_restriction_priority() -> Case[int]:
    """SQL priority: permanent ban (0) > timed ban (1) > permanent cooldown (2) > timed cooldown (3)."""
    return case(
        (and_(UserRestrictionRow.kind == "ban", UserRestrictionRow.expires_at.is_(None)), 0),
        (UserRestrictionRow.kind == "ban", 1),
        (and_(UserRestrictionRow.kind == "cooldown", UserRestrictionRow.expires_at.is_(None)), 2),
        else_=3,
    )


async def get_active_restriction(
    user_id: int, include_cooldown: bool = True, now: datetime | None = None
) -> ActiveRestriction | None:
    """Returns `user_id`'s highest-priority active restriction at `now`, or None.

    Priority order: permanent `"ban"` > latest timed `"ban"` > permanent `"cooldown"` > latest
    timed `"cooldown"`.

    Args:
        user_id (int): Discord user ID to look up.
        include_cooldown (bool): Whether `"cooldown"` rows are considered alongside `"ban"` rows.
        now (datetime | None): Comparison timestamp (normalized to UTC); defaults to UTC now.
    """
    current_utc = _as_utc(dt=now if now is not None else datetime.now(tz=UTC))
    conditions = [
        UserRestrictionRow.target_user_id == user_id,
        UserRestrictionRow.revoked_at.is_(None),
        # SQLite stores UTC wall-clock text without offset; pass UTC datetime.
        or_(UserRestrictionRow.expires_at.is_(None), UserRestrictionRow.expires_at > current_utc),
    ]
    if not include_cooldown:
        conditions.append(UserRestrictionRow.kind == "ban")
    priority = _active_restriction_priority()
    async with open_reply_session() as session:
        row = (
            await session.execute(
                statement=select(UserRestrictionRow)
                .where(*conditions)
                .order_by(
                    priority.asc(),
                    UserRestrictionRow.expires_at.desc(),
                    UserRestrictionRow.id.desc(),
                )
                .limit(limit=1)
            )
        ).scalar_one_or_none()
    if row is None:
        return None
    restriction = _row_to_restriction(row=row, current_utc=current_utc)
    if restriction.status != "active":
        return None
    return restriction


async def load_active_restrictions_for_users(
    user_ids: Collection[int], include_cooldown: bool = True, now: datetime | None = None
) -> dict[int, ActiveRestriction]:
    """Returns each user's highest-priority active restriction for `user_ids` at `now`.

    Uses one SQLite query backed by `ix_user_restriction_target_active`. Priority per user
    matches `get_active_restriction`: permanent `"ban"` > latest timed `"ban"` > permanent
    `"cooldown"` > latest timed `"cooldown"`.

    Args:
        user_ids (Collection[int]): Discord user IDs to look up.
        include_cooldown (bool): Whether `"cooldown"` rows are included alongside `"ban"` rows.
        now (datetime | None): Comparison timestamp (normalized to UTC); defaults to UTC now.
    """
    target_ids = sorted(set(user_ids))
    if not target_ids:
        return {}
    current_utc = _as_utc(dt=now if now is not None else datetime.now(tz=UTC))
    conditions = [
        UserRestrictionRow.target_user_id.in_(target_ids),
        UserRestrictionRow.revoked_at.is_(None),
        # SQLite stores UTC wall-clock text without offset; pass UTC datetime.
        or_(UserRestrictionRow.expires_at.is_(None), UserRestrictionRow.expires_at > current_utc),
    ]
    if not include_cooldown:
        conditions.append(UserRestrictionRow.kind == "ban")
    priority = _active_restriction_priority()
    stmt = (
        select(UserRestrictionRow)
        .where(*conditions)
        .order_by(
            priority.asc(), UserRestrictionRow.expires_at.desc(), UserRestrictionRow.id.desc()
        )
    )
    async with open_reply_session() as session:
        rows = list((await session.execute(statement=stmt)).scalars())

    active: dict[int, ActiveRestriction] = {}
    for row in rows:
        if row.target_user_id in active:
            continue
        restriction = _row_to_restriction(row=row, current_utc=current_utc)
        if restriction.status != "active":
            continue
        active[row.target_user_id] = restriction
    return active


class BanNoticeCooldown(BaseModel):
    """Per-(channel, user) cooldown throttling public restriction notices against flooding."""

    cooldown_seconds: float = Field(
        default=BAN_PUBLIC_NOTICE_COOLDOWN_SECONDS,
        gt=0.0,
        description="Minimum seconds between public notices for the same `(channel_id, user_id)`.",
    )
    max_entries: int = Field(
        default=BAN_NOTICE_CACHE_MAX_ENTRIES,
        ge=1,
        description="Maximum `(channel_id, user_id)` pairs retained in the LRU cache.",
    )
    _last_public_notice: BoundedLRU[tuple[int, int], float] = PrivateAttr()

    def model_post_init(self, context: object, /) -> None:
        """Initializes the bounded LRU backing the cooldown table."""
        del context
        self._last_public_notice = BoundedLRU(max_entries=self.max_entries)

    def allow_public_notice(self, channel_id: int, user_id: int, now: float | None = None) -> bool:
        """Returns whether a public notice may post now, recording the timestamp when allowed.

        Args:
            channel_id (int): Discord channel or DM ID where the notice would be posted.
            user_id (int): Restricted Discord user ID triggering the check.
            now (float | None): Monotonic clock reading; defaults to `time.monotonic()`.
        """
        current = monotonic() if now is None else now
        key = (channel_id, user_id)
        previous = self._last_public_notice.peek(key=key)
        if previous is not None and (current - previous) < self.cooldown_seconds:
            return False
        self._last_public_notice.set(key=key, value=current)
        return True

    def clear(self) -> None:
        """Removes all recorded cooldown entries."""
        self._last_public_notice.clear()


class ButtonSpamTracker(BaseModel):
    """Per-user sliding-window counter detecting rapid feedback/regen button spam."""

    window_seconds: float = Field(
        default=BUTTON_SPAM_WINDOW_SECONDS,
        gt=0.0,
        description="Sliding window in seconds over which button presses are counted.",
    )
    max_presses: int = Field(
        default=BUTTON_SPAM_MAX_PRESSES,
        ge=1,
        description="Maximum presses allowed inside `window_seconds` before triggering cooldown.",
    )
    max_entries: int = Field(
        default=BUTTON_SPAM_CACHE_MAX_ENTRIES,
        ge=1,
        description="Maximum distinct user IDs retained in the LRU cache.",
    )
    _press_times: BoundedLRU[int, deque[float]] = PrivateAttr()

    def model_post_init(self, context: object, /) -> None:
        """Initializes the bounded LRU holding per-user press-timestamp deques."""
        del context
        self._press_times = BoundedLRU(max_entries=self.max_entries)

    def record_press(self, user_id: int, now: float | None = None) -> bool:
        """Records one button press for `user_id`, returning True when spam threshold is exceeded.

        Clears `user_id`'s tracked deque once triggered so a subsequent press after cooldown
        expiry starts fresh.

        Args:
            user_id (int): Discord user ID who clicked a feedback or regen button.
            now (float | None): Monotonic clock reading; defaults to `time.monotonic()`.
        """
        current = monotonic() if now is None else now
        timestamps = self._press_times.get(key=user_id)
        if timestamps is None:
            timestamps = deque()
        while timestamps and (current - timestamps[0]) >= self.window_seconds:
            timestamps.popleft()
        timestamps.append(current)
        if len(timestamps) > self.max_presses:
            timestamps.clear()
            self._press_times.pop(key=user_id)
            return True
        self._press_times.set(key=user_id, value=timestamps)
        return False

    def clear(self) -> None:
        """Removes all tracked per-user press histories."""
        self._press_times.clear()


_public_notice_cooldown = BanNoticeCooldown()
_button_spam_tracker = ButtonSpamTracker()


def allow_public_ban_notice(channel_id: int, user_id: int, now: float | None = None) -> bool:
    """Checks the shared per-(channel, user) anti-flood window for a public restriction notice.

    Args:
        channel_id (int): Discord channel or DM ID where the notice would be posted.
        user_id (int): Restricted Discord user ID.
        now (float | None): Optional monotonic clock reading for deterministic tests.
    """
    return _public_notice_cooldown.allow_public_notice(
        channel_id=channel_id, user_id=user_id, now=now
    )


def reset_ban_notice_cooldown() -> None:
    """Clears the process-wide public restriction-notice cooldown table."""
    _public_notice_cooldown.clear()


def record_button_press(user_id: int, now: float | None = None) -> bool:
    """Records one feedback/regen button press, returning True when spam cooldown should fire.

    Args:
        user_id (int): Discord user ID who clicked the button.
        now (float | None): Optional monotonic clock reading for deterministic tests.
    """
    return _button_spam_tracker.record_press(user_id=user_id, now=now)


def reset_button_spam_tracker() -> None:
    """Clears the process-wide button-spam sliding-window tracker."""
    _button_spam_tracker.clear()


def resolve_application_owner_id(app_info: object) -> int | None:
    """Returns the single bot-owner Discord user ID from an application-info object, or None.

    Args:
        app_info (object): Result returned by `bot.application_info()`.
    """
    # Deliberately check only `team.owner_id` rather than `team.members` (unlike nextcord's
    # default `Bot.is_owner()`), so non-owner Developer Team members stay subject to AI cooldowns
    # and owner-only actions. Never fall back to `app_info.owner` when a team is present, because
    # Discord populates it with a synthetic `team<id>` user.
    # To restore whole-team exemption in the future, populate `bot.owner_ids` from `team.members`
    # here and in `DiscordBot` (or remove the `DiscordBot.is_owner` override and delegate back to
    # nextcord's default `Bot.is_owner()`).
    team = getattr(app_info, "team", None)
    if team is not None:
        team_owner_id = getattr(team, "owner_id", None)
        return (
            team_owner_id
            if isinstance(team_owner_id, int) and not isinstance(team_owner_id, bool)
            else None
        )
    owner = getattr(app_info, "owner", None)
    owner_id = getattr(owner, "id", None)
    return owner_id if isinstance(owner_id, int) and not isinstance(owner_id, bool) else None


async def is_bot_owner(bot: commands.Bot, user_id: int) -> bool:
    """Returns whether `user_id` is the bot owner, failing safe (True) if owner lookup raises.

    Args:
        bot (commands.Bot): Bot instance carrying owner metadata, `application_info`, or `is_owner`.
        user_id (int): Discord user ID to check.
    """
    owner_id = getattr(bot, "owner_id", None)
    owner_ids = getattr(bot, "owner_ids", None)
    if isinstance(owner_id, int) and not isinstance(owner_id, bool):
        return user_id == owner_id or bool(owner_ids and user_id in owner_ids)
    if owner_ids:
        return user_id in owner_ids

    fetch_app_info = getattr(bot, "application_info", None)
    check_owner = getattr(bot, "is_owner", None)
    try:
        if callable(fetch_app_info):
            app_info = await fetch_app_info()
            resolved = resolve_application_owner_id(app_info=app_info)
            if resolved is not None:
                with suppress(AttributeError, TypeError):
                    bot.owner_id = resolved
            return resolved is not None and user_id == resolved
        if not callable(check_owner):
            return False
        return bool(await check_owner(user=cast("User", Object(id=user_id))))
    except Exception as exc:
        # Broad on purpose: fail safe on lookup failure so a bot owner is never cooled down.
        logfire.warn(
            "restriction owner check failed; skipping cooldown conservatively",
            user_id=user_id,
            error_type=type(exc).__name__,
            _exc_info=exc,
        )
        return True


async def check_ai_access_denial(
    user_id: int, config: LLMConfig | None = None, now: datetime | None = None
) -> AIAccessDenial | None:
    """Returns the rendered refusal notice when `user_id` has an active ban or cooldown.

    Queries `user_restriction` in `reply.db` (always checking `kind="ban"`, and including
    `kind="cooldown"` only while `cooldown.enabled` is true).

    Args:
        user_id (int): Discord user ID to check.
        config (LLMConfig | None): Optional runtime LLM config; defaults to `load_bot_config()`.
        now (datetime | None): Optional comparison timestamp for deterministic tests.
    """
    if config is not None:
        cooldown = config.cooldown
        banned_notice = config.banned_user_notice
        temp_banned_notice = config.temp_banned_user_notice
    else:
        reply = load_bot_config().global_config.reply
        cooldown = reply.cooldown
        banned_notice = reply.banned_user_notice
        temp_banned_notice = reply.temp_banned_user_notice

    active = await get_active_restriction(
        user_id=user_id, include_cooldown=cooldown.enabled, now=now
    )
    if active is None:
        return None
    if active.kind == "ban":
        if active.expires_at is None:
            return AIAccessDenial(
                kind="ban",
                notice=render_restriction_notice(
                    template=banned_notice, reason=active.reason, remaining_seconds=None
                ),
                remaining_seconds=None,
            )
        return AIAccessDenial(
            kind="ban",
            notice=render_restriction_notice(
                template=temp_banned_notice,
                reason=active.reason,
                remaining_seconds=active.remaining_seconds,
            ),
            remaining_seconds=active.remaining_seconds,
        )
    return AIAccessDenial(
        kind="cooldown",
        notice=render_restriction_notice(
            template=cooldown.notice,
            reason=active.reason,
            remaining_seconds=active.remaining_seconds,
        ),
        remaining_seconds=active.remaining_seconds,
    )


async def check_bot_ban_denial(user_id: int, now: datetime | None = None) -> AIAccessDenial | None:
    """Returns the rendered ban notice when `user_id` has an active bot-wide ban, or None.

    Ignores `cooldown` rows (which gate AI features only) and degrades to None when `reply.db` has
    not been migrated yet (for example in a bot running without `reply.db`-owning cogs).

    Args:
        user_id (int): Discord user ID to check.
        now (datetime | None): Optional comparison timestamp for deterministic tests.
    """
    try:
        active = await get_active_restriction(user_id=user_id, include_cooldown=False, now=now)
    except OperationalError as exc:
        if "no such table" in str(exc).lower():
            logfire.debug(
                "user_restriction table absent; skipping bot-wide ban check", user_id=user_id
            )
            return None
        logfire.warn(
            "bot-wide ban check failed on SQLite OperationalError",
            user_id=user_id,
            error_type=type(exc).__name__,
            _exc_info=exc,
        )
        return None
    if active is None:
        return None
    reply = load_bot_config().global_config.reply
    if active.expires_at is None:
        return AIAccessDenial(
            kind="ban",
            notice=render_restriction_notice(
                template=reply.banned_user_notice, reason=active.reason, remaining_seconds=None
            ),
            remaining_seconds=None,
        )
    return AIAccessDenial(
        kind="ban",
        notice=render_restriction_notice(
            template=reply.temp_banned_user_notice,
            reason=active.reason,
            remaining_seconds=active.remaining_seconds,
        ),
        remaining_seconds=active.remaining_seconds,
    )


def extract_command_path(data: object) -> str:
    """Returns the full invoked slash-command path (such as `"memory server show"`) from `data`.

    Args:
        data (object): Raw `interaction.data` mapping from Discord, or None.
    """
    if not isinstance(data, Mapping):
        return ""
    name = data.get("name")
    if not isinstance(name, str) or not name:
        return ""
    subcommand_types = (
        ApplicationCommandOptionType.sub_command.value,
        ApplicationCommandOptionType.sub_command_group.value,
    )
    parts = [name]
    options = data.get("options")
    while isinstance(options, Sequence) and not isinstance(options, str | bytes):
        nested = next(
            (
                option
                for option in options
                if isinstance(option, Mapping) and option.get("type") in subcommand_types
            ),
            None,
        )
        if nested is None:
            break
        nested_name = nested.get("name")
        if not isinstance(nested_name, str) or not nested_name:
            break
        parts.append(nested_name)
        options = nested.get("options")
    return " ".join(parts)


async def reject_banned_interaction(
    interaction: Interaction[Any],
    surface: AccessDenialSurface,
    log_event: str,
    source_message_id: int | None = None,
    content: str | None = None,
) -> bool:
    """Blocks a bot-banned user's interaction ephemerally, returning True when blocked.

    Ignores `cooldown` rows so AI-only cooldowns never block unrelated commands, buttons, or
    modals. Records the blocked attempt in `access_denial` after sending the notice.

    Args:
        interaction (Interaction[Any]): Incoming slash, component, or modal interaction.
        surface (AccessDenialSurface): Surface label stored in `access_denial`.
        log_event (str): Structured `logfire.info` event name identifying the blocked surface.
        source_message_id (int | None): Discord message ID or interaction ID recorded for audit.
        content (str | None): Command path, view/component label, or modal name to audit.
    """
    user = interaction.user
    if user is None:
        return False
    denial = await check_bot_ban_denial(user_id=user.id)
    if denial is None:
        return False
    channel_id = interaction_channel_id(interaction=interaction)
    logfire.info(
        log_event,
        restriction=denial.kind,
        remaining_seconds=denial.remaining_seconds,
        user_id=user.id,
        user_name=user.name,
        display_name=user.display_name,
        channel_id=channel_id,
        guild_id=interaction.guild_id,
        content=content,
    )
    notice_sent: AccessDenialNotice = "ephemeral"
    try:
        if not interaction.response.is_done():
            await interaction.response.send_message(
                content=denial.notice, ephemeral=True, allowed_mentions=AllowedMentions.none()
            )
        else:
            await interaction.followup.send(
                content=denial.notice, ephemeral=True, allowed_mentions=AllowedMentions.none()
            )
    except HTTPException as exc:
        notice_sent = "suppressed"
        report_discord_failure(
            error=exc,
            not_found_message="ban rejection interaction expired before notice could be sent",
            forbidden_message="missing permission to send ephemeral ban notice",
            other_message="failed to send ephemeral ban notice",
            surface=surface,
            user_id=user.id,
            channel_id=channel_id,
            guild_id=interaction.guild_id,
        )
    user_identity = extract_reply_user_identity(user=user)
    await record_access_denial(
        restriction=denial.kind,
        surface=surface,
        user_id=user.id,
        user_name=user.name,
        user_display_name=user.display_name,
        user_global_name=user_identity.global_name,
        user_avatar_url=user_identity.avatar_url,
        guild_id=interaction.guild_id,
        channel_id=channel_id,
        source_message_id=source_message_id if source_message_id is not None else interaction.id,
        content=content,
        notice_sent=notice_sent,
        remaining_seconds=denial.remaining_seconds,
    )
    return True


def interaction_channel_id(interaction: Interaction[Any]) -> int:
    """Returns the best available channel ID for `interaction`, or 0 when absent."""
    if interaction.channel_id is not None:
        return interaction.channel_id
    if interaction.channel is not None:
        return interaction.channel.id
    return 0


async def record_access_denial(  # noqa: PLR0913 -- maps directly to access_denial columns
    restriction: AccessRestriction,
    surface: AccessDenialSurface,
    user_id: int,
    channel_id: int,
    notice_sent: AccessDenialNotice,
    user_name: str | None = None,
    user_display_name: str | None = None,
    user_global_name: str | None = None,
    user_avatar_url: str | None = None,
    guild_id: int | None = None,
    source_message_id: int | None = None,
    content: str | None = None,
    remaining_seconds: int | None = None,
    created_at: datetime | None = None,
) -> int | None:
    """Best-effort records one blocked ban/cooldown attempt in `reply.db` and returns its ID.

    Swallows SQLite failures and logs at `warn` so audit persistence never breaks refusal delivery.

    Args:
        restriction (AccessRestriction): `"ban"` or `"cooldown"`.
        surface (AccessDenialSurface): Entry point where the blocked attempt arrived.
        user_id (int): Blocked Discord user ID.
        channel_id (int): Discord channel or DM ID where the attempt arrived (0 when absent).
        notice_sent (AccessDenialNotice): `"public"`, `"ephemeral"`, or `"suppressed"`.
        user_name (str | None): Discord username when available.
        user_display_name (str | None): Discord display name when available.
        user_global_name (str | None): Discord global display name when available.
        user_avatar_url (str | None): Global or default avatar URL when available.
        guild_id (int | None): Discord guild ID, or None in DM.
        source_message_id (int | None): Discord message ID (gateway/buttons) or interaction ID (slash).
        content (str | None): Attempted prompt or action token, clipped to 2000 characters.
        remaining_seconds (int | None): Remaining restriction seconds, or None for permanent ban.
        created_at (datetime | None): Optional timestamp override; defaults to Asia/Taipei now.
    """
    clipped = content[:ACCESS_DENIAL_CONTENT_MAX_CHARS] if content is not None else None
    row = AccessDenialRow(
        restriction=restriction,
        surface=surface,
        user_id=user_id,
        user_name=user_name,
        user_display_name=user_display_name,
        guild_id=guild_id,
        channel_id=channel_id,
        source_message_id=source_message_id,
        content=clipped,
        notice_sent=notice_sent,
        remaining_seconds=remaining_seconds,
        created_at=created_at if created_at is not None else _database_now(),
    )
    try:
        async with open_reply_session() as session, session.begin():
            session.add(instance=row)
            await upsert_reply_user_in_session(
                session=session,
                user_id=user_id,
                username=user_name,
                global_name=user_global_name,
                avatar_url=user_avatar_url,
                seen_at=row.created_at,
            )
            await session.flush()
            return row.id
    except Exception as exc:
        # Broad on purpose: audit logging must never break or displace refusal delivery.
        logfire.warn(
            "failed to record access denial",
            restriction=restriction,
            surface=surface,
            user_id=user_id,
            channel_id=channel_id,
            error_type=type(exc).__name__,
            _exc_info=exc,
        )
        return None


async def persist_button_spam_cooldown(  # noqa: PLR0913 -- carries interaction audit metadata
    interaction: Interaction[commands.Bot],
    surface: Literal["feedback_button", "regen_button"],
    reply_message_id: int,
    content: str,
    cooldown_seconds: int,
    now: datetime | None = None,
) -> None:
    """Persists a button-spam cooldown row and matching access-denial audit row after ack.

    Args:
        interaction (Interaction[commands.Bot]): Already-acknowledged button interaction.
        surface (Literal["feedback_button", "regen_button"]): Button surface name.
        reply_message_id (int): Discord reply message ID holding the button.
        content (str): Action token recorded in `access_denial` (`vote:up`, `vote:down`, `regen`).
        cooldown_seconds (int): Cooldown duration in seconds.
        now (datetime | None): Optional UTC timestamp override for deterministic tests.
    """
    user = interaction.user
    if user is None:
        return
    current_utc = _as_utc(dt=now if now is not None else datetime.now(tz=UTC))
    channel_id = interaction_channel_id(interaction=interaction)
    try:
        await record_user_restriction(
            target_user_id=user.id,
            kind="cooldown",
            source="button_spam",
            reason=BUTTON_SPAM_COOLDOWN_REASON,
            guild_id=interaction.guild_id,
            channel_id=channel_id,
            source_message_id=reply_message_id,
            expires_at=current_utc + timedelta(seconds=cooldown_seconds),
            created_at=current_utc,
        )
    except Exception as exc:
        # Broad on purpose: post-ack restriction write must not crash the handler or skip audit log.
        logfire.warn(
            "failed to record button-spam cooldown",
            surface=surface,
            user_id=user.id,
            channel_id=channel_id,
            reply_message_id=reply_message_id,
            error_type=type(exc).__name__,
            _exc_info=exc,
        )
    user_identity = extract_reply_user_identity(user=user)
    await record_access_denial(
        restriction="cooldown",
        surface=surface,
        user_id=user.id,
        user_name=user.name,
        user_display_name=user.display_name,
        user_global_name=user_identity.global_name,
        user_avatar_url=user_identity.avatar_url,
        guild_id=interaction.guild_id,
        channel_id=channel_id,
        source_message_id=reply_message_id,
        content=content,
        notice_sent="ephemeral",
        remaining_seconds=cooldown_seconds,
    )


async def reject_restricted_slash_interaction(
    interaction: Interaction[commands.Bot],
    config: LLMConfig,
    log_event: str,
    surface: AccessDenialSurface,
    content: str | None = None,
) -> bool:
    """Refuses a banned or cooled-down user's slash invocation before `defer()`, returning True when blocked.

    Sends the notice publicly outside the per-(channel, user) anti-flood window and ephemerally
    inside it, then records the blocked attempt in `access_denial` after acknowledging.

    Args:
        interaction (Interaction[commands.Bot]): Incoming slash command interaction.
        config (LLMConfig): Runtime LLM config carrying ban and cooldown settings.
        log_event (str): Structured `logfire.info` event message identifying the entry point.
        surface (AccessDenialSurface): Slash command surface name for the audit log.
        content (str | None): Optional user-supplied prompt or query text to audit.
    """
    user = interaction.user
    if user is None:
        return False
    denial = await check_ai_access_denial(user_id=user.id, config=config)
    if denial is None:
        return False
    channel_id = interaction_channel_id(interaction=interaction)
    is_public = allow_public_ban_notice(channel_id=channel_id, user_id=user.id)
    logfire.info(
        log_event,
        restriction=denial.kind,
        remaining_seconds=denial.remaining_seconds,
        user_id=user.id,
        user_name=user.name,
        display_name=user.display_name,
        channel_id=channel_id,
        guild_id=interaction.guild_id,
        ephemeral=not is_public,
    )
    await interaction.response.send_message(
        content=denial.notice, ephemeral=not is_public, allowed_mentions=AllowedMentions.none()
    )
    user_identity = extract_reply_user_identity(user=user)
    await record_access_denial(
        restriction=denial.kind,
        surface=surface,
        user_id=user.id,
        user_name=user.name,
        user_display_name=user.display_name,
        user_global_name=user_identity.global_name,
        user_avatar_url=user_identity.avatar_url,
        guild_id=interaction.guild_id,
        channel_id=channel_id,
        source_message_id=interaction.id,
        content=content,
        notice_sent="public" if is_public else "ephemeral",
        remaining_seconds=denial.remaining_seconds,
    )
    return True
