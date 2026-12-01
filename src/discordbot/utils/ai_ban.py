"""Operator AI ban checks, temporary user cooldown persistence, access-denial audit log, and public-notice anti-flood.

Owns the `user_cooldown` and `access_denial` tables in `data/database/reply.db` so every cog
enforcing AI access restrictions can read active cooldowns and record blocked attempts without
importing across peer cogs. Omits `from __future__ import annotations` so SQLAlchemy resolves
`Mapped[datetime]` at class-build time without ruff's `TC` rules hiding `datetime` under
`TYPE_CHECKING`.
"""

import math
from time import monotonic
from typing import Any, Final, Literal
from datetime import UTC, datetime

import logfire
from nextcord import Interaction, AllowedMentions
from pydantic import Field, BaseModel, PrivateAttr
from sqlalchemy import Text, Index, Integer, DateTime, select
from nextcord.ext import commands
from sqlalchemy.orm import Mapped, DeclarativeBase, mapped_column

from discordbot.utils.lru import BoundedLRU
from discordbot.typings.llm import LLMConfig
from discordbot.typings.config import load_bot_config
from discordbot.utils.timezone import database_now as _database_now
from discordbot.utils.sqlite_config import open_reply_session

BAN_PUBLIC_NOTICE_COOLDOWN_SECONDS: Final[float] = 300.0
BAN_NOTICE_CACHE_MAX_ENTRIES: Final[int] = 4096
ACCESS_DENIAL_CONTENT_MAX_CHARS: Final[int] = 2000

AccessRestriction = Literal["ban", "cooldown"]
AccessDenialSurface = Literal[
    "gateway",
    "ask",
    "deep_research",
    "memory_regenerate",
    "memory_catchup",
    "feedback_button",
    "regen_button",
]
AccessDenialNotice = Literal["public", "ephemeral", "suppressed"]


class Base(DeclarativeBase):
    """Base class for AI access-restriction tables stored in `reply.db`."""


class UserCooldownRow(Base):
    """One model-triggered temporary AI cooldown persisted in `reply.db`."""

    __tablename__ = "user_cooldown"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    target_user_id: Mapped[int] = mapped_column(Integer, nullable=False)
    triggered_by_user_id: Mapped[int] = mapped_column(Integer, nullable=False)
    guild_id: Mapped[int | None] = mapped_column(Integer, nullable=True)
    channel_id: Mapped[int] = mapped_column(Integer, nullable=False)
    source_message_id: Mapped[int] = mapped_column(Integer, nullable=False)
    reply_message_id: Mapped[int | None] = mapped_column(Integer, nullable=True)
    model: Mapped[str] = mapped_column(Text, nullable=False)
    reason: Mapped[str] = mapped_column(Text, nullable=False)
    expires_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)

    __table_args__ = (Index("ix_user_cooldown_target_expires", "target_user_id", "expires_at"),)


class AccessDenialRow(Base):
    """Audit row for one blocked ban/cooldown attempt across any AI entry point."""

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


class ActiveCooldown(BaseModel):
    """An active temporary AI cooldown row normalized to UTC with remaining duration."""

    id: int = Field(..., description="Primary key of the active `user_cooldown` row.")
    target_user_id: int = Field(..., description="Discord user ID currently under cooldown.")
    triggered_by_user_id: int = Field(
        ..., description="Discord user ID whose message triggered the cooldown."
    )
    guild_id: int | None = Field(
        default=None, description="Discord guild ID where the cooldown was issued, or None in DM."
    )
    channel_id: int = Field(..., description="Discord channel ID where the cooldown was issued.")
    source_message_id: int = Field(
        ..., description="Triggering Discord message ID that produced the cooldown."
    )
    reply_message_id: int | None = Field(
        default=None, description="Bot reply message ID that carried the `<cooldown>` marker."
    )
    model: str = Field(..., description="Answer model name that emitted the `<cooldown>` marker.")
    reason: str = Field(..., description="Model-provided reason recorded with the cooldown.")
    expires_at: datetime = Field(..., description="UTC timestamp when the cooldown expires.")
    created_at: datetime = Field(..., description="UTC timestamp when the cooldown was issued.")
    remaining_seconds: int = Field(
        ...,
        ge=1,
        description="Whole seconds remaining until `expires_at` (rounded up, at least 1).",
    )


class AIAccessDenial(BaseModel):
    """Result of checking whether a user is blocked by an operator ban or an active cooldown."""

    kind: AccessRestriction = Field(
        ..., description="Whether the refusal came from a permanent ban or a temporary cooldown."
    )
    notice: str = Field(..., description="Rendered user-facing refusal notice.")
    remaining_seconds: int | None = Field(
        default=None,
        description="Whole seconds remaining for a temporary cooldown, or None for a permanent ban.",
    )


def _as_utc(dt: datetime) -> datetime:
    """Returns `dt` normalized to UTC, interpreting naive SQLite timestamps as UTC."""
    if dt.tzinfo is None:
        return dt.replace(tzinfo=UTC)
    return dt.astimezone(tz=UTC)


def format_remaining_cooldown(seconds: float) -> str:
    """Formats a remaining cooldown duration in Traditional Chinese.

    Args:
        seconds (int | float): Remaining duration in seconds.
    """
    total = max(1, math.ceil(seconds))
    if total < 60:
        return f"{total} 秒"
    if total < 3600:
        minutes, secs = divmod(total, 60)
        return f"{minutes} 分 {secs} 秒" if secs else f"{minutes} 分"
    hours, rem = divmod(total, 3600)
    minutes = rem // 60
    return f"{hours} 小時 {minutes} 分" if minutes else f"{hours} 小時"


def render_cooldown_notice(template: str, remaining_seconds: float) -> str:
    """Substitutes `{remaining}` in `template` without failing on unrelated braces.

    Args:
        template (str): Cooldown notice template from `[global.reply].cooldown_notice`.
        remaining_seconds (int | float): Remaining cooldown duration in seconds.
    """
    return template.replace("{remaining}", format_remaining_cooldown(seconds=remaining_seconds))


async def record_user_cooldown(  # noqa: PLR0913 -- maps directly to user_cooldown columns
    target_user_id: int,
    triggered_by_user_id: int,
    guild_id: int | None,
    channel_id: int,
    source_message_id: int,
    reply_message_id: int | None,
    model: str,
    reason: str,
    expires_at: datetime,
    created_at: datetime | None = None,
) -> int:
    """Persists one temporary cooldown row in UTC and returns its autoincrement ID.

    Args:
        target_user_id (int): Discord user ID placed on cooldown.
        triggered_by_user_id (int): Discord user ID whose message triggered the turn.
        guild_id (int | None): Discord guild ID, or None in DM.
        channel_id (int): Discord channel ID where the turn ran.
        source_message_id (int): Triggering Discord message ID.
        reply_message_id (int | None): Bot reply message ID carrying the `<cooldown>` marker.
        model (str): Answer model name that emitted the marker.
        reason (str): Model-provided reason text.
        expires_at (datetime): Timestamp when the cooldown ends (normalized to UTC).
        created_at (datetime | None): Timestamp when the cooldown began; defaults to UTC now.
    """
    created_utc = _as_utc(dt=created_at if created_at is not None else datetime.now(tz=UTC))
    expires_utc = _as_utc(dt=expires_at)
    row = UserCooldownRow(
        target_user_id=target_user_id,
        triggered_by_user_id=triggered_by_user_id,
        guild_id=guild_id,
        channel_id=channel_id,
        source_message_id=source_message_id,
        reply_message_id=reply_message_id,
        model=model,
        reason=reason,
        expires_at=expires_utc,
        created_at=created_utc,
    )
    async with open_reply_session() as session, session.begin():
        session.add(instance=row)
        await session.flush()
        return row.id


async def get_active_cooldown(user_id: int, now: datetime | None = None) -> ActiveCooldown | None:
    """Returns `user_id`'s latest unexpired cooldown row at `now`, or None when none is active.

    Args:
        user_id (int): Discord user ID to look up.
        now (datetime | None): Comparison timestamp (normalized to UTC); defaults to UTC now.
    """
    current_utc = _as_utc(dt=now if now is not None else datetime.now(tz=UTC))
    async with open_reply_session() as session:
        row = (
            await session.execute(
                statement=select(UserCooldownRow)
                .where(
                    UserCooldownRow.target_user_id == user_id,
                    # SQLite stores UTC wall-clock text without offset; pass UTC datetime.
                    UserCooldownRow.expires_at > current_utc,
                )
                .order_by(UserCooldownRow.expires_at.desc(), UserCooldownRow.id.desc())
                .limit(limit=1)
            )
        ).scalar_one_or_none()
    if row is None:
        return None
    expires_utc = _as_utc(dt=row.expires_at)
    created_utc = _as_utc(dt=row.created_at)
    if expires_utc <= current_utc:
        return None
    remaining = max(1, math.ceil((expires_utc - current_utc).total_seconds()))
    return ActiveCooldown(
        id=row.id,
        target_user_id=row.target_user_id,
        triggered_by_user_id=row.triggered_by_user_id,
        guild_id=row.guild_id,
        channel_id=row.channel_id,
        source_message_id=row.source_message_id,
        reply_message_id=row.reply_message_id,
        model=row.model,
        reason=row.reason,
        expires_at=expires_utc,
        created_at=created_utc,
        remaining_seconds=remaining,
    )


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


_public_notice_cooldown = BanNoticeCooldown()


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


def ban_notice_for_user(user_id: int, config: LLMConfig | None = None) -> str | None:
    """Returns the ban notice text if `user_id` is permanently banned, else None.

    Reads `config` when provided, or the live `[global.reply]` section from `load_bot_config()`.

    Args:
        user_id (int): Discord user ID to check.
        config (LLMConfig | None): Optional runtime LLM config; defaults to `load_bot_config()`.
    """
    if config is not None:
        return config.banned_user_notice if user_id in config.banned_user_ids else None
    reply = load_bot_config().global_config.reply
    return reply.banned_user_notice if user_id in reply.banned_user_ids else None


async def check_ai_access_denial(
    user_id: int, config: LLMConfig | None = None, now: datetime | None = None
) -> AIAccessDenial | None:
    """Returns the refusal notice when `user_id` is permanently banned or on active cooldown.

    Checks permanent bans first (zero DB reads when banned), then checks `user_cooldown` in
    `reply.db` only when `cooldown_enabled` is true.

    Args:
        user_id (int): Discord user ID to check.
        config (LLMConfig | None): Optional runtime LLM config; defaults to `load_bot_config()`.
        now (datetime | None): Optional comparison timestamp for deterministic tests.
    """
    ban_notice = ban_notice_for_user(user_id=user_id, config=config)
    if ban_notice is not None:
        return AIAccessDenial(kind="ban", notice=ban_notice)
    if config is not None:
        cooldown_enabled = config.cooldown_enabled
        cooldown_notice = config.cooldown_notice
    else:
        reply = load_bot_config().global_config.reply
        cooldown_enabled = reply.cooldown_enabled
        cooldown_notice = reply.cooldown_notice
    if not cooldown_enabled:
        return None
    active = await get_active_cooldown(user_id=user_id, now=now)
    if active is None:
        return None
    return AIAccessDenial(
        kind="cooldown",
        notice=render_cooldown_notice(
            template=cooldown_notice, remaining_seconds=active.remaining_seconds
        ),
        remaining_seconds=active.remaining_seconds,
    )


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
        guild_id (int | None): Discord guild ID, or None in DM.
        source_message_id (int | None): Discord message ID (gateway/buttons) or interaction ID (slash).
        content (str | None): Attempted prompt or action token, clipped to 2000 characters.
        remaining_seconds (int | None): Remaining cooldown seconds, or None for permanent ban.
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
    await record_access_denial(
        restriction=denial.kind,
        surface=surface,
        user_id=user.id,
        user_name=user.name,
        user_display_name=user.display_name,
        guild_id=interaction.guild_id,
        channel_id=channel_id,
        source_message_id=interaction.id,
        content=content,
        notice_sent="public" if is_public else "ephemeral",
        remaining_seconds=denial.remaining_seconds,
    )
    return True
