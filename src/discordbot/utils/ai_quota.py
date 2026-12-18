"""Per-user AI spend quota persistence, status calculation, refusal notices, and warning footers.

Owns the `user_quota_window` table in `data/database/reply.db` and queries `reply_turn` plus
`research` via SQLAlchemy Core so `utils/` never imports peer cogs. Omits
`from __future__ import annotations` so SQLAlchemy resolves `Mapped[datetime]` at class-build
time without ruff's `TC` rules hiding `datetime` under `TYPE_CHECKING`.
"""

import re
import math
from typing import Any, Final
from datetime import datetime, timedelta

import logfire
from nextcord import Interaction, HTTPException, AllowedMentions
from pydantic import Field, BaseModel, ConfigDict
from sqlalchemy import Float, Integer, DateTime, func, table, column, select
from sqlalchemy.exc import IntegrityError, OperationalError
from sqlalchemy.orm import Mapped, DeclarativeBase, mapped_column
from sqlalchemy.sql.selectable import Select

from discordbot.utils.ai_ban import (
    AIAccessDenial,
    BanNoticeCooldown,
    AccessDenialNotice,
    AccessDenialSurface,
    record_access_denial,
    interaction_channel_id,
    format_remaining_cooldown,
)
from discordbot.typings.config import QuotaWindowMode, ResolvedQuotaPolicy, load_bot_config
from discordbot.utils.timezone import as_taipei, database_now
from discordbot.utils.reply_users import extract_reply_user_identity
from discordbot.utils.sqlite_config import open_reply_session
from discordbot.utils.discord_errors import report_discord_failure

_QUOTA_NOTICE_PLACEHOLDER_RE: Final[re.Pattern[str]] = re.compile(
    r"\{remaining\}|\{reset_at\}|\{used_pct\}"
)

_REPLY_TURN_TABLE = table(
    "reply_turn",
    column("author_id", Integer),
    column("cost_usd", Float),
    column("input_tokens", Integer),
    column("output_tokens", Integer),
    column("created_at", DateTime(timezone=True)),
)
_RESEARCH_TABLE = table(
    "research",
    column("owner_id", Integer),
    column("cost_usd", Float),
    column("input_tokens", Integer),
    column("output_tokens", Integer),
    column("created_at", DateTime(timezone=True)),
)


class Base(DeclarativeBase):
    """Base class for per-user AI quota tables stored in `reply.db`."""


class UserQuotaWindowRow(Base):
    """Anchored AI spend quota window anchor timestamp for one Discord user in `reply.db`."""

    __tablename__ = "user_quota_window"

    user_id: Mapped[int] = mapped_column(Integer, primary_key=True)
    window_started_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=database_now, nullable=False
    )


class QuotaStatus(BaseModel):
    """Point-in-time per-user AI spend quota status reusable across enforcement and `/usage`."""

    user_id: int = Field(..., description="Discord user ID this quota status belongs to.")
    enabled: bool = Field(..., description="Whether quota enforcement is active for this user.")
    window_mode: QuotaWindowMode = Field(..., description="Effective quota window mode.")
    window_hours: float = Field(..., description="Effective quota window duration in hours.")
    max_cost_usd: float = Field(..., description="Effective maximum spend in USD per window.")
    warning_threshold: float = Field(
        ..., description="Effective near-limit warning threshold ratio in `[0.0, 1.0]`."
    )
    usage_footer_note: str = Field(
        ..., description="Effective optional short footer note for `/usage`."
    )
    notice: str = Field(..., description="Effective quota-exceeded notice template.")
    window_active: bool = Field(
        ..., description="Whether the user currently has an active spend window."
    )
    window_started_at: datetime | None = Field(
        default=None,
        description=(
            "Asia/Taipei timestamp when the current window started (or oldest turn in rolling "
            "mode), or None when inactive."
        ),
    )
    used_cost_usd: float = Field(
        default=0.0, ge=0.0, description="Total USD AI spend accumulated within the active window."
    )
    remaining_cost_usd: float = Field(
        ..., ge=0.0, description="Remaining USD budget in the current window, floored at 0.0."
    )
    used_ratio: float = Field(
        default=0.0,
        ge=0.0,
        description="Fraction of `max_cost_usd` consumed (`used_cost_usd / max_cost_usd`).",
    )
    turns_in_window: int = Field(
        default=0,
        ge=0,
        description="Total reply turns and research runs counted in the current window.",
    )
    input_tokens_in_window: int = Field(
        default=0,
        ge=0,
        description="Total input tokens across reply turns and research runs in the current window.",
    )
    output_tokens_in_window: int = Field(
        default=0,
        ge=0,
        description="Total output tokens across reply turns and research runs in the current window.",
    )
    total_tokens_in_window: int = Field(
        default=0,
        ge=0,
        description="Total tokens (`input_tokens_in_window + output_tokens_in_window`) in the current window.",
    )
    reset_at: datetime | None = Field(
        default=None,
        description="Asia/Taipei timestamp when quota next resets or drops below limit, or None.",
    )
    remaining_seconds: int | None = Field(
        default=None,
        ge=1,
        description="Whole seconds remaining until `reset_at` (rounded up, at least 1), or None.",
    )
    exceeded: bool = Field(
        default=False,
        description="Whether enforcement is enabled and window spend has reached `max_cost_usd`.",
    )


_public_quota_notice_cooldown = BanNoticeCooldown()


def allow_public_quota_notice(channel_id: int, user_id: int, now: float | None = None) -> bool:
    """Checks the per-(channel, user) anti-flood window for a public quota-exceeded notice.

    Args:
        channel_id (int): Discord channel or DM ID where the notice would be posted.
        user_id (int): Quota-exceeded Discord user ID.
        now (float | None): Optional monotonic clock reading for deterministic tests.
    """
    return _public_quota_notice_cooldown.allow_public_notice(
        channel_id=channel_id, user_id=user_id, now=now
    )


def reset_quota_notice_cooldown() -> None:
    """Clears the process-wide public quota-notice cooldown table."""
    _public_quota_notice_cooldown.clear()


def _as_naive_taipei(dt: datetime) -> datetime:
    """Converts `dt` to naive Asia/Taipei wall-clock time matching `reply_turn` and `research`."""
    return as_taipei(dt=dt).replace(tzinfo=None)


def _is_missing_table_error(exc: OperationalError) -> bool:
    """Returns whether `exc` is SQLite reporting an uninitialized/missing table."""
    return "no such table" in str(exc).lower()


class _WindowMetrics(BaseModel):
    """Internal window aggregate passed into `_build_status`."""

    model_config = ConfigDict(frozen=True)

    window_active: bool = Field(default=False, description="Whether a quota window is active.")
    window_started_at: datetime | None = Field(
        default=None, description="Timezone-aware start of the active window, if any."
    )
    used_cost_usd: float = Field(default=0.0, description="Total USD spend inside the window.")
    turns_in_window: int = Field(default=0, description="Number of AI turns inside the window.")
    input_tokens_in_window: int = Field(
        default=0, description="Total input tokens inside the window."
    )
    output_tokens_in_window: int = Field(
        default=0, description="Total output tokens inside the window."
    )
    reset_at: datetime | None = Field(
        default=None, description="Timezone-aware reset or release timestamp, if any."
    )


def _build_status(
    user_id: int, policy: ResolvedQuotaPolicy, current_taipei: datetime, metrics: _WindowMetrics
) -> QuotaStatus:
    """Assembles a `QuotaStatus` from resolved policy and window aggregates."""
    clamped_used = max(0.0, metrics.used_cost_usd)
    clamped_input = max(0, metrics.input_tokens_in_window)
    clamped_output = max(0, metrics.output_tokens_in_window)
    remaining_cost = max(0.0, policy.max_cost_usd - clamped_used)
    used_ratio = clamped_used / policy.max_cost_usd
    remaining_seconds: int | None = None
    if metrics.reset_at is not None:
        delta_seconds = (metrics.reset_at - current_taipei).total_seconds()
        if delta_seconds > 0:
            remaining_seconds = max(1, math.ceil(delta_seconds))
    return QuotaStatus(
        user_id=user_id,
        enabled=policy.enabled,
        window_mode=policy.window_mode,
        window_hours=policy.window_hours,
        max_cost_usd=policy.max_cost_usd,
        warning_threshold=policy.warning_threshold,
        usage_footer_note=policy.usage_footer_note,
        notice=policy.notice,
        window_active=metrics.window_active,
        window_started_at=metrics.window_started_at,
        used_cost_usd=clamped_used,
        remaining_cost_usd=remaining_cost,
        used_ratio=used_ratio,
        turns_in_window=metrics.turns_in_window,
        input_tokens_in_window=clamped_input,
        output_tokens_in_window=clamped_output,
        total_tokens_in_window=clamped_input + clamped_output,
        reset_at=metrics.reset_at,
        remaining_seconds=remaining_seconds,
        exceeded=policy.enabled and clamped_used >= policy.max_cost_usd,
    )


def _inactive_status(
    user_id: int, policy: ResolvedQuotaPolicy, current_taipei: datetime
) -> QuotaStatus:
    """Returns an empty, non-exceeded `QuotaStatus` for an inactive window or degraded DB."""
    return _build_status(
        user_id=user_id, policy=policy, current_taipei=current_taipei, metrics=_WindowMetrics()
    )


async def _execute_aggregate_or_zero(
    session: Any,  # noqa: ANN401 -- AsyncSession from open_reply_session
    stmt: Select[Any, Any, Any, Any],
    degrade_on_error: bool = True,
) -> tuple[float, int, int, int]:
    """Runs a `(SUM(cost), COUNT(*), SUM(input), SUM(output))` query, degrading to zeros if absent."""
    try:
        row = (await session.execute(statement=stmt)).one()
    except OperationalError as exc:
        if degrade_on_error and _is_missing_table_error(exc=exc):
            return 0.0, 0, 0, 0
        raise
    return float(row[0] or 0.0), int(row[1] or 0), int(row[2] or 0), int(row[3] or 0)


async def _execute_turn_rows_or_empty(
    session: Any,  # noqa: ANN401 -- AsyncSession from open_reply_session
    stmt: Select[Any, Any, Any, Any],
    degrade_on_error: bool = True,
) -> list[tuple[datetime, float, int, int]]:
    """Runs a `(created_at, cost_usd, input_tokens, output_tokens)` query, returning `[]` if absent."""
    try:
        rows = (await session.execute(statement=stmt)).all()
    except OperationalError as exc:
        if degrade_on_error and _is_missing_table_error(exc=exc):
            return []
        raise
    return [
        (
            as_taipei(dt=created_at),
            max(0.0, float(cost or 0.0)),
            max(0, int(input_tokens or 0)),
            max(0, int(output_tokens or 0)),
        )
        for created_at, cost, input_tokens, output_tokens in rows
    ]


def _rolling_reset_at(
    turns: list[tuple[datetime, float, int, int]],
    used_cost_usd: float,
    max_cost_usd: float,
    window_delta: timedelta,
) -> datetime | None:
    """Computes rolling-window `reset_at` from turns sorted ascending by timestamp."""
    if not turns:
        return None
    if used_cost_usd < max_cost_usd:
        return turns[0][0] + window_delta
    total = len(turns)
    idx = 0
    while idx < total:
        current_ts = turns[idx][0]
        while idx + 1 < total and turns[idx + 1][0] == current_ts:
            idx += 1
        remaining_after = math.fsum(cost for _, cost, _, _ in turns[idx + 1 :])
        if remaining_after < max_cost_usd:
            return current_ts + window_delta
        idx += 1
    return turns[-1][0] + window_delta


async def get_user_quota_status(
    user_id: int, now: datetime | None = None, degrade_on_error: bool = True
) -> QuotaStatus:
    """Returns read-only AI spend quota status for `user_id` using live hot-reloaded config.

    Never creates or modifies a `user_quota_window` row. When `degrade_on_error` is True
    (default), degrades to an inactive, non-exceeded status on SQLite `OperationalError` (such as
    uninitialized tables or a locked database); when False, propagates `OperationalError` so
    callers presenting ground-truth quota context can omit it instead of fabricating 0% usage.

    Args:
        user_id (int): Discord user ID to inspect.
        now (datetime | None): Optional timestamp override for deterministic tests.
        degrade_on_error (bool): Whether to swallow SQLite `OperationalError` as an inactive status.
    """
    policy = load_bot_config().global_config.reply.quota.for_user(user_id=user_id)
    current_taipei = as_taipei(dt=now) if now is not None else database_now()
    window_delta = timedelta(hours=policy.window_hours)

    try:
        async with open_reply_session() as session:
            if policy.window_mode == "anchored":
                window_row = await session.get(UserQuotaWindowRow, user_id)
                if window_row is None:
                    return _inactive_status(
                        user_id=user_id, policy=policy, current_taipei=current_taipei
                    )
                started_at = as_taipei(dt=window_row.window_started_at)
                expires_at = started_at + window_delta
                if current_taipei >= expires_at:
                    return _inactive_status(
                        user_id=user_id, policy=policy, current_taipei=current_taipei
                    )
                started_naive = _as_naive_taipei(dt=started_at)
                reply_stmt = select(
                    func.coalesce(func.sum(func.coalesce(_REPLY_TURN_TABLE.c.cost_usd, 0.0)), 0.0),
                    func.count(),
                    func.coalesce(func.sum(func.coalesce(_REPLY_TURN_TABLE.c.input_tokens, 0)), 0),
                    func.coalesce(
                        func.sum(func.coalesce(_REPLY_TURN_TABLE.c.output_tokens, 0)), 0
                    ),
                ).where(
                    _REPLY_TURN_TABLE.c.author_id == user_id,
                    _REPLY_TURN_TABLE.c.created_at >= started_naive,
                )
                research_stmt = select(
                    func.coalesce(func.sum(func.coalesce(_RESEARCH_TABLE.c.cost_usd, 0.0)), 0.0),
                    func.count(),
                    func.coalesce(func.sum(func.coalesce(_RESEARCH_TABLE.c.input_tokens, 0)), 0),
                    func.coalesce(func.sum(func.coalesce(_RESEARCH_TABLE.c.output_tokens, 0)), 0),
                ).where(
                    _RESEARCH_TABLE.c.owner_id == user_id,
                    _RESEARCH_TABLE.c.created_at >= started_naive,
                )
                reply_cost, reply_count, reply_in, reply_out = await _execute_aggregate_or_zero(
                    session=session, stmt=reply_stmt, degrade_on_error=degrade_on_error
                )
                (
                    research_cost,
                    research_count,
                    research_in,
                    research_out,
                ) = await _execute_aggregate_or_zero(
                    session=session, stmt=research_stmt, degrade_on_error=degrade_on_error
                )
                return _build_status(
                    user_id=user_id,
                    policy=policy,
                    current_taipei=current_taipei,
                    metrics=_WindowMetrics(
                        window_active=True,
                        window_started_at=started_at,
                        used_cost_usd=math.fsum([max(0.0, reply_cost), max(0.0, research_cost)]),
                        turns_in_window=reply_count + research_count,
                        input_tokens_in_window=max(0, reply_in) + max(0, research_in),
                        output_tokens_in_window=max(0, reply_out) + max(0, research_out),
                        reset_at=expires_at,
                    ),
                )

            cutoff_naive = _as_naive_taipei(dt=current_taipei - window_delta)
            reply_rows_stmt = (
                select(
                    _REPLY_TURN_TABLE.c.created_at,
                    func.coalesce(_REPLY_TURN_TABLE.c.cost_usd, 0.0),
                    func.coalesce(_REPLY_TURN_TABLE.c.input_tokens, 0),
                    func.coalesce(_REPLY_TURN_TABLE.c.output_tokens, 0),
                )
                .where(
                    _REPLY_TURN_TABLE.c.author_id == user_id,
                    _REPLY_TURN_TABLE.c.created_at > cutoff_naive,
                )
                .order_by(_REPLY_TURN_TABLE.c.created_at.asc())
            )
            research_rows_stmt = (
                select(
                    _RESEARCH_TABLE.c.created_at,
                    func.coalesce(_RESEARCH_TABLE.c.cost_usd, 0.0),
                    func.coalesce(_RESEARCH_TABLE.c.input_tokens, 0),
                    func.coalesce(_RESEARCH_TABLE.c.output_tokens, 0),
                )
                .where(
                    _RESEARCH_TABLE.c.owner_id == user_id,
                    _RESEARCH_TABLE.c.created_at > cutoff_naive,
                )
                .order_by(_RESEARCH_TABLE.c.created_at.asc())
            )
            turns = await _execute_turn_rows_or_empty(
                session=session, stmt=reply_rows_stmt, degrade_on_error=degrade_on_error
            )
            turns.extend(
                await _execute_turn_rows_or_empty(
                    session=session, stmt=research_rows_stmt, degrade_on_error=degrade_on_error
                )
            )
            turns.sort(key=lambda item: item[0])
            used_cost = math.fsum(cost for _, cost, _, _ in turns)
            input_tokens = sum(in_tok for _, _, in_tok, _ in turns)
            output_tokens = sum(out_tok for _, _, _, out_tok in turns)
            reset_at = _rolling_reset_at(
                turns=turns,
                used_cost_usd=used_cost,
                max_cost_usd=policy.max_cost_usd,
                window_delta=window_delta,
            )
            return _build_status(
                user_id=user_id,
                policy=policy,
                current_taipei=current_taipei,
                metrics=_WindowMetrics(
                    window_active=bool(turns),
                    window_started_at=turns[0][0] if turns else None,
                    used_cost_usd=used_cost,
                    turns_in_window=len(turns),
                    input_tokens_in_window=input_tokens,
                    output_tokens_in_window=output_tokens,
                    reset_at=reset_at,
                ),
            )
    except OperationalError as exc:
        if not degrade_on_error:
            raise
        if _is_missing_table_error(exc=exc):
            logfire.debug(
                "user_quota_window table absent; skipping quota status query", user_id=user_id
            )
            return _inactive_status(user_id=user_id, policy=policy, current_taipei=current_taipei)
        logfire.warn(
            "AI quota status query failed on SQLite OperationalError",
            user_id=user_id,
            error_type=type(exc).__name__,
            _exc_info=exc,
        )
        return _inactive_status(user_id=user_id, policy=policy, current_taipei=current_taipei)


async def ensure_anchored_window_started(user_id: int, now: datetime | None = None) -> None:
    """Starts or refreshes `user_id`'s anchored quota window if missing or expired.

    No-op when quota is disabled for `user_id` or `window_mode != "anchored"`. Swallows missing-
    table and concurrent-insert races so AI turns never crash over quota bookkeeping.

    Args:
        user_id (int): Discord user ID executing an AI turn.
        now (datetime | None): Optional timestamp override for deterministic tests.
    """
    policy = load_bot_config().global_config.reply.quota.for_user(user_id=user_id)
    if not policy.enabled or policy.window_mode != "anchored":
        return
    current_taipei = as_taipei(dt=now) if now is not None else database_now()
    window_delta = timedelta(hours=policy.window_hours)

    try:
        async with open_reply_session() as session, session.begin():
            row = await session.get(UserQuotaWindowRow, user_id)
            if row is None:
                session.add(
                    instance=UserQuotaWindowRow(user_id=user_id, window_started_at=current_taipei)
                )
            else:
                started_at = as_taipei(dt=row.window_started_at)
                if current_taipei >= started_at + window_delta:
                    row.window_started_at = current_taipei
    except IntegrityError:
        # Another concurrent turn for the same user inserted the initial anchor first.
        return
    except OperationalError as exc:
        if _is_missing_table_error(exc=exc):
            logfire.debug(
                "user_quota_window table absent; skipping anchored window start", user_id=user_id
            )
            return
        logfire.warn(
            "failed to start anchored AI quota window",
            user_id=user_id,
            error_type=type(exc).__name__,
            _exc_info=exc,
        )


def render_quota_notice(template: str, status: QuotaStatus) -> str:
    """Renders a quota-exceeded notice safely without exposing raw USD amounts.

    Substitutes `{remaining}`, `{reset_at}`, and `{used_pct}` while dropping lines whose
    placeholder is unavailable (`reset_at` or `remaining_seconds` is None).

    Args:
        template (str): Notice template from the resolved quota policy.
        status (QuotaStatus): Current quota status for the user.
    """
    formatted_remaining = (
        format_remaining_cooldown(seconds=status.remaining_seconds)
        if status.remaining_seconds is not None
        else None
    )
    formatted_reset_at = (
        f"<t:{int(status.reset_at.timestamp())}:R>" if status.reset_at is not None else None
    )
    formatted_used_pct = f"{round(status.used_ratio * 100)}%"

    replacements: dict[str, str] = {"{used_pct}": formatted_used_pct}
    if formatted_remaining is not None:
        replacements["{remaining}"] = formatted_remaining
    if formatted_reset_at is not None:
        replacements["{reset_at}"] = formatted_reset_at

    output_lines: list[str] = []
    for line in template.splitlines():
        if "{remaining}" in line and formatted_remaining is None:
            continue
        if "{reset_at}" in line and formatted_reset_at is None:
            continue
        rendered_line = _QUOTA_NOTICE_PLACEHOLDER_RE.sub(
            repl=lambda match: replacements.get(match.group(0), match.group(0)), string=line
        )
        output_lines.append(rendered_line)
    rendered = "\n".join(output_lines)
    rendered = re.sub(pattern=r"\n{3,}", repl="\n\n", string=rendered)
    return rendered.strip()


def used_percent(used_ratio: float, exceeded: bool = False) -> int:
    """Returns the display percentage in `[0, 100]` without rounding non-exceeded to 100.

    Args:
        used_ratio (float): Fraction of the quota window currently used.
        exceeded (bool): Whether the user has reached or exceeded 100% of their quota.
    """
    if exceeded:
        return 100
    clamped = min(max(used_ratio, 0.0), 1.0)
    pct = round(clamped * 100)
    if pct >= 100:
        return 99
    return max(0, pct)


def format_compact_tokens(total_tokens: int) -> str:
    """Formats a non-negative token total compactly (e.g. `0`, `842`, `18.4k`, `1.42M`).

    Args:
        total_tokens (int): Combined input and output token count in the current window.
    """
    count = max(0, total_tokens)
    if count < 1_000:
        return str(count)
    if count < 999_950:
        return f"{count / 1_000:.1f}".rstrip("0").rstrip(".") + "k"
    if count < 999_950_000:
        return f"{count / 1_000_000:.2f}".rstrip("0").rstrip(".") + "M"
    return f"{count / 1_000_000_000:.2f}".rstrip("0").rstrip(".") + "B"


def format_quota_warning_footer(status: QuotaStatus) -> str | None:
    """Returns a subtle Discord subtext warning line when spend reaches `warning_threshold`.

    Never exposes raw USD spend or limits. Returns None when quota is disabled, warnings are
    disabled (`warning_threshold == 0.0`), or spend is below `warning_threshold`.

    Args:
        status (QuotaStatus): Post-turn quota status for the user.
    """
    if not status.enabled or status.warning_threshold <= 0.0:
        return None
    if status.used_ratio < status.warning_threshold:
        return None
    if status.used_ratio >= 1.0:
        if status.remaining_seconds is not None:
            remaining = format_remaining_cooldown(seconds=status.remaining_seconds)
            return f"-# 本輪 AI 額度已用滿 (距離重置還剩 {remaining}, 可用 /usage 查看)"
        return "-# 本輪 AI 額度已用滿 (可用 /usage 查看重置時間)"
    pct = used_percent(used_ratio=status.used_ratio, exceeded=False)
    return f"-# 本輪 AI 額度已用 {pct}% (可用 /usage 查看重置時間)"


async def check_ai_quota_denial(
    user_id: int, now: datetime | None = None
) -> AIAccessDenial | None:
    """Returns a rendered quota denial when `user_id` has exceeded their AI spend quota, or None.

    Short-circuits before querying `reply.db` when quota is disabled for `user_id`.

    Args:
        user_id (int): Discord user ID to check.
        now (datetime | None): Optional timestamp override for deterministic tests.
    """
    policy = load_bot_config().global_config.reply.quota.for_user(user_id=user_id)
    if not policy.enabled:
        return None
    status = await get_user_quota_status(user_id=user_id, now=now)
    if not status.exceeded:
        return None
    return AIAccessDenial(
        kind="quota",
        notice=render_quota_notice(template=status.notice, status=status),
        remaining_seconds=status.remaining_seconds,
    )


async def reject_quota_exceeded_slash_interaction(
    interaction: Interaction[Any],
    log_event: str,
    surface: AccessDenialSurface,
    content: str | None = None,
) -> bool:
    """Refuses a quota-exceeded user's slash command ephemerally before `defer()`, returning True.

    Records the blocked attempt in `access_denial` with `restriction="quota"` after sending the
    ephemeral notice.

    Args:
        interaction (Interaction[Any]): Incoming slash command interaction.
        log_event (str): Structured `logfire.info` event message identifying the entry point.
        surface (AccessDenialSurface): Slash command surface name for the audit log.
        content (str | None): Optional user-supplied prompt or topic text to audit.
    """
    user = interaction.user
    if user is None:
        return False
    denial = await check_ai_quota_denial(user_id=user.id)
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
        ephemeral=True,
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
            not_found_message="quota rejection interaction expired before notice could be sent",
            forbidden_message="missing permission to send ephemeral quota notice",
            other_message="failed to send ephemeral quota notice",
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
        source_message_id=interaction.id,
        content=content,
        notice_sent=notice_sent,
        remaining_seconds=denial.remaining_seconds,
    )
    return True
