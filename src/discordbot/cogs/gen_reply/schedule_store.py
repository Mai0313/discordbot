"""SQLAlchemy ORM persistence for inline scheduled tasks stored in `data/database/reply.db`.

Owns its own `Base` metadata on `reply.db` and omits `from __future__ import annotations` so
SQLAlchemy resolves `Mapped[datetime]` at class-build time without ruff's `TC` rules hiding
`datetime` under `TYPE_CHECKING`.
"""

from typing import Literal, cast
from datetime import datetime, timedelta
from collections.abc import Sequence

from pydantic import Field, BaseModel, ConfigDict
from sqlalchemy import Text, Index, Integer, DateTime, func, select
from sqlalchemy.orm import Mapped, DeclarativeBase, mapped_column
from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession

from discordbot.utils.timezone import as_taipei
from discordbot.utils.timezone import database_now as _database_now
from discordbot.utils.sqlite_config import open_reply_session
from discordbot.cogs.gen_reply.schedule_spec import (
    MIN_FIRST_RUN_LEAD_MINUTES,
    ONCE_CATCHUP_WINDOW_SECONDS,
    MAX_ACTIVE_SCHEDULES_PER_USER,
    MAX_STORED_SCHEDULES_PER_USER,
    OnceSchedule,
    ScheduleSpec,
    CalendarSchedule,
    IntervalSchedule,
    ResumeSchedulePayload,
    SetScheduleCreatePayload,
    compute_next_run,
    parse_schedule_id,
    format_schedule_human,
    parse_schedule_spec_json,
    parse_set_schedule_payload,
)

ScheduleStatus = Literal["active", "stopped", "completed"]
ScheduleOpAction = Literal["create", "resume", "stop", "remove"]


class Base(DeclarativeBase):
    """Base class for the `scheduled_task` table stored in `reply.db`."""


class ScheduledTaskRow(Base):
    """One user-owned scheduled reminder/task persisted in `reply.db`."""

    __tablename__ = "scheduled_task"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    user_id: Mapped[int] = mapped_column(Integer, nullable=False)
    guild_id: Mapped[int | None] = mapped_column(Integer, nullable=True)
    channel_id: Mapped[int] = mapped_column(Integer, nullable=False)
    source_message_id: Mapped[int] = mapped_column(Integer, nullable=False)
    status: Mapped[str] = mapped_column(Text, nullable=False)
    schedule_json: Mapped[str] = mapped_column(Text, nullable=False)
    prompt: Mapped[str] = mapped_column(Text, nullable=False)
    next_run_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    last_run_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    run_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=_database_now, nullable=False
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=_database_now, nullable=False
    )

    __table_args__ = (
        Index("ix_scheduled_task_status_next_run", "status", "next_run_at"),
        Index("ix_scheduled_task_user_status", "user_id", "status"),
    )


class ScheduledTask(BaseModel):
    """Domain view of a `scheduled_task` row with parsed `ScheduleSpec` and Taipei timestamps."""

    model_config = ConfigDict(frozen=True)

    id: int = Field(..., description="Primary key of the `scheduled_task` row.")
    user_id: int = Field(..., description="Discord user ID who owns this schedule.")
    guild_id: int | None = Field(
        default=None, description="Discord guild ID where the task runs, or None for a 1:1 DM."
    )
    channel_id: int = Field(..., description="Discord channel ID where the scheduled reply posts.")
    source_message_id: int = Field(
        ..., description="Discord message ID that created this schedule."
    )
    status: ScheduleStatus = Field(
        ..., description="Lifecycle state (`active`, `stopped`, or `completed`)."
    )
    spec: ScheduleSpec = Field(..., description="Validated schedule timing specification.")
    prompt: str = Field(..., description="Standalone prompt executed when the schedule fires.")
    next_run_at: datetime | None = Field(
        default=None, description="Next scheduled Asia/Taipei execution time, or None if inactive."
    )
    last_run_at: datetime | None = Field(
        default=None, description="Most recent Asia/Taipei execution time, or None if never fired."
    )
    run_count: int = Field(
        default=0, ge=0, description="Total number of times this task has fired."
    )
    created_at: datetime = Field(..., description="Asia/Taipei creation timestamp.")
    updated_at: datetime = Field(..., description="Asia/Taipei last-modified timestamp.")


class ScheduleOpOutcome(BaseModel):
    """Result of executing one inline `<set-schedule>`, `<stop-schedule>`, or `<remove-schedule>`."""

    model_config = ConfigDict(frozen=True)

    ok: bool = Field(..., description="Whether the operation succeeded and persisted.")
    action: ScheduleOpAction = Field(
        ..., description="Operation kind (`create`, `resume`, `stop`, or `remove`)."
    )
    task_id: int | None = Field(
        default=None, description="Affected schedule ID when known, else None."
    )
    schedule_label: str = Field(
        default="", description="Human-readable timing label for create/resume outcomes."
    )
    next_run_at: datetime | None = Field(
        default=None, description="Next Asia/Taipei execution timestamp on create/resume."
    )
    error_reason: str = Field(
        default="", description="Concise Traditional Chinese failure reason when `ok` is False."
    )


def _row_to_task(row: ScheduledTaskRow) -> ScheduledTask:
    """Converts an ORM row to a `ScheduledTask` with Asia/Taipei timestamps."""
    return ScheduledTask(
        id=row.id,
        user_id=row.user_id,
        guild_id=row.guild_id,
        channel_id=row.channel_id,
        source_message_id=row.source_message_id,
        status=cast("ScheduleStatus", row.status),
        spec=parse_schedule_spec_json(raw_json=row.schedule_json),
        prompt=row.prompt,
        next_run_at=as_taipei(dt=row.next_run_at) if row.next_run_at is not None else None,
        last_run_at=as_taipei(dt=row.last_run_at) if row.last_run_at is not None else None,
        run_count=row.run_count,
        created_at=as_taipei(dt=row.created_at),
        updated_at=as_taipei(dt=row.updated_at),
    )


async def list_user_schedules(
    user_id: int,
    statuses: Sequence[ScheduleStatus] = ("active", "stopped"),
    guild_id: int | None = None,
    include_all_compartments: bool = True,
    engine: AsyncEngine | None = None,
) -> list[ScheduledTask]:
    """Returns schedules owned by `user_id` filtered to `statuses` and optional compartment.

    Outside 1:1 DMs (`include_all_compartments=False`), guild turns see only schedules belonging to
    that guild and guildless non-DM turns (`guild_id is None`) see none.

    Args:
        user_id (int): Discord user ID whose schedules to read.
        statuses (Sequence[ScheduleStatus]): Allowed statuses (defaults to active and stopped).
        guild_id (int | None): Current guild ID when scoping to a single guild compartment.
        include_all_compartments (bool): True in 1:1 DMs (owner sees all compartments), False elsewhere.
        engine (AsyncEngine | None): Optional SQLite engine override for tests.
    """
    if not statuses:
        return []
    if not include_all_compartments and guild_id is None:
        return []
    stmt = select(ScheduledTaskRow).where(
        ScheduledTaskRow.user_id == user_id, ScheduledTaskRow.status.in_(statuses)
    )
    if not include_all_compartments:
        stmt = stmt.where(ScheduledTaskRow.guild_id == guild_id)
    async with open_reply_session(engine=engine) as session:
        rows = (await session.scalars(statement=stmt.order_by(ScheduledTaskRow.id.asc()))).all()
    return [_row_to_task(row=row) for row in rows]


async def list_due_schedules(
    now: datetime | None = None,
    limit: int = 20,
    exclude_ids: Sequence[int] = (),
    engine: AsyncEngine | None = None,
) -> list[ScheduledTask]:
    """Returns up to `limit` active schedules whose `next_run_at <= now`, oldest due first.

    Args:
        now (datetime | None): Reference instant (normalized to Asia/Taipei; defaults to now).
        limit (int): Maximum number of due rows fetched per poll tick.
        exclude_ids (Sequence[int]): Task IDs currently in flight or deferred to skip.
        engine (AsyncEngine | None): Optional SQLite engine override for tests.
    """
    now_taipei = as_taipei(dt=now) if now is not None else _database_now()
    stmt = select(ScheduledTaskRow).where(
        ScheduledTaskRow.status == "active",
        ScheduledTaskRow.next_run_at.is_not(None),
        ScheduledTaskRow.next_run_at <= now_taipei,
    )
    if exclude_ids:
        stmt = stmt.where(ScheduledTaskRow.id.not_in(exclude_ids))
    async with open_reply_session(engine=engine) as session:
        rows = (
            await session.scalars(
                statement=stmt.order_by(
                    ScheduledTaskRow.next_run_at.asc(), ScheduledTaskRow.id.asc()
                ).limit(limit)
            )
        ).all()
    return [_row_to_task(row=row) for row in rows]


async def get_next_scheduled_run(
    exclude_ids: Sequence[int] = (), engine: AsyncEngine | None = None
) -> datetime | None:
    """Returns the earliest `next_run_at` among active schedules, or None when none exist.

    Args:
        exclude_ids (Sequence[int]): Task IDs currently in flight or deferred to skip.
        engine (AsyncEngine | None): Optional SQLite engine override for tests.
    """
    stmt = select(ScheduledTaskRow.next_run_at).where(
        ScheduledTaskRow.status == "active", ScheduledTaskRow.next_run_at.is_not(None)
    )
    if exclude_ids:
        stmt = stmt.where(ScheduledTaskRow.id.not_in(exclude_ids))
    async with open_reply_session(engine=engine) as session:
        earliest = await session.scalar(
            statement=stmt.order_by(
                ScheduledTaskRow.next_run_at.asc(), ScheduledTaskRow.id.asc()
            ).limit(1)
        )
    return as_taipei(dt=earliest) if earliest is not None else None


async def _count_user_schedules(
    session: AsyncSession, user_id: int, status: ScheduleStatus | None = None
) -> int:
    """Returns the count of rows owned by `user_id`, optionally filtered to `status`."""
    stmt = select(func.count(ScheduledTaskRow.id)).where(ScheduledTaskRow.user_id == user_id)
    if status is not None:
        stmt = stmt.where(ScheduledTaskRow.status == status)
    return int((await session.scalar(statement=stmt)) or 0)


async def _prune_completed_if_at_cap(session: AsyncSession, user_id: int) -> bool:
    """Frees one stored slot by pruning the oldest `completed` row if `user_id` is at cap.

    Returns whether the user now has room below `MAX_STORED_SCHEDULES_PER_USER`.
    """
    total = await _count_user_schedules(session=session, user_id=user_id)
    if total < MAX_STORED_SCHEDULES_PER_USER:
        return True
    overflow = total - MAX_STORED_SCHEDULES_PER_USER + 1
    completed_rows = (
        await session.scalars(
            statement=select(ScheduledTaskRow)
            .where(ScheduledTaskRow.user_id == user_id, ScheduledTaskRow.status == "completed")
            .order_by(ScheduledTaskRow.updated_at.asc(), ScheduledTaskRow.id.asc())
            .limit(overflow)
        )
    ).all()
    if len(completed_rows) < overflow:
        return False
    for row in completed_rows:
        await session.delete(instance=row)
    await session.flush()
    return True


def _resolve_next_run(
    spec: ScheduleSpec, now_taipei: datetime, source_created_at: datetime | None = None
) -> datetime | None:
    """Computes the next run after `now_taipei`, allowing a slow-reply grace window for `once`.

    When a one-shot `run_at` was strictly after `source_created_at` (valid when the user asked)
    but elapsed while the reply streamed (`run_at <= now_taipei`), clamps `next_run_at` to
    `now_taipei` so the scheduler fires immediately unless past `ONCE_CATCHUP_WINDOW_SECONDS`.
    """
    next_run = compute_next_run(spec=spec, after=now_taipei)
    if (
        next_run is None
        and isinstance(spec, OnceSchedule)
        and source_created_at is not None
        and spec.run_at > source_created_at
        and (now_taipei - spec.run_at).total_seconds() <= ONCE_CATCHUP_WINDOW_SECONDS
    ):
        return now_taipei
    return next_run


def _validate_create_payload(
    payload: SetScheduleCreatePayload,
    now_taipei: datetime,
    source_created_at: datetime | None = None,
    min_lead_exempt: bool = False,
) -> tuple[ScheduleSpec, datetime] | str:
    """Anchors an omitted `interval.start_at` and resolves the first run, or returns the refusal.

    Unless `min_lead_exempt`, a one-shot sooner than `MIN_FIRST_RUN_LEAD_MINUTES` is refused and a
    recurring schedule starts from its first occurrence past that point.
    """
    spec = payload.spec
    if isinstance(spec, IntervalSchedule) and spec.start_at is None:
        # Anchor missing `start_at` at `now + step` so restart/next-run math stays deterministic.
        spec = spec.model_copy(update={"start_at": now_taipei + spec.step})
    next_run = _resolve_next_run(
        spec=spec, now_taipei=now_taipei, source_created_at=source_created_at
    )
    if next_run is None:
        return "排程時間必須在未來"
    if min_lead_exempt:
        return spec, next_run
    # Whole minutes, so "in 30 minutes" still passes when the model drops the seconds.
    earliest = (source_created_at or now_taipei).replace(second=0, microsecond=0) + timedelta(
        minutes=MIN_FIRST_RUN_LEAD_MINUTES
    )
    if next_run < earliest:
        later_run = compute_next_run(spec=spec, after=earliest - timedelta(microseconds=1))
        if later_run is None:
            return f"第一次執行至少要在 {MIN_FIRST_RUN_LEAD_MINUTES} 分鐘後"
        next_run = later_run
    return spec, next_run


def _localize_parse_error(raw_error: str) -> str:
    """Maps a concise schema/math error string to a short Traditional Chinese footer message."""
    lowered = raw_error.lower()
    if "at least 1 hour" in lowered or "every_unit" in lowered:
        return "重複間隔最短為 1 小時"
    if "prompt" in lowered:
        return "缺少有效的提醒內容"
    if "end_at" in lowered:
        return "結束時間不可早於開始時間"
    return "排程格式無效"


def _prevalidate_set_raws(
    set_raws: Sequence[str],
    now_taipei: datetime,
    source_created_at: datetime | None = None,
    min_lead_exempt: bool = False,
) -> list[tuple[SetScheduleCreatePayload | ResumeSchedulePayload | None, str]]:
    """Pre-parses and validates every `<set-schedule>` payload before touching the DB."""
    parsed_sets: list[tuple[SetScheduleCreatePayload | ResumeSchedulePayload | None, str]] = []
    for raw in set_raws:
        try:
            parsed = parse_set_schedule_payload(raw=raw)
        except ValueError as exc:
            parsed_sets.append((None, _localize_parse_error(raw_error=str(exc))))
            continue
        if isinstance(parsed, SetScheduleCreatePayload):
            validated = _validate_create_payload(
                payload=parsed,
                now_taipei=now_taipei,
                source_created_at=source_created_at,
                min_lead_exempt=min_lead_exempt,
            )
            if isinstance(validated, str):
                parsed_sets.append((None, validated))
                continue
        parsed_sets.append((parsed, ""))
    return parsed_sets


async def apply_schedule_batch(  # noqa: PLR0913 -- carries caller scope, raw marker bodies, clock, and test engine
    user_id: int,
    guild_id: int | None,
    channel_id: int,
    source_message_id: int,
    remove_raws: Sequence[str] = (),
    stop_raws: Sequence[str] = (),
    set_raws: Sequence[str] = (),
    allow_all_compartments: bool | None = None,
    now: datetime | None = None,
    source_created_at: datetime | None = None,
    min_lead_exempt: bool = False,
    engine: AsyncEngine | None = None,
) -> list[ScheduleOpOutcome]:
    """Executes one reply's schedule markers atomically in `remove -> stop -> set` order.

    When a reply combines `<remove-schedule>` and `<set-schedule>` (modifying/rescheduling an
    existing task), every `<set-schedule>` payload is validated up front so an invalid replacement
    never deletes the user's old schedule. Outside 1:1 DMs (`allow_all_compartments=False`),
    `remove`, `stop`, and `resume` are confined to schedules in `guild_id`, while active (3) and
    stored (20) caps remain global per `user_id`.

    Args:
        user_id (int): Current speaker's Discord user ID (sole authorized owner).
        guild_id (int | None): Current guild ID, or None in a 1:1 DM.
        channel_id (int): Channel ID where created schedules will fire.
        source_message_id (int): Triggering Discord message ID.
        remove_raws (Sequence[str]): Raw `<remove-schedule>` marker bodies.
        stop_raws (Sequence[str]): Raw `<stop-schedule>` marker bodies.
        set_raws (Sequence[str]): Raw `<set-schedule>` marker bodies.
        allow_all_compartments (bool | None): Whether mutations may reach schedules from other
            compartments; defaults to `guild_id is None` (1:1 DM).
        now (datetime | None): Reference timestamp (normalized to Asia/Taipei; defaults to now).
        source_created_at (datetime | None): Optional triggering message timestamp used as a
            slow-reply grace anchor for `OnceSchedule` timestamps that elapsed mid-generation, and
            as the start of the `MIN_FIRST_RUN_LEAD_MINUTES` minimum.
        min_lead_exempt (bool): Whether created schedules may first run sooner than
            `MIN_FIRST_RUN_LEAD_MINUTES` (the bot owner).
        engine (AsyncEngine | None): Optional SQLite engine override for tests.
    """
    cross_compartment = (
        guild_id is None if allow_all_compartments is None else allow_all_compartments
    )
    now_taipei = as_taipei(dt=now) if now is not None else _database_now()
    source_taipei = as_taipei(dt=source_created_at) if source_created_at is not None else None
    parsed_sets = _prevalidate_set_raws(
        set_raws=set_raws,
        now_taipei=now_taipei,
        source_created_at=source_taipei,
        min_lead_exempt=min_lead_exempt,
    )

    # Guard modify/reschedule (`remove` + `set` in one turn): never delete old schedule if the
    # replacement `<set-schedule>` is invalid.
    if remove_raws and set_raws and any(item is None for item, _ in parsed_sets):
        return [
            ScheduleOpOutcome(ok=False, action="create", error_reason=err)
            for item, err in parsed_sets
            if item is None
        ]

    outcomes: list[ScheduleOpOutcome] = []
    async with open_reply_session(engine=engine) as session:
        for raw in remove_raws:
            outcomes.append(
                await _apply_remove_in_session(
                    session=session,
                    user_id=user_id,
                    guild_id=guild_id,
                    allow_all_compartments=cross_compartment,
                    raw=raw,
                )
            )
        for raw in stop_raws:
            outcomes.append(
                await _apply_stop_in_session(
                    session=session,
                    user_id=user_id,
                    guild_id=guild_id,
                    allow_all_compartments=cross_compartment,
                    raw=raw,
                    now_taipei=now_taipei,
                )
            )
        for parsed_item, err in parsed_sets:
            if parsed_item is None:
                outcomes.append(ScheduleOpOutcome(ok=False, action="create", error_reason=err))
            elif isinstance(parsed_item, ResumeSchedulePayload):
                outcomes.append(
                    await _apply_resume_in_session(
                        session=session,
                        user_id=user_id,
                        guild_id=guild_id,
                        allow_all_compartments=cross_compartment,
                        task_id=parsed_item.resume_id,
                        now_taipei=now_taipei,
                        source_created_at=source_taipei,
                    )
                )
            else:
                outcomes.append(
                    await _apply_create_in_session(
                        session=session,
                        user_id=user_id,
                        guild_id=guild_id,
                        channel_id=channel_id,
                        source_message_id=source_message_id,
                        payload=parsed_item,
                        now_taipei=now_taipei,
                        source_created_at=source_taipei,
                        min_lead_exempt=min_lead_exempt,
                    )
                )
        await session.commit()
    return outcomes


async def _load_accessible_row(
    session: AsyncSession,
    task_id: int,
    user_id: int,
    guild_id: int | None,
    allow_all_compartments: bool,
) -> ScheduledTaskRow | None:
    """Returns `task_id`'s row only when owned by `user_id` and visible in this compartment."""
    row = await session.get(entity=ScheduledTaskRow, ident=task_id)
    if row is None or row.user_id != user_id:
        return None
    if allow_all_compartments:
        return row
    if guild_id is not None and row.guild_id == guild_id:
        return row
    return None


async def _apply_remove_in_session(
    session: AsyncSession,
    user_id: int,
    guild_id: int | None,
    allow_all_compartments: bool,
    raw: str,
) -> ScheduleOpOutcome:
    """Deletes one schedule owned by `user_id` inside an open transaction."""
    try:
        task_id = parse_schedule_id(raw=raw)
    except ValueError:
        return ScheduleOpOutcome(ok=False, action="remove", error_reason="排程編號無效")
    row = await _load_accessible_row(
        session=session,
        task_id=task_id,
        user_id=user_id,
        guild_id=guild_id,
        allow_all_compartments=allow_all_compartments,
    )
    if row is None:
        return ScheduleOpOutcome(
            ok=False, action="remove", task_id=task_id, error_reason=f"找不到你的排程 #{task_id}"
        )
    await session.delete(instance=row)
    await session.flush()
    return ScheduleOpOutcome(ok=True, action="remove", task_id=task_id)


async def _apply_stop_in_session(  # noqa: PLR0913 -- carries session, compartment scope, raw payload, and clock
    session: AsyncSession,
    user_id: int,
    guild_id: int | None,
    allow_all_compartments: bool,
    raw: str,
    now_taipei: datetime,
) -> ScheduleOpOutcome:
    """Pauses one active schedule owned by `user_id` inside an open transaction."""
    try:
        task_id = parse_schedule_id(raw=raw)
    except ValueError:
        return ScheduleOpOutcome(ok=False, action="stop", error_reason="排程編號無效")
    row = await _load_accessible_row(
        session=session,
        task_id=task_id,
        user_id=user_id,
        guild_id=guild_id,
        allow_all_compartments=allow_all_compartments,
    )
    if row is None:
        return ScheduleOpOutcome(
            ok=False, action="stop", task_id=task_id, error_reason=f"找不到你的排程 #{task_id}"
        )
    if row.status != "active":
        return ScheduleOpOutcome(
            ok=False,
            action="stop",
            task_id=task_id,
            error_reason=f"排程 #{task_id} 目前不是進行中狀態",
        )
    row.status = "stopped"
    row.next_run_at = None
    row.updated_at = now_taipei
    await session.flush()
    return ScheduleOpOutcome(ok=True, action="stop", task_id=task_id)


async def _apply_resume_in_session(  # noqa: PLR0913 -- carries session, compartment scope, task id, and clock
    session: AsyncSession,
    user_id: int,
    guild_id: int | None,
    allow_all_compartments: bool,
    task_id: int,
    now_taipei: datetime,
    source_created_at: datetime | None = None,
) -> ScheduleOpOutcome:
    """Resumes one stopped schedule owned by `user_id` if under the active cap and still valid."""
    row = await _load_accessible_row(
        session=session,
        task_id=task_id,
        user_id=user_id,
        guild_id=guild_id,
        allow_all_compartments=allow_all_compartments,
    )
    if row is None:
        return ScheduleOpOutcome(
            ok=False, action="resume", task_id=task_id, error_reason=f"找不到你的排程 #{task_id}"
        )
    if row.status != "stopped":
        return ScheduleOpOutcome(
            ok=False,
            action="resume",
            task_id=task_id,
            error_reason=f"排程 #{task_id} 目前不是已暫停狀態",
        )
    active_count = await _count_user_schedules(session=session, user_id=user_id, status="active")
    if active_count >= MAX_ACTIVE_SCHEDULES_PER_USER:
        return ScheduleOpOutcome(
            ok=False,
            action="resume",
            task_id=task_id,
            error_reason=f"已達上限（最多 {MAX_ACTIVE_SCHEDULES_PER_USER} 個進行中排程）",
        )
    spec = parse_schedule_spec_json(raw_json=row.schedule_json)
    if (
        isinstance(spec, (IntervalSchedule, CalendarSchedule))
        and spec.max_runs is not None
        and row.run_count >= spec.max_runs
    ):
        return ScheduleOpOutcome(
            ok=False,
            action="resume",
            task_id=task_id,
            error_reason=f"排程 #{task_id} 已達執行次數上限",
        )
    next_run = _resolve_next_run(
        spec=spec, now_taipei=now_taipei, source_created_at=source_created_at
    )
    if next_run is None:
        return ScheduleOpOutcome(
            ok=False,
            action="resume",
            task_id=task_id,
            error_reason=f"排程 #{task_id} 已過期，請重新建立",
        )
    row.status = "active"
    row.next_run_at = next_run
    row.updated_at = now_taipei
    await session.flush()
    return ScheduleOpOutcome(
        ok=True,
        action="resume",
        task_id=task_id,
        schedule_label=format_schedule_human(spec=spec),
        next_run_at=next_run,
    )


async def _apply_create_in_session(  # noqa: PLR0913 -- maps directly to scheduled_task row fields
    session: AsyncSession,
    user_id: int,
    guild_id: int | None,
    channel_id: int,
    source_message_id: int,
    payload: SetScheduleCreatePayload,
    now_taipei: datetime,
    source_created_at: datetime | None = None,
    min_lead_exempt: bool = False,
) -> ScheduleOpOutcome:
    """Creates one active schedule owned by `user_id` if active and total caps allow."""
    validated = _validate_create_payload(
        payload=payload,
        now_taipei=now_taipei,
        source_created_at=source_created_at,
        min_lead_exempt=min_lead_exempt,
    )
    if isinstance(validated, str):
        return ScheduleOpOutcome(ok=False, action="create", error_reason=validated)
    spec, next_run = validated

    active_count = await _count_user_schedules(session=session, user_id=user_id, status="active")
    if active_count >= MAX_ACTIVE_SCHEDULES_PER_USER:
        return ScheduleOpOutcome(
            ok=False,
            action="create",
            error_reason=f"已達上限（最多 {MAX_ACTIVE_SCHEDULES_PER_USER} 個進行中排程）",
        )
    if not await _prune_completed_if_at_cap(session=session, user_id=user_id):
        return ScheduleOpOutcome(
            ok=False,
            action="create",
            error_reason=f"排程總數已達上限（最多 {MAX_STORED_SCHEDULES_PER_USER} 筆，請先刪除舊排程）",
        )
    row = ScheduledTaskRow(
        user_id=user_id,
        guild_id=guild_id,
        channel_id=channel_id,
        source_message_id=source_message_id,
        status="active",
        schedule_json=spec.model_dump_json(),
        prompt=payload.prompt,
        next_run_at=next_run,
        last_run_at=None,
        run_count=0,
        created_at=now_taipei,
        updated_at=now_taipei,
    )
    session.add(instance=row)
    await session.flush()
    return ScheduleOpOutcome(
        ok=True,
        action="create",
        task_id=row.id,
        schedule_label=format_schedule_human(spec=spec),
        next_run_at=next_run,
    )


async def update_schedule_after_fire(  # noqa: PLR0913 -- maps directly to post-fire schedule columns
    task_id: int,
    created_at: datetime,
    status: ScheduleStatus,
    next_run_at: datetime | None,
    last_run_at: datetime | None,
    run_count: int,
    updated_at: datetime | None = None,
    engine: AsyncEngine | None = None,
) -> bool:
    """Advances an active schedule row past one run; returns False if stopped, removed or replaced.

    Args:
        task_id (int): Primary key of the schedule row.
        created_at (datetime): When the claimed schedule was created. SQLite hands a deleted row's
            id to the next one, so the id alone would also match its replacement.
        status (ScheduleStatus): Resulting lifecycle status (`active` or `completed`).
        next_run_at (datetime | None): Next Asia/Taipei execution timestamp, or None when done.
        last_run_at (datetime | None): Asia/Taipei execution timestamp to stamp (or None on skip).
        run_count (int): Updated execution count.
        updated_at (datetime | None): Asia/Taipei modification timestamp (defaults to now).
        engine (AsyncEngine | None): Optional SQLite engine override for tests.
    """
    now_taipei = as_taipei(dt=updated_at) if updated_at is not None else _database_now()
    async with open_reply_session(engine=engine) as session:
        row = await session.get(entity=ScheduledTaskRow, ident=task_id)
        if (
            row is None
            or row.status != "active"
            or as_taipei(dt=row.created_at) != as_taipei(dt=created_at)
        ):
            return False
        row.status = status
        row.next_run_at = as_taipei(dt=next_run_at) if next_run_at is not None else None
        if last_run_at is not None:
            row.last_run_at = as_taipei(dt=last_run_at)
        row.run_count = run_count
        row.updated_at = now_taipei
        await session.commit()
    return True


async def stop_schedule_by_system(
    task_id: int,
    status: Literal["stopped", "completed"] = "stopped",
    updated_at: datetime | None = None,
    engine: AsyncEngine | None = None,
) -> bool:
    """Auto-stops or expires a schedule row (e.g. on 403/404, ban, or stale one-shot).

    Args:
        task_id (int): Primary key of the schedule row.
        status (Literal["stopped", "completed"]): Target inactive status.
        updated_at (datetime | None): Asia/Taipei modification timestamp (defaults to now).
        engine (AsyncEngine | None): Optional SQLite engine override for tests.
    """
    now_taipei = as_taipei(dt=updated_at) if updated_at is not None else _database_now()
    async with open_reply_session(engine=engine) as session:
        row = await session.get(entity=ScheduledTaskRow, ident=task_id)
        if row is None or row.status == status:
            return False
        row.status = status
        row.next_run_at = None
        row.updated_at = now_taipei
        await session.commit()
    return True
