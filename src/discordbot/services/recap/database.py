"""Persistent annual recap status and prompt tracking (`data/database/reply.db`).

Owns the `recap_record` table on the shared `reply.db` engine via `open_reply_session`. Omits
`from __future__ import annotations` so SQLAlchemy resolves `Mapped[datetime]` at class-build
time without ruff's `TC` rules hiding `datetime` under `TYPE_CHECKING`.
"""

from typing import cast, get_args
from datetime import datetime
from contextlib import AbstractAsyncContextManager

from pydantic import Field, BaseModel, ConfigDict
from sqlalchemy import (
    Text,
    Float,
    Index,
    String,
    Boolean,
    Integer,
    DateTime,
    BigInteger,
    UniqueConstraint,
    text,
    select,
    update,
)
from sqlalchemy.orm import Mapped, DeclarativeBase, mapped_column
from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession

from discordbot.utils.timezone import as_taipei as _as_taipei
from discordbot.utils.timezone import database_now as _database_now
from discordbot.utils.sqlite_config import open_reply_session
from discordbot.services.recap.models import RecapStatus, RecapScopeType

_MAX_ERROR_CHARS = 1000


class Base(DeclarativeBase):
    """Base class for annual recap tables stored in `reply.db`."""


class RecapRecordRow(Base):
    """One user or guild annual recap lifecycle record in `reply.db`."""

    __tablename__ = "recap_record"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    scope_type: Mapped[str] = mapped_column(String(length=16), nullable=False)
    scope_id: Mapped[int] = mapped_column(BigInteger, nullable=False)
    year: Mapped[int] = mapped_column(Integer, nullable=False)
    status: Mapped[str] = mapped_column(String(length=16), default="pending", nullable=False)
    attempts: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    last_error: Mapped[str | None] = mapped_column(Text, nullable=True)
    title: Mapped[str | None] = mapped_column(Text, nullable=True)
    card_count: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    prompt_shown_count: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    viewed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    notify_on_ready: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    notified_dm_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    cost_usd: Mapped[float | None] = mapped_column(Float, nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=_database_now, nullable=False
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=_database_now, onupdate=_database_now, nullable=False
    )
    completed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)

    __table_args__ = (
        UniqueConstraint("scope_type", "scope_id", "year", name="uq_recap_record_scope_year"),
        Index("ix_recap_record_status_year", "status", "year"),
    )


class RecapRecord(BaseModel):
    """Immutable snapshot of one `recap_record` row with Asia/Taipei timestamps."""

    model_config = ConfigDict(frozen=True)

    id: int = Field(..., description="Surrogate integer primary key.")
    scope_type: RecapScopeType = Field(..., description="Recap target scope (`user` or `guild`).")
    scope_id: int = Field(..., description="Discord user ID or guild ID.")
    year: int = Field(..., description="Calendar year covered by the recap.")
    status: RecapStatus = Field(..., description="Lifecycle state of this recap.")
    attempts: int = Field(..., ge=0, description="Number of generation attempts started.")
    last_error: str | None = Field(
        default=None, description="Bounded error message from the most recent failed attempt."
    )
    title: str | None = Field(
        default=None, description="Generated annual persona title once ready."
    )
    card_count: int = Field(default=0, ge=0, description="Number of rendered PNG cards saved.")
    prompt_shown_count: int = Field(
        default=0, ge=0, description="Number of QA reply ready-footers shown for this recap."
    )
    viewed_at: datetime | None = Field(
        default=None, description="First Asia/Taipei timestamp when the user viewed this recap."
    )
    notify_on_ready: bool = Field(
        default=False, description="Whether to DM the user as soon as generation finishes."
    )
    notified_dm_at: datetime | None = Field(
        default=None, description="Asia/Taipei timestamp when the ready DM was delivered."
    )
    cost_usd: float | None = Field(
        default=None, description="Estimated total USD cost recorded on completion."
    )
    created_at: datetime = Field(..., description="Row creation timestamp in Asia/Taipei.")
    updated_at: datetime = Field(
        ..., description="Most recent row update timestamp in Asia/Taipei."
    )
    completed_at: datetime | None = Field(
        default=None, description="Asia/Taipei timestamp when generation marked ready."
    )


def _cast_scope_type(value: str) -> RecapScopeType:
    """Narrows a stored scope string to `RecapScopeType`, defaulting unknown values to `'user'`."""
    return "guild" if value == "guild" else "user"


def _cast_status(value: str) -> RecapStatus:
    """Narrows a stored status string to `RecapStatus`, defaulting unknown values to `'pending'`."""
    if value in get_args(tp=RecapStatus):
        return cast("RecapStatus", value)
    return "pending"


def _row_to_record(row: RecapRecordRow) -> RecapRecord:
    """Maps a `RecapRecordRow` ORM instance to an immutable `RecapRecord`."""
    return RecapRecord(
        id=row.id,
        scope_type=_cast_scope_type(value=row.scope_type),
        scope_id=row.scope_id,
        year=row.year,
        status=_cast_status(value=row.status),
        attempts=row.attempts,
        last_error=row.last_error,
        title=row.title,
        card_count=row.card_count,
        prompt_shown_count=row.prompt_shown_count,
        viewed_at=_as_taipei(dt=row.viewed_at) if row.viewed_at is not None else None,
        notify_on_ready=row.notify_on_ready,
        notified_dm_at=(
            _as_taipei(dt=row.notified_dm_at) if row.notified_dm_at is not None else None
        ),
        cost_usd=row.cost_usd,
        created_at=_as_taipei(dt=row.created_at),
        updated_at=_as_taipei(dt=row.updated_at),
        completed_at=_as_taipei(dt=row.completed_at) if row.completed_at is not None else None,
    )


class RecapDatabase(BaseModel):
    """Async repository for `recap_record` rows on the shared `reply.db` engine."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    engine: AsyncEngine | None = Field(
        default=None,
        description="Optional explicit async engine override; None uses the shared `reply.db` engine.",
    )

    def _open_session(self) -> AbstractAsyncContextManager[AsyncSession]:
        """Opens an async session against the configured or shared `reply.db` engine."""
        return open_reply_session(engine=self.engine)

    async def get_record(
        self, scope_type: RecapScopeType, scope_id: int, year: int
    ) -> RecapRecord | None:
        """Returns the persisted recap record for `(scope_type, scope_id, year)`, or None."""
        async with self._open_session() as session:
            row = await session.scalar(
                statement=select(RecapRecordRow).where(
                    RecapRecordRow.scope_type == scope_type,
                    RecapRecordRow.scope_id == scope_id,
                    RecapRecordRow.year == year,
                )
            )
        return _row_to_record(row=row) if row is not None else None

    async def list_ready_years(self, scope_type: RecapScopeType, scope_id: int) -> list[int]:
        """Returns all years with `status == 'ready'` for `(scope_type, scope_id)`, newest first."""
        async with self._open_session() as session:
            years = (
                await session.scalars(
                    statement=select(RecapRecordRow.year)
                    .where(
                        RecapRecordRow.scope_type == scope_type,
                        RecapRecordRow.scope_id == scope_id,
                        RecapRecordRow.status == "ready",
                    )
                    .order_by(RecapRecordRow.year.desc())
                )
            ).all()
        return list(years)

    async def upsert_pending(
        self,
        scope_type: RecapScopeType,
        scope_id: int,
        year: int,
        notify_on_ready: bool = False,
        force: bool = False,
    ) -> RecapRecord:
        """Creates or updates a recap record to `pending` inside a `BEGIN IMMEDIATE` transaction.

        When `force=False`, never resets a `ready` record and leaves an in-flight `generating`
        record running (upgrading `notify_on_ready` to True when requested). When `force=True`,
        resets status, attempts, and prompt/view/notification markers for a fresh regeneration.

        Args:
            scope_type (RecapScopeType): Target scope (`'user'` or `'guild'`).
            scope_id (int): Discord user ID or guild ID.
            year (int): Target recap year.
            notify_on_ready (bool): Whether to DM the user when generation finishes.
            force (bool): Whether to reset an existing `ready` or `generating` record.
        """
        now = _database_now()
        async with self._open_session() as session:
            await session.execute(statement=text(text="BEGIN IMMEDIATE"))
            row = await session.scalar(
                statement=select(RecapRecordRow).where(
                    RecapRecordRow.scope_type == scope_type,
                    RecapRecordRow.scope_id == scope_id,
                    RecapRecordRow.year == year,
                )
            )
            if row is None:
                row = RecapRecordRow(
                    scope_type=scope_type,
                    scope_id=scope_id,
                    year=year,
                    status="pending",
                    attempts=0,
                    last_error=None,
                    title=None,
                    card_count=0,
                    prompt_shown_count=0,
                    viewed_at=None,
                    notify_on_ready=notify_on_ready,
                    notified_dm_at=None,
                    cost_usd=None,
                    created_at=now,
                    updated_at=now,
                    completed_at=None,
                )
                session.add(instance=row)
            elif force:
                row.status = "pending"
                row.attempts = 0
                row.last_error = None
                row.title = None
                row.card_count = 0
                row.prompt_shown_count = 0
                row.viewed_at = None
                row.notify_on_ready = notify_on_ready
                row.notified_dm_at = None
                row.cost_usd = None
                row.completed_at = None
                row.updated_at = now
            elif row.status == "ready":
                # Never reset a ready recap when `force=False`.
                pass
            elif row.status == "generating":
                if notify_on_ready and not row.notify_on_ready:
                    row.notify_on_ready = True
                    row.updated_at = now
            else:
                row.status = "pending"
                row.last_error = None
                if notify_on_ready:
                    row.notify_on_ready = True
                row.updated_at = now
            await session.commit()
            await session.refresh(instance=row)
        return _row_to_record(row=row)

    async def mark_generating(
        self, scope_type: RecapScopeType, scope_id: int, year: int, force: bool = False
    ) -> RecapRecord | None:
        """Marks a recap `generating` and increments `attempts`, skipping `ready` unless `force=True`."""
        now = _database_now()
        async with self._open_session() as session:
            await session.execute(statement=text(text="BEGIN IMMEDIATE"))
            row = await session.scalar(
                statement=select(RecapRecordRow).where(
                    RecapRecordRow.scope_type == scope_type,
                    RecapRecordRow.scope_id == scope_id,
                    RecapRecordRow.year == year,
                )
            )
            if row is None:
                return None
            if row.status == "ready" and not force:
                return _row_to_record(row=row)
            row.status = "generating"
            row.attempts += 1
            row.last_error = None
            row.updated_at = now
            await session.commit()
            await session.refresh(instance=row)
        return _row_to_record(row=row)

    async def mark_ready(  # noqa: PLR0913 -- maps directly to completion columns
        self,
        scope_type: RecapScopeType,
        scope_id: int,
        year: int,
        title: str,
        card_count: int,
        cost_usd: float | None = None,
    ) -> RecapRecord | None:
        """Marks a recap `ready` with its title, rendered card count, and optional USD cost."""
        now = _database_now()
        async with self._open_session() as session:
            await session.execute(statement=text(text="BEGIN IMMEDIATE"))
            row = await session.scalar(
                statement=select(RecapRecordRow).where(
                    RecapRecordRow.scope_type == scope_type,
                    RecapRecordRow.scope_id == scope_id,
                    RecapRecordRow.year == year,
                )
            )
            if row is None:
                return None
            row.status = "ready"
            row.title = title
            row.card_count = card_count
            row.cost_usd = cost_usd
            row.last_error = None
            row.completed_at = now
            row.updated_at = now
            await session.commit()
            await session.refresh(instance=row)
        return _row_to_record(row=row)

    async def mark_failed(
        self, scope_type: RecapScopeType, scope_id: int, year: int, error: str
    ) -> RecapRecord | None:
        """Records a failed attempt unless the row is already `ready`."""
        now = _database_now()
        async with self._open_session() as session:
            await session.execute(statement=text(text="BEGIN IMMEDIATE"))
            row = await session.scalar(
                statement=select(RecapRecordRow).where(
                    RecapRecordRow.scope_type == scope_type,
                    RecapRecordRow.scope_id == scope_id,
                    RecapRecordRow.year == year,
                )
            )
            if row is None:
                return None
            if row.status == "ready":
                return _row_to_record(row=row)
            row.status = "failed"
            row.last_error = error[:_MAX_ERROR_CHARS]
            row.updated_at = now
            await session.commit()
            await session.refresh(instance=row)
        return _row_to_record(row=row)

    async def mark_viewed(self, scope_type: RecapScopeType, scope_id: int, year: int) -> bool:
        """Stamps `viewed_at` the first time a ready recap is opened, suppressing future footers."""
        now = _database_now()
        async with self._open_session() as session:
            result = await session.execute(
                statement=update(RecapRecordRow)
                .where(
                    RecapRecordRow.scope_type == scope_type,
                    RecapRecordRow.scope_id == scope_id,
                    RecapRecordRow.year == year,
                    RecapRecordRow.viewed_at.is_(None),
                )
                .values(viewed_at=now, updated_at=now)
            )
            await session.commit()
        return bool(getattr(result, "rowcount", 0))

    async def mark_dm_notified(self, scope_type: RecapScopeType, scope_id: int, year: int) -> bool:
        """Stamps `notified_dm_at` once a ready DM notification has been sent."""
        now = _database_now()
        async with self._open_session() as session:
            result = await session.execute(
                statement=update(RecapRecordRow)
                .where(
                    RecapRecordRow.scope_type == scope_type,
                    RecapRecordRow.scope_id == scope_id,
                    RecapRecordRow.year == year,
                    RecapRecordRow.notified_dm_at.is_(None),
                )
                .values(notified_dm_at=now, updated_at=now)
            )
            await session.commit()
        return bool(getattr(result, "rowcount", 0))

    async def consume_ready_prompt(
        self, scope_type: RecapScopeType, scope_id: int, year: int, max_shows: int
    ) -> bool:
        """Atomically claims one QA ready-footer impression when ready, unviewed, and under cap.

        Args:
            scope_type (RecapScopeType): Target scope (`'user'` or `'guild'`).
            scope_id (int): Discord user ID or guild ID.
            year (int): Target recap year.
            max_shows (int): Maximum number of ready-footer impressions allowed.
        """
        if max_shows <= 0:
            return False
        now = _database_now()
        async with self._open_session() as session:
            result = await session.execute(
                statement=update(RecapRecordRow)
                .where(
                    RecapRecordRow.scope_type == scope_type,
                    RecapRecordRow.scope_id == scope_id,
                    RecapRecordRow.year == year,
                    RecapRecordRow.status == "ready",
                    RecapRecordRow.viewed_at.is_(None),
                    RecapRecordRow.prompt_shown_count < max_shows,
                )
                .values(prompt_shown_count=RecapRecordRow.prompt_shown_count + 1, updated_at=now)
            )
            await session.commit()
        return bool(getattr(result, "rowcount", 0))

    async def list_pending_dm_notifications(self, year: int) -> list[RecapRecord]:
        """Returns ready records for `year` awaiting their one-shot DM notification."""
        async with self._open_session() as session:
            rows = (
                await session.scalars(
                    statement=select(RecapRecordRow)
                    .where(
                        RecapRecordRow.year == year,
                        RecapRecordRow.status == "ready",
                        RecapRecordRow.notify_on_ready.is_(True),
                        RecapRecordRow.notified_dm_at.is_(None),
                    )
                    .order_by(RecapRecordRow.completed_at.asc(), RecapRecordRow.id.asc())
                )
            ).all()
        return [_row_to_record(row=row) for row in rows]
