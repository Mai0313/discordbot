"""Global Discord user profile registry stored in `data/database/reply.db`.

Owns the `reply_user` table so every AI reply, failure, feedback, research, and access-denial
write atomically records the user's global identity (`username`, `global_name`, `avatar_url`)
and `Asia/Taipei` activity bounds without importing across peer cogs. Omits
`from __future__ import annotations` so SQLAlchemy resolves `Mapped[datetime]` at class-build
time without ruff's TC rules hiding `datetime` under `TYPE_CHECKING`.
"""

from datetime import datetime
from collections.abc import Collection

from pydantic import Field, BaseModel, ConfigDict
from sqlalchemy import Text, Index, Integer, DateTime, func, select
from sqlalchemy.orm import Mapped, DeclarativeBase, mapped_column
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.dialects.sqlite import insert as sqlite_insert

from discordbot.utils.avatars import global_avatar_url
from discordbot.utils.timezone import as_taipei
from discordbot.utils.timezone import database_now as _database_now
from discordbot.utils.sqlite_config import open_reply_session


class Base(DeclarativeBase):
    """Base class for the `reply_user` profile table in `reply.db`."""


class ReplyUserRow(Base):
    """One Discord user's global identity and `Asia/Taipei` activity bounds in `reply.db`."""

    __tablename__ = "reply_user"

    user_id: Mapped[int] = mapped_column(Integer, primary_key=True)
    username: Mapped[str | None] = mapped_column(Text, nullable=True)
    global_name: Mapped[str | None] = mapped_column(Text, nullable=True)
    avatar_url: Mapped[str | None] = mapped_column(Text, nullable=True)
    first_seen_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=_database_now, nullable=False
    )
    last_seen_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=_database_now, nullable=False
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=_database_now, nullable=False
    )

    __table_args__ = (Index("ix_reply_user_last_seen_at", "last_seen_at"),)


class ReplyUserIdentity(BaseModel):
    """Global Discord identity fields extracted from a user or member object."""

    model_config = ConfigDict(frozen=True)

    user_id: int = Field(..., description="Discord user ID.")
    username: str | None = Field(
        default=None, description="Discord username (`user.name`), or None when blank or absent."
    )
    global_name: str | None = Field(
        default=None,
        description="Discord global display name (`user.global_name`), or None when absent.",
    )
    avatar_url: str | None = Field(
        default=None, description="Global or default Discord avatar URL, or None when absent."
    )


class ReplyUserProfile(BaseModel):
    """Persisted `reply_user` profile with `Asia/Taipei`-normalized activity timestamps."""

    model_config = ConfigDict(frozen=True)

    user_id: int = Field(..., description="Discord user ID.")
    username: str | None = Field(
        default=None, description="Latest non-blank Discord username recorded for this user."
    )
    global_name: str | None = Field(
        default=None,
        description="Latest non-blank Discord global display name recorded for this user.",
    )
    avatar_url: str | None = Field(
        default=None, description="Latest non-blank global or default avatar URL for this user."
    )
    first_seen_at: datetime = Field(
        ..., description="Earliest recorded interaction timestamp in `Asia/Taipei`."
    )
    last_seen_at: datetime = Field(
        ..., description="Latest recorded interaction timestamp in `Asia/Taipei`."
    )
    updated_at: datetime = Field(
        ..., description="Latest profile upsert timestamp in `Asia/Taipei`."
    )


def _clean_optional_text(value: object) -> str | None:
    """Strips whitespace from a string value and normalizes non-strings or blanks to None."""
    if not isinstance(value, str):
        return None
    cleaned = value.strip()
    return cleaned or None


def extract_reply_user_identity(user: object) -> ReplyUserIdentity:
    """Extracts global Discord identity fields defensively from a user, member, or stub object.

    Args:
        user (object): Discord user, member, or test stub exposing at least an integer `.id`.
    """
    user_id = getattr(user, "id", None)
    if not isinstance(user_id, int) or isinstance(user_id, bool):
        msg = f"user must have an integer id, got {type(user_id).__name__}"
        raise TypeError(msg)
    return ReplyUserIdentity(
        user_id=user_id,
        username=_clean_optional_text(value=getattr(user, "name", None)),
        global_name=_clean_optional_text(value=getattr(user, "global_name", None)),
        avatar_url=global_avatar_url(user=user),
    )


async def upsert_reply_user_in_session(  # noqa: PLR0913 -- maps directly to reply_user columns
    session: AsyncSession,
    user_id: int,
    username: str | None = None,
    global_name: str | None = None,
    avatar_url: str | None = None,
    seen_at: datetime | None = None,
) -> None:
    """Atomically inserts or updates one `reply_user` row inside an existing `reply.db` transaction.

    Preserves previously recorded non-null identity fields when a caller passes None or blank
    strings, keeps `first_seen_at` monotonic downward, and keeps `last_seen_at` and `updated_at`
    monotonic upward in `Asia/Taipei` wall-clock time.

    Args:
        session (AsyncSession): Active SQLAlchemy async session bound to `reply.db`.
        user_id (int): Discord user ID.
        username (str | None): Optional Discord username.
        global_name (str | None): Optional Discord global display name.
        avatar_url (str | None): Optional global or default avatar URL.
        seen_at (datetime | None): Optional observation timestamp (normalized to `Asia/Taipei`).
    """
    timestamp = as_taipei(dt=seen_at) if seen_at is not None else _database_now()
    stmt = sqlite_insert(table=ReplyUserRow).values(
        user_id=user_id,
        username=_clean_optional_text(value=username),
        global_name=_clean_optional_text(value=global_name),
        avatar_url=_clean_optional_text(value=avatar_url),
        first_seen_at=timestamp,
        last_seen_at=timestamp,
        updated_at=timestamp,
    )
    stmt = stmt.on_conflict_do_update(
        index_elements=[ReplyUserRow.user_id],
        set_={
            "username": func.coalesce(stmt.excluded.username, ReplyUserRow.username),
            "global_name": func.coalesce(stmt.excluded.global_name, ReplyUserRow.global_name),
            "avatar_url": func.coalesce(stmt.excluded.avatar_url, ReplyUserRow.avatar_url),
            "first_seen_at": func.min(ReplyUserRow.first_seen_at, stmt.excluded.first_seen_at),
            "last_seen_at": func.max(ReplyUserRow.last_seen_at, stmt.excluded.last_seen_at),
            "updated_at": func.max(ReplyUserRow.updated_at, stmt.excluded.updated_at),
        },
    )
    await session.execute(statement=stmt)


async def load_reply_users(user_ids: Collection[int]) -> dict[int, ReplyUserProfile]:
    """Loads `reply_user` profiles for `user_ids` from `reply.db`, keyed by `user_id`.

    Short-circuits to `{}` without opening a session when `user_ids` is empty.

    Args:
        user_ids (Collection[int]): Discord user IDs to look up.
    """
    target_ids = sorted(set(user_ids))
    if not target_ids:
        return {}
    async with open_reply_session() as session:
        rows = (
            (
                await session.execute(
                    statement=select(ReplyUserRow).where(ReplyUserRow.user_id.in_(target_ids))
                )
            )
            .scalars()
            .all()
        )
    return {
        row.user_id: ReplyUserProfile(
            user_id=row.user_id,
            username=row.username,
            global_name=row.global_name,
            avatar_url=row.avatar_url,
            first_seen_at=as_taipei(dt=row.first_seen_at),
            last_seen_at=as_taipei(dt=row.last_seen_at),
            updated_at=as_taipei(dt=row.updated_at),
        )
        for row in rows
    }
