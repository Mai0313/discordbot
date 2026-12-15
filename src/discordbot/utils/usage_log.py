"""Append-only feature-usage records stored in `data/database/reply.db` (`feature_usage`).

Records only feature invocations (no outcomes, message content, or command arguments).
`user_id` is the grouping key; `user_name` is a write-time username snapshot for readability.
Omits `from __future__ import annotations` so SQLAlchemy resolves `Mapped[datetime]` at
class-build time without ruff's TC rules hiding `datetime` under `TYPE_CHECKING`.
"""

from typing import Literal
from datetime import datetime

import logfire
from pydantic import Field, BaseModel
from sqlalchemy import Text, Index, Integer, DateTime, text
from sqlalchemy.orm import Mapped, DeclarativeBase, mapped_column

from discordbot.typings.config import UsageLogConfig, load_bot_config
from discordbot.utils.timezone import database_now
from discordbot.utils.sqlite_config import open_reply_session

# `slash`: application-command invocation; `reply`: AI reply turn (named by route);
# `expand`: delivered social link auto-expansion (named by platform).
UsageKind = Literal["slash", "reply", "expand"]


class Base(DeclarativeBase):
    """Base class for the `feature_usage` table in `reply.db`."""


class FeatureUsageRow(Base):
    """One recorded feature invocation stored in `reply.db`."""

    __tablename__ = "feature_usage"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=database_now, nullable=False
    )
    kind: Mapped[str] = mapped_column(Text, nullable=False)
    name: Mapped[str] = mapped_column(Text, nullable=False)
    user_id: Mapped[int] = mapped_column(Integer, nullable=False)
    user_name: Mapped[str] = mapped_column(
        Text, nullable=False, default="", server_default=text(text="''")
    )
    guild_id: Mapped[int | None] = mapped_column(Integer, nullable=True)
    channel_id: Mapped[int | None] = mapped_column(Integer, nullable=True)

    __table_args__ = (
        Index("ix_feature_usage_at", "at"),
        Index("ix_feature_usage_kind_name_at", "kind", "name", "at"),
        Index("ix_feature_usage_user_at", "user_id", "at"),
    )


def default_usage_log_config() -> UsageLogConfig:
    """Returns `[global.usage]` from `config.toml`."""
    return load_bot_config().global_config.usage


class UsageRecord(BaseModel):
    """One recorded use of one feature."""

    at: datetime = Field(..., description="When it was used, in Asia/Taipei.")
    kind: UsageKind = Field(
        ..., description="Whether this was a slash command, an AI reply, or a link expansion."
    )
    name: str = Field(
        ...,
        description="The full command path, the reply's route, or the link-expansion platform name.",
        examples=["memory server show", "QA", "twitter"],
    )
    user_id: int = Field(..., description="Discord user ID that used the feature.")
    user_name: str = Field(
        default="",
        description="The user's Discord username as it read at write time; a label, not a key.",
        examples=["weichenglee"],
    )
    guild_id: int | None = Field(..., description="Discord guild ID, or None in a DM.")
    channel_id: int | None = Field(..., description="Discord channel ID, when there is one.")


class UsageRecorder(BaseModel):
    """Inserts `FeatureUsageRow` entries into `data/database/reply.db`."""

    config: UsageLogConfig = Field(
        default_factory=default_usage_log_config,
        description="The usage-recording configuration backing this recorder.",
    )

    async def record(  # noqa: PLR0913 -- one record's fields are all per-call inputs
        self,
        kind: UsageKind,
        name: str,
        user_id: int,
        user_name: str,
        guild_id: int | None,
        channel_id: int | None,
    ) -> None:
        """Records one feature use in `reply.db`, logging and swallowing write failures.

        Args:
            kind (UsageKind): Whether this was a slash command, an AI reply, or a link expansion.
            name (str): Full command path, reply route name, or link-expansion platform name.
            user_id (int): Discord user id that used the feature.
            user_name (str): Discord username snapshot at write time.
            guild_id (int | None): Discord guild id, or None in a DM.
            channel_id (int | None): Discord channel id, when there is one.
        """
        if not self.config.enabled:
            return
        row = FeatureUsageRow(
            at=database_now(),
            kind=kind,
            name=name,
            user_id=user_id,
            user_name=user_name,
            guild_id=guild_id,
            channel_id=channel_id,
        )
        try:
            async with open_reply_session() as session:
                session.add(instance=row)
                await session.commit()
        except Exception as exc:
            # Broad on purpose: every failure mode here (locked/read-only DB, full disk, a
            # revoked mount) is one the recorded feature must not notice.
            logfire.warn(
                "Failed to record feature usage",
                kind=kind,
                name=name,
                error_type=type(exc).__name__,
                _exc_info=exc,
            )
