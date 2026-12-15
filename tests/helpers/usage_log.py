"""Reads back what a `UsageRecorder` wrote to `reply.db`, for tests asserting on usage records."""

from typing import cast

from sqlalchemy import select

from discordbot.utils.timezone import as_taipei
from discordbot.utils.usage_log import UsageKind, UsageRecord, FeatureUsageRow
from discordbot.utils.sqlite_config import open_reply_session


async def usage_records() -> list[UsageRecord]:
    """Reads every recorded row from `feature_usage` ordered by `(at, id)`."""
    async with open_reply_session() as session:
        rows = (
            (
                await session.execute(
                    statement=select(FeatureUsageRow).order_by(
                        FeatureUsageRow.at.asc(), FeatureUsageRow.id.asc()
                    )
                )
            )
            .scalars()
            .all()
        )
    return [
        UsageRecord(
            at=as_taipei(dt=row.at),
            kind=cast("UsageKind", row.kind),
            name=row.name,
            user_id=row.user_id,
            user_name=row.user_name,
            guild_id=row.guild_id,
            channel_id=row.channel_id,
        )
        for row in rows
    ]
