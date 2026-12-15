"""Tests for the SQLite-backed feature-usage records in `reply.db`."""

from __future__ import annotations

from typing import TYPE_CHECKING
from datetime import datetime
import contextlib

from discordbot.typings.config import clear_bot_config_cache
from discordbot.utils.timezone import TAIWAN_TIMEZONE
from discordbot.utils.usage_log import UsageRecord, UsageRecorder

from tests.helpers.usage_log import usage_records
from tests.helpers.logfire_capture import capture_logs

if TYPE_CHECKING:
    from pathlib import Path
    from collections.abc import AsyncGenerator

    import pytest


async def test_record_persists_one_row_in_taipei_time(monkeypatch: pytest.MonkeyPatch) -> None:
    """One use writes one `feature_usage` row carrying only metadata and `Asia/Taipei` time."""
    recorded_at = datetime(2026, 8, 3, 3, 29, tzinfo=TAIWAN_TIMEZONE)
    monkeypatch.setattr("discordbot.utils.usage_log.database_now", lambda: recorded_at)

    await UsageRecorder().record(
        kind="slash",
        name="games blackjack",
        user_id=1,
        user_name="tester",
        guild_id=2,
        channel_id=3,
    )

    (record,) = await usage_records()
    assert record == UsageRecord(
        at=recorded_at,
        kind="slash",
        name="games blackjack",
        user_id=1,
        user_name="tester",
        guild_id=2,
        channel_id=3,
    )


async def test_each_use_appends_its_own_row_across_all_kinds() -> None:
    """Slash, reply, and link-expansion rows append in order and preserve `None` DM guild ids."""
    recorder = UsageRecorder()

    await recorder.record(
        kind="slash", name="ping", user_id=1, user_name="a", guild_id=2, channel_id=3
    )
    await recorder.record(
        kind="reply", name="QA", user_id=1, user_name="a", guild_id=None, channel_id=3
    )
    await recorder.record(
        kind="expand", name="twitter", user_id=2, user_name="b", guild_id=4, channel_id=5
    )

    records = await usage_records()
    assert [(record.kind, record.name) for record in records] == [
        ("slash", "ping"),
        ("reply", "QA"),
        ("expand", "twitter"),
    ]
    assert records[1].guild_id is None
    assert (
        records[2].user_id,
        records[2].user_name,
        records[2].guild_id,
        records[2].channel_id,
    ) == (2, "b", 4, 5)


async def test_the_kill_switch_writes_nothing(bot_config_isolated: Path) -> None:
    """`[global.usage].enabled = false` records no rows in `reply.db`."""
    bot_config_isolated.write_text(data="[global.usage]\nenabled = false\n", encoding="utf-8")  # noqa: ASYNC240 -- a tmp_path entry, not blocking IO
    clear_bot_config_cache()

    await UsageRecorder().record(
        kind="slash", name="ping", user_id=1, user_name="a", guild_id=2, channel_id=3
    )

    assert await usage_records() == []


async def test_a_write_failure_is_logged_and_never_reaches_the_caller(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Database errors during usage recording log a warning and never disrupt the caller."""

    @contextlib.asynccontextmanager
    async def broken_session() -> AsyncGenerator[None]:
        raise OSError("database is read-only")
        yield

    monkeypatch.setattr("discordbot.utils.usage_log.open_reply_session", broken_session)
    warns = capture_logs(monkeypatch=monkeypatch, level="warn")

    await UsageRecorder().record(
        kind="expand", name="instagram", user_id=1, user_name="a", guild_id=2, channel_id=3
    )

    assert len(warns) == 1
    message, attrs = warns[0]
    assert "Failed to record feature usage" in message
    assert attrs["kind"] == "expand"
    assert attrs["name"] == "instagram"
    assert attrs["error_type"] == "OSError"


def test_usage_record_accepts_blank_or_omitted_username() -> None:
    """`user_name` stays optional on `UsageRecord` so rows without a username parse cleanly."""
    record = UsageRecord(
        at=datetime(2026, 8, 3, 3, 29, tzinfo=TAIWAN_TIMEZONE),
        kind="reply",
        name="QA",
        user_id=1,
        guild_id=2,
        channel_id=3,
    )

    assert (record.user_id, record.user_name) == (1, "")
