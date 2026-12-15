"""Tests for the offline `uv run usage-report` CLI."""

from io import StringIO
import shutil
from pathlib import Path
import sqlite3
from datetime import datetime

import pytest
from rich.console import Console

from discordbot.utils.timezone import TAIWAN_TIMEZONE
from discordbot.utils.usage_log import UsageRecord
from discordbot.admin.usage_report import (
    DEFAULT_DB_PATH,
    main,
    _top_table,
    _parse_args,
    _month_bounds,
    _read_records,
)
from discordbot.utils.sqlite_config import DATABASE_DIR


def _seed_db(
    tmp_path: Path, migrated_databases: dict[str, Path], rows: list[tuple[object, ...]]
) -> Path:
    """Copies the migrated `reply.db` template into `tmp_path` and inserts `feature_usage` rows."""
    db_path = tmp_path / "reply.db"
    shutil.copyfile(src=migrated_databases["reply"], dst=db_path)
    with sqlite3.connect(database=db_path) as conn:
        conn.executemany(
            "INSERT INTO feature_usage (at, kind, name, user_id, user_name, guild_id, channel_id) "
            "VALUES (?, ?, ?, ?, ?, ?, ?)",
            rows,
        )
        conn.commit()
    return db_path


def test_parse_args_defaults_db_to_reply_db() -> None:
    """`--db` defaults to `DATABASE_DIR / 'reply.db'` and `month` defaults to None."""
    args = _parse_args(argv=[])

    assert args.db == DATABASE_DIR / "reply.db"
    assert args.db == DEFAULT_DB_PATH
    assert args.month is None


@pytest.mark.parametrize(
    ("month", "expected"),
    [("2026-08", ("2026-08-01", "2026-09-01")), ("2026-12", ("2026-12-01", "2027-01-01"))],
)
def test_month_bounds_computes_exclusive_upper_bound(
    month: str, expected: tuple[str, str]
) -> None:
    """Valid `YYYY-MM` inputs return `[start, next_month_start)` bounds including Dec -> Jan."""
    assert _month_bounds(month=month) == expected


@pytest.mark.parametrize(
    "bad_month", ["2026-00", "2026-13", "2026-8", "2026-08-01", "not-a-month", "0000-01"]
)
def test_month_bounds_rejects_invalid_months(bad_month: str) -> None:
    """Malformed or out-of-range months exit cleanly with `SystemExit`."""
    with pytest.raises(SystemExit, match="invalid month"):
        _month_bounds(month=bad_month)


def test_read_records_queries_readonly_and_filters_by_month(
    tmp_path: Path, migrated_databases: dict[str, Path]
) -> None:
    """`_read_records` reads in `(at, id)` order, normalizes timestamps, and filters one month."""
    db_path = _seed_db(
        tmp_path=tmp_path,
        migrated_databases=migrated_databases,
        rows=[
            ("2026-11-30 23:59:59.000000", "slash", "ping", 1, "alice", 10, 20),
            ("2026-12-01 00:00:00.000000", "reply", "QA", 2, "bob", None, 21),
            ("2026-12-15 10:30:00.000000", "expand", "twitter", 2, "bob_new", 10, 22),
            ("2027-01-01 00:00:00.000000", "expand", "instagram", 3, "carol", 10, 23),
        ],
    )

    all_records = _read_records(db_path=db_path, month=None)
    assert [(r.kind, r.name) for r in all_records] == [
        ("slash", "ping"),
        ("reply", "QA"),
        ("expand", "twitter"),
        ("expand", "instagram"),
    ]
    assert all(r.at.tzinfo == TAIWAN_TIMEZONE for r in all_records)

    dec_records = _read_records(db_path=db_path, month="2026-12")
    assert [(r.kind, r.name) for r in dec_records] == [("reply", "QA"), ("expand", "twitter")]


def test_main_renders_overview_expand_table_and_daily_column(
    tmp_path: Path, migrated_databases: dict[str, Path]
) -> None:
    """Full report shows `database`, `expands` overview/daily counts, and `link expansions` table."""
    db_path = _seed_db(
        tmp_path=tmp_path,
        migrated_databases=migrated_databases,
        rows=[
            ("2026-12-10 09:00:00.000000", "slash", "ping", 1, "alice", 100, 200),
            ("2026-12-10 10:00:00.000000", "reply", "QA", 2, "bob", None, 201),
            ("2026-12-10 11:00:00.000000", "expand", "twitter", 1, "alice", 100, 200),
            ("2026-12-11 12:00:00.000000", "expand", "douyin", 2, "bob", 100, 202),
        ],
    )
    buf = StringIO()
    out = Console(file=buf, width=200, force_terminal=False, color_system=None)

    main(argv=["2026-12", "--db", str(db_path)], out=out)

    rendered = buf.getvalue()
    assert "database" in rendered
    assert str(db_path) in rendered
    assert "files" not in rendered
    assert "unreadable" not in rendered
    assert "expands" in rendered
    assert "link expansions - 2 uses across 2 platforms" in rendered
    assert "twitter" in rendered
    assert "douyin" in rendered
    assert "2026-12-10" in rendered
    assert "2026-12-11" in rendered


def test_main_exits_cleanly_when_db_table_or_window_is_missing_or_empty(
    tmp_path: Path, migrated_databases: dict[str, Path]
) -> None:
    """Missing DB file, missing `feature_usage` table, and empty results all raise `SystemExit`."""
    missing = tmp_path / "does_not_exist.db"
    with pytest.raises(SystemExit, match="no usage database"):
        main(argv=["--db", str(missing)])

    tableless = tmp_path / "empty.db"
    with sqlite3.connect(database=tableless) as conn:
        conn.execute("CREATE TABLE other (id INTEGER PRIMARY KEY)")
    with pytest.raises(SystemExit, match="feature_usage table missing"):
        main(argv=["--db", str(tableless)])

    empty_usage = _seed_db(tmp_path=tmp_path, migrated_databases=migrated_databases, rows=[])
    with pytest.raises(SystemExit, match="no usage records"):
        main(argv=["--db", str(empty_usage)])


def test_top_table_escapes_rich_markup_in_discord_usernames() -> None:
    """Discord usernames containing Rich markup brackets render literally without `MarkupError`."""
    records = [
        UsageRecord(
            at=datetime(2026, 11, 20, 12, 0, tzinfo=TAIWAN_TIMEZONE),
            kind="slash",
            name="ping",
            user_id=42,
            user_name="[Owner] [/b]user[/]name",
            guild_id=1,
            channel_id=2,
        )
    ]
    names = {str(record.user_id): record.user_name for record in records if record.user_name}

    table = _top_table(
        records=records,
        title="who used",
        label="user",
        key=lambda record: str(record.user_id),
        display=names,
    )
    buf = StringIO()
    Console(file=buf, width=200, force_terminal=False, color_system=None).print(table)

    assert "[Owner] [/b]user[/]name" in buf.getvalue()
