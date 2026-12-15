"""Offline stocktake of the append-only feature-usage records in `data/database/reply.db`.

Reads the `feature_usage` table in SQLite read-only mode so it is safe to run alongside a live
bot writing through WAL. Covers slash-command invocations, AI replies, and delivered social link
auto-expansions.

Every number is a count of recorded uses. The records carry no arguments and no message content,
so a share below is a share of uses and never a success rate. A feature that exists but was never
used leaves no row at all, so the tables name the features that were used, not the ones that were
not.

A user is grouped by id and labelled with the username the newest of their records carries. That
username is a write-time snapshot: someone who renamed leaves both names in the table, so grouping
by it would split them in two, and a row with an empty username falls back to its id. A guild is
named by id throughout, since nothing records its name.

Run from the repo root::

    uv run usage-report              # every record in reply.db
    uv run usage-report 2026-08      # one month
"""

import re
from typing import TYPE_CHECKING
from pathlib import Path
import sqlite3
import argparse
from datetime import datetime
from collections import Counter, defaultdict
from collections.abc import Callable, Sequence

from rich import box
from rich.text import Text
from rich.table import Table
from rich.console import Console

from discordbot.utils.timezone import as_taipei
from discordbot.utils.usage_log import UsageRecord
from discordbot.utils.sqlite_config import DATABASE_DIR

if TYPE_CHECKING:
    from discordbot.utils.usage_log import UsageKind

DEFAULT_DB_PATH = DATABASE_DIR / "reply.db"
_MONTH_RE = re.compile(pattern=r"^(\d{4})-(\d{2})$")

console = Console()


def _month_bounds(month: str) -> tuple[str, str]:
    """Validates `month` (`YYYY-MM`, 01-12) and returns inclusive/exclusive ISO date bounds."""
    match = _MONTH_RE.fullmatch(string=month)
    if match is None:
        raise SystemExit(f"invalid month {month!r}: expected YYYY-MM")
    year = int(match.group(1))
    month_num = int(match.group(2))
    if year < 1 or not 1 <= month_num <= 12:
        raise SystemExit(f"invalid month {month!r}: expected YYYY-MM with month 01-12")
    next_year, next_month = (year + 1, 1) if month_num == 12 else (year, month_num + 1)
    return f"{year:04d}-{month_num:02d}-01", f"{next_year:04d}-{next_month:02d}-01"


def _connect_readonly(db_path: Path) -> sqlite3.Connection:
    """Opens `db_path` in SQLite read-only mode; exits cleanly when the file is missing."""
    if not db_path.is_file():
        raise SystemExit(f"no usage database at {db_path}")
    conn = sqlite3.connect(database=f"file:{db_path.resolve()}?mode=ro", uri=True)
    conn.row_factory = sqlite3.Row
    return conn


def _read_records(db_path: Path, month: str | None) -> list[UsageRecord]:
    """Reads `feature_usage` rows from `db_path` in `(at, id)` order, optionally for one month."""
    bounds = _month_bounds(month=month) if month is not None else None
    conn = _connect_readonly(db_path=db_path)
    try:
        try:
            if bounds is not None:
                rows = conn.execute(
                    "SELECT at, kind, name, user_id, user_name, guild_id, channel_id "
                    "FROM feature_usage "
                    "WHERE at >= ? AND at < ? "
                    "ORDER BY at ASC, id ASC",
                    bounds,
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT at, kind, name, user_id, user_name, guild_id, channel_id "
                    "FROM feature_usage "
                    "ORDER BY at ASC, id ASC"
                ).fetchall()
        except sqlite3.OperationalError as exc:
            raise SystemExit(
                f"feature_usage table missing in {db_path} (run migrations first): {exc}"
            ) from exc
    finally:
        conn.close()
    return [
        UsageRecord(
            at=as_taipei(dt=datetime.fromisoformat(str(row["at"]))),
            kind=row["kind"],
            name=row["name"],
            user_id=row["user_id"],
            user_name=row["user_name"] or "",
            guild_id=row["guild_id"],
            channel_id=row["channel_id"],
        )
        for row in rows
    ]


def _share(value: int, total: int) -> str:
    """Renders `value` as a percentage of `total`."""
    return f"{value / total * 100:.1f}%" if total else "-"


def _bar(value: int, peak: int) -> str:
    """Renders `value` as a block bar scaled against the largest value in its column."""
    if peak <= 0:
        return ""
    # Keeps the widest table within 80 columns so rich never crops the bar.
    bar_width = 16
    filled = round(value / peak * bar_width)
    # Render a thin sliver for non-zero counts that round to zero blocks.
    return "█" * filled if filled else "▏"


def _overview(records: list[UsageRecord], db_path: Path) -> Table:
    """Returns the header grid: which database was read, over what window, by how many people."""
    kinds = Counter(record.kind for record in records)
    active_days = {f"{record.at:%Y-%m-%d}" for record in records}
    span_days = (records[-1].at.date() - records[0].at.date()).days + 1
    guilds = {record.guild_id for record in records if record.guild_id is not None}

    table = Table.grid(padding=(0, 2))
    table.add_column(style="bold cyan")
    table.add_column()
    table.add_row("database", Text(text=str(db_path)))
    table.add_row(
        "period",
        f"{records[0].at:%Y-%m-%d} - {records[-1].at:%Y-%m-%d}"
        f"  ({span_days} day(s), {len(active_days)} with activity)",
    )
    table.add_row("records", f"{len(records)}  ({len(records) / span_days:.1f}/day)")
    table.add_row(
        "slash", f"{kinds['slash']}  ({_share(value=kinds['slash'], total=len(records))})"
    )
    table.add_row(
        "replies", f"{kinds['reply']}  ({_share(value=kinds['reply'], total=len(records))})"
    )
    table.add_row(
        "expands", f"{kinds['expand']}  ({_share(value=kinds['expand'], total=len(records))})"
    )
    table.add_row("users", str(len({record.user_id for record in records})))
    dms = sum(1 for record in records if record.guild_id is None)
    table.add_row("guilds", f"{len(guilds)}" + (f"  ({dms} uses came from DMs)" if dms else ""))
    return table


def _feature_table(records: list[UsageRecord], kind: "UsageKind", title: str, label: str) -> Table:
    """Returns one row per distinct feature of `kind`, most used first."""
    rows = [record for record in records if record.kind == kind]
    counts = Counter(record.name for record in rows)
    users: defaultdict[str, set[int]] = defaultdict(set)
    last_used: dict[str, datetime] = {}
    for record in rows:
        users[record.name].add(record.user_id)
        # The records are in time order, so the final write per name is its latest use.
        last_used[record.name] = record.at

    table = Table(
        title=f"{title} - {len(rows)} uses across {len(counts)} {label}s",
        title_justify="left",
        title_style="bold",
        box=box.SIMPLE_HEAD,
    )
    table.add_column(label, no_wrap=True)
    table.add_column("uses", justify="right")
    table.add_column("share", justify="right")
    table.add_column("", style="cyan")
    table.add_column("users", justify="right")
    table.add_column("last used")
    peak = max(counts.values(), default=0)
    for name, count in counts.most_common():
        table.add_row(
            Text(text=name),
            str(count),
            _share(value=count, total=len(rows)),
            _bar(value=count, peak=peak),
            str(len(users[name])),
            f"{last_used[name]:%m-%d %H:%M}",
        )
    return table


def _daily_table(records: list[UsageRecord]) -> Table:
    """Returns one daily summary row per calendar day, oldest first."""
    per_day: defaultdict[str, Counter[str]] = defaultdict(Counter)
    users: defaultdict[str, set[int]] = defaultdict(set)
    for record in records:
        day = f"{record.at:%Y-%m-%d}"
        per_day[day][record.kind] += 1
        users[day].add(record.user_id)

    table = Table(title="daily", title_justify="left", title_style="bold", box=box.SIMPLE_HEAD)
    table.add_column("date")
    table.add_column("slash", justify="right")
    table.add_column("replies", justify="right")
    table.add_column("expands", justify="right")
    table.add_column("total", justify="right")
    table.add_column("", style="cyan")
    table.add_column("users", justify="right")
    peak = max((sum(counts.values()) for counts in per_day.values()), default=0)
    for day in sorted(per_day):
        total = sum(per_day[day].values())
        table.add_row(
            day,
            str(per_day[day]["slash"]),
            str(per_day[day]["reply"]),
            str(per_day[day]["expand"]),
            str(total),
            _bar(value=total, peak=peak),
            str(len(users[day])),
        )
    return table


def _top_table(
    records: list[UsageRecord],
    title: str,
    label: str,
    key: Callable[[UsageRecord], str],
    display: dict[str, str] | None = None,
) -> Table:
    """Returns the busiest `key` buckets (top 10 plus a tail row), relabelled via `display`."""
    counts = Counter(key(record) for record in records)
    features: defaultdict[str, Counter[str]] = defaultdict(Counter)
    for record in records:
        features[key(record)][record.name] += 1

    table = Table(
        title=f"{title} - {len(counts)} total",
        title_justify="left",
        title_style="bold",
        box=box.SIMPLE_HEAD,
    )
    table.add_column(label, no_wrap=True)
    table.add_column("uses", justify="right")
    table.add_column("share", justify="right")
    table.add_column("", style="cyan")
    table.add_column("most used")
    top_rows = 10
    top = counts.most_common(top_rows)
    peak = max((count for _, count in top), default=0)
    for name, count in top:
        table.add_row(
            Text(text=(display or {}).get(name, name)),
            str(count),
            _share(value=count, total=len(records)),
            _bar(value=count, peak=peak),
            Text(text=features[name].most_common(1)[0][0]),
        )
    tail = len(records) - sum(count for _, count in top)
    if tail:
        table.add_row(
            f"[dim]{len(counts) - len(top)} more[/dim]",
            f"[dim]{tail}[/dim]",
            f"[dim]{_share(value=tail, total=len(records))}[/dim]",
            "",
            "",
        )
    return table


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parses the usage-report CLI arguments."""
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "month",
        nargs="?",
        default=None,
        help="YYYY-MM; omit to read every record in the database.",
    )
    parser.add_argument(
        "--db",
        type=Path,
        default=DEFAULT_DB_PATH,
        help="Path to the SQLite database holding feature_usage (defaults to data/database/reply.db).",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None, out: Console | None = None) -> None:
    """Reads the requested window from `reply.db` and prints the stocktake."""
    args = _parse_args(argv=argv)
    db_path = Path(args.db)
    records = _read_records(db_path=db_path, month=args.month)
    if not records:
        raise SystemExit(f"no usage records for {args.month or 'any month'} in {db_path}")
    target = console if out is None else out
    target.print(_overview(records=records, db_path=db_path))
    target.print()
    target.print(
        _feature_table(records=records, kind="slash", title="slash commands", label="command")
    )
    target.print(_feature_table(records=records, kind="reply", title="ai replies", label="route"))
    target.print(
        _feature_table(records=records, kind="expand", title="link expansions", label="platform")
    )
    target.print(_daily_table(records=records))
    target.print(
        _top_table(
            records=records,
            # Avoids "guilds" title because DM traffic occupies one row alongside guilds.
            title="where used",
            label="guild id",
            key=lambda record: "DM" if record.guild_id is None else str(record.guild_id),
        )
    )
    # The records are in time order, so the last name written per id is the current one.
    names = {str(record.user_id): record.user_name for record in records if record.user_name}
    target.print(
        _top_table(
            records=records,
            title="who used",
            label="user",
            key=lambda record: str(record.user_id),
            display=names,
        )
    )


if __name__ == "__main__":
    main()
