"""Read-only SQLite statistics aggregator over `messages.db` and `reply.db` for annual recaps.

`messages.db` stores `author_id` as TEXT and `created_at` as naive UTC (`YYYY-MM-DD HH:MM:SS`),
so queries convert Asia/Taipei year bounds to UTC (`[YYYY-1-12-31 16:00:00, YYYY-12-31 16:00:00)`)
and hit the indexed `(author_id, created_at)`, `(created_at)`, and `(channel_id, created_at)`
indexes. `reply.db` tables store Asia/Taipei wall-clock timestamps directly and are queried with
native Taipei bounds without shifting.
"""

import re
import asyncio
from pathlib import Path
import sqlite3
from datetime import date, datetime, timedelta
from collections import Counter
from urllib.parse import urlparse
from collections.abc import Collection

from discordbot.typings.timeouts import SQLITE_BUSY_TIMEOUT_SECONDS
from discordbot.utils.sqlite_config import DATABASE_DIR
from discordbot.services.recap.models import (
    MentionStat,
    PeakDayStat,
    UserRecapStats,
    CatchphraseStat,
    ChannelActivityStat,
    LinkDomainBreakdown,
)

_URL_RE = re.compile(pattern=r"https?://[^\s<>()\"'`]+")
_MENTION_RE = re.compile(pattern=r"<@!?(\d+)>")
_CUSTOM_EMOJI_RE = re.compile(pattern=r"<a?:\w+:\d+>")
_TIMESTAMP_RE = re.compile(pattern=r"<t:-?\d+(?::[tTdDfFR])?>")
_CHANNEL_NAME_RE = re.compile(pattern=r"^channel_(.+)_\d+$")
_DM_NAME_RE = re.compile(pattern=r"^DM_(.+)_\d+$")
_EDGE_PUNCT_RE = re.compile(
    pattern=(
        r"^[\s.,!?;:~`'\"()\[\]{}<>/\\|@#$%^&*+=_\-。，\uff01\uff1f、；：「」『』（）【】《》…—\u2013]+"
        r"|[\s.,!?;:~`'\"()\[\]{}<>/\\|@#$%^&*+=_\-。，\uff01\uff1f、；：「」『』（）【】《》…—\u2013]+$"
    )
)
_PURE_ASCII_WORD_RE = re.compile(pattern=r"^[A-Za-z0-9_'\- ]+$", flags=re.ASCII)
_DISALLOWED_SHORT_RE = re.compile(pattern=r"^[\d\s.,!?;:~`'\"()\[\]{}<>/\\|@#$%^&*+=_\-]+$")
_DISCORD_CDN_HOSTS = frozenset({"cdn.discordapp.com", "media.discordapp.net"})
_THREADS_HOSTS = frozenset({"threads.net", "www.threads.net", "threads.com", "www.threads.com"})
_YOUTUBE_HOSTS = frozenset({
    "youtube.com",
    "www.youtube.com",
    "m.youtube.com",
    "music.youtube.com",
    "youtu.be",
})
_DOUYIN_TIKTOK_HOSTS = frozenset({
    "douyin.com",
    "www.douyin.com",
    "v.douyin.com",
    "iesdouyin.com",
    "www.iesdouyin.com",
    "tiktok.com",
    "www.tiktok.com",
    "m.tiktok.com",
    "vm.tiktok.com",
    "vt.tiktok.com",
})
_TAIPEI_OFFSET = timedelta(hours=8)
_VALID_AUTHOR_SQL = (
    "author_id IS NOT NULL AND NOT (source_type = 'guild' AND author_id = channel_id)"
)


def taipei_year_utc_bounds(year: int) -> tuple[str, str]:
    """Returns `[start_utc, end_utc)` naive UTC timestamp strings matching `year` in Asia/Taipei."""
    return f"{year - 1:04d}-12-31 16:00:00", f"{year:04d}-12-31 16:00:00"


def taipei_year_local_bounds(year: int) -> tuple[str, str]:
    """Returns `[start_tpe, end_tpe)` wall-clock timestamp strings for `reply.db` queries."""
    return f"{year:04d}-01-01 00:00:00", f"{year + 1:04d}-01-01 00:00:00"


def _connect_readonly(db_path: Path) -> sqlite3.Connection | None:
    """Opens `db_path` read-only if the file exists, returning None otherwise."""
    if not db_path.is_file():
        return None
    conn = sqlite3.connect(
        database=f"file:{db_path.resolve().as_posix()}?mode=ro",
        uri=True,
        timeout=SQLITE_BUSY_TIMEOUT_SECONDS,
    )
    conn.row_factory = sqlite3.Row
    return conn


def _existing_tables(conn: sqlite3.Connection) -> set[str]:
    """Returns table names present in `conn` so absent optional-cog tables degrade cleanly."""
    rows = conn.execute("SELECT name FROM sqlite_master WHERE type = 'table'").fetchall()
    return {str(row["name"]) for row in rows}


def _parse_utc_to_taipei(raw: str) -> datetime | None:
    """Parses a `messages.db` naive UTC timestamp string into an Asia/Taipei naive wall-clock."""
    if not raw:
        return None
    cleaned = raw.strip()
    if "T" in cleaned:
        cleaned = cleaned.replace("T", " ")
    base = cleaned.split(".", maxsplit=1)[0].split("+", maxsplit=1)[0].rstrip("Z")
    try:
        parsed = datetime.strptime(base, "%Y-%m-%d %H:%M:%S")
    except ValueError:
        return None
    return parsed + _TAIPEI_OFFSET


def _clean_channel_name(raw_name: str, channel_id: str, source_type: str) -> str:
    """Formats `messages.db` channel labels into clean human-readable titles."""
    if source_type == "dm":
        dm_match = _DM_NAME_RE.match(string=raw_name)
        if dm_match is not None:
            return f"DM · {dm_match.group(1)}"
        return "DM"
    ch_match = _CHANNEL_NAME_RE.match(string=raw_name)
    if ch_match is not None:
        return f"#{ch_match.group(1)}"
    stripped = raw_name.strip()
    if stripped:
        return stripped if stripped.startswith("#") else f"#{stripped}"
    return f"#{channel_id}"


def _clean_text_for_phrases(content: str) -> str:
    """Strips URLs, mentions, custom emojis, and Discord timestamps before catchphrase mining."""
    cleaned = _URL_RE.sub(repl=" ", string=content)
    cleaned = _MENTION_RE.sub(repl=" ", string=cleaned)
    cleaned = _CUSTOM_EMOJI_RE.sub(repl=" ", string=cleaned)
    cleaned = _TIMESTAMP_RE.sub(repl=" ", string=cleaned)
    cleaned = re.sub(pattern=r"\s+", repl=" ", string=cleaned).strip()
    return _EDGE_PUNCT_RE.sub(repl="", string=cleaned).strip()


def _is_valid_catchphrase(candidate: str) -> bool:
    """Returns whether `candidate` is a meaningful 1..8 char utterance rather than noise."""
    if not candidate or len(candidate) > 8:
        return False
    if _DISALLOWED_SHORT_RE.match(string=candidate):
        return False
    return not (candidate.isascii() and len(candidate) == 1)


def _count_phrase_hits(
    phrase: str, cleaned_messages: list[str], lowered_messages: list[str]
) -> int:
    """Counts full-year messages containing `phrase` using ASCII boundaries for Latin words."""
    if _PURE_ASCII_WORD_RE.match(string=phrase):
        pattern = re.compile(
            pattern=rf"(?<![A-Za-z0-9_]){re.escape(pattern=phrase)}(?![A-Za-z0-9_])",
            flags=re.ASCII,
        )
        return sum(1 for text in lowered_messages if pattern.search(string=text) is not None)
    return sum(1 for text in cleaned_messages if phrase in text)


def _mine_catchphrases(cleaned_messages: list[str], total_msgs: int) -> list[CatchphraseStat]:
    """Mines recurring 1..8 char utterances and re-counts them across all full-year messages."""
    if not cleaned_messages:
        return []
    short_counts: Counter[str] = Counter(
        text.lower() if _PURE_ASCII_WORD_RE.match(string=text) else text
        for text in cleaned_messages
        if _is_valid_catchphrase(candidate=text)
    )
    min_hits = 3 if total_msgs >= 100 else 2
    candidates = [phrase for phrase, hits in short_counts.most_common(n=25) if hits >= min_hits]
    if not candidates:
        return []

    lowered_messages = [text.lower() for text in cleaned_messages]
    full_counts = [
        (phrase, count)
        for phrase in candidates
        if (
            count := _count_phrase_hits(
                phrase=phrase, cleaned_messages=cleaned_messages, lowered_messages=lowered_messages
            )
        )
        >= min_hits
    ]
    full_counts.sort(key=lambda item: (-item[1], -len(item[0]), item[0]))

    # Drop a shorter phrase only when every single occurrence is explained by a kept longer phrase.
    kept: list[tuple[str, int]] = []
    for phrase, count in full_counts:
        if any(
            phrase != other and phrase in other and count <= other_count
            for other, other_count in kept
        ):
            continue
        kept.append((phrase, count))
        if len(kept) >= 5:
            break

    denom = max(total_msgs, 1)
    return [
        CatchphraseStat(phrase=phrase, count=count, share_ratio=round(count / denom, 4))
        for phrase, count in kept
    ]


def _classify_links(messages: list[str]) -> LinkDomainBreakdown:
    """Counts shared external URLs across Threads, YouTube, Douyin/TikTok, and Other."""
    threads = 0
    youtube = 0
    douyin_tiktok = 0
    other = 0
    for content in messages:
        if "http://" not in content and "https://" not in content:
            continue
        for match in _URL_RE.finditer(string=content):
            host = (urlparse(url=match.group(0)).hostname or "").lower()
            if not host or host in _DISCORD_CDN_HOSTS:
                continue
            if (
                host in _THREADS_HOSTS
                or host.endswith(".threads.net")
                or host.endswith(".threads.com")
            ):
                threads += 1
            elif host in _YOUTUBE_HOSTS or host.endswith(".youtube.com"):
                youtube += 1
            elif (
                host in _DOUYIN_TIKTOK_HOSTS
                or host.endswith(".douyin.com")
                or host.endswith(".tiktok.com")
            ):
                douyin_tiktok += 1
            else:
                other += 1
    total = threads + youtube + douyin_tiktok + other
    return LinkDomainBreakdown(
        total_links=total,
        threads=threads,
        youtube=youtube,
        douyin_tiktok=douyin_tiktok,
        other=other,
    )


def _compute_longest_streak(active_dates: set[date]) -> tuple[int, str | None]:
    """Returns `(longest_streak_days, streak_end_iso)` across a set of Asia/Taipei dates."""
    if not active_dates:
        return 0, None
    ordered = sorted(active_dates)
    best_len = 1
    best_end = ordered[0]
    current_len = 1
    for index in range(1, len(ordered)):
        if ordered[index] == ordered[index - 1] + timedelta(days=1):
            current_len += 1
        else:
            current_len = 1
        if current_len >= best_len:
            best_len = current_len
            best_end = ordered[index]
    return best_len, best_end.isoformat()


def _quietest_two_hours(hourly_counts: list[int]) -> tuple[list[int], int]:
    """Finds the consecutive 2-hour window `[h, (h + 1) % 24]` with the lowest combined count."""
    best_hour = 5
    best_count = hourly_counts[5] + hourly_counts[6]
    for hour in range(24):
        pair_count = hourly_counts[hour] + hourly_counts[(hour + 1) % 24]
        if pair_count < best_count:
            best_count = pair_count
            best_hour = hour
    return [best_hour, (best_hour + 1) % 24], best_count


def _build_peak_sample_context(day_messages: list[str]) -> str:
    """Extracts a compact sanitized snippet of notable short phrases from the peak day."""
    snippets: list[str] = []
    seen: set[str] = set()
    for raw in day_messages:
        cleaned = _clean_text_for_phrases(content=raw)
        if not cleaned or len(cleaned) < 2:
            continue
        compact = cleaned[:24]
        if compact in seen:
            continue
        seen.add(compact)
        snippets.append(compact)
        if len(snippets) >= 3:
            break
    joined = " / ".join(snippets)
    return joined[:60]


def _resolve_channel_rank(
    conn: sqlite3.Connection, channel_id: str, user_id_str: str, start_utc: str, end_utc: str
) -> int | None:
    """Returns the user's 1-based message rank in `channel_id` using `(channel_id, created_at)`."""
    rows = conn.execute(
        f"""
        SELECT author_id, COUNT(*) AS cnt
        FROM messages
        WHERE channel_id = ? AND created_at >= ? AND created_at < ? AND {_VALID_AUTHOR_SQL}
        GROUP BY author_id
        ORDER BY cnt DESC
        """,  # noqa: S608 -- _VALID_AUTHOR_SQL is a fixed SQL predicate constant
        (channel_id, start_utc, end_utc),
    ).fetchall()
    for rank, row in enumerate(rows, start=1):
        if str(row["author_id"]) == user_id_str:
            return rank
    return None


def _resolve_user_names(
    user_ids: Collection[str],
    msg_conn: sqlite3.Connection | None,
    reply_conn: sqlite3.Connection | None,
) -> dict[str, tuple[str, str]]:
    """Resolves `{user_id_str: (username, display_name)}` from `reply_user` then `messages`."""
    resolved: dict[str, tuple[str, str]] = {}
    unique_ids = sorted(set(user_ids))
    if not unique_ids:
        return resolved

    if reply_conn is not None and "reply_user" in _existing_tables(conn=reply_conn):
        int_ids = [int(uid) for uid in unique_ids if uid.isascii() and uid.isdigit()]
        if int_ids:
            placeholders = ",".join("?" for _ in int_ids)
            rows = reply_conn.execute(
                f"SELECT user_id, username, global_name FROM reply_user WHERE user_id IN ({placeholders})",  # noqa: S608 -- placeholders are strictly '?' tokens for integer IDs
                int_ids,
            ).fetchall()
            for row in rows:
                uid_str = str(row["user_id"])
                uname = (row["username"] or "").strip()
                gname = (row["global_name"] or "").strip()
                if uname or gname:
                    resolved[uid_str] = (uname, gname or uname)

    missing = [uid for uid in unique_ids if uid not in resolved]
    if missing and msg_conn is not None and "messages" in _existing_tables(conn=msg_conn):
        for uid in missing:
            row = msg_conn.execute(
                f"""
                SELECT author FROM messages
                WHERE author_id = ? AND author IS NOT NULL AND author != '' AND {_VALID_AUTHOR_SQL}
                ORDER BY created_at DESC LIMIT 1
                """,  # noqa: S608 -- _VALID_AUTHOR_SQL is a fixed SQL predicate constant
                (uid,),
            ).fetchone()
            if row is not None:
                author = str(row["author"]).strip()
                if author:
                    resolved[uid] = (author, author)
    return resolved


def _read_reply_turn_rank(
    reply_conn: sqlite3.Connection, user_id: int, start_tpe: str, end_tpe: str
) -> tuple[int, int | None, int]:
    """Returns `(bot_reply_count, rank, total_ranked_users)` from `reply_turn`."""
    rows = reply_conn.execute(
        """
        SELECT author_id, COUNT(*) AS cnt
        FROM reply_turn
        WHERE created_at >= ? AND created_at < ?
        GROUP BY author_id
        ORDER BY cnt DESC, author_id ASC
        """,
        (start_tpe, end_tpe),
    ).fetchall()
    for rank, row in enumerate(rows, start=1):
        if int(row["author_id"]) == user_id:
            return int(row["cnt"]), rank, len(rows)
    return 0, None, len(rows)


def _read_feedback_votes(
    reply_conn: sqlite3.Connection, user_id: int, start_tpe: str, end_tpe: str
) -> tuple[int, int]:
    """Returns `(upvotes, downvotes)` cast by `user_id` during the target year."""
    rows = reply_conn.execute(
        """
        SELECT vote, COUNT(*) AS cnt FROM reply_feedback
        WHERE user_id = ? AND created_at >= ? AND created_at < ?
        GROUP BY vote
        """,
        (user_id, start_tpe, end_tpe),
    ).fetchall()
    counts = {str(row["vote"]): int(row["cnt"]) for row in rows}
    return counts.get("up", 0), counts.get("down", 0)


def _read_reply_db_metrics(
    reply_conn: sqlite3.Connection | None, user_id: int, year: int
) -> tuple[int, int | None, int, int, int, int, int]:
    """Reads yearly bot interaction metrics from `reply.db` using Asia/Taipei bounds."""
    if reply_conn is None:
        return 0, None, 0, 0, 0, 0, 0
    tables = _existing_tables(conn=reply_conn)
    start_tpe, end_tpe = taipei_year_local_bounds(year=year)

    bot_reply_count, bot_usage_rank, bot_total_ranked_users = (
        _read_reply_turn_rank(
            reply_conn=reply_conn, user_id=user_id, start_tpe=start_tpe, end_tpe=end_tpe
        )
        if "reply_turn" in tables
        else (0, None, 0)
    )
    bot_feature_count = 0
    if "feature_usage" in tables:
        row = reply_conn.execute(
            "SELECT COUNT(*) AS cnt FROM feature_usage WHERE user_id = ? AND at >= ? AND at < ?",
            (user_id, start_tpe, end_tpe),
        ).fetchone()
        bot_feature_count = int(row["cnt"]) if row is not None else 0

    bot_feedback_up, bot_feedback_down = (
        _read_feedback_votes(
            reply_conn=reply_conn, user_id=user_id, start_tpe=start_tpe, end_tpe=end_tpe
        )
        if "reply_feedback" in tables
        else (0, 0)
    )

    bot_research_count = 0
    if "research" in tables:
        row = reply_conn.execute(
            "SELECT COUNT(*) AS cnt FROM research WHERE owner_id = ? AND created_at >= ? AND created_at < ?",
            (user_id, start_tpe, end_tpe),
        ).fetchone()
        bot_research_count = int(row["cnt"]) if row is not None else 0

    return (
        bot_reply_count,
        bot_usage_rank,
        bot_total_ranked_users,
        bot_feature_count,
        bot_feedback_up,
        bot_feedback_down,
        bot_research_count,
    )


def _count_user_messages_sync(user_id: int, year: int, messages_db_path: Path) -> int:
    """Synchronously counts a user's logged messages in `year` (Asia/Taipei) via indexed lookup."""
    conn = _connect_readonly(db_path=messages_db_path)
    if conn is None:
        return 0
    try:
        if "messages" not in _existing_tables(conn=conn):
            return 0
        start_utc, end_utc = taipei_year_utc_bounds(year=year)
        row = conn.execute(
            f"""
            SELECT COUNT(*) AS cnt FROM messages
            WHERE author_id = ? AND created_at >= ? AND created_at < ? AND {_VALID_AUTHOR_SQL}
            """,  # noqa: S608 -- _VALID_AUTHOR_SQL is a fixed SQL predicate constant
            (str(user_id), start_utc, end_utc),
        ).fetchone()
        return int(row["cnt"]) if row is not None else 0
    finally:
        conn.close()


def _list_eligible_user_ids_sync(
    year: int,
    min_messages: int,
    messages_db_path: Path,
    exclude_user_ids: Collection[int] | None = None,
) -> list[int]:
    """Synchronously lists numeric user IDs meeting `min_messages` in `year`, ordered by volume."""
    conn = _connect_readonly(db_path=messages_db_path)
    if conn is None:
        return []
    try:
        if "messages" not in _existing_tables(conn=conn):
            return []
        start_utc, end_utc = taipei_year_utc_bounds(year=year)
        excluded = {str(uid) for uid in (exclude_user_ids or ())}
        rows = conn.execute(
            f"""
            SELECT author_id, COUNT(*) AS cnt
            FROM messages
            WHERE created_at >= ? AND created_at < ? AND {_VALID_AUTHOR_SQL}
            GROUP BY author_id
            HAVING cnt >= ?
            ORDER BY cnt DESC, author_id ASC
            """,  # noqa: S608 -- _VALID_AUTHOR_SQL is a fixed SQL predicate constant
            (start_utc, end_utc, min_messages),
        ).fetchall()
        eligible: list[int] = []
        for row in rows:
            raw_id = str(row["author_id"]).strip()
            if raw_id in excluded or not raw_id.isascii() or not raw_id.isdigit():
                continue
            uid = int(raw_id)
            if uid >= 1:
                eligible.append(uid)
        return eligible
    finally:
        conn.close()


class _MessageScanResult:
    """Intermediate counters collected in one streaming pass over `messages.db`."""

    def __init__(self) -> None:
        self.hourly_counts: list[int] = [0] * 24
        self.monthly_counts: list[int] = [0] * 12
        self.day_counts: Counter[date] = Counter()
        self.day_messages: dict[date, list[str]] = {}
        self.channel_counts: Counter[str] = Counter()
        self.channel_meta: dict[str, tuple[str, str]] = {}
        self.mention_counts: Counter[str] = Counter()
        self.raw_contents: list[str] = []
        self.cleaned_contents: list[str] = []
        self.total_chars: int = 0
        self.latest_author_name: str = ""
        self.first_date: date | None = None
        self.last_date: date | None = None


def _scan_user_messages(
    msg_conn: sqlite3.Connection | None, user_id_str: str, year: int, start_utc: str, end_utc: str
) -> _MessageScanResult:
    """Streams one user's yearly rows from `messages.db` into aggregated counters."""
    scan = _MessageScanResult()
    if msg_conn is None or "messages" not in _existing_tables(conn=msg_conn):
        return scan
    cursor = msg_conn.execute(
        f"""
        SELECT content, created_at, channel_name, channel_id, author, source_type
        FROM messages
        WHERE author_id = ? AND created_at >= ? AND created_at < ? AND {_VALID_AUTHOR_SQL}
        ORDER BY created_at ASC
        """,  # noqa: S608 -- _VALID_AUTHOR_SQL is a fixed SQL predicate constant
        (user_id_str, start_utc, end_utc),
    )
    for row in cursor:
        tpe_dt = _parse_utc_to_taipei(raw=str(row["created_at"] or ""))
        if tpe_dt is None or tpe_dt.year != year:
            continue
        content = str(row["content"] or "")
        author = str(row["author"] or "").strip()
        if author:
            scan.latest_author_name = author
        scan.raw_contents.append(content)
        scan.total_chars += len(content)
        if cleaned := _clean_text_for_phrases(content=content):
            scan.cleaned_contents.append(cleaned)

        day = tpe_dt.date()
        scan.first_date = day if scan.first_date is None else min(scan.first_date, day)
        scan.last_date = day if scan.last_date is None else max(scan.last_date, day)
        scan.hourly_counts[tpe_dt.hour] += 1
        scan.monthly_counts[tpe_dt.month - 1] += 1
        scan.day_counts[day] += 1
        if len(scan.day_messages.get(day, ())) < 30:
            scan.day_messages.setdefault(day, []).append(content)

        if ch_id := str(row["channel_id"] or ""):
            scan.channel_counts[ch_id] += 1
            scan.channel_meta[ch_id] = (
                str(row["channel_name"] or ""),
                str(row["source_type"] or "guild"),
            )

        for match in _MENTION_RE.finditer(string=content):
            if (mentioned_id := match.group(1)) != user_id_str:
                scan.mention_counts[mentioned_id] += 1
    return scan


def _build_top_channels(  # noqa: PLR0913 -- needs scan, DB handle, user, and year bounds
    scan: _MessageScanResult,
    total_msgs: int,
    msg_conn: sqlite3.Connection | None,
    user_id_str: str,
    start_utc: str,
    end_utc: str,
) -> list[ChannelActivityStat]:
    """Builds top 5 channel activity entries with channel ranks for the top 2 guild channels."""
    top_channels: list[ChannelActivityStat] = []
    for idx, (ch_id, count) in enumerate(scan.channel_counts.most_common(n=5)):
        raw_name, src_type = scan.channel_meta.get(ch_id, ("", "guild"))
        rank_in_channel = (
            _resolve_channel_rank(
                conn=msg_conn,
                channel_id=ch_id,
                user_id_str=user_id_str,
                start_utc=start_utc,
                end_utc=end_utc,
            )
            if idx < 2 and src_type != "dm" and msg_conn is not None
            else None
        )
        top_channels.append(
            ChannelActivityStat(
                channel_id=ch_id,
                channel_name=_clean_channel_name(
                    raw_name=raw_name, channel_id=ch_id, source_type=src_type
                ),
                count=count,
                share_pct=round((count / total_msgs) * 100.0, 1) if total_msgs else 0.0,
                rank_in_channel=rank_in_channel,
            )
        )
    return top_channels


def _collect_user_recap_stats_sync(
    user_id: int, year: int, messages_db_path: Path, reply_db_path: Path
) -> UserRecapStats:
    """Synchronously aggregates all yearly stats for `user_id` from `messages.db` and `reply.db`."""
    msg_conn = _connect_readonly(db_path=messages_db_path)
    reply_conn = _connect_readonly(db_path=reply_db_path)
    try:
        (
            bot_reply_count,
            bot_usage_rank,
            bot_total_ranked_users,
            bot_feature_count,
            bot_feedback_up,
            bot_feedback_down,
            bot_research_count,
        ) = _read_reply_db_metrics(reply_conn=reply_conn, user_id=user_id, year=year)

        user_id_str = str(user_id)
        start_utc, end_utc = taipei_year_utc_bounds(year=year)
        scan = _scan_user_messages(
            msg_conn=msg_conn,
            user_id_str=user_id_str,
            year=year,
            start_utc=start_utc,
            end_utc=end_utc,
        )

        total_msgs = len(scan.raw_contents)
        avg_chars = round(scan.total_chars / total_msgs, 1) if total_msgs else 0.0
        active_days = len(scan.day_counts)
        longest_streak, streak_end_date = _compute_longest_streak(
            active_dates=set(scan.day_counts)
        )

        peak_day: PeakDayStat | None = None
        if scan.day_counts:
            best_day, best_day_count = sorted(
                scan.day_counts.items(), key=lambda item: (-item[1], item[0])
            )[0]
            peak_day = PeakDayStat(
                date=best_day.isoformat(),
                count=best_day_count,
                sample_context=_build_peak_sample_context(
                    day_messages=scan.day_messages.get(best_day, [])
                ),
            )

        night_owl_count = sum(scan.hourly_counts[0:6])
        night_owl_pct = round((night_owl_count / total_msgs) * 100.0, 1) if total_msgs else 0.0
        quietest_hours, quietest_hours_count = _quietest_two_hours(
            hourly_counts=scan.hourly_counts
        )
        catchphrases = _mine_catchphrases(
            cleaned_messages=scan.cleaned_contents, total_msgs=total_msgs
        )
        links = _classify_links(messages=scan.raw_contents)
        top_channels = _build_top_channels(
            scan=scan,
            total_msgs=total_msgs,
            msg_conn=msg_conn,
            user_id_str=user_id_str,
            start_utc=start_utc,
            end_utc=end_utc,
        )

        top_mention_pairs = scan.mention_counts.most_common(n=5)
        lookup_ids = [user_id_str, *[mid for mid, _ in top_mention_pairs]]
        resolved_names = _resolve_user_names(
            user_ids=lookup_ids, msg_conn=msg_conn, reply_conn=reply_conn
        )

        resolved_user = resolved_names.get(user_id_str)
        username = (resolved_user[0] if resolved_user else "") or scan.latest_author_name
        display_name = (resolved_user[1] if resolved_user else "") or username or f"User {user_id}"

        top_mentions = [
            MentionStat(
                user_id=mid,
                display_name=(resolved_names[mid][1] if mid in resolved_names else f"user_{mid}"),
                count=count,
            )
            for mid, count in top_mention_pairs
        ]

        return UserRecapStats(
            user_id=user_id,
            year=year,
            username=username,
            display_name=display_name,
            first_message_date=scan.first_date.isoformat()
            if scan.first_date is not None
            else None,
            last_message_date=scan.last_date.isoformat() if scan.last_date is not None else None,
            total_msgs=total_msgs,
            total_chars=scan.total_chars,
            avg_chars=avg_chars,
            active_days=active_days,
            longest_streak=longest_streak,
            streak_end_date=streak_end_date,
            peak_day=peak_day,
            hourly_counts=scan.hourly_counts,
            monthly_counts=scan.monthly_counts,
            night_owl_count=night_owl_count,
            night_owl_pct=night_owl_pct,
            quietest_hours=quietest_hours,
            quietest_hours_count=quietest_hours_count,
            catchphrases=catchphrases,
            links=links,
            top_channels=top_channels,
            top_mentions=top_mentions,
            bot_reply_count=bot_reply_count,
            bot_usage_rank=bot_usage_rank,
            bot_total_ranked_users=bot_total_ranked_users,
            bot_feature_count=bot_feature_count,
            bot_feedback_up=bot_feedback_up,
            bot_feedback_down=bot_feedback_down,
            bot_research_count=bot_research_count,
        )
    finally:
        if msg_conn is not None:
            msg_conn.close()
        if reply_conn is not None:
            reply_conn.close()


async def count_user_messages(
    user_id: int, year: int, messages_db_path: Path | None = None
) -> int:
    """Returns the user's logged message count for `year` (Asia/Taipei) off the event loop."""
    db_path = messages_db_path if messages_db_path is not None else DATABASE_DIR / "messages.db"
    return await asyncio.to_thread(
        _count_user_messages_sync, user_id=user_id, year=year, messages_db_path=db_path
    )


async def list_eligible_user_ids(
    year: int,
    min_messages: int,
    messages_db_path: Path | None = None,
    exclude_user_ids: Collection[int] | None = None,
) -> list[int]:
    """Returns user IDs with at least `min_messages` in `year` (Asia/Taipei), busiest first."""
    db_path = messages_db_path if messages_db_path is not None else DATABASE_DIR / "messages.db"
    return await asyncio.to_thread(
        _list_eligible_user_ids_sync,
        year=year,
        min_messages=min_messages,
        messages_db_path=db_path,
        exclude_user_ids=exclude_user_ids,
    )


async def collect_user_recap_stats(
    user_id: int,
    year: int,
    messages_db_path: Path | None = None,
    reply_db_path: Path | None = None,
) -> UserRecapStats:
    """Aggregates full yearly statistics for `user_id` off the event loop."""
    msg_path = messages_db_path if messages_db_path is not None else DATABASE_DIR / "messages.db"
    rep_path = reply_db_path if reply_db_path is not None else DATABASE_DIR / "reply.db"
    return await asyncio.to_thread(
        _collect_user_recap_stats_sync,
        user_id=user_id,
        year=year,
        messages_db_path=msg_path,
        reply_db_path=rep_path,
    )
