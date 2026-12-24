"""Read-only SQLite statistics aggregator over `messages.db` and `reply.db` for guild recaps.

Queries `messages.db` strictly by `channel_id IN (...)` (hitting `ix_messages_channel_id_created_at`
with UTC-shifted Asia/Taipei year bounds), excludes configured bot user IDs, and attributes legacy
`source_type = 'guild' AND author_id = channel_id` rows to real user IDs only when their `author`
username maps uniquely to a single non-channel `author_id` observed in that guild; unresolved
channel-id rows are excluded from the Top 5 human talkers. `reply.db` queries use native Taipei
bounds filtered strictly to `guild_id = server_id`.
"""

import asyncio
from pathlib import Path
import sqlite3
from datetime import date, datetime
from collections import Counter
from urllib.parse import urlparse
from collections.abc import Collection

from discordbot.utils.sqlite_config import DATABASE_DIR
from discordbot.services.recap.stats import (
    _URL_RE,
    _THREADS_HOSTS,
    _YOUTUBE_HOSTS,
    _DISCORD_CDN_HOSTS,
    _DOUYIN_TIKTOK_HOSTS,
    _existing_tables,
    _connect_readonly,
    _mine_catchphrases,
    _clean_channel_name,
    _quietest_two_hours,
    _resolve_user_names,
    _parse_utc_to_taipei,
    taipei_year_utc_bounds,
    _clean_text_for_phrases,
    _compute_longest_streak,
    taipei_year_local_bounds,
    _build_peak_sample_context,
)
from discordbot.services.recap.models import (
    GuildRecapStats,
    GuildTalkerStat,
    GuildChannelStat,
    GuildPeakDayStat,
    GuildFetchContext,
    GuildLinkDomainBreakdown,
)

_CHANNEL_CHUNK_SIZE = 400
_TWITTER_X_HOSTS = frozenset({
    "x.com",
    "www.x.com",
    "mobile.x.com",
    "twitter.com",
    "www.twitter.com",
    "mobile.twitter.com",
    "fxtwitter.com",
    "vxtwitter.com",
    "fixupx.com",
    "fixvx.com",
})
_BILIBILI_HOSTS = frozenset({"bilibili.com", "www.bilibili.com", "m.bilibili.com", "b23.tv"})


def _chunked(items: list[str], size: int = _CHANNEL_CHUNK_SIZE) -> list[list[str]]:
    """Splits `items` into bounded slices so SQLite `IN (...)` stays well under bind limits."""
    return [items[i : i + size] for i in range(0, len(items), size)]


def _classify_guild_links(messages: list[str]) -> GuildLinkDomainBreakdown:
    """Counts shared external URLs across X, YouTube, Bilibili, Threads, Douyin/TikTok, and Other."""
    twitter_x = 0
    youtube = 0
    bilibili = 0
    threads = 0
    douyin_tiktok = 0
    other = 0
    for content in messages:
        if "http://" not in content and "https://" not in content:
            continue
        for match in _URL_RE.finditer(string=content):
            host = (urlparse(url=match.group(0)).hostname or "").lower()
            if not host or host in _DISCORD_CDN_HOSTS:
                continue
            if host in _TWITTER_X_HOSTS or host.endswith((".twitter.com", ".x.com")):
                twitter_x += 1
            elif host in _YOUTUBE_HOSTS or host.endswith(".youtube.com"):
                youtube += 1
            elif host in _BILIBILI_HOSTS or host.endswith(".bilibili.com"):
                bilibili += 1
            elif host in _THREADS_HOSTS or host.endswith((".threads.net", ".threads.com")):
                threads += 1
            elif host in _DOUYIN_TIKTOK_HOSTS or host.endswith((".douyin.com", ".tiktok.com")):
                douyin_tiktok += 1
            else:
                other += 1
    total = twitter_x + youtube + bilibili + threads + douyin_tiktok + other
    return GuildLinkDomainBreakdown(
        total_links=total,
        twitter_x=twitter_x,
        youtube=youtube,
        bilibili=bilibili,
        threads=threads,
        douyin_tiktok=douyin_tiktok,
        other=other,
    )


class _GuildScanResult:
    """Intermediate counters accumulated in one pass over a guild's channels in `messages.db`."""

    def __init__(self) -> None:
        self.hourly_counts: list[int] = [0] * 24
        self.monthly_counts: list[int] = [0] * 12
        self.day_counts: Counter[date] = Counter()
        self.day_hour_counts: dict[date, Counter[int]] = {}
        self.day_messages: dict[date, list[str]] = {}
        self.channel_counts: Counter[str] = Counter()
        self.channel_names: dict[str, str] = {}
        self.talker_counts: Counter[str] = Counter()
        self.talker_latest_name: dict[str, str] = {}
        self.raw_contents: list[str] = []
        self.cleaned_contents: list[str] = []
        self.total_chars: int = 0
        self.excluded_bot_msgs: int = 0
        self.first_date: date | None = None
        self.last_date: date | None = None

    def record_human_row(  # noqa: PLR0913 -- unpacked row fields from a single SQLite record
        self,
        tpe_dt: datetime,
        content: str,
        channel_id: str,
        channel_name: str,
        resolved_uid: str | None,
        author_name: str,
    ) -> None:
        """Accumulates one verified human message into guild-wide and per-talker counters."""
        self.raw_contents.append(content)
        self.total_chars += len(content)
        if cleaned := _clean_text_for_phrases(content=content):
            self.cleaned_contents.append(cleaned)

        day = tpe_dt.date()
        self.first_date = day if self.first_date is None else min(self.first_date, day)
        self.last_date = day if self.last_date is None else max(self.last_date, day)
        self.hourly_counts[tpe_dt.hour] += 1
        self.monthly_counts[tpe_dt.month - 1] += 1
        self.day_counts[day] += 1
        self.day_hour_counts.setdefault(day, Counter())[tpe_dt.hour] += 1
        if len(self.day_messages.get(day, ())) < 30:
            self.day_messages.setdefault(day, []).append(content)

        if channel_id:
            self.channel_counts[channel_id] += 1
            if channel_name:
                self.channel_names[channel_id] = channel_name

        if resolved_uid is not None and resolved_uid.isascii() and resolved_uid.isdigit():
            self.talker_counts[resolved_uid] += 1
            if author_name:
                self.talker_latest_name[resolved_uid] = author_name


def _attribute_legacy_rows(
    scan: _GuildScanResult,
    legacy_rows: list[tuple[str, str, datetime, str, str]],
    author_name_to_ids: dict[str, set[str]],
    bot_id_strs: set[str],
) -> None:
    """Attributes legacy `author_id == channel_id` rows when `author` maps to one real user ID."""
    unique_author_map: dict[str, str] = {
        name: next(iter(ids)) for name, ids in author_name_to_ids.items() if len(ids) == 1
    }
    for author_name, content, tpe_dt, ch_id, ch_name in legacy_rows:
        resolved = unique_author_map.get(author_name) if author_name else None
        if resolved is not None and resolved in bot_id_strs:
            scan.excluded_bot_msgs += 1
            continue
        scan.record_human_row(
            tpe_dt=tpe_dt,
            content=content,
            channel_id=ch_id,
            channel_name=ch_name,
            resolved_uid=resolved,
            author_name=author_name,
        )


def _scan_guild_messages(
    msg_conn: sqlite3.Connection | None,
    channel_ids: Collection[int],
    bot_user_ids: Collection[int],
    year: int,
) -> _GuildScanResult:
    """Streams a guild's yearly channel rows, attributing uniquely resolvable legacy rows."""
    scan = _GuildScanResult()
    if msg_conn is None or not channel_ids or "messages" not in _existing_tables(conn=msg_conn):
        return scan

    start_utc, end_utc = taipei_year_utc_bounds(year=year)
    bot_id_strs = {str(bid) for bid in bot_user_ids}
    channel_id_strs = sorted({str(cid) for cid in channel_ids})

    # Maps observed `author` usernames on valid non-channel rows to their distinct `author_id`s.
    author_name_to_ids: dict[str, set[str]] = {}
    legacy_rows: list[tuple[str, str, datetime, str, str]] = []

    for chunk in _chunked(items=channel_id_strs):
        placeholders = ",".join("?" for _ in chunk)
        cursor = msg_conn.execute(
            f"""
            SELECT content, created_at, channel_name, channel_id, author, author_id, source_type
            FROM messages
            WHERE channel_id IN ({placeholders}) AND created_at >= ? AND created_at < ?
            ORDER BY created_at ASC
            """,  # noqa: S608 -- placeholders are strictly '?' tokens for channel IDs
            (*chunk, start_utc, end_utc),
        )
        for row in cursor:
            tpe_dt = _parse_utc_to_taipei(raw=str(row["created_at"] or ""))
            if tpe_dt is None or tpe_dt.year != year:
                continue
            source_type = str(row["source_type"] or "guild")
            ch_id = str(row["channel_id"] or "")
            ch_name = str(row["channel_name"] or "")
            author_name = str(row["author"] or "").strip()
            raw_author_id = str(row["author_id"] or "").strip()
            content = str(row["content"] or "")

            if source_type == "guild" and raw_author_id == ch_id:
                legacy_rows.append((author_name, content, tpe_dt, ch_id, ch_name))
                continue

            resolved_uid: str | None = None
            if raw_author_id.isascii() and raw_author_id.isdigit():
                if author_name:
                    author_name_to_ids.setdefault(author_name, set()).add(raw_author_id)
                if raw_author_id in bot_id_strs:
                    scan.excluded_bot_msgs += 1
                    continue
                resolved_uid = raw_author_id

            scan.record_human_row(
                tpe_dt=tpe_dt,
                content=content,
                channel_id=ch_id,
                channel_name=ch_name,
                resolved_uid=resolved_uid,
                author_name=author_name,
            )

    _attribute_legacy_rows(
        scan=scan,
        legacy_rows=legacy_rows,
        author_name_to_ids=author_name_to_ids,
        bot_id_strs=bot_id_strs,
    )
    return scan


def _table_columns(conn: sqlite3.Connection, table_name: str) -> set[str]:
    """Returns column names for `table_name` so optional columns degrade cleanly in minimal DBs."""
    rows = conn.execute(f"PRAGMA table_info({table_name})").fetchall()
    return {str(row["name"]) for row in rows}


def _read_guild_usage_rank(
    reply_conn: sqlite3.Connection, guild_id: int, start_tpe: str, end_tpe: str
) -> tuple[int, int | None, int]:
    """Returns `(feature_count, 1-based rank, total_ranked_guilds)` from `feature_usage`."""
    rows = reply_conn.execute(
        """
        SELECT guild_id, COUNT(*) AS cnt
        FROM feature_usage
        WHERE guild_id IS NOT NULL AND at >= ? AND at < ?
        GROUP BY guild_id
        ORDER BY cnt DESC, guild_id ASC
        """,
        (start_tpe, end_tpe),
    ).fetchall()
    for rank, row in enumerate(rows, start=1):
        if int(row["guild_id"]) == guild_id:
            return int(row["cnt"]), rank, len(rows)
    return 0, None, len(rows)


def _read_guild_feedback(
    reply_conn: sqlite3.Connection, guild_id: int, start_tpe: str, end_tpe: str
) -> tuple[int, int]:
    """Returns `(upvotes, total_explicit_votes)` cast on bot replies in `guild_id` during `year`."""
    feedback_cols = _table_columns(conn=reply_conn, table_name="reply_feedback")
    regen_filter = (
        "AND (rf.reason_tag IS NULL OR rf.reason_tag != 'regen')"
        if "reason_tag" in feedback_cols
        else ""
    )
    rows = reply_conn.execute(
        f"""
        SELECT rf.vote, COUNT(*) AS cnt
        FROM reply_feedback rf
        INNER JOIN reply_turn rt ON rf.reply_message_id = rt.reply_message_id
        WHERE rt.guild_id = ?
          AND rf.created_at >= ? AND rf.created_at < ?
          {regen_filter}
        GROUP BY rf.vote
        """,  # noqa: S608 -- regen_filter is a fixed static SQL clause
        (guild_id, start_tpe, end_tpe),
    ).fetchall()
    counts = {str(row["vote"]): int(row["cnt"]) for row in rows}
    up = counts.get("up", 0)
    down = counts.get("down", 0)
    return up, up + down


def _read_guild_reply_db_metrics(
    reply_conn: sqlite3.Connection | None, guild_id: int, year: int
) -> tuple[int, int | None, int, int, int, int]:
    """Reads yearly guild bot metrics from `reply.db` using native Asia/Taipei bounds."""
    if reply_conn is None:
        return 0, None, 0, 0, 0, 0
    tables = _existing_tables(conn=reply_conn)
    start_tpe, end_tpe = taipei_year_local_bounds(year=year)

    bot_feature_count, bot_guild_rank, bot_total_ranked_guilds = (
        _read_guild_usage_rank(
            reply_conn=reply_conn, guild_id=guild_id, start_tpe=start_tpe, end_tpe=end_tpe
        )
        if "feature_usage" in tables
        else (0, None, 0)
    )

    bot_reply_count = 0
    if "reply_turn" in tables:
        row = reply_conn.execute(
            """
            SELECT COUNT(*) AS cnt FROM reply_turn
            WHERE guild_id = ? AND created_at >= ? AND created_at < ?
            """,
            (guild_id, start_tpe, end_tpe),
        ).fetchone()
        bot_reply_count = int(row["cnt"]) if row is not None else 0

    bot_feedback_up, bot_feedback_total = (
        _read_guild_feedback(
            reply_conn=reply_conn, guild_id=guild_id, start_tpe=start_tpe, end_tpe=end_tpe
        )
        if "reply_feedback" in tables and "reply_turn" in tables
        else (0, 0)
    )

    return (
        bot_feature_count,
        bot_guild_rank,
        bot_total_ranked_guilds,
        bot_reply_count,
        bot_feedback_up,
        bot_feedback_total,
    )


def _list_eligible_guild_ids_sync(
    year: int, min_usage: int, min_active_users: int, reply_db_path: Path
) -> list[int]:
    """Synchronously lists guild IDs meeting usage and distinct-user thresholds in `reply.db`."""
    conn = _connect_readonly(db_path=reply_db_path)
    if conn is None:
        return []
    try:
        if "feature_usage" not in _existing_tables(conn=conn):
            return []
        start_tpe, end_tpe = taipei_year_local_bounds(year=year)
        rows = conn.execute(
            """
            SELECT guild_id, COUNT(*) AS usage_cnt, COUNT(DISTINCT user_id) AS active_users
            FROM feature_usage
            WHERE guild_id IS NOT NULL AND at >= ? AND at < ?
            GROUP BY guild_id
            HAVING usage_cnt >= ? AND active_users >= ?
            ORDER BY usage_cnt DESC, guild_id ASC
            """,
            (start_tpe, end_tpe, min_usage, min_active_users),
        ).fetchall()
        return [int(row["guild_id"]) for row in rows if int(row["guild_id"]) >= 1]
    finally:
        conn.close()


def _count_guild_human_messages_sync(
    channel_ids: Collection[int], year: int, bot_user_ids: Collection[int], messages_db_path: Path
) -> int:
    """Synchronously counts non-bot messages across `channel_ids` for `year` (Asia/Taipei)."""
    if not channel_ids:
        return 0
    conn = _connect_readonly(db_path=messages_db_path)
    if conn is None:
        return 0
    try:
        if "messages" not in _existing_tables(conn=conn):
            return 0
        start_utc, end_utc = taipei_year_utc_bounds(year=year)
        channel_id_strs = sorted({str(cid) for cid in channel_ids})
        bot_id_strs = sorted({str(bid) for bid in bot_user_ids})
        total = 0
        for chunk in _chunked(items=channel_id_strs):
            ch_ph = ",".join("?" for _ in chunk)
            if bot_id_strs:
                bot_ph = ",".join("?" for _ in bot_id_strs)
                row = conn.execute(
                    f"""
                    SELECT COUNT(*) AS cnt FROM messages
                    WHERE channel_id IN ({ch_ph})
                      AND created_at >= ? AND created_at < ?
                      AND (author_id IS NULL OR author_id NOT IN ({bot_ph}))
                    """,  # noqa: S608 -- placeholders are strictly '?' tokens
                    (*chunk, start_utc, end_utc, *bot_id_strs),
                ).fetchone()
            else:
                row = conn.execute(
                    f"""
                    SELECT COUNT(*) AS cnt FROM messages
                    WHERE channel_id IN ({ch_ph}) AND created_at >= ? AND created_at < ?
                    """,  # noqa: S608 -- placeholders are strictly '?' tokens
                    (*chunk, start_utc, end_utc),
                ).fetchone()
            total += int(row["cnt"]) if row is not None else 0
        return total
    finally:
        conn.close()


def _collect_guild_recap_stats_sync(
    guild_id: int,
    year: int,
    context: GuildFetchContext,
    messages_db_path: Path,
    reply_db_path: Path,
) -> GuildRecapStats:
    """Synchronously aggregates all yearly stats for `guild_id` from `messages.db` and `reply.db`."""
    msg_conn = _connect_readonly(db_path=messages_db_path)
    reply_conn = _connect_readonly(db_path=reply_db_path)
    try:
        (
            bot_feature_count,
            bot_guild_rank,
            bot_total_ranked_guilds,
            bot_reply_count,
            bot_feedback_up,
            bot_feedback_total,
        ) = _read_guild_reply_db_metrics(reply_conn=reply_conn, guild_id=guild_id, year=year)

        scan = _scan_guild_messages(
            msg_conn=msg_conn,
            channel_ids=context.channel_ids,
            bot_user_ids=context.bot_user_ids,
            year=year,
        )

        total_human_msgs = len(scan.raw_contents)
        avg_chars = round(scan.total_chars / total_human_msgs, 1) if total_human_msgs else 0.0
        active_days = len(scan.day_counts)
        longest_streak, streak_end_date = _compute_longest_streak(
            active_dates=set(scan.day_counts)
        )

        peak_day: GuildPeakDayStat | None = None
        if scan.day_counts:
            best_day, best_day_count = sorted(
                scan.day_counts.items(), key=lambda item: (-item[1], item[0])
            )[0]
            day_hours = scan.day_hour_counts.get(best_day, Counter())
            if day_hours:
                burst_hour, burst_count = sorted(
                    day_hours.items(), key=lambda item: (-item[1], item[0])
                )[0]
            else:
                burst_hour, burst_count = None, 0
            peak_day = GuildPeakDayStat(
                date=best_day.isoformat(),
                count=best_day_count,
                peak_hour=burst_hour,
                peak_hour_count=burst_count,
                sample_context=_build_peak_sample_context(
                    day_messages=scan.day_messages.get(best_day, [])
                ),
            )

        peak_hour = max(range(24), key=lambda h: scan.hourly_counts[h])
        peak_hour_count = scan.hourly_counts[peak_hour]
        night_owl_count = sum(scan.hourly_counts[0:6])
        night_owl_pct = (
            round((night_owl_count / total_human_msgs) * 100.0, 1) if total_human_msgs else 0.0
        )
        quietest_hours, quietest_hours_count = _quietest_two_hours(
            hourly_counts=scan.hourly_counts
        )
        catchphrases = _mine_catchphrases(
            cleaned_messages=scan.cleaned_contents, total_msgs=total_human_msgs
        )
        links = _classify_guild_links(messages=scan.raw_contents)

        top_channels = [
            GuildChannelStat(
                channel_id=ch_id,
                channel_name=_clean_channel_name(
                    raw_name=scan.channel_names.get(ch_id, ""),
                    channel_id=ch_id,
                    source_type="guild",
                ),
                message_count=cnt,
                share_pct=round((cnt / total_human_msgs) * 100.0, 1) if total_human_msgs else 0.0,
            )
            for ch_id, cnt in scan.channel_counts.most_common(n=5)
        ]

        top_talker_pairs = scan.talker_counts.most_common(n=5)
        resolved_names = _resolve_user_names(
            user_ids=[uid for uid, _ in top_talker_pairs], msg_conn=msg_conn, reply_conn=reply_conn
        )
        top_talkers: list[GuildTalkerStat] = []
        top_five_sum = 0
        for uid_str, cnt in top_talker_pairs:
            uid_int = int(uid_str)
            if uid_int < 1:
                continue
            resolved = resolved_names.get(uid_str)
            fallback_name = scan.talker_latest_name.get(uid_str, "")
            username = (resolved[0] if resolved else "") or fallback_name
            display_name = (resolved[1] if resolved else "") or username or f"User {uid_int}"
            top_five_sum += cnt
            top_talkers.append(
                GuildTalkerStat(
                    user_id=uid_int,
                    display_name=display_name,
                    username=username,
                    message_count=cnt,
                    share_pct=round((cnt / total_human_msgs) * 100.0, 1)
                    if total_human_msgs
                    else 0.0,
                )
            )

        top_talkers_share_pct = (
            round((top_five_sum / total_human_msgs) * 100.0, 1) if total_human_msgs else 0.0
        )

        return GuildRecapStats(
            guild_id=guild_id,
            year=year,
            guild_name=context.guild_name.strip() or f"Server {guild_id}",
            member_count=context.member_count,
            first_message_date=scan.first_date.isoformat()
            if scan.first_date is not None
            else None,
            last_message_date=scan.last_date.isoformat() if scan.last_date is not None else None,
            total_human_msgs=total_human_msgs,
            excluded_bot_msgs=scan.excluded_bot_msgs,
            total_chars=scan.total_chars,
            avg_chars=avg_chars,
            active_human_members=len(scan.talker_counts),
            active_days=active_days,
            longest_streak=longest_streak,
            streak_end_date=streak_end_date,
            peak_day=peak_day,
            peak_hour=peak_hour,
            peak_hour_count=peak_hour_count,
            hourly_counts=scan.hourly_counts,
            monthly_counts=scan.monthly_counts,
            night_owl_count=night_owl_count,
            night_owl_pct=night_owl_pct,
            quietest_hours=quietest_hours,
            quietest_hours_count=quietest_hours_count,
            top_channels=top_channels,
            top_talkers=top_talkers,
            top_talkers_share_pct=top_talkers_share_pct,
            catchphrases=catchphrases,
            links=links,
            bot_feature_count=bot_feature_count,
            bot_guild_rank=bot_guild_rank,
            bot_total_ranked_guilds=bot_total_ranked_guilds,
            bot_reply_count=bot_reply_count,
            bot_feedback_up=bot_feedback_up,
            bot_feedback_total=bot_feedback_total,
        )
    finally:
        if msg_conn is not None:
            msg_conn.close()
        if reply_conn is not None:
            reply_conn.close()


async def list_eligible_guild_ids(
    year: int, min_usage: int = 100, min_active_users: int = 3, reply_db_path: Path | None = None
) -> list[int]:
    """Returns guild IDs meeting usage and distinct active-user thresholds in `reply.db`."""
    rep_path = reply_db_path if reply_db_path is not None else DATABASE_DIR / "reply.db"
    return await asyncio.to_thread(
        _list_eligible_guild_ids_sync,
        year=year,
        min_usage=min_usage,
        min_active_users=min_active_users,
        reply_db_path=rep_path,
    )


async def count_guild_human_messages(
    channel_ids: Collection[int],
    year: int,
    bot_user_ids: Collection[int] = (),
    messages_db_path: Path | None = None,
) -> int:
    """Returns the guild's non-bot message count across `channel_ids` for `year` (Asia/Taipei)."""
    msg_path = messages_db_path if messages_db_path is not None else DATABASE_DIR / "messages.db"
    return await asyncio.to_thread(
        _count_guild_human_messages_sync,
        channel_ids=channel_ids,
        year=year,
        bot_user_ids=bot_user_ids,
        messages_db_path=msg_path,
    )


async def collect_guild_recap_stats(
    guild_id: int,
    year: int,
    context: GuildFetchContext,
    messages_db_path: Path | None = None,
    reply_db_path: Path | None = None,
) -> GuildRecapStats:
    """Aggregates full yearly statistics for `guild_id` off the event loop."""
    msg_path = messages_db_path if messages_db_path is not None else DATABASE_DIR / "messages.db"
    rep_path = reply_db_path if reply_db_path is not None else DATABASE_DIR / "reply.db"
    return await asyncio.to_thread(
        _collect_guild_recap_stats_sync,
        guild_id=guild_id,
        year=year,
        context=context,
        messages_db_path=msg_path,
        reply_db_path=rep_path,
    )
