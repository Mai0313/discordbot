"""Unit tests for read-only SQLite recap stats aggregation (`services/recap/stats.py`)."""

from pathlib import Path
import sqlite3

from discordbot.services.recap.stats import (
    count_user_messages,
    list_eligible_user_ids,
    taipei_year_utc_bounds,
    collect_user_recap_stats,
    taipei_year_local_bounds,
)


def _seed_messages_db(path: Path) -> None:
    """Creates a minimal `messages.db` matching the production schema and indexes."""
    with sqlite3.connect(database=path) as conn:
        conn.execute(
            """
            CREATE TABLE messages (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                discord_message_id TEXT,
                source_type TEXT NOT NULL,
                author TEXT,
                author_id TEXT,
                content TEXT,
                created_at TEXT,
                channel_name TEXT,
                channel_id TEXT,
                attachments TEXT,
                stickers TEXT
            )
            """
        )
        conn.execute("CREATE INDEX ix_messages_created_at ON messages (created_at)")
        conn.execute(
            "CREATE INDEX ix_messages_author_id_created_at ON messages (author_id, created_at)"
        )
        conn.execute(
            "CREATE INDEX ix_messages_channel_id_created_at ON messages (channel_id, created_at)"
        )
        rows = [
            # Boundary: 2025-12-31 15:59:59 UTC == 2025-12-31 23:59:59 TPE -> MUST BE EXCLUDED from 2026.
            (
                "m0",
                "guild",
                "mai9999",
                "100",
                "笑死",
                "2025-12-31 15:59:59",
                "channel_stocks_500",
                "500",
            ),
            # Boundary: 2025-12-31 16:00:00 UTC == 2026-01-01 00:00:00 TPE -> INCLUDED (hour 0, night owl!).
            (
                "m1",
                "guild",
                "mai9999",
                "100",
                "笑死 https://www.threads.net/@foo/post/1 <@200>",
                "2025-12-31 16:00:00",
                "channel_stocks_500",
                "500",
            ),
            # 2026-01-02 01:30:00 TPE (2026-01-01 17:30:00 UTC) -> streak day 2, night owl.
            (
                "m2",
                "guild",
                "mai9999",
                "100",
                "笑死",
                "2026-01-01 17:30:00",
                "channel_stocks_500",
                "500",
            ),
            # 2026-01-03 21:15:00 TPE (2026-01-03 13:15:00 UTC) -> streak day 3, peak day (3 msgs).
            (
                "m3",
                "guild",
                "mai9999",
                "100",
                "笑死 真的太扯 https://youtu.be/abc123 <@200>",
                "2026-01-03 13:15:00",
                "channel_stocks_500",
                "500",
            ),
            (
                "m4",
                "guild",
                "mai9999",
                "100",
                "真的",
                "2026-01-03 13:20:00",
                "channel_stocks_500",
                "500",
            ),
            (
                "m5",
                "guild",
                "mai9999",
                "100",
                "真的 https://v.douyin.com/xyz/ https://cdn.discordapp.com/attachments/1/2/a.png",
                "2026-01-03 13:25:00",
                "channel_chat_501",
                "501",
            ),
            # 2026-06-15 14:00:00 TPE (2026-06-15 06:00:00 UTC) -> separate day, other link.
            (
                "m6",
                "dm",
                "mai9999",
                "100",
                "hello https://example.com/news <@300>",
                "2026-06-15 06:00:00",
                "DM_bot_999",
                "999",
            ),
            # Boundary: 2026-12-31 16:00:00 UTC == 2027-01-01 00:00:00 TPE -> MUST BE EXCLUDED from 2026.
            (
                "m7",
                "guild",
                "mai9999",
                "100",
                "明年見",
                "2026-12-31 16:00:00",
                "channel_stocks_500",
                "500",
            ),
            # Another user in channel 500 with more messages so user 100 is rank #2 in channel 500.
            (
                "o1",
                "guild",
                "whale",
                "200",
                "hi",
                "2026-02-01 10:00:00",
                "channel_stocks_500",
                "500",
            ),
            (
                "o2",
                "guild",
                "whale",
                "200",
                "hi",
                "2026-02-01 10:01:00",
                "channel_stocks_500",
                "500",
            ),
            (
                "o3",
                "guild",
                "whale",
                "200",
                "hi",
                "2026-02-01 10:02:00",
                "channel_stocks_500",
                "500",
            ),
            (
                "o4",
                "guild",
                "whale",
                "200",
                "hi",
                "2026-02-01 10:03:00",
                "channel_stocks_500",
                "500",
            ),
            (
                "o5",
                "guild",
                "whale",
                "200",
                "hi",
                "2026-02-01 10:04:00",
                "channel_stocks_500",
                "500",
            ),
            (
                "o6",
                "guild",
                "alice",
                "300",
                "hey",
                "2026-02-02 10:00:00",
                "channel_chat_501",
                "501",
            ),
        ]
        conn.executemany(
            """
            INSERT INTO messages
                (discord_message_id, source_type, author, author_id, content, created_at, channel_name, channel_id)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            rows,
        )


def _seed_reply_db(path: Path) -> None:
    """Creates a minimal `reply.db` using Asia/Taipei wall-clock timestamps."""
    with sqlite3.connect(database=path) as conn:
        conn.execute(
            "CREATE TABLE reply_user (user_id INTEGER PRIMARY KEY, username TEXT, global_name TEXT)"
        )
        conn.execute(
            "CREATE TABLE reply_turn (reply_message_id INTEGER PRIMARY KEY, author_id INTEGER, created_at TEXT)"
        )
        conn.execute(
            "CREATE TABLE feature_usage (id INTEGER PRIMARY KEY, user_id INTEGER, at TEXT)"
        )
        conn.execute(
            "CREATE TABLE reply_feedback (reply_message_id INTEGER, user_id INTEGER, vote TEXT, created_at TEXT)"
        )
        conn.execute(
            "CREATE TABLE research (thread_id INTEGER PRIMARY KEY, owner_id INTEGER, created_at TEXT)"
        )
        conn.executemany(
            "INSERT INTO reply_user (user_id, username, global_name) VALUES (?, ?, ?)",
            [(100, "mai9999", "Mai"), (200, "whale", "WhaleKing")],
        )
        # Note: reply.db stores Asia/Taipei directly (so 2026-01-01 00:30:00 is inside 2026,
        # while 2025-12-31 23:30:00 is NOT inside 2026!).
        conn.executemany(
            "INSERT INTO reply_turn (reply_message_id, author_id, created_at) VALUES (?, ?, ?)",
            [
                (1, 200, "2026-03-01 12:00:00"),
                (2, 200, "2026-03-02 12:00:00"),
                (3, 200, "2026-03-03 12:00:00"),
                (4, 100, "2026-01-01 00:30:00"),
                (5, 100, "2026-05-01 20:00:00"),
                (6, 100, "2025-12-31 23:30:00"),  # Previous year TPE -> excluded
            ],
        )
        conn.executemany(
            "INSERT INTO feature_usage (id, user_id, at) VALUES (?, ?, ?)",
            [(1, 100, "2026-01-01 01:00:00"), (2, 100, "2026-04-01 09:00:00")],
        )
        conn.executemany(
            "INSERT INTO reply_feedback (reply_message_id, user_id, vote, created_at) VALUES (?, ?, ?, ?)",
            [(4, 100, "up", "2026-01-01 00:31:00"), (5, 100, "down", "2026-05-01 20:01:00")],
        )
        conn.execute(
            "INSERT INTO research (thread_id, owner_id, created_at) VALUES (99, 100, '2026-07-01 10:00:00')"
        )


def test_taipei_year_bounds() -> None:
    """UTC bounds shift -8h while local TPE bounds stay on midnight Jan 1."""
    assert taipei_year_utc_bounds(year=2026) == ("2025-12-31 16:00:00", "2026-12-31 16:00:00")
    assert taipei_year_local_bounds(year=2026) == ("2026-01-01 00:00:00", "2027-01-01 00:00:00")


async def test_collect_user_recap_stats_full_accuracy(tmp_path: Path) -> None:
    """Verifies dual-timezone bounds, streaks, catchphrases, links, channels, mentions, and bot rank."""
    msg_db = tmp_path / "messages.db"
    rep_db = tmp_path / "reply.db"
    _seed_messages_db(path=msg_db)
    _seed_reply_db(path=rep_db)

    assert await count_user_messages(user_id=100, year=2026, messages_db_path=msg_db) == 6
    assert await list_eligible_user_ids(year=2026, min_messages=5, messages_db_path=msg_db) == [
        100,
        200,
    ]
    assert await list_eligible_user_ids(
        year=2026, min_messages=5, messages_db_path=msg_db, exclude_user_ids=[200]
    ) == [100]

    stats = await collect_user_recap_stats(
        user_id=100, year=2026, messages_db_path=msg_db, reply_db_path=rep_db
    )
    assert stats.username == "mai9999"
    assert stats.display_name == "Mai"
    assert stats.total_msgs == 6
    assert stats.first_message_date == "2026-01-01"
    assert stats.last_message_date == "2026-06-15"
    assert stats.active_days == 4
    assert stats.longest_streak == 3
    assert stats.streak_end_date == "2026-01-03"
    assert stats.peak_day is not None
    assert stats.peak_day.date == "2026-01-03"
    assert stats.peak_day.count == 3

    # Hours in Asia/Taipei: 00 (1), 01 (1), 14 (1), 21 (3).
    assert stats.hourly_counts[0] == 1
    assert stats.hourly_counts[1] == 1
    assert stats.hourly_counts[14] == 1
    assert stats.hourly_counts[21] == 3
    assert stats.night_owl_count == 2
    assert stats.night_owl_pct == 33.3
    assert stats.monthly_counts[0] == 5
    assert stats.monthly_counts[5] == 1

    # Catchphrases: "笑死" appears in 3 full-year messages, "真的" appears in 3 full-year messages.
    phrases = {c.phrase: c.count for c in stats.catchphrases}
    assert phrases["笑死"] == 3
    assert phrases["真的"] == 3

    # Links: 1 Threads, 1 YouTube, 1 Douyin, 1 Other; Discord CDN attachment ignored.
    assert stats.links.total_links == 4
    assert stats.links.threads == 1
    assert stats.links.youtube == 1
    assert stats.links.douyin_tiktok == 1
    assert stats.links.other == 1

    # Channels: #stocks is #1 with 4 msgs and user 100 is rank 2 behind whale (5 msgs).
    assert stats.top_channels[0].channel_name == "#stocks"
    assert stats.top_channels[0].count == 4
    assert stats.top_channels[0].rank_in_channel == 2

    # Mentions: @200 resolved via reply_user ("WhaleKing", 2), @300 resolved via messages ("alice", 1).
    assert [(m.user_id, m.display_name, m.count) for m in stats.top_mentions] == [
        ("200", "WhaleKing", 2),
        ("300", "alice", 1),
    ]

    # reply.db metrics (TPE bounds, no -8h shift): 2 turns in 2026 -> rank #2 of 2 users.
    assert stats.bot_reply_count == 2
    assert stats.bot_usage_rank == 2
    assert stats.bot_total_ranked_users == 2
    assert stats.bot_feature_count == 2
    assert stats.bot_feedback_up == 1
    assert stats.bot_feedback_down == 1
    assert stats.bot_research_count == 1


async def test_stats_missing_databases_degrade_cleanly(tmp_path: Path) -> None:
    """Missing SQLite files yield empty zeroed stats and empty eligibility lists."""
    missing_msg = tmp_path / "no_messages.db"
    missing_rep = tmp_path / "no_reply.db"
    assert await count_user_messages(user_id=100, year=2026, messages_db_path=missing_msg) == 0
    assert (
        await list_eligible_user_ids(year=2026, min_messages=1, messages_db_path=missing_msg) == []
    )
    stats = await collect_user_recap_stats(
        user_id=100, year=2026, messages_db_path=missing_msg, reply_db_path=missing_rep
    )
    assert stats.total_msgs == 0
    assert stats.peak_day is None
    assert stats.catchphrases == []


async def test_corrupted_guild_author_eq_channel_excluded_while_dm_kept(tmp_path: Path) -> None:
    """Legacy `guild` rows with `author_id == channel_id` are ignored while valid `dm` rows stay."""
    msg_db = tmp_path / "messages.db"
    with sqlite3.connect(database=msg_db) as conn:
        conn.execute(
            """
            CREATE TABLE messages (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                discord_message_id TEXT,
                source_type TEXT NOT NULL,
                author TEXT,
                author_id TEXT,
                content TEXT,
                created_at TEXT,
                channel_name TEXT,
                channel_id TEXT,
                attachments TEXT,
                stickers TEXT
            )
            """
        )
        rows: list[tuple[str, str, str, str, str, str, str, str]] = []
        for i in range(20):
            rows.append((
                f"bad{i}",
                "guild",
                "corrupted_channel_author",
                "500",
                "noise",
                f"2026-04-01 10:00:{i:02d}",
                "channel_stocks_500",
                "500",
            ))
        for i in range(6):
            rows.append((
                f"dm{i}",
                "dm",
                "dm_user",
                "777",
                "hello dm",
                f"2026-04-02 10:00:{i:02d}",
                "DM_dm_user_777",
                "777",
            ))
        for i in range(5):
            rows.append((
                f"ok{i}",
                "guild",
                "real_member",
                "100",
                "real chat",
                f"2026-04-03 10:00:{i:02d}",
                "channel_stocks_500",
                "500",
            ))
        conn.executemany(
            """
            INSERT INTO messages
                (discord_message_id, source_type, author, author_id, content, created_at, channel_name, channel_id)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            rows,
        )

    assert await list_eligible_user_ids(year=2026, min_messages=5, messages_db_path=msg_db) == [
        777,
        100,
    ]
    assert await count_user_messages(user_id=500, year=2026, messages_db_path=msg_db) == 0
    assert await count_user_messages(user_id=777, year=2026, messages_db_path=msg_db) == 6

    member_stats = await collect_user_recap_stats(
        user_id=100, year=2026, messages_db_path=msg_db, reply_db_path=tmp_path / "none.db"
    )
    assert member_stats.top_channels[0].channel_name == "#stocks"
    assert member_stats.top_channels[0].rank_in_channel == 1

    dm_stats = await collect_user_recap_stats(
        user_id=777, year=2026, messages_db_path=msg_db, reply_db_path=tmp_path / "none.db"
    )
    assert dm_stats.total_msgs == 6
