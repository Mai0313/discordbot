"""Tests for `reply_user` identity extraction, atomic upserts, backfill, and summary view."""

from types import SimpleNamespace
from pathlib import Path
import sqlite3
from datetime import UTC, datetime

import pytest
from alembic import command

from discordbot.utils.timezone import TAIWAN_TIMEZONE
from discordbot.utils.reply_users import (
    load_reply_users,
    extract_reply_user_identity,
    upsert_reply_user_in_session,
)
from discordbot.utils.sqlite_config import open_reply_session

from tests.helpers.migrations import migration_config
from tests.helpers.discord_mocks import FakeUser


def test_extract_reply_user_identity_normalizes_blanks_and_excludes_guild_avatar() -> None:
    """Extracts global identity fields, normalizes blanks to None, and ignores guild avatars."""
    user = FakeUser(
        user_id=42,
        name="  alice  ",
        display_name="Server Nick",
        global_name="  Alice Global  ",
        avatar_url="https://cdn.test/global.png",
        guild_avatar_url="https://cdn.test/guild.png",
    )
    identity = extract_reply_user_identity(user=user)
    assert identity.user_id == 42
    assert identity.username == "alice"
    assert identity.global_name == "Alice Global"
    assert identity.avatar_url == "https://cdn.test/global.png"

    blank_user = SimpleNamespace(id=43, name="   ", global_name="", avatar=None)
    blank_identity = extract_reply_user_identity(user=blank_user)
    assert (blank_identity.user_id, blank_identity.username, blank_identity.global_name) == (
        43,
        None,
        None,
    )
    assert blank_identity.avatar_url is None

    with pytest.raises(TypeError, match="integer id"):
        extract_reply_user_identity(user=SimpleNamespace(id=True))
    with pytest.raises(TypeError, match="integer id"):
        extract_reply_user_identity(user=SimpleNamespace())


async def test_upsert_reply_user_coalesces_identity_and_normalizes_taipei_bounds() -> None:
    """Upserts normalize UTC to Asia/Taipei, preserve non-null fields, and keep bounds monotonic."""
    t_mid_utc = datetime(2026, 12, 10, 4, 0, 0, tzinfo=UTC)  # 12:00:00+08:00
    t_early_taipei = datetime(2026, 12, 10, 9, 30, 0, tzinfo=TAIWAN_TIMEZONE)
    t_late_taipei = datetime(2026, 12, 10, 18, 45, 0, tzinfo=TAIWAN_TIMEZONE)

    async with open_reply_session() as session, session.begin():
        await upsert_reply_user_in_session(
            session=session,
            user_id=1001,
            username="alice",
            global_name="Alice",
            avatar_url="https://cdn.test/a1.png",
            seen_at=t_mid_utc,
        )

    # Later call with blank/None identity and an earlier timestamp preserves identity and lowers first_seen_at.
    async with open_reply_session() as session, session.begin():
        await upsert_reply_user_in_session(
            session=session,
            user_id=1001,
            username="   ",
            global_name=None,
            avatar_url="",
            seen_at=t_early_taipei,
        )

    profiles = await load_reply_users(user_ids=[1001, 9999])
    assert set(profiles) == {1001}
    profile = profiles[1001]
    assert profile.username == "alice"
    assert profile.global_name == "Alice"
    assert profile.avatar_url == "https://cdn.test/a1.png"
    assert profile.first_seen_at == t_early_taipei
    assert profile.last_seen_at == datetime(2026, 12, 10, 12, 0, 0, tzinfo=TAIWAN_TIMEZONE)
    assert profile.updated_at == datetime(2026, 12, 10, 12, 0, 0, tzinfo=TAIWAN_TIMEZONE)

    # Non-blank fields overwrite old values and advance last_seen_at/updated_at.
    async with open_reply_session() as session, session.begin():
        await upsert_reply_user_in_session(
            session=session,
            user_id=1001,
            username="alice_new",
            global_name="Alice Two",
            avatar_url="https://cdn.test/a2.png",
            seen_at=t_late_taipei,
        )

    updated = (await load_reply_users(user_ids={1001}))[1001]
    assert updated.username == "alice_new"
    assert updated.global_name == "Alice Two"
    assert updated.avatar_url == "https://cdn.test/a2.png"
    assert updated.first_seen_at == t_early_taipei
    assert updated.last_seen_at == t_late_taipei
    assert updated.updated_at == t_late_taipei


async def test_load_reply_users_short_circuits_empty_input(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Passing an empty collection returns `{}` without opening a database session."""

    def _unexpected_open() -> object:
        raise AssertionError("open_reply_session should not be called for empty user_ids")

    monkeypatch.setattr("discordbot.utils.reply_users.open_reply_session", _unexpected_open)
    assert await load_reply_users(user_ids=()) == {}


def test_reply_user_migration_backfill_and_summary_view(tmp_path: Path) -> None:
    """Upgrading from `f7a2b5c49e63` backfills all 5 tables and builds accurate summary CTEs."""
    db_path = tmp_path / "reply_backfill.db"
    cfg = migration_config(database="reply", db_path=db_path)
    command.upgrade(config=cfg, revision="f7a2b5c49e63")

    with sqlite3.connect(database=db_path) as conn:
        # User 101: active across all 5 tables with multi-row CTEs, clamped cached_tokens, and NULL reason_tag.
        conn.execute(
            """
            INSERT INTO reply_turn (
                reply_message_id, source_message_id, guild_id, channel_id, author_id,
                author_name, surface, route, model, effort, backend, question, answer,
                input_tokens, output_tokens, cached_tokens, cache_write_tokens, cost_usd, created_at
            ) VALUES
                (1, 11, 10, 20, 101, 'old_name', 'gateway', 'QA', 'm1', 'low', 'responses',
                 'q1', 'a1', 1000, 200, 1500, 50, 0.05, '2026-12-01 10:00:00'),
                (2, 12, 10, 20, 101, '   ', 'gateway', 'IMAGE', 'img', '', 'interactions',
                 'q2', 'a2', NULL, NULL, 999, NULL, NULL, '2026-12-02 10:00:00'),
                (3, 13, 10, 20, 101, 'mid_name', 'ask', 'VIDEO', 'vid', '', 'interactions',
                 'q3', 'a3', 500, 100, -10, 25, 0.10, '2026-12-03 10:00:00'),
                (4, 14, NULL, 21, 102, NULL, 'gateway', 'QA', 'm1', 'medium', 'responses',
                 'q4', 'a4', 200, 40, 100, 0, 0.01, '2026-12-04 08:00:00')
            """
        )
        conn.execute(
            """
            INSERT INTO reply_failure (
                source_message_id, guild_id, channel_id, author_id, author_name,
                surface, streaming, error_type, error_message, elapsed_seconds,
                had_reasoning, had_content, created_at
            ) VALUES
                (21, 10, 20, 101, 'fail_name', 'gateway', 1, 'Timeout', 'err', 1.2, 0, 0,
                 '2026-12-04 09:00:00'),
                (22, 10, 20, 101, '', 'gateway', 1, 'Timeout', 'err2', 1.5, 1, 0,
                 '2026-12-05 09:00:00')
            """
        )
        conn.execute(
            """
            INSERT INTO reply_feedback (
                reply_message_id, user_id, user_name, vote, reason_tag, created_at, updated_at
            ) VALUES
                (1, 101, 'fb_name', 'up', NULL, '2026-12-01 11:00:00', '2026-12-01 11:00:00'),
                (2, 101, 'fb_name', 'down', NULL, '2026-12-02 11:00:00', '2026-12-02 11:00:00'),
                (3, 101, 'fb_latest', 'down', 'tone', '2026-12-03 11:00:00', '2026-12-07 15:00:00'),
                (4, 101, 'fb_regen', 'down', 'regen', '2026-12-04 11:00:00', '2026-12-04 11:00:00')
            """
        )
        conn.execute(
            """
            INSERT INTO access_denial (
                restriction, surface, user_id, user_name, channel_id, notice_sent, created_at
            ) VALUES
                ('cooldown', 'gateway', 101, 'denial_name', 20, 'public', '2026-12-06 08:00:00'),
                ('ban', 'ask', 103, 'only_denied', 20, 'ephemeral', '2026-12-06 12:00:00')
            """
        )
        conn.execute(
            """
            INSERT INTO research (
                thread_id, owner_id, channel_id, guild_id, source_message_id, agent, brief,
                phase, input_tokens, output_tokens, cached_tokens, cost_usd, created_at, updated_at
            ) VALUES
                (501, 101, 20, 10, 11, 'agent', 'b1', 'done', 400, 80, 500, 0.25,
                 '2026-12-01 08:00:00', '2026-12-08 18:00:00'),
                (502, 101, 20, 10, 12, 'agent', 'b2', 'done', 300, 60, 120, 0.15,
                 '2026-12-02 08:00:00', '2026-12-02 09:00:00'),
                (503, 104, 20, 10, 15, 'agent', 'b3', 'done', 100, 20, 50, 0.05,
                 '2026-12-03 08:00:00', '2026-12-03 08:30:00')
            """
        )
        conn.commit()

    command.upgrade(config=cfg, revision="head")
    command.check(config=cfg)

    with sqlite3.connect(database=db_path) as conn:
        conn.row_factory = sqlite3.Row
        rows = {
            row["user_id"]: dict(row)
            for row in conn.execute("SELECT * FROM reply_user_summary ORDER BY user_id").fetchall()
        }

    assert set(rows) == {101, 102, 103, 104}

    # Cached clamped per row: min(1500,1000) + 0(NULL input) + 0(neg) + min(500,400) + 120 = 1520.
    assert rows[101] == {
        "user_id": 101,
        "username": "fb_latest",
        "global_name": None,
        "avatar_url": None,
        "first_seen_at": "2026-12-01 08:00:00",
        "last_seen_at": "2026-12-08 18:00:00",
        "updated_at": "2026-12-08 18:00:00",
        "turn_count": 3,
        "qa_turn_count": 1,
        "image_turn_count": 1,
        "video_turn_count": 1,
        "research_count": 2,
        "failure_count": 2,
        "upvotes": 1,
        "downvotes": 2,
        "regens": 1,
        "denial_count": 1,
        "total_input_tokens": 1000 + 500 + 400 + 300,
        "total_output_tokens": 200 + 100 + 80 + 60,
        "total_cached_tokens": 1000 + 400 + 120,
        "total_cache_write_tokens": 75,
        "total_cost_usd": pytest.approx(expected=0.05 + 0.10 + 0.25 + 0.15),
        "last_turn_at": "2026-12-03 10:00:00",
        "last_research_at": "2026-12-02 08:00:00",
    }

    # User 102 had NULL author_name and is still backfilled cleanly.
    assert (
        rows[102]["username"],
        rows[102]["turn_count"],
        rows[102]["research_count"],
        rows[102]["total_cached_tokens"],
        rows[102]["last_research_at"],
    ) == (None, 1, 0, 100, None)

    # User 103 appeared only in access_denial; all absent CTE sums default to 0 / 0.0.
    assert (
        rows[103]["username"],
        rows[103]["denial_count"],
        rows[103]["turn_count"],
        rows[103]["total_input_tokens"],
        rows[103]["total_cost_usd"],
        rows[103]["last_turn_at"],
        rows[103]["last_research_at"],
    ) == ("only_denied", 1, 0, 0, 0.0, None, None)

    # User 104 appeared only in research (no username column in research).
    assert (
        rows[104]["username"],
        rows[104]["research_count"],
        rows[104]["total_input_tokens"],
        rows[104]["total_cached_tokens"],
        rows[104]["total_cost_usd"],
        rows[104]["last_turn_at"],
        rows[104]["last_research_at"],
    ) == (None, 1, 100, 50, pytest.approx(expected=0.05), None, "2026-12-03 08:00:00")
