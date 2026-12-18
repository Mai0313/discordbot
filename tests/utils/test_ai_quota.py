"""Tests for per-user AI spend quota calculation, persistence, notices, and warning footers."""

import os
from pathlib import Path
from datetime import UTC, datetime, timedelta

import pytest
from sqlalchemy import select
from sqlalchemy.exc import OperationalError
from sqlalchemy.pool import NullPool
from sqlalchemy.ext.asyncio import create_async_engine

from discordbot.utils.ai_quota import (
    QuotaStatus,
    UserQuotaWindowRow,
    render_quota_notice,
    check_ai_quota_denial,
    get_user_quota_status,
    allow_public_quota_notice,
    format_quota_warning_footer,
    ensure_anchored_window_started,
)
from discordbot.utils.timezone import TAIWAN_TIMEZONE
from discordbot.utils.sqlite_config import open_reply_session
from discordbot.utils.llm_transcript import USAGE_FOOTER_RE
from discordbot.cogs.research.database import ResearchSessionRow
from discordbot.cogs.gen_reply.feedback_store import ReplyTurnRow


def _write_quota_toml(path: Path, body: str) -> None:
    """Writes `body` to `path` and bumps `st_mtime_ns` so hot-reload always detects the edit."""
    prev_mtime = path.stat().st_mtime_ns if path.exists() else 0
    path.write_text(data=body, encoding="utf-8")
    st = path.stat()
    if st.st_mtime_ns <= prev_mtime:
        os.utime(path=path, ns=(st.st_atime_ns, prev_mtime + 1_000_000))


async def _insert_reply_turn(
    reply_id: int,
    author_id: int,
    cost_usd: float | None,
    created_at: datetime,
    tokens: tuple[int | None, int | None] = (None, None),
) -> None:
    """Inserts one `reply_turn` row with explicit cost, token counts, and Taipei timestamp."""
    input_tokens, output_tokens = tokens
    async with open_reply_session() as session, session.begin():
        session.add(
            instance=ReplyTurnRow(
                reply_message_id=reply_id,
                source_message_id=reply_id + 1000,
                guild_id=10,
                channel_id=20,
                author_id=author_id,
                surface="gateway",
                route="QA",
                model="gemini-4-neon",
                effort="low",
                backend="responses",
                question="q",
                answer="a",
                cost_usd=cost_usd,
                input_tokens=input_tokens,
                output_tokens=output_tokens,
                created_at=created_at,
            )
        )


async def _insert_research_row(
    thread_id: int,
    owner_id: int,
    cost_usd: float | None,
    created_at: datetime,
    tokens: tuple[int | None, int | None] = (None, None),
) -> None:
    """Inserts one `research` row with explicit cost, token counts, and Taipei timestamp."""
    input_tokens, output_tokens = tokens
    async with open_reply_session() as session, session.begin():
        session.add(
            instance=ResearchSessionRow(
                thread_id=thread_id,
                owner_id=owner_id,
                channel_id=20,
                guild_id=10,
                source_message_id=thread_id + 1000,
                agent="antigravity-preview-09-2026",
                brief="topic",
                phase="done",
                cost_usd=cost_usd,
                input_tokens=input_tokens,
                output_tokens=output_tokens,
                created_at=created_at,
            )
        )


async def test_anchored_mode_read_only_window_lifecycle_and_tokens(
    bot_config_isolated: Path,
) -> None:
    """Anchored mode stays read-only on status checks and sums reply + research spend and tokens."""
    _write_quota_toml(
        path=bot_config_isolated,
        body=(
            "[global.reply.quota]\n"
            "enabled = true\n"
            "window_hours = 20.0\n"
            'window_mode = "anchored"\n'
            "max_cost_usd = 10.0\n"
        ),
    )
    user_id = 1001
    t0 = datetime(2026, 12, 18, 10, 0, 0, tzinfo=TAIWAN_TIMEZONE)

    # Read-only check never creates a `user_quota_window` row.
    initial = await get_user_quota_status(user_id=user_id, now=t0)
    assert initial.window_active is False
    assert initial.window_started_at is None
    assert initial.used_cost_usd == 0.0
    assert initial.turns_in_window == 0
    assert initial.total_tokens_in_window == 0
    assert initial.reset_at is None
    assert initial.remaining_seconds is None
    assert initial.exceeded is False
    async with open_reply_session() as session:
        assert await session.get(UserQuotaWindowRow, user_id) is None

    # Pre-window turn and another user's turn must not be counted after anchor starts at t0.
    await _insert_reply_turn(
        reply_id=1,
        author_id=user_id,
        cost_usd=9.5,
        created_at=t0 - timedelta(minutes=1),
        tokens=(5000, 500),
    )
    await _insert_reply_turn(
        reply_id=2,
        author_id=9999,
        cost_usd=20.0,
        created_at=t0 + timedelta(minutes=5),
        tokens=(9000, 900),
    )

    await ensure_anchored_window_started(user_id=user_id, now=t0)
    # Calling again mid-window keeps the original anchor intact.
    await ensure_anchored_window_started(user_id=user_id, now=t0 + timedelta(hours=3))

    await _insert_reply_turn(
        reply_id=3, author_id=user_id, cost_usd=4.5, created_at=t0, tokens=(1000, 200)
    )
    await _insert_reply_turn(
        reply_id=4, author_id=user_id, cost_usd=None, created_at=t0 + timedelta(hours=1)
    )
    await _insert_research_row(
        thread_id=5,
        owner_id=user_id,
        cost_usd=6.0,
        created_at=t0 + timedelta(hours=2),
        tokens=(3000, 800),
    )

    mid = t0 + timedelta(hours=5)
    status = await get_user_quota_status(user_id=user_id, now=mid)
    assert status.window_active is True
    assert status.window_started_at == t0
    assert status.used_cost_usd == pytest.approx(10.5)
    assert status.remaining_cost_usd == 0.0
    assert status.used_ratio == pytest.approx(1.05)
    assert status.turns_in_window == 3
    assert status.input_tokens_in_window == 4000
    assert status.output_tokens_in_window == 1000
    assert status.total_tokens_in_window == 5000
    assert status.reset_at == t0 + timedelta(hours=20)
    assert status.remaining_seconds == 15 * 3600
    assert status.exceeded is True


async def test_anchored_mode_window_expiry_and_restart(bot_config_isolated: Path) -> None:
    """Anchored window becomes inactive at exact expiry and refreshes when a new turn starts."""
    _write_quota_toml(
        path=bot_config_isolated,
        body=(
            "[global.reply.quota]\n"
            "enabled = true\n"
            "window_hours = 20.0\n"
            'window_mode = "anchored"\n'
            "max_cost_usd = 10.0\n"
        ),
    )
    user_id = 1002
    t0 = datetime(2026, 12, 18, 10, 0, 0, tzinfo=TAIWAN_TIMEZONE)
    await ensure_anchored_window_started(user_id=user_id, now=t0)
    await _insert_reply_turn(
        reply_id=6, author_id=user_id, cost_usd=10.5, created_at=t0 + timedelta(hours=1)
    )

    # Exact expiry boundary (`now == window_started_at + window_hours`) becomes inactive.
    at_expiry = t0 + timedelta(hours=20)
    expired = await get_user_quota_status(user_id=user_id, now=at_expiry)
    assert expired.window_active is False
    assert expired.used_cost_usd == 0.0
    assert expired.turns_in_window == 0
    assert expired.total_tokens_in_window == 0
    assert expired.reset_at is None
    assert expired.exceeded is False

    # Starting a new turn after expiry refreshes the anchor to the new timestamp.
    await ensure_anchored_window_started(user_id=user_id, now=at_expiry)
    async with open_reply_session() as session:
        rows = (await session.execute(statement=select(UserQuotaWindowRow))).scalars().all()
    assert len(rows) == 1
    assert rows[0].window_started_at.replace(tzinfo=TAIWAN_TIMEZONE) == at_expiry


async def test_rolling_mode_reset_at_ties_and_cutoff_boundary(bot_config_isolated: Path) -> None:
    """Rolling mode excludes turns at exact cutoff and computes exact `reset_at` when exceeded."""
    _write_quota_toml(
        path=bot_config_isolated,
        body=(
            "[global.reply.quota]\n"
            "enabled = true\n"
            "window_hours = 10.0\n"
            'window_mode = "rolling"\n'
            "max_cost_usd = 10.0\n"
        ),
    )
    user_id = 2002
    now = datetime(2026, 12, 18, 20, 0, 0, tzinfo=TAIWAN_TIMEZONE)

    # Empty rolling window -> inactive, reset_at=None.
    empty = await get_user_quota_status(user_id=user_id, now=now)
    assert empty.window_active is False
    assert empty.reset_at is None
    assert empty.exceeded is False

    # Exact cutoff (`now - 10h`) is excluded (`created_at > cutoff`).
    await _insert_reply_turn(
        reply_id=10,
        author_id=user_id,
        cost_usd=9.0,
        created_at=now - timedelta(hours=10),
        tokens=(100, 50),
    )
    t1 = now - timedelta(hours=8)
    t2 = now - timedelta(hours=5)
    t3 = now - timedelta(hours=2)
    await _insert_reply_turn(
        reply_id=11, author_id=user_id, cost_usd=1.0, created_at=t1, tokens=(200, 40)
    )
    await _insert_research_row(
        thread_id=12, owner_id=user_id, cost_usd=5.0, created_at=t2, tokens=(300, 60)
    )
    # Below limit: reset_at is oldest turn + window_hours.
    under = await get_user_quota_status(user_id=user_id, now=now)
    assert under.window_active is True
    assert under.used_cost_usd == pytest.approx(6.0)
    assert under.turns_in_window == 2
    assert under.input_tokens_in_window == 500
    assert under.output_tokens_in_window == 100
    assert under.total_tokens_in_window == 600
    assert under.reset_at == t1 + timedelta(hours=10)
    assert under.exceeded is False

    # Add t3 = 6.0 -> total 12.0 >= 10.0. Dropping t1 leaves 11.0 (still >= 10.0);
    # dropping t1 and t2 leaves 6.0 (< 10.0), so reset_at == t2 + 10h.
    await _insert_reply_turn(
        reply_id=13, author_id=user_id, cost_usd=6.0, created_at=t3, tokens=(400, 80)
    )
    over = await get_user_quota_status(user_id=user_id, now=now)
    assert over.used_cost_usd == pytest.approx(12.0)
    assert over.turns_in_window == 3
    assert over.total_tokens_in_window == 1080
    assert over.exceeded is True
    assert over.reset_at == t2 + timedelta(hours=10)
    assert over.remaining_seconds == 5 * 3600

    # Equal-timestamp turns drop together at `t_k + window_hours`.
    tied_user = 2003
    tie_ts = now - timedelta(hours=6)
    later_ts = now - timedelta(hours=1)
    await _insert_reply_turn(reply_id=20, author_id=tied_user, cost_usd=0.6, created_at=tie_ts)
    await _insert_reply_turn(reply_id=21, author_id=tied_user, cost_usd=0.6, created_at=tie_ts)
    await _insert_reply_turn(reply_id=22, author_id=tied_user, cost_usd=9.5, created_at=later_ts)
    tied = await get_user_quota_status(user_id=tied_user, now=now)
    assert tied.exceeded is True
    assert tied.reset_at == tie_ts + timedelta(hours=10)


async def test_timezone_consistency_between_utc_and_taipei_inputs(
    bot_config_isolated: Path,
) -> None:
    """UTC-aware, Taipei-aware, and naive-Taipei timestamps produce identical quota calculations."""
    _write_quota_toml(
        path=bot_config_isolated,
        body=(
            "[global.reply.quota]\n"
            "enabled = true\n"
            "window_hours = 4.0\n"
            'window_mode = "anchored"\n'
            "max_cost_usd = 2.0\n"
        ),
    )
    user_id = 3003
    taipei_start = datetime(2026, 12, 18, 10, 0, 0, tzinfo=TAIWAN_TIMEZONE)
    utc_start = datetime(2026, 12, 18, 2, 0, 0, tzinfo=UTC)
    assert taipei_start == utc_start

    await ensure_anchored_window_started(user_id=user_id, now=utc_start)
    await _insert_reply_turn(
        reply_id=30,
        author_id=user_id,
        cost_usd=2.5,
        created_at=datetime(2026, 12, 18, 10, 30, 0, tzinfo=TAIWAN_TIMEZONE),
    )

    utc_now = datetime(2026, 12, 18, 3, 0, 0, tzinfo=UTC)  # 11:00 Asia/Taipei
    taipei_now = datetime(2026, 12, 18, 11, 0, 0, tzinfo=TAIWAN_TIMEZONE)
    naive_taipei_now = datetime(2026, 12, 18, 11, 0, 0)

    from_utc = await get_user_quota_status(user_id=user_id, now=utc_now)
    from_taipei = await get_user_quota_status(user_id=user_id, now=taipei_now)
    from_naive = await get_user_quota_status(user_id=user_id, now=naive_taipei_now)

    assert from_utc == from_taipei == from_naive
    assert from_utc.exceeded is True
    assert from_utc.remaining_seconds == 3 * 3600


async def test_owner_user_has_no_hardcoded_bypass_and_honors_user_overrides(
    bot_config_isolated: Path,
) -> None:
    """Bot owner ID is governed purely by config overrides (can opt in to self-test or opt out)."""
    owner_id = 1010833712956592200
    now = datetime(2026, 12, 18, 12, 0, 0, tzinfo=TAIWAN_TIMEZONE)
    await _insert_reply_turn(
        reply_id=40, author_id=owner_id, cost_usd=15.0, created_at=now - timedelta(hours=1)
    )

    _write_quota_toml(
        path=bot_config_isolated,
        body=(
            "[global.reply.quota]\n"
            "enabled = false\n"
            'window_mode = "rolling"\n'
            f"[global.reply.quota.users.{owner_id}]\n"
            "enabled = true\n"
            "max_cost_usd = 10.0\n"
        ),
    )
    denial = await check_ai_quota_denial(user_id=owner_id, now=now)
    assert denial is not None
    assert denial.kind == "quota"

    _write_quota_toml(
        path=bot_config_isolated,
        body=(
            "[global.reply.quota]\n"
            "enabled = true\n"
            'window_mode = "rolling"\n'
            f"[global.reply.quota.users.{owner_id}]\n"
            "enabled = false\n"
        ),
    )
    assert await check_ai_quota_denial(user_id=owner_id, now=now) is None


async def test_uninitialized_reply_db_degrades_gracefully(
    tmp_path: Path, bot_config_isolated: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Missing tables in `reply.db` degrade to allowed rather than crashing."""
    _write_quota_toml(
        path=bot_config_isolated,
        body="[global.reply.quota]\nenabled = true\nwindow_mode = 'anchored'\n",
    )
    empty_engine = create_async_engine(
        url=f"sqlite+aiosqlite:///{tmp_path / 'empty.db'}", poolclass=NullPool
    )
    monkeypatch.setattr("discordbot.utils.sqlite_config.reply_db_engine", empty_engine)

    try:
        await ensure_anchored_window_started(user_id=4004)
        status = await get_user_quota_status(user_id=4004)
        assert status.window_active is False
        assert status.exceeded is False
        assert await check_ai_quota_denial(user_id=4004) is None

        # Opting out of fail-open degradation surfaces `OperationalError` in both window modes.
        with pytest.raises(OperationalError):
            await get_user_quota_status(user_id=4004, degrade_on_error=False)

        _write_quota_toml(
            path=bot_config_isolated,
            body="[global.reply.quota]\nenabled = true\nwindow_mode = 'rolling'\n",
        )
        rolling_status = await get_user_quota_status(user_id=4004)
        assert rolling_status.window_active is False
        with pytest.raises(OperationalError):
            await get_user_quota_status(user_id=4004, degrade_on_error=False)
    finally:
        await empty_engine.dispose()


def test_render_quota_notice_and_warning_footer_never_expose_usd() -> None:
    """Notices and footers render safely without exposing USD amounts and match `USAGE_FOOTER_RE`."""
    reset_at = datetime(2026, 12, 18, 22, 0, 0, tzinfo=TAIWAN_TIMEZONE)
    exceeded_status = QuotaStatus(
        user_id=5005,
        enabled=True,
        window_mode="anchored",
        window_hours=20.0,
        max_cost_usd=12.34,
        warning_threshold=0.8,
        usage_footer_note="",
        notice="額度用完了 ({used_pct})\n-# 還剩 {remaining}\n-# 重置 {reset_at}\n-# 保留 {unknown}",
        window_active=True,
        window_started_at=reset_at - timedelta(hours=20),
        turns_in_window=4,
        used_cost_usd=13.57,
        remaining_cost_usd=0.0,
        used_ratio=13.57 / 12.34,
        reset_at=reset_at,
        remaining_seconds=5400,
        exceeded=True,
    )
    rendered = render_quota_notice(template=exceeded_status.notice, status=exceeded_status)
    assert "110%" in rendered
    assert "1 小時 30 分" in rendered
    assert f"<t:{int(reset_at.timestamp())}:R>" in rendered
    assert "{unknown}" in rendered
    assert "12.34" not in rendered
    assert "13.57" not in rendered
    assert "$" not in rendered

    # Missing reset_at drops lines holding `{remaining}` or `{reset_at}`.
    no_reset = exceeded_status.model_copy(update={"reset_at": None, "remaining_seconds": None})
    rendered_no_reset = render_quota_notice(template=no_reset.notice, status=no_reset)
    assert "還剩" not in rendered_no_reset
    assert "重置" not in rendered_no_reset
    assert "額度用完了 (110%)" in rendered_no_reset

    # Warning footer cases: below threshold, 80-99%, >= 100%, disabled / threshold 0.0.
    below = exceeded_status.model_copy(
        update={"used_cost_usd": 9.0, "used_ratio": 0.79, "exceeded": False}
    )
    assert format_quota_warning_footer(status=below) is None

    near = exceeded_status.model_copy(
        update={"used_cost_usd": 10.5, "used_ratio": 0.856, "exceeded": False}
    )
    near_footer = format_quota_warning_footer(status=near)
    assert near_footer == "-# 本輪 AI 額度已用 86% (可用 /usage 查看重置時間)"
    assert "$" not in near_footer

    near_99 = exceeded_status.model_copy(update={"used_ratio": 0.999, "exceeded": False})
    assert (
        format_quota_warning_footer(status=near_99)
        == "-# 本輪 AI 額度已用 99% (可用 /usage 查看重置時間)"
    )

    full_footer = format_quota_warning_footer(status=exceeded_status)
    assert full_footer == "-# 本輪 AI 額度已用滿 (距離重置還剩 1 小時 30 分, 可用 /usage 查看)"
    assert "12.34" not in full_footer
    assert "13.57" not in full_footer

    assert (
        format_quota_warning_footer(status=near.model_copy(update={"warning_threshold": 0.0}))
        is None
    )
    assert format_quota_warning_footer(status=near.model_copy(update={"enabled": False})) is None

    # Appended after a standard Discord usage footer, `USAGE_FOOTER_RE` strips it cleanly.
    sample_reply = f"Hello world\n\n-# gemini-4-neon · ⬆ 100 ⬇ 20\n{near_footer}"
    assert USAGE_FOOTER_RE.sub("", sample_reply) == "Hello world"

    # Anti-flood public quota notice throttle is independent per (channel, user).
    assert allow_public_quota_notice(channel_id=10, user_id=5005, now=100.0) is True
    assert allow_public_quota_notice(channel_id=10, user_id=5005, now=200.0) is False
    assert allow_public_quota_notice(channel_id=11, user_id=5005, now=200.0) is True
    assert allow_public_quota_notice(channel_id=10, user_id=5005, now=401.0) is True
