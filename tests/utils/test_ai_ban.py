"""Tests for operator AI ban lookup and per-(channel, user) public-notice anti-flood cooldown."""

from types import SimpleNamespace
from typing import TYPE_CHECKING, cast
from pathlib import Path
from datetime import UTC, datetime, timedelta

import pytest

from discordbot.typings.llm import LLMConfig
from discordbot.utils.ai_ban import (
    BAN_PUBLIC_NOTICE_COOLDOWN_SECONDS,
    BanNoticeCooldown,
    ban_notice_for_user,
    get_active_cooldown,
    record_user_cooldown,
    check_ai_access_denial,
    interaction_channel_id,
    render_cooldown_notice,
    format_remaining_cooldown,
)
from discordbot.typings.config import clear_bot_config_cache
from discordbot.utils.timezone import TAIWAN_TIMEZONE

if TYPE_CHECKING:
    from nextcord import Interaction
    from nextcord.ext import commands


def test_ban_notice_cooldown_throttles_per_channel_and_user_for_five_minutes() -> None:
    """Cooldown allows first notice, blocks within 300s, isolates pairs, and expires cleanly."""
    assert BAN_PUBLIC_NOTICE_COOLDOWN_SECONDS == 300.0
    cooldown = BanNoticeCooldown(cooldown_seconds=300.0, max_entries=2)

    assert cooldown.allow_public_notice(channel_id=10, user_id=1, now=100.0) is True
    assert cooldown.allow_public_notice(channel_id=10, user_id=1, now=100.1) is False
    assert cooldown.allow_public_notice(channel_id=10, user_id=1, now=399.9) is False
    # Different channel and different user each get their own window.
    assert cooldown.allow_public_notice(channel_id=20, user_id=1, now=150.0) is True
    # Third distinct key evicts the oldest `(10, 1)` entry under `max_entries=2`.
    assert cooldown.allow_public_notice(channel_id=10, user_id=2, now=160.0) is True
    assert cooldown.allow_public_notice(channel_id=10, user_id=1, now=170.0) is True

    # At exact boundary `now == previous + cooldown_seconds`, a new public notice is allowed.
    assert cooldown.allow_public_notice(channel_id=10, user_id=1, now=470.0) is True
    cooldown.clear()
    assert cooldown.allow_public_notice(channel_id=10, user_id=1, now=470.5) is True


def test_ban_notice_for_user_reads_explicit_config_or_live_bot_config(
    bot_config_isolated: Path,
) -> None:
    """`ban_notice_for_user` reads explicit `LLMConfig`, or falls back to `load_bot_config()`."""
    explicit = LLMConfig.model_construct(
        banned_user_ids=frozenset({42}), banned_user_notice="nope"
    )
    assert ban_notice_for_user(user_id=42, config=explicit) == "nope"
    assert ban_notice_for_user(user_id=99, config=explicit) is None

    bot_config_isolated.write_text(
        data='[global.reply]\nbanned_user_ids = [777]\nbanned_user_notice = "blocked"\n',
        encoding="utf-8",
    )
    clear_bot_config_cache()
    assert ban_notice_for_user(user_id=777) == "blocked"
    assert ban_notice_for_user(user_id=888) is None


def test_interaction_channel_id_prefers_channel_id_then_channel_then_zero() -> None:
    """Extracts channel ID safely even when `channel_id` or `channel` is missing."""
    with_id = cast(
        "Interaction[commands.Bot]",
        SimpleNamespace(channel_id=111, channel=SimpleNamespace(id=222)),
    )
    with_channel_only = cast(
        "Interaction[commands.Bot]",
        SimpleNamespace(channel_id=None, channel=SimpleNamespace(id=222)),
    )
    with_neither = cast(
        "Interaction[commands.Bot]", SimpleNamespace(channel_id=None, channel=None)
    )

    assert interaction_channel_id(interaction=with_id) == 111
    assert interaction_channel_id(interaction=with_channel_only) == 222
    assert interaction_channel_id(interaction=with_neither) == 0


@pytest.mark.parametrize(
    ("seconds", "expected"),
    [
        (0.1, "1 秒"),
        (1, "1 秒"),
        (45, "45 秒"),
        (59.2, "1 分"),
        (60, "1 分"),
        (61, "1 分 1 秒"),
        (599, "9 分 59 秒"),
        (600, "10 分"),
        (3599, "59 分 59 秒"),
        (3600, "1 小時"),
        (3660, "1 小時 1 分"),
        (5400, "1 小時 30 分"),
    ],
)
def test_format_remaining_cooldown_and_safe_notice_rendering(
    seconds: float, expected: str
) -> None:
    """Duration formatting covers seconds/minutes/hours, and custom braces never raise `KeyError`."""
    assert format_remaining_cooldown(seconds=seconds) == expected
    rendered = render_cooldown_notice(
        template="冷靜 {not_a_key} 一下\n-# 還剩 {remaining}", remaining_seconds=seconds
    )
    assert rendered == f"冷靜 {{not_a_key}} 一下\n-# 還剩 {expected}"


async def test_user_cooldown_sqlite_round_trip_handles_utc_taipei_and_naive_datetimes() -> None:
    """`record_user_cooldown` / `get_active_cooldown` round-trip safely across SQLite naive dates."""
    created_taipei = datetime(2026, 12, 1, 18, 0, 0, tzinfo=TAIWAN_TIMEZONE)
    expires_taipei = created_taipei + timedelta(seconds=600)
    row_id = await record_user_cooldown(
        target_user_id=501,
        triggered_by_user_id=501,
        guild_id=10,
        channel_id=20,
        source_message_id=30,
        reply_message_id=40,
        model="gemini-4-neon",
        reason="repeated spam",
        expires_at=expires_taipei,
        created_at=created_taipei,
    )
    assert row_id >= 1

    # Querying with UTC-aware, Taipei-aware, and naive UTC timestamps all yield exact remaining time.
    check_utc = datetime(2026, 12, 1, 10, 5, 0, tzinfo=UTC)
    active_utc = await get_active_cooldown(user_id=501, now=check_utc)
    assert active_utc is not None
    assert active_utc.id == row_id
    assert active_utc.expires_at == datetime(2026, 12, 1, 10, 10, 0, tzinfo=UTC)
    assert active_utc.created_at == datetime(2026, 12, 1, 10, 0, 0, tzinfo=UTC)
    assert active_utc.remaining_seconds == 300
    assert active_utc.reason == "repeated spam"

    active_taipei = await get_active_cooldown(
        user_id=501, now=datetime(2026, 12, 1, 18, 5, 0, tzinfo=TAIWAN_TIMEZONE)
    )
    assert active_taipei is not None
    assert active_taipei.remaining_seconds == 300

    active_naive = await get_active_cooldown(user_id=501, now=datetime(2026, 12, 1, 10, 9, 15))
    assert active_naive is not None
    assert active_naive.remaining_seconds == 45

    # Exact expiry timestamp and later timestamps are no longer active.
    assert await get_active_cooldown(user_id=501, now=expires_taipei) is None
    assert (
        await get_active_cooldown(user_id=501, now=expires_taipei + timedelta(seconds=1)) is None
    )


async def test_check_ai_access_denial_prefers_permanent_ban_and_respects_cooldown_switch(
    bot_config_isolated: Path,
) -> None:
    """Permanent ban takes precedence over cooldown; `cooldown_enabled=False` skips cooldown checks."""
    now = datetime(2026, 12, 1, 12, 0, 0, tzinfo=UTC)
    await record_user_cooldown(
        target_user_id=601,
        triggered_by_user_id=601,
        guild_id=1,
        channel_id=2,
        source_message_id=3,
        reply_message_id=4,
        model="gemini-4-neon",
        reason="trolling",
        expires_at=now + timedelta(seconds=125),
        created_at=now,
    )

    # Permanent ban wins even when an active cooldown exists.
    banned_cfg = LLMConfig.model_construct(
        banned_user_ids=frozenset({601}),
        banned_user_notice="perm ban",
        cooldown_enabled=True,
        cooldown_notice="cooldown {remaining}",
    )
    denial = await check_ai_access_denial(user_id=601, config=banned_cfg, now=now)
    assert denial is not None
    assert denial.kind == "ban"
    assert denial.notice == "perm ban"

    # Active cooldown returns rendered notice with `{remaining}` substituted.
    cd_cfg = LLMConfig.model_construct(
        banned_user_ids=frozenset(),
        cooldown_enabled=True,
        cooldown_notice="冷靜\n-# 還剩 {remaining}",
    )
    cd_denial = await check_ai_access_denial(user_id=601, config=cd_cfg, now=now)
    assert cd_denial is not None
    assert cd_denial.kind == "cooldown"
    assert cd_denial.notice == "冷靜\n-# 還剩 2 分 5 秒"
    assert cd_denial.remaining_seconds == 125

    # Kill-switch disables cooldown enforcement.
    off_cfg = LLMConfig.model_construct(banned_user_ids=frozenset(), cooldown_enabled=False)
    assert await check_ai_access_denial(user_id=601, config=off_cfg, now=now) is None

    # Live config fallback when `config=None`.
    bot_config_isolated.write_text(  # noqa: ASYNC240 -- tmp_path test fixture
        data='[global.reply]\ncooldown_enabled = true\ncooldown_notice = "live {remaining}"\n',
        encoding="utf-8",
    )
    clear_bot_config_cache()
    live_denial = await check_ai_access_denial(user_id=601, config=None, now=now)
    assert live_denial is not None
    assert live_denial.notice == "live 2 分 5 秒"
