"""Tests for operator AI ban lookup and per-(channel, user) public-notice anti-flood cooldown."""

from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, Unpack, cast
from pathlib import Path
from datetime import UTC, datetime, timedelta

import pytest
from sqlalchemy import select

from discordbot.typings.llm import LLMConfig
from discordbot.utils.ai_ban import (
    ACCESS_DENIAL_CONTENT_MAX_CHARS,
    BAN_PUBLIC_NOTICE_COOLDOWN_SECONDS,
    AccessDenialRow,
    BanNoticeCooldown,
    ban_notice_for_user,
    get_active_cooldown,
    record_access_denial,
    record_user_cooldown,
    check_ai_access_denial,
    interaction_channel_id,
    render_cooldown_notice,
    format_remaining_cooldown,
    reject_restricted_slash_interaction,
)
from discordbot.typings.config import clear_bot_config_cache
from discordbot.utils.timezone import TAIWAN_TIMEZONE
from discordbot.utils.sqlite_config import open_reply_session

from tests.helpers.casting import as_interaction
from tests.helpers.discord_mocks import FakeUser, DiscordPayload, FakeInteraction
from tests.helpers.logfire_capture import capture_logs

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


async def test_record_access_denial_persists_ban_cooldown_and_clips_content() -> None:
    """`record_access_denial` persists both ban and cooldown rows and clips content to 2000 chars."""
    long_prompt = "a" * (ACCESS_DENIAL_CONTENT_MAX_CHARS + 500)
    ban_id = await record_access_denial(
        restriction="ban",
        surface="gateway",
        user_id=801,
        user_name="alice",
        user_display_name="Alice",
        guild_id=10,
        channel_id=20,
        source_message_id=30,
        content=long_prompt,
        notice_sent="public",
        remaining_seconds=None,
    )
    cooldown_id = await record_access_denial(
        restriction="cooldown",
        surface="memory_regenerate",
        user_id=802,
        user_name="bob",
        user_display_name="Bob",
        guild_id=None,
        channel_id=21,
        source_message_id=31,
        content=None,
        notice_sent="ephemeral",
        remaining_seconds=120,
    )
    assert ban_id is not None
    assert cooldown_id is not None

    async with open_reply_session() as session:
        rows = list(
            (await session.execute(select(AccessDenialRow).order_by(AccessDenialRow.id))).scalars()
        )
    assert len(rows) == 2

    ban_row, cd_row = rows
    assert ban_row.id == ban_id
    assert ban_row.restriction == "ban"
    assert ban_row.surface == "gateway"
    assert ban_row.user_id == 801
    assert ban_row.user_name == "alice"
    assert ban_row.user_display_name == "Alice"
    assert ban_row.guild_id == 10
    assert ban_row.channel_id == 20
    assert ban_row.source_message_id == 30
    assert ban_row.content == "a" * ACCESS_DENIAL_CONTENT_MAX_CHARS
    assert ban_row.notice_sent == "public"
    assert ban_row.remaining_seconds is None
    assert ban_row.created_at is not None

    assert cd_row.id == cooldown_id
    assert cd_row.restriction == "cooldown"
    assert cd_row.surface == "memory_regenerate"
    assert cd_row.user_id == 802
    assert cd_row.guild_id is None
    assert cd_row.source_message_id == 31
    assert cd_row.content is None
    assert cd_row.notice_sent == "ephemeral"
    assert cd_row.remaining_seconds == 120


async def test_record_access_denial_swallows_sqlite_error_and_warns(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """SQLite failures during denial auditing warn and return None without raising."""
    warnings = capture_logs(monkeypatch=monkeypatch, level="warn")

    def _boom() -> object:
        raise RuntimeError("sqlite busy")

    monkeypatch.setattr("discordbot.utils.ai_ban.open_reply_session", _boom)

    result = await record_access_denial(
        restriction="ban",
        surface="ask",
        user_id=803,
        channel_id=22,
        notice_sent="public",
        content="hello",
    )
    assert result is None
    assert len(warnings) == 1
    msg, fields = warnings[0]
    assert msg == "failed to record access denial"
    assert fields["error_type"] == "RuntimeError"
    assert isinstance(fields["_exc_info"], RuntimeError)


async def test_reject_restricted_slash_interaction_acks_before_recording_and_survives_db_failure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Slash rejection always sends the interaction ack before writing `access_denial`."""
    now = 9000.0
    monkeypatch.setattr("discordbot.utils.ai_ban.monotonic", lambda: now)
    events: list[str] = []
    recorded_calls: list[dict[str, object]] = []

    original_record = record_access_denial

    async def _recording_spy(**kwargs: Any) -> int | None:  # noqa: ANN401 -- test spy forwarding kwargs
        events.append("record")
        recorded_calls.append(kwargs)
        return await original_record(**kwargs)

    monkeypatch.setattr("discordbot.utils.ai_ban.record_access_denial", _recording_spy)

    cfg = LLMConfig.model_construct(banned_user_ids=frozenset({901}), banned_user_notice="nope")
    first = FakeInteraction(
        user=FakeUser(user_id=901, name="alice", display_name="Alice"),
        channel_id=50,
        guild_id=60,
        interaction_id=77701,
    )
    original_send = first.response.send_message

    async def _ack_spy(**kwargs: Unpack[DiscordPayload]) -> None:
        events.append("ack")
        await original_send(**kwargs)

    monkeypatch.setattr(first.response, "send_message", _ack_spy)

    blocked = await reject_restricted_slash_interaction(
        interaction=as_interaction(fake=first),
        config=cfg,
        log_event="test blocked",
        surface="ask",
        content="secret prompt",
    )
    assert blocked is True
    # order-contract: Discord interaction ack must precede SQLite audit write.
    assert events == ["ack", "record"]
    assert recorded_calls[0]["notice_sent"] == "public"
    assert recorded_calls[0]["source_message_id"] == 77701
    assert recorded_calls[0]["content"] == "secret prompt"

    # Inside the 5-min window: ephemeral notice, still ack-before-record, and DB failure never breaks refusal.
    now = 9050.0
    second = FakeInteraction(
        user=FakeUser(user_id=901, name="alice", display_name="Alice"),
        channel_id=50,
        guild_id=60,
        interaction_id=77702,
    )
    monkeypatch.setattr("discordbot.utils.ai_ban.record_access_denial", original_record)
    monkeypatch.setattr(
        "discordbot.utils.ai_ban.open_reply_session",
        lambda: (_ for _ in ()).throw(RuntimeError("disk full")),
    )
    warnings = capture_logs(monkeypatch=monkeypatch, level="warn")

    blocked_again = await reject_restricted_slash_interaction(
        interaction=as_interaction(fake=second),
        config=cfg,
        log_event="test blocked",
        surface="ask",
        content="second prompt",
    )
    assert blocked_again is True
    assert second.response.sent[0]["content"] == "nope"
    assert second.response.sent[0]["ephemeral"] is True
    assert len(warnings) == 1
