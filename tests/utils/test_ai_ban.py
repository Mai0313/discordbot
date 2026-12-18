"""Tests for unified `user_restriction` persistence, notices, button-spam tracking, and access-denial auditing."""

from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, Unpack, cast
from pathlib import Path
from datetime import UTC, datetime, timedelta

import pytest
from sqlalchemy import select
from sqlalchemy.exc import OperationalError

from discordbot.typings.llm import LLMConfig
from discordbot.utils.ai_ban import (
    BUTTON_SPAM_MAX_PRESSES,
    BUTTON_SPAM_WINDOW_SECONDS,
    ACCESS_DENIAL_CONTENT_MAX_CHARS,
    BAN_PUBLIC_NOTICE_COOLDOWN_SECONDS,
    AccessDenialRow,
    RestrictionKind,
    BanNoticeCooldown,
    ButtonSpamTracker,
    RestrictionSource,
    UserRestrictionRow,
    is_bot_owner,
    check_bot_ban_denial,
    extract_command_path,
    record_access_denial,
    check_ai_access_denial,
    get_active_restriction,
    interaction_channel_id,
    list_user_restrictions,
    record_user_restriction,
    revoke_user_restrictions,
    count_recent_ai_cooldowns,
    format_remaining_cooldown,
    reject_banned_interaction,
    render_restriction_notice,
    resolve_ai_cooldown_seconds,
    persist_button_spam_cooldown,
    resolve_application_owner_id,
    load_active_restrictions_for_users,
    reject_restricted_slash_interaction,
)
from discordbot.typings.config import CooldownConfig, clear_bot_config_cache
from discordbot.utils.timezone import TAIWAN_TIMEZONE
from discordbot.utils.reply_users import load_reply_users
from discordbot.utils.sqlite_config import open_reply_session

from tests.helpers.casting import as_bot, as_interaction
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


def test_button_spam_tracker_allows_six_triggers_on_seventh_and_slides_window() -> None:
    """6 presses in 60s are allowed, the 7th triggers and clears, and expired timestamps slide out."""
    assert BUTTON_SPAM_WINDOW_SECONDS == 60.0
    assert BUTTON_SPAM_MAX_PRESSES == 6
    tracker = ButtonSpamTracker(window_seconds=60.0, max_presses=6, max_entries=2)

    for i in range(6):
        assert tracker.record_press(user_id=1, now=100.0 + i) is False
    # Other user has independent window.
    assert tracker.record_press(user_id=2, now=105.0) is False
    # 7th press within 60s triggers cooldown and clears user 1's deque.
    assert tracker.record_press(user_id=1, now=110.0) is True
    # After clearing, a fresh burst starts from 1 again.
    assert tracker.record_press(user_id=1, now=111.0) is False

    # Sliding window drops presses >= 60s old so steady spacing never triggers.
    tracker.clear()
    for i in range(6):
        assert tracker.record_press(user_id=3, now=200.0 + i) is False
    assert tracker.record_press(user_id=3, now=260.0) is False
    assert tracker.record_press(user_id=3, now=260.5) is True


async def test_is_bot_owner_checks_owner_id_owner_ids_is_owner_and_fails_safe(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`is_bot_owner` handles direct IDs, async `is_owner`, and fails safe on lookup errors."""
    bot_by_id = as_bot(fake=SimpleNamespace(owner_id=10, owner_ids=None, is_owner=None))
    assert await is_bot_owner(bot=bot_by_id, user_id=10) is True
    assert await is_bot_owner(bot=bot_by_id, user_id=11) is False

    bot_by_ids = as_bot(fake=SimpleNamespace(owner_id=None, owner_ids={20, 21}, is_owner=None))
    assert await is_bot_owner(bot=bot_by_ids, user_id=21) is True
    assert await is_bot_owner(bot=bot_by_ids, user_id=22) is False

    async def _check(user: object) -> bool:
        return getattr(user, "id", None) == 30

    bot_async = as_bot(fake=SimpleNamespace(owner_id=None, owner_ids=None, is_owner=_check))
    assert await is_bot_owner(bot=bot_async, user_id=30) is True
    assert await is_bot_owner(bot=bot_async, user_id=31) is False

    async def _boom(user: object) -> bool:
        del user
        raise RuntimeError("discord unavailable")

    warnings = capture_logs(monkeypatch=monkeypatch, level="warn")
    bot_broken = as_bot(fake=SimpleNamespace(owner_id=None, owner_ids=None, is_owner=_boom))
    assert await is_bot_owner(bot=bot_broken, user_id=40) is True
    assert len(warnings) == 1


def test_resolve_application_owner_id_uses_team_owner_id_and_never_falls_back_to_synthetic_owner() -> (
    None
):
    """Team apps resolve only `team.owner_id`; non-team apps resolve `app.owner.id`."""
    team_app = SimpleNamespace(
        team=SimpleNamespace(
            owner_id=101, members=[SimpleNamespace(id=101), SimpleNamespace(id=202)]
        ),
        owner=SimpleNamespace(id=999),
    )
    assert resolve_application_owner_id(app_info=team_app) == 101

    team_without_owner_id = SimpleNamespace(
        team=SimpleNamespace(owner_id=None, members=[SimpleNamespace(id=202)]),
        owner=SimpleNamespace(id=999),
    )
    assert resolve_application_owner_id(app_info=team_without_owner_id) is None

    team_with_bool_owner = SimpleNamespace(team=SimpleNamespace(owner_id=True), owner=None)
    assert resolve_application_owner_id(app_info=team_with_bool_owner) is None

    solo_app = SimpleNamespace(team=None, owner=SimpleNamespace(id=303))
    assert resolve_application_owner_id(app_info=solo_app) == 303

    solo_missing_owner = SimpleNamespace(team=None, owner=None)
    assert resolve_application_owner_id(app_info=solo_missing_owner) is None

    solo_bool_owner = SimpleNamespace(team=None, owner=SimpleNamespace(id=True))
    assert resolve_application_owner_id(app_info=solo_bool_owner) is None


async def test_is_bot_owner_resolves_team_and_solo_apps_caches_owner_id_and_fails_safe(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`is_bot_owner` exempts only `team.owner_id`, caches `owner_id`, and fails safe on errors."""
    team_calls = 0

    async def _team_app_info() -> SimpleNamespace:
        nonlocal team_calls
        team_calls += 1
        return SimpleNamespace(
            team=SimpleNamespace(
                owner_id=101, members=[SimpleNamespace(id=101), SimpleNamespace(id=202)]
            ),
            owner=SimpleNamespace(id=999),
        )

    async def _forbid_is_owner(user: object) -> bool:
        del user
        raise AssertionError("is_owner should not run when application_info is available")

    team_stub = SimpleNamespace(
        owner_id=None, owner_ids=set(), application_info=_team_app_info, is_owner=_forbid_is_owner
    )
    team_bot = as_bot(fake=team_stub)

    assert await is_bot_owner(bot=team_bot, user_id=202) is False
    assert team_stub.owner_id == 101
    assert team_stub.owner_ids == set()
    assert team_calls == 1
    assert await is_bot_owner(bot=team_bot, user_id=101) is True
    assert await is_bot_owner(bot=team_bot, user_id=999) is False
    assert team_calls == 1

    solo_calls = 0

    async def _solo_app_info() -> SimpleNamespace:
        nonlocal solo_calls
        solo_calls += 1
        return SimpleNamespace(team=None, owner=SimpleNamespace(id=303))

    solo_stub = SimpleNamespace(owner_id=None, owner_ids=set(), application_info=_solo_app_info)
    solo_bot = as_bot(fake=solo_stub)

    assert await is_bot_owner(bot=solo_bot, user_id=303) is True
    assert await is_bot_owner(bot=solo_bot, user_id=304) is False
    assert solo_stub.owner_id == 303
    assert solo_stub.owner_ids == set()
    assert solo_calls == 1

    async def _forbid_app_info() -> SimpleNamespace:
        raise AssertionError("application_info should not run once owner metadata is set")

    cached_bot = as_bot(
        fake=SimpleNamespace(owner_id=505, owner_ids=set(), application_info=_forbid_app_info)
    )
    assert await is_bot_owner(bot=cached_bot, user_id=506) is False

    async def _broken_app_info() -> SimpleNamespace:
        raise RuntimeError("discord unavailable")

    warnings = capture_logs(monkeypatch=monkeypatch, level="warn")
    broken_bot = as_bot(
        fake=SimpleNamespace(owner_id=None, owner_ids=set(), application_info=_broken_app_info)
    )
    assert await is_bot_owner(bot=broken_bot, user_id=606) is True
    assert len(warnings) == 1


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
        (86399, "23 小時 59 分"),
        (86400, "1 天"),
        (90000, "1 天 1 小時"),
        (93600, "1 天 2 小時"),
        (172800, "2 天"),
    ],
)
def test_format_remaining_cooldown_and_safe_notice_rendering(
    seconds: float, expected: str
) -> None:
    """Duration formatting covers seconds/minutes/hours, and custom braces never raise `KeyError`."""
    assert format_remaining_cooldown(seconds=seconds) == expected
    rendered = render_restriction_notice(
        template="冷靜 {not_a_key} 一下\n\n-# 原因: {reason}\n-# 還剩 {remaining}",
        reason="  跳針洗頻  ",
        remaining_seconds=seconds,
    )
    assert rendered == f"冷靜 {{not_a_key}} 一下\n\n-# 原因: 跳針洗頻\n-# 還剩 {expected}"


def test_render_restriction_notice_omits_missing_placeholders_and_collapses_blank_lines() -> None:
    """Missing `{reason}` or `{remaining}` drops its line cleanly and never double-substitutes."""
    template = "好了啦下去\n\n\n-# 原因: {reason}\n-# 還剩 {remaining}\n\n"
    assert (
        render_restriction_notice(template=template, reason=None, remaining_seconds=None)
        == "好了啦下去"
    )
    assert (
        render_restriction_notice(template=template, reason="   ", remaining_seconds=90)
        == "好了啦下去\n\n-# 還剩 1 分 30 秒"
    )
    assert (
        render_restriction_notice(template=template, reason="惡意刷評", remaining_seconds=None)
        == "好了啦下去\n\n-# 原因: 惡意刷評"
    )
    # A literal `{remaining}` inside `reason` must not be expanded into a duration.
    assert (
        render_restriction_notice(
            template=template, reason="literal {remaining}", remaining_seconds=60
        )
        == "好了啦下去\n\n-# 原因: literal {remaining}\n-# 還剩 1 分"
    )


async def test_user_restriction_sqlite_round_trip_handles_utc_taipei_and_naive_datetimes() -> None:
    """`record_user_restriction` / `get_active_restriction` handle SQLite naive/UTC/Taipei dates."""
    created_taipei = datetime(2026, 12, 1, 18, 0, 0, tzinfo=TAIWAN_TIMEZONE)
    expires_taipei = created_taipei + timedelta(seconds=600)
    row_id = await record_user_restriction(
        target_user_id=501,
        kind="cooldown",
        source="ai",
        reason="跟風洗頻",
        triggered_by_user_id=501,
        guild_id=10,
        channel_id=20,
        source_message_id=30,
        reply_message_id=40,
        model="gemini-4-neon",
        expires_at=expires_taipei,
        created_at=created_taipei,
    )
    assert row_id >= 1

    check_utc = datetime(2026, 12, 1, 10, 5, 0, tzinfo=UTC)
    active_utc = await get_active_restriction(user_id=501, now=check_utc)
    assert active_utc is not None
    assert active_utc.id == row_id
    assert active_utc.kind == "cooldown"
    assert active_utc.source == "ai"
    assert active_utc.expires_at == datetime(2026, 12, 1, 10, 10, 0, tzinfo=UTC)
    assert active_utc.created_at == datetime(2026, 12, 1, 10, 0, 0, tzinfo=UTC)
    assert active_utc.remaining_seconds == 300
    assert active_utc.reason == "跟風洗頻"
    assert active_utc.status == "active"

    active_taipei = await get_active_restriction(
        user_id=501, now=datetime(2026, 12, 1, 18, 5, 0, tzinfo=TAIWAN_TIMEZONE)
    )
    assert active_taipei is not None
    assert active_taipei.remaining_seconds == 300

    active_naive = await get_active_restriction(user_id=501, now=datetime(2026, 12, 1, 10, 9, 15))
    assert active_naive is not None
    assert active_naive.remaining_seconds == 45

    assert await get_active_restriction(user_id=501, now=expires_taipei) is None
    assert (
        await get_active_restriction(user_id=501, now=expires_taipei + timedelta(seconds=1))
        is None
    )


async def test_restriction_priority_replace_revoke_list_and_active_ban_ids() -> None:
    """Priority is perm ban > temp ban > cooldown; replace/revoke keep full audit history."""
    now = datetime(2026, 12, 1, 12, 0, 0, tzinfo=UTC)

    # Cooldown alone.
    cd_id = await record_user_restriction(
        target_user_id=600,
        kind="cooldown",
        source="ai",
        reason="洗頻",
        expires_at=now + timedelta(hours=2),
        created_at=now,
    )
    active = await get_active_restriction(user_id=600, now=now)
    assert active is not None
    assert (active.id, active.kind) == (cd_id, "cooldown")
    assert (
        await load_active_restrictions_for_users(user_ids=[600], include_cooldown=False, now=now)
        == {}
    )

    # Shorter timed ban still outranks longer cooldown.
    temp_ban_id = await record_user_restriction(
        target_user_id=600,
        kind="ban",
        source="operator",
        reason="暫時封鎖",
        comment="internal memo",
        expires_at=now + timedelta(minutes=30),
        created_at=now + timedelta(seconds=1),
    )
    active = await get_active_restriction(user_id=600, now=now + timedelta(seconds=2))
    assert active is not None
    assert (active.id, active.kind, active.reason, active.comment) == (
        temp_ban_id,
        "ban",
        "暫時封鎖",
        "internal memo",
    )
    batch_after_temp_ban = await load_active_restrictions_for_users(
        user_ids=[600], include_cooldown=False, now=now + timedelta(seconds=2)
    )
    assert set(batch_after_temp_ban) == {600}
    assert batch_after_temp_ban[600].id == temp_ban_id

    # Permanent ban with `replace_active=True` revokes prior active ban and preserves history.
    perm_ban_id = await record_user_restriction(
        target_user_id=600,
        kind="ban",
        source="operator",
        reason="永久封鎖",
        comment="escalated",
        expires_at=None,
        created_at=now + timedelta(seconds=5),
        replace_active=True,
    )
    active = await get_active_restriction(user_id=600, now=now + timedelta(seconds=10))
    assert active is not None
    assert (active.id, active.kind, active.expires_at, active.remaining_seconds) == (
        perm_ban_id,
        "ban",
        None,
        None,
    )

    # Without `replace_active`, permanent ban still outranks a newer timed ban.
    await record_user_restriction(
        target_user_id=600,
        kind="ban",
        source="operator",
        reason="額外暫時封鎖",
        expires_at=now + timedelta(days=3),
        created_at=now + timedelta(seconds=12),
        replace_active=False,
    )
    active = await get_active_restriction(user_id=600, now=now + timedelta(seconds=15))
    assert active is not None
    assert active.id == perm_ban_id

    # Revoking only `ban` leaves the active `cooldown` intact and removes user from banned IDs.
    revoked_bans = await revoke_user_restrictions(
        user_id=600, kind="ban", now=now + timedelta(seconds=20)
    )
    assert revoked_bans == 2
    assert (
        await load_active_restrictions_for_users(
            user_ids=[600], include_cooldown=False, now=now + timedelta(seconds=25)
        )
        == {}
    )
    active_after_unban = await get_active_restriction(user_id=600, now=now + timedelta(seconds=25))
    assert active_after_unban is not None
    assert active_after_unban.id == cd_id

    # `list_user_restrictions` separates active vs full history cleanly.
    active_only = await list_user_restrictions(
        include_inactive=False, now=now + timedelta(seconds=25)
    )
    all_rows = await list_user_restrictions(include_inactive=True, now=now + timedelta(seconds=25))
    assert [row.id for row in active_only] == [cd_id]
    assert len(all_rows) == 4
    assert sum(1 for row in all_rows if row.status == "revoked") == 3

    # Revoking all remaining clears the cooldown too while keeping all 4 DB rows intact.
    assert await revoke_user_restrictions(user_id=600, now=now + timedelta(seconds=30)) == 1
    assert await get_active_restriction(user_id=600, now=now + timedelta(seconds=31)) is None
    async with open_reply_session() as session:
        stored = list((await session.execute(select(UserRestrictionRow))).scalars())
    assert len(stored) == 4


async def test_load_active_restrictions_for_users_priority_filtering_and_empty(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Batch lookup returns `{}` without DB access on empty input and deduplicates by priority."""

    def _forbid_db() -> object:
        raise AssertionError("open_reply_session should not be called for empty user_ids")

    with monkeypatch.context() as scoped:
        scoped.setattr("discordbot.utils.ai_ban.open_reply_session", _forbid_db)
        assert await load_active_restrictions_for_users(user_ids=[]) == {}

    now = datetime(2026, 12, 1, 12, 0, 0, tzinfo=UTC)

    # User 701: permanent ban + timed ban + cooldown -> permanent ban wins.
    await record_user_restriction(
        target_user_id=701,
        kind="cooldown",
        source="ai",
        reason="cd",
        expires_at=now + timedelta(hours=3),
        created_at=now,
    )
    await record_user_restriction(
        target_user_id=701,
        kind="ban",
        source="operator",
        reason="temp",
        expires_at=now + timedelta(hours=2),
        created_at=now,
    )
    u701_perm_id = await record_user_restriction(
        target_user_id=701,
        kind="ban",
        source="operator",
        reason="perm",
        expires_at=None,
        created_at=now,
    )

    # User 702: two timed bans + longer cooldown -> latest timed ban wins (still `"ban"`).
    await record_user_restriction(
        target_user_id=702,
        kind="cooldown",
        source="ai",
        reason="long cd",
        expires_at=now + timedelta(hours=5),
        created_at=now,
    )
    await record_user_restriction(
        target_user_id=702,
        kind="ban",
        source="operator",
        reason="short temp ban",
        expires_at=now + timedelta(minutes=20),
        created_at=now,
    )
    u702_later_ban_id = await record_user_restriction(
        target_user_id=702,
        kind="ban",
        source="operator",
        reason="later temp ban",
        expires_at=now + timedelta(hours=1),
        created_at=now,
    )

    # User 703: two cooldowns -> latest cooldown wins; omitted when `include_cooldown=False`.
    await record_user_restriction(
        target_user_id=703,
        kind="cooldown",
        source="ai",
        reason="earlier cd",
        expires_at=now + timedelta(minutes=5),
        created_at=now,
    )
    u703_later_cd_id = await record_user_restriction(
        target_user_id=703,
        kind="cooldown",
        source="button_spam",
        reason="later cd",
        expires_at=now + timedelta(minutes=15),
        created_at=now,
    )

    # User 704: expired ban + revoked ban -> excluded.
    await record_user_restriction(
        target_user_id=704,
        kind="ban",
        source="operator",
        reason="expired",
        expires_at=now - timedelta(seconds=1),
        created_at=now - timedelta(hours=1),
    )
    await record_user_restriction(
        target_user_id=704,
        kind="ban",
        source="operator",
        reason="revoked",
        expires_at=None,
        created_at=now - timedelta(minutes=10),
    )
    await revoke_user_restrictions(user_id=704, now=now - timedelta(seconds=5))

    # User 705: active ban not requested in `user_ids` -> excluded.
    await record_user_restriction(
        target_user_id=705, kind="ban", source="operator", reason="unrequested", expires_at=None
    )

    all_active = await load_active_restrictions_for_users(
        user_ids=[701, 702, 703, 704, 701], include_cooldown=True, now=now
    )
    assert set(all_active) == {701, 702, 703}
    assert (all_active[701].id, all_active[701].kind) == (u701_perm_id, "ban")
    assert (all_active[702].id, all_active[702].kind) == (u702_later_ban_id, "ban")
    assert (all_active[703].id, all_active[703].kind) == (u703_later_cd_id, "cooldown")

    # Naive UTC and Taipei timezone inputs evaluate identically.
    taipei_active = await load_active_restrictions_for_users(
        user_ids=[701, 702, 703, 704],
        include_cooldown=True,
        now=now.astimezone(tz=TAIWAN_TIMEZONE),
    )
    naive_active = await load_active_restrictions_for_users(
        user_ids=[701, 702, 703, 704], include_cooldown=True, now=now.replace(tzinfo=None)
    )
    assert {uid: r.id for uid, r in taipei_active.items()} == {
        701: u701_perm_id,
        702: u702_later_ban_id,
        703: u703_later_cd_id,
    }
    assert {uid: r.id for uid, r in naive_active.items()} == {
        701: u701_perm_id,
        702: u702_later_ban_id,
        703: u703_later_cd_id,
    }

    # `include_cooldown=False` keeps active bans (including 702 who also has a cooldown) and drops 703.
    bans_only = await load_active_restrictions_for_users(
        user_ids=[701, 702, 703, 704], include_cooldown=False, now=now
    )
    assert {uid: (r.id, r.kind) for uid, r in bans_only.items()} == {
        701: (u701_perm_id, "ban"),
        702: (u702_later_ban_id, "ban"),
    }


async def test_check_ai_access_denial_renders_perm_temp_and_cooldown_notices_without_comment(
    bot_config_isolated: Path,
) -> None:
    """`check_ai_access_denial` selects the right template, includes reason, and never leaks comment."""
    now = datetime(2026, 12, 1, 12, 0, 0, tzinfo=UTC)
    cfg = LLMConfig.model_construct(
        cooldown=CooldownConfig(
            enabled=True, notice="冷靜\n\n-# 原因: {reason}\n-# 還剩 {remaining}"
        ),
        banned_user_notice="永久封鎖\n\n-# 原因: {reason}",
        temp_banned_user_notice="暫時封鎖\n\n-# 原因: {reason}\n-# 還剩 {remaining}",
    )

    # Cooldown with reason.
    await record_user_restriction(
        target_user_id=601,
        kind="cooldown",
        source="ai",
        reason="跳針洗頻",
        comment="SECRET_MEMO_1",
        expires_at=now + timedelta(seconds=125),
        created_at=now,
    )
    cd_denial = await check_ai_access_denial(user_id=601, config=cfg, now=now)
    assert cd_denial is not None
    assert cd_denial.kind == "cooldown"
    assert cd_denial.notice == "冷靜\n\n-# 原因: 跳針洗頻\n-# 還剩 2 分 5 秒"
    assert cd_denial.remaining_seconds == 125
    assert "SECRET_MEMO_1" not in cd_denial.notice

    # `cooldown.enabled=False` skips cooldowns.
    off_cfg = LLMConfig.model_construct(cooldown=CooldownConfig(enabled=False))
    assert await check_ai_access_denial(user_id=601, config=off_cfg, now=now) is None

    # Temp ban outranks cooldown and still enforces when `cooldown.enabled=False`.
    await record_user_restriction(
        target_user_id=601,
        kind="ban",
        source="operator",
        reason="惡意刷評",
        comment="SECRET_MEMO_2",
        expires_at=now + timedelta(hours=2),
        created_at=now,
    )
    temp_denial = await check_ai_access_denial(user_id=601, config=cfg, now=now)
    assert temp_denial is not None
    assert temp_denial.kind == "ban"
    assert temp_denial.notice == "暫時封鎖\n\n-# 原因: 惡意刷評\n-# 還剩 2 小時"
    assert temp_denial.remaining_seconds == 7200
    assert "SECRET_MEMO_2" not in temp_denial.notice
    assert await check_ai_access_denial(user_id=601, config=off_cfg, now=now) is not None

    # Permanent ban without reason omits `{reason}` line cleanly.
    await record_user_restriction(
        target_user_id=601,
        kind="ban",
        source="operator",
        reason=None,
        comment="SECRET_MEMO_3",
        expires_at=None,
        created_at=now + timedelta(seconds=1),
        replace_active=True,
    )
    perm_denial = await check_ai_access_denial(
        user_id=601, config=cfg, now=now + timedelta(seconds=2)
    )
    assert perm_denial is not None
    assert perm_denial.kind == "ban"
    assert perm_denial.notice == "永久封鎖"
    assert perm_denial.remaining_seconds is None
    assert "SECRET_MEMO_3" not in perm_denial.notice

    # Live config fallback when `config=None`.
    bot_config_isolated.write_text(  # noqa: ASYNC240 -- tmp_path test fixture
        data='[global.reply]\nbanned_user_notice = "live ban\\n-# 原因: {reason}"\n',
        encoding="utf-8",
    )
    clear_bot_config_cache()
    await record_user_restriction(
        target_user_id=602,
        kind="ban",
        source="operator",
        reason="洗頻",
        expires_at=None,
        created_at=now,
    )
    live_denial = await check_ai_access_denial(user_id=602, config=None, now=now)
    assert live_denial is not None
    assert live_denial.notice == "live ban\n-# 原因: 洗頻"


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
        surface="deep_research",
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
    await record_user_restriction(
        target_user_id=901, kind="ban", source="operator", reason="洗頻", expires_at=None
    )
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

    cfg = LLMConfig.model_construct(banned_user_notice="nope\n-# 原因: {reason}")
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
        surface="deep_research",
        content="secret prompt",
    )
    assert blocked is True
    # order-contract: Discord interaction ack must precede SQLite audit write.
    assert events == ["ack", "record"]
    assert first.response.sent[0]["content"] == "nope\n-# 原因: 洗頻"
    assert recorded_calls[0]["notice_sent"] == "public"
    assert recorded_calls[0]["source_message_id"] == 77701
    assert recorded_calls[0]["content"] == "secret prompt"

    # Inside the 5-min window: ephemeral notice, and DB failure on audit write never breaks refusal.
    now = 9050.0
    second = FakeInteraction(
        user=FakeUser(user_id=901, name="alice", display_name="Alice"),
        channel_id=50,
        guild_id=60,
        interaction_id=77702,
    )
    monkeypatch.setattr("discordbot.utils.ai_ban.record_access_denial", original_record)
    original_open = open_reply_session
    call_count = 0

    def _fail_on_audit_write() -> Any:  # noqa: ANN401 -- test helper mimicking open_reply_session
        nonlocal call_count
        call_count += 1
        if call_count == 1:
            return original_open()
        raise RuntimeError("disk full")

    monkeypatch.setattr("discordbot.utils.ai_ban.open_reply_session", _fail_on_audit_write)
    warnings = capture_logs(monkeypatch=monkeypatch, level="warn")

    blocked_again = await reject_restricted_slash_interaction(
        interaction=as_interaction(fake=second),
        config=cfg,
        log_event="test blocked",
        surface="deep_research",
        content="second prompt",
    )
    assert blocked_again is True
    assert second.response.sent[0]["content"] == "nope\n-# 原因: 洗頻"
    assert second.response.sent[0]["ephemeral"] is True
    assert len(warnings) == 1


async def test_access_denial_and_button_spam_upsert_reply_user_global_profile() -> None:
    """`record_access_denial`, slash rejection, and button-spam persistence upsert global profiles."""
    await record_access_denial(
        restriction="ban",
        surface="gateway",
        user_id=911,
        user_name="denied_user",
        user_display_name="Server Nick",
        user_global_name="Denied Global",
        user_avatar_url="https://cdn.test/911.png",
        channel_id=20,
        notice_sent="public",
    )

    spam_interaction = FakeInteraction(
        user=FakeUser(
            user_id=912,
            name="spammer",
            display_name="Server Spammer",
            global_name="Spammer Global",
            avatar_url="https://cdn.test/912-global.png",
            guild_avatar_url="https://cdn.test/912-guild.png",
        ),
        channel_id=50,
        guild_id=60,
    )
    await persist_button_spam_cooldown(
        interaction=as_interaction(fake=spam_interaction),
        surface="feedback_button",
        reply_message_id=555,
        content="vote:down",
        cooldown_seconds=600,
    )

    await record_user_restriction(
        target_user_id=913, kind="ban", source="operator", reason="test", expires_at=None
    )
    slash_interaction = FakeInteraction(
        user=FakeUser(
            user_id=913,
            name="slash_user",
            display_name="Server Slash",
            global_name="Slash Global",
            avatar_url="https://cdn.test/913-global.png",
            guild_avatar_url="https://cdn.test/913-guild.png",
        ),
        channel_id=51,
        guild_id=60,
    )
    blocked = await reject_restricted_slash_interaction(
        interaction=as_interaction(fake=slash_interaction),
        config=LLMConfig.model_construct(banned_user_notice="blocked"),
        log_event="test blocked",
        surface="deep_research",
    )
    assert blocked is True

    profiles = await load_reply_users(user_ids=[911, 912, 913])
    assert (profiles[911].username, profiles[911].global_name, profiles[911].avatar_url) == (
        "denied_user",
        "Denied Global",
        "https://cdn.test/911.png",
    )
    assert (profiles[912].username, profiles[912].global_name, profiles[912].avatar_url) == (
        "spammer",
        "Spammer Global",
        "https://cdn.test/912-global.png",
    )
    assert (profiles[913].username, profiles[913].global_name, profiles[913].avatar_url) == (
        "slash_user",
        "Slash Global",
        "https://cdn.test/913-global.png",
    )


@pytest.mark.parametrize(
    ("prior_count", "expected"), [(0, 600), (1, 600), (2, 3600), (3, 86400), (9, 86400)]
)
def test_resolve_ai_cooldown_seconds_walks_ladder_and_caps_at_last_step(
    prior_count: int, expected: int
) -> None:
    """Strikes walk the ladder and cap at its last step."""
    assert (
        resolve_ai_cooldown_seconds(prior_count=prior_count, ladder=[600, 600, 3600, 86400])
        == expected
    )


async def test_count_recent_ai_cooldowns_counts_only_unrevoked_ai_cooldowns_in_window() -> None:
    """Only the target's unrevoked `ai` cooldowns created within the rolling window count."""
    now = datetime(2026, 5, 10, 12, 0, tzinfo=UTC)
    window = timedelta(hours=72)

    async def seed(
        created_at: datetime,
        target_user_id: int = 70,
        kind: RestrictionKind = "cooldown",
        source: RestrictionSource = "ai",
    ) -> int:
        return await record_user_restriction(
            target_user_id=target_user_id,
            kind=kind,
            source=source,
            expires_at=created_at + timedelta(seconds=600),
            created_at=created_at,
        )

    await seed(created_at=now - window)  # exactly on the boundary: counted
    await seed(created_at=now - timedelta(hours=1))  # counted
    await seed(created_at=now - window - timedelta(seconds=1))  # just outside the window
    await seed(created_at=now - timedelta(hours=2), source="button_spam")
    await seed(created_at=now - timedelta(hours=2), source="operator")
    await seed(created_at=now - timedelta(hours=2), kind="ban")
    await seed(created_at=now - timedelta(hours=2), target_user_id=71)
    revoked_at = now - timedelta(minutes=30)
    await seed(created_at=now - timedelta(minutes=35))
    assert await revoke_user_restrictions(user_id=70, kind="cooldown", now=revoked_at) == 1

    assert await count_recent_ai_cooldowns(user_id=70, window_hours=72, now=now) == 2
    assert await count_recent_ai_cooldowns(user_id=70, window_hours=24, now=now) == 1
    assert await count_recent_ai_cooldowns(user_id=71, window_hours=72, now=now) == 1
    assert await count_recent_ai_cooldowns(user_id=72, window_hours=72, now=now) == 0


async def test_count_recent_ai_cooldowns_skips_cooldowns_before_latest_ban_revocation() -> None:
    """An operator unban wipes the slate: cooldowns at or before the latest revoked ban are skipped."""
    now = datetime(2026, 5, 10, 12, 0, tzinfo=UTC)
    for hours_ago in (100, 50, 10):
        created = now - timedelta(hours=hours_ago)
        await record_user_restriction(
            target_user_id=80,
            kind="cooldown",
            source="ai",
            expires_at=created + timedelta(seconds=600),
            created_at=created,
        )
    assert await count_recent_ai_cooldowns(user_id=80, window_hours=720, now=now) == 3

    await record_user_restriction(
        target_user_id=80, kind="ban", source="ai", created_at=now - timedelta(hours=40)
    )
    # An active ban is no pardon yet.
    assert await count_recent_ai_cooldowns(user_id=80, window_hours=720, now=now) == 3
    assert (
        await revoke_user_restrictions(user_id=80, kind="ban", now=now - timedelta(hours=20)) == 1
    )
    assert await count_recent_ai_cooldowns(user_id=80, window_hours=720, now=now) == 1


async def test_permanent_cooldown_priority_formatting_replace_and_kind_filter() -> None:
    """Permanent cooldown outranks timed cooldown, drops `{remaining}`, and replaces only cooldowns."""
    now = datetime(2026, 12, 18, 6, 0, tzinfo=UTC)
    cfg = LLMConfig(
        cooldown=CooldownConfig(
            enabled=True, notice="下去冷靜\n\n-# 原因: {reason}\n-# 還剩 {remaining}"
        )
    )

    await record_user_restriction(
        target_user_id=910,
        kind="cooldown",
        source="operator",
        reason="暫時冷卻",
        expires_at=now + timedelta(hours=3),
        created_at=now,
    )
    perm_cd_id = await record_user_restriction(
        target_user_id=910,
        kind="cooldown",
        source="operator",
        reason="永久停用 AI",
        expires_at=None,
        created_at=now + timedelta(seconds=1),
        replace_active=False,
    )
    # Permanent cooldown must outrank timed cooldown even when both rows are active.
    active = await get_active_restriction(user_id=910, now=now + timedelta(seconds=2))
    assert active is not None
    assert (active.id, active.kind, active.expires_at, active.remaining_seconds) == (
        perm_cd_id,
        "cooldown",
        None,
        None,
    )
    denial = await check_ai_access_denial(user_id=910, config=cfg, now=now + timedelta(seconds=2))
    assert denial is not None
    assert denial.kind == "cooldown"
    assert denial.remaining_seconds is None
    assert denial.notice == "下去冷靜\n\n-# 原因: 永久停用 AI"
    assert "還剩" not in denial.notice

    # Bot-wide ban check must ignore both timed and permanent cooldowns.
    assert await check_bot_ban_denial(user_id=910, now=now + timedelta(seconds=2)) is None

    # Adding a ban + replacing active cooldown keeps the ban untouched while revoking prior cooldowns.
    ban_id = await record_user_restriction(
        target_user_id=910,
        kind="ban",
        source="operator",
        reason="全站封鎖",
        expires_at=None,
        created_at=now + timedelta(seconds=3),
    )
    replaced_cd_id = await record_user_restriction(
        target_user_id=910,
        kind="cooldown",
        source="operator",
        reason="改為兩小時冷卻",
        expires_at=now + timedelta(hours=2),
        created_at=now + timedelta(seconds=4),
        replace_active=True,
    )
    active_bans = await list_user_restrictions(kind="ban", now=now + timedelta(seconds=5))
    active_cooldowns = await list_user_restrictions(
        kind="cooldown", now=now + timedelta(seconds=5)
    )
    assert [row.id for row in active_bans] == [ban_id]
    assert [row.id for row in active_cooldowns] == [replaced_cd_id]


async def test_check_bot_ban_denial_degrades_when_user_restriction_table_missing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`check_bot_ban_denial` returns None cleanly when `reply.db` lacks `user_restriction`."""
    warnings = capture_logs(monkeypatch=monkeypatch, level="warn")

    async def _no_such_table(**_kwargs: object) -> object:
        raise OperationalError(
            statement="SELECT", params={}, orig=Exception("no such table: user_restriction")
        )

    monkeypatch.setattr("discordbot.utils.ai_ban.get_active_restriction", _no_such_table)
    assert await check_bot_ban_denial(user_id=911) is None
    assert warnings == []

    async def _locked(**_kwargs: object) -> object:
        raise OperationalError(statement="SELECT", params={}, orig=Exception("database is locked"))

    monkeypatch.setattr("discordbot.utils.ai_ban.get_active_restriction", _locked)
    assert await check_bot_ban_denial(user_id=911) is None
    assert len(warnings) == 1


def test_extract_command_path_walks_subcommand_groups_and_handles_missing_data() -> None:
    """`extract_command_path` resolves nested subcommand groups and tolerates non-mapping data."""
    assert extract_command_path(data=None) == ""
    assert extract_command_path(data={}) == ""
    assert extract_command_path(data={"name": "ping"}) == "ping"
    assert (
        extract_command_path(
            data={
                "name": "memory",
                "options": [
                    {
                        "name": "server",
                        "type": 2,
                        "options": [{"name": "show", "type": 1, "options": []}],
                    }
                ],
            }
        )
        == "memory server show"
    )


async def test_reject_banned_interaction_ignores_cooldown_and_blocks_ban_ephemerally() -> None:
    """`reject_banned_interaction` lets cooldown pass, blocks ban ephemerally, and audits it."""
    await record_user_restriction(
        target_user_id=920, kind="cooldown", source="operator", reason="只停 AI", expires_at=None
    )
    cooldown_interaction = FakeInteraction(
        user=FakeUser(user_id=920, name="cooled", display_name="Cooled")
    )
    assert (
        await reject_banned_interaction(
            interaction=as_interaction(fake=cooldown_interaction),
            surface="slash_command",
            log_event="slash command blocked banned user",
            content="balance",
        )
        is False
    )
    assert cooldown_interaction.response.sent == []

    await record_user_restriction(
        target_user_id=921, kind="ban", source="operator", reason="惡意鬧場", expires_at=None
    )
    banned_interaction = FakeInteraction(
        user=FakeUser(user_id=921, name="banned", display_name="Banned"), interaction_id=7777
    )
    assert (
        await reject_banned_interaction(
            interaction=as_interaction(fake=banned_interaction),
            surface="slash_command",
            log_event="slash command blocked banned user",
            content="balance",
        )
        is True
    )
    assert len(banned_interaction.response.sent) == 1
    assert banned_interaction.response.sent[0]["ephemeral"] is True
    assert "惡意鬧場" in str(banned_interaction.response.sent[0]["content"])

    async with open_reply_session() as session:
        rows = list((await session.execute(select(AccessDenialRow))).scalars())
    assert len(rows) == 1
    assert (rows[0].restriction, rows[0].surface, rows[0].notice_sent, rows[0].content) == (
        "ban",
        "slash_command",
        "ephemeral",
        "balance",
    )
