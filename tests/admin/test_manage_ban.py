"""Tests for the operator `manage-ban` CLI."""

from io import StringIO
from datetime import UTC, datetime, timedelta

import pytest
from rich.console import Console
from sqlalchemy.exc import OperationalError

from discordbot.admin import manage_ban as manage_ban_script
from discordbot.utils.ai_ban import (
    get_active_restriction,
    list_user_restrictions,
    record_user_restriction,
)
from discordbot.utils.reply_users import upsert_reply_user_in_session
from discordbot.utils.sqlite_config import open_reply_session


def _capture_console(monkeypatch: pytest.MonkeyPatch) -> StringIO:
    """Redirects `manage_ban.console` to an in-memory buffer for assertions."""
    buf = StringIO()
    monkeypatch.setattr(
        target=manage_ban_script,
        name="console",
        value=Console(file=buf, force_terminal=False, width=160),
    )
    return buf


@pytest.mark.parametrize(
    "bad_argv",
    [
        ["add", "0", "--reason", "spam"],
        ["add", "-5", "--reason", "spam"],
        ["add", "abc", "--reason", "spam"],
        ["add", "123", "--reason", "   "],
        ["add", "123", "--reason", "spam", "--days", "0"],
        ["add", "123", "--reason", "spam", "--days", "1", "--hours", "2"],
        ["add", "123", "--kind", "invalid", "--reason", "spam"],
        ["revoke", "0"],
        ["revoke", "123", "--kind", "invalid"],
        ["list", "--kind", "invalid"],
    ],
)
def test_parse_args_rejects_invalid_inputs_and_conflicting_durations(bad_argv: list[str]) -> None:
    """CLI argument parser rejects invalid user IDs, blank reasons, and conflicting durations."""
    with pytest.raises(SystemExit):
        manage_ban_script._parse_args(argv=bad_argv)


async def test_manage_ban_add_permanent_timed_and_supersede(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`add` records permanent/timed bans and supersedes prior active bans while keeping history."""
    buf = _capture_console(monkeypatch=monkeypatch)

    await manage_ban_script._async_main(
        args=manage_ban_script._parse_args(
            argv=["add", "1001", "--reason", "惡意刷評 [test]", "--comment", "2026-12-02 [memo]"]
        )
    )
    output = buf.getvalue()
    assert "Permanent ban recorded" in output
    assert "1001" in output
    assert "permanent" in output
    assert "惡意刷評 [test]" in output
    assert "2026-12-02 [memo]" in output

    active = await get_active_restriction(user_id=1001)
    assert active is not None
    assert (active.kind, active.source, active.expires_at, active.reason, active.comment) == (
        "ban",
        "operator",
        None,
        "惡意刷評 [test]",
        "2026-12-02 [memo]",
    )

    # Adding a timed ban supersedes the previous active permanent ban while preserving history.
    buf.seek(0)
    buf.truncate(0)
    await manage_ban_script._async_main(
        args=manage_ban_script._parse_args(
            argv=["add", "1001", "--reason", "改為七天暫時封鎖", "--days", "7"]
        )
    )
    assert "Temporary ban recorded" in buf.getvalue()
    replaced = await get_active_restriction(user_id=1001)
    assert replaced is not None
    assert replaced.id != active.id
    assert replaced.expires_at is not None
    assert replaced.reason == "改為七天暫時封鎖"

    # `--hours` and `--seconds` flags also create timed bans.
    await manage_ban_script._async_main(
        args=manage_ban_script._parse_args(
            argv=["add", "1002", "--reason", "2h ban", "--hours", "2"]
        )
    )
    await manage_ban_script._async_main(
        args=manage_ban_script._parse_args(
            argv=["add", "1003", "--reason", "90s ban", "--seconds", "90"]
        )
    )
    assert await get_active_restriction(user_id=1002) is not None
    assert await get_active_restriction(user_id=1003) is not None
    assert len(await list_user_restrictions(include_inactive=True)) == 4


async def test_manage_ban_list_and_revoke_preserve_history(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`list` filters active vs `--all`, and `revoke` supports `--kind` while retaining history."""
    buf = _capture_console(monkeypatch=monkeypatch)

    await manage_ban_script._async_main(args=manage_ban_script._parse_args(argv=["list"]))
    assert "No active restrictions." in buf.getvalue()

    await manage_ban_script._async_main(
        args=manage_ban_script._parse_args(
            argv=["add", "1001", "--reason", "惡意刷評 [test]", "--comment", "memo"]
        )
    )
    await manage_ban_script._async_main(
        args=manage_ban_script._parse_args(
            argv=["add", "1001", "--reason", "改為七天暫時封鎖", "--days", "7"]
        )
    )
    await manage_ban_script._async_main(
        args=manage_ban_script._parse_args(
            argv=["add", "1002", "--reason", "2h ban", "--hours", "2"]
        )
    )
    await record_user_restriction(
        target_user_id=1002,
        kind="cooldown",
        source="ai",
        reason="洗頻",
        expires_at=datetime.now(tz=UTC) + timedelta(seconds=600),
    )

    buf.seek(0)
    buf.truncate(0)
    await manage_ban_script._async_main(args=manage_ban_script._parse_args(argv=["list"]))
    active_table = buf.getvalue()
    assert "Active User Restrictions" in active_table
    assert "改為七天暫時封鎖" in active_table
    assert "惡意刷評 [test]" not in active_table

    buf.seek(0)
    buf.truncate(0)
    await manage_ban_script._async_main(args=manage_ban_script._parse_args(argv=["list", "--all"]))
    all_table = buf.getvalue()
    assert "All User Restrictions" in all_table
    assert "惡意刷評 [test]" in all_table
    assert "revoked" in all_table

    # Revoke only cooldown for user 1002 -> ban stays active.
    buf.seek(0)
    buf.truncate(0)
    await manage_ban_script._async_main(
        args=manage_ban_script._parse_args(argv=["revoke", "1002", "--kind", "cooldown"])
    )
    assert "Restrictions revoked: 1" in buf.getvalue()
    still_banned = await get_active_restriction(user_id=1002)
    assert still_banned is not None
    assert still_banned.kind == "ban"

    # Revoke default `all` clears remaining ban on user 1002 while keeping all 4 DB rows.
    buf.seek(0)
    buf.truncate(0)
    await manage_ban_script._async_main(
        args=manage_ban_script._parse_args(argv=["revoke", "1002"])
    )
    assert "Restrictions revoked: 1" in buf.getvalue()
    assert await get_active_restriction(user_id=1002) is None
    assert len(await list_user_restrictions(include_inactive=True)) == 4


def test_main_upgrades_reply_database_and_exits_cleanly_on_operational_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`main()` upgrades `reply` before running and turns `OperationalError` into `SystemExit`."""
    upgraded: list[str] = []

    def _record_upgrade(section: str) -> None:
        upgraded.append(section)

    monkeypatch.setattr(
        target=manage_ban_script, name="ensure_database_upgraded", value=_record_upgrade
    )
    _capture_console(monkeypatch=monkeypatch)

    manage_ban_script.main(argv=["list"])
    assert upgraded == ["reply"]

    async def _boom(args: object) -> None:
        del args
        raise OperationalError(statement="SELECT", params={}, orig=Exception("locked"))

    monkeypatch.setattr(target=manage_ban_script, name="_async_main", value=_boom)
    with pytest.raises(SystemExit, match="reply database is unreadable"):
        manage_ban_script.main(argv=["list"])


async def test_manage_ban_list_renders_reply_user_profiles_safely(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`list` displays `reply_user` names safely without Rich markup injection and falls back to `-`."""
    buf = _capture_console(monkeypatch=monkeypatch)
    async with open_reply_session() as session, session.begin():
        await upsert_reply_user_in_session(
            session=session, user_id=2001, username="alice", global_name="[bold]Alice[/bold]"
        )
        await upsert_reply_user_in_session(session=session, user_id=2002, username="bob_only")
        await upsert_reply_user_in_session(session=session, user_id=2003, global_name="OnlyGlobal")
        await upsert_reply_user_in_session(session=session, user_id=2004)

    for uid in (2001, 2002, 2003, 2004, 2005):
        await record_user_restriction(
            target_user_id=uid, kind="ban", source="operator", reason="test", expires_at=None
        )

    await manage_ban_script._async_main(args=manage_ban_script._parse_args(argv=["list"]))
    output = buf.getvalue()
    assert "[bold]Alice[/bold] (@alice)" in output
    assert "@bob_only" in output
    assert "OnlyGlobal" in output
    for uid in (2004, 2005):
        matching_lines = [line for line in output.splitlines() if str(uid) in line]
        assert len(matching_lines) == 1
        assert "│ - " in matching_lines[0] or "│ -│" in matching_lines[0]


async def test_manage_ban_add_and_list_support_cooldown_timed_and_permanent(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`add --kind cooldown` creates timed/permanent AI cooldowns and `list --kind` filters cleanly."""
    buf = _capture_console(monkeypatch=monkeypatch)

    await manage_ban_script._async_main(
        args=manage_ban_script._parse_args(
            argv=[
                "add",
                "3001",
                "--kind",
                "cooldown",
                "--reason",
                "12小時冷卻",
                "--comment",
                "ticket-1",
                "--hours",
                "12",
            ]
        )
    )
    out = buf.getvalue()
    assert "Temporary cooldown recorded" in out
    assert "kind: cooldown" in out
    assert "12小時冷卻" in out

    timed_cd = await get_active_restriction(user_id=3001)
    assert timed_cd is not None
    assert (timed_cd.kind, timed_cd.source, timed_cd.reason, timed_cd.comment) == (
        "cooldown",
        "operator",
        "12小時冷卻",
        "ticket-1",
    )
    assert timed_cd.expires_at is not None

    # Adding a permanent cooldown supersedes the prior timed cooldown without creating a ban.
    buf.seek(0)
    buf.truncate(0)
    await manage_ban_script._async_main(
        args=manage_ban_script._parse_args(
            argv=["add", "3001", "--kind", "cooldown", "--reason", "永久停用 AI"]
        )
    )
    perm_out = buf.getvalue()
    assert "Permanent cooldown recorded" in perm_out
    assert "kind: cooldown" in perm_out
    assert "permanent" in perm_out

    perm_cd = await get_active_restriction(user_id=3001)
    assert perm_cd is not None
    assert (perm_cd.kind, perm_cd.expires_at, perm_cd.reason) == ("cooldown", None, "永久停用 AI")
    assert await get_active_restriction(user_id=3001, include_cooldown=False) is None

    # Add a ban for another user and verify `list --kind ban` vs `list --kind cooldown`.
    await manage_ban_script._async_main(
        args=manage_ban_script._parse_args(argv=["add", "3002", "--reason", "全站封鎖測試"])
    )
    buf.seek(0)
    buf.truncate(0)
    await manage_ban_script._async_main(
        args=manage_ban_script._parse_args(argv=["list", "--kind", "cooldown"])
    )
    cd_table = buf.getvalue()
    assert "Active User Restrictions (cooldown)" in cd_table
    assert "3001" in cd_table
    assert "3002" not in cd_table

    buf.seek(0)
    buf.truncate(0)
    await manage_ban_script._async_main(
        args=manage_ban_script._parse_args(argv=["list", "--kind", "ban"])
    )
    ban_table = buf.getvalue()
    assert "Active User Restrictions (ban)" in ban_table
    assert "3002" in ban_table
    assert "3001" not in ban_table

    # Revoking `--kind cooldown` clears 3001's permanent cooldown and leaves `list --kind cooldown` empty.
    await manage_ban_script._async_main(
        args=manage_ban_script._parse_args(argv=["revoke", "3001", "--kind", "cooldown"])
    )
    assert await get_active_restriction(user_id=3001) is None
    buf.seek(0)
    buf.truncate(0)
    await manage_ban_script._async_main(
        args=manage_ban_script._parse_args(argv=["list", "--kind", "cooldown"])
    )
    assert "No active restrictions (cooldown)." in buf.getvalue()
