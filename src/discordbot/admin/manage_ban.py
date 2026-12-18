"""Operator CLI for managing bot-wide bans and AI cooldowns in `data/database/reply.db`.

Usage::

    uv run manage-ban add 123456789012345678 --reason "惡意刷評" --comment "2026-12-02 evidence"
    uv run manage-ban add 123456789012345678 --reason "暫時封鎖測試" --days 7
    uv run manage-ban add 123456789012345678 --kind cooldown --reason "濫用 AI" --hours 12
    uv run manage-ban add 123456789012345678 --kind cooldown --reason "永久停用 AI"
    uv run manage-ban revoke 123456789012345678
    uv run manage-ban revoke 123456789012345678 --kind cooldown
    uv run manage-ban list
    uv run manage-ban list --kind cooldown
    uv run manage-ban list --all
"""

from typing import Literal
import asyncio
import argparse
from datetime import UTC, datetime, timedelta
from collections.abc import Mapping, Sequence

from rich.text import Text
from rich.table import Table
from rich.console import Console
from sqlalchemy.exc import OperationalError

from discordbot.utils.ai_ban import (
    RestrictionKind,
    ActiveRestriction,
    list_user_restrictions,
    record_user_restriction,
    revoke_user_restrictions,
)
from discordbot.utils.timezone import as_taipei
from discordbot.utils.reply_users import ReplyUserProfile, load_reply_users
from discordbot.utils.sqlite_config import DATABASE_DIR, ensure_database_upgraded

console = Console()


def _positive_int(value: str) -> int:
    """Parses a strictly positive integer CLI argument."""
    try:
        parsed = int(value)
    except ValueError as error:
        raise argparse.ArgumentTypeError("must be a positive integer.") from error
    if parsed <= 0:
        raise argparse.ArgumentTypeError("must be a positive integer.")
    return parsed


def _non_blank_str(value: str) -> str:
    """Strips outer whitespace and rejects empty CLI strings."""
    cleaned = value.strip()
    if not cleaned:
        raise argparse.ArgumentTypeError("must not be blank.")
    return cleaned


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parses `manage-ban` subcommands and options."""
    parser = argparse.ArgumentParser(
        description="Manage bot-wide bans and AI-only cooldowns in reply.db."
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    add_parser = subparsers.add_parser(
        name="add", help="Add a permanent or temporary bot ban or AI cooldown for a Discord user."
    )
    add_parser.add_argument("user_id", type=_positive_int, help="Discord user ID to restrict.")
    add_parser.add_argument(
        "--kind",
        choices=("ban", "cooldown"),
        default="ban",
        help="Restriction kind: `ban` (bot-wide) or `cooldown` (AI features only; default: ban).",
    )
    add_parser.add_argument(
        "--reason",
        type=_non_blank_str,
        required=True,
        help="Short public reason rendered in Discord refusal notices.",
    )
    add_parser.add_argument(
        "--comment",
        default=None,
        help="Internal operator audit memo (never displayed in Discord).",
    )
    duration_group = add_parser.add_mutually_exclusive_group()
    duration_group.add_argument(
        "--days", type=_positive_int, default=None, help="Temporary restriction duration in days."
    )
    duration_group.add_argument(
        "--hours",
        type=_positive_int,
        default=None,
        help="Temporary restriction duration in hours.",
    )
    duration_group.add_argument(
        "--seconds",
        type=_positive_int,
        default=None,
        help="Temporary restriction duration in seconds.",
    )

    revoke_parser = subparsers.add_parser(
        name="revoke", help="Revoke active restrictions for a Discord user while keeping history."
    )
    revoke_parser.add_argument("user_id", type=_positive_int, help="Discord user ID to unban.")
    revoke_parser.add_argument(
        "--kind",
        choices=("ban", "cooldown", "all"),
        default="all",
        help="Which active restriction kind to revoke (default: all).",
    )

    list_parser = subparsers.add_parser(
        name="list", help="List active (or all historical) user restrictions."
    )
    list_parser.add_argument(
        "--kind",
        choices=("ban", "cooldown", "all"),
        default="all",
        help="Filter listed restrictions by kind (default: all).",
    )
    list_parser.add_argument(
        "--all",
        action="store_true",
        dest="include_all",
        help="Include expired and revoked historical rows.",
    )

    return parser.parse_args(args=argv)


def _format_timestamp(dt: datetime | None, none_label: str = "-") -> str:
    """Formats a UTC timestamp in Asia/Taipei wall-clock time, or `none_label` when absent."""
    if dt is None:
        return none_label
    return as_taipei(dt=dt).strftime("%Y-%m-%d %H:%M:%S")


def _compute_expires_at(args: argparse.Namespace, now: datetime) -> datetime | None:
    """Computes the UTC expiry timestamp from mutually exclusive duration flags, or None."""
    if args.days is not None:
        return now + timedelta(days=args.days)
    if args.hours is not None:
        return now + timedelta(hours=args.hours)
    if args.seconds is not None:
        return now + timedelta(seconds=args.seconds)
    return None


def _print_added(  # noqa: PLR0913 -- prints every field of one newly recorded restriction
    row_id: int,
    user_id: int,
    kind: RestrictionKind,
    reason: str,
    comment: str | None,
    expires_at: datetime | None,
) -> None:
    """Prints a clean operator summary after recording a ban or cooldown."""
    scope = f"Permanent {kind}" if expires_at is None else f"Temporary {kind}"
    console.print(f"[bold]{scope} recorded[/bold]")
    console.print(f"id: {row_id}")
    console.print(f"user_id: {user_id}")
    console.print(f"kind: {kind}")
    console.print(f"expires_at: {_format_timestamp(dt=expires_at, none_label='permanent')}")
    console.print(Text(text=f"reason: {reason}"))
    if comment is not None:
        console.print(Text(text=f"comment: {comment}"))


def _print_revoked(user_id: int, kind: Literal["ban", "cooldown", "all"], count: int) -> None:
    """Prints a summary of how many active restrictions were revoked."""
    console.print(f"[bold]Restrictions revoked[/bold]: {count}")
    console.print(f"user_id: {user_id}")
    console.print(f"kind: {kind}")


def _format_user_label(profile: ReplyUserProfile | None) -> str:
    """Formats a `reply_user` profile as a human-readable label, or `'-'` when absent."""
    if profile is None:
        return "-"
    if profile.global_name and profile.username:
        if profile.global_name == profile.username:
            return f"@{profile.username}"
        return f"{profile.global_name} (@{profile.username})"
    if profile.global_name:
        return profile.global_name
    if profile.username:
        return f"@{profile.username}"
    return "-"


def _print_list(
    restrictions: list[ActiveRestriction],
    profiles: Mapping[int, ReplyUserProfile],
    include_all: bool,
    kind: Literal["ban", "cooldown", "all"] = "all",
) -> None:
    """Renders restrictions as a Rich table, or prints an empty-state message."""
    kind_suffix = "" if kind == "all" else f" ({kind})"
    if not restrictions:
        base_empty = "No restrictions found" if include_all else "No active restrictions"
        console.print(f"{base_empty}{kind_suffix}.")
        return
    base_title = "All User Restrictions" if include_all else "Active User Restrictions"
    table = Table(title=f"{base_title}{kind_suffix}")
    table.add_column("id", justify="right", no_wrap=True)
    table.add_column("user_id", justify="right", no_wrap=True)
    table.add_column("user")
    table.add_column("kind", no_wrap=True)
    table.add_column("source", no_wrap=True)
    table.add_column("status", no_wrap=True)
    table.add_column("expires_at", no_wrap=True)
    table.add_column("reason")
    table.add_column("comment")
    table.add_column("created_at", no_wrap=True)
    for item in restrictions:
        table.add_row(
            str(item.id),
            str(item.target_user_id),
            Text(text=_format_user_label(profile=profiles.get(item.target_user_id))),
            item.kind,
            item.source,
            item.status,
            _format_timestamp(dt=item.expires_at, none_label="permanent"),
            Text(text=item.reason or "-"),
            Text(text=item.comment or "-"),
            _format_timestamp(dt=item.created_at),
        )
    console.print(table)


async def _async_main(args: argparse.Namespace) -> None:
    """Executes the selected `manage-ban` subcommand."""
    if args.command == "add":
        now = datetime.now(tz=UTC)
        expires_at = _compute_expires_at(args=args, now=now)
        cleaned_comment = args.comment.strip() or None if args.comment is not None else None
        row_id = await record_user_restriction(
            target_user_id=args.user_id,
            kind=args.kind,
            source="operator",
            reason=args.reason,
            comment=cleaned_comment,
            expires_at=expires_at,
            created_at=now,
            replace_active=True,
        )
        _print_added(
            row_id=row_id,
            user_id=args.user_id,
            kind=args.kind,
            reason=args.reason,
            comment=cleaned_comment,
            expires_at=expires_at,
        )
        return

    if args.command == "revoke":
        kind_filter: RestrictionKind | None = None if args.kind == "all" else args.kind
        count = await revoke_user_restrictions(user_id=args.user_id, kind=kind_filter)
        _print_revoked(user_id=args.user_id, kind=args.kind, count=count)
        return

    list_kind: RestrictionKind | None = None if args.kind == "all" else args.kind
    restrictions = await list_user_restrictions(include_inactive=args.include_all, kind=list_kind)
    profiles = await load_reply_users(user_ids={item.target_user_id for item in restrictions})
    _print_list(
        restrictions=restrictions, profiles=profiles, include_all=args.include_all, kind=args.kind
    )


def main(argv: Sequence[str] | None = None) -> None:
    """Runs the operator restriction management CLI.

    Args:
        argv (Sequence[str] | None): Optional argument sequence to parse instead of `sys.argv`.
    """
    args = _parse_args(argv=argv)
    ensure_database_upgraded(section="reply")
    try:
        asyncio.run(main=_async_main(args=args))
    except OperationalError as exc:
        db_path = DATABASE_DIR / "reply.db"
        raise SystemExit(
            f"reply database is unreadable or unmigrated at {db_path}: {exc}"
        ) from exc


if __name__ == "__main__":
    main()
