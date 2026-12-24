"""Operator CLI to batch pre-generate personal and guild annual recaps off-peak.

Usage::

    uv run prewarm-recaps --year 2026
    uv run prewarm-recaps --year 2026 --scope guild --min-guild-usage 100 --min-guild-users 3
    uv run prewarm-recaps --year 2026 --scope guild --guild-id 1234567890 --force
    uv run prewarm-recaps --year 2026 --scope all --limit 20 --concurrency 4 --dry-run
"""

from typing import Final
import asyncio
from pathlib import Path
import argparse
from collections.abc import Callable, Sequence

import logfire
from pydantic import ValidationError
import requests
from rich.console import Console

from discordbot.typings.config import RecapConfig, DiscordConfig, load_bot_config
from discordbot.utils.timezone import database_now
from discordbot.typings.timeouts import IMAGE_FETCH_TIMEOUT_SECONDS
from discordbot.utils.sqlite_config import ensure_database_upgraded
from discordbot.services.recap.models import GuildFetchContext, BatchPrewarmReport
from discordbot.services.recap.storage import RecapStorage
from discordbot.services.recap.database import RecapDatabase
from discordbot.services.recap.orchestrator import RecapOrchestrator

console = Console()

_DISCORD_API_BASE: Final[str] = "https://discord.com/api/v10"
_DISCORD_CDN_BASE: Final[str] = "https://cdn.discordapp.com"
_DISCORD_CATEGORY_CHANNEL_TYPE: Final[int] = 4


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parses CLI arguments for `prewarm-recaps`."""
    parser = argparse.ArgumentParser(
        description="Batch pre-generate personal and guild annual recaps off-peak."
    )
    parser.add_argument(
        "--year",
        type=int,
        default=database_now().year,
        help="Target calendar year in Asia/Taipei (default: current year).",
    )
    parser.add_argument(
        "--scope",
        choices=("user", "guild", "all"),
        default="user",
        help="Recap scope to pre-generate: user, guild, or all (default: user).",
    )
    parser.add_argument(
        "--user-id",
        dest="user_ids",
        action="append",
        type=int,
        default=None,
        help="Specific Discord user ID to generate (repeatable; skips user eligibility scan).",
    )
    parser.add_argument(
        "--guild-id",
        dest="guild_ids",
        action="append",
        type=int,
        default=None,
        help="Specific Discord guild ID to generate (repeatable; skips guild eligibility scan).",
    )
    parser.add_argument(
        "--min-guild-usage",
        type=int,
        default=100,
        help="Minimum yearly feature usage rows required for guild eligibility (default: 100).",
    )
    parser.add_argument(
        "--min-guild-users",
        type=int,
        default=3,
        help="Minimum distinct active users required for guild eligibility (default: 3).",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Maximum number of eligible targets per scope to pre-generate.",
    )
    parser.add_argument(
        "--concurrency",
        type=int,
        default=None,
        help="Override [global.recap].max_concurrency for this run.",
    )
    parser.add_argument(
        "--force", action="store_true", help="Regenerate recaps even if already marked ready."
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="List target IDs and current status without calling LLMs or writing files.",
    )
    return parser.parse_args(args=argv)


def _optional_bot_token() -> str | None:
    """Returns `DISCORD_BOT_TOKEN` from environment when configured, else None."""
    try:
        token = DiscordConfig().discord_bot_token.strip()
    except ValidationError:
        return None
    return token or None


def _download_avatar_hash_sync(user_id: int, avatar_hash: str) -> bytes | None:
    """Downloads a custom Discord avatar PNG by `avatar_hash`, or returns None on failure."""
    cdn_url = f"{_DISCORD_CDN_BASE}/avatars/{user_id}/{avatar_hash}.png?size=512"
    img_resp = requests.get(url=cdn_url, timeout=IMAGE_FETCH_TIMEOUT_SECONDS)
    if img_resp.status_code != 200 or not img_resp.content:
        return None
    return img_resp.content


def _download_guild_icon_sync(guild_id: int, icon_hash: str) -> bytes | None:
    """Downloads a Discord guild icon PNG by `icon_hash`, or returns None on failure."""
    cdn_url = f"{_DISCORD_CDN_BASE}/icons/{guild_id}/{icon_hash}.png?size=512"
    img_resp = requests.get(url=cdn_url, timeout=IMAGE_FETCH_TIMEOUT_SECONDS)
    if img_resp.status_code != 200 or not img_resp.content:
        return None
    return img_resp.content


def _fetch_bot_identity_sync(token: str) -> tuple[int | None, bytes | None]:
    """Fetches `(bot_user_id, bot_avatar_bytes)` via Discord REST `GET /users/@me`."""
    headers = {"Authorization": f"Bot {token}"}
    try:
        resp = requests.get(
            url=f"{_DISCORD_API_BASE}/users/@me",
            headers=headers,
            timeout=IMAGE_FETCH_TIMEOUT_SECONDS,
        )
        if resp.status_code != 200:
            return None, None
        payload = resp.json()
        if not isinstance(payload, dict):
            return None, None
        raw_id = payload.get("id")
        bot_id = int(raw_id) if isinstance(raw_id, str) and raw_id.isdecimal() else None
        avatar_hash = payload.get("avatar")
        if bot_id is None or not isinstance(avatar_hash, str) or not avatar_hash:
            return bot_id, None
        return bot_id, _download_avatar_hash_sync(user_id=bot_id, avatar_hash=avatar_hash)
    except Exception as exc:
        # Broad on purpose: best-effort bot identity fetch degrades cleanly.
        logfire.warn(
            "CLI bot identity fetch failed; continuing without bot avatar",
            error_type=type(exc).__name__,
            _exc_info=exc,
        )
        return None, None


def _fetch_user_avatar_sync(user_id: int, token: str) -> bytes | None:
    """Fetches a user's custom Discord avatar PNG bytes via Discord REST, or None on default/error."""
    headers = {"Authorization": f"Bot {token}"}
    try:
        user_resp = requests.get(
            url=f"{_DISCORD_API_BASE}/users/{user_id}",
            headers=headers,
            timeout=IMAGE_FETCH_TIMEOUT_SECONDS,
        )
        if user_resp.status_code != 200:
            return None
        payload = user_resp.json()
        avatar_hash = payload.get("avatar") if isinstance(payload, dict) else None
        if not isinstance(avatar_hash, str) or not avatar_hash:
            # Default Discord avatars skip character-fusion image edits.
            return None
        return _download_avatar_hash_sync(user_id=user_id, avatar_hash=avatar_hash)
    except Exception as exc:
        # Broad on purpose: best-effort REST avatar fetch falls back cleanly to text-only art.
        logfire.warn(
            "CLI recap avatar fetch failed; falling back to text-only art",
            user_id=user_id,
            error_type=type(exc).__name__,
            _exc_info=exc,
        )
        return None


def _parse_decimal_id(raw_id: object) -> int | None:
    """Parses a decimal Discord snowflake string into an `int`, or returns None."""
    return int(raw_id) if isinstance(raw_id, str) and raw_id.isdecimal() else None


def _fetch_guild_channel_ids_sync(guild_id: int, headers: dict[str, str]) -> list[int]:
    """Fetches non-category channel IDs and active thread IDs for `guild_id` via Discord REST."""
    channel_ids: list[int] = []
    channels_resp = requests.get(
        url=f"{_DISCORD_API_BASE}/guilds/{guild_id}/channels",
        headers=headers,
        timeout=IMAGE_FETCH_TIMEOUT_SECONDS,
    )
    if channels_resp.status_code == 200:
        channels_payload = channels_resp.json()
        if isinstance(channels_payload, list):
            for entry in channels_payload:
                if (
                    not isinstance(entry, dict)
                    or entry.get("type") == _DISCORD_CATEGORY_CHANNEL_TYPE
                ):
                    continue
                cid = _parse_decimal_id(raw_id=entry.get("id"))
                if cid is not None:
                    channel_ids.append(cid)

    threads_resp = requests.get(
        url=f"{_DISCORD_API_BASE}/guilds/{guild_id}/threads/active",
        headers=headers,
        timeout=IMAGE_FETCH_TIMEOUT_SECONDS,
    )
    if threads_resp.status_code == 200:
        threads_payload = threads_resp.json()
        threads_list = (
            threads_payload.get("threads") if isinstance(threads_payload, dict) else None
        )
        if isinstance(threads_list, list):
            for thread in threads_list:
                tid = _parse_decimal_id(
                    raw_id=thread.get("id") if isinstance(thread, dict) else None
                )
                if tid is not None:
                    channel_ids.append(tid)
    return list(dict.fromkeys(channel_ids))


def _fetch_guild_context_sync(
    guild_id: int, token: str, bot_id: int | None, bot_avatar: bytes | None
) -> GuildFetchContext | None:
    """Fetches `GuildFetchContext` via Discord REST endpoints, returning None when inaccessible."""
    headers = {"Authorization": f"Bot {token}"}
    try:
        guild_resp = requests.get(
            url=f"{_DISCORD_API_BASE}/guilds/{guild_id}?with_counts=true",
            headers=headers,
            timeout=IMAGE_FETCH_TIMEOUT_SECONDS,
        )
        if guild_resp.status_code != 200:
            return None
        payload = guild_resp.json()
        if not isinstance(payload, dict):
            return None
        guild_name = str(payload.get("name") or f"Guild {guild_id}")
        raw_count = payload.get("approximate_member_count") or payload.get("member_count") or 0
        member_count = int(raw_count) if isinstance(raw_count, int) and raw_count > 0 else 0
        icon_hash = payload.get("icon")
        guild_icon_bytes = (
            _download_guild_icon_sync(guild_id=guild_id, icon_hash=icon_hash)
            if isinstance(icon_hash, str) and icon_hash
            else None
        )
        channel_ids = _fetch_guild_channel_ids_sync(guild_id=guild_id, headers=headers)
        return GuildFetchContext(
            guild_name=guild_name,
            member_count=member_count,
            channel_ids=channel_ids,
            bot_user_ids=[bot_id] if bot_id is not None else [],
            guild_icon_bytes=guild_icon_bytes,
            bot_avatar_bytes=bot_avatar,
        )
    except Exception as exc:
        # Broad on purpose: inaccessible guild or transient REST error degrades cleanly to None.
        logfire.warn(
            "CLI guild recap context fetch failed",
            guild_id=guild_id,
            error_type=type(exc).__name__,
            _exc_info=exc,
        )
        return None


def _print_prewarm_report(scope_label: str, report: BatchPrewarmReport, dry_run: bool) -> int:
    """Prints a formatted user or guild prewarm report and returns 1 when any target failed."""
    if dry_run:
        console.print(
            f"[bold]Dry run [{scope_label}] for {report.year}[/bold]: "
            f"eligible={report.eligible_count}, skipped_ready={report.skipped_ready}"
        )
        for target_id in report.user_ids:
            console.print(f"  {target_id}")
        return 0
    console.print(
        f"Done [{scope_label}] ({report.year}): eligible={report.eligible_count}, "
        f"skipped_ready={report.skipped_ready}, generated={report.generated}, "
        f"failed={report.failed}, cost=${report.total_cost_usd:.4f}"
    )
    if report.failed_user_ids:
        console.print(f"[red]Failed {scope_label} IDs: {report.failed_user_ids}[/red]")
    return 1 if report.failed > 0 else 0


async def _resolve_cli_bot_identity(dry_run: bool) -> tuple[str | None, int | None, bytes | None]:
    """Loads optional `DISCORD_BOT_TOKEN` and bot identity for non-dry-run prewarm batches."""
    if dry_run:
        return None, None, None
    token = _optional_bot_token()
    if token is None:
        console.print(
            "[yellow]DISCORD_BOT_TOKEN not set; cover artwork will skip avatar fusion "
            "and guild REST lookups will return None.[/yellow]"
        )
        return None, None, None
    bot_id, bot_avatar = await asyncio.to_thread(_fetch_bot_identity_sync, token)
    return token, bot_id, bot_avatar


def _build_cli_orchestrator(  # noqa: PLR0913 -- wires CLI dependencies and REST fetchers
    config_provider: Callable[[], RecapConfig],
    database: RecapDatabase,
    storage: RecapStorage,
    token: str | None,
    bot_id: int | None,
    bot_avatar: bytes | None,
) -> RecapOrchestrator:
    """Constructs a `RecapOrchestrator` wired to REST-based avatar and guild fetchers."""

    async def avatar_fetcher(user_id: int) -> tuple[bytes | None, bytes | None]:
        if token is None:
            return None, None
        user_avatar = await asyncio.to_thread(_fetch_user_avatar_sync, user_id, token)
        return user_avatar, bot_avatar

    async def guild_context_fetcher(guild_id: int) -> GuildFetchContext | None:
        if token is None:
            return None
        return await asyncio.to_thread(
            _fetch_guild_context_sync, guild_id, token, bot_id, bot_avatar
        )

    async def talker_avatar_fetcher(guild_id: int, user_ids: Sequence[int]) -> dict[int, bytes]:
        del guild_id
        if token is None:
            return {}
        fetched: dict[int, bytes] = {}
        for uid in dict.fromkeys(user_ids):
            avatar_bytes = await asyncio.to_thread(_fetch_user_avatar_sync, uid, token)
            if avatar_bytes:
                fetched[uid] = avatar_bytes
        return fetched

    return RecapOrchestrator(
        database=database,
        storage=storage,
        config_provider=config_provider,
        avatar_fetcher=avatar_fetcher,
        guild_context_fetcher=guild_context_fetcher,
        talker_avatar_fetcher=talker_avatar_fetcher,
    )


async def _run_prewarm(args: argparse.Namespace) -> int:
    """Executes the recap prewarm batch for personal and/or guild scopes."""
    ensure_database_upgraded(section="reply")
    config = load_bot_config().global_config.recap
    database = RecapDatabase()
    storage = RecapStorage(root_dir=Path(config.directory))

    run_users = args.scope in {"user", "all"}
    run_guilds = args.scope in {"guild", "all"}
    if args.scope == "user" and args.guild_ids and not args.user_ids:
        run_users = False
        run_guilds = True

    token, bot_id, bot_avatar = await _resolve_cli_bot_identity(dry_run=args.dry_run)
    orchestrator = _build_cli_orchestrator(
        config_provider=lambda: config,
        database=database,
        storage=storage,
        token=token,
        bot_id=bot_id,
        bot_avatar=bot_avatar,
    )
    exclude_ids = [bot_id] if bot_id is not None and not args.user_ids else None
    exit_code = 0
    try:
        if run_users:
            report = await orchestrator.prewarm_all_eligible(
                year=args.year,
                limit=args.limit,
                user_ids=args.user_ids,
                concurrency=args.concurrency,
                dry_run=args.dry_run,
                force=args.force,
                exclude_user_ids=exclude_ids,
            )
            exit_code = max(
                exit_code,
                _print_prewarm_report(scope_label="user", report=report, dry_run=args.dry_run),
            )
        if run_guilds:
            guild_report = await orchestrator.prewarm_eligible_guilds(
                year=args.year,
                limit=args.limit,
                guild_ids=args.guild_ids,
                min_usage=args.min_guild_usage,
                min_active_users=args.min_guild_users,
                concurrency=args.concurrency,
                dry_run=args.dry_run,
                force=args.force,
            )
            exit_code = max(
                exit_code,
                _print_prewarm_report(
                    scope_label="guild", report=guild_report, dry_run=args.dry_run
                ),
            )
        return exit_code
    finally:
        await orchestrator.shutdown()


def main(argv: Sequence[str] | None = None) -> int:
    """Entry point for `uv run prewarm-recaps`."""
    args = _parse_args(argv=argv)
    if args.concurrency is not None and args.concurrency < 1:
        console.print("[red]--concurrency must be >= 1[/red]")
        return 2
    if args.limit is not None and args.limit < 0:
        console.print("[red]--limit must be >= 0[/red]")
        return 2
    if args.min_guild_usage < 0:
        console.print("[red]--min-guild-usage must be >= 0[/red]")
        return 2
    if args.min_guild_users < 1:
        console.print("[red]--min-guild-users must be >= 1[/red]")
        return 2
    return asyncio.run(main=_run_prewarm(args=args))


if __name__ == "__main__":
    raise SystemExit(main())
