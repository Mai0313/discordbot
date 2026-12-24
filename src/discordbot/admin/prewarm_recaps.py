"""Operator CLI to batch pre-generate personal annual recaps off-peak.

Usage::

    uv run prewarm-recaps --year 2026
    uv run prewarm-recaps --year 2026 --user-id 1010833712956592200 --force
    uv run prewarm-recaps --year 2026 --limit 20 --concurrency 4 --dry-run
"""

from typing import Final
import asyncio
from pathlib import Path
import argparse
from collections.abc import Sequence

import logfire
from pydantic import ValidationError
import requests
from rich.console import Console

from discordbot.typings.config import DiscordConfig, load_bot_config
from discordbot.utils.timezone import database_now
from discordbot.typings.timeouts import IMAGE_FETCH_TIMEOUT_SECONDS
from discordbot.utils.sqlite_config import ensure_database_upgraded
from discordbot.services.recap.storage import RecapStorage
from discordbot.services.recap.database import RecapDatabase
from discordbot.services.recap.orchestrator import RecapOrchestrator

console = Console()

_DISCORD_API_BASE: Final[str] = "https://discord.com/api/v10"
_DISCORD_CDN_BASE: Final[str] = "https://cdn.discordapp.com"


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parses CLI arguments for `prewarm-recaps`."""
    parser = argparse.ArgumentParser(
        description="Batch pre-generate personal annual recaps off-peak."
    )
    parser.add_argument(
        "--year",
        type=int,
        default=database_now().year,
        help="Target calendar year in Asia/Taipei (default: current year).",
    )
    parser.add_argument(
        "--user-id",
        dest="user_ids",
        action="append",
        type=int,
        default=None,
        help="Specific Discord user ID to generate (repeatable; skips eligibility scan).",
    )
    parser.add_argument(
        "--limit", type=int, default=None, help="Maximum number of eligible users to pre-generate."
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
        help="List target users and current status without calling LLMs or writing files.",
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


async def _run_prewarm(args: argparse.Namespace) -> int:
    """Executes the recap prewarm batch or targeted user generation."""
    ensure_database_upgraded(section="reply")
    config = load_bot_config().global_config.recap
    database = RecapDatabase()
    storage = RecapStorage(root_dir=Path(config.directory))

    token = None if args.dry_run else _optional_bot_token()
    bot_id: int | None = None
    bot_avatar: bytes | None = None
    if not args.dry_run:
        if token is None:
            console.print(
                "[yellow]DISCORD_BOT_TOKEN not set; cover artwork will skip avatar fusion.[/yellow]"
            )
        else:
            bot_id, bot_avatar = await asyncio.to_thread(_fetch_bot_identity_sync, token)

    async def avatar_fetcher(user_id: int) -> tuple[bytes | None, bytes | None]:
        if token is None:
            return None, None
        user_avatar = await asyncio.to_thread(_fetch_user_avatar_sync, user_id, token)
        return user_avatar, bot_avatar

    orchestrator = RecapOrchestrator(
        database=database,
        storage=storage,
        config_provider=lambda: config,
        avatar_fetcher=avatar_fetcher,
    )
    exclude_ids = [bot_id] if bot_id is not None and not args.user_ids else None
    try:
        report = await orchestrator.prewarm_all_eligible(
            year=args.year,
            limit=args.limit,
            user_ids=args.user_ids,
            concurrency=args.concurrency,
            dry_run=args.dry_run,
            force=args.force,
            exclude_user_ids=exclude_ids,
        )
        if args.dry_run:
            console.print(
                f"[bold]Dry run for {report.year}[/bold]: "
                f"eligible={report.eligible_count}, skipped_ready={report.skipped_ready}"
            )
            for user_id in report.user_ids:
                console.print(f"  {user_id}")
            return 0

        console.print(
            f"Done ({report.year}): eligible={report.eligible_count}, "
            f"skipped_ready={report.skipped_ready}, generated={report.generated}, "
            f"failed={report.failed}, cost=${report.total_cost_usd:.4f}"
        )
        if report.failed_user_ids:
            console.print(f"[red]Failed user IDs: {report.failed_user_ids}[/red]")
        return 1 if report.failed > 0 else 0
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
    return asyncio.run(main=_run_prewarm(args=args))


if __name__ == "__main__":
    raise SystemExit(main())
