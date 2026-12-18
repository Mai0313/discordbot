"""Operator CLI to sync or replace procedural playing-card Discord Application Emojis.

Usage::

    uv run sync-card-emojis
    uv run sync-card-emojis --replace
"""

import asyncio
import argparse
from collections.abc import Sequence

import nextcord
from pydantic import ValidationError
from rich.console import Console

from discordbot.typings.config import DiscordConfig
from discordbot.cogs.games.card_emojis import (
    ALL_CARD_EMOJI_NAMES,
    CardEmojiSyncResult,
    sync_application_card_emojis,
)

console = Console()


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parses CLI arguments for `sync-card-emojis`."""
    parser = argparse.ArgumentParser(
        description="Sync the 53 procedural playing-card Discord Application Emojis."
    )
    parser.add_argument(
        "--replace",
        action="store_true",
        help="Delete and re-upload all 53 card Application Emojis.",
    )
    return parser.parse_args(args=argv)


async def _run_sync(token: str, replace: bool) -> CardEmojiSyncResult:
    """Logs in over Discord REST without opening a gateway socket and syncs card emojis."""
    client = nextcord.Client(intents=nextcord.Intents.none())
    try:
        await client.login(token=token)
        app_info = await client.application_info()
        # nextcord only populates `application_id` automatically after gateway READY.
        client._connection.application_id = app_info.id  # noqa: SLF001
        return await sync_application_card_emojis(bot=client, replace=replace)
    finally:
        await client.close()


def main(argv: Sequence[str] | None = None) -> int:
    """Entry point for `uv run sync-card-emojis`."""
    args = _parse_args(argv=argv)
    try:
        token = DiscordConfig().discord_bot_token
    except ValidationError:
        console.print("[red]DISCORD_BOT_TOKEN is required to sync Application Emojis.[/red]")
        return 1
    if not token:
        console.print("[red]DISCORD_BOT_TOKEN is required to sync Application Emojis.[/red]")
        return 1
    action = "Replacing" if args.replace else "Syncing"
    console.print(f"{action} {len(ALL_CARD_EMOJI_NAMES)} card Application Emojis...")
    result = asyncio.run(_run_sync(token=token, replace=args.replace))
    console.print(
        f"Done: cached={result.cached}, uploaded={result.uploaded}, "
        f"deleted={result.deleted}, failed={result.failed}"
    )
    return 1 if result.failed > 0 else 0


if __name__ == "__main__":
    raise SystemExit(main())
