"""Duck-typed bridge from `gen_reply` to `RecapCogs` via `bot.get_cog`.

Provides best-effort ready-footer lookup and background prewarm triggering without importing
across cog packages so `cogs/recap/` stays optional and removable.
"""

import asyncio
from collections.abc import Callable, Awaitable

import logfire
from nextcord.ext import commands

from discordbot.typings.config import load_bot_config
from discordbot.utils.asyncio_locks import spawn_tracked

_prewarm_tasks: set[asyncio.Task[None]] = set()


def _recap_orchestrator(bot: commands.Bot) -> object | None:
    """Returns the loaded `RecapCogs.recap_orchestrator`, or None when disabled or absent."""
    recap_config = getattr(load_bot_config().global_config, "recap", None)
    if recap_config is None or not recap_config.enabled:
        return None
    get_cog = getattr(bot, "get_cog", None)
    if get_cog is None:
        return None
    cog = get_cog("RecapCogs")
    if cog is None:
        return None
    return getattr(cog, "recap_orchestrator", None)


async def consume_recap_ready_footer(bot: commands.Bot, user_id: int) -> str | None:
    """Returns a formatted `-# 🎁 ...` recap ready footer for `user_id`, or None.

    Best-effort: swallows and logs failures so a recap database issue never affects a reply.

    Args:
        bot (commands.Bot): Discord bot instance holding loaded cogs.
        user_id (int): Discord user id whose ready recap prompt may be shown.
    """
    orchestrator = _recap_orchestrator(bot=bot)
    consume: Callable[..., Awaitable[str | None]] | None = getattr(
        orchestrator, "consume_ready_footer", None
    )
    if consume is None:
        return None
    try:
        line = await consume(user_id=user_id)
    except Exception as exc:
        # Broad on purpose: best-effort recap footer must never fail a delivered QA reply.
        logfire.warn(
            "Failed to check personal recap ready footer",
            user_id=user_id,
            error_type=type(exc).__name__,
            _exc_info=exc,
        )
        return None
    if not line:
        return None
    cleaned = line.strip()
    if not cleaned:
        return None
    return cleaned if cleaned.startswith("-# ") else f"-# 🎁 {cleaned}"


async def _run_prewarm(prewarm: Callable[..., Awaitable[bool]], user_id: int) -> None:
    """Runs `maybe_prewarm_user` in the background, logging any failure at warn."""
    try:
        await prewarm(user_id=user_id)
    except Exception as exc:
        # Broad on purpose: detached background prewarm task must never surface uncaught errors.
        logfire.warn(
            "Background personal recap prewarm check failed",
            user_id=user_id,
            error_type=type(exc).__name__,
            _exc_info=exc,
        )


def trigger_recap_prewarm(bot: commands.Bot, user_id: int) -> None:
    """Schedules a best-effort background recap prewarm check for `user_id` with zero latency.

    Args:
        bot (commands.Bot): Discord bot instance holding loaded cogs.
        user_id (int): Discord user id who just finished a normal QA turn.
    """
    orchestrator = _recap_orchestrator(bot=bot)
    prewarm: Callable[..., Awaitable[bool]] | None = getattr(
        orchestrator, "maybe_prewarm_user", None
    )
    if prewarm is None:
        return
    spawn_tracked(
        coro=_run_prewarm(prewarm=prewarm, user_id=user_id),
        tasks=_prewarm_tasks,
        name=f"recap-prewarm-{user_id}",
    )
