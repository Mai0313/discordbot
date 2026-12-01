"""Operator AI ban checks and per-(channel, user) public-notice anti-flood cooldown."""

from time import monotonic
from typing import Any, Final

import logfire
from nextcord import Interaction, AllowedMentions
from pydantic import Field, BaseModel, PrivateAttr
from nextcord.ext import commands

from discordbot.utils.lru import BoundedLRU
from discordbot.typings.llm import LLMConfig
from discordbot.typings.config import load_bot_config

BAN_PUBLIC_NOTICE_COOLDOWN_SECONDS: Final[float] = 300.0
BAN_NOTICE_CACHE_MAX_ENTRIES: Final[int] = 4096


class BanNoticeCooldown(BaseModel):
    """Per-(channel, user) cooldown throttling public ban notices to prevent channel flooding."""

    cooldown_seconds: float = Field(
        default=BAN_PUBLIC_NOTICE_COOLDOWN_SECONDS,
        gt=0.0,
        description="Minimum seconds between public ban notices for the same `(channel_id, user_id)`.",
    )
    max_entries: int = Field(
        default=BAN_NOTICE_CACHE_MAX_ENTRIES,
        ge=1,
        description="Maximum `(channel_id, user_id)` pairs retained in the LRU cache.",
    )
    _last_public_notice: BoundedLRU[tuple[int, int], float] = PrivateAttr()

    def model_post_init(self, context: object, /) -> None:
        """Initializes the bounded LRU backing the cooldown table."""
        del context
        self._last_public_notice = BoundedLRU(max_entries=self.max_entries)

    def allow_public_notice(self, channel_id: int, user_id: int, now: float | None = None) -> bool:
        """Returns whether a public ban notice may post now, recording the timestamp when allowed.

        Args:
            channel_id (int): Discord channel or DM ID where the notice would be posted.
            user_id (int): Banned Discord user ID triggering the check.
            now (float | None): Monotonic clock reading; defaults to `time.monotonic()`.
        """
        current = monotonic() if now is None else now
        key = (channel_id, user_id)
        previous = self._last_public_notice.peek(key=key)
        if previous is not None and (current - previous) < self.cooldown_seconds:
            return False
        self._last_public_notice.set(key=key, value=current)
        return True

    def clear(self) -> None:
        """Removes all recorded cooldown entries."""
        self._last_public_notice.clear()


_public_notice_cooldown = BanNoticeCooldown()


def allow_public_ban_notice(channel_id: int, user_id: int, now: float | None = None) -> bool:
    """Checks the shared per-(channel, user) anti-flood window for a public ban notice.

    Args:
        channel_id (int): Discord channel or DM ID where the notice would be posted.
        user_id (int): Banned Discord user ID.
        now (float | None): Optional monotonic clock reading for deterministic tests.
    """
    return _public_notice_cooldown.allow_public_notice(
        channel_id=channel_id, user_id=user_id, now=now
    )


def reset_ban_notice_cooldown() -> None:
    """Clears the process-wide public ban-notice cooldown table."""
    _public_notice_cooldown.clear()


def ban_notice_for_user(user_id: int, config: LLMConfig | None = None) -> str | None:
    """Returns the ban notice text if `user_id` is banned, else None.

    Reads `config` when provided, or the live `[global.reply]` section from `load_bot_config()`.

    Args:
        user_id (int): Discord user ID to check.
        config (LLMConfig | None): Optional runtime LLM config; defaults to `load_bot_config()`.
    """
    if config is not None:
        return config.banned_user_notice if user_id in config.banned_user_ids else None
    reply = load_bot_config().global_config.reply
    return reply.banned_user_notice if user_id in reply.banned_user_ids else None


def interaction_channel_id(interaction: Interaction[Any]) -> int:
    """Returns the best available channel ID for `interaction`, or 0 when absent."""
    if interaction.channel_id is not None:
        return interaction.channel_id
    if interaction.channel is not None:
        return interaction.channel.id
    return 0


async def reject_banned_slash_interaction(
    interaction: Interaction[commands.Bot], config: LLMConfig, log_event: str
) -> bool:
    """Refuses a banned user's slash invocation before `defer()`, returning True when blocked.

    Sends the notice publicly outside the per-(channel, user) anti-flood window and ephemerally
    inside it.

    Args:
        interaction (Interaction[commands.Bot]): Incoming slash command interaction.
        config (LLMConfig): Runtime LLM config carrying the ban list and notice text.
        log_event (str): Structured `logfire.info` event message identifying the entry point.
    """
    user = interaction.user
    if user is None:
        return False
    notice = ban_notice_for_user(user_id=user.id, config=config)
    if notice is None:
        return False
    channel_id = interaction_channel_id(interaction=interaction)
    is_public = allow_public_ban_notice(channel_id=channel_id, user_id=user.id)
    logfire.info(
        log_event,
        user_id=user.id,
        user_name=user.name,
        display_name=user.display_name,
        channel_id=channel_id,
        guild_id=interaction.guild_id,
        ephemeral=not is_public,
    )
    await interaction.response.send_message(
        content=notice, ephemeral=not is_public, allowed_mentions=AllowedMentions.none()
    )
    return True
