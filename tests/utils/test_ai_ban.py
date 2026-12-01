"""Tests for operator AI ban lookup and per-(channel, user) public-notice anti-flood cooldown."""

from types import SimpleNamespace
from typing import TYPE_CHECKING, cast
from pathlib import Path

from discordbot.typings.llm import LLMConfig
from discordbot.utils.ai_ban import (
    BAN_PUBLIC_NOTICE_COOLDOWN_SECONDS,
    BanNoticeCooldown,
    ban_notice_for_user,
    interaction_channel_id,
)
from discordbot.typings.config import clear_bot_config_cache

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
