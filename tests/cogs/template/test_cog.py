"""Tests for the template cog."""

from __future__ import annotations

from types import SimpleNamespace
from typing import TYPE_CHECKING

from nextcord import Embed

from discordbot.utils.ai_ban import record_user_restriction
from discordbot.cogs.template.cog import TemplateCogs

from tests.helpers.casting import as_bot, as_message, make_forbidden, make_not_found
from tests.helpers.discord_mocks import FakeUser, FakeInteraction, FakeDiscordMessage
from tests.helpers.logfire_capture import capture_logs

if TYPE_CHECKING:
    import pytest


async def test_template_on_message_and_ping() -> None:
    """Verifies template trigger reactions and ping command response."""
    cog = TemplateCogs(bot=as_bot(fake=SimpleNamespace(latency=0.25)))
    for content, expected_emoji in (("DEBUG", "🤬"), ("可愛捏", "↖️"), ("可爱捏", "↖️")):
        message = FakeDiscordMessage(author=FakeUser(bot=False), content=content)
        await cog.on_message(message=as_message(fake=message))
        assert message.reactions == [expected_emoji]

    bot_message = FakeDiscordMessage(author=FakeUser(bot=True), content="debug")
    await cog.on_message(message=as_message(fake=bot_message))
    assert bot_message.reactions == []

    interaction = FakeInteraction(user=FakeUser(display_name="Alice"))
    await TemplateCogs.ping.callback(cog, interaction)
    embed = interaction.followup.sent[0]["embed"]
    assert isinstance(embed, Embed)
    # 0.25 s reads as 250 ms; a reply that skipped the conversion would show 0.25.
    assert any("250" in str(field.value) for field in embed.fields)


async def test_template_logs_a_refused_reaction_at_warn(monkeypatch: pytest.MonkeyPatch) -> None:
    """A channel that refuses the trigger reaction is a warn with the ids, not an escaped 403."""
    warns = capture_logs(monkeypatch=monkeypatch, level="warn")
    cog = TemplateCogs(bot=as_bot(fake=SimpleNamespace(latency=0.123)))
    message = FakeDiscordMessage(author=FakeUser(bot=False), content="debug")

    async def refuse(emoji: str) -> None:
        """Refuses the reaction the way a channel overwrite does."""
        del emoji
        raise make_forbidden(message="Missing Permissions")

    monkeypatch.setattr(target=message, name="add_reaction", value=refuse)

    await cog.on_message(message=as_message(fake=message))

    assert [fields for _message, fields in warns] == [
        {
            "message_id": message.id,
            "channel_id": message.channel.id,
            "emoji": "🤬",
            "code": 0,
            "error_type": "Forbidden",
        }
    ]


async def test_template_suppresses_not_found_trigger_reaction(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A deleted trigger message is ignored without raising or warning."""
    warns = capture_logs(monkeypatch=monkeypatch, level="warn")
    cog = TemplateCogs(bot=as_bot(fake=SimpleNamespace(latency=0.123)))
    message = FakeDiscordMessage(author=FakeUser(bot=False), content="debug")

    async def gone(emoji: str) -> None:
        del emoji
        raise make_not_found(message="Unknown Message")

    monkeypatch.setattr(target=message, name="add_reaction", value=gone)

    await cog.on_message(message=as_message(fake=message))

    assert warns == []


async def test_template_on_message_skips_banned_users_and_reacts_for_cooldown() -> None:
    """Bot-banned users receive no keyword reactions; AI-only cooldown still gets reactions."""
    await record_user_restriction(
        target_user_id=7301, kind="ban", source="operator", reason="全站封鎖", expires_at=None
    )
    await record_user_restriction(
        target_user_id=7302, kind="cooldown", source="operator", reason="只停 AI", expires_at=None
    )

    cog = TemplateCogs(bot=as_bot(fake=SimpleNamespace(latency=0.25)))
    banned_msg = FakeDiscordMessage(author=FakeUser(user_id=7301, bot=False), content="可愛捏")
    await cog.on_message(message=as_message(fake=banned_msg))
    assert banned_msg.reactions == []

    cooled_msg = FakeDiscordMessage(author=FakeUser(user_id=7302, bot=False), content="可愛捏")
    await cog.on_message(message=as_message(fake=cooled_msg))
    assert cooled_msg.reactions == ["↖️"]
