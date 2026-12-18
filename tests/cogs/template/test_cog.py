"""Tests for the template cog."""

from __future__ import annotations

from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, cast
import asyncio

from nextcord import MessageFlags, ComponentType
from nextcord.ui.view import ViewStore
from nextcord.components import Button as V2Button
from nextcord.components import Section, Container, TextDisplay

from discordbot.utils.ai_ban import record_user_restriction
from discordbot.typings.colors import DISCORD_GREEN
from discordbot.cogs.template.cog import PingView, TemplateCogs

from tests.helpers.casting import (
    as_bot,
    as_message,
    as_interaction,
    make_forbidden,
    make_not_found,
)
from tests.helpers.discord_mocks import FakeUser, FakeInteraction, FakeDiscordMessage
from tests.helpers.logfire_capture import capture_logs

if TYPE_CHECKING:
    import pytest


def _first_container(payload: object) -> Container:
    """Extracts the sole `Container` from a recorded `components` list."""
    components = cast("dict[str, Any]", payload).get("components")
    assert isinstance(components, list)
    assert len(components) == 1
    assert isinstance(components[0], Container)
    return components[0]


def _collect_text(container: Container) -> str:
    """Joins every `TextDisplay.content` inside `container` (including nested `Section`s)."""
    parts: list[str] = []
    for comp in container.components:
        if isinstance(comp, TextDisplay):
            parts.append(comp.content)
        elif isinstance(comp, Section):
            for child in comp.components:
                if isinstance(child, TextDisplay):
                    parts.append(child.content)
    return "\n".join(parts)


async def test_template_on_message_and_ping() -> None:
    """Verifies template trigger reactions and Components V2 `/ping` response with retest button."""
    bot_fake = SimpleNamespace(latency=0.25)
    cog = TemplateCogs(bot=as_bot(fake=bot_fake))
    for content, expected_emoji in (("DEBUG", "🤬"), ("可愛捏", "↖️"), ("可爱捏", "↖️")):
        message = FakeDiscordMessage(author=FakeUser(bot=False), content=content)
        await cog.on_message(message=as_message(fake=message))
        assert message.reactions == [expected_emoji]

    bot_message = FakeDiscordMessage(author=FakeUser(bot=True), content="debug")
    await cog.on_message(message=as_message(fake=bot_message))
    assert bot_message.reactions == []

    interaction = FakeInteraction(user=FakeUser(display_name="Alice"))
    await TemplateCogs.ping.callback(cog, interaction)

    sent = interaction.followup.sent[0]
    flags = sent.get("flags")
    assert isinstance(flags, MessageFlags)
    assert flags.is_components_v2 is True
    container = _first_container(payload=sent)
    assert container.accent_color == DISCORD_GREEN
    text = _collect_text(container=container)
    # 0.25 s reads as 250 ms; a reply that skipped the conversion would show 0.25.
    assert "250" in text
    assert "Gateway 延遲" in text
    assert "API 往返" in text
    assert "Requested by Alice" in text
    view = sent.get("view")
    assert isinstance(view, PingView)
    section = container.components[0]
    assert isinstance(section, Section)
    assert isinstance(section.accessory, V2Button)
    assert section.accessory.label == "🔄 重測"
    assert section.accessory.custom_id == view._retest_button.custom_id

    # Clicking retest through ViewStore re-measures latency and edits in place.
    bot_fake.latency = 0.042
    store = ViewStore(state=cast("Any", SimpleNamespace()))
    store.add_view(view=view, message_id=70001)
    retest_click = FakeInteraction(
        user=FakeUser(display_name="Alice"),
        message=SimpleNamespace(id=70001),
        custom_id=section.accessory.custom_id,
    )
    cast("Any", retest_click)._state = SimpleNamespace()
    cast("Any", retest_click.response)._responded = False
    store.dispatch(
        component_type=ComponentType.button.value,
        custom_id=section.accessory.custom_id,
        interaction=as_interaction(fake=retest_click),
    )
    await asyncio.sleep(delay=0.05)

    assert len(retest_click.edits) == 1
    updated = _first_container(payload=retest_click.edits[0])
    assert "42.0ms" in _collect_text(container=updated)

    # Timeout disables the retest button in place.
    await view.on_timeout()
    assert view._retest_button.disabled is True
    assert len(retest_click.edits) == 2
    timed_out = _first_container(payload=retest_click.edits[-1])
    timed_section = timed_out.components[0]
    assert isinstance(timed_section, Section)
    assert isinstance(timed_section.accessory, V2Button)
    assert timed_section.accessory.disabled is True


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
