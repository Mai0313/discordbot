"""Tests for `/settings` slash command authorization, context checks, and setup."""

from typing import Any, cast

import pytest
from nextcord.components import Button as V2Button
from nextcord.components import Section, ActionRow, Container, TextDisplay

from discordbot.cogs.settings import cog as settings_cog_module
from discordbot.typings.colors import DISCORD_RED, NEUTRAL_BLUE, DISCORD_YELLOW
from discordbot.cogs.settings.cog import SettingsCogs, setup
from discordbot.cogs.settings.views import ServerSettingsView
from discordbot.utils.server_settings import set_auto_expand_override

from tests.helpers.casting import as_interaction
from tests.helpers.discord_mocks import FakeInteraction, stub_bot
from tests.helpers.logfire_capture import capture_logs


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


def _count_components(payload: dict[str, Any]) -> int:
    """Recursively counts every component node in a serialized Discord V2 payload."""
    total = 1
    for child in payload.get("components", []):
        total += _count_components(payload=child)
    accessory = payload.get("accessory")
    if isinstance(accessory, dict):
        total += _count_components(payload=accessory)
    return total


def _first_container(payload: object) -> Container:
    """Extracts the sole `Container` from a recorded `components` list."""
    components = cast("dict[str, Any]", payload).get("components")
    assert isinstance(components, list)
    assert len(components) == 1
    assert isinstance(components[0], Container)
    return components[0]


async def test_settings_refuses_dm_with_ephemeral_notice() -> None:
    """In DMs (`guild` and `guild_id` both None), `/settings` refuses ephemerally."""
    cog = SettingsCogs(bot=stub_bot())
    interaction = FakeInteraction(in_guild=False, administrator=True)

    await cog.settings.callback(cog, as_interaction(fake=interaction))

    assert interaction.response.deferred is False
    assert len(interaction.response.sent) == 1
    sent = interaction.response.sent[0]
    assert sent.get("ephemeral") is True
    container = _first_container(payload=sent)
    assert container.accent_color == DISCORD_YELLOW
    assert "私訊" in _collect_text(container=container)


async def test_settings_refuses_unjoined_guild_with_distinct_notice() -> None:
    """In a user-installed unjoined guild (`guild` None, `guild_id` set), `/settings` explains why."""
    cog = SettingsCogs(bot=stub_bot())
    interaction = FakeInteraction(in_guild=False, administrator=True)
    interaction.guild_id = 555

    await cog.settings.callback(cog, as_interaction(fake=interaction))

    assert len(interaction.response.sent) == 1
    sent = interaction.response.sent[0]
    assert sent.get("ephemeral") is True
    container = _first_container(payload=sent)
    assert container.accent_color == DISCORD_YELLOW
    assert "沒有被加進這個伺服器" in _collect_text(container=container)


async def test_settings_refuses_non_admin_member() -> None:
    """Members without Discord's Administrator permission receive an ephemeral red refusal."""
    cog = SettingsCogs(bot=stub_bot())
    interaction = FakeInteraction(in_guild=True, guild_id=100, administrator=False)

    await cog.settings.callback(cog, as_interaction(fake=interaction))

    assert interaction.response.deferred is False
    assert len(interaction.response.sent) == 1
    sent = interaction.response.sent[0]
    assert sent.get("ephemeral") is True
    container = _first_container(payload=sent)
    assert container.accent_color == DISCORD_RED
    assert "管理員" in _collect_text(container=container)


async def test_settings_opens_ephemeral_panel_for_server_admin() -> None:
    """Server admins get an ephemeral V2 panel showing current effective states and overrides."""
    await set_auto_expand_override(guild_id=100, platform="twitter", enabled=False)
    cog = SettingsCogs(bot=stub_bot())
    interaction = FakeInteraction(
        in_guild=True, guild_id=100, guild_name="破貓測試群", administrator=True
    )

    await cog.settings.callback(cog, as_interaction(fake=interaction))

    assert interaction.response.deferred is True
    assert interaction.response.deferred_ephemeral is True
    assert len(interaction.edits) == 1
    edit = interaction.edits[0]
    container = _first_container(payload=edit)
    assert container.accent_color == NEUTRAL_BLUE
    text = _collect_text(container=container)
    assert "Twitter / X" in text
    assert "小紅書" in text
    assert "TikTok" in text
    assert "關閉 · 已自訂" in text
    assert "破貓測試群" in text
    assert "已自訂 1 項" in text
    sections = [c for c in container.components if isinstance(c, Section)]
    assert len(sections) == 7
    assert isinstance(sections[0].accessory, V2Button)
    assert sections[0].accessory.label == "○ 關閉"
    action_rows = [c for c in container.components if isinstance(c, ActionRow)]
    assert len(action_rows) == 1
    assert _count_components(payload=cast("dict[str, Any]", container.to_dict())) <= 40
    view = edit.get("view")
    assert isinstance(view, ServerSettingsView)
    assert view._origin is interaction


async def test_settings_reports_load_error_cleanly(monkeypatch: pytest.MonkeyPatch) -> None:
    """Database failures during initial load log at error and edit with a red V2 error container."""
    errors = capture_logs(monkeypatch=monkeypatch, level="error")

    async def broken_load(guild_id: int) -> object:
        del guild_id
        raise RuntimeError("settings.db unavailable")

    monkeypatch.setattr(
        target=settings_cog_module, name="get_guild_auto_expand", value=broken_load
    )
    cog = SettingsCogs(bot=stub_bot())
    interaction = FakeInteraction(in_guild=True, guild_id=100, administrator=True)

    await cog.settings.callback(cog, as_interaction(fake=interaction))

    assert interaction.response.deferred is True
    assert len(interaction.edits) == 1
    container = _first_container(payload=interaction.edits[0])
    assert container.accent_color == DISCORD_RED
    assert interaction.edits[0].get("view") is None
    assert len(errors) == 1


def test_setup_upgrades_settings_db_and_registers_cog(monkeypatch: pytest.MonkeyPatch) -> None:
    """`setup` upgrades the `settings` Alembic section and attaches `SettingsCogs`."""
    upgraded: list[str] = []
    added: list[object] = []

    def record_upgrade(section: str) -> None:
        upgraded.append(section)

    monkeypatch.setattr(
        target=settings_cog_module, name="ensure_database_upgraded", value=record_upgrade
    )
    bot = stub_bot()
    bot.add_cog = lambda cog, **_kwargs: added.append(cog)

    setup(bot=bot)

    assert upgraded == ["settings"]
    assert len(added) == 1
    assert isinstance(added[0], SettingsCogs)
