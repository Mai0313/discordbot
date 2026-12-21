"""Tests for `ServerSettingsView` V2 button toggles, reset, permission checks, and timeout."""

from types import SimpleNamespace
from typing import Any, cast
import asyncio
from pathlib import Path

import pytest
from nextcord import ButtonStyle, ComponentType
from nextcord.ui import Button
from nextcord.ui.view import ViewStore
from nextcord.components import Button as V2Button
from nextcord.components import Section, ActionRow, Container, TextDisplay

from discordbot.cogs.settings import views as views_module
from discordbot.typings.colors import DISCORD_RED
from discordbot.typings.config import clear_bot_config_cache
from discordbot.cogs.settings.views import ServerSettingsView
from discordbot.utils.expansion_cog import DISCORD_V2_COMPONENT_LIMIT, v2_component_count
from discordbot.utils.server_settings import get_guild_auto_expand, is_auto_expand_enabled

from tests.helpers.casting import as_interaction
from tests.helpers.discord_mocks import FakeInteraction
from tests.helpers.logfire_capture import capture_logs


def _write_local_config(path: Path, body: str) -> None:
    """Writes a throwaway local `config.toml` and clears the process config cache."""
    path.write_text(data=body, encoding="utf-8")
    clear_bot_config_cache()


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


def _v2_buttons(container: Container) -> list[V2Button]:
    """Returns every V2 `Button` inside `container`'s `Section`s and `ActionRow`s."""
    buttons: list[V2Button] = []
    for comp in container.components:
        if isinstance(comp, Section) and isinstance(comp.accessory, V2Button):
            buttons.append(comp.accessory)
        elif isinstance(comp, ActionRow):
            buttons.extend(c for c in comp.components if isinstance(c, V2Button))
    return buttons


async def test_toggle_persists_override_updates_styles_and_reset_restores_defaults() -> None:
    """Pressing a platform button toggles its state in `settings.db`, and Reset clears all overrides."""
    initial = await get_guild_auto_expand(guild_id=77)
    view = ServerSettingsView(guild_id=77, guild_name="測試群", state=initial)
    assert view._platform_buttons["twitter"].style is ButtonStyle.success
    assert view._platform_buttons["twitter"].label == "● 開啟"
    assert view._reset_button.disabled is True

    # Toggle Twitter OFF.
    toggle_off = FakeInteraction(in_guild=True, guild_id=77, administrator=True)
    await view._platform_buttons["twitter"].callback(as_interaction(fake=toggle_off))

    assert toggle_off.response.deferred is True
    assert await is_auto_expand_enabled(guild_id=77, platform="twitter") is False
    assert view._platform_buttons["twitter"].style is ButtonStyle.secondary
    assert view._platform_buttons["twitter"].label == "○ 關閉"
    assert view._reset_button.disabled is False
    assert len(toggle_off.edits) == 1
    off_container = _first_container(payload=toggle_off.edits[0])
    assert "關閉 · 已自訂" in _collect_text(container=off_container)

    # Reset restores all defaults and disables the reset button again.
    reset_click = FakeInteraction(in_guild=True, guild_id=77, administrator=True)
    await view._reset_button.callback(as_interaction(fake=reset_click))

    assert reset_click.response.deferred is True
    assert await is_auto_expand_enabled(guild_id=77, platform="twitter") is True
    assert view._platform_buttons["twitter"].style is ButtonStyle.success
    assert view._platform_buttons["twitter"].label == "● 開啟"
    assert view._reset_button.disabled is True
    assert len(reset_click.edits) == 1
    reset_container = _first_container(payload=reset_click.edits[0])
    assert "開啟 · 預設" in _collect_text(container=reset_container)


async def test_v2_section_button_custom_ids_dispatch_through_view_store() -> None:
    """V2 Section accessory button `custom_id`s match `ViewStore` dispatch entries in nextcord 3.2.0."""
    initial = await get_guild_auto_expand(guild_id=78)
    view = ServerSettingsView(guild_id=78, guild_name="測試群", state=initial)
    container = view.build_container()
    v2_buttons = _v2_buttons(container=container)
    twitter_v2_btn = v2_buttons[0]
    assert twitter_v2_btn.custom_id == view._platform_buttons["twitter"].custom_id

    store = ViewStore(state=cast("Any", SimpleNamespace()))
    store.add_view(view=view, message_id=90001)
    click = FakeInteraction(
        in_guild=True,
        guild_id=78,
        administrator=True,
        message=SimpleNamespace(id=90001),
        custom_id=twitter_v2_btn.custom_id,
    )
    cast("Any", click)._state = SimpleNamespace()
    cast("Any", click.response)._responded = False
    store.dispatch(
        component_type=ComponentType.button.value,
        custom_id=twitter_v2_btn.custom_id,
        interaction=as_interaction(fake=click),
    )
    await asyncio.sleep(delay=0.05)

    assert await is_auto_expand_enabled(guild_id=78, platform="twitter") is False
    assert len(click.edits) == 1


async def test_button_press_rechecks_admin_permission_and_guild() -> None:
    """Revoked admin permissions or mismatched guild ids are refused without touching `settings.db`."""
    initial = await get_guild_auto_expand(guild_id=88)
    view = ServerSettingsView(guild_id=88, guild_name="測試群", state=initial)

    non_admin = FakeInteraction(in_guild=True, guild_id=88, administrator=False)
    await view._platform_buttons["threads"].callback(as_interaction(fake=non_admin))

    assert non_admin.response.deferred is False
    assert len(non_admin.response.sent) == 1
    assert non_admin.response.sent[0].get("ephemeral") is True
    assert _first_container(payload=non_admin.response.sent[0]).accent_color == DISCORD_RED
    assert await is_auto_expand_enabled(guild_id=88, platform="threads") is True

    wrong_guild = FakeInteraction(in_guild=True, guild_id=99, administrator=True)
    await view._reset_button.callback(as_interaction(fake=wrong_guild))

    assert wrong_guild.response.deferred is False
    assert len(wrong_guild.response.sent) == 1
    assert wrong_guild.response.sent[0].get("ephemeral") is True


async def test_button_write_error_logs_and_sends_ephemeral_followup(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A database failure during toggle reports an ephemeral V2 error without mutating view state."""
    errors = capture_logs(monkeypatch=monkeypatch, level="error")

    async def broken_set(**_kwargs: object) -> object:
        raise RuntimeError("disk full")

    monkeypatch.setattr(target=views_module, name="set_auto_expand_override", value=broken_set)
    initial = await get_guild_auto_expand(guild_id=66)
    view = ServerSettingsView(guild_id=66, guild_name="測試群", state=initial)

    click = FakeInteraction(in_guild=True, guild_id=66, administrator=True)
    await view._platform_buttons["douyin"].callback(as_interaction(fake=click))

    assert click.response.deferred is True
    assert click.edits == []
    assert len(click.followup.sent) == 1
    followup = click.followup.sent[0]
    assert followup.get("ephemeral") is True
    assert _first_container(payload=followup).accent_color == DISCORD_RED
    assert view._platform_buttons["douyin"].style is ButtonStyle.success
    assert len(errors) == 1


async def test_custom_application_emoji_from_config_toml_renders_in_section_text(
    bot_config_isolated: Path,
) -> None:
    """Custom Discord Application Emojis configured in `[global.emojis]` render in platform rows."""
    _write_local_config(
        path=bot_config_isolated,
        body='[global.emojis]\nfacebook = "<:facebook:1546179601288396810>"\n',
    )
    initial = await get_guild_auto_expand(guild_id=55)
    view = ServerSettingsView(guild_id=55, guild_name="測試群", state=initial)

    container = view.build_container()
    assert "<:facebook:1546179601288396810>" in _collect_text(container=container)


async def test_timeout_disables_all_buttons_via_bound_origin() -> None:
    """`on_timeout` disables every button in both the view and the V2 container."""
    initial = await get_guild_auto_expand(guild_id=44)
    view = ServerSettingsView(guild_id=44, guild_name="測試群", state=initial)
    origin = FakeInteraction(in_guild=True, guild_id=44, administrator=True)
    view.bind_origin(interaction=as_interaction(fake=origin))

    await view.on_timeout()

    assert all(child.disabled for child in view.children if isinstance(child, Button))
    assert len(origin.edits) == 1
    assert origin.edits[0].get("view") is view
    timed_out_container = _first_container(payload=origin.edits[0])
    assert all(btn.disabled for btn in _v2_buttons(container=timed_out_container))


async def test_reset_button_keeps_symbol_in_label_rather_than_emoji() -> None:
    """Discord rejects non-emoji Unicode arrows like `↺` in `Button.emoji`; keep it in `label`."""
    initial = await get_guild_auto_expand(guild_id=33)
    view = ServerSettingsView(guild_id=33, guild_name="測試群", state=initial)

    assert view._reset_button.emoji is None
    assert view._reset_button.label == "↺ 全部恢復預設"


async def test_reset_write_error_logs_and_sends_ephemeral_followup(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A database failure during reset reports an ephemeral V2 error without mutating view state."""
    errors = capture_logs(monkeypatch=monkeypatch, level="error")
    await views_module.set_auto_expand_override(guild_id=67, platform="twitter", enabled=False)
    initial = await get_guild_auto_expand(guild_id=67)
    view = ServerSettingsView(guild_id=67, guild_name="測試群", state=initial)

    async def broken_reset(guild_id: int) -> object:
        del guild_id
        raise RuntimeError("disk full")

    monkeypatch.setattr(
        target=views_module, name="reset_auto_expand_overrides", value=broken_reset
    )
    click = FakeInteraction(in_guild=True, guild_id=67, administrator=True)
    await view._reset_button.callback(as_interaction(fake=click))

    assert click.response.deferred is True
    assert click.edits == []
    assert len(click.followup.sent) == 1
    assert click.followup.sent[0].get("ephemeral") is True
    assert _first_container(payload=click.followup.sent[0]).accent_color == DISCORD_RED
    assert view._reset_button.disabled is False
    assert len(errors) == 1


async def test_toggle_arriving_after_timeout_does_not_reenable_buttons(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Serialized locking ensures `on_timeout` leaves buttons disabled even across in-flight presses."""
    initial = await get_guild_auto_expand(guild_id=45)
    view = ServerSettingsView(guild_id=45, guild_name="測試群", state=initial)
    origin = FakeInteraction(in_guild=True, guild_id=45, administrator=True)
    view.bind_origin(interaction=as_interaction(fake=origin))

    entered_write = asyncio.Event()
    release_write = asyncio.Event()
    real_set = views_module.set_auto_expand_override

    async def slow_set(guild_id: int, platform: str, enabled: bool) -> object:
        entered_write.set()
        await release_write.wait()
        return await real_set(guild_id=guild_id, platform=platform, enabled=enabled)  # ty: ignore[invalid-argument-type]

    monkeypatch.setattr(target=views_module, name="set_auto_expand_override", value=slow_set)

    click = FakeInteraction(in_guild=True, guild_id=45, administrator=True)
    toggle_task = asyncio.create_task(
        view._platform_buttons["twitter"].callback(as_interaction(fake=click))
    )
    await entered_write.wait()
    timeout_task = asyncio.create_task(view.on_timeout())
    await asyncio.sleep(0)
    release_write.set()
    await asyncio.gather(toggle_task, timeout_task)

    assert all(child.disabled for child in view.children if isinstance(child, Button))

    # Any late click after timeout is ignored without editing or writing.
    late_click = FakeInteraction(in_guild=True, guild_id=45, administrator=True)
    await view._platform_buttons["threads"].callback(as_interaction(fake=late_click))
    assert late_click.edits == []
    assert await is_auto_expand_enabled(guild_id=45, platform="threads") is True


async def test_xiaohongshu_toggle_persists_and_stays_under_component_limit() -> None:
    """All seven platform toggles (including Xiaohongshu and TikTok) register cleanly and persist overrides."""
    initial = await get_guild_auto_expand(guild_id=79)
    view = ServerSettingsView(guild_id=79, guild_name="測試群", state=initial)
    container = view.build_container()
    assert "📕 **小紅書**" in _collect_text(container=container)
    assert len(view._platform_buttons) == 7
    assert v2_component_count(components=[container]) <= DISCORD_V2_COMPONENT_LIMIT

    click = FakeInteraction(in_guild=True, guild_id=79, administrator=True)
    await view._platform_buttons["xiaohongshu"].callback(as_interaction(fake=click))

    assert await is_auto_expand_enabled(guild_id=79, platform="xiaohongshu") is False
    assert view._platform_buttons["xiaohongshu"].label == "○ 關閉"
    assert view._platform_buttons["xiaohongshu"].style is ButtonStyle.secondary


async def test_tiktok_toggle_persists_and_stays_under_component_limit() -> None:
    """TikTok renders in `/settings` within Discord's 40-component V2 limit and persists overrides."""
    initial = await get_guild_auto_expand(guild_id=80)
    view = ServerSettingsView(guild_id=80, guild_name="測試群", state=initial)
    container = view.build_container()
    assert "🎶 **TikTok**" in _collect_text(container=container)
    assert v2_component_count(components=[container]) == 28
    assert v2_component_count(components=[container]) <= DISCORD_V2_COMPONENT_LIMIT

    click = FakeInteraction(in_guild=True, guild_id=80, administrator=True)
    await view._platform_buttons["tiktok"].callback(as_interaction(fake=click))

    assert await is_auto_expand_enabled(guild_id=80, platform="tiktok") is False
    assert view._platform_buttons["tiktok"].label == "○ 關閉"
    assert view._platform_buttons["tiktok"].style is ButtonStyle.secondary
