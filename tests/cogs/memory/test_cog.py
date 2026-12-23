"""Tests for the `/memory` commands."""

import time
from types import SimpleNamespace
import asyncio
from pathlib import Path
from datetime import UTC, datetime, timedelta
import contextlib
import subprocess

import pytest
from nextcord import Embed, Locale, InteractionContextType
from sqlalchemy import select
from nextcord.components import Button as ComponentButton
from nextcord.components import (
    Section,
    Component,
    Container,
    Separator,
    TextDisplay,
    resolve_component,
)

from discordbot.typings.llm import LLMConfig
from discordbot.utils.ai_ban import AccessDenialRow, record_user_restriction
from discordbot.typings.colors import DISCORD_RED, DISCORD_GREEN, DISCORD_YELLOW
from discordbot.typings.config import CooldownConfig
from discordbot.cogs.memory.cog import MemoryCogs, _catchup_boundary
from discordbot.services.memory import pipeline, regeneration, consolidation
from discordbot.cogs.memory.views import (
    V2_MESSAGE_TEXT_LIMIT,
    MemoryPagesView,
    MemoryClearConfirmView,
    compartment_label,
    memory_footer_text,
)
from discordbot.cogs.gen_reply.cog import ReplyGeneratorCogs
from discordbot.utils.sqlite_config import open_reply_session
from discordbot.services.memory.store import (
    DM_COMPARTMENT,
    GLOBAL_COMPARTMENT,
    user_scope,
    write_fact,
    write_tone,
    append_detail,
    append_raw_entry,
)
from discordbot.services.memory.prompts import PHASE2_PROMPT, PHASE2_COMPACTION_BLOCK
from discordbot.services.memory.git_history import memory_git

from tests.helpers.memory import FakeMemoryClient, make_memory_cog
from tests.helpers.casting import as_bot, as_message, as_interaction
from tests.helpers.user_memory import (
    USER_ID,
    USER_SCOPE,
    _GUILD_222,
    DETAIL_EVIDENCE,
    _memory_text,
    _stored_fact,
)
from tests.helpers.discord_mocks import FakeUser, DiscordPayload, FakeInteraction, stub_bot
from tests.helpers.server_memory import GUILD_ID, SERVER_SCOPE, _server_fact


def _interaction() -> FakeInteraction:
    """Builds an interaction invoked by the test user."""
    return FakeInteraction(user=FakeUser(user_id=USER_ID))


def _dm_interaction() -> FakeInteraction:
    """Builds an interaction invoked by the test user in their DM with the bot."""
    return FakeInteraction(
        user=FakeUser(user_id=USER_ID), in_guild=False, context=InteractionContextType.bot_dm
    )


def _v2_container(payload: DiscordPayload) -> Container:
    """Asserts a Components V2 response payload with no legacy `content`/`embed` and returns its container."""
    assert "content" not in payload
    assert "embed" not in payload
    assert "embeds" not in payload
    flags = payload.get("flags")
    assert flags is not None
    assert flags.is_components_v2 is True
    components = payload.get("components")
    if components is not None:
        assert len(components) == 1
        container = components[0]
        assert isinstance(container, Container)
        return container
    view = payload.get("view")
    assert isinstance(view, (MemoryPagesView, MemoryClearConfirmView))
    return view.build_container()


def _container_texts(container: Container) -> list[str]:
    """Returns all `TextDisplay.content` strings inside `container` in order."""
    texts: list[str] = []
    for child in container.components:
        if isinstance(child, TextDisplay):
            texts.append(child.content)
        elif isinstance(child, Section):
            texts.extend(
                text_child.content
                for text_child in child.components
                if isinstance(text_child, TextDisplay)
            )
    return texts


def _body_texts(container: Container) -> list[str]:
    """Returns the body `TextDisplay` contents of a memory page (excluding header and footer)."""
    texts = _container_texts(container=container)
    return texts[1:-1] if len(texts) >= 3 else texts[1:]


async def test_memory_show_displays_stored_memory() -> None:
    """The owner's view leads each compartment with who can see it, then its facts."""
    write_fact(scope=USER_SCOPE, fact=_stored_fact(section="profile", text="愛開玩笑"))
    cog = make_memory_cog()
    interaction = _interaction()
    await MemoryCogs.memory_show.callback(cog, as_interaction(fake=interaction))
    sent = interaction.response.sent[-1]
    assert sent["ephemeral"] is True
    container = _v2_container(payload=sent)
    body = "\n\n".join(_body_texts(container=container))
    assert "愛開玩笑" in body
    # Provenance is the directory now, so showing it is free and tells the owner exactly
    # where each thing they told the bot can come back up.
    assert body.startswith(f"# {compartment_label(compartment=GLOBAL_COMPARTMENT, bot=cog.bot)}")
    # A memory that fits one page keeps the original no-view behavior.
    assert "view" not in sent


async def test_memory_show_separates_a_guild_compartment_from_the_shared_one() -> None:
    """A fact locked to one server is shown in its own block separated by a `Separator`."""
    write_fact(scope=USER_SCOPE, fact=_stored_fact(text="全域事實"))
    write_fact(
        scope=USER_SCOPE,
        fact=_stored_fact(fact_id="1" * 16, compartment=_GUILD_222, text="本群事實"),
    )
    cog = make_memory_cog()
    interaction = FakeInteraction(user=FakeUser(user_id=USER_ID), guild_id=222)
    await MemoryCogs.memory_show.callback(cog, as_interaction(fake=interaction))
    container = _v2_container(payload=interaction.response.sent[-1])
    bodies = _body_texts(container=container)
    shared = f"# {compartment_label(compartment=GLOBAL_COMPARTMENT, bot=cog.bot)}"
    guild = f"# {compartment_label(compartment=_GUILD_222, bot=cog.bot)}"
    assert len(bodies) == 2
    assert bodies[0].startswith(shared)
    assert "全域事實" in bodies[0]
    assert bodies[1].startswith(guild)
    assert "本群事實" in bodies[1]
    # Header divider + inter-compartment divider + footer divider = 3 separators.
    assert sum(isinstance(child, Separator) for child in container.components) == 3


@pytest.mark.parametrize(
    ("guild_id", "context", "expected"),
    [
        (222, InteractionContextType.guild, {"共用語氣", "全域事實", "本群事實"}),
        (333, InteractionContextType.guild, {"共用語氣", "全域事實"}),
        (
            None,
            InteractionContextType.bot_dm,
            {"共用語氣", "全域事實", "本群事實", "私訊事實", "私訊語氣"},
        ),
        (None, InteractionContextType.private_channel, {"共用語氣", "全域事實"}),
    ],
    ids=["same-guild", "other-guild", "bot-dm", "private-channel"],
)
async def test_memory_show_lists_only_what_a_reply_there_would_read(
    guild_id: int | None, context: InteractionContextType, expected: set[str]
) -> None:
    """Memory held for another place stays out of the view, DM-only tone included."""
    write_tone(scope=USER_SCOPE, content="## 語氣偏好\n* 共用語氣")
    write_tone(scope=USER_SCOPE, content="## 語氣偏好\n* 私訊語氣", dm=True)
    for fact_id, compartment, text in (
        ("1" * 16, GLOBAL_COMPARTMENT, "全域事實"),
        ("2" * 16, _GUILD_222, "本群事實"),
        ("3" * 16, DM_COMPARTMENT, "私訊事實"),
    ):
        write_fact(
            scope=USER_SCOPE,
            fact=_stored_fact(fact_id=fact_id, compartment=compartment, text=text),
        )
    interaction = FakeInteraction(
        user=FakeUser(user_id=USER_ID),
        in_guild=guild_id is not None,
        guild_id=guild_id or 0,
        context=context,
    )
    await MemoryCogs.memory_show.callback(make_memory_cog(), as_interaction(fake=interaction))
    body = "\n".join(_body_texts(container=_v2_container(payload=interaction.response.sent[-1])))
    everything = {"共用語氣", "全域事實", "本群事實", "私訊事實", "私訊語氣"}
    assert {text for text in everything if text in body} == expected


async def test_memory_show_paginates_oversized_memory() -> None:
    for index in range(80):
        write_fact(
            scope=USER_SCOPE,
            fact=_stored_fact(fact_id=f"{index:016x}", text=f"記憶條目 {index} " + "內" * 80),
        )
    cog = make_memory_cog()
    interaction = _interaction()
    await MemoryCogs.memory_show.callback(cog, as_interaction(fake=interaction))
    sent = interaction.response.sent[-1]
    assert sent["ephemeral"] is True
    view = sent["view"]
    assert isinstance(view, MemoryPagesView)
    assert len(view.pages) > 1
    container = _v2_container(payload=sent)
    texts = _container_texts(container=container)
    assert sum(len(text) for text in texts) <= V2_MESSAGE_TEXT_LIMIT
    assert texts[1].startswith(
        f"# {compartment_label(compartment=GLOBAL_COMPARTMENT, bot=cog.bot)}"
    )
    assert f"第 1 / {len(view.pages)} 頁" in texts[0]
    assert texts[-1] == f"-# {memory_footer_text(pending_count=0)}"


async def test_memory_show_handles_empty_memory() -> None:
    cog = make_memory_cog()
    interaction = _interaction()
    await MemoryCogs.memory_show.callback(cog, as_interaction(fake=interaction))
    sent = interaction.response.sent[-1]
    assert sent["ephemeral"] is True
    assert "view" not in sent
    container = _v2_container(payload=sent)
    texts = _container_texts(container=container)
    assert len(texts) >= 2
    # A placeholder, not a compartment rendered empty.
    assert not texts[1].startswith("#")


def _record_schedules(
    monkeypatch: pytest.MonkeyPatch, scheduled: bool = True
) -> dict[str, object]:
    """Stands in for the cog's rebuild scheduler; returns what a call handed it, if any."""
    calls: dict[str, object] = {}

    def fake_schedule(scope: str, writer: object, identity: str) -> bool:
        calls.update(scope=scope, writer=writer, identity=identity)
        return scheduled

    monkeypatch.setattr("discordbot.cogs.memory.cog.schedule_memory_regeneration", fake_schedule)
    return calls


async def test_memory_regenerate_command_schedules_in_background(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cog = make_memory_cog()
    writer_sentinel = object()
    monkeypatch.setattr(type(cog), "memory_writer", property(lambda _self: writer_sentinel))
    # Evidence must exist or the command short-circuits before scheduling.
    append_detail(scope=USER_SCOPE, text=DETAIL_EVIDENCE)
    descriptions: list[str] = []
    for scheduled in (True, False):
        calls = _record_schedules(monkeypatch=monkeypatch, scheduled=scheduled)
        interaction = _interaction()
        await MemoryCogs.memory_regenerate.callback(cog, as_interaction(fake=interaction))

        # The command replies immediately and never blocks on the rebuild, so it
        # neither defers nor uses a followup.
        assert interaction.response.deferred is False
        assert interaction.followup.sent == []
        sent = interaction.response.sent[-1]
        assert sent["ephemeral"] is True
        container = _v2_container(payload=sent)
        assert container.accent_color == (DISCORD_GREEN if scheduled else DISCORD_YELLOW)
        descriptions.append(_container_texts(container=container)[1])
        assert calls["scope"] == USER_SCOPE
        assert calls["writer"] is writer_sentinel
        assert calls["identity"] == f"Alice (alice) [id: {USER_ID}]"
    # A rebuild already running is not reported as a newly scheduled one.
    assert descriptions[0] != descriptions[1]


async def test_memory_regenerate_command_rebuilds_under_the_per_user_prompt(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The command rebuilds only the caller's own scope, so only the per-user prompt runs."""
    cog = make_memory_cog()
    fake_client = FakeMemoryClient()
    monkeypatch.setitem(cog.__dict__, "client", fake_client)
    append_detail(scope=USER_SCOPE, text=DETAIL_EVIDENCE)

    await MemoryCogs.memory_regenerate.callback(cog, as_interaction(fake=_interaction()))
    task = regeneration._regeneration_tasks.get(key=USER_SCOPE)
    assert task is not None
    await task

    rebuilt = {
        instructions.removesuffix(PHASE2_COMPACTION_BLOCK)
        for instructions in fake_client.responses.parse_instructions
    }
    assert rebuilt == {PHASE2_PROMPT}


async def test_memory_regenerate_without_a_proxy_key_answers_the_command(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The writer's client is first built here, and the SDK refuses it without a key."""
    cog = make_memory_cog()
    cog.config = LLMConfig.model_construct()
    calls = _record_schedules(monkeypatch=monkeypatch)
    append_detail(scope=USER_SCOPE, text=DETAIL_EVIDENCE)
    interaction = _interaction()

    await MemoryCogs.memory_regenerate.callback(cog, as_interaction(fake=interaction))

    assert calls == {}
    sent = interaction.response.sent[-1]
    assert sent["ephemeral"] is True
    container = _v2_container(payload=sent)
    assert container.accent_color == DISCORD_RED
    assert _container_texts(container=container)[-1] == "-# OpenAIError"


async def test_memory_regenerate_command_reports_no_evidence(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cog = make_memory_cog()
    # A writer in place, so only the evidence check can stop the command.
    monkeypatch.setattr(type(cog), "memory_writer", property(lambda _self: object()))
    calls = _record_schedules(monkeypatch=monkeypatch)
    # No raw or detail evidence exists for this scope.
    interaction = _interaction()
    await MemoryCogs.memory_regenerate.callback(cog, as_interaction(fake=interaction))

    # Without evidence the background task would no-op, so nothing is scheduled
    # and the user is told there is nothing to rebuild yet.
    assert calls == {}
    assert interaction.response.deferred is False
    sent = interaction.response.sent[-1]
    assert sent["ephemeral"] is True
    container = _v2_container(payload=sent)
    assert container.accent_color == DISCORD_YELLOW
    notice = _container_texts(container=container)[1]
    assert "歷史記憶筆記" in notice
    assert "觀察" not in notice
    zh_desc = (MemoryCogs.memory_regenerate.description_localizations or {}).get(Locale.zh_TW, "")
    assert "歷史記憶筆記" in zh_desc
    assert "觀察" not in zh_desc


async def test_memory_regenerate_command_blocked_by_cooldown(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cog = make_memory_cog()
    # Evidence and a writer in place, so only the cooldown can stop the command.
    monkeypatch.setattr(type(cog), "memory_writer", property(lambda _self: object()))
    append_detail(scope=USER_SCOPE, text=DETAIL_EVIDENCE)
    regeneration._last_regeneration[USER_SCOPE] = time.monotonic()
    calls = _record_schedules(monkeypatch=monkeypatch)
    interaction = _interaction()
    await MemoryCogs.memory_regenerate.callback(cog, as_interaction(fake=interaction))

    # Rejected up front: nothing scheduled, no defer, just the ephemeral notice.
    assert calls == {}
    assert interaction.response.deferred is False
    assert interaction.followup.sent == []
    sent = interaction.response.sent[-1]
    assert sent["ephemeral"] is True
    assert _v2_container(payload=sent).accent_color == DISCORD_YELLOW


async def test_memory_show_reports_pending_observations_before_first_consolidation() -> None:
    for index in range(3):
        append_raw_entry(scope=USER_SCOPE, entry_text=f"偏好訊號:\n- 第 {index} 筆觀察")
    cog = make_memory_cog()
    interaction = _interaction()
    await MemoryCogs.memory_show.callback(cog, as_interaction(fake=interaction))
    pending_text = _container_texts(
        container=_v2_container(payload=interaction.response.sent[-1])
    )[1]
    assert "3" in pending_text
    assert "暫存中" in pending_text
    assert "觀察" not in pending_text
    assert "正在整理" not in pending_text
    # Not the reply a scope with nothing staged gets.
    empty = FakeInteraction(user=FakeUser(user_id=USER_ID + 1))
    await MemoryCogs.memory_show.callback(cog, as_interaction(fake=empty))
    empty_text = _container_texts(container=_v2_container(payload=empty.response.sent[-1]))[1]
    assert pending_text != empty_text


async def test_memory_show_counts_pending_observations_in_the_footer() -> None:
    """Once memory exists the pending count moves to the footer, not over the content."""
    write_fact(scope=USER_SCOPE, fact=_stored_fact(section="profile", text="愛開玩笑"))
    append_raw_entry(scope=USER_SCOPE, entry_text="偏好訊號:\n- 新觀察")
    cog = make_memory_cog()
    interaction = _interaction()
    await MemoryCogs.memory_show.callback(cog, as_interaction(fake=interaction))
    container = _v2_container(payload=interaction.response.sent[-1])
    texts = _container_texts(container=container)
    assert any("愛開玩笑" in text for text in texts[1:-1])
    assert texts[-1] == f"-# {memory_footer_text(pending_count=1)}"


async def test_memory_show_leads_with_the_tone_note() -> None:
    """The tone note is a scope-wide tier, so it leads the view instead of sitting in one
    compartment; a user who only has a tone note still sees it rather than the placeholder.
    """
    write_tone(scope=USER_SCOPE, content="## 語氣偏好\n* 偏好禮貌")
    cog = make_memory_cog()
    interaction = _interaction()
    await MemoryCogs.memory_show.callback(cog, as_interaction(fake=interaction))
    container = _v2_container(payload=interaction.response.sent[-1])
    assert _body_texts(container=container)[0].startswith("## 語氣偏好")


async def test_memory_show_displays_dm_tone_under_dm_heading_without_duplication() -> None:
    """`/memory show` puts `dm_tone.md` under `# 只有我們的私訊看得到` whether `dm/` facts exist or not."""
    dm_heading = f"# {compartment_label(compartment=DM_COMPARTMENT, bot=make_memory_cog().bot)}"
    write_tone(scope=USER_SCOPE, content="## 語氣偏好\n* 私訊親暱稱呼", dm=True)

    # Case 1: only `dm_tone.md` (no `dm/` compartment on disk) still renders, never placeholder.
    cog = make_memory_cog()
    only_dm = _dm_interaction()
    await MemoryCogs.memory_show.callback(cog, as_interaction(fake=only_dm))
    only_bodies = _body_texts(container=_v2_container(payload=only_dm.response.sent[-1]))
    assert only_bodies == [f"{dm_heading}\n## 語氣偏好\n* 私訊親暱稱呼"]

    # Case 2: `dm/` directory exists on disk with only an expired recent fact -> single DM heading.
    write_fact(
        scope=USER_SCOPE,
        fact=_stored_fact(
            fact_id="e" * 16,
            compartment=DM_COMPARTMENT,
            section="recent",
            durability="recent",
            text="過期私訊近況",
            last_confirmed=datetime(2020, 1, 1, tzinfo=UTC),
        ),
    )
    expired_dm = _dm_interaction()
    await MemoryCogs.memory_show.callback(cog, as_interaction(fake=expired_dm))
    expired_desc = "\n\n".join(
        _body_texts(container=_v2_container(payload=expired_dm.response.sent[-1]))
    )
    assert expired_desc.count(dm_heading) == 1
    assert "私訊親暱稱呼" in expired_desc
    assert "過期私訊近況" not in expired_desc

    # Case 3: both global `tone.md`, `dm_tone.md`, and live `dm/` facts -> global tone leads, single DM heading.
    write_tone(scope=USER_SCOPE, content="## 語氣偏好\n* 回答簡短")
    write_fact(
        scope=USER_SCOPE,
        fact=_stored_fact(fact_id="f" * 16, compartment=DM_COMPARTMENT, text="私訊生活事實"),
    )
    both = _dm_interaction()
    await MemoryCogs.memory_show.callback(cog, as_interaction(fake=both))
    both_bodies = _body_texts(container=_v2_container(payload=both.response.sent[-1]))
    assert both_bodies[0] == "## 語氣偏好\n* 回答簡短"
    assert len(both_bodies) == 2
    assert both_bodies[1].count(dm_heading) == 1
    assert f"{dm_heading}\n## 語氣偏好\n* 私訊親暱稱呼\n\n" in both_bodies[1]
    assert "私訊生活事實" in both_bodies[1]


async def test_memory_clear_command_only_opens_the_confirmation() -> None:
    write_fact(scope=USER_SCOPE, fact=_stored_fact(text="舊記憶"))
    cog = make_memory_cog()
    interaction = _interaction()

    await MemoryCogs.memory_clear.callback(cog, as_interaction(fake=interaction))

    sent = interaction.response.sent[-1]
    assert sent["ephemeral"] is True
    container = _v2_container(payload=sent)
    assert container.accent_color == DISCORD_RED
    view = sent["view"]
    assert isinstance(view, MemoryClearConfirmView)
    assert view.scope == USER_SCOPE
    # Bound, or an abandoned one-click wipe prompt would never go inert.
    await view.on_timeout()
    edited_components = interaction.edits[-1]["components"]
    assert edited_components is not None
    assert isinstance(edited_components[0], Container)
    # The command itself must never delete: that is the confirm button's job.
    assert "舊記憶" in _memory_text()


async def test_memory_server_show_displays_stored_memory() -> None:
    """The command shows the guild's own facts, rendered under the server headings."""
    write_fact(
        scope=SERVER_SCOPE,
        fact=_server_fact(fact_id="a" * 16, section="profile", text="大家都很愛玩楓之谷"),
    )
    cog = make_memory_cog()
    interaction = FakeInteraction(guild_id=GUILD_ID)
    await MemoryCogs.memory_server_show.callback(cog, as_interaction(fake=interaction))
    sent = interaction.response.sent[-1]
    assert sent["ephemeral"] is True
    body = "\n\n".join(_body_texts(container=_v2_container(payload=sent)))
    assert "楓之谷" in body


async def test_memory_server_show_handles_empty_memory() -> None:
    """A guild the bot has never consolidated gets a placeholder, not an empty container."""
    cog = make_memory_cog()
    interaction = FakeInteraction(guild_id=GUILD_ID)
    await MemoryCogs.memory_server_show.callback(cog, as_interaction(fake=interaction))
    sent = interaction.response.sent[-1]
    assert sent["ephemeral"] is True
    texts = _container_texts(container=_v2_container(payload=sent))
    assert len(texts) >= 2
    assert texts[1]


async def test_memory_server_show_reports_buffered_notes_before_first_consolidation() -> None:
    """Buffered server notes report as temporarily stored rather than actively stuck writing."""
    append_raw_entry(scope=SERVER_SCOPE, entry_text="社群資訊:\n- 大家每週五打遊戲")
    cog = make_memory_cog()
    interaction = FakeInteraction(guild_id=GUILD_ID)
    await MemoryCogs.memory_server_show.callback(cog, as_interaction(fake=interaction))
    sent = interaction.response.sent[-1]
    assert sent["ephemeral"] is True
    pending_text = _container_texts(container=_v2_container(payload=sent))[1]
    assert "1" in pending_text
    assert "暫存中" in pending_text
    assert "觀察" not in pending_text
    assert "正在整理" not in pending_text


async def test_memory_server_show_blocks_dms() -> None:
    """There is no server scope in a DM, so the command refuses before reading anything."""
    cog = make_memory_cog()
    interaction = FakeInteraction(in_guild=False)
    await MemoryCogs.memory_server_show.callback(cog, as_interaction(fake=interaction))
    [sent] = interaction.response.sent
    assert sent["ephemeral"] is True
    assert _v2_container(payload=sent).accent_color == DISCORD_YELLOW


async def test_memory_server_show_refuses_a_server_the_bot_is_not_in() -> None:
    """A user install reaches servers the bot was never added to; the refusal says so."""
    write_fact(scope=SERVER_SCOPE, fact=_server_fact(fact_id="a" * 16, text="大家都很愛玩楓之谷"))
    cog = make_memory_cog()
    interaction = FakeInteraction(guild_id=GUILD_ID)
    interaction.guild = None
    await MemoryCogs.memory_server_show.callback(cog, as_interaction(fake=interaction))
    sent = interaction.response.sent[-1]
    assert sent["ephemeral"] is True
    container = _v2_container(payload=sent)
    assert container.accent_color == DISCORD_YELLOW
    assert "楓之谷" not in "\n".join(_container_texts(container=container))


def test_memory_writer_tracks_bot_user_id_dynamically(monkeypatch: pytest.MonkeyPatch) -> None:
    """Accessing `memory_writer` before login never pins `bot_user_id=None` permanently."""
    cog = make_memory_cog()
    monkeypatch.setitem(cog.__dict__, "client", FakeMemoryClient())

    pre_login = cog.memory_writer
    assert pre_login.bot_user_id is None

    cog.bot.user = SimpleNamespace(id=999, name="bot")  # ty: ignore[invalid-assignment] -- stub bot user
    post_login = cog.memory_writer
    assert post_login.bot_user_id == 999
    assert cog.memory_writer is post_login


def test_catchup_boundary_rejects_non_decimal_unicode_digits() -> None:
    """Superscript digits like `'²'` pass `.isdigit()` but crash `int()`; `.isdecimal()` falls back."""
    embed = Embed(
        title="📚 跟上進度", color=DISCORD_GREEN, url="https://discord.com/channels/1/2/²"
    )
    message = SimpleNamespace(id=12345, author=SimpleNamespace(id=999), embeds=[embed])
    bot = stub_bot()
    assert _catchup_boundary(message=as_message(fake=message), bot=bot) == 12345


def test_catchup_boundary_reads_v2_checkpoints_and_ignores_unrelated_cards() -> None:
    """Reads V2 green/yellow catchup cards via round-tripped Link Buttons, skipping red and other cogs."""
    bot = stub_bot()
    green_v2: Component = resolve_component(
        Container(
            accent_color=DISCORD_GREEN,
            components=[
                Section(
                    accessory=ComponentButton.as_link(
                        url="https://discord.com/channels/1/2/7777", label="↗ 檢查點訊息"
                    ),
                    components=[TextDisplay(content="### 📚 已跟上頻道進度\n-# 讀取 5 則新對話")],
                )
            ],
        ).to_dict()
    )
    yellow_v2: Component = resolve_component(
        Container(
            accent_color=DISCORD_YELLOW,
            components=[
                Section(
                    accessory=ComponentButton.as_link(
                        url="https://discord.com/channels/1/2/²", label="↗ 檢查點訊息"
                    ),
                    components=[TextDisplay(content="### 📚 跟上進度\n-# 讀了最近 2 則對話")],
                )
            ],
        ).to_dict()
    )
    red_v2: Component = resolve_component(
        Container(
            accent_color=DISCORD_RED,
            components=[
                Section(
                    accessory=ComponentButton.as_link(
                        url="https://discord.com/channels/1/2/8888", label="↗ 檢查點訊息"
                    ),
                    components=[TextDisplay(content="### 📚 跟上進度\n-# 整理失敗")],
                )
            ],
        ).to_dict()
    )
    unrelated_green: Component = resolve_component(
        Container(
            accent_color=DISCORD_GREEN,
            components=[
                Section(
                    accessory=ComponentButton.as_link(
                        url="https://discord.com/channels/1/2/9999", label="查看"
                    ),
                    components=[TextDisplay(content="### Alice 的 AI 額度\n已用 10%")],
                )
            ],
        ).to_dict()
    )

    def _msg(comp: Component, message_id: int) -> SimpleNamespace:
        return SimpleNamespace(
            id=message_id, author=SimpleNamespace(id=999), embeds=[], components=[comp]
        )

    assert _catchup_boundary(message=as_message(fake=_msg(green_v2, 500)), bot=bot) == 7777
    assert _catchup_boundary(message=as_message(fake=_msg(yellow_v2, 501)), bot=bot) == 501
    assert _catchup_boundary(message=as_message(fake=_msg(red_v2, 502)), bot=bot) is None
    assert _catchup_boundary(message=as_message(fake=_msg(unrelated_green, 503)), bot=bot) is None


def _init_git_repo(directory: Path) -> None:
    """Initializes a scratch git repository inside `directory`."""
    directory.mkdir(parents=True, exist_ok=True)
    subprocess.run(  # noqa: S603 -- fixed argv against tmp_path
        ["git", "-C", str(directory), "init", "-q", "-b", "main"],  # noqa: S607 -- git from PATH
        check=True,
    )


async def test_memory_cog_standalone_starts_git_and_resumes_without_gen_reply(
    memory_isolated_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`MemoryCogs.on_ready` starts `memory_git` and sweeps memory without `ReplyGeneratorCogs`."""
    _init_git_repo(directory=memory_isolated_dir)
    monkeypatch.setattr(memory_git, "enabled", True)
    monkeypatch.setattr(consolidation, "RAW_CONSOLIDATION_THRESHOLD", 1)
    scope = user_scope(user_id=42)
    append_raw_entry(scope=scope, entry_text="- 喜歡簡短回覆")

    swept: list[str] = []

    async def fake_consolidate(scope: str, writer: object, identity: str) -> None:
        del writer, identity
        swept.append(scope)

    monkeypatch.setattr(pipeline, "consolidate_if_needed", fake_consolidate)

    cog = make_memory_cog(bot_user_id=999)
    monkeypatch.setitem(cog.__dict__, "client", FakeMemoryClient())
    try:
        await cog.on_ready()
        while cog._tasks:
            await asyncio.gather(*list(cog._tasks))
        assert memory_git.is_running
        assert swept == [scope]
    finally:
        cog.cog_unload()
        while cog._tasks:
            await asyncio.gather(*list(cog._tasks))
    assert not memory_git.is_running


async def test_both_cogs_on_ready_do_not_double_sweep_and_share_git_lifecycle(
    memory_isolated_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Loading both cogs runs the restart sweep once and keeps `memory_git` until both unload."""
    _init_git_repo(directory=memory_isolated_dir)
    monkeypatch.setattr(memory_git, "enabled", True)
    monkeypatch.setattr(consolidation, "RAW_CONSOLIDATION_THRESHOLD", 1)
    scope = user_scope(user_id=55)
    append_raw_entry(scope=scope, entry_text="- 喜歡簡短回覆")

    swept: list[str] = []

    async def fake_consolidate(scope: str, writer: object, identity: str) -> None:
        del writer, identity
        swept.append(scope)

    monkeypatch.setattr(pipeline, "consolidate_if_needed", fake_consolidate)

    loaded_cogs: dict[str, object] = {}
    bot_stub = SimpleNamespace(
        user=SimpleNamespace(id=999, name="bot"),
        get_guild=lambda _guild_id: None,
        get_cog=loaded_cogs.get,
        add_view=lambda _view: None,
    )
    bot = as_bot(fake=bot_stub)
    mem_cog = MemoryCogs(bot=bot)
    gen_cog = ReplyGeneratorCogs(bot=bot)
    monkeypatch.setitem(mem_cog.__dict__, "client", FakeMemoryClient())
    monkeypatch.setitem(gen_cog.__dict__, "openai_client", FakeMemoryClient())
    loaded_cogs["MemoryCogs"] = mem_cog
    loaded_cogs["ReplyGeneratorCogs"] = gen_cog

    try:
        await asyncio.gather(gen_cog.on_ready(), mem_cog.on_ready())
        worker = memory_git._worker
        await asyncio.gather(gen_cog.on_ready(), mem_cog.on_ready())
        while gen_cog._tasks or mem_cog._tasks:
            await asyncio.gather(*list(gen_cog._tasks), *list(mem_cog._tasks))
        assert memory_git.is_running
        assert memory_git._worker is worker
        assert swept == [scope]

        # Unloading one cog keeps memory_git alive while the peer cog stays loaded.
        loaded_cogs.pop("ReplyGeneratorCogs")
        price_task = gen_cog.price_table_task.get_task()
        scheduler_task = gen_cog.scheduler._runner_task
        gen_cog.cog_unload()
        if price_task is not None:
            with contextlib.suppress(asyncio.CancelledError):
                await price_task
        if scheduler_task is not None:
            with contextlib.suppress(asyncio.CancelledError):
                await scheduler_task
        assert memory_git.is_running
    finally:
        loaded_cogs.pop("MemoryCogs", None)
        mem_cog.cog_unload()
        while gen_cog._tasks or mem_cog._tasks:
            await asyncio.gather(*list(gen_cog._tasks), *list(mem_cog._tasks))
    assert not memory_git.is_running


async def test_memory_regenerate_blocks_banned_user_before_scheduling_with_anti_flood(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`/memory regenerate` blocks banned users before evidence/LLM checks with 5-min anti-flood."""
    cog = make_memory_cog()
    cog.config.banned_user_notice = "blocked from memory regen"
    await record_user_restriction(
        target_user_id=USER_ID, kind="ban", source="operator", reason="洗頻", expires_at=None
    )
    append_detail(scope=USER_SCOPE, text=DETAIL_EVIDENCE)
    calls = _record_schedules(monkeypatch=monkeypatch)
    now = 4000.0
    monkeypatch.setattr("discordbot.utils.ai_ban.monotonic", lambda: now)

    first = _interaction()
    await MemoryCogs.memory_regenerate.callback(cog, as_interaction(fake=first))
    assert calls == {}
    assert first.response.deferred is False
    assert first.response.sent == [
        {
            "content": "blocked from memory regen",
            "ephemeral": False,
            "allowed_mentions": first.response.sent[0]["allowed_mentions"],
        }
    ]

    now = 4050.0
    second = _interaction()
    await MemoryCogs.memory_regenerate.callback(cog, as_interaction(fake=second))
    assert calls == {}
    assert second.response.sent[0]["content"] == "blocked from memory regen"
    assert second.response.sent[0]["ephemeral"] is True

    # Non-LLM read commands (`/memory show`) remain accessible to banned users.
    show = _interaction()
    await MemoryCogs.memory_show.callback(cog, as_interaction(fake=show))
    assert _v2_container(payload=show.response.sent[-1])

    async with open_reply_session() as session:
        denials = list(
            (await session.execute(select(AccessDenialRow).order_by(AccessDenialRow.id))).scalars()
        )
    assert [(row.surface, row.restriction, row.notice_sent, row.content) for row in denials] == [
        ("memory_regenerate", "ban", "public", None),
        ("memory_regenerate", "ban", "ephemeral", None),
    ]


async def test_memory_regenerate_blocks_cooled_down_user_before_scheduling_with_anti_flood(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`/memory regenerate` blocks cooled-down users before scheduling with public-then-ephemeral anti-flood."""
    cog = make_memory_cog()
    cog.config.cooldown = CooldownConfig(enabled=True, notice="冷靜一下\n-# 還剩 {remaining}")
    now_utc = datetime.now(tz=UTC)
    await record_user_restriction(
        target_user_id=USER_ID,
        kind="cooldown",
        source="ai",
        triggered_by_user_id=USER_ID,
        guild_id=10,
        channel_id=20,
        source_message_id=1,
        reply_message_id=2,
        model="gemini-4-neon",
        reason="spam",
        expires_at=now_utc + timedelta(seconds=300),
        created_at=now_utc,
    )
    append_detail(scope=USER_SCOPE, text=DETAIL_EVIDENCE)
    calls = _record_schedules(monkeypatch=monkeypatch)
    now = 4500.0
    monkeypatch.setattr("discordbot.utils.ai_ban.monotonic", lambda: now)

    first = _interaction()
    await MemoryCogs.memory_regenerate.callback(cog, as_interaction(fake=first))
    assert calls == {}
    assert first.response.deferred is False
    assert "冷靜一下" in (first.response.sent[0]["content"] or "")
    assert first.response.sent[0]["ephemeral"] is False

    now = 4520.0
    second = _interaction()
    await MemoryCogs.memory_regenerate.callback(cog, as_interaction(fake=second))
    assert calls == {}
    assert "冷靜一下" in (second.response.sent[0]["content"] or "")
    assert second.response.sent[0]["ephemeral"] is True
