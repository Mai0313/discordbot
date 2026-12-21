"""Tests for `/memory server catchup`: reading a channel into its server's memory."""

from types import SimpleNamespace
from typing import TYPE_CHECKING, cast
import asyncio
from datetime import UTC, datetime, timedelta
from unittest.mock import MagicMock

from openai import OpenAIError
import pytest
from nextcord import Embed, ButtonStyle, TextChannel
from pydantic import BaseModel
from sqlalchemy import select
from nextcord.utils import utcnow
from nextcord.components import Button as ComponentButton
from nextcord.components import Section, Container, TextDisplay, resolve_component

from discordbot.utils.ai_ban import AccessDenialRow, record_user_restriction
from discordbot.typings.colors import DISCORD_RED, DISCORD_GREEN, DISCORD_YELLOW
from discordbot.typings.config import CooldownConfig
from discordbot.typings.models import ModelSettings
from discordbot.cogs.memory.cog import MemoryCogs, _catchup_tasks, _catchup_result
from discordbot.cogs.memory.views import V2_MESSAGE_TEXT_LIMIT
from discordbot.utils.sqlite_config import open_reply_session
from discordbot.utils.discord_embeds import DISCORD_V2_BYTE_LIMIT
from discordbot.services.memory.store import server_scope, count_raw_entries
from discordbot.cogs.gen_reply.markers import MAX_MEMORY_NOTES
from discordbot.services.memory.writer import (
    MemoryWriterAI,
    RawMemoryDraft,
    MemoryObservation,
    ServerCatchupNotes,
    server_subject,
)
from discordbot.services.memory.catchup import catchup_on_cooldown, review_catchup_notes
from discordbot.utils.discord_components import v2_tree_utf8_bytes, extract_component_text

from tests.helpers.memory import FakeMemoryClient, make_memory_cog
from tests.helpers.casting import as_interaction
from tests.helpers.discord_mocks import DiscordPayload, FakeInteraction
from tests.helpers.logfire_capture import capture_logs

if TYPE_CHECKING:
    from openai import AsyncOpenAI

    from discordbot.typings.memory import MemoryCategory, MemoryEvidenceKind

GUILD_ID = 777
BOT_ID = 999
SCOPE = server_scope(server_id=GUILD_ID)
SUBJECT = server_subject(server_id=GUILD_ID)
MODEL = ModelSettings(name="test-memories-model", effort="minimal")


def _observation(summary: str) -> MemoryObservation:
    """One community observation the review keeps."""
    return MemoryObservation(
        category=cast("MemoryCategory", "stable_fact"),
        subject_is_target_user=True,
        evidence_kind=cast("MemoryEvidenceKind", "stable_fact"),
        confidence="high",
        durability="stable",
        promotion_eligible=True,
        normalized_key="culture.friday_valorant",
        sharing="global",
        summary_zh=summary,
        evidence_quote="週五老樣子",
        ttl_days=None,
    )


def _writer(
    notes: tuple[str, ...] | None, draft: RawMemoryDraft | None
) -> tuple[MemoryWriterAI, FakeMemoryClient]:
    """A writer whose proposal answers `notes` and whose review answers `draft`."""
    client = FakeMemoryClient()

    async def answer(body: str, text_format: type[BaseModel]) -> BaseModel | None:
        """Answers each call by the schema it asked for."""
        del body
        if text_format is ServerCatchupNotes:
            return None if notes is None else ServerCatchupNotes(notes=notes)
        return draft

    client.responses.answer = answer
    return MemoryWriterAI(client=cast("AsyncOpenAI", client), model=MODEL), client


def _jump_url(message_id: int) -> str:
    """The link Discord gives a message in the test channel."""
    return f"https://discord.com/channels/{GUILD_ID}/20/{message_id}"


def _member_message(content: str, message_id: int = 1) -> SimpleNamespace:
    """A member's message as the history walk sees it."""
    author = SimpleNamespace(id=1, bot=False, display_name="小李", name="lee")
    return SimpleNamespace(
        id=message_id,
        jump_url=_jump_url(message_id=message_id),
        author=author,
        content=content,
        embeds=[],
        components=[],
    )


def _bot_legacy_result(color: int, message_id: int, read_until: int) -> SimpleNamespace:
    """One of the bot's legacy embed catchup results, linking to the newest message its run read."""
    author = SimpleNamespace(id=BOT_ID, bot=True, display_name="破貓", name="pocat")
    embed = Embed(title="📚 跟上進度", color=color, url=_jump_url(message_id=read_until))
    return SimpleNamespace(
        id=message_id,
        jump_url=_jump_url(message_id=message_id),
        author=author,
        content="",
        embeds=[embed],
        components=[],
    )


def _bot_v2_result(
    observations: tuple[MemoryObservation, ...] | None, message_id: int, read_until: int
) -> SimpleNamespace:
    """One of the bot's V2 catchup result cards, round-tripped through `resolve_component`."""
    author = SimpleNamespace(id=BOT_ID, bot=True, display_name="破貓", name="pocat")
    container = _catchup_result(
        intro="讀了上次跟上進度之後的 3 則新對話",
        message_count=3,
        since_checkpoint=True,
        observations=observations,
        invoker="小李",
        read_until=_jump_url(message_id=read_until),
    )
    resolved = resolve_component(container.to_dict())
    return SimpleNamespace(
        id=message_id,
        jump_url=_jump_url(message_id=message_id),
        author=author,
        content="",
        embeds=[],
        components=[resolved],
    )


# The guild's @everyone role: its view of a channel, not the invoker's, says whether it is public.
_EVERYONE = object()


def _channel(messages: list[SimpleNamespace], public: bool = True) -> MagicMock:
    """A guild text channel whose history answers `messages`, newest first.

    Anyone running the command can see the channel; `public` is only whether @everyone can.
    """
    channel = MagicMock(spec=TextChannel)
    channel.id = 20
    channel.permissions_for.side_effect = lambda member: SimpleNamespace(
        view_channel=public if member is _EVERYONE else True
    )

    async def history(limit: int) -> object:
        """Yields the channel's messages, newest first, up to `limit`."""
        for message in messages[:limit]:
            yield message

    channel.history = history
    return channel


class _CatchupInteraction(FakeInteraction):
    """A slash command in a guild text channel, carrying what catchup reads off it."""

    def __init__(self, channel: MagicMock, readable: bool = True) -> None:
        """Places the command in `channel`, with or without read-history permission."""
        super().__init__(guild_id=GUILD_ID)
        self.guild = SimpleNamespace(id=GUILD_ID, name="My Server", default_role=_EVERYONE)
        self.channel = channel
        self.app_permissions = SimpleNamespace(view_channel=True, read_message_history=readable)
        self.client = SimpleNamespace(user=SimpleNamespace(id=BOT_ID))
        self.expires_at = utcnow() + timedelta(minutes=15)


async def _catch_up(cog: MemoryCogs, interaction: _CatchupInteraction) -> None:
    """Runs the command and waits out the run it started, if any."""
    await MemoryCogs.memory_server_catchup.callback(cog, as_interaction(fake=interaction))
    running = _catchup_tasks.get(key=GUILD_ID)
    if running is not None:
        await running


def _cog(writer: MemoryWriterAI) -> MemoryCogs:
    """The memory cog with `writer` in place of the proxy-backed one."""
    cog = make_memory_cog()
    cog._memory_writer = writer
    return cog


def _last_container(payloads: list[DiscordPayload]) -> Container:
    """Asserts a Components V2 send payload and returns its single `Container`."""
    payload = payloads[-1]
    assert "content" not in payload
    assert "embed" not in payload
    assert "embeds" not in payload
    flags = payload.get("flags")
    assert flags is not None
    assert flags.is_components_v2 is True
    components = payload.get("components")
    assert components is not None
    assert len(components) == 1
    container = components[0]
    assert isinstance(container, Container)
    return container


def _container_texts(container: Container) -> list[str]:
    """Returns all `TextDisplay.content` strings in `container` in order."""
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


def _checkpoint_link(container: Container) -> ComponentButton:
    """Returns the top `Section`'s Link Button accessory from a catchup result container."""
    first = container.components[0]
    assert isinstance(first, Section)
    assert isinstance(first.accessory, ComponentButton)
    assert first.accessory.style is ButtonStyle.link
    return first.accessory


async def test_catchup_posts_its_start_then_replaces_it_with_what_it_recorded() -> None:
    """A run says what it read, stages what the review kept, and posts a V2 result card in public."""
    writer, client = _writer(
        notes=("大家每週五晚上一起打 Valorant",),
        draft=RawMemoryDraft(
            has_signal=True, observations=(_observation("每週五晚上打 Valorant"),)
        ),
    )
    interaction = _CatchupInteraction(
        channel=_channel(
            messages=[
                _member_message("今晚老樣子", message_id=200),
                _member_message("週五打瓦", message_id=199),
            ]
        )
    )
    await _catch_up(cog=_cog(writer=writer), interaction=interaction)

    assert "ephemeral" not in interaction.response.sent[-1]
    _last_container(payloads=interaction.response.sent)
    proposal = client.responses.parse_bodies[0]
    assert "今晚老樣子" in proposal
    assert "週五打瓦" in proposal
    result = _last_container(payloads=interaction.followup.sent)
    assert result.accent_color == DISCORD_GREEN
    texts = _container_texts(container=result)
    assert "📚 已跟上頻道進度" in texts[0]
    assert "已記入小本本" in texts[0]
    assert "每週五晚上打 Valorant" in texts[1]
    link = _checkpoint_link(container=result)
    assert link.label == "↗ 檢查點訊息"
    assert link.url == _jump_url(message_id=200)
    assert interaction.original_deleted
    assert count_raw_entries(scope=SCOPE) == 1
    assert catchup_on_cooldown(scope=SCOPE)


async def test_catchup_reads_on_from_where_the_last_finished_legacy_embed_stopped() -> None:
    """Reading still stops at legacy green/yellow embed checkpoints while skipping red embeds.

    What members said while that run worked sits below its result and is read now; a red
    result is read past, since its run recorded nothing.
    """
    writer, client = _writer(notes=(), draft=None)
    history = [
        _member_message("新的一句", message_id=60),
        _bot_legacy_result(color=DISCORD_RED, message_id=55, read_until=52),
        _member_message("失敗那次讀過的", message_id=52),
        _bot_legacy_result(color=DISCORD_YELLOW, message_id=45, read_until=30),
        _member_message("跑的時候說的", message_id=40),
        _member_message("上次讀過的", message_id=30),
        _member_message("更早的一句", message_id=20),
    ]
    interaction = _CatchupInteraction(channel=_channel(messages=history))
    await _catch_up(cog=_cog(writer=writer), interaction=interaction)

    body = client.responses.parse_bodies[0]
    assert "新的一句" in body
    assert "跑的時候說的" in body
    assert "失敗那次讀過的" in body
    assert "上次讀過的" not in body
    assert "更早的一句" not in body
    result = _last_container(payloads=interaction.followup.sent)
    assert result.accent_color == DISCORD_YELLOW
    assert _checkpoint_link(container=result).url == _jump_url(message_id=60)


async def test_catchup_reads_on_from_where_the_last_finished_v2_card_stopped() -> None:
    """Reading stops at V2 green/yellow catchup checkpoints via Link Button and skips V2 red cards."""
    writer, client = _writer(notes=(), draft=None)
    history = [
        _member_message("最新對話", message_id=90),
        _bot_v2_result(observations=None, message_id=85, read_until=82),
        _member_message("紅卡那次讀過的", message_id=82),
        _bot_v2_result(
            observations=(_observation("每週五晚上打 Valorant"),), message_id=75, read_until=60
        ),
        _member_message("跑的時候聊的", message_id=70),
        _member_message("上次 V2 檢查點", message_id=60),
        _member_message("更早之前", message_id=50),
    ]
    interaction = _CatchupInteraction(channel=_channel(messages=history))
    await _catch_up(cog=_cog(writer=writer), interaction=interaction)

    body = client.responses.parse_bodies[0]
    assert "最新對話" in body
    assert "跑的時候聊的" in body
    assert "紅卡那次讀過的" in body
    assert "上次 V2 檢查點" not in body
    assert "更早之前" not in body
    result = _last_container(payloads=interaction.followup.sent)
    assert result.accent_color == DISCORD_YELLOW
    assert _checkpoint_link(container=result).url == _jump_url(message_id=90)


def test_catchup_result_clips_long_notes_within_v2_message_text_limit() -> None:
    """Oversized catchup notes clip so total `TextDisplay` characters never exceed 4,000."""
    observations = tuple(_observation("長筆記" * 500) for _ in range(5))
    container = _catchup_result(
        intro="讀了上次跟上進度之後的 24 則新對話",
        message_count=24,
        since_checkpoint=True,
        observations=observations,
        invoker="Wei",
        read_until=_jump_url(message_id=123),
    )
    texts = _container_texts(container=container)
    assert sum(len(text) for text in texts) <= V2_MESSAGE_TEXT_LIMIT
    assert "讀取 24 則新對話 · 已記入小本本" in texts[0]
    assert "/memory server show" in texts[1]


async def test_catchup_reports_a_failed_review_in_red() -> None:
    """A failed call is told apart from an empty result, so the next run reads it again."""
    writer, _ = _writer(notes=("大家每週五晚上一起打 Valorant",), draft=None)
    interaction = _CatchupInteraction(channel=_channel(messages=[_member_message("週五打瓦")]))
    await _catch_up(cog=_cog(writer=writer), interaction=interaction)

    result = _last_container(payloads=interaction.followup.sent)
    assert result.accent_color == DISCORD_RED
    assert interaction.original_deleted
    assert count_raw_entries(scope=SCOPE) == 0


async def test_catchup_refuses_a_channel_everyone_cannot_see() -> None:
    """Server memory is readable by every member, so a private channel is never read."""
    writer, client = _writer(notes=(), draft=None)
    interaction = _CatchupInteraction(
        channel=_channel(messages=[_member_message("秘密")], public=False)
    )
    await _catch_up(cog=_cog(writer=writer), interaction=interaction)

    assert interaction.response.sent[-1]["ephemeral"] is True
    assert _last_container(payloads=interaction.response.sent).accent_color == DISCORD_YELLOW
    assert client.responses.parse_bodies == []


async def test_catchup_without_read_history_refuses_and_gives_the_cooldown_back() -> None:
    """Discord answers an empty page without the permission, so it is checked up front."""
    writer, _ = _writer(notes=(), draft=None)
    interaction = _CatchupInteraction(
        channel=_channel(messages=[_member_message("週五打瓦")]), readable=False
    )
    await _catch_up(cog=_cog(writer=writer), interaction=interaction)

    assert interaction.response.sent[-1]["ephemeral"] is True
    assert not catchup_on_cooldown(scope=SCOPE)


async def test_catchup_with_nothing_said_refuses_and_gives_the_cooldown_back() -> None:
    """A window of bot messages alone starts no run and leaves no cooldown behind."""
    writer, client = _writer(notes=(), draft=None)
    interaction = _CatchupInteraction(
        channel=_channel(
            messages=[_bot_legacy_result(color=DISCORD_RED, message_id=5, read_until=3)]
        )
    )
    await _catch_up(cog=_cog(writer=writer), interaction=interaction)

    assert interaction.response.sent[-1]["ephemeral"] is True
    assert not catchup_on_cooldown(scope=SCOPE)
    assert client.responses.parse_bodies == []


async def test_catchup_on_cooldown_refuses() -> None:
    """A second run within the cooldown is refused before the channel is read."""
    writer, client = _writer(notes=(), draft=None)
    cog = _cog(writer=writer)
    await _catch_up(
        cog=cog,
        interaction=_CatchupInteraction(channel=_channel(messages=[_member_message("週五打瓦")])),
    )
    again = _CatchupInteraction(channel=_channel(messages=[_member_message("再一次")]))
    await _catch_up(cog=cog, interaction=again)

    assert again.response.sent[-1]["ephemeral"] is True
    # The first run's proposal is the only call either run made.
    assert len(client.responses.parse_bodies) == 1


async def test_catchup_refuses_while_one_is_still_running() -> None:
    """A run that outlives the cooldown still blocks a second one in the same server."""
    writer, client = _writer(notes=(), draft=None)
    release = asyncio.Event()
    running = asyncio.create_task(release.wait())
    _catchup_tasks.set(key=GUILD_ID, value=cast("asyncio.Task[None]", running))
    interaction = _CatchupInteraction(channel=_channel(messages=[_member_message("週五打瓦")]))
    await MemoryCogs.memory_server_catchup.callback(
        _cog(writer=writer), as_interaction(fake=interaction)
    )
    release.set()
    await running

    assert interaction.response.sent[-1]["ephemeral"] is True
    assert client.responses.parse_bodies == []


async def test_catchup_gives_the_cooldown_back_when_reading_breaks() -> None:
    """Any failure before a run starts leaves the server free to try again."""
    writer, _ = _writer(notes=(), draft=None)
    channel = _channel(messages=[])

    async def broken_history(limit: int) -> object:
        """Fails the way a Discord 5xx does once nextcord's retries run out."""
        del limit
        raise RuntimeError("history unavailable")
        yield  # pragma: no cover -- makes this an async generator

    channel.history = broken_history
    interaction = _CatchupInteraction(channel=channel)
    with pytest.raises(RuntimeError):
        await MemoryCogs.memory_server_catchup.callback(
            _cog(writer=writer), as_interaction(fake=interaction)
        )

    assert not catchup_on_cooldown(scope=SCOPE)


async def test_catchup_refuses_a_server_the_bot_is_not_in() -> None:
    """A user install reaches servers the bot was never added to, which have no memory here."""
    interaction = FakeInteraction(guild_id=GUILD_ID)
    interaction.guild = None
    await MemoryCogs.memory_server_catchup.callback(
        make_memory_cog(), as_interaction(fake=interaction)
    )

    assert interaction.response.sent[-1]["ephemeral"] is True


async def test_catchup_refuses_in_a_dm() -> None:
    """There is no server memory to write in a DM."""
    interaction = FakeInteraction(in_guild=False)
    await MemoryCogs.memory_server_catchup.callback(
        make_memory_cog(), as_interaction(fake=interaction)
    )

    assert interaction.response.sent[-1]["ephemeral"] is True


async def test_review_catchup_notes_skips_the_review_when_nothing_was_proposed() -> None:
    """An empty proposal is the common answer and costs no second call."""
    writer, client = _writer(notes=(), draft=None)
    assert (
        await review_catchup_notes(scope=SCOPE, subject=SUBJECT, transcript="x", writer=writer)
        == ()
    )
    assert len(client.responses.parse_bodies) == 1


async def test_propose_server_notes_keeps_at_most_five() -> None:
    """The cap matches how many server notes one reply may write."""
    writer, _ = _writer(
        notes=tuple(f"第 {n} 件事" for n in range(MAX_MEMORY_NOTES + 3)), draft=None
    )
    notes = await writer.propose_server_notes(subject=SUBJECT, transcript="x")
    assert notes == tuple(f"第 {n} 件事" for n in range(MAX_MEMORY_NOTES))


async def test_catchup_without_proxy_key_replies_ephemerally_and_skips_cooldown() -> None:
    """Missing OpenAI credentials reply with an error V2 card instead of crashing the command."""
    cog = make_memory_cog()
    interaction = _CatchupInteraction(channel=_channel(messages=[_member_message("週五打瓦")]))

    await MemoryCogs.memory_server_catchup.callback(cog, as_interaction(fake=interaction))

    sent = interaction.response.sent[-1]
    assert sent["ephemeral"] is True
    container = _last_container(payloads=interaction.response.sent)
    assert container.accent_color == DISCORD_RED
    assert _container_texts(container=container)[-1] == f"-# {OpenAIError.__name__}"
    assert not catchup_on_cooldown(scope=SCOPE)


async def test_catchup_task_done_callback_pops_slot_and_logs_crash(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Finished catchup tasks leave `_catchup_tasks` and uncaught crashes reach logfire."""
    errors = capture_logs(monkeypatch=monkeypatch, level="error")
    writer, _ = _writer(notes=(), draft=None)
    cog = _cog(writer=writer)

    async def crashing_run(**kwargs: object) -> None:
        del kwargs
        raise RuntimeError("unexpected catchup crash")

    monkeypatch.setattr(cog, "_run_catchup", crashing_run)
    interaction = _CatchupInteraction(channel=_channel(messages=[_member_message("週五打瓦")]))
    await MemoryCogs.memory_server_catchup.callback(cog, as_interaction(fake=interaction))
    task = _catchup_tasks.get(key=GUILD_ID)
    assert task is not None
    with pytest.raises(RuntimeError, match="unexpected catchup crash"):
        await task
    # Allow the done-callback scheduled on the loop to run.
    await asyncio.sleep(0)

    assert _catchup_tasks.get(key=GUILD_ID) is None
    assert any(
        fields.get("guild_id") == GUILD_ID
        and fields.get("error_type") == "RuntimeError"
        and isinstance(fields.get("_exc_info"), RuntimeError)
        for _message, fields in errors
    )


async def test_catchup_blocks_banned_user_before_history_cooldown_or_llm(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`/memory server catchup` blocks banned users before channel/cooldown/LLM with anti-flood."""
    writer, client = _writer(notes=("should never run",), draft=None)
    cog = _cog(writer=writer)
    cog.config.banned_user_notice = "blocked from catchup"
    await record_user_restriction(
        target_user_id=1, kind="ban", source="operator", reason="洗頻", expires_at=None
    )
    now = 5000.0
    monkeypatch.setattr("discordbot.utils.ai_ban.monotonic", lambda: now)

    first = _CatchupInteraction(channel=_channel(messages=[_member_message("週五打瓦")]))
    await MemoryCogs.memory_server_catchup.callback(cog, as_interaction(fake=first))
    assert first.response.deferred is False
    assert first.response.sent[0]["content"] == "blocked from catchup"
    assert first.response.sent[0]["ephemeral"] is False
    assert client.responses.parse_bodies == []
    assert not catchup_on_cooldown(scope=SCOPE)

    now = 5060.0
    second = _CatchupInteraction(channel=_channel(messages=[_member_message("週五打瓦")]))
    await MemoryCogs.memory_server_catchup.callback(cog, as_interaction(fake=second))
    assert second.response.sent[0]["content"] == "blocked from catchup"
    assert second.response.sent[0]["ephemeral"] is True
    assert client.responses.parse_bodies == []

    async with open_reply_session() as session:
        denials = list(
            (await session.execute(select(AccessDenialRow).order_by(AccessDenialRow.id))).scalars()
        )
    assert [(row.surface, row.restriction, row.notice_sent, row.content) for row in denials] == [
        ("memory_catchup", "ban", "public", None),
        ("memory_catchup", "ban", "ephemeral", None),
    ]


async def test_catchup_blocks_cooled_down_user_before_history_cooldown_or_llm(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`/memory server catchup` blocks cooled-down users before channel/LLM with anti-flood."""
    writer, client = _writer(notes=("should never run",), draft=None)
    cog = _cog(writer=writer)
    cog.config.cooldown = CooldownConfig(enabled=True, notice="冷靜一下\n-# 還剩 {remaining}")
    now_utc = datetime.now(tz=UTC)
    await record_user_restriction(
        target_user_id=1,
        kind="cooldown",
        source="ai",
        triggered_by_user_id=1,
        guild_id=10,
        channel_id=20,
        source_message_id=1,
        reply_message_id=2,
        model="gemini-4-neon",
        reason="spam",
        expires_at=now_utc + timedelta(seconds=300),
        created_at=now_utc,
    )
    now = 5500.0
    monkeypatch.setattr("discordbot.utils.ai_ban.monotonic", lambda: now)

    first = _CatchupInteraction(channel=_channel(messages=[_member_message("週五打瓦")]))
    await MemoryCogs.memory_server_catchup.callback(cog, as_interaction(fake=first))
    assert first.response.deferred is False
    assert "冷靜一下" in (first.response.sent[0]["content"] or "")
    assert first.response.sent[0]["ephemeral"] is False
    assert client.responses.parse_bodies == []
    assert not catchup_on_cooldown(scope=SCOPE)

    now = 5530.0
    second = _CatchupInteraction(channel=_channel(messages=[_member_message("週五打瓦")]))
    await MemoryCogs.memory_server_catchup.callback(cog, as_interaction(fake=second))
    assert "冷靜一下" in (second.response.sent[0]["content"] or "")
    assert second.response.sent[0]["ephemeral"] is True
    assert client.responses.parse_bodies == []


def test_catchup_result_clips_cjk_observations_within_v2_byte_limit() -> None:
    """Dense Traditional Chinese catchup notes clip within Discord's V2 byte ceiling."""
    observations = tuple(
        _observation(summary="繁體中文社群記憶重點整理內容" * 18) for _ in range(15)
    )
    container = _catchup_result(
        intro="讀了最近 50 則對話",
        message_count=50,
        since_checkpoint=True,
        observations=observations,
        invoker="小明",
        read_until=_jump_url(message_id=999),
    )

    assert v2_tree_utf8_bytes(components=[container]) <= DISCORD_V2_BYTE_LIMIT
    rendered = extract_component_text(components=[container])
    assert "/memory server show" in rendered
