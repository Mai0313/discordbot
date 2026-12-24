"""Tests for `/recap` cog, Components V2 views, `gen_reply` recap hooks, and prewarm CLI."""

from types import SimpleNamespace
from typing import Any, Literal, cast
import asyncio
from pathlib import Path
from datetime import datetime
from unittest.mock import AsyncMock
from collections.abc import Mapping

import pytest
from nextcord import InteractionContextType
from nextcord.ui import Button

from discordbot.admin import prewarm_recaps
from discordbot.cogs.recap.cog import RecapCogs
from discordbot.utils.timezone import TAIWAN_TIMEZONE
from discordbot.cogs.recap.views import RecapEntryView, RecapFlipperView, batch_card_files
from discordbot.utils.discord_embeds import DISCORD_V2_BYTE_LIMIT
from discordbot.utils.llm_transcript import without_usage_footer
from discordbot.utils.media_delivery import build_media_delivery_planner
from discordbot.services.recap.models import RecapMeta
from discordbot.cogs.gen_reply.surface import TurnSurface
from discordbot.services.recap.storage import RecapStorage
from discordbot.services.recap.database import RecapDatabase
from discordbot.cogs.gen_reply.streaming import ResponseStreamer
from discordbot.utils.discord_components import v2_tree_utf8_bytes
from discordbot.cogs.gen_reply.recap_bridge import (
    trigger_recap_prewarm,
    consume_recap_ready_footer,
)
from discordbot.services.recap.orchestrator import RecapOrchestrator

from tests.helpers.casting import as_bot, as_message, as_interaction, make_forbidden
from tests.helpers.discord_mocks import FakeUser, FakeInteraction, FakeDiscordMessage


def _first_component_text(payload: Mapping[str, object]) -> str:
    """Returns serialized text of the first V2 component in a fake interaction payload."""
    components = cast("list[Any] | None", payload.get("components"))
    assert components is not None
    return str(components[0].to_dict())


def _make_sample_cards(tmp_path: Path, count: int = 5) -> tuple[list[Path], Path]:
    """Writes fake PNG card files and a share card in `tmp_path`."""
    cards: list[Path] = []
    for index in range(1, count + 1):
        path = tmp_path / f"card_{index:02d}.png"
        path.write_bytes(f"PNG-CARD-{index:02d}".encode() * 64)
        cards.append(path)
    share = tmp_path / "share_card.png"
    share.write_bytes(b"PNG-SHARE-CARD" * 64)
    return cards, share


class _FakeStorage:
    """In-memory stand-in for `RecapStorage` backed by temp PNG files."""

    def __init__(  # noqa: PLR0913 -- optional per-scope fixtures for user and guild tests
        self,
        cards_by_year: dict[int, list[Path]],
        share_by_year: dict[int, Path | None] | None = None,
        titles_by_year: dict[int, str | None] | None = None,
        guild_cards_by_year: dict[int, list[Path]] | None = None,
        guild_share_by_year: dict[int, Path | None] | None = None,
        guild_titles_by_year: dict[int, str | None] | None = None,
    ) -> None:
        self._cards = {"user": cards_by_year, "guild": guild_cards_by_year or {}}
        self._shares = {"user": share_by_year or {}, "guild": guild_share_by_year or {}}
        self._titles = {"user": titles_by_year or {}, "guild": guild_titles_by_year or {}}

    def list_saved_years(self, scope_type: str, scope_id: int) -> list[int]:
        del scope_id
        return sorted(self._cards.get(scope_type, {}), reverse=True)

    def load_card_paths(self, scope_type: str, scope_id: int, year: int) -> list[Path]:
        del scope_id
        return list(self._cards.get(scope_type, {}).get(year, ()))

    def load_share_card_path(self, scope_type: str, scope_id: int, year: int) -> Path | None:
        del scope_id
        return self._shares.get(scope_type, {}).get(year)

    def load_meta(self, scope_type: str, scope_id: int, year: int) -> SimpleNamespace | None:
        del scope_id
        titles = self._titles.get(scope_type, {})
        if year not in titles:
            return None
        return SimpleNamespace(title=titles[year])


class _FakeDatabase:
    """In-memory stand-in for `RecapDatabase` tracking viewed, DM notified, and prompt caps."""

    def __init__(
        self,
        records: dict[int, SimpleNamespace] | None = None,
        ready_years: list[int] | None = None,
        guild_records: dict[int, SimpleNamespace] | None = None,
        guild_ready_years: list[int] | None = None,
    ) -> None:
        self.records: dict[int, SimpleNamespace] = dict(records or {})
        self.ready_years = list(ready_years or [])
        self.guild_records: dict[int, SimpleNamespace] = dict(guild_records or {})
        self.guild_ready_years = list(guild_ready_years or [])
        self.viewed: list[tuple[str, int, int]] = []
        self.dm_notified: list[tuple[str, int, int]] = []

    async def get_record(
        self, scope_type: str, scope_id: int, year: int
    ) -> SimpleNamespace | None:
        del scope_id
        if scope_type == "guild":
            return self.guild_records.get(year)
        return self.records.get(year)

    async def list_ready_years(self, scope_type: str, scope_id: int) -> list[int]:
        del scope_id
        if scope_type == "guild":
            return list(self.guild_ready_years)
        return list(self.ready_years)

    async def mark_viewed(self, scope_type: str, scope_id: int, year: int) -> None:
        self.viewed.append((scope_type, scope_id, year))
        target = self.guild_records if scope_type == "guild" else self.records
        record = target.get(year)
        if record is not None:
            record.viewed_at = datetime.now(tz=TAIWAN_TIMEZONE)

    async def mark_dm_notified(self, scope_type: str, scope_id: int, year: int) -> None:
        self.dm_notified.append((scope_type, scope_id, year))
        target = self.guild_records if scope_type == "guild" else self.records
        record = target.get(year)
        if record is not None:
            record.notified_dm_at = datetime.now(tz=TAIWAN_TIMEZONE)


class _FakeOrchestrator:
    """Stateful fake `RecapOrchestrator` enforcing the 5-show cap and viewed suppression."""

    def __init__(
        self,
        outcome: Literal["ready", "queued", "ineligible", "closed"] = "queued",
        guild_outcome: Literal["ready", "queued", "ineligible", "closed"] | None = None,
        max_prompt_shows: int = 5,
    ) -> None:
        self.outcome = outcome
        self.guild_outcome = guild_outcome or outcome
        self.max_prompt_shows = max_prompt_shows
        self.ensure_calls: list[dict[str, object]] = []
        self.ensure_guild_calls: list[dict[str, object]] = []
        self.prewarm_all_calls: list[dict[str, object]] = []
        self.prewarm_guild_calls: list[dict[str, object]] = []
        self.prewarm_calls: list[int] = []
        self.shutdown_count = 0
        self.prompt_shows = 0
        self.viewed = False

    async def prewarm_all_eligible(  # noqa: PLR0913 -- mirrors RecapOrchestrator.prewarm_all_eligible
        self,
        year: int,
        limit: int | None = None,
        user_ids: list[int] | None = None,
        concurrency: int | None = None,
        dry_run: bool = False,
        force: bool = False,
        exclude_user_ids: list[int] | None = None,
    ) -> SimpleNamespace:
        self.prewarm_all_calls.append({
            "year": year,
            "limit": limit,
            "user_ids": user_ids,
            "concurrency": concurrency,
            "dry_run": dry_run,
            "force": force,
            "exclude_user_ids": exclude_user_ids,
        })
        targets = list(user_ids) if user_ids else [1, 2]
        if limit is not None:
            targets = targets[:limit]
        return SimpleNamespace(
            year=year,
            eligible_count=len(targets),
            skipped_ready=0,
            generated=0 if dry_run else len(targets),
            failed=0,
            dry_run=dry_run,
            user_ids=targets,
            failed_user_ids=[],
            total_cost_usd=0.0,
        )

    async def prewarm_eligible_guilds(  # noqa: PLR0913 -- mirrors RecapOrchestrator.prewarm_eligible_guilds
        self,
        year: int,
        limit: int | None = None,
        guild_ids: list[int] | None = None,
        min_usage: int = 100,
        min_active_users: int = 3,
        concurrency: int | None = None,
        dry_run: bool = False,
        force: bool = False,
    ) -> SimpleNamespace:
        self.prewarm_guild_calls.append({
            "year": year,
            "limit": limit,
            "guild_ids": guild_ids,
            "min_usage": min_usage,
            "min_active_users": min_active_users,
            "concurrency": concurrency,
            "dry_run": dry_run,
            "force": force,
        })
        targets = list(guild_ids) if guild_ids else [100, 200]
        if limit is not None:
            targets = targets[:limit]
        return SimpleNamespace(
            year=year,
            eligible_count=len(targets),
            skipped_ready=0,
            generated=0 if dry_run else len(targets),
            failed=0,
            dry_run=dry_run,
            user_ids=targets,
            failed_user_ids=[],
            total_cost_usd=0.0,
        )

    async def ensure_user_recap(
        self, user_id: int, year: int, notify_on_ready: bool = False, force: bool = False
    ) -> Literal["ready", "queued", "ineligible", "closed"]:
        self.ensure_calls.append({
            "user_id": user_id,
            "year": year,
            "notify_on_ready": notify_on_ready,
            "force": force,
        })
        return self.outcome

    async def ensure_guild_recap(
        self, guild_id: int, year: int, notify_on_ready: bool = False, force: bool = False
    ) -> Literal["ready", "queued", "ineligible", "closed"]:
        self.ensure_guild_calls.append({
            "guild_id": guild_id,
            "year": year,
            "notify_on_ready": notify_on_ready,
            "force": force,
        })
        return self.guild_outcome

    async def maybe_prewarm_user(self, user_id: int, year: int | None = None) -> bool:
        del year
        self.prewarm_calls.append(user_id)
        return True

    async def consume_ready_footer(self, user_id: int, year: int | None = None) -> str | None:
        del user_id
        if self.viewed or self.prompt_shows >= self.max_prompt_shows:
            return None
        self.prompt_shows += 1
        target_year = year or 2026
        return f"-# 🎁 你的 {target_year} 破貓個人年度回顧準備好了，輸入 `/recap` 查看"

    async def shutdown(self) -> None:
        self.shutdown_count += 1


def _patch_recap_config(
    monkeypatch: pytest.MonkeyPatch,
    enabled: bool = True,
    generation_month: int = 12,
    manual_min_messages: int = 5,
) -> SimpleNamespace:
    """Patches `load_bot_config` in both cog and bridge modules with a fake recap config."""
    recap_cfg = SimpleNamespace(
        enabled=enabled,
        directory="./data/recaps",
        generation_month=generation_month,
        prewarm_enabled=True,
        prewarm_start_day=20,
        min_messages=100,
        manual_min_messages=manual_min_messages,
        max_concurrency=4,
        max_retries=3,
        max_prompt_shows=5,
    )
    bot_cfg = SimpleNamespace(global_config=SimpleNamespace(recap=recap_cfg))
    monkeypatch.setattr("discordbot.cogs.recap.cog.load_bot_config", lambda: bot_cfg)
    monkeypatch.setattr("discordbot.cogs.gen_reply.recap_bridge.load_bot_config", lambda: bot_cfg)
    return recap_cfg


def _make_cog(  # noqa: PLR0913 -- optional bot cache fixtures for user, guild, and channel tests
    monkeypatch: pytest.MonkeyPatch,
    storage: _FakeStorage,
    database: _FakeDatabase,
    orchestrator: _FakeOrchestrator | None = None,
    bot_users: dict[int, object] | None = None,
    bot_guilds: dict[int, object] | None = None,
    bot_channels: dict[int, object] | None = None,
    bot_user: object | None = None,
) -> RecapCogs:
    """Builds a `RecapCogs` wired to in-memory test doubles."""
    users = dict(bot_users or {})
    guilds = dict(bot_guilds or {})
    channels = dict(bot_channels or {})

    async def _fetch_user(user_id: int) -> object:
        return users[user_id]

    async def _fetch_guild(guild_id: int, with_counts: bool = False) -> object:
        del with_counts
        if guild_id not in guilds:
            raise make_forbidden(message="Missing Access")
        return guilds[guild_id]

    async def _fetch_channel(channel_id: int) -> object:
        if channel_id not in channels:
            raise make_forbidden(message="Missing Access")
        return channels[channel_id]

    fake_bot = SimpleNamespace(
        user=bot_user if bot_user is not None else FakeUser(user_id=999, bot=True),
        get_user=users.get,
        fetch_user=_fetch_user,
        get_guild=guilds.get,
        fetch_guild=_fetch_guild,
        get_channel=channels.get,
        fetch_channel=_fetch_channel,
    )
    cog = RecapCogs(bot=as_bot(fake=fake_bot))
    cog.database = cast("Any", database)
    monkeypatch.setattr(RecapCogs, "storage", property(lambda _self: storage))
    if orchestrator is not None:
        cog.__dict__["recap_orchestrator"] = orchestrator
    return cog


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("context", "in_guild", "expected_ephemeral"),
    [
        (InteractionContextType.guild, True, True),
        (InteractionContextType.private_channel, False, True),
        (InteractionContextType.bot_dm, False, False),
    ],
)
async def test_recap_command_enforces_ephemeral_privacy_outside_bot_dm(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    context: InteractionContextType,
    in_guild: bool,
    expected_ephemeral: bool,
) -> None:
    """Guild and group-DM invocations stay ephemeral so DM memories never leak."""
    _patch_recap_config(monkeypatch=monkeypatch, enabled=True, generation_month=12)
    monkeypatch.setattr(
        "discordbot.cogs.recap.cog.database_now",
        lambda: datetime(2026, 12, 24, 14, 0, tzinfo=TAIWAN_TIMEZONE),
    )
    cards, share = _make_sample_cards(tmp_path=tmp_path)
    storage = _FakeStorage(
        cards_by_year={2026: cards},
        share_by_year={2026: share},
        titles_by_year={2026: "深夜咖啡因魔人"},
    )
    database = _FakeDatabase(
        records={2026: SimpleNamespace(status="ready", title="深夜咖啡因魔人")}, ready_years=[2026]
    )
    cog = _make_cog(monkeypatch=monkeypatch, storage=storage, database=database)
    interaction = FakeInteraction(
        user=FakeUser(user_id=42, display_name="Wei"),
        in_guild=in_guild,
        slash_command=True,
        context=context,
    )

    await cog.recap.callback(cog, as_interaction(fake=interaction))

    assert interaction.response.deferred is True
    assert interaction.response.deferred_ephemeral is expected_ephemeral
    assert len(interaction.followup.sent) == 1
    sent = interaction.followup.sent[0]
    assert sent["ephemeral"] is expected_ephemeral
    assert sent["flags"] is not None
    assert sent["flags"].is_components_v2 is True
    view = sent["view"]
    assert isinstance(view, RecapEntryView)
    assert view.ephemeral is expected_ephemeral
    # Ensure no regenerate button exists; guild button appears only inside member servers.
    button_labels = [child.label for child in view.children if isinstance(child, Button)]
    if in_guild:
        assert button_labels == ["查看 2026 個人回顧", "🏠 生成本群 2026 回顧"]
    else:
        assert button_labels == ["查看 2026 個人回顧"]


@pytest.mark.asyncio
async def test_recap_entry_open_marks_viewed_and_opens_flipper(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Clicking '查看 2026 個人回顧' marks `viewed_at` immediately and swaps to `RecapFlipperView`."""
    _patch_recap_config(monkeypatch=monkeypatch, enabled=True, generation_month=12)
    monkeypatch.setattr(
        "discordbot.cogs.recap.cog.database_now",
        lambda: datetime(2026, 12, 24, 14, 0, tzinfo=TAIWAN_TIMEZONE),
    )
    cards, share = _make_sample_cards(tmp_path=tmp_path)
    storage = _FakeStorage(
        cards_by_year={2026: cards},
        share_by_year={2026: share},
        titles_by_year={2026: "深夜咖啡因魔人"},
    )
    database = _FakeDatabase(
        records={2026: SimpleNamespace(status="ready", title="深夜咖啡因魔人", viewed_at=None)},
        ready_years=[2026],
    )
    cog = _make_cog(monkeypatch=monkeypatch, storage=storage, database=database)
    user = FakeUser(user_id=42, display_name="Wei")
    slash = FakeInteraction(user=user, in_guild=True, slash_command=True)
    await cog.recap.callback(cog, as_interaction(fake=slash))
    entry_view = cast("RecapEntryView", slash.followup.sent[0]["view"])

    click = FakeInteraction(user=user, in_guild=True)
    await entry_view.handle_action(interaction=as_interaction(fake=click))

    assert entry_view.is_finished() is True
    assert database.viewed == [("user", 42, 2026)]
    assert click.response.deferred is True
    assert len(click.edits) == 1
    edit = click.edits[0]
    assert edit["attachments"] == []
    assert len(edit["files"]) == 1
    assert edit["files"][0].filename == "card_01.png"
    assert isinstance(edit["view"], RecapFlipperView)
    assert edit["view"].share_card_path == share


@pytest.mark.asyncio
async def test_recap_entry_manual_queue_calls_orchestrator_and_replies_notice(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Clicking '生成 2026 個人回顧' queues generation with `notify_on_ready=True`."""
    _patch_recap_config(monkeypatch=monkeypatch, enabled=True, generation_month=12)
    monkeypatch.setattr(
        "discordbot.cogs.recap.cog.database_now",
        lambda: datetime(2026, 12, 24, 14, 0, tzinfo=TAIWAN_TIMEZONE),
    )
    monkeypatch.setattr(
        "discordbot.cogs.recap.cog.check_ai_access_denial", AsyncMock(return_value=None)
    )
    monkeypatch.setattr(
        "discordbot.cogs.recap.cog.check_ai_quota_denial", AsyncMock(return_value=None)
    )
    del tmp_path
    storage = _FakeStorage(cards_by_year={})
    database = _FakeDatabase(records={}, ready_years=[])
    orchestrator = _FakeOrchestrator(outcome="queued")
    cog = _make_cog(
        monkeypatch=monkeypatch, storage=storage, database=database, orchestrator=orchestrator
    )
    user = FakeUser(user_id=77, display_name="Bob")
    slash = FakeInteraction(user=user, in_guild=True, slash_command=True)
    await cog.recap.callback(cog, as_interaction(fake=slash))
    entry_view = cast("RecapEntryView", slash.followup.sent[0]["view"])

    button_labels = [child.label for child in entry_view.children if isinstance(child, Button)]
    assert button_labels == ["生成 2026 個人回顧", "🏠 生成本群 2026 回顧"]

    click = FakeInteraction(user=user, in_guild=True)
    await entry_view.handle_action(interaction=as_interaction(fake=click))

    assert entry_view.is_finished() is True
    assert orchestrator.ensure_calls == [
        {"user_id": 77, "year": 2026, "notify_on_ready": True, "force": False}
    ]
    assert len(click.edits) == 1
    assert "破貓正在整理你的 2026 年度回顧，完成後會直接私訊你!" in _first_component_text(
        payload=click.edits[0]
    )


@pytest.mark.asyncio
async def test_recap_dm_callback_delivers_flipper_and_handles_closed_dms(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """`on_ready_callback` DMs `RecapFlipperView` and marks DM notified, or logs gracefully on 403."""
    _patch_recap_config(monkeypatch=monkeypatch, enabled=True, generation_month=12)
    cards, share = _make_sample_cards(tmp_path=tmp_path)
    storage = _FakeStorage(
        cards_by_year={2026: cards}, share_by_year={2026: share}, titles_by_year={2026: "年度標題"}
    )
    database = _FakeDatabase(records={2026: SimpleNamespace(status="ready", title="年度標題")})

    dm_sent: list[dict[str, object]] = []

    async def _send_ok(**kwargs: object) -> FakeDiscordMessage:
        dm_sent.append(kwargs)
        return FakeDiscordMessage(message_id=505)

    async def _send_forbidden(**kwargs: object) -> FakeDiscordMessage:
        del kwargs
        raise make_forbidden(message="Cannot send messages to this user")

    ok_user = SimpleNamespace(id=101, send=_send_ok)
    blocked_user = SimpleNamespace(id=202, send=_send_forbidden)
    cog = _make_cog(
        monkeypatch=monkeypatch,
        storage=storage,
        database=database,
        bot_users={101: ok_user, 202: blocked_user},
    )

    meta = cast("Any", SimpleNamespace(title="年度標題"))
    delivered = await cog._deliver_ready_recap_dm(
        user_id=101, year=2026, card_paths=cards, meta=meta
    )
    assert delivered is True
    assert len(dm_sent) == 1
    dm_flipper = cast("RecapFlipperView", dm_sent[0]["view"])
    assert isinstance(dm_flipper, RecapFlipperView)
    assert cast("Any", dm_sent[0]["flags"]).is_components_v2 is True
    assert cast("Any", dm_sent[0]["file"]).filename == "card_01.png"
    assert database.viewed == []

    # First interaction in DM marks viewed once (suppressing future QA nags).
    dm_user = FakeUser(user_id=101)
    await cast("Button[RecapFlipperView]", dm_flipper.next_card).callback(
        as_interaction(fake=FakeInteraction(user=dm_user))
    )
    await cast("Button[RecapFlipperView]", dm_flipper.prev_card).callback(
        as_interaction(fake=FakeInteraction(user=dm_user))
    )
    assert database.viewed == [("user", 101, 2026)]

    # Closed DMs must never raise and return False so orchestrator skips `mark_dm_notified`.
    blocked_delivered = await cog._deliver_ready_recap_dm(
        user_id=202, year=2026, card_paths=cards, meta=meta
    )
    assert blocked_delivered is False


@pytest.mark.asyncio
async def test_recap_flipper_pagination_share_and_bundle(tmp_path: Path) -> None:
    """Flipper rebuilds fresh PNG files on page flip, sends share card, and delivers all 5 cards."""
    cards, share = _make_sample_cards(tmp_path=tmp_path)
    view = RecapFlipperView(
        user_id=42,
        year=2026,
        title="深夜咖啡因魔人",
        card_paths=cards,
        share_card_path=share,
        ephemeral=True,
    )
    container = view.build_container()
    assert v2_tree_utf8_bytes(components=[container]) < DISCORD_V2_BYTE_LIMIT
    assert cast("Button[RecapFlipperView]", view.prev_card).disabled is True
    assert cast("Button[RecapFlipperView]", view.next_card).disabled is False

    owner = FakeUser(user_id=42)
    other = FakeUser(user_id=99)
    assert await view.interaction_check(as_interaction(fake=FakeInteraction(user=owner))) is True
    refused = FakeInteraction(user=other)
    assert await view.interaction_check(as_interaction(fake=refused)) is False
    assert refused.response.sent[0]["ephemeral"] is True

    # Flip forward to page 2 -> rebuilds fresh File with attachments=[].
    flip_next = FakeInteraction(user=owner)
    await cast("Button[RecapFlipperView]", view.next_card).callback(as_interaction(fake=flip_next))
    assert view.page_index == 1
    assert flip_next.edits[0]["attachments"] == []
    file_page_2 = flip_next.edits[0]["files"][0]
    assert file_page_2.filename == "card_02.png"
    assert file_page_2.fp.tell() == 0

    # Flip back to page 1 -> fresh File again.
    flip_prev = FakeInteraction(user=owner)
    await cast("Button[RecapFlipperView]", view.prev_card).callback(as_interaction(fake=flip_prev))
    assert view.page_index == 0
    file_page_1 = flip_prev.edits[0]["files"][0]
    assert file_page_1.filename == "card_01.png"
    assert file_page_1 is not file_page_2

    # Send dedicated 5-in-1 share card.
    share_click = FakeInteraction(user=owner)
    await cast("Button[RecapFlipperView]", view.send_share_card).callback(
        as_interaction(fake=share_click)
    )
    assert len(share_click.followup.sent) == 1
    assert share_click.followup.sent[0]["file"].filename == "share_card.png"
    assert share_click.followup.sent[0]["ephemeral"] is True

    # Send all 5 PNGs cleanly as attachments.
    bundle_click = FakeInteraction(user=owner)
    await cast("Button[RecapFlipperView]", view.download_all_cards).callback(
        as_interaction(fake=bundle_click)
    )
    assert len(bundle_click.followup.sent) == 1
    bundled_names = [f.filename for f in bundle_click.followup.sent[0]["files"]]
    assert bundled_names == [f"card_{i:02d}.png" for i in range(1, 6)]
    assert bundle_click.followup.sent[0]["ephemeral"] is True

    # Tight upload limit splits cleanly into multiple batches.
    small_batches = batch_card_files(card_paths=cards, max_bytes=len(cards[0].read_bytes()) * 2)
    assert len(small_batches) == 3
    assert sum(len(batch) for batch in small_batches) == 5


@pytest.mark.asyncio
async def test_gen_reply_recap_footer_stops_after_5_shows_and_after_view(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Ready footer appears at most 5 times, stops after view, and is stripped by USAGE_FOOTER_RE."""
    _patch_recap_config(monkeypatch=monkeypatch, enabled=True)
    orchestrator = _FakeOrchestrator(max_prompt_shows=5)
    recap_cog = SimpleNamespace(recap_orchestrator=orchestrator)
    bot = as_bot(
        fake=SimpleNamespace(get_cog=lambda name: recap_cog if name == "RecapCogs" else None)
    )

    shown_lines: list[str] = []
    for _ in range(7):
        line = await consume_recap_ready_footer(bot=bot, user_id=42)
        if line is not None:
            shown_lines.append(line)
    assert len(shown_lines) == 5
    assert all(line.startswith("-# 🎁 ") for line in shown_lines)

    # Viewed recap immediately suppresses remaining shows.
    orchestrator2 = _FakeOrchestrator(max_prompt_shows=5)
    recap_cog2 = SimpleNamespace(recap_orchestrator=orchestrator2)
    bot2 = as_bot(
        fake=SimpleNamespace(get_cog=lambda name: recap_cog2 if name == "RecapCogs" else None)
    )
    first = await consume_recap_ready_footer(bot=bot2, user_id=42)
    assert first is not None
    orchestrator2.viewed = True
    assert await consume_recap_ready_footer(bot=bot2, user_id=42) is None

    # Verify ResponseStreamer appends after _usage_footer and strips cleanly for history/feedback.
    source_msg = FakeDiscordMessage(author=FakeUser(user_id=42), content="hi")
    reply_msg = FakeDiscordMessage(author=FakeUser(user_id=999, bot=True), content="")
    streamer = ResponseStreamer(
        message=as_message(fake=source_msg),
        surface=TurnSurface.for_message(message=as_message(fake=source_msg)),
        reply=as_message(fake=reply_msg),
        last_reply=as_message(fake=reply_msg),
        media_delivery=build_media_delivery_planner(),
    )
    streamer._body_text = "早安，今天想聊什麼?"
    streamer._usage_footer = "\n\n-# test-model · ⬆ 10 ⬇ 5 · $0.00010000"
    await streamer.set_recap_note(line=first)
    assert len(reply_msg.edits) == 1
    rendered = reply_msg.edits[0]["content"]
    assert rendered is not None
    assert first in rendered
    assert rendered.endswith(first)
    assert without_usage_footer(text=rendered) == "早安，今天想聊什麼?"
    assert first not in streamer.final_answer_text()
    assert streamer.can_append_footer_line() is True

    # Near Discord's 2000-char cap, `can_append_footer_line` returns False before burning a show.
    streamer._body_text = "x" * 1950
    assert streamer.can_append_footer_line() is False

    # Background prewarm triggers asynchronously and resolves cleanly.
    trigger_recap_prewarm(bot=bot2, user_id=42)
    await asyncio.sleep(0)
    assert orchestrator2.prewarm_calls == [42]

    # When RecapCogs is absent or disabled, both hooks cleanly no-op.
    empty_bot = as_bot(fake=SimpleNamespace(get_cog=lambda _name: None))
    assert await consume_recap_ready_footer(bot=empty_bot, user_id=42) is None
    trigger_recap_prewarm(bot=empty_bot, user_id=42)


@pytest.mark.asyncio
async def test_recap_entry_year_switch_disabled_and_outside_window(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Tests year selection transitions, disabled feature notice, and closed-window empty notice."""
    # Disabled feature shows notice immediately.
    _patch_recap_config(monkeypatch=monkeypatch, enabled=False, generation_month=12)
    cog_disabled = _make_cog(
        monkeypatch=monkeypatch, storage=_FakeStorage(cards_by_year={}), database=_FakeDatabase()
    )
    slash_disabled = FakeInteraction(user=FakeUser(user_id=10), in_guild=True, slash_command=True)
    await cog_disabled.recap.callback(cog_disabled, as_interaction(fake=slash_disabled))
    assert "暫停開放" in _first_component_text(payload=slash_disabled.followup.sent[0])

    # Outside generation window with no saved years shows open-month notice.
    _patch_recap_config(monkeypatch=monkeypatch, enabled=True, generation_month=12)
    monkeypatch.setattr(
        "discordbot.cogs.recap.cog.database_now",
        lambda: datetime(2026, 6, 15, 12, 0, tzinfo=TAIWAN_TIMEZONE),
    )
    cog_closed = _make_cog(
        monkeypatch=monkeypatch, storage=_FakeStorage(cards_by_year={}), database=_FakeDatabase()
    )
    slash_closed = FakeInteraction(user=FakeUser(user_id=10), in_guild=True, slash_command=True)
    await cog_closed.recap.callback(cog_closed, as_interaction(fake=slash_closed))
    assert "12 月開放生成" in _first_component_text(payload=slash_closed.followup.sent[0])

    # Multi-year selector switches cleanly between generating 2026 (even with old disk PNGs from
    # `--force`) and ready 2025.
    cards_2025, share_2025 = _make_sample_cards(tmp_path=tmp_path)
    monkeypatch.setattr(
        "discordbot.cogs.recap.cog.database_now",
        lambda: datetime(2026, 12, 24, 14, 0, tzinfo=TAIWAN_TIMEZONE),
    )
    cog_multi = _make_cog(
        monkeypatch=monkeypatch,
        storage=_FakeStorage(
            cards_by_year={2026: cards_2025, 2025: cards_2025},
            share_by_year={2025: share_2025},
            titles_by_year={2025: "去年傳說"},
        ),
        database=_FakeDatabase(
            records={
                2026: SimpleNamespace(status="generating", title=None),
                2025: SimpleNamespace(status="ready", title="去年傳說"),
            },
            ready_years=[2025],
        ),
    )
    user = FakeUser(user_id=10)
    slash_multi = FakeInteraction(user=user, in_guild=True, slash_command=True)
    await cog_multi.recap.callback(cog_multi, as_interaction(fake=slash_multi))
    entry_view = cast("RecapEntryView", slash_multi.followup.sent[0]["view"])
    assert entry_view.selected_year == 2026
    assert entry_view._action_button.disabled is True
    assert "整理中" in (entry_view._action_button.label or "")

    select_click = FakeInteraction(user=user, in_guild=True)
    await entry_view.handle_year_change(interaction=as_interaction(fake=select_click), year=2025)
    assert entry_view.selected_year == 2025
    assert entry_view._action_button.disabled is False
    assert entry_view._action_button.label == "查看 2025 個人回顧"

    # Timeout disables controls without raising.
    await entry_view.on_timeout()
    assert entry_view._year_select.disabled is True
    assert entry_view._action_button.disabled is True
    assert entry_view._guild_action_button is not None
    assert entry_view._guild_action_button.disabled is True


@pytest.mark.asyncio
async def test_recap_queue_ineligible_closed_and_cooldown_denial(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verifies ineligible, closed, and cooldown-refused paths on manual generation."""
    _patch_recap_config(
        monkeypatch=monkeypatch, enabled=True, generation_month=12, manual_min_messages=5
    )
    monkeypatch.setattr(
        "discordbot.cogs.recap.cog.database_now",
        lambda: datetime(2026, 12, 24, 14, 0, tzinfo=TAIWAN_TIMEZONE),
    )
    monkeypatch.setattr(
        "discordbot.cogs.recap.cog.check_ai_access_denial", AsyncMock(return_value=None)
    )
    monkeypatch.setattr(
        "discordbot.cogs.recap.cog.check_ai_quota_denial", AsyncMock(return_value=None)
    )
    user = FakeUser(user_id=88)

    for outcome, expected_text in (
        ("ineligible", "至少需要 5 則"),
        ("closed", "不在開放生成期間"),
    ):
        orch = _FakeOrchestrator(outcome=outcome)
        cog = _make_cog(
            monkeypatch=monkeypatch,
            storage=_FakeStorage(cards_by_year={}),
            database=_FakeDatabase(),
            orchestrator=orch,
        )
        click = FakeInteraction(user=user, in_guild=True)
        await cog._queue_user_recap(
            interaction=as_interaction(fake=click), user_id=88, year=2026, ephemeral=True
        )
        assert expected_text in _first_component_text(payload=click.edits[0])

    # Active cooldown denies generation before reaching orchestrator.
    monkeypatch.setattr(
        "discordbot.cogs.recap.cog.check_ai_access_denial",
        AsyncMock(return_value=SimpleNamespace(notice="冷靜期生效中")),
    )
    orch_blocked = _FakeOrchestrator(outcome="queued")
    cog_blocked = _make_cog(
        monkeypatch=monkeypatch,
        storage=_FakeStorage(cards_by_year={}),
        database=_FakeDatabase(),
        orchestrator=orch_blocked,
    )
    click_blocked = FakeInteraction(user=user, in_guild=True)
    await cog_blocked._queue_user_recap(
        interaction=as_interaction(fake=click_blocked), user_id=88, year=2026, ephemeral=True
    )
    assert click_blocked.response.deferred is True
    assert orch_blocked.ensure_calls == []
    assert "冷靜期生效中" in _first_component_text(payload=click_blocked.edits[0])


@pytest.mark.asyncio
async def test_recap_flipper_timeout_disables_buttons_for_origin_and_dm_message(
    tmp_path: Path,
) -> None:
    """`on_timeout` disables all flipper buttons without wiping attachments on interaction or DM."""
    cards, share = _make_sample_cards(tmp_path=tmp_path)
    view_origin = RecapFlipperView(
        user_id=42, year=2026, title=None, card_paths=cards, share_card_path=share, ephemeral=True
    )
    origin = FakeInteraction(user=FakeUser(user_id=42))
    view_origin.bind_origin(interaction=as_interaction(fake=origin))
    await view_origin.on_timeout()
    assert all(child.disabled for child in view_origin.children if isinstance(child, Button))
    assert len(origin.edits) == 1
    assert "attachments" not in origin.edits[0]

    view_dm = RecapFlipperView(
        user_id=42, year=2026, title=None, card_paths=cards, share_card_path=share, ephemeral=False
    )
    dm_msg = FakeDiscordMessage(message_id=777)
    view_dm.bind_message(message=as_message(fake=dm_msg))
    await view_dm.on_timeout()
    assert all(child.disabled for child in view_dm.children if isinstance(child, Button))
    assert len(dm_msg.edits) == 1
    assert "attachments" not in dm_msg.edits[0]


def test_prewarm_recaps_cli_validates_args_and_runs_dry_run_and_force(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """`prewarm-recaps` rejects bad bounds, runs `--dry-run`, awaits `--user-id --force`, and shuts down once."""
    assert prewarm_recaps.main(argv=["--year", "2026", "--concurrency", "0"]) == 2
    assert prewarm_recaps.main(argv=["--year", "2026", "--limit", "-1"]) == 2

    recap_cfg = SimpleNamespace(
        enabled=True,
        directory=str(tmp_path / "recaps"),
        generation_month=12,
        prewarm_enabled=True,
        prewarm_start_day=20,
        min_messages=100,
        manual_min_messages=5,
        max_concurrency=4,
        max_retries=3,
        max_prompt_shows=5,
    )
    bot_cfg = SimpleNamespace(global_config=SimpleNamespace(recap=recap_cfg))
    monkeypatch.setattr(prewarm_recaps, "ensure_database_upgraded", lambda section: None)
    monkeypatch.setattr(prewarm_recaps, "load_bot_config", lambda: bot_cfg)
    monkeypatch.setattr(prewarm_recaps, "RecapDatabase", _FakeDatabase)
    monkeypatch.setattr(prewarm_recaps, "_optional_bot_token", lambda: None)

    dry_orch = _FakeOrchestrator()
    monkeypatch.setattr(prewarm_recaps, "RecapOrchestrator", lambda **kwargs: dry_orch)
    assert prewarm_recaps.main(argv=["--year", "2026", "--limit", "1", "--dry-run"]) == 0
    assert dry_orch.prewarm_all_calls == [
        {
            "year": 2026,
            "limit": 1,
            "user_ids": None,
            "concurrency": None,
            "dry_run": True,
            "force": False,
            "exclude_user_ids": None,
        }
    ]
    assert dry_orch.shutdown_count == 1

    force_orch = _FakeOrchestrator()
    monkeypatch.setattr(prewarm_recaps, "RecapOrchestrator", lambda **kwargs: force_orch)
    assert (
        prewarm_recaps.main(
            argv=["--year", "2026", "--user-id", "42", "--concurrency", "2", "--force"]
        )
        == 0
    )
    assert force_orch.prewarm_all_calls == [
        {
            "year": 2026,
            "limit": None,
            "user_ids": [42],
            "concurrency": 2,
            "dry_run": False,
            "force": True,
            "exclude_user_ids": None,
        }
    ]
    assert force_orch.shutdown_count == 1


@pytest.mark.asyncio
async def test_recap_cog_real_orchestrator_contract_end_to_end(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Verifies real `RecapCogs` <-> `RecapOrchestrator` <-> `RecapDatabase` <-> `RecapStorage` wiring."""
    storage = RecapStorage(root_dir=tmp_path / "recaps")
    database = RecapDatabase()
    meta = RecapMeta(
        scope_type="user",
        scope_id=42,
        year=2026,
        title="深夜咖啡因魔人",
        card_count=5,
        generated_at=datetime(2026, 12, 24, 14, 0, tzinfo=TAIWAN_TIMEZONE),
    )
    cards = [f"PNG-{i}".encode() * 32 for i in range(1, 6)]
    saved_paths = storage.save_recap(
        scope_type="user",
        scope_id=42,
        year=2026,
        meta=meta,
        cards=cards,
        share_card=b"PNG-SHARE" * 32,
    )
    await database.upsert_pending(scope_type="user", scope_id=42, year=2026, notify_on_ready=True)
    await database.mark_ready(
        scope_type="user", scope_id=42, year=2026, title=meta.title, card_count=5, cost_usd=0.01
    )

    dm_sent: list[dict[str, object]] = []

    async def _send_dm(**kwargs: object) -> FakeDiscordMessage:
        dm_sent.append(kwargs)
        return FakeDiscordMessage(message_id=900)

    user_stub = SimpleNamespace(
        id=42,
        avatar=SimpleNamespace(
            with_format=lambda _fmt: SimpleNamespace(
                with_size=lambda _sz: SimpleNamespace(read=AsyncMock(return_value=b"USER-PNG"))
            )
        ),
        send=_send_dm,
    )
    bot_user_stub = SimpleNamespace(
        id=999,
        avatar=SimpleNamespace(
            with_format=lambda _fmt: SimpleNamespace(
                with_size=lambda _sz: SimpleNamespace(read=AsyncMock(return_value=b"BOT-PNG"))
            )
        ),
    )
    fake_bot = SimpleNamespace(
        user=bot_user_stub,
        get_user=lambda uid: user_stub if uid == 42 else None,
        fetch_user=AsyncMock(return_value=user_stub),
    )
    cog = RecapCogs(bot=as_bot(fake=fake_bot))
    monkeypatch.setattr(RecapCogs, "storage", property(lambda _self: storage))
    monkeypatch.setattr(
        "discordbot.services.recap.orchestrator.database_now",
        lambda: datetime(2026, 12, 24, 14, 0, tzinfo=TAIWAN_TIMEZONE),
    )

    orch = cog.recap_orchestrator
    assert isinstance(orch, RecapOrchestrator)
    # 1) Avatar fetcher returns 2-tuple `(user_avatar, bot_avatar)`.
    user_bytes, bot_bytes = await orch._fetch_avatars_best_effort(user_id=42)
    assert (user_bytes, bot_bytes) == (b"USER-PNG", b"BOT-PNG")

    # 2) `on_ready_callback` receives 4 args, DMs flipper, and orchestrator stamps `notified_dm_at`.
    await orch._notify_ready_best_effort(user_id=42, year=2026, card_paths=saved_paths, meta=meta)
    assert len(dm_sent) == 1
    record_after_dm = await database.get_record(scope_type="user", scope_id=42, year=2026)
    assert record_after_dm is not None
    assert record_after_dm.notified_dm_at is not None

    # 3) Real `consume_ready_footer` enforces 5-show cap and stops immediately once viewed in DM.
    bot_with_cog = as_bot(
        fake=SimpleNamespace(get_cog=lambda name: cog if name == "RecapCogs" else None)
    )
    first_footer = await consume_recap_ready_footer(bot=bot_with_cog, user_id=42)
    assert first_footer is not None
    assert first_footer.startswith("-# 🎁 ")
    dm_flipper = cast("RecapFlipperView", dm_sent[0]["view"])
    await cast("Button[RecapFlipperView]", dm_flipper.next_card).callback(
        as_interaction(fake=FakeInteraction(user=FakeUser(user_id=42)))
    )
    assert await consume_recap_ready_footer(bot=bot_with_cog, user_id=42) is None


@pytest.mark.asyncio
async def test_recap_guild_button_visibility_member_server_vs_non_member_and_dm(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Guild action button appears only in member servers (ready/generating/open) and stays within V2 caps."""
    _patch_recap_config(monkeypatch=monkeypatch, enabled=True, generation_month=12)
    monkeypatch.setattr(
        "discordbot.cogs.recap.cog.database_now",
        lambda: datetime(2026, 12, 24, 14, 0, tzinfo=TAIWAN_TIMEZONE),
    )
    cards, share = _make_sample_cards(tmp_path=tmp_path)
    storage = _FakeStorage(
        cards_by_year={2026: cards},
        share_by_year={2026: share},
        titles_by_year={2026: "深夜咖啡因魔人"},
        guild_cards_by_year={2026: cards, 2025: cards},
        guild_share_by_year={2026: share, 2025: share},
        guild_titles_by_year={2026: "午夜幹話宇宙中心", 2025: "去年傳奇群組"},
    )
    database = _FakeDatabase(
        records={2026: SimpleNamespace(status="ready", title="深夜咖啡因魔人")},
        ready_years=[2026],
        guild_records={
            2026: SimpleNamespace(status="ready", title="午夜幹話宇宙中心"),
            2025: SimpleNamespace(status="ready", title="去年傳奇群組"),
        },
        guild_ready_years=[2026, 2025],
    )
    cog = _make_cog(monkeypatch=monkeypatch, storage=storage, database=database)
    user = FakeUser(user_id=42, display_name="Wei")

    # 1) Member server: shows ready guild button alongside personal button (zero regenerate button).
    slash_guild = FakeInteraction(
        user=user, in_guild=True, guild_id=100, guild_name="破貓測試群", slash_command=True
    )
    await cog.recap.callback(cog, as_interaction(fake=slash_guild))
    entry_view = cast("RecapEntryView", slash_guild.followup.sent[0]["view"])
    assert [c.label for c in entry_view.children if isinstance(c, Button)] == [
        "查看 2026 個人回顧",
        "🏠 查看本群 2026 回顧",
    ]
    container = entry_view.build_container()
    assert v2_tree_utf8_bytes(components=[container]) < DISCORD_V2_BYTE_LIMIT

    # Switching to guild-only saved year 2025 keeps guild button enabled and personal disabled.
    await entry_view.handle_year_change(
        interaction=as_interaction(fake=FakeInteraction(user=user, in_guild=True)), year=2025
    )
    assert entry_view._action_button.disabled is True
    assert entry_view._guild_action_button is not None
    assert entry_view._guild_action_button.disabled is False
    assert entry_view._guild_action_button.label == "🏠 查看本群 2025 回顧"

    # 2) User-installed interaction in a non-member guild (`guild is None`, `guild_id=100`,
    #    `bot.get_guild(100) is None`) hides guild mode completely.
    slash_non_member = FakeInteraction(
        user=user, in_guild=False, slash_command=True, context=InteractionContextType.guild
    )
    slash_non_member.guild_id = 100
    await cog.recap.callback(cog, as_interaction(fake=slash_non_member))
    non_member_view = cast("RecapEntryView", slash_non_member.followup.sent[0]["view"])
    assert non_member_view.guild_id is None
    assert [c.label for c in non_member_view.children if isinstance(c, Button)] == [
        "查看 2026 個人回顧"
    ]

    # 3) Pending/generating guild recap shows disabled `⏳ 本群 YYYY 回顧整理中`.
    db_generating = _FakeDatabase(
        records={},
        ready_years=[],
        guild_records={2026: SimpleNamespace(status="generating", title=None)},
        guild_ready_years=[],
    )
    cog_gen = _make_cog(
        monkeypatch=monkeypatch, storage=_FakeStorage(cards_by_year={}), database=db_generating
    )
    slash_gen = FakeInteraction(user=user, in_guild=True, guild_id=100, slash_command=True)
    await cog_gen.recap.callback(cog_gen, as_interaction(fake=slash_gen))
    gen_view = cast("RecapEntryView", slash_gen.followup.sent[0]["view"])
    assert gen_view._guild_action_button is not None
    assert gen_view._guild_action_button.disabled is True
    assert gen_view._guild_action_button.label == "⏳ 本群 2026 回顧整理中"


@pytest.mark.asyncio
async def test_recap_guild_open_posts_public_flipper_and_falls_back_ephemeral_on_403(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Viewing a guild recap posts publicly to the channel, or falls back to an ephemeral flipper on 403."""
    _patch_recap_config(monkeypatch=monkeypatch, enabled=True, generation_month=12)
    monkeypatch.setattr(
        "discordbot.cogs.recap.cog.database_now",
        lambda: datetime(2026, 12, 24, 14, 0, tzinfo=TAIWAN_TIMEZONE),
    )
    cards, share = _make_sample_cards(tmp_path=tmp_path)
    storage = _FakeStorage(
        cards_by_year={},
        guild_cards_by_year={2026: cards},
        guild_share_by_year={2026: share},
        guild_titles_by_year={2026: "午夜幹話宇宙中心"},
    )
    database = _FakeDatabase(
        guild_records={
            2026: SimpleNamespace(status="ready", title="午夜幹話宇宙中心", viewed_at=None)
        },
        guild_ready_years=[2026],
    )
    cog = _make_cog(monkeypatch=monkeypatch, storage=storage, database=database)
    user = FakeUser(user_id=42, display_name="Wei")

    # 1) Channel send succeeds -> public flipper posted to channel, entry panel updated to notice.
    channel_sent: list[dict[str, object]] = []

    async def _channel_send(**kwargs: object) -> FakeDiscordMessage:
        channel_sent.append(kwargs)
        return FakeDiscordMessage(message_id=888)

    public_channel = SimpleNamespace(id=200, send=_channel_send)
    slash = FakeInteraction(
        user=user,
        in_guild=True,
        guild_id=100,
        guild_name="破貓測試群",
        channel=public_channel,
        slash_command=True,
    )
    await cog.recap.callback(cog, as_interaction(fake=slash))
    entry_view = cast("RecapEntryView", slash.followup.sent[0]["view"])

    click_public = FakeInteraction(user=user, in_guild=True, guild_id=100, channel=public_channel)
    await entry_view.handle_guild_action(interaction=as_interaction(fake=click_public))

    assert entry_view.is_finished() is True
    assert database.viewed == [("guild", 100, 2026)]
    assert len(channel_sent) == 1
    public_view = channel_sent[0]["view"]
    assert isinstance(public_view, RecapFlipperView)
    assert public_view.scope_type == "guild"
    assert public_view.ephemeral is False
    assert public_view.guild_name == "破貓測試群"
    assert cast("Any", channel_sent[0]["flags"]).is_components_v2 is True
    assert cast("Any", channel_sent[0]["file"]).filename == "card_01.png"
    assert len(click_public.edits) == 1
    assert "已將本群 2026 年度回顧張貼到頻道!" in _first_component_text(
        payload=click_public.edits[0]
    )

    # 2) Channel send raises 403 Missing Access -> falls back to ephemeral guild flipper with fresh File.
    async def _channel_forbidden(**kwargs: object) -> FakeDiscordMessage:
        del kwargs
        raise make_forbidden(message="Missing Access")

    locked_channel = SimpleNamespace(id=201, send=_channel_forbidden)
    slash_locked = FakeInteraction(
        user=user,
        in_guild=True,
        guild_id=100,
        guild_name="破貓測試群",
        channel=locked_channel,
        slash_command=True,
    )
    await cog.recap.callback(cog, as_interaction(fake=slash_locked))
    entry_view_locked = cast("RecapEntryView", slash_locked.followup.sent[0]["view"])

    click_locked = FakeInteraction(user=user, in_guild=True, guild_id=100, channel=locked_channel)
    await entry_view_locked.handle_guild_action(interaction=as_interaction(fake=click_locked))

    assert entry_view_locked.is_finished() is True
    assert len(click_locked.edits) == 1
    fallback_edit = click_locked.edits[0]
    assert fallback_edit["attachments"] == []
    assert len(fallback_edit["files"]) == 1
    assert fallback_edit["files"][0].filename == "card_01.png"
    assert fallback_edit["files"][0].fp.tell() == 0
    fallback_view = fallback_edit["view"]
    assert isinstance(fallback_view, RecapFlipperView)
    assert fallback_view.scope_type == "guild"
    assert fallback_view.ephemeral is True


@pytest.mark.asyncio
async def test_recap_guild_queue_and_ready_callback_delivery(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Guild generation defers before AI checks, tracks channel in LoopLocalRegistry, and posts on ready."""
    _patch_recap_config(monkeypatch=monkeypatch, enabled=True, generation_month=12)
    monkeypatch.setattr(
        "discordbot.cogs.recap.cog.database_now",
        lambda: datetime(2026, 12, 24, 14, 0, tzinfo=TAIWAN_TIMEZONE),
    )
    monkeypatch.setattr(
        "discordbot.cogs.recap.cog.check_ai_access_denial", AsyncMock(return_value=None)
    )
    monkeypatch.setattr(
        "discordbot.cogs.recap.cog.check_ai_quota_denial", AsyncMock(return_value=None)
    )

    cards, share = _make_sample_cards(tmp_path=tmp_path)
    channel_sent: list[dict[str, object]] = []

    async def _send_ok(**kwargs: object) -> FakeDiscordMessage:
        channel_sent.append(kwargs)
        return FakeDiscordMessage(message_id=912)

    async def _send_forbidden(**kwargs: object) -> FakeDiscordMessage:
        del kwargs
        raise make_forbidden(message="Missing Access")

    storage = _FakeStorage(
        cards_by_year={},
        guild_cards_by_year={2026: cards},
        guild_share_by_year={2026: share},
        guild_titles_by_year={2026: "午夜幹話宇宙中心"},
    )
    database = _FakeDatabase()
    orchestrator = _FakeOrchestrator(outcome="queued", guild_outcome="queued")
    ok_channel = SimpleNamespace(id=300, send=_send_ok)
    blocked_channel = SimpleNamespace(id=301, send=_send_forbidden)
    guild_stub = SimpleNamespace(id=100, name="破貓測試群")
    cog = _make_cog(
        monkeypatch=monkeypatch,
        storage=storage,
        database=database,
        orchestrator=orchestrator,
        bot_guilds={100: guild_stub},
        bot_channels={300: ok_channel, 301: blocked_channel},
    )

    user = FakeUser(user_id=77, display_name="Bob")
    slash = FakeInteraction(
        user=user, in_guild=True, guild_id=100, channel_id=300, slash_command=True
    )
    await cog.recap.callback(cog, as_interaction(fake=slash))
    entry_view = cast("RecapEntryView", slash.followup.sent[0]["view"])

    click = FakeInteraction(user=user, in_guild=True, guild_id=100, channel_id=300)
    await entry_view.handle_guild_action(interaction=as_interaction(fake=click))

    assert entry_view.is_finished() is True
    assert click.response.deferred is True
    assert orchestrator.ensure_guild_calls == [
        {"guild_id": 100, "year": 2026, "notify_on_ready": True, "force": False}
    ]
    assert cog._guild_notify_channels.get(key=(100, 2026)) == 300
    assert "完成後會直接張貼到這個頻道" in _first_component_text(payload=click.edits[0])

    # Ready callback posts public flipper to originating channel and pops the tracked entry.
    meta = cast("Any", SimpleNamespace(title="午夜幹話宇宙中心"))
    delivered = await cog._deliver_ready_guild_recap(
        guild_id=100, year=2026, card_paths=cards, meta=meta
    )
    assert delivered is True
    assert cog._guild_notify_channels.get(key=(100, 2026)) is None
    assert len(channel_sent) == 1
    posted_flipper = cast("RecapFlipperView", channel_sent[0]["view"])
    assert posted_flipper.scope_type == "guild"
    assert posted_flipper.ephemeral is False
    assert cast("Any", channel_sent[0]["file"]).filename == "card_01.png"

    # Second call with no tracked channel returns False without raising.
    assert (
        await cog._deliver_ready_guild_recap(guild_id=100, year=2026, card_paths=cards, meta=meta)
        is False
    )

    # 403 Forbidden during channel delivery degrades cleanly and returns False.
    cog._guild_notify_channels.set(key=(100, 2026), value=301)
    assert (
        await cog._deliver_ready_guild_recap(guild_id=100, year=2026, card_paths=cards, meta=meta)
        is False
    )

    # Active AI cooldown denies before queueing guild generation.
    monkeypatch.setattr(
        "discordbot.cogs.recap.cog.check_ai_access_denial",
        AsyncMock(return_value=SimpleNamespace(notice="冷靜期生效中")),
    )
    orch_blocked = _FakeOrchestrator(guild_outcome="queued")
    cog_blocked = _make_cog(
        monkeypatch=monkeypatch, storage=storage, database=database, orchestrator=orch_blocked
    )
    click_blocked = FakeInteraction(user=user, in_guild=True, guild_id=100, channel_id=300)
    await cog_blocked._queue_guild_recap(
        interaction=as_interaction(fake=click_blocked),
        user_id=77,
        guild_id=100,
        guild_name="破貓測試群",
        year=2026,
    )
    assert click_blocked.response.deferred is True
    assert orch_blocked.ensure_guild_calls == []
    assert "冷靜期生效中" in _first_component_text(payload=click_blocked.edits[0])


@pytest.mark.asyncio
async def test_recap_guild_flipper_allows_any_member_and_keeps_downloads_ephemeral(
    tmp_path: Path,
) -> None:
    """Public guild flipper allows any member to paginate, uses guild titles, and sends ephemeral downloads."""
    cards, share = _make_sample_cards(tmp_path=tmp_path)
    view = RecapFlipperView(
        user_id=42,
        year=2026,
        title="午夜幹話宇宙中心",
        card_paths=cards,
        share_card_path=share,
        ephemeral=False,
        scope_type="guild",
        guild_name="破貓測試群",
        guild_id=100,
    )
    expected_captions = (
        "01 / 05 · 群組年度稱號",
        "02 / 05 · 群組脈搏與暴走節律",
        "03 / 05 · 話癆榜 · 群組熱詞 · 連結戰場",
        "04 / 05 · 破貓欽點四大群組名場面",
        "05 / 05 · 群組破貓鑑定頁 & 2027 觀察重點",
    )
    for idx, caption in enumerate(expected_captions):
        view.page_index = idx
        container = view.build_container()
        assert v2_tree_utf8_bytes(components=[container]) < DISCORD_V2_BYTE_LIMIT
        assert caption in str(container.to_dict())
    view.page_index = 0
    view._sync_buttons()

    # Any guild member (not just `user_id=42`) can flip pages on a public guild recap.
    other_member = FakeUser(user_id=9999)
    assert (
        await view.interaction_check(as_interaction(fake=FakeInteraction(user=other_member)))
        is True
    )

    # Flip forward rebuilds a fresh File with attachments=[].
    flip_next = FakeInteraction(user=other_member)
    await cast("Button[RecapFlipperView]", view.next_card).callback(as_interaction(fake=flip_next))
    assert view.page_index == 1
    assert flip_next.edits[0]["attachments"] == []
    assert flip_next.edits[0]["files"][0].filename == "card_02.png"

    # Share card and full bundle stay ephemeral on guild recaps so downloads never flood the channel.
    share_click = FakeInteraction(user=other_member)
    await cast("Button[RecapFlipperView]", view.send_share_card).callback(
        as_interaction(fake=share_click)
    )
    assert share_click.followup.sent[0]["ephemeral"] is True
    assert share_click.followup.sent[0]["file"].filename == "share_card.png"

    bundle_click = FakeInteraction(user=other_member)
    await cast("Button[RecapFlipperView]", view.download_all_cards).callback(
        as_interaction(fake=bundle_click)
    )
    assert bundle_click.followup.sent[0]["ephemeral"] is True
    assert [f.filename for f in bundle_click.followup.sent[0]["files"]] == [
        f"card_{i:02d}.png" for i in range(1, 6)
    ]

    # Timeout disables buttons cleanly on the channel message without wiping attachments.
    channel_msg = FakeDiscordMessage(message_id=707)
    view.bind_message(message=as_message(fake=channel_msg))
    view._origin = None
    await view.on_timeout()
    assert all(child.disabled for child in view.children if isinstance(child, Button))
    assert len(channel_msg.edits) == 1
    assert "attachments" not in channel_msg.edits[0]


@pytest.mark.asyncio
async def test_recap_cog_guild_context_and_talker_avatar_fetchers(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`_fetch_guild_context` and `_fetch_talker_avatars` resolve guild metadata safely without members intent."""

    def _asset(payload: bytes) -> SimpleNamespace:
        return SimpleNamespace(
            with_format=lambda _fmt: SimpleNamespace(
                with_size=lambda _sz: SimpleNamespace(read=AsyncMock(return_value=payload))
            )
        )

    bot_user = SimpleNamespace(id=999, bot=True, avatar=_asset(b"BOT-PNG"))
    other_bot = SimpleNamespace(id=888, bot=True)
    human_member = SimpleNamespace(id=11, bot=False, avatar=_asset(b"TALKER-11"))
    remote_user = SimpleNamespace(id=22, bot=False, avatar=_asset(b"TALKER-22"))
    broken_user = SimpleNamespace(
        id=33,
        bot=False,
        avatar=SimpleNamespace(
            with_format=lambda _fmt: SimpleNamespace(
                with_size=lambda _sz: SimpleNamespace(
                    read=AsyncMock(side_effect=make_forbidden(message="CDN refused"))
                )
            )
        ),
    )

    text_ch = SimpleNamespace(id=5001, threads=[SimpleNamespace(id=6001)])
    guild_stub = SimpleNamespace(
        id=100,
        name="破貓測試群",
        member_count=42,
        channels=[text_ch],
        threads=[SimpleNamespace(id=6002)],
        members=[other_bot, human_member],
        icon=_asset(b"GUILD-ICON"),
        get_member=lambda uid: human_member if uid == 11 else None,
    )
    cog = _make_cog(
        monkeypatch=monkeypatch,
        storage=_FakeStorage(cards_by_year={}),
        database=_FakeDatabase(),
        bot_users={22: remote_user, 33: broken_user},
        bot_guilds={100: guild_stub},
        bot_user=bot_user,
    )

    ctx = await cog._fetch_guild_context(guild_id=100)
    assert ctx is not None
    assert ctx.guild_name == "破貓測試群"
    assert ctx.member_count == 42
    assert ctx.channel_ids == [5001, 6001, 6002]
    assert ctx.bot_user_ids == [999, 888]
    assert ctx.guild_icon_bytes == b"GUILD-ICON"
    assert ctx.bot_avatar_bytes == b"BOT-PNG"

    # Unknown guild degrades cleanly to None.
    assert await cog._fetch_guild_context(guild_id=999999) is None

    # Talker avatars return valid portraits and skip failed downloads.
    avatars = await cog._fetch_talker_avatars(guild_id=100, user_ids=[11, 22, 33])
    assert avatars == {11: b"TALKER-11", 22: b"TALKER-22"}


def test_prewarm_recaps_cli_guild_scope_and_all_scope(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """`prewarm-recaps` validates guild flags, wires guild fetchers, and dispatches guild/all scopes."""
    assert prewarm_recaps.main(argv=["--year", "2026", "--min-guild-usage", "-1"]) == 2
    assert prewarm_recaps.main(argv=["--year", "2026", "--min-guild-users", "0"]) == 2

    recap_cfg = SimpleNamespace(
        enabled=True,
        directory=str(tmp_path / "recaps"),
        generation_month=12,
        prewarm_enabled=True,
        prewarm_start_day=20,
        min_messages=100,
        manual_min_messages=5,
        max_concurrency=4,
        max_retries=3,
        max_prompt_shows=5,
    )
    bot_cfg = SimpleNamespace(global_config=SimpleNamespace(recap=recap_cfg))
    monkeypatch.setattr(prewarm_recaps, "ensure_database_upgraded", lambda section: None)
    monkeypatch.setattr(prewarm_recaps, "load_bot_config", lambda: bot_cfg)
    monkeypatch.setattr(prewarm_recaps, "RecapDatabase", _FakeDatabase)
    monkeypatch.setattr(prewarm_recaps, "_optional_bot_token", lambda: None)

    captured_kwargs: dict[str, Any] = {}
    guild_orch = _FakeOrchestrator()

    def _capture_orch(**kwargs: object) -> _FakeOrchestrator:
        captured_kwargs.update(kwargs)
        return guild_orch

    monkeypatch.setattr(prewarm_recaps, "RecapOrchestrator", _capture_orch)
    assert (
        prewarm_recaps.main(
            argv=[
                "--year",
                "2026",
                "--scope",
                "guild",
                "--guild-id",
                "555",
                "--min-guild-usage",
                "50",
                "--min-guild-users",
                "2",
                "--force",
            ]
        )
        == 0
    )
    assert guild_orch.prewarm_all_calls == []
    assert guild_orch.prewarm_guild_calls == [
        {
            "year": 2026,
            "limit": None,
            "guild_ids": [555],
            "min_usage": 50,
            "min_active_users": 2,
            "concurrency": None,
            "dry_run": False,
            "force": True,
        }
    ]
    assert guild_orch.shutdown_count == 1
    # Without `DISCORD_BOT_TOKEN`, wired guild fetchers degrade cleanly to None / {}.
    assert asyncio.run(captured_kwargs["guild_context_fetcher"](555)) is None
    assert asyncio.run(captured_kwargs["talker_avatar_fetcher"](555, [1, 2])) == {}

    all_orch = _FakeOrchestrator()
    monkeypatch.setattr(prewarm_recaps, "RecapOrchestrator", lambda **kwargs: all_orch)
    assert (
        prewarm_recaps.main(argv=["--year", "2026", "--scope", "all", "--limit", "1", "--dry-run"])
        == 0
    )
    assert len(all_orch.prewarm_all_calls) == 1
    assert len(all_orch.prewarm_guild_calls) == 1
    assert all_orch.prewarm_guild_calls[0]["dry_run"] is True
    assert all_orch.prewarm_guild_calls[0]["limit"] == 1
    assert all_orch.shutdown_count == 1


@pytest.mark.asyncio
async def test_recap_cog_real_guild_orchestrator_contract_end_to_end(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Verifies real `RecapCogs` <-> `RecapOrchestrator` guild fetchers and channel notification."""
    storage = RecapStorage(root_dir=tmp_path / "recaps")
    database = RecapDatabase()
    meta = RecapMeta(
        scope_type="guild",
        scope_id=100,
        year=2026,
        title="午夜幹話宇宙中心",
        card_count=5,
        generated_at=datetime(2026, 12, 24, 14, 0, tzinfo=TAIWAN_TIMEZONE),
    )
    cards = [f"GUILD-PNG-{i}".encode() * 32 for i in range(1, 6)]
    saved_paths = storage.save_recap(
        scope_type="guild",
        scope_id=100,
        year=2026,
        meta=meta,
        cards=cards,
        share_card=b"GUILD-SHARE" * 32,
    )
    await database.upsert_pending(
        scope_type="guild", scope_id=100, year=2026, notify_on_ready=True
    )
    await database.mark_ready(
        scope_type="guild", scope_id=100, year=2026, title=meta.title, card_count=5, cost_usd=0.02
    )

    def _asset(payload: bytes) -> SimpleNamespace:
        return SimpleNamespace(
            with_format=lambda _fmt: SimpleNamespace(
                with_size=lambda _sz: SimpleNamespace(read=AsyncMock(return_value=payload))
            )
        )

    channel_sent: list[dict[str, object]] = []

    async def _send_channel(**kwargs: object) -> FakeDiscordMessage:
        channel_sent.append(kwargs)
        return FakeDiscordMessage(message_id=955)

    talker_user = SimpleNamespace(id=51, bot=False, avatar=_asset(b"TALKER-51"))
    bot_user_stub = SimpleNamespace(id=999, bot=True, avatar=_asset(b"BOT-PNG"))
    guild_stub = SimpleNamespace(
        id=100,
        name="破貓測試群",
        member_count=18,
        channels=[SimpleNamespace(id=501, threads=[])],
        threads=[],
        members=[],
        icon=_asset(b"GUILD-ICON"),
        get_member=lambda _uid: None,
    )
    channel_stub = SimpleNamespace(id=501, send=_send_channel)
    fake_bot = SimpleNamespace(
        user=bot_user_stub,
        get_user=lambda uid: talker_user if uid == 51 else None,
        fetch_user=AsyncMock(return_value=talker_user),
        get_guild=lambda gid: guild_stub if gid == 100 else None,
        fetch_guild=AsyncMock(return_value=guild_stub),
        get_channel=lambda cid: channel_stub if cid == 501 else None,
        fetch_channel=AsyncMock(return_value=channel_stub),
    )
    cog = RecapCogs(bot=as_bot(fake=fake_bot))
    monkeypatch.setattr(RecapCogs, "storage", property(lambda _self: storage))

    orch = cog.recap_orchestrator
    assert isinstance(orch, RecapOrchestrator)

    ctx = await orch._fetch_guild_context(guild_id=100)
    assert ctx is not None
    assert ctx.guild_name == "破貓測試群"
    assert ctx.channel_ids == [501]
    assert ctx.bot_user_ids == [999]
    assert ctx.guild_icon_bytes == b"GUILD-ICON"
    assert ctx.bot_avatar_bytes == b"BOT-PNG"

    avatars = await orch._fetch_talker_avatars_best_effort(guild_id=100, user_ids=[51])
    assert avatars == {51: b"TALKER-51"}

    # First requester sets originating channel; second requester cannot overwrite it.
    cog._guild_notify_channels.setdefault(key=(100, 2026), default=501)
    cog._guild_notify_channels.setdefault(key=(100, 2026), default=999)
    await orch._notify_guild_ready_best_effort(
        guild_id=100, year=2026, card_paths=saved_paths, meta=meta
    )
    assert len(channel_sent) == 1
    posted = cast("RecapFlipperView", channel_sent[0]["view"])
    assert posted.scope_type == "guild"
    assert posted.ephemeral is False
    record_after = await database.get_record(scope_type="guild", scope_id=100, year=2026)
    assert record_after is not None
    assert record_after.notified_dm_at is not None
