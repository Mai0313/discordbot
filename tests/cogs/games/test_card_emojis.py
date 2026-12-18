"""Tests for Application Emoji card sync, fallback, CLI, and 48px standalone V2 card rows."""

from __future__ import annotations

import re
from typing import TYPE_CHECKING, Any, cast

import pytest

from discordbot.typings.games import Card
from discordbot.cogs.games.cog import GamesCogs
from discordbot.admin.sync_card_emojis import main as cli_main
from discordbot.cogs.games.card_emojis import (
    ALL_CARD_EMOJI_NAMES,
    CARD_BACK_EMOJI_NAME,
    CardEmojiSyncResult,
    card_emoji,
    card_back_emoji,
    card_emoji_name,
    render_card_row,
    clear_card_emojis,
    register_card_emojis,
    all_card_emojis_loaded,
    render_dragon_gate_card_row,
    sync_application_card_emojis,
)
from discordbot.cogs.games.dragon_gate import DragonGateRound, DragonGateTurnResult
from discordbot.cogs.games.interactions import DISCORD_V2_MAX_COMPONENTS, count_v2_components
from discordbot.cogs.games.blackjack_views import (
    build_final_container,
    build_in_progress_container,
)
from discordbot.cogs.games.dragon_gate_views import (
    build_dragon_gate_history_text,
    build_dragon_gate_final_container,
    build_dragon_gate_in_progress_container,
)

from tests.helpers.games import card, seat, container_text, blackjack_round, container_texts
from tests.helpers.dragon_gate import RiggedRandom, dragon_gate_seat

if TYPE_CHECKING:
    import nextcord
    from nextcord.ext import commands

_DISCORD_EMOJI_NAME_RE = re.compile(r"^[a-z0-9_]{2,32}$")
_STANDALONE_EMOJI_ROW_RE = re.compile(r"^<:[a-z0-9_]+:\d+>(?: <:[a-z0-9_]+:\d+>)*$")


class _FakeAppEmoji:
    """Minimal stand-in for `nextcord.Emoji` returned by Application Emoji endpoints."""

    def __init__(self, emoji_id: int, name: str) -> None:
        self.id = emoji_id
        self.name = name

    def __str__(self) -> str:
        return f"<:{self.name}:{self.id}>"


class _FakeHTTP:
    """Records `delete_application_emoji` calls for sync tests."""

    def __init__(self, fail_delete_names: set[str] | None = None) -> None:
        self.deleted: list[tuple[int, int]] = []
        self._fail_delete_ids: set[int] = set()
        self.fail_delete_names = fail_delete_names or set()

    async def delete_application_emoji(self, application_id: int, emoji_id: int) -> None:
        if emoji_id in self._fail_delete_ids:
            raise RuntimeError("delete rate limited")
        self.deleted.append((application_id, emoji_id))


class _FakeEmojiBot:
    """In-memory fake implementing the Application Emoji subset of `nextcord.Client`."""

    def __init__(
        self,
        application_id: int | None = 123_456,
        existing: list[_FakeAppEmoji] | None = None,
        fail_upload_names: set[str] | None = None,
        fail_fetch: bool = False,
    ) -> None:
        self.application_id = application_id
        self.emojis: dict[str, _FakeAppEmoji] = {e.name: e for e in (existing or [])}
        self.http = _FakeHTTP()
        self.fail_upload_names = fail_upload_names or set()
        self.fail_fetch = fail_fetch
        self.fetch_calls = 0
        self.created_names: list[str] = []
        self._next_id = 10_000

    async def fetch_application_emojis(self) -> list[_FakeAppEmoji]:
        self.fetch_calls += 1
        if self.fail_fetch:
            raise RuntimeError("discord unreachable")
        return list(self.emojis.values())

    async def create_application_emoji(self, name: str, image: bytes) -> _FakeAppEmoji:
        assert image.startswith(b"\x89PNG\r\n\x1a\n")
        if name in self.fail_upload_names:
            raise RuntimeError("upload rate limited")
        self._next_id += 1
        created = _FakeAppEmoji(emoji_id=self._next_id, name=name)
        self.emojis[name] = created
        self.created_names.append(name)
        return created


def _register_full_deck() -> None:
    """Populates the in-memory card emoji registry with synthetic IDs for all 53 emojis."""
    register_card_emojis(
        mapping={
            name: f"<:{name}:{900_000 + index}>" for index, name in enumerate(ALL_CARD_EMOJI_NAMES)
        }
    )


def test_all_53_canonical_card_emoji_names_are_unique_and_discord_valid() -> None:
    """Every canonical card emoji name meets Discord's 2-32 character `[a-z0-9_]` constraint."""
    assert len(ALL_CARD_EMOJI_NAMES) == 53
    assert len(set(ALL_CARD_EMOJI_NAMES)) == 53
    assert CARD_BACK_EMOJI_NAME in ALL_CARD_EMOJI_NAMES
    assert all(_DISCORD_EMOJI_NAME_RE.fullmatch(name) for name in ALL_CARD_EMOJI_NAMES)
    assert card_emoji_name(card=Card(rank="A", suit="♠")) == "card_spade_a"
    assert card_emoji_name(card=Card(rank="10", suit="♥")) == "card_heart_10"


def test_card_rendering_falls_back_to_plain_text_offline_and_uses_emojis_when_cached() -> None:
    """Empty cache falls back to plain-text cards; populated cache emits emoji-only rows."""
    ace_spades = card(rank="A", suit="♠")
    king_hearts = card(rank="K", suit="♥")
    assert not all_card_emojis_loaded()
    assert card_emoji(card=ace_spades) == "A♠"
    assert card_back_emoji() == "🂠"
    assert render_card_row(cards=[ace_spades, king_hearts], hide_first=True) == "🂠 K♥"
    assert render_dragon_gate_card_row(pillars=[ace_spades, king_hearts]) == "A♠ 🂠 K♥"

    _register_full_deck()
    assert all_card_emojis_loaded()
    bj_row = render_card_row(cards=[ace_spades, king_hearts], hide_first=True)
    dg_row = render_dragon_gate_card_row(pillars=[ace_spades, king_hearts])
    assert _STANDALONE_EMOJI_ROW_RE.fullmatch(bj_row)
    assert _STANDALONE_EMOJI_ROW_RE.fullmatch(dg_row)
    assert "card_back" in bj_row
    assert "card_heart_k" in bj_row


async def test_sync_application_card_emojis_is_idempotent_after_first_boot() -> None:
    """First boot uploads all 53 emojis; second boot performs one fetch and zero uploads."""
    bot = _FakeEmojiBot()

    first = await sync_application_card_emojis(bot=cast("nextcord.Client", bot), pacing_seconds=0)
    assert first.cached == 0
    assert first.uploaded == 53
    assert first.deleted == 0
    assert first.failed == 0
    assert bot.fetch_calls == 1
    assert all_card_emojis_loaded()

    second = await sync_application_card_emojis(bot=cast("nextcord.Client", bot), pacing_seconds=0)
    assert second.cached == 53
    assert second.uploaded == 0
    assert second.deleted == 0
    assert second.failed == 0
    assert bot.fetch_calls == 2
    assert len(bot.created_names) == 53


async def test_sync_application_card_emojis_survives_partial_upload_failure() -> None:
    """A failed upload logs and counts the failure while still caching the remaining 52 emojis."""
    bot = _FakeEmojiBot(fail_upload_names={"card_spade_a"})

    result = await sync_application_card_emojis(bot=cast("nextcord.Client", bot), pacing_seconds=0)
    assert result.uploaded == 52
    assert result.failed == 1
    assert card_emoji(card=card(rank="A", suit="♠")) == "A♠"
    assert card_emoji(card=card(rank="K", suit="♥")).startswith("<:card_heart_k:")


async def test_sync_application_card_emojis_replace_deletes_and_reuploads_all() -> None:
    """`replace=True` deletes existing card emojis and uploads fresh copies of all 53."""
    existing = [
        _FakeAppEmoji(emoji_id=500 + idx, name=name)
        for idx, name in enumerate(ALL_CARD_EMOJI_NAMES[:3])
    ]
    existing.append(_FakeAppEmoji(emoji_id=999, name="unrelated_bot_emoji"))
    bot = _FakeEmojiBot(existing=existing)

    result = await sync_application_card_emojis(
        bot=cast("nextcord.Client", bot), replace=True, pacing_seconds=0
    )
    assert result.deleted == 3
    assert result.uploaded == 53
    assert result.failed == 0
    # Unrelated emojis on the bot application are never touched.
    assert (123_456, 999) not in bot.http.deleted
    assert len(bot.http.deleted) == 3


async def test_sync_application_card_emojis_skips_when_application_id_missing() -> None:
    """Syncing before `application_id` is populated skips without hitting Discord."""
    bot = _FakeEmojiBot(application_id=None)

    result = await sync_application_card_emojis(bot=cast("nextcord.Client", bot), pacing_seconds=0)
    assert result.cached == 0
    assert result.uploaded == 0
    assert bot.fetch_calls == 0


async def test_games_cog_on_ready_syncs_once_and_swallows_startup_failure() -> None:
    """`GamesCogs.sync_card_emojis_on_ready` is idempotent across reconnects and never raises."""
    existing = [
        _FakeAppEmoji(emoji_id=800 + idx, name=name)
        for idx, name in enumerate(ALL_CARD_EMOJI_NAMES)
    ]
    bot = _FakeEmojiBot(existing=existing)
    cog = GamesCogs(bot=cast("commands.Bot", bot))

    await cog.sync_card_emojis_on_ready()
    await cog.sync_card_emojis_on_ready()
    assert bot.fetch_calls == 1
    assert all_card_emojis_loaded()

    clear_card_emojis()
    failing_bot = _FakeEmojiBot(fail_fetch=True)
    failing_cog = GamesCogs(bot=cast("commands.Bot", failing_bot))
    await failing_cog.sync_card_emojis_on_ready()
    assert failing_cog._card_emojis_synced is False


def test_sync_card_emojis_cli_requires_token_and_runs_replace(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Operator CLI exits non-zero without a token and invokes sync with `--replace` when set."""
    monkeypatch.delenv("DISCORD_BOT_TOKEN", raising=False)
    assert cli_main(argv=[]) == 1

    called: dict[str, Any] = {}

    async def fake_run_sync(token: str, replace: bool) -> CardEmojiSyncResult:
        called["token"] = token
        called["replace"] = replace
        return CardEmojiSyncResult(cached=0, uploaded=53, deleted=53, failed=0)

    monkeypatch.setenv("DISCORD_BOT_TOKEN", "test-token")
    monkeypatch.setattr("discordbot.admin.sync_card_emojis._run_sync", fake_run_sync)
    assert cli_main(argv=["--replace"]) == 0
    assert called == {"token": "test-token", "replace": True}


def test_blackjack_v2_renders_standalone_48px_emoji_rows_and_collapses_other_seats() -> None:
    """Dealer and active player hands sit in emoji-only TextDisplays; 6 split seats stay compact."""
    _register_full_deck()
    seats = [
        seat(user_id=index, display_name=f"Player{index}").model_copy(
            update={"avatar_url": f"https://cdn.example/{index}.png"}
        )
        for index in range(1, 7)
    ]
    round_state = blackjack_round(
        hands=[[card(rank="A", suit="♠"), card(rank="8", suit="♦")]] * 6,
        dealer=[card(rank="10", suit="♣"), card(rank="K", suit="♥")],
        seats=seats,
    )
    # Give every player a split sibling hand to exercise the worst-case component count.
    for player in round_state.players:
        player.hands.append(player.hands[0].model_copy(deep=True))

    container = build_in_progress_container(round_state=round_state)
    texts = container_texts(container=container)

    # Dealer cards row and active player cards row are standalone emoji-only TextDisplays.
    emoji_only_displays = [text for text in texts if _STANDALONE_EMOJI_ROW_RE.fullmatch(text)]
    assert len(emoji_only_displays) == 2
    assert "card_back" in emoji_only_displays[0]
    assert "card_spade_a" in emoji_only_displays[1]

    # Non-active seats and split sibling hands collapse into 1-line `-#` summaries.
    joined = "\n".join(texts)
    assert "Player2" in joined
    assert "Player6" in joined
    assert count_v2_components(components=[container.to_dict()]) <= DISCORD_V2_MAX_COMPONENTS
    assert count_v2_components(components=[container.to_dict()]) <= 20

    # Settled container keeps dealer cards in a standalone emoji-only TextDisplay too.
    final = build_final_container(round_state=round_state, results=[])
    final_emoji_displays = [
        text
        for text in container_texts(container=final)
        if _STANDALONE_EMOJI_ROW_RE.fullmatch(text)
    ]
    assert len(final_emoji_displays) == 1


@pytest.mark.parametrize(
    argnames=("choices", "direction", "expected_hint"),
    argvalues=[
        (("3", "♠", "Q", "♥"), None, "4 到 J 進球 · 撞柱賠 2 倍"),
        (("7", "♠", "9", "♥"), None, "8 進球 · 撞柱賠 2 倍"),
        (("7", "♠", "7", "♥"), None, "同點猜大或猜小 · 撞柱賠 3 倍"),
        (("7", "♠", "7", "♥"), "higher", "已選 ⬆️ 猜大 (8 到 K) · 撞柱賠 3 倍"),
        (("7", "♠", "7", "♥"), "lower", "已選 ⬇️ 猜小 (A 到 6) · 撞柱賠 3 倍"),
        (("A", "♠", "A", "♥"), None, "同點固定 ⬆️ 猜大 (2 到 K) · 撞柱賠 3 倍"),
        (("K", "♠", "K", "♥"), None, "同點固定 ⬇️ 猜小 (A 到 Q) · 撞柱賠 3 倍"),
    ],
    ids=[
        "wide-span",
        "single-rank",
        "pair-unchosen",
        "pair-higher",
        "pair-lower",
        "ace-pair",
        "king-pair",
    ],
)
def test_dragon_gate_v2_renders_48px_cards_faithful_hints_and_newest_first_history(
    choices: tuple[str, ...], direction: str | None, expected_hint: str
) -> None:
    """Dragon Gate renders standalone 3-card emoji rows, accurate range hints, and non-code history."""
    _register_full_deck()
    alice = dragon_gate_seat(user_id=1, display_name="Alice")
    bob = dragon_gate_seat(user_id=2, display_name="Bob")
    round_state = DragonGateRound.from_participants(
        rng=RiggedRandom(choices=choices), participants=[alice, bob]
    )
    if direction == "higher":
        round_state.choose_pair_direction(user_id=1, direction="higher")
    elif direction == "lower":
        round_state.choose_pair_direction(user_id=1, direction="lower")

    turn1 = DragonGateTurnResult(
        turn_number=1,
        participant=alice,
        pillars=[card(rank="4", suit="♣"), card(rank="J", suit="♦")],
        third_card=card(rank="8", suit="♠"),
        bet=5_000,
        outcome="gate_win",
        delta=5_000,
    )
    turn2 = DragonGateTurnResult(
        turn_number=2,
        participant=bob,
        pillars=[card(rank="5", suit="♥"), card(rank="9", suit="♠")],
        third_card=card(rank="5", suit="♦"),
        bet=5_000,
        outcome="pillar_hit",
        delta=-10_000,
    )

    progress = build_dragon_gate_in_progress_container(
        round_state=round_state, jackpot=84_500, history=[turn1, turn2]
    )
    texts = container_texts(container=progress)
    emoji_displays = [text for text in texts if _STANDALONE_EMOJI_ROW_RE.fullmatch(text)]
    assert len(emoji_displays) == 1
    assert len(emoji_displays[0].split(" ")) == 3
    assert "card_back" in emoji_displays[0]

    full_text = container_text(container=progress)
    assert expected_hint in full_text
    assert "```" not in full_text

    # History is newest-first (#2 before #1) with no monospace code fence.
    history_text = build_dragon_gate_history_text(history=[turn1, turn2], round_state=round_state)
    assert history_text is not None
    assert "```" not in history_text
    assert history_text.index("#2") < history_text.index("#1")

    # Final container places the drawn 3rd card in the middle of a standalone 3-card emoji row.
    round_state.last_result = turn2
    final = build_dragon_gate_final_container(
        round_state=round_state,
        results=[],
        jackpot=84_500,
        reason="所有玩家已離桌",
        history=[turn1, turn2],
    )
    final_emoji_displays = [
        text
        for text in container_texts(container=final)
        if _STANDALONE_EMOJI_ROW_RE.fullmatch(text)
    ]
    assert len(final_emoji_displays) == 1
    assert final_emoji_displays[0].split(" ")[1].startswith("<:card_diamond_5:")
