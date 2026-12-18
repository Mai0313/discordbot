"""Builders the games tests share: cards, seats, hands, rounds, lobbies, settlement, controls."""

from random import Random
from typing import Any
from collections.abc import Mapping, Sequence

from nextcord import Interaction
from nextcord.ui import View, Button, StringSelect
from nextcord.ext import commands
from nextcord.components import Section, Component, Container, TextDisplay

from discordbot.typings.games import (
    Card,
    GameParticipant,
    BlackjackPlayerSettlement,
    RefreshParticipantsResult,
)
from discordbot.cogs.games.shoe import BlackjackShoeStore
from discordbot.cogs.games.lobby import PrepareParticipant
from discordbot.cogs.games.blackjack import BlackjackRound, BlackjackHandState
from discordbot.cogs.games.settlement import settle_blackjack_player
from discordbot.cogs.games.interactions import GameView, StaticContainerView
from discordbot.cogs.games.blackjack_views import BlackjackView, BlackjackLobbyView


def card(rank: str, suit: str = "♠") -> Card:
    """Builds one card; the suit has a default because every rule here reads the rank alone."""
    return Card(rank=rank, suit=suit)


def seat(
    user_id: int = 1, display_name: str = "Alice", bet: int = 100, balance_at_start: int = 1_000
) -> GameParticipant:
    """Builds a seated player whose account name is the display name lower-cased."""
    return GameParticipant(
        user_id=user_id,
        account_name=display_name.lower(),
        display_name=display_name,
        bet=bet,
        balance_at_start=balance_at_start,
        is_allin=False,
    )


def blackjack_hand(
    cards: list[Card],
    bet: int = 100,
    finished: bool = False,
    is_split_hand: bool = False,
    is_split_aces: bool = False,
) -> BlackjackHandState:
    """Builds one Blackjack hand holding `cards` at `bet`, with no action taken on it yet."""
    return BlackjackHandState(
        cards=cards,
        bet=bet,
        base_bet=bet,
        finished=finished,
        is_split_hand=is_split_hand,
        is_split_aces=is_split_aces,
    )


def blackjack_round(
    hands: list[list[Card]],
    dealer: list[Card],
    seats: list[GameParticipant] | None = None,
    finished: bool = False,
) -> BlackjackRound:
    """Builds a round past its deal: seat i holds `hands[i]` and the dealer holds `dealer`.

    Seats default to Alice (user 1) and Bob (user 2) at `seat()`'s stakes. A finished round is one
    whose every hand is done and whose dealer has played, which is what a view finalizes or
    settles. The rest of the shoe is the seeded one, so a draw is the same on every run.
    """
    participants = seats or [
        seat(user_id=index + 1, display_name=name)
        for index, name in enumerate(("Alice", "Bob")[: len(hands)])
    ]
    round_state = BlackjackRound.from_participants(
        rng=Random(x=0),  # noqa: S311 -- seeded for a repeatable shoe
        participants=participants,
    )
    for player, cards in zip(round_state.players, hands, strict=True):
        player.hands[0].cards = cards
        player.hands[0].finished = finished
    round_state.dealer = dealer
    if finished:
        round_state.dealer_played = True
        round_state.phase = "settled"
    return round_state


def blackjack_view(round_state: BlackjackRound) -> BlackjackView:
    """Builds a BlackjackView for button inspection."""
    return BlackjackView(round_state=round_state, owner=seat())


def joins_as(participant: GameParticipant) -> PrepareParticipant:
    """Builds a lobby join hook that seats `participant` whoever presses 加入."""

    async def prepare_participant(interaction: Interaction[commands.Bot]) -> GameParticipant:
        del interaction
        return participant

    return prepare_participant


async def everyone_stays(participants: list[GameParticipant]) -> RefreshParticipantsResult:
    """Lobby start hook that leaves every participant seated."""
    return RefreshParticipantsResult(participants=participants)


async def nobody_joins(interaction: Interaction[Any]) -> GameParticipant | None:
    """Lobby join hook for a table nobody joins."""
    raise AssertionError(interaction)


def scripted_blackjack_lobby(
    dealt: list[Card], bot: GameParticipant | None = None
) -> BlackjackLobbyView:
    """Builds Alice's Blackjack lobby whose round deals `dealt` first, then fives."""
    shoe = dealt + [card(rank="5") for _ in range(100)]
    return BlackjackLobbyView(
        owner=seat(bet=10, balance_at_start=100),
        requested_bet=10,
        rng=Random(x=0),  # noqa: S311 -- the scripted shoe decides the deal
        prepare_participant=nobody_joins,
        refresh_participants=everyone_stays,
        bot_user_id=None if bot is None else bot.user_id,
        extra_initial_participants=None if bot is None else [bot],
        shoe_store=BlackjackShoeStore(shoes={7: shoe}),
        channel_id=7,
    )


def lobby_button(view: View, label: str) -> Button[Any]:
    """Returns the lobby control labelled `label`, failing the test when it is absent."""
    for child in view.children:
        if isinstance(child, Button) and child.label == label:
            return child
    raise AssertionError(f"no lobby button {label!r}")


async def settle_only_seat(round_state: BlackjackRound) -> BlackjackPlayerSettlement:
    """Settles a one-seat round's player against the ledger and returns the settlement."""
    return await settle_blackjack_player(round_state=round_state, player=round_state.players[0])


def component_ids(view: View) -> set[str]:
    """Returns the custom ids of the controls a view currently shows.

    Game views remove a control that cannot be used rather than disabling it, so which ids
    are attached is the state a player sees.
    """
    return set(component_rows(view=view))


def component_rows(view: View) -> dict[str, int | None]:
    """Returns `{custom_id: row}` for the controls a view currently shows."""
    rows: dict[str, int | None] = {}
    for child in view.children:
        custom_id = getattr(child, "custom_id", None)
        if isinstance(custom_id, str):
            rows[custom_id] = child.row
    return rows


def attached_button(view: View, custom_id: str) -> Button[Any]:
    """Returns the attached button with this custom id, failing the test when it is absent."""
    for child in view.children:
        if isinstance(child, Button) and child.custom_id == custom_id:
            return child
    raise AssertionError(f"no attached button {custom_id!r}; attached: {component_ids(view=view)}")


def attached_select(view: View, custom_id: str) -> StringSelect[Any]:
    """Returns the attached select menu with this custom id, failing the test when it is absent."""
    for child in view.children:
        if isinstance(child, StringSelect) and child.custom_id == custom_id:
            return child
    raise AssertionError(f"no attached select {custom_id!r}; attached: {component_ids(view=view)}")


def container_texts(container: Container) -> list[str]:
    """Returns every `TextDisplay.content` string inside `container` in document order."""
    texts: list[str] = []

    def _walk(components: Sequence[Component]) -> None:
        for component in components:
            if isinstance(component, TextDisplay):
                texts.append(component.content)
            elif isinstance(component, (Section, Container)):
                _walk(components=component.components)

    _walk(components=container.components)
    return texts


def container_text(container: Container) -> str:
    """Returns all `TextDisplay` contents inside `container` joined by newlines."""
    return "\n".join(container_texts(container=container))


def payload_container(payload: Mapping[str, Any]) -> Container:
    """Extracts the Components V2 `Container` from a recorded Discord send or edit payload."""
    components = payload.get("components")
    if isinstance(components, Sequence) and components and isinstance(components[0], Container):
        return components[0]
    view = payload.get("view")
    if isinstance(view, StaticContainerView):
        return view.container
    if isinstance(view, GameView):
        built = view.build_container()
        if built is not None:
            return built
    raise AssertionError(f"payload contains no V2 Container: {payload!r}")
