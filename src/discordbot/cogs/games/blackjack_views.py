"""Blackjack lobby and table views, and the Components V2 containers they render."""

from __future__ import annotations

from uuid import uuid4
from typing import TYPE_CHECKING, Any, Final, cast
import asyncio
import contextlib

import logfire
import nextcord
from nextcord import Message, ButtonStyle, Interaction, SeparatorSpacingSize
from nextcord.components import (
    Section,
    ActionRow,
    Component,
    Container,
    Separator,
    Thumbnail,
    TextDisplay,
    UnfurledMedia,
)

from discordbot.typings.games import (
    Card,
    BotAction,
    GameParticipant,
    BlackjackDealerStep,
    BlackjackPlayerResult,
    BlackjackPlayerSettlement,
)
from discordbot.cogs.games.lobby import BaseGameLobbyView, PrepareParticipant, RefreshParticipants
from discordbot.cogs.games.seats import release_seats, hand_over_seats
from discordbot.cogs.games.database import record_blackjack_history
from discordbot.utils.asyncio_locks import spawn_tracked
from discordbot.cogs.games.blackjack import (
    BlackjackRound,
    BlackjackHandState,
    BlackjackPlayerHand,
    InsuranceBetTooSmallError,
    InsuranceBeyondBalanceError,
    hand_value,
    is_soft_total,
    max_round_loss,
    is_five_card_win,
    is_five_card_twenty_one,
)
from discordbot.utils.discord_embeds import (
    DISCORD_V2_BYTE_LIMIT,
    utf16_length,
    clip_to_v2_limits,
    clip_to_utf16_limit,
    json_utf8_byte_length,
)
from discordbot.utils.discord_errors import report_discord_failure
from discordbot.cogs.games.bot_player import choose_bot_action, bot_takes_insurance
from discordbot.cogs.games.settlement import settle_blackjack_player
from discordbot.utils.message_cleanup import edit_or_report
from discordbot.cogs.games.card_emojis import render_card_row
from discordbot.cogs.games.interactions import (
    DISCORD_V2_TEXT_TOTAL_LIMIT,
    GameView,
    StaticContainerView,
    table_edit_kwargs,
    publish_final_table,
    set_view_item_visible,
    build_header_component,
    container_text_utf16_length,
)
from discordbot.cogs.games.presentation import (
    PUSH_COLOR,
    WIN_RESULT_EMOJI,
    BUST_RESULT_EMOJI,
    IN_PROGRESS_COLOR,
    NATURAL_RESULT_EMOJI,
    LOBBY_PLAYERS_FIELD_EMOJI,
    delta_color,
    render_hand,
    metadata_line,
    player_result_title,
    settlement_metadata,
    lobby_participant_line,
    blackjack_player_early_finish_note,
)
from discordbot.utils.discord_components import v2_tree_utf8_bytes
from discordbot.services.economy.database import get_vips
from discordbot.services.economy.presentation import amount_code, currency_text

if TYPE_CHECKING:
    from random import Random
    from collections.abc import Callable, Sequence, Coroutine

    from nextcord.ui import Button
    from nextcord.ext import commands

    from discordbot.cogs.games.shoe import BlackjackShoeStore

MAX_BLACKJACK_PLAYERS: Final[int] = 6
BLACKJACK_ACTION_TIMEOUT_SECONDS: Final[int] = 180
MAX_BOT_TURN_STEPS: Final[int] = 16
PEEK_REVEAL_DELAY_SECONDS: Final[float] = 1.6
BOT_TURN_EDIT_DELAY_SECONDS: Final[float] = 0.4


def _format_dealer_decision_path(steps: list[BlackjackDealerStep]) -> str:
    """Formats the dealer's decision steps into one compact line."""
    if not steps:
        return ""
    parts: list[str] = []
    for step in steps:
        part = f"規則: {step.total_before} {step.action}"
        if step.drawn_card is not None:
            part += f" 抽 {step.drawn_card}"
            if step.total_after is not None:
                part += f" → {step.total_after}"
        parts.append(part)
    return "；".join(parts)


def _active_hand_subtext(hand: BlackjackHandState, player: BlackjackPlayerHand) -> str:
    """Returns the small-text total, bet, and modifier line for the active spotlight hand."""
    soft, total = is_soft_total(cards=hand.cards)
    total_label = f"軟 {total}" if soft and total <= 21 else f"{total} 點"
    parts: list[str] = [total_label, f"下注 {amount_code(amount=hand.bet, compact=True)}"]
    if hand.is_split_hand:
        parts.append("分牌 A" if hand.is_split_aces else "分牌")
    if hand.doubled:
        parts.append("加倍")
    if player.participant.is_allin and not hand.is_split_hand and not hand.doubled:
        parts.append("all-in")
    if player.insurance_bet > 0:
        parts.append(f"保險 {amount_code(amount=player.insurance_bet, compact=True)}")
    return " · ".join(parts)


def _collapsed_hand_summary(  # noqa: PLR0911 -- ladder of mutually exclusive hand states; flattening hurts clarity
    hand: BlackjackHandState,
) -> tuple[str, str]:
    """Returns `(icon, status_label)` for one collapsed seat summary line."""
    if hand.surrendered:
        return "🏳️", "投降"
    if hand.is_blackjack():
        return NATURAL_RESULT_EMOJI, "Blackjack"
    if hand.is_bust():
        return BUST_RESULT_EMOJI, "爆牌"
    if is_five_card_twenty_one(cards=hand.cards):
        return NATURAL_RESULT_EMOJI, "過五關 21"
    if is_five_card_win(cards=hand.cards):
        return WIN_RESULT_EMOJI, "過五關"
    if hand.doubled and hand.finished:
        return "⚡", "doubled"
    if hand.finished:
        return "✋", "stand"
    return "⏳", "待輪到"


def _collapsed_seat_lines(
    player: BlackjackPlayerHand,
    skip_hand_index: int | None = None,
    insurance_status: str | None = None,
) -> list[str]:
    """Formats one player's non-active hands into compact 1-line `-#` summary lines."""
    lines: list[str] = []
    name = player.participant.display_name
    hand_count = len(player.hands)
    for hand_index, hand in enumerate(player.hands):
        if skip_hand_index == hand_index:
            continue
        icon, status = _collapsed_hand_summary(hand=hand)
        split_tag = f" 手 {hand_index + 1}/{hand_count}" if hand_count > 1 else ""
        cards_text = render_hand(cards=hand.cards)
        total = hand_value(cards=hand.cards)
        segments: list[str] = [f"{icon} **{name}**{split_tag} {status}"]
        if cards_text:
            segments.append(cards_text)
            segments.append(f"{total} 點")
        if insurance_status and hand_index == 0:
            segments.append(insurance_status)
        lines.append(metadata_line(text=" · ".join(segments)))
    return lines


def _split_hand_header(index: int, total: int, cards_text: str) -> str:
    """Returns the heading line announcing one sub-hand of a split player at settlement."""
    if cards_text:
        return f"### ✂️ 分牌 · 手 {index + 1} / 共 {total} · {cards_text}"
    return f"### ✂️ 分牌 · 手 {index + 1} / 共 {total}"


def _insurance_phase_status(player: BlackjackPlayerHand) -> str:
    """Returns the per-player status text shown during the insurance phase."""
    if player.insurance_bet > 0:
        return f"保險 {amount_code(amount=player.insurance_bet, compact=True)}"
    if player.insurance_resolved:
        return "已拒絕保險"
    return "保險待決定"


def _insurance_refusal_notice(error: ValueError) -> str:
    """Returns the player-facing notice for an insurance error, dispatched by exception type."""
    if isinstance(error, InsuranceBetTooSmallError):
        return "你的下注太小，一半不到 1 點，這局沒有保險可買"
    if isinstance(error, InsuranceBeyondBalanceError):
        return "餘額不足，不能買保險"
    # `InsuranceClosedError` or any non-balance rule error means the table already moved on.
    return "現在不能買保險，請看最新牌桌"


def _participant_lines(participants: list[GameParticipant]) -> str:
    """Formats lobby participants in join order."""
    lines: list[str] = []
    for index, participant in enumerate(participants, start=1):
        lines.append(
            lobby_participant_line(
                index=index,
                display_name=participant.display_name,
                bet=participant.bet,
                is_allin=participant.is_allin,
            )
        )
    return "\n".join(lines)


def _format_settlement_insurance_line(settlement: BlackjackPlayerSettlement) -> str | None:
    """Returns the small-text insurance settlement line, if any."""
    ins = settlement.insurance
    if ins is None:
        return None
    if ins.won:
        return (
            f"保險 {amount_code(amount=ins.bet, compact=True)} → 中獎 "
            f"{amount_code(amount=ins.delta, signed=True, compact=True)}"
        )
    return (
        f"保險 {amount_code(amount=ins.bet, compact=True)} → 莊家無 BJ "
        f"{amount_code(amount=ins.delta, signed=True, compact=True)}"
    )


def _collect_text_displays(components: Sequence[Component]) -> list[TextDisplay]:
    """Collects all `TextDisplay` nodes recursively inside a container component tree."""
    displays: list[TextDisplay] = []
    for component in components:
        if isinstance(component, TextDisplay):
            displays.append(component)
        elif isinstance(component, (Section, Container)):
            displays.extend(_collect_text_displays(components=component.components))
    return displays


def _clamp_container_text(
    container: Container,
    limit: int = DISCORD_V2_TEXT_TOTAL_LIMIT,
    byte_limit: int = DISCORD_V2_BYTE_LIMIT,
) -> None:
    """Trims the longest `TextDisplay` blocks if `container` exceeds Discord's UTF-16 or byte cap."""
    displays = _collect_text_displays(components=container.components)
    excess = container_text_utf16_length(container=container) - limit
    while excess > 0 and displays:
        longest = max(displays, key=lambda display: utf16_length(value=display.content))
        current_len = utf16_length(value=longest.content)
        if current_len <= 1:
            break
        target_len = max(current_len - excess, 1)
        longest.content = clip_to_utf16_limit(text=longest.content, limit=target_len, notice="…")
        new_excess = container_text_utf16_length(container=container) - limit
        if new_excess >= excess:
            break
        excess = new_excess
    byte_excess = v2_tree_utf8_bytes(components=[container]) - byte_limit
    while byte_excess > 0 and displays:
        longest = max(displays, key=lambda display: json_utf8_byte_length(value=display.content))
        current_bytes = json_utf8_byte_length(value=longest.content)
        if current_bytes <= 3:
            break
        target_bytes = max(current_bytes - byte_excess, 3)
        longest.content = clip_to_v2_limits(
            text=longest.content,
            max_utf16=utf16_length(value=longest.content),
            max_bytes=target_bytes,
            notice="…",
        )
        new_byte_excess = v2_tree_utf8_bytes(components=[container]) - byte_limit
        if new_byte_excess >= byte_excess:
            break
        byte_excess = new_byte_excess


def build_blackjack_lobby_container(  # noqa: PLR0913 -- lobby container needs every header and control input
    owner: GameParticipant,
    participants: list[GameParticipant],
    requested_bet: int,
    max_players: int,
    status: str | None = None,
    action_rows: Sequence[ActionRow] = (),
) -> Container:
    """Returns the Components V2 lobby container shown before a Blackjack table starts.

    Args:
        owner (GameParticipant): Table owner who opened the lobby.
        participants (list[GameParticipant]): Seated participants in join order.
        requested_bet (int): Table base stake displayed in the footer.
        max_players (int): Maximum seats allowed at the table.
        status (str | None): Optional status line placed under the lobby title.
        action_rows (Sequence[ActionRow]): Lobby control rows embedded inside the container.
    """
    header_parts: list[str] = ["### ♠️ 二十一點 · 開桌準備"]
    if status:
        header_parts.append(status)
    header_parts.append(
        f"\n**{LOBBY_PLAYERS_FIELD_EMOJI} 桌上玩家 ({len(participants)}/{max_players})**"
    )
    header_parts.append(_participant_lines(participants=participants))
    components: list[Component] = [
        build_header_component(text="\n".join(header_parts), avatar_url=owner.avatar_url)
    ]
    if action_rows:
        components.append(Separator(divider=True, spacing=SeparatorSpacingSize.small))
        components.extend(action_rows)
    components.append(
        TextDisplay(
            content=metadata_line(
                text=f"基本下注 {currency_text(amount=requested_bet, compact=True)}"
            )
        )
    )
    container = Container(components=components, accent_color=PUSH_COLOR)
    _clamp_container_text(container=container)
    return container


def _build_dealer_components(
    round_state: BlackjackRound,
    hide_hole: bool,
    dealer_steps: list[BlackjackDealerStep] | None = None,
) -> list[Component]:
    """Builds the dealer label and standalone 48px emoji-only card row."""
    show_total = not hide_hole and bool(round_state.dealer)
    label = (
        f"♠️ 二十一點 · 莊家 · {round_state.dealer_total()}" if show_total else "♠️ 二十一點 · 莊家"
    )
    components: list[Component] = [TextDisplay(content=metadata_line(text=label))]
    if round_state.dealer:
        should_hide_first = hide_hole and len(round_state.dealer) > 1
        cards_row = render_card_row(cards=round_state.dealer, hide_first=should_hide_first)
        if cards_row:
            components.append(TextDisplay(content=cards_row))
    decision_path = _format_dealer_decision_path(steps=dealer_steps or [])
    if decision_path:
        components.append(TextDisplay(content=metadata_line(text=f"動作: {decision_path}")))
    return components


def _build_active_spotlight_components(
    player: BlackjackPlayerHand, active_hand_index: int
) -> list[Component]:
    """Builds the expanded spotlight for the currently acting Blackjack hand."""
    hand = player.hands[active_hand_index]
    split_suffix = (
        f" · ✂️ 手 {active_hand_index + 1}/{len(player.hands)}" if len(player.hands) > 1 else ""
    )
    displays: list[Component] = [
        TextDisplay(content=f"**{player.participant.display_name}** · ▶ 輪到你{split_suffix}")
    ]
    cards_row = render_card_row(cards=hand.cards)
    if cards_row:
        # Standalone emoji-only TextDisplay triggers Discord's 48x48px jumbo emoji rendering.
        displays.append(TextDisplay(content=cards_row))
    displays.append(
        TextDisplay(content=metadata_line(text=_active_hand_subtext(hand=hand, player=player)))
    )
    if player.participant.avatar_url:
        return [
            Section(
                accessory=Thumbnail(media=UnfurledMedia(url=player.participant.avatar_url)),
                components=displays,
            )
        ]
    return list(displays)


def _build_settled_player_component(
    player: BlackjackPlayerHand,
    round_state: BlackjackRound,
    settlement: BlackjackPlayerSettlement | None,
    dealer_total: int,
    settlement_failed: bool = False,
) -> Component:
    """Builds one compact settled player summary block."""
    name = player.participant.display_name
    parts: list[str] = []
    # A settled seat renders `settlement.hands` rather than `player.hands` so the
    # result label lines up with the delta that was actually applied.
    if settlement is not None:
        hand_count = len(settlement.hands)
        if hand_count == 1:
            hand_settlement = settlement.hands[0]
            cards_text = render_hand(cards=hand_settlement.cards)
            parts.append(f"**{name}** · {cards_text}" if cards_text else f"**{name}**")
            parts.append(
                player_result_title(
                    outcome=hand_settlement.outcome,
                    player_total=hand_value(cards=hand_settlement.cards),
                    dealer_total=dealer_total,
                )
            )
        else:
            parts.append(f"**{name}**")
            for hand_index, hand_settlement in enumerate(settlement.hands):
                cards_text = render_hand(cards=hand_settlement.cards)
                parts.append(
                    _split_hand_header(index=hand_index, total=hand_count, cards_text=cards_text)
                )
                parts.append(
                    player_result_title(
                        outcome=hand_settlement.outcome,
                        player_total=hand_value(cards=hand_settlement.cards),
                        dealer_total=dealer_total,
                    )
                )
        ins_line = _format_settlement_insurance_line(settlement=settlement)
        if ins_line:
            parts.append(metadata_line(text=ins_line))
        parts.append(
            settlement_metadata(
                delta=settlement.delta,
                new_balance=settlement.new_balance,
                is_allin=player.participant.is_allin,
                vip_bonus=settlement.vip_bonus,
                five_card_bonus=settlement.five_card_bonus,
            )
        )
        note = blackjack_player_early_finish_note(
            player=player, dealer=round_state.dealer, peeked_blackjack=round_state.peeked_blackjack
        )
        if note:
            parts.append(metadata_line(text=note))
    else:
        cards_summary = " / ".join(
            render_hand(cards=hand.cards) for hand in player.hands if hand.cards
        )
        parts.append(f"**{name}** · {cards_summary}" if cards_summary else f"**{name}**")
        if settlement_failed:
            # Only a seat whose settlement raised has no result; nothing was booked for it.
            parts.append(metadata_line(text="結算失敗, 這局不算"))
    return TextDisplay(content="\n".join(part for part in parts if part))


def build_in_progress_container(
    round_state: BlackjackRound,
    force_show_hole: bool = False,
    action_rows: Sequence[ActionRow] = (),
) -> Container:
    """Returns a compact Components V2 container for an in-progress Blackjack table.

    Expands only the currently acting hand with 48px standalone card emojis and collapses
    completed, waiting, and non-active split sibling hands into 1-line summaries.

    Args:
        round_state (BlackjackRound): Current Blackjack round state.
        force_show_hole (bool): Whether to reveal the dealer's hole card before settlement.
        action_rows (Sequence[ActionRow]): Action or insurance control rows embedded in the table.
    """
    # No thumbnail on dealer: the bot plays at this table, so its avatar on the dealer seat
    # would collide with its own player seat.
    components: list[Component] = [
        *_build_dealer_components(round_state=round_state, hide_hole=not force_show_hole),
        Separator(divider=True, spacing=SeparatorSpacingSize.small),
    ]
    insurance_phase = round_state.phase == "insurance"
    active_player_index: int | None = None
    active_hand_index: int | None = None
    if round_state.phase == "player_actions" and 0 <= round_state.current_player_index < len(
        round_state.players
    ):
        candidate = round_state.players[round_state.current_player_index]
        if 0 <= round_state.current_hand_index < len(candidate.hands):
            active_player_index = round_state.current_player_index
            active_hand_index = round_state.current_hand_index

    collapsed_lines: list[str] = []
    for player_index, player in enumerate(round_state.players):
        insurance_status: str | None = None
        if insurance_phase:
            insurance_status = _insurance_phase_status(player=player)
        elif player.insurance_bet > 0:
            insurance_status = f"保險 {amount_code(amount=player.insurance_bet, compact=True)}"
        skip_index = active_hand_index if player_index == active_player_index else None
        collapsed_lines.extend(
            _collapsed_seat_lines(
                player=player, skip_hand_index=skip_index, insurance_status=insurance_status
            )
        )

    footer_text = (
        f"保險決定中 · 不操作 {BLACKJACK_ACTION_TIMEOUT_SECONDS} 秒會自動結束"
        if insurance_phase
        else f"不操作 {BLACKJACK_ACTION_TIMEOUT_SECONDS} 秒會自動 stand"
    )

    if active_player_index is not None and active_hand_index is not None:
        components.extend(
            _build_active_spotlight_components(
                player=round_state.players[active_player_index],
                active_hand_index=active_hand_index,
            )
        )
        if action_rows:
            components.extend(action_rows)
        components.append(Separator(divider=True, spacing=SeparatorSpacingSize.small))
        tail_lines = [*collapsed_lines, metadata_line(text=footer_text)]
        components.append(TextDisplay(content="\n".join(tail_lines)))
    else:
        if collapsed_lines:
            components.append(TextDisplay(content="\n".join(collapsed_lines)))
        if action_rows:
            components.append(Separator(divider=True, spacing=SeparatorSpacingSize.small))
            components.extend(action_rows)
        components.append(TextDisplay(content=metadata_line(text=footer_text)))

    container = Container(components=components, accent_color=IN_PROGRESS_COLOR)
    _clamp_container_text(container=container)
    return container


def build_final_container(
    round_state: BlackjackRound,
    results: list[BlackjackPlayerResult],
    dealer_steps: list[BlackjackDealerStep] | None = None,
) -> Container:
    """Returns a compact Components V2 container for a settled Blackjack table.

    Args:
        round_state (BlackjackRound): Settled Blackjack round state.
        results (list[BlackjackPlayerResult]): Settled results for each player whose
            settlement succeeded.
        dealer_steps (list[BlackjackDealerStep] | None): Rule-driven dealer draw steps, if played.
    """
    dealer_total = round_state.dealer_total()
    components: list[Component] = [
        *_build_dealer_components(
            round_state=round_state, hide_hole=False, dealer_steps=dealer_steps
        ),
        Separator(divider=True, spacing=SeparatorSpacingSize.small),
    ]
    results_by_user: dict[int, BlackjackPlayerResult] = {
        result.participant.user_id: result for result in results
    }
    for player_index, player in enumerate(round_state.players):
        if player_index > 0:
            components.append(Separator(divider=True, spacing=SeparatorSpacingSize.small))
        result = results_by_user.get(player.participant.user_id)
        settlement = result.settlement if result is not None else None
        components.append(
            _build_settled_player_component(
                player=player,
                round_state=round_state,
                settlement=settlement,
                dealer_total=dealer_total,
                settlement_failed=result is None,
            )
        )
    net_delta = sum(result.settlement.delta for result in results)
    container = Container(components=components, accent_color=delta_color(delta=net_delta))
    _clamp_container_text(container=container)
    return container


class BlackjackLobbyView(BaseGameLobbyView):
    """Join / leave / start lobby for a Blackjack game session."""

    max_players = MAX_BLACKJACK_PLAYERS

    def __init__(  # noqa: PLR0913 -- lobby owns all table dependencies
        self,
        owner: GameParticipant,
        requested_bet: int,
        rng: Random,
        prepare_participant: PrepareParticipant,
        refresh_participants: RefreshParticipants,
        bot_user_id: int | None = None,
        extra_initial_participants: list[GameParticipant] | None = None,
        shoe_store: BlackjackShoeStore | None = None,
        channel_id: int = 0,
    ) -> None:
        """Initializes a Blackjack lobby with its table wager.

        Args:
            owner (GameParticipant): Table owner who opened the lobby.
            requested_bet (int): Base table wager.
            rng (Random): Random source used for card draws and shuffles.
            prepare_participant (PrepareParticipant): Validator for users pressing Join.
            refresh_participants (RefreshParticipants): Balance re-checker run at Start.
            bot_user_id (int | None): Discord user ID of the bot player, if seated.
            extra_initial_participants (list[GameParticipant] | None): Additional
                participants pre-seated at lobby creation.
            shoe_store (BlackjackShoeStore | None): Per-channel persistent shoe store.
            channel_id (int): Discord channel ID owning the persistent shoe.
        """
        super().__init__(
            owner=owner,
            rng=rng,
            prepare_participant=prepare_participant,
            refresh_participants=refresh_participants,
            timeout=BLACKJACK_ACTION_TIMEOUT_SECONDS,
            extra_initial_participants=extra_initial_participants,
        )
        self.requested_bet = requested_bet
        self.bot_user_id = bot_user_id
        self._shoe_store = shoe_store
        self._channel_id = channel_id

    def lobby_container(self, status: str | None = None) -> Container:
        """Returns the Blackjack lobby container from current participants.

        Args:
            status (str | None): Optional status line placed under the lobby title.
        """
        return build_blackjack_lobby_container(
            owner=self.owner,
            participants=self.participants,
            requested_bet=self.requested_bet,
            max_players=MAX_BLACKJACK_PLAYERS,
            status=status,
            action_rows=self.build_action_rows(),
        )

    async def _start_game(self, interaction: Interaction[commands.Bot]) -> bool:
        """Deals the table and replaces the lobby message with the game view."""
        message = interaction.message
        if message is None:
            async with self._lock:
                self._started = False
            return False
        shoe: list[Card] | None = None
        shoe_generation = 0
        if self._shoe_store is not None:
            shoe, shoe_generation = self._shoe_store.take_shoe(
                channel_id=self._channel_id, rng=self.rng
            )
        try:
            round_state = BlackjackRound.from_participants(
                rng=self.rng, participants=self.participants, shoe=shoe
            )
            round_state.deal_initial()
            view = BlackjackView(
                round_state=round_state,
                owner=self.owner,
                bot_user_id=self.bot_user_id,
                shoe_store=self._shoe_store,
                channel_id=self._channel_id,
                # Off the payload: a user install in a server the bot is not in resolves no guild.
                guild_id=interaction.guild_id or 0,
                shoe_generation=shoe_generation,
            )
            view.message = message
            view.keep_press(interaction=interaction)
            if not round_state.finished:
                view.sync_buttons()
                await self._show_table(
                    interaction=interaction, payload=table_edit_kwargs(view=view)
                )
        except Exception:
            # No card of this deal was shown and the round dealt from its own copy, so the lobby
            # reopens and the shoe goes back whole.
            if self._shoe_store is not None and shoe is not None:
                self._shoe_store.put_back_shoe(channel_id=self._channel_id, cards=shoe)
            async with self._lock:
                self._started = False
            raise
        hand_over_seats(
            stakes={
                participant.user_id: max_round_loss(
                    bet=participant.bet, balance_at_start=participant.balance_at_start
                )
                for participant in self.participants
                if participant.user_id != self.bot_user_id
            },
            from_holder=self,
            to_holder=view,
        )
        if round_state.finished:
            # Not reopened on a raise: it can come after seats were paid, which a new deal would pay
            # again.
            await view.finalize(message=message, interaction=interaction)
            return True
        await view.maybe_play_bot_turn(message=message, interaction=interaction)
        return True


class BlackjackView(GameView):
    """Hit / Stand / Double / Split / Surrender / Insurance controls."""

    interaction_failure_log = "Blackjack action interaction failed"
    notice_failure_log = "Failed to send Blackjack action notice"

    def __init__(  # noqa: PLR0913 -- view needs table identity and bot/shoe context
        self,
        round_state: BlackjackRound,
        owner: GameParticipant,
        bot_user_id: int | None = None,
        shoe_store: BlackjackShoeStore | None = None,
        channel_id: int = 0,
        guild_id: int = 0,
        shoe_generation: int = 0,
    ) -> None:
        """Initializes the active Blackjack table view.

        Args:
            round_state (BlackjackRound): Active Blackjack round state.
            owner (GameParticipant): Table owner who opened the lobby.
            bot_user_id (int | None): Discord user ID of the bot player, if seated.
            shoe_store (BlackjackShoeStore | None): Per-channel persistent shoe store.
            channel_id (int): Discord channel ID where the table is running.
            guild_id (int): Discord guild ID where the table is running, or 0 outside a guild.
            shoe_generation (int): Generation token issued by `shoe_store.take_shoe`.
        """
        super().__init__(timeout=BLACKJACK_ACTION_TIMEOUT_SECONDS)
        self.round_state = round_state
        self.owner = owner
        self.bot_user_id = bot_user_id
        self._shoe_store = shoe_store
        self._channel_id = channel_id
        self._guild_id = guild_id
        self._shoe_generation = shoe_generation
        self._round_lock = asyncio.Lock()
        self._settled = False
        # Set once every seat's settlement has been attempted: until then the players stay seated.
        self._seats_released = False
        self._state_revision = 0
        self._background_tasks: set[asyncio.Task[None]] = set()
        self._action_buttons: dict[BotAction, Button[BlackjackView]] = {
            "hit": cast('Button["BlackjackView"]', self.hit),
            "stand": cast('Button["BlackjackView"]', self.stand),
            "double": cast('Button["BlackjackView"]', self.double),
            "split": cast('Button["BlackjackView"]', self.split),
            "surrender": cast('Button["BlackjackView"]', self.surrender),
        }
        self._insurance_buttons: tuple[Button[BlackjackView], Button[BlackjackView]] = (
            cast('Button["BlackjackView"]', self.insure_yes),
            cast('Button["BlackjackView"]', self.insure_no),
        )
        self.sync_buttons()

    def build_container(self) -> Container:
        """Returns the current in-progress V2 container with embedded controls."""
        return build_in_progress_container(
            round_state=self.round_state, action_rows=self.build_action_rows()
        )

    def holds_seats(self) -> bool:
        """Returns whether the table still holds its players' seats."""
        return not self._seats_released

    async def interaction_check(self, interaction: Interaction[commands.Bot]) -> bool:  # noqa: PLR0911 -- phase + identity gating naturally fans out into early returns
        """Returns whether `interaction` came from the active player or an undecided insurance seat.

        Args:
            interaction (Interaction[commands.Bot]): Component press interaction.
        """
        if self._settled:
            await self._send_notice(interaction=interaction, content="這局已經結束, 等下一局吧")
            return False
        if interaction.user is None:
            return False
        if self.round_state.phase == "insurance":
            player = self.round_state.find_player(user_id=interaction.user.id)
            if player is None:
                await self._send_notice(interaction=interaction, content="你不在這個牌桌")
                return False
            if player.insurance_resolved:
                await self._send_notice(interaction=interaction, content="你已決定過保險")
                return False
            return True
        active = self.round_state.peek_active_player()
        if active is not None and interaction.user.id == active.participant.user_id:
            return True
        if active is not None:
            await self._send_notice(
                interaction=interaction, content=f"現在輪到 {active.participant.display_name}"
            )
            return False
        await self._send_notice(interaction=interaction, content="這局已經不能操作了")
        return False

    async def on_timeout(self) -> None:
        """Auto-resolves the round when nobody clicked in time."""
        if self.message is None:
            return
        await self.finalize(message=self.message, interaction=self.last_press)

    async def _run_player_action(
        self, interaction: Interaction[commands.Bot], apply: Callable[..., object]
    ) -> None:
        """Runs one active-player action under `self._round_lock`, then refreshes the table."""
        await interaction.response.defer()
        self.keep_press(interaction=interaction)
        if interaction.message is None or interaction.user is None:
            return
        async with self._round_lock:
            if self._settled or self.round_state.finished:
                await self._send_notice(
                    interaction=interaction, content="這局已經結束, 等下一局吧"
                )
                return
            active = self.round_state.active_player()
            if active is None:
                await self._finalize_locked(message=interaction.message, interaction=interaction)
                return
            try:
                apply(user_id=interaction.user.id)
            except ValueError:
                await self._reject_stale_action_locked(
                    interaction=interaction, message=interaction.message
                )
                return
            self._state_revision += 1
            if self.round_state.finished:
                await self._finalize_locked(message=interaction.message, interaction=interaction)
                return
            await self._edit_in_progress_locked(
                message=interaction.message, interaction=interaction
            )
            await self._maybe_play_bot_turn_locked(
                message=interaction.message, interaction=interaction
            )

    @nextcord.ui.button(
        label="要牌", emoji="🃏", style=ButtonStyle.primary, custom_id="bj:hit", row=0
    )
    async def hit(
        self, _button: Button[BlackjackView], interaction: Interaction[commands.Bot]
    ) -> None:
        """Handles the active player's Hit button.

        Args:
            _button (Button[BlackjackView]): Clicked Hit button.
            interaction (Interaction[commands.Bot]): Button press interaction.
        """
        await self._run_player_action(interaction=interaction, apply=self.round_state.hit)

    @nextcord.ui.button(
        label="停牌", emoji="✋", style=ButtonStyle.secondary, custom_id="bj:stand", row=0
    )
    async def stand(
        self, _button: Button[BlackjackView], interaction: Interaction[commands.Bot]
    ) -> None:
        """Handles the active player's Stand button.

        Args:
            _button (Button[BlackjackView]): Clicked Stand button.
            interaction (Interaction[commands.Bot]): Button press interaction.
        """
        await self._run_player_action(interaction=interaction, apply=self.round_state.stand)

    @nextcord.ui.button(
        label="加倍", emoji="⚡", style=ButtonStyle.success, custom_id="bj:double", row=0
    )
    async def double(
        self, _button: Button[BlackjackView], interaction: Interaction[commands.Bot]
    ) -> None:
        """Doubles the active hand's bet and finishes it after one draw.

        Args:
            _button (Button[BlackjackView]): Clicked Double button.
            interaction (Interaction[commands.Bot]): Button press interaction.
        """
        await self._run_player_action(interaction=interaction, apply=self.round_state.double_down)

    @nextcord.ui.button(
        label="分牌", emoji="✂️", style=ButtonStyle.success, custom_id="bj:split", row=0
    )
    async def split(
        self, _button: Button[BlackjackView], interaction: Interaction[commands.Bot]
    ) -> None:
        """Splits the active pair into two sibling sub-hands.

        Args:
            _button (Button[BlackjackView]): Clicked Split button.
            interaction (Interaction[commands.Bot]): Button press interaction.
        """
        await self._run_player_action(interaction=interaction, apply=self.round_state.split)

    @nextcord.ui.button(
        label="投降", emoji="🏳️", style=ButtonStyle.danger, custom_id="bj:surrender", row=0
    )
    async def surrender(
        self, _button: Button[BlackjackView], interaction: Interaction[commands.Bot]
    ) -> None:
        """Surrenders the active hand for a half-bet refund.

        Args:
            _button (Button[BlackjackView]): Clicked Surrender button.
            interaction (Interaction[commands.Bot]): Button press interaction.
        """
        await self._run_player_action(interaction=interaction, apply=self.round_state.surrender)

    async def _run_insurance_action(
        self,
        interaction: Interaction[commands.Bot],
        decide: Callable[..., Coroutine[Any, Any, bool]],
    ) -> None:
        """Runs one insurance decision under `self._round_lock`, then refreshes the table."""
        await interaction.response.defer()
        self.keep_press(interaction=interaction)
        if interaction.message is None:
            return
        async with self._round_lock:
            if self._settled:
                await self._send_notice(
                    interaction=interaction, content="這局已經結束, 等下一局吧"
                )
                return
            if interaction.user is None:
                return
            decided = await decide(
                interaction=interaction, message=interaction.message, user_id=interaction.user.id
            )
            if not decided:
                return
            self._state_revision += 1
            if self.round_state.finished:
                await self._finalize_locked(message=interaction.message, interaction=interaction)
                return
            await self._edit_in_progress_locked(
                message=interaction.message, interaction=interaction
            )
            await self._maybe_play_bot_turn_locked(
                message=interaction.message, interaction=interaction
            )

    async def _take_insurance_locked(
        self, interaction: Interaction[commands.Bot], message: Message, user_id: int
    ) -> bool:
        """Buys half-bet insurance for one seat; False when the round refused it."""
        try:
            self.round_state.take_insurance(user_id=user_id)
        except ValueError as error:
            await self._send_notice(
                interaction=interaction, content=_insurance_refusal_notice(error=error)
            )
            await self._edit_in_progress_locked(message=message, interaction=interaction)
            return False
        return True

    async def _decline_insurance_locked(
        self, interaction: Interaction[commands.Bot], message: Message, user_id: int
    ) -> bool:
        """Declines insurance for one seat; False when the round refused it."""
        try:
            self.round_state.decline_insurance(user_id=user_id)
        except ValueError:
            await self._edit_in_progress_locked(message=message, interaction=interaction)
            return False
        return True

    @nextcord.ui.button(
        label="保險 ½", emoji="🛡️", style=ButtonStyle.success, custom_id="bj:insure_yes", row=1
    )
    async def insure_yes(
        self, _button: Button[BlackjackView], interaction: Interaction[commands.Bot]
    ) -> None:
        """Takes insurance for the calling player.

        Args:
            _button (Button[BlackjackView]): Clicked Take Insurance button.
            interaction (Interaction[commands.Bot]): Button press interaction.
        """
        await self._run_insurance_action(
            interaction=interaction, decide=self._take_insurance_locked
        )

    @nextcord.ui.button(
        label="不保險", emoji="❌", style=ButtonStyle.secondary, custom_id="bj:insure_no", row=1
    )
    async def insure_no(
        self, _button: Button[BlackjackView], interaction: Interaction[commands.Bot]
    ) -> None:
        """Declines insurance for the calling player.

        Args:
            _button (Button[BlackjackView]): Clicked Decline Insurance button.
            interaction (Interaction[commands.Bot]): Button press interaction.
        """
        await self._run_insurance_action(
            interaction=interaction, decide=self._decline_insurance_locked
        )

    async def finalize(
        self, message: Message, interaction: Interaction[commands.Bot] | None
    ) -> None:
        """Settles every player at most once and publishes the final table.

        Args:
            message (Message): Public table message.
            interaction (Interaction[commands.Bot] | None): Press whose token drives the
                final edits and deletion while alive.
        """
        async with self._round_lock:
            await self._finalize_locked(message=message, interaction=interaction)

    async def maybe_play_bot_turn(
        self, message: Message, interaction: Interaction[commands.Bot]
    ) -> None:
        """Drives the bot's consecutive turns under the round lock.

        Args:
            message (Message): Public table message.
            interaction (Interaction[commands.Bot]): Press whose token drives the table edits.
        """
        async with self._round_lock:
            await self._maybe_play_bot_turn_locked(message=message, interaction=interaction)

    async def _maybe_play_bot_turn_locked(
        self, message: Message, interaction: Interaction[commands.Bot]
    ) -> None:
        """Plays consecutive bot moves until the bot no longer owns the next table decision."""
        if self.bot_user_id is None:
            return
        bot_user_id = self.bot_user_id
        steps = 0
        while not self._settled and not self.round_state.finished:
            if steps >= MAX_BOT_TURN_STEPS:
                logfire.error(
                    "Bot turn loop exceeded step limit; breaking to prevent hang",
                    bot_user_id=bot_user_id,
                    state_revision=self._state_revision,
                )
                return
            bot_seat = self._pending_bot_seat(bot_user_id=bot_user_id)
            if bot_seat is None:
                return
            before_revision = self._state_revision
            if self.round_state.phase == "insurance":
                action_label = "insurance"
                await self._dispatch_bot_insurance_locked(
                    message=message, bot_player=bot_seat, interaction=interaction
                )
            else:
                action_label = "action"
                await self._dispatch_bot_action_locked(
                    message=message, active=bot_seat, interaction=interaction
                )
            steps += 1
            if self._state_revision == before_revision:
                logfire.error(
                    "Bot {action_label} dispatch did not advance state; breaking",
                    action_label=action_label,
                    bot_user_id=bot_user_id,
                    state_revision=self._state_revision,
                )
                return
            if self._pending_bot_seat(bot_user_id=bot_user_id) is not None:
                await asyncio.sleep(delay=BOT_TURN_EDIT_DELAY_SECONDS)

    def _pending_bot_seat(self, bot_user_id: int) -> BlackjackPlayerHand | None:
        """Returns the bot's seat while the bot owns the next immediate table decision."""
        if self._settled or self.round_state.finished:
            return None
        if self.round_state.phase == "insurance":
            bot_player = self.round_state.find_player(user_id=bot_user_id)
            if bot_player is None or bot_player.insurance_resolved:
                return None
            return bot_player
        if self.round_state.phase != "player_actions":
            return None
        active = self.round_state.active_player()
        if active is None or active.participant.user_id != bot_user_id:
            return None
        return active

    async def _dispatch_bot_insurance_locked(
        self,
        message: Message,
        bot_player: BlackjackPlayerHand,
        interaction: Interaction[commands.Bot],
    ) -> None:
        """Applies the bot's deterministic count-based insurance decision."""
        user_id = bot_player.participant.user_id
        take_insurance = bot_takes_insurance(
            shoe=self.round_state.shoe, dealer_cards=self.round_state.dealer
        )
        try:
            if take_insurance:
                self.round_state.take_insurance(user_id=user_id)
            else:
                self.round_state.decline_insurance(user_id=user_id)
        except InsuranceBetTooSmallError:
            # Expected on a 1-point bet, and the seat is still open, so the decline cannot fail.
            logfire.info(
                "Bot bet too small to insure; declining",
                user_id=user_id,
                bet=bot_player.participant.bet,
            )
            self.round_state.decline_insurance(user_id=user_id)
        except ValueError as exc:
            logfire.warn(
                "Bot insurance action rejected; declining as fallback",
                user_id=user_id,
                take_insurance=take_insurance,
                _exc_info=exc,
            )
            try:
                self.round_state.decline_insurance(user_id=user_id)
            except ValueError as decline_exc:
                # Bot seat stays unresolved; the loop ends at MAX_BOT_TURN_STEPS or the
                # timeout path closes the phase via decline_insurance_for_all_unresolved.
                logfire.warn(
                    "Bot insurance fallback decline also rejected; seat left unresolved",
                    user_id=user_id,
                    phase=self.round_state.phase,
                    _exc_info=decline_exc,
                )
        self._state_revision += 1
        if self.round_state.finished:
            await self._finalize_locked(message=message, interaction=interaction)
            return
        await self._edit_in_progress_locked(message=message, interaction=interaction)

    async def _dispatch_bot_action_locked(
        self, message: Message, active: BlackjackPlayerHand, interaction: Interaction[commands.Bot]
    ) -> None:
        """Computes the bot's deterministic action on its active hand, then applies it."""
        hand = self.round_state.active_hand()
        if hand is None:
            return
        allowed = self.round_state.allowed_actions()
        chosen_action = await asyncio.to_thread(
            choose_bot_action,
            hand_cards=list(hand.cards),
            dealer_cards=list(self.round_state.dealer),
            shoe=list(self.round_state.shoe),
            allowed_actions=allowed,
            bet=hand.bet,
        )
        applied = self._apply_bot_action(
            user_id=active.participant.user_id, action=chosen_action, allowed=allowed
        )
        if not applied:
            with contextlib.suppress(ValueError):
                self.round_state.stand(user_id=active.participant.user_id)
        self._state_revision += 1
        if self.round_state.finished:
            await self._finalize_locked(message=message, interaction=interaction)
            return
        await self._edit_in_progress_locked(message=message, interaction=interaction)

    def _apply_bot_action(
        self, user_id: int, action: BotAction, allowed: tuple[BotAction, ...]
    ) -> bool:
        """Routes the bot's chosen action through the BlackjackRound API, returning success."""
        if action not in allowed:
            return False
        try:
            if action == "hit":
                self.round_state.hit(user_id=user_id)
            elif action == "stand":
                self.round_state.stand(user_id=user_id)
            elif action == "double":
                self.round_state.double_down(user_id=user_id)
            elif action == "split":
                self.round_state.split(user_id=user_id)
            elif action == "surrender":
                self.round_state.surrender(user_id=user_id)
        except ValueError as exc:
            logfire.warn(
                "Bot action raised on BlackjackRound; falling back",
                user_id=user_id,
                action=action,
                _exc_info=exc,
            )
            return False
        return True

    def sync_buttons(self) -> None:
        """Shows only the controls that are currently actionable."""
        for button in self._action_buttons.values():
            set_view_item_visible(view=self, item=button, visible=False)
        for button in self._insurance_buttons:
            set_view_item_visible(view=self, item=button, visible=False)

        if self._settled or self.round_state.finished:
            return
        if self.round_state.phase == "insurance":
            for button in self._insurance_buttons:
                button.disabled = False
                set_view_item_visible(view=self, item=button, visible=True)
            return

        allowed = self.round_state.allowed_actions()
        for action, button in self._action_buttons.items():
            button.disabled = False
            set_view_item_visible(view=self, item=button, visible=action in allowed)

    async def _edit_in_progress_locked(
        self, message: Message, interaction: Interaction[commands.Bot]
    ) -> None:
        """Refreshes the table V2 container while holding the round lock.

        Non-fatal edit failures are logged rather than raised so a transient Discord error
        cannot strand a bot turn or later action.
        """
        self.keep_press(interaction=interaction)
        self.sync_buttons()
        try:
            await interaction.edit_original_message(**table_edit_kwargs(view=self))
        # Broad on purpose: a failed intermediate refresh must not strand bot turns or later moves.
        except Exception as exc:
            report_discord_failure(
                error=exc,
                not_found_message="Blackjack table message gone before an in-progress edit",
                forbidden_message="Discord refused an in-progress Blackjack table edit",
                other_message="In-progress Blackjack table edit failed",
                channel_id=self._channel_id,
                message_id=message.id,
            )

    async def _reject_stale_action_locked(
        self, interaction: Interaction[commands.Bot], message: Message
    ) -> None:
        """Sends a private stale-action notice and refreshes the table."""
        await self._send_notice(interaction=interaction, content="這個操作已經失效，請看最新牌桌")
        await self._edit_in_progress_locked(message=message, interaction=interaction)

    async def _finalize_locked(
        self, message: Message, interaction: Interaction[commands.Bot] | None
    ) -> None:
        """Applies settlements and publishes the final table container once.

        A seat whose settlement raises is left unsettled and gets no history row; the other seats
        still settle and the table still publishes.
        """
        if self._settled:
            return
        self._settled = True
        try:
            await self._settle_round_locked(message=message, interaction=interaction)
        finally:
            self._seats_released = True
            release_seats(
                user_ids=[player.participant.user_id for player in self.round_state.players],
                holder=self,
            )

    async def _settle_round_locked(
        self, message: Message, interaction: Interaction[commands.Bot] | None
    ) -> None:
        """Plays the dealer out, settles every seat and publishes the final table."""
        self._state_revision += 1
        if not self.round_state.finished:
            self.round_state.stand_all_remaining()
        self._disable_buttons()
        self.stop()
        await self._safe_edit_view_locked(message=message, interaction=interaction)
        logfire.debug(
            "Blackjack finalize started",
            players=len(self.round_state.players),
            channel_id=self._channel_id,
        )

        if self.round_state.peeked_blackjack:
            await self._animate_peek_locked(message=message, interaction=interaction)

        dealer_steps = self.round_state.play_dealer()
        logfire.debug(
            "Blackjack dealer phase done",
            dealer_total=self.round_state.dealer_total(),
            channel_id=self._channel_id,
        )

        if self._shoe_store is not None:
            self._shoe_store.save_shoe(
                channel_id=self._channel_id,
                cards=self.round_state.shoe,
                generation=self._shoe_generation,
            )

        vip_by_user: dict[int, bool] = {}
        try:
            vip_by_user = await get_vips(
                user_ids=[player.participant.user_id for player in self.round_state.players]
            )
        # Broad on purpose: falling back to per-seat lookup preserves per-seat failure isolation.
        except Exception as exc:
            logfire.warn(
                "Batch VIP lookup failed; falling back to per-seat lookup",
                channel_id=self._channel_id,
                message_id=message.id,
                error_type=type(exc).__name__,
                _exc_info=exc,
            )

        results: list[BlackjackPlayerResult] = []
        for player in self.round_state.players:
            try:
                settlement = await settle_blackjack_player(
                    round_state=self.round_state,
                    player=player,
                    is_vip=vip_by_user.get(player.participant.user_id),
                )
            # Broad on purpose: whatever the seat's write raised on, it rolled back and booked
            # nothing, so it must not keep the later seats from settling or the table from closing.
            except Exception as exc:
                logfire.error(
                    "Blackjack seat settlement failed; seat left unsettled",
                    user_id=player.participant.user_id,
                    channel_id=self._channel_id,
                    message_id=message.id,
                    error_type=type(exc).__name__,
                    _exc_info=exc,
                )
                continue
            results.append(
                BlackjackPlayerResult(participant=player.participant, settlement=settlement)
            )
        logfire.debug(
            "Blackjack settlement done", results=len(results), channel_id=self._channel_id
        )
        dealer_cards = list(self.round_state.dealer)
        dealer_total = self.round_state.dealer_total()
        spawn_tracked(
            coro=self._record_history_later(
                message=message,
                results=results,
                dealer_cards=dealer_cards,
                dealer_total=dealer_total,
            ),
            tasks=self._background_tasks,
            name="blackjack-round-history",
        )

        final_container = build_final_container(
            round_state=self.round_state, results=results, dealer_steps=dealer_steps
        )
        self.clear_items()
        landed = await publish_final_table(
            message=message,
            container=final_container,
            user_name=self.owner.account_name,
            game_name="Blackjack",
            interaction=interaction,
            channel_id=self._channel_id,
            message_id=message.id,
            players=len(self.round_state.players),
        )
        if landed:
            logfire.debug(
                "Blackjack final edit done", channel_id=self._channel_id, message_id=message.id
            )

    async def _safe_edit_locked(
        self,
        message: Message,
        interaction: Interaction[commands.Bot] | None,
        payload: dict[str, Any],
        step: str,
    ) -> None:
        """Edits the table on the way to settling; a failed edit is logged, never raised."""
        await edit_or_report(
            message=message,
            interaction=interaction,
            payload=payload,
            not_found_message="Blackjack table message gone before an edit",
            forbidden_message="Discord refused a Blackjack table edit",
            other_message="Blackjack table edit failed",
            step=step,
            channel_id=self._channel_id,
            message_id=message.id,
        )

    async def _safe_edit_view_locked(
        self, message: Message, interaction: Interaction[commands.Bot] | None
    ) -> None:
        """Refreshes only the view so disabled buttons are visible immediately."""
        await self._safe_edit_locked(
            message=message,
            interaction=interaction,
            payload=table_edit_kwargs(view=self),
            step="view",
        )

    async def _animate_peek_locked(
        self, message: Message, interaction: Interaction[commands.Bot] | None
    ) -> None:
        """Renders the dealer hole-card peek as a 2-stage reveal."""
        action_rows = self.build_action_rows()
        hidden_container = build_in_progress_container(
            round_state=self.round_state, force_show_hole=False, action_rows=action_rows
        )
        await self._safe_edit_locked(
            message=message,
            interaction=interaction,
            payload=table_edit_kwargs(view=StaticContainerView(container=hidden_container)),
            step="peek hidden",
        )
        await asyncio.sleep(delay=PEEK_REVEAL_DELAY_SECONDS)

        reveal_container = build_in_progress_container(
            round_state=self.round_state, force_show_hole=True, action_rows=action_rows
        )
        await self._safe_edit_locked(
            message=message,
            interaction=interaction,
            payload=table_edit_kwargs(view=StaticContainerView(container=reveal_container)),
            step="peek reveal",
        )
        await asyncio.sleep(delay=PEEK_REVEAL_DELAY_SECONDS)

    async def _record_history_later(
        self,
        message: Message,
        results: list[BlackjackPlayerResult],
        dealer_cards: list[Card],
        dealer_total: int,
    ) -> None:
        """Persists the settled round to the games-history store off the critical path."""
        try:
            await record_blackjack_history(
                round_id=uuid4().hex,
                channel_id=self._channel_id,
                guild_id=self._guild_id,
                message_id=message.id,
                bot_user_id=self.bot_user_id,
                results=results,
                dealer_cards=dealer_cards,
                dealer_total=dealer_total,
            )
        # Broad on purpose: history is off the critical path and runs as a background
        # task, so it must never disturb an already-settled round.
        except Exception as exc:
            logfire.warn(
                "Blackjack round history persistence failed",
                channel_id=self._channel_id,
                message_id=message.id,
                players=len(results),
                error_type=type(exc).__name__,
                _exc_info=exc,
            )

    async def wait_for_background_tasks(self) -> None:
        """Waits for the round's background tasks (round-history persistence) to finish."""
        while self._background_tasks:
            await asyncio.gather(*tuple(self._background_tasks))
