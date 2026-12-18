"""Tests for the 射龍門 table view: its embeds, controls, presses and refusals."""

from __future__ import annotations

import re
from typing import Any, cast
import asyncio

import pytest

from discordbot.typings.games import GameParticipant
from discordbot.utils.logged_ui import LABEL_COMPONENT_TYPE
from discordbot.utils.number_text import compact_amount
from discordbot.utils.discord_embeds import utf16_length
from discordbot.cogs.games.dragon_gate import (
    ANTE,
    GAME_ID,
    MIN_BET,
    DragonGateError,
    DragonGateRound,
    DragonGateDirection,
    DragonGateTurnError,
    DragonGateTurnResult,
    DragonGatePlayerResult,
    DragonGateBetRangeError,
    DragonGateTableFinishedError,
    DragonGatePairChoiceRequiredError,
    DragonGatePairChoiceUnavailableError,
)
from discordbot.cogs.games.interactions import (
    DISCORD_V2_MAX_COMPONENTS,
    DISCORD_V2_TEXT_TOTAL_LIMIT,
    StaticContainerView,
    count_v2_components,
    container_text_utf16_length,
)
from discordbot.cogs.games.dragon_gate_views import (
    DRAGON_GATE_VISIBLE_PLAYER_LINES,
    DRAGON_GATE_VISIBLE_HISTORY_LINES,
    DragonGateView,
    DragonGateBetModal,
    DragonGateLobbyView,
    _direction_label,
    _parse_bet_amount,
    build_bet_preset_options,
    build_dragon_gate_history_text,
    build_dragon_gate_final_container,
    build_dragon_gate_lobby_container,
    build_dragon_gate_in_progress_container,
)
from discordbot.services.economy.presentation import amount_code, currency_text

from tests.helpers.games import (
    card,
    joins_as,
    lobby_button,
    component_ids,
    container_text,
    everyone_stays,
    attached_button,
)
from tests.helpers.casting import as_message, as_interaction, make_forbidden
from tests.helpers.economy import get_jackpot_pool
from tests.helpers.dragon_gate import (
    RiggedRandom,
    dragon_gate_seat,
    funded_dragon_gate_seat,
    record_jackpot_settlements,
)
from tests.helpers.discord_mocks import FakeUser, FakeInteraction, FakeDiscordMessage
from tests.helpers.message_cleanup import record_scheduled_deletes


def test_dragon_gate_containers_show_lobby_progress_and_final_state() -> None:
    """Each V2 container carries what a player reads: who sits, whose turn, how the table ended."""
    owner = dragon_gate_seat(user_id=1, display_name="Alice")
    bob = dragon_gate_seat(user_id=2, display_name="Bob")
    lobby = build_dragon_gate_lobby_container(
        owner=owner, participants=[owner, bob], jackpot=100_000, status="ready"
    )
    lobby_text = container_text(container=lobby)
    assert "Alice" in lobby_text
    assert "Bob" in lobby_text
    assert amount_code(amount=100_000, compact=True) in lobby_text
    assert "ready" in lobby_text

    round_state = DragonGateRound.from_participants(
        rng=RiggedRandom(choices=("3", "♠", "9", "♥", "7", "♣")), participants=[owner]
    )
    progress = build_dragon_gate_in_progress_container(round_state=round_state, jackpot=110_000)
    progress_text = container_text(container=progress)
    assert compact_amount(amount=110_000) in progress_text
    assert "3♠ 🂠 9♥" in progress_text
    assert "4 到 8 進球" in progress_text
    # Before any result, only the turn line names a player.
    assert "Alice" in progress_text

    result = round_state.resolve_bet(user_id=1, amount=10_000, jackpot=110_000)
    assert result.outcome == "gate_win"
    round_state.record_result(result=result)
    results = [
        DragonGatePlayerResult(
            participant=owner,
            delta=round_state.player_delta(user_id=1),
            final_balance=950_000,
            withdrawn=False,
        )
    ]
    final = build_dragon_gate_final_container(
        round_state=round_state, results=results, jackpot=109_900, reason="彩金池清空"
    )
    final_text = container_text(container=final)
    assert amount_code(amount=10_000, signed=True, compact=True) in final_text
    assert "彩金池清空" in final_text


async def test_dragon_gate_controls_hide_unavailable_actions() -> None:
    """Active controls are removed instead of left visible but disabled."""
    owner = dragon_gate_seat(user_id=1, display_name="Alice")

    normal_round = DragonGateRound.from_participants(
        rng=RiggedRandom(choices=("3", "♠", "9", "♥")), participants=[owner]
    )
    normal_view = DragonGateView(
        round_state=normal_round,
        owner=owner,
        jackpot_snapshot=100_000,
        final_balances={1: 1_000_000},
    )
    normal_view.sync_controls()
    assert component_ids(view=normal_view) == {"dg:bet", "dg:leave"}
    assert attached_button(view=normal_view, custom_id="dg:bet").disabled is False

    pair_round = DragonGateRound.from_participants(
        rng=RiggedRandom(choices=("7", "♠", "7", "♥", "8", "♣")), participants=[owner]
    )
    pair_view = DragonGateView(
        round_state=pair_round,
        owner=owner,
        jackpot_snapshot=100_000,
        final_balances={1: 1_000_000},
    )
    pair_view.sync_controls()
    assert component_ids(view=pair_view) == {"dg:higher", "dg:lower", "dg:leave"}

    pair_round.choose_pair_direction(user_id=1, direction="higher")
    pair_view.sync_controls()
    assert component_ids(view=pair_view) == {"dg:bet", "dg:leave"}
    assert attached_button(view=pair_view, custom_id="dg:bet").disabled is False


@pytest.mark.parametrize(
    argnames=("rank", "direction"),
    argvalues=[("A", "higher"), ("K", "lower")],
    ids=["ace", "king"],
)
async def test_an_ace_or_king_pair_table_goes_straight_to_the_bet(
    rank: str, direction: DragonGateDirection
) -> None:
    """With one winnable guess there is nothing to choose: no guess buttons, the guess shown."""
    owner = dragon_gate_seat(user_id=1, display_name="Alice")
    round_state = DragonGateRound.from_participants(
        rng=RiggedRandom(choices=(rank, "♠", rank, "♥")), participants=[owner]
    )
    view = DragonGateView(
        round_state=round_state,
        owner=owner,
        jackpot_snapshot=100_000,
        final_balances={1: 1_000_000},
    )
    view.sync_controls()

    assert component_ids(view=view) == {"dg:bet", "dg:leave"}
    text = container_text(
        container=build_dragon_gate_in_progress_container(round_state=round_state, jackpot=100_000)
    )
    assert _direction_label(direction=direction) in text


async def test_a_lobby_in_a_channel_the_bot_was_shut_out_of_still_opens_and_plays_its_table(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Every press edits the message it sits on through its own token, not through the channel.

    The lobby went up on the slash command's token, so it shows in a channel the server shut the
    bot out of afterwards, where every channel edit is refused. A start edited through the
    channel charges the antes for a table that never appears.
    """
    owner = await funded_dragon_gate_seat(user_id=1, display_name="Alice")
    bob = await funded_dragon_gate_seat(user_id=2, display_name="Bob")
    settlements = record_jackpot_settlements(monkeypatch=monkeypatch)

    message = FakeDiscordMessage()
    message.edit_failure = make_forbidden(message="Missing Access")
    view = DragonGateLobbyView(
        owner=owner,
        rng=RiggedRandom(choices=("3", "♠", "9", "♥", "7", "♣")),
        prepare_participant=joins_as(participant=bob),
        refresh_participants=everyone_stays,
        initial_jackpot=await get_jackpot_pool(game_id=GAME_ID),
    )
    view.message = as_message(fake=message)

    await lobby_button(view=view, label="加入").callback(
        as_interaction(fake=FakeInteraction(user=FakeUser(user_id=2), message=message))
    )
    assert isinstance(message.edits[-1]["view"], DragonGateLobbyView)

    owner_start = FakeInteraction(user=FakeUser(user_id=1), message=message)
    await lobby_button(view=view, label="開始").callback(as_interaction(fake=owner_start))
    table = message.edits[-1]["view"]
    assert isinstance(table, DragonGateView)
    assert owner_start.followup.sent == []
    assert len(settlements) == 2, "the antes were charged once and never handed back"
    assert {request.player_id: request.player_delta for request in settlements} == {
        1: -ANTE,
        2: -ANTE,
    }

    await table.submit_custom_bet(
        interaction=as_interaction(
            fake=FakeInteraction(user=FakeUser(user_id=1), message=message, custom_id="dg:bet")
        ),
        raw_amount=None,
        preset_value=str(MIN_BET),
    )
    assert len(settlements) == 3
    assert len(message.edits) == 3
    assert message.edits[-1]["view"] is table

    # Bob's gate is the filler's pair of twos, so he calls it before he may bet.
    await attached_button(view=table, custom_id="dg:higher").callback(
        as_interaction(
            fake=FakeInteraction(user=FakeUser(user_id=2), message=message, custom_id="dg:higher")
        )
    )
    assert len(message.edits) == 4
    await attached_button(view=table, custom_id="dg:leave").callback(
        as_interaction(
            fake=FakeInteraction(user=FakeUser(user_id=1), message=message, custom_id="dg:leave")
        )
    )
    assert len(message.edits) == 5, "Alice left and the table stayed open for Bob"
    assert message.edits[-1]["view"] is table

    await attached_button(view=table, custom_id="dg:leave").callback(
        as_interaction(
            fake=FakeInteraction(user=FakeUser(user_id=2), message=message, custom_id="dg:leave")
        )
    )
    assert isinstance(message.edits[-1]["view"], StaticContainerView), (
        "the last leave settled the table"
    )
    assert table.is_finished(), "the settled table stopped taking presses"


async def test_dragon_gate_view_rejects_non_active_and_invalid_custom_bet() -> None:
    """Only the active player can bet; the leave button is open to all seated."""
    alice = dragon_gate_seat(user_id=1, display_name="Alice")
    bob = dragon_gate_seat(user_id=2, display_name="Bob")
    round_state = DragonGateRound.from_participants(
        rng=RiggedRandom(choices=("3", "♠", "9", "♥")), participants=[alice, bob]
    )
    view = DragonGateView(
        round_state=round_state,
        owner=alice,
        jackpot_snapshot=100_000,
        final_balances={1: 1_000_000, 2: 1_000_000},
    )

    non_active = FakeInteraction(
        user=FakeUser(user_id=2), message=FakeDiscordMessage(), custom_id="dg:bet"
    )
    assert await view.interaction_check(interaction=as_interaction(fake=non_active)) is False
    assert [
        (sent["ephemeral"], "Alice" in str(sent["content"])) for sent in non_active.followup.sent
    ] == [(True, True)], "Bob is told privately whose turn it is"

    leave_ok = FakeInteraction(
        user=FakeUser(user_id=2), message=FakeDiscordMessage(), custom_id="dg:leave"
    )
    assert await view.interaction_check(interaction=as_interaction(fake=leave_ok)) is True

    invalid = FakeInteraction(user=FakeUser(user_id=1), message=FakeDiscordMessage())
    await view.submit_custom_bet(
        interaction=as_interaction(fake=invalid), raw_amount="not a number"
    )
    assert [sent["ephemeral"] for sent in invalid.followup.sent] == [True]
    assert round_state.last_result is None


async def _refusing_table(gate: tuple[str, str], bob: bool, finished: bool) -> DragonGateView:
    """Builds Alice's table on a 100,000 pool whose first gate is `gate`, dealt to her.

    `bob` seats Bob after her. `finished` withdraws every seat, leaving a round that is over
    while its view has not settled.
    """
    participants = [await funded_dragon_gate_seat(user_id=1, display_name="Alice")]
    if bob:
        participants.append(await funded_dragon_gate_seat(user_id=2, display_name="Bob"))
    low, high = gate
    round_state = DragonGateRound.from_participants(
        rng=RiggedRandom(choices=(low, "♠", high, "♥")), participants=participants
    )
    if finished:
        for participant in participants:
            round_state.withdraw(user_id=participant.user_id)
    return DragonGateView(
        round_state=round_state,
        owner=participants[0],
        jackpot_snapshot=100_000,
        final_balances={participant.user_id: 1_000_000 for participant in participants},
    )


@pytest.mark.parametrize(
    argnames=("gate", "bob", "finished", "broken_rule"),
    argvalues=[
        (("7", "7"), False, True, DragonGateTableFinishedError),
        (("7", "7"), True, False, DragonGateTurnError),
        (("3", "9"), False, False, DragonGatePairChoiceUnavailableError),
    ],
    ids=["table-over", "not-their-turn", "not-a-pair"],
)
async def test_a_refused_pair_guess_says_why(
    gate: tuple[str, str], bob: bool, finished: bool, broken_rule: type[DragonGateError]
) -> None:
    """A guess the round will not take answers with the notice for the rule it broke.

    With Bob seated, he is the one pressing; otherwise Alice is.
    """
    view = await _refusing_table(gate=gate, bob=bob, finished=finished)
    press = FakeInteraction(
        user=FakeUser(user_id=2 if bob else 1), message=FakeDiscordMessage(), custom_id="dg:higher"
    )

    await view._choose_direction(interaction=as_interaction(fake=press), direction="higher")

    notice = view._rule_error_notice(error=broken_rule("refused"))
    assert press.followup.sent == [{"content": notice, "ephemeral": True}]


@pytest.mark.parametrize(
    argnames=("gate", "bob", "finished", "raw_amount", "broken_rule", "quoted"),
    argvalues=[
        (("7", "7"), False, False, "20", DragonGatePairChoiceRequiredError, ()),
        (("3", "9"), False, True, "20", DragonGateTableFinishedError, ()),
        (("3", "9"), True, False, "20", DragonGateTurnError, ()),
        (("3", "9"), False, False, "5", DragonGateBetRangeError, (MIN_BET, 100_000)),
    ],
    ids=["guess-first", "table-over", "not-their-turn", "out-of-range"],
)
async def test_a_refused_bet_says_why(  # noqa: PLR0913 -- one parameter per column of the table
    gate: tuple[str, str],
    bob: bool,
    finished: bool,
    raw_amount: str,
    broken_rule: type[DragonGateError],
    quoted: tuple[int, ...],
) -> None:
    """A bet the round will not take answers with the notice for the rule it broke.

    With Bob seated, he is the one betting; otherwise Alice is.
    """
    view = await _refusing_table(gate=gate, bob=bob, finished=finished)
    press = FakeInteraction(user=FakeUser(user_id=2 if bob else 1), message=FakeDiscordMessage())

    await view.submit_custom_bet(interaction=as_interaction(fake=press), raw_amount=raw_amount)

    notice = view._rule_error_notice(error=broken_rule("refused"))
    assert press.followup.sent == [{"content": notice, "ephemeral": True}]
    for amount in quoted:
        assert currency_text(amount=amount, compact=True) in notice, "the range a bet must fall in"


async def test_a_press_on_a_round_with_no_turn_left_is_refused() -> None:
    """A round that is over before its view settles turns every turn-bound control away."""
    view = await _refusing_table(gate=("3", "9"), bob=False, finished=True)
    press = FakeInteraction(
        user=FakeUser(user_id=1), message=FakeDiscordMessage(), custom_id="dg:bet"
    )

    assert await view.interaction_check(interaction=as_interaction(fake=press)) is False
    assert press.followup.sent == [{"content": view._current_turn_notice(), "ephemeral": True}]


@pytest.mark.parametrize(argnames="control", argvalues=["custom", "preset", "higher", "leave"])
async def test_an_action_that_reaches_a_settled_table_is_told_it_is_over(
    monkeypatch: pytest.MonkeyPatch, control: str
) -> None:
    """An action landing after the table settled hears what a press on it does.

    The bet modal never passes the table's check, and a press that passed it before the
    table settled can reach the table only after; neither may end in silence.
    """
    alice = await funded_dragon_gate_seat(user_id=1, display_name="Alice")
    round_state = DragonGateRound.from_participants(
        rng=RiggedRandom(choices=("3", "♠", "9", "♥")), participants=[alice]
    )
    settlements = record_jackpot_settlements(monkeypatch=monkeypatch)
    message = FakeDiscordMessage()
    view = DragonGateView(
        round_state=round_state,
        owner=alice,
        jackpot_snapshot=100_000,
        final_balances={1: 1_000_000},
    )
    view.message = as_message(fake=message)
    await view.on_timeout()
    assert view._settled
    press = FakeInteraction(user=FakeUser(user_id=1), message=message)
    interaction = as_interaction(fake=press)

    if control == "custom":
        await view.submit_custom_bet(interaction=interaction, raw_amount="20000")
    elif control == "preset":
        await view.submit_custom_bet(
            interaction=interaction, raw_amount=None, preset_value=str(MIN_BET)
        )
    elif control == "higher":
        await view._choose_direction(interaction=interaction, direction="higher")
    else:
        await view._handle_leave(interaction=interaction)
    check = FakeInteraction(user=FakeUser(user_id=1), message=message)
    assert await view.interaction_check(interaction=as_interaction(fake=check)) is False

    assert press.followup.sent == check.followup.sent, "the same notice the settled table gives"
    assert [sent["ephemeral"] for sent in press.followup.sent] == [True]
    assert settlements == []


async def test_dragon_gate_bet_button_opens_modern_label_modal() -> None:
    """Clicking the bet button opens a ModernModal with Label-wrapped presets and custom input."""
    owner = dragon_gate_seat(user_id=1, display_name="Alice")
    round_state = DragonGateRound.from_participants(
        rng=RiggedRandom(choices=("3", "♠", "9", "♥")), participants=[owner]
    )
    view = DragonGateView(
        round_state=round_state,
        owner=owner,
        jackpot_snapshot=100_000,
        final_balances={1: 1_000_000},
    )
    press = FakeInteraction(user=FakeUser(user_id=1), message=FakeDiscordMessage())
    await attached_button(view=view, custom_id="dg:bet").callback(as_interaction(fake=press))

    assert press.response.modal_opened is True
    modal = press.response.opened_modal
    assert isinstance(modal, DragonGateBetModal)
    payload = modal.to_components()
    assert len(payload) == 2
    assert all(item["type"] == LABEL_COMPONENT_TYPE for item in payload)
    assert payload[0]["component"]["type"] == 3
    assert "disabled" not in payload[0]["component"]
    assert payload[0]["component"]["required"] is False
    assert payload[1]["component"]["type"] == 4
    assert "label" not in payload[1]["component"]
    assert [option.value for option in modal.preset.options] == [
        str(MIN_BET),
        "25000",
        "50000",
        "100000",
        "custom",
    ]


def test_bet_preset_options_filter_by_bounds_and_deduplicate() -> None:
    """Quick-chip presets drop out-of-range pool fractions and never repeat values."""
    equal_bounds = build_bet_preset_options(minimum=20, maximum=20, jackpot=100_000)
    assert [option.value for option in equal_bounds] == ["20", "custom"]

    capped_wallet = build_bet_preset_options(minimum=20, maximum=30_000, jackpot=100_000)
    assert [option.value for option in capped_wallet] == ["20", "25000", "30000", "custom"]
    assert "最大可下注" in capped_wallet[2].label


@pytest.mark.parametrize(
    argnames=("raw", "expected"),
    argvalues=[
        ("15,000", 15_000),
        ("15k", 15_000),
        ("1.5K", 1_500),
        ("2.5m", 2_500_000),
        ("0k", None),
        ("-10k", None),
        ("1.2345k", None),
        ("abc", None),
        ("", None),
    ],
)
def test_parse_bet_amount_supports_commas_and_k_m_units(raw: str, expected: int | None) -> None:
    """Custom bet parsing accepts commas and k/m multipliers while rejecting invalid amounts."""
    assert _parse_bet_amount(raw=raw) == expected


async def test_dragon_gate_bet_modal_dispatch_resolves_custom_over_preset(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Modal submit resolves custom text over preset, falls back to preset, and rejects empty."""
    owner = await funded_dragon_gate_seat(user_id=1, display_name="Alice")
    pool = await get_jackpot_pool(game_id=GAME_ID)
    round_state = DragonGateRound.from_participants(
        rng=RiggedRandom(choices=("3", "♠", "9", "♥", "7", "♣", "3", "♦", "9", "♣", "7", "♦")),
        participants=[owner],
    )
    settlements = record_jackpot_settlements(monkeypatch=monkeypatch)
    message = FakeDiscordMessage()
    view = DragonGateView(
        round_state=round_state, owner=owner, jackpot_snapshot=pool, final_balances={1: 1_000_000}
    )
    view.message = as_message(fake=message)

    # Custom input ("0.1k") overrides selected preset ("250").
    modal_override = DragonGateBetModal(view=view, minimum=MIN_BET, maximum=pool, jackpot=pool)
    override_submit = FakeInteraction(user=FakeUser(user_id=1), message=message)
    override_submit.data = cast(
        "Any",
        {
            "custom_id": modal_override.custom_id,
            "components": [
                {
                    "type": LABEL_COMPONENT_TYPE,
                    "component": {"custom_id": "dg:modal_preset", "values": ["250"]},
                },
                {
                    "type": LABEL_COMPONENT_TYPE,
                    "component": {"custom_id": "dg:modal_amount", "value": "0.1k"},
                },
            ],
        },
    )
    await modal_override._scheduled_task(interaction=as_interaction(fake=override_submit))
    assert settlements[-1].player_delta == 100

    # Blank custom input falls back to selected preset ("250").
    modal_preset = DragonGateBetModal(view=view, minimum=MIN_BET, maximum=pool, jackpot=pool)
    preset_submit = FakeInteraction(user=FakeUser(user_id=1), message=message)
    preset_submit.data = cast(
        "Any",
        {
            "custom_id": modal_preset.custom_id,
            "components": [
                {
                    "type": LABEL_COMPONENT_TYPE,
                    "component": {"custom_id": "dg:modal_preset", "values": ["250"]},
                },
                {
                    "type": LABEL_COMPONENT_TYPE,
                    "component": {"custom_id": "dg:modal_amount", "value": ""},
                },
            ],
        },
    )
    await modal_preset._scheduled_task(interaction=as_interaction(fake=preset_submit))
    assert settlements[-1].player_delta == 250

    # Selecting "custom" with blank text sends an ephemeral validation notice.
    modal_empty = DragonGateBetModal(view=view, minimum=MIN_BET, maximum=pool, jackpot=pool)
    empty_submit = FakeInteraction(user=FakeUser(user_id=1), message=message)
    empty_submit.data = cast(
        "Any",
        {
            "custom_id": modal_empty.custom_id,
            "components": [
                {
                    "type": LABEL_COMPONENT_TYPE,
                    "component": {"custom_id": "dg:modal_preset", "values": ["custom"]},
                },
                {
                    "type": LABEL_COMPONENT_TYPE,
                    "component": {"custom_id": "dg:modal_amount", "value": "   "},
                },
            ],
        },
    )
    await modal_empty._scheduled_task(interaction=as_interaction(fake=empty_submit))
    assert [sent["ephemeral"] for sent in empty_submit.followup.sent] == [True]
    assert len(settlements) == 2


async def test_dragon_gate_custom_bet_modal_allows_formatted_maximum() -> None:
    """Custom bet input length fits formatted maximums and compact unit inputs."""
    owner = dragon_gate_seat(user_id=1, display_name="Alice")
    round_state = DragonGateRound.from_participants(
        rng=RiggedRandom(choices=("3", "♠", "9", "♥")), participants=[owner]
    )
    view = DragonGateView(
        round_state=round_state,
        owner=owner,
        jackpot_snapshot=1_000_000,
        final_balances={1: 1_000_000},
    )
    modal = DragonGateBetModal(view=view, minimum=10_000, maximum=1_000_000)

    assert modal.amount.max_length is not None
    assert modal.amount.max_length >= len("1,000,000")
    assert isinstance(modal.amount.placeholder, str)
    assert modal.amount.placeholder


@pytest.mark.parametrize(argnames="expired", argvalues=[False, True], ids=["live", "expired"])
@pytest.mark.parametrize(argnames="last", argvalues=["start", "bet", "direction", "leave"])
async def test_a_dragon_gate_table_left_to_time_out_in_a_shut_out_channel_closes_through_its_last_press(
    monkeypatch: pytest.MonkeyPatch, last: str, expired: bool
) -> None:
    """A timeout has no press of its own, so it renders and deletes through the last one.

    Whichever control that press was, the start included. Once its token has expired only the
    channel is left, which refuses the render.
    """
    owner = await funded_dragon_gate_seat(user_id=1, display_name="Alice")
    bob = await funded_dragon_gate_seat(user_id=2, display_name="Bob")
    record_jackpot_settlements(monkeypatch=monkeypatch)
    scheduled = record_scheduled_deletes(monkeypatch=monkeypatch)

    message = FakeDiscordMessage()
    message.edit_failure = make_forbidden(message="Missing Access")
    lobby = DragonGateLobbyView(
        owner=owner,
        rng=RiggedRandom(choices=("3", "♠", "9", "♥", "7", "♣")),
        prepare_participant=joins_as(participant=bob),
        refresh_participants=everyone_stays,
        initial_jackpot=await get_jackpot_pool(game_id=GAME_ID),
    )
    lobby.message = as_message(fake=message)
    await lobby_button(view=lobby, label="加入").callback(
        as_interaction(fake=FakeInteraction(user=FakeUser(user_id=2), message=message))
    )
    press = FakeInteraction(user=FakeUser(user_id=1), message=message)
    await lobby_button(view=lobby, label="開始").callback(as_interaction(fake=press))
    table = message.edits[-1]["view"]
    assert isinstance(table, DragonGateView)
    if last != "start":
        press = FakeInteraction(user=FakeUser(user_id=1), message=message, custom_id="dg:bet")
        await table.submit_custom_bet(
            interaction=as_interaction(fake=press), raw_amount=None, preset_value=str(MIN_BET)
        )
    # Bob's gate is the filler's pair of twos, so he calls it before he may bet.
    if last == "direction":
        press = FakeInteraction(user=FakeUser(user_id=2), message=message, custom_id="dg:higher")
        await attached_button(view=table, custom_id="dg:higher").callback(
            as_interaction(fake=press)
        )
    elif last == "leave":
        press = FakeInteraction(user=FakeUser(user_id=1), message=message, custom_id="dg:leave")
        await attached_button(view=table, custom_id="dg:leave").callback(
            as_interaction(fake=press)
        )
    assert press.edits[-1]["view"] is table, "the table is still open"
    press.expired = expired

    await table.on_timeout()

    assert isinstance(press.edits[-1]["view"], StaticContainerView) is not expired, (
        "the settled table landed via it"
    )
    assert scheduled.interactions == [press], "the delete rides the same press"


def test_dragon_gate_history_text_uses_account_name_for_code_block() -> None:
    """History code blocks use stable account names instead of long display names."""
    participant = GameParticipant(
        user_id=1,
        account_name="alice",
        display_name="Alice With A Very Long Server Nickname",
        bet=ANTE,
        balance_at_start=100_000,
        is_allin=False,
    )
    round_state = DragonGateRound.from_participants(
        rng=RiggedRandom(choices=("3", "♠", "9", "♥", "7", "♣")), participants=[participant]
    )
    result = round_state.resolve_bet(user_id=1, amount=10_000, jackpot=100_000)

    history_text = build_dragon_gate_history_text(history=[result], round_state=round_state)

    assert history_text is not None
    assert "alice" in history_text
    assert "Alice With A Very Long Server Nickname" not in history_text


def test_dragon_gate_containers_stay_inside_discord_v2_limits_at_their_worst() -> None:
    """A long round must not grow the V2 container past Discord's 4,000-char or 40-component cap."""
    longest_name = "w" * 32
    participants = [
        dragon_gate_seat(user_id=index, display_name=longest_name, balance=10**15)
        for index in range(1, DRAGON_GATE_VISIBLE_PLAYER_LINES + 1)
    ]
    round_state = DragonGateRound.from_participants(
        rng=RiggedRandom(choices=("3", "♠", "9", "♥", "7", "♣")), participants=participants
    )
    round_state.withdrawn_user_ids = {participant.user_id for participant in participants}
    for participant in participants:
        round_state.player_deltas[participant.user_id] = -(10**15)
    widest_turn = DragonGateTurnResult(
        turn_number=99_999,
        participant=participants[0],
        pillars=[card(rank="10"), card(rank="10", suit="♥")],
        third_card=card(rank="10", suit="♦"),
        bet=10**15,
        outcome="pair_pillar_hit",
        delta=-(10**15),
    )
    history = [
        widest_turn.model_copy(update={"turn_number": 90_000 + index})
        for index in range(DRAGON_GATE_VISIBLE_HISTORY_LINES * 3)
    ]
    results = [
        DragonGatePlayerResult(
            participant=participant,
            delta=-(10**15),
            final_balance=10**15,
            withdrawn=True,
            refunded_to_pool=10**15,
        )
        for participant in participants
    ]

    history_text = build_dragon_gate_history_text(history=history, round_state=round_state)
    in_progress = build_dragon_gate_in_progress_container(
        round_state=round_state, jackpot=10**15, history=history
    )
    final_container = build_dragon_gate_final_container(
        round_state=round_state,
        results=results,
        jackpot=10**15,
        reason="round over",
        history=history,
    )

    assert history_text is not None
    assert utf16_length(value=history_text) <= DISCORD_V2_TEXT_TOTAL_LIMIT
    assert container_text_utf16_length(container=in_progress) <= DISCORD_V2_TEXT_TOTAL_LIMIT
    assert container_text_utf16_length(container=final_container) <= DISCORD_V2_TEXT_TOTAL_LIMIT
    assert count_v2_components(components=[in_progress.to_dict()]) <= DISCORD_V2_MAX_COMPONENTS
    assert count_v2_components(components=[final_container.to_dict()]) <= DISCORD_V2_MAX_COMPONENTS
    # Dropped turns are counted rather than vanishing, and the newest are the ones kept.
    shown = [turn.turn_number for turn in history if str(turn.turn_number) in history_text]
    hidden = len(history) - len(shown)
    assert hidden > 0
    assert re.search(pattern=rf"(?<!\d){hidden}(?!\d)", string=history_text)
    assert shown == [turn.turn_number for turn in history[hidden:]]


def test_dragon_gate_containers_stay_within_utf16_limits_with_emoji_names() -> None:
    """Emoji nicknames double UTF-16 length; V2 containers trim cleanly within 4,000 units."""
    emoji_name = "🐉" * 32
    participants = [
        dragon_gate_seat(user_id=index, display_name=emoji_name, balance=10**15)
        for index in range(1, 20)
    ]
    round_state = DragonGateRound.from_participants(
        rng=RiggedRandom(choices=("3", "♠", "9", "♥", "7", "♣")), participants=participants
    )
    round_state.withdrawn_user_ids = {participant.user_id for participant in participants}
    for participant in participants:
        round_state.player_deltas[participant.user_id] = -(10**15)
    turn_template = DragonGateTurnResult(
        turn_number=99_999,
        participant=participants[0],
        pillars=[card(rank="10"), card(rank="10", suit="♥")],
        third_card=card(rank="10", suit="♦"),
        bet=10**15,
        outcome="pair_pillar_hit",
        delta=-(10**15),
    )
    history = [
        turn_template.model_copy(update={"turn_number": 90_000 + index}) for index in range(40)
    ]
    results = [
        DragonGatePlayerResult(
            participant=participant,
            delta=-(10**15),
            final_balance=10**15,
            withdrawn=True,
            refunded_to_pool=10**15,
        )
        for participant in participants
    ]

    final_container = build_dragon_gate_final_container(
        round_state=round_state,
        results=results,
        jackpot=10**15,
        reason="round over",
        history=history,
    )
    in_progress = build_dragon_gate_in_progress_container(
        round_state=round_state, jackpot=10**15, history=history
    )

    assert container_text_utf16_length(container=final_container) <= DISCORD_V2_TEXT_TOTAL_LIMIT
    assert container_text_utf16_length(container=in_progress) <= DISCORD_V2_TEXT_TOTAL_LIMIT
    assert container_text(container=final_container).count("```") % 2 == 0
    assert container_text(container=in_progress).count("```") % 2 == 0


def test_dragon_gate_in_progress_container_warns_when_active_balance_is_below_min_bet() -> None:
    """When a seated player's wallet sits below the minimum bet, the table tells them to leave."""
    owner = dragon_gate_seat(user_id=1, display_name="Alice", balance=15)
    round_state = DragonGateRound.from_participants(
        rng=RiggedRandom(choices=("3", "♠", "9", "♥")), participants=[owner]
    )
    container = build_dragon_gate_in_progress_container(
        round_state=round_state, jackpot=500, insufficient_balance=True
    )
    assert "不足最低下注" in container_text(container=container)


async def test_dragon_gate_keeps_newest_press_before_bet_write_so_timeout_rides_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`keep_press` runs right after `defer()` so even a cancelled bet updates `last_press`."""
    scheduled = record_scheduled_deletes(monkeypatch=monkeypatch)
    owner = await funded_dragon_gate_seat(user_id=1, display_name="Alice")
    message = FakeDiscordMessage()
    message.edit_failure = make_forbidden(message="Missing Access")
    round_state = DragonGateRound.from_participants(
        rng=RiggedRandom(choices=("3", "♠", "9", "♥")), participants=[owner]
    )
    table = DragonGateView(
        round_state=round_state,
        owner=owner,
        jackpot_snapshot=500,
        final_balances={owner.user_id: owner.balance_at_start},
    )
    stale_press = FakeInteraction(user=FakeUser(user_id=1), message=message)
    stale_press.expired = True
    table.message = as_message(fake=message)
    table.keep_press(interaction=as_interaction(fake=stale_press))

    seen_press_at_read: list[object] = []

    async def abort_balance_read(user_id: int) -> int:
        del user_id
        seen_press_at_read.append(table.last_press)
        raise asyncio.CancelledError

    monkeypatch.setattr("discordbot.cogs.games.dragon_gate_views.get_balance", abort_balance_read)
    bet_press = FakeInteraction(user=FakeUser(user_id=1), message=message, custom_id="dg:bet")
    with pytest.raises(asyncio.CancelledError):
        await table.submit_custom_bet(
            interaction=as_interaction(fake=bet_press), raw_amount=None, preset_value=str(MIN_BET)
        )

    assert seen_press_at_read == [bet_press]
    await table.on_timeout()
    assert isinstance(bet_press.edits[-1]["view"], StaticContainerView)
    assert (scheduled.messages, scheduled.interactions) == ([message], [bet_press])
