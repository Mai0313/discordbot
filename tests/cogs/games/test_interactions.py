"""Tests for the plumbing the game tables share: V2 serialization, edits, and final renders."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest
from nextcord.components import Container, TextDisplay

from discordbot.cogs.games.interactions import (
    DISCORD_V2_MAX_COMPONENTS,
    StaticContainerView,
    table_edit_kwargs,
    count_v2_components,
    publish_final_table,
    send_v2_private_followup,
    send_v2_ephemeral_response,
    container_text_utf16_length,
)

from tests.helpers.games import card, blackjack_view, blackjack_round
from tests.helpers.casting import (
    as_message,
    as_interaction,
    make_forbidden,
    make_not_found,
    make_server_error,
    make_invalid_webhook_token,
)
from tests.helpers.discord_mocks import FakeInteraction, FakeDiscordMessage
from tests.helpers.logfire_capture import capture_levels
from tests.helpers.message_cleanup import record_scheduled_deletes

if TYPE_CHECKING:
    from nextcord import HTTPException


async def test_blackjack_table_edit_payload_renders_v2_container_within_limits() -> None:
    """Table edits pass a V2 view whose serialized payload stays under Discord's caps."""
    round_state = blackjack_round(
        hands=[[card(rank="10"), card(rank="7", suit="♥")]],
        dealer=[card(rank="K", suit="♣"), card(rank="9", suit="♦")],
    )
    view = blackjack_view(round_state=round_state)

    payload = table_edit_kwargs(view=view)
    serialized = view.to_components()

    assert payload == {"view": view}
    assert len(serialized) == 1
    assert serialized[0]["type"] == 17
    assert count_v2_components(components=serialized) <= DISCORD_V2_MAX_COMPONENTS
    assert container_text_utf16_length(container=view.build_container()) <= 4_000


@pytest.mark.parametrize(
    argnames="failure",
    argvalues=[make_not_found(), RuntimeError("edit refused")],
    ids=["message_gone", "edit_refused"],
)
async def test_a_failed_final_render_still_schedules_the_table_for_deletion(
    monkeypatch: pytest.MonkeyPatch, failure: Exception
) -> None:
    """Settlement is committed before the final render, so a failed render never raises.

    Raising would also skip the deletion behind it, leaving the table up until a restart sweeps it.
    """
    scheduled = record_scheduled_deletes(monkeypatch=monkeypatch)
    message = FakeDiscordMessage()
    message.edit_failure = failure
    landed = await publish_final_table(
        message=as_message(fake=message),
        container=Container(components=[TextDisplay(content="settled")]),
        user_name="alice",
        game_name="Dragon Gate",
        interaction=None,
        message_id=message.id,
    )

    assert landed is False
    assert (scheduled.messages, scheduled.user_names) == ([message], ["alice"])


@pytest.mark.parametrize(
    argnames=("failure", "report"),
    argvalues=[
        (make_not_found(message="Unknown Webhook"), ("info", False)),
        (make_invalid_webhook_token(), ("info", False)),
        (make_forbidden(message="Missing Access"), ("warn", False)),
        (make_server_error(), ("warn", True)),
    ],
    ids=["token_404", "token_401", "token_refused", "token_broke"],
)
async def test_a_final_render_the_press_cannot_make_goes_through_the_channel(
    monkeypatch: pytest.MonkeyPatch, failure: HTTPException, report: tuple[str, bool]
) -> None:
    """A press's 404 may be its token rather than the message, which only the channel can tell.

    So any failure of the press is recorded and the render retried through the channel.
    """
    record_scheduled_deletes(monkeypatch=monkeypatch)
    reports = capture_levels(monkeypatch=monkeypatch, levels=("info", "warn"))
    message = FakeDiscordMessage()
    press = FakeInteraction(message=message)
    press.edit_failure = failure

    settled_container = Container(components=[TextDisplay(content="settled")])
    landed = await publish_final_table(
        message=as_message(fake=message),
        container=settled_container,
        user_name="alice",
        game_name="Dragon Gate",
        interaction=as_interaction(fake=press),
        message_id=message.id,
    )

    assert landed is True
    final_view = message.edits[-1]["view"]
    assert isinstance(final_view, StaticContainerView)
    assert final_view.is_finished()
    assert final_view.prevent_update is False
    assert final_view.container is settled_container
    assert final_view.to_components() == [settled_container.to_dict()]
    assert [(level, "_exc_info" in fields) for level, _, fields in reports] == [report]


async def test_v2_ephemeral_helpers_set_both_v2_and_ephemeral_flags() -> None:
    """Ephemeral V2 sends put ephemeral on `flags` too, since nextcord ignores `ephemeral=` when `flags` is set."""
    container = Container(components=[TextDisplay(content="private notice")])
    initial = FakeInteraction()
    await send_v2_ephemeral_response(interaction=as_interaction(fake=initial), container=container)
    sent_initial = initial.response.sent[0]
    initial_flags = sent_initial["flags"]
    assert sent_initial["ephemeral"] is True
    assert initial_flags is not None
    assert initial_flags.is_components_v2 is True
    assert initial_flags.ephemeral is True

    deferred = FakeInteraction()
    await send_v2_private_followup(interaction=as_interaction(fake=deferred), container=container)
    sent_followup = deferred.followup.sent[0]
    followup_flags = sent_followup["flags"]
    assert sent_followup["ephemeral"] is True
    assert followup_flags is not None
    assert followup_flags.is_components_v2 is True
    assert followup_flags.ephemeral is True
