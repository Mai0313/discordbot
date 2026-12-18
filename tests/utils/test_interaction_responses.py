"""Tests for the shared ephemeral interaction notice helper."""

from typing import NoReturn

import pytest

from discordbot.utils import interaction_responses as interactions

from tests.helpers.casting import as_interaction, make_not_found
from tests.helpers.discord_mocks import FakeUser, FakeInteraction
from tests.helpers.logfire_capture import capture_logs


async def test_ephemeral_notice_uses_initial_response_when_not_yet_done() -> None:
    """An unanswered interaction receives the notice on its initial response."""
    interaction = FakeInteraction(user=FakeUser(user_id=5), channel_id=6)

    await interactions.send_ephemeral_notice(
        interaction=as_interaction(fake=interaction), content="notice", log_message="notice failed"
    )

    assert interaction.response.sent == [{"content": "notice", "ephemeral": True}]
    assert interaction.followup.sent == []


async def test_ephemeral_notice_falls_back_to_followup_after_defer() -> None:
    """An already-deferred interaction sends the notice through its followup webhook."""
    interaction = FakeInteraction(user=FakeUser(user_id=5), channel_id=6)
    await interaction.response.defer(ephemeral=True)

    await interactions.send_ephemeral_notice(
        interaction=as_interaction(fake=interaction), content="notice", log_message="notice failed"
    )

    assert interaction.followup.sent == [{"content": "notice", "ephemeral": True}]


async def test_a_refused_ephemeral_notice_is_logged_with_who_it_was_for(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The notice is advisory, so a refusal raises nothing and logs whom it was meant for."""
    interaction = FakeInteraction(user=FakeUser(user_id=5), channel_id=6)

    async def refuse(**kwargs: object) -> NoReturn:
        """Fails the response the way Discord does once the token has expired."""
        del kwargs
        raise make_not_found(message="Unknown interaction")

    monkeypatch.setattr(target=interaction.response, name="send_message", value=refuse)
    warns = capture_logs(monkeypatch=monkeypatch, level="warn")

    await interactions.send_ephemeral_notice(
        interaction=as_interaction(fake=interaction), content="notice", log_message="notice failed"
    )

    assert [
        (message, fields["user_id"], fields["channel_id"], fields["error_type"])
        for message, fields in warns
    ] == [("notice failed", 5, 6, "NotFound")]
