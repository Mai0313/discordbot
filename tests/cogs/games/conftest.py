"""Fixtures the games tests share."""

from collections.abc import Iterator

import pytest

from discordbot.cogs.games.card_emojis import clear_card_emojis

from tests.helpers.message_cleanup import ScheduledDeletes, record_scheduled_deletes


@pytest.fixture(autouse=True)
def _reset_card_emoji_cache() -> Iterator[None]:
    """Keeps the in-memory playing-card Application Emoji cache isolated per test."""
    clear_card_emojis()
    yield
    clear_card_emojis()


@pytest.fixture
def scheduled_cleanups(monkeypatch: pytest.MonkeyPatch) -> ScheduledDeletes:
    """Records each table the view hands to the public-message cleanup instead of scheduling it."""
    return record_scheduled_deletes(monkeypatch=monkeypatch)
