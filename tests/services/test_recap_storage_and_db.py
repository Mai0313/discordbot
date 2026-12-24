"""Unit tests for `RecapConfig`, `RecapStorage`, and `RecapDatabase`."""

import asyncio
from pathlib import Path
from datetime import datetime

import pytest
from pydantic import ValidationError

from discordbot.typings.config import RecapConfig, load_bot_config
from discordbot.utils.timezone import TAIWAN_TIMEZONE
from discordbot.services.recap.models import RecapMeta
from discordbot.services.recap.storage import RecapStorage
from discordbot.services.recap.database import RecapDatabase


def test_recap_config_defaults_and_validation(bot_config_isolated: Path) -> None:
    """Packaged `[global.recap]` defaults load cleanly and reject invalid overrides."""
    config = load_bot_config().global_config.recap
    assert config.enabled is True
    assert config.directory == "./data/recaps"
    assert config.generation_month == 12
    assert config.prewarm_enabled is True
    assert config.prewarm_start_day == 20
    assert config.min_messages == 100
    assert config.manual_min_messages == 5
    assert config.max_concurrency == 4
    assert config.max_retries == 3
    assert config.max_prompt_shows == 5

    bot_config_isolated.write_text(
        data="[global.recap]\ngeneration_month = 11\nmax_prompt_shows = 0\n", encoding="utf-8"
    )
    overridden = load_bot_config().global_config.recap
    assert overridden.generation_month == 11
    assert overridden.max_prompt_shows == 0

    with pytest.raises(expected_exception=ValidationError):
        RecapConfig(generation_month=13)
    with pytest.raises(expected_exception=ValidationError):
        RecapConfig(prewarm_start_day=0)
    with pytest.raises(expected_exception=ValidationError):
        RecapConfig(directory="   ")
    with pytest.raises(expected_exception=ValidationError):
        RecapConfig(min_messages=True)  # type: ignore[arg-type]


def test_recap_storage_atomic_save_load_and_cleanup(tmp_path: Path) -> None:
    """`RecapStorage` writes cards, `share_card.png`, and `meta.json` atomically and prunes stale cards."""
    storage = RecapStorage(root_dir=tmp_path / "recaps")
    meta = RecapMeta(
        scope_type="user",
        scope_id=1010833712956592200,
        year=2026,
        title="午夜毒舌教父",
        card_count=5,
        generated_at=datetime(2026, 12, 24, 15, 0, tzinfo=TAIWAN_TIMEZONE),
        model_name="gemini-4-neon",
        image_model_name="gemini-nano-banana-3",
        cost_usd=0.042,
        total_msgs=22267,
        has_cover_art=True,
        has_highlights_art=True,
        has_share_card=True,
    )
    cards = [f"PNG-{i}".encode() for i in range(1, 6)]
    share_bytes = b"SHARE-PNG"

    saved_paths = storage.save_recap(
        scope_type="user",
        scope_id=1010833712956592200,
        year=2026,
        meta=meta,
        cards=cards,
        share_card=share_bytes,
    )
    assert [p.name for p in saved_paths] == [
        "card_01.png",
        "card_02.png",
        "card_03.png",
        "card_04.png",
        "card_05.png",
    ]
    assert (
        storage.load_card_paths(scope_type="user", scope_id=1010833712956592200, year=2026)
        == saved_paths
    )
    share_path = storage.load_share_card_path(
        scope_type="user", scope_id=1010833712956592200, year=2026
    )
    assert share_path is not None
    assert share_path.read_bytes() == share_bytes
    loaded_meta = storage.load_meta(scope_type="user", scope_id=1010833712956592200, year=2026)
    assert loaded_meta is not None
    assert loaded_meta.title == "午夜毒舌教父"
    assert loaded_meta.has_share_card is True

    # Save a second year and confirm newest-first listing.
    storage.save_recap(
        scope_type="user",
        scope_id=1010833712956592200,
        year=2025,
        meta=meta.model_copy(update={"year": 2025, "card_count": 3}),
        cards=cards[:3],
    )
    assert storage.list_saved_years(scope_type="user", scope_id=1010833712956592200) == [
        2026,
        2025,
    ]

    # Overwriting with fewer cards prunes stale card_04.png / card_05.png and removes share_card.png.
    storage.save_recap(
        scope_type="user",
        scope_id=1010833712956592200,
        year=2026,
        meta=meta.model_copy(update={"card_count": 3, "has_share_card": False}),
        cards=cards[:3],
        share_card=None,
    )
    assert (
        len(storage.load_card_paths(scope_type="user", scope_id=1010833712956592200, year=2026))
        == 3
    )
    assert (
        storage.load_share_card_path(scope_type="user", scope_id=1010833712956592200, year=2026)
        is None
    )

    # Corrupt meta.json degrades to None without crashing.
    (
        storage.bundle_dir(scope_type="user", scope_id=1010833712956592200, year=2026)
        / "meta.json"
    ).write_text(data="{not json", encoding="utf-8")
    assert storage.load_meta(scope_type="user", scope_id=1010833712956592200, year=2026) is None

    with pytest.raises(expected_exception=ValueError, match="scope_id"):
        storage.bundle_dir(scope_type="user", scope_id=0, year=2026)
    with pytest.raises(expected_exception=ValueError, match="year"):
        storage.bundle_dir(scope_type="user", scope_id=1, year=1999)


async def test_recap_database_lifecycle_prompt_cap_and_force_reset() -> None:
    """Verifies state transitions, 5-show prompt cap, `viewed_at` suppression, and `force=True`."""
    db = RecapDatabase()
    uid = 424242424242424242

    rec = await db.upsert_pending(
        scope_type="user", scope_id=uid, year=2026, notify_on_ready=False
    )
    assert rec.status == "pending"
    assert rec.notify_on_ready is False
    assert rec.attempts == 0

    gen = await db.mark_generating(scope_type="user", scope_id=uid, year=2026)
    assert gen is not None
    assert gen.status == "generating"
    assert gen.attempts == 1

    # Requesting notify while generating flips `notify_on_ready=True` without resetting status.
    upgraded = await db.upsert_pending(
        scope_type="user", scope_id=uid, year=2026, notify_on_ready=True
    )
    assert upgraded.status == "generating"
    assert upgraded.notify_on_ready is True
    assert upgraded.attempts == 1

    # Failed attempt parks with truncated error, then retry succeeds.
    failed = await db.mark_failed(scope_type="user", scope_id=uid, year=2026, error="timeout")
    assert failed is not None
    assert failed.status == "failed"
    assert failed.last_error == "timeout"

    ready = await db.mark_ready(
        scope_type="user",
        scope_id=uid,
        year=2026,
        title="午夜毒舌教父",
        card_count=5,
        cost_usd=0.05,
    )
    assert ready is not None
    assert ready.status == "ready"
    assert ready.completed_at is not None
    assert await db.list_ready_years(scope_type="user", scope_id=uid) == [2026]

    # `upsert_pending(force=False)` NEVER resets a ready record.
    untouched = await db.upsert_pending(
        scope_type="user", scope_id=uid, year=2026, notify_on_ready=False, force=False
    )
    assert untouched.status == "ready"
    assert untouched.title == "午夜毒舌教父"

    # Pending DM notification list includes this ready record until marked notified.
    pending_dms = await db.list_pending_dm_notifications(year=2026)
    assert [r.scope_id for r in pending_dms] == [uid]
    assert await db.mark_dm_notified(scope_type="user", scope_id=uid, year=2026) is True
    assert await db.mark_dm_notified(scope_type="user", scope_id=uid, year=2026) is False
    assert await db.list_pending_dm_notifications(year=2026) == []

    # Prompt cap allows exactly 5 shows and refuses the 6th.
    results = [
        await db.consume_ready_prompt(scope_type="user", scope_id=uid, year=2026, max_shows=5)
        for _ in range(7)
    ]
    assert results == [True, True, True, True, True, False, False]

    # `force=True` cleanly resets status, attempts, prompt count, viewed_at, and notified_dm_at.
    reset = await db.upsert_pending(
        scope_type="user", scope_id=uid, year=2026, notify_on_ready=False, force=True
    )
    assert reset.status == "pending"
    assert reset.attempts == 0
    assert reset.prompt_shown_count == 0
    assert reset.viewed_at is None
    assert reset.notified_dm_at is None
    assert reset.completed_at is None

    # Re-mark ready and test `viewed_at` immediate suppression + concurrent prompt atomicity.
    await db.mark_ready(scope_type="user", scope_id=uid, year=2026, title="新版稱號", card_count=5)
    concurrent_claims = await asyncio.gather(
        db.consume_ready_prompt(scope_type="user", scope_id=uid, year=2026, max_shows=3),
        db.consume_ready_prompt(scope_type="user", scope_id=uid, year=2026, max_shows=3),
        db.consume_ready_prompt(scope_type="user", scope_id=uid, year=2026, max_shows=3),
        db.consume_ready_prompt(scope_type="user", scope_id=uid, year=2026, max_shows=3),
        db.consume_ready_prompt(scope_type="user", scope_id=uid, year=2026, max_shows=3),
    )
    assert sum(concurrent_claims) == 3

    # Opening the recap suppresses any remaining prompt impressions.
    await db.upsert_pending(scope_type="user", scope_id=uid, year=2026, force=True)
    await db.mark_ready(scope_type="user", scope_id=uid, year=2026, title="測試稱號", card_count=5)
    assert (
        await db.consume_ready_prompt(scope_type="user", scope_id=uid, year=2026, max_shows=5)
        is True
    )
    assert await db.mark_viewed(scope_type="user", scope_id=uid, year=2026) is True
    assert await db.mark_viewed(scope_type="user", scope_id=uid, year=2026) is False
    assert (
        await db.consume_ready_prompt(scope_type="user", scope_id=uid, year=2026, max_shows=5)
        is False
    )
