"""Tests for the LiteLLM price-table load: the disk mirror, the never-raises degrade, the
recovery of a degraded table once upstream answers again.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import requests

from discordbot.utils.model_pricing import (
    MODEL_INFO_URL,
    MODEL_INFO_MAX_AGE_HOURS,
    MediaUsage,
    _write_mirror,
    get_token_rates,
    load_model_info,
    get_media_pricing,
    get_token_pricing,
    refresh_model_info,
    estimate_image_cost_usd,
    estimate_music_cost_usd,
    estimate_video_cost_usd,
    estimate_voice_cost_usd,
    get_supported_modalities,
)
from discordbot.utils.llm_transcript import render_usage_footer

from tests.helpers.logfire_capture import capture_logs

_MODEL = "gemini-3.1-pro-preview"
_TABLE = {
    _MODEL: {
        "input_cost_per_token": 1.0,
        "output_cost_per_token": 2.0,
        "supported_modalities": ["text", "image", "video"],
    }
}
_FRESH_TABLE = {
    _MODEL: {
        "input_cost_per_token": 3.0,
        "output_cost_per_token": 4.0,
        "supported_modalities": ["text", "image", "video", "audio"],
    }
}


@pytest.fixture(autouse=True)
def price_cache_isolated(monkeypatch: pytest.MonkeyPatch) -> None:
    """Starts each test with no table held, so it drives the loading chain itself."""
    monkeypatch.setattr("discordbot.utils.model_pricing._LOADED_TABLE", None)


class FakeResponse:
    """The two members `_fetch_table` reads off a `requests` response."""

    def __init__(self, text: str) -> None:
        """Stores the body upstream answered with."""
        self.text = text

    def raise_for_status(self) -> None:
        """Upstream answered 200, so there is nothing to raise."""


def _serve(monkeypatch: pytest.MonkeyPatch, payload: str) -> list[str]:
    """Answers every fetch with `payload`; returns the log of requested urls."""
    calls: list[str] = []

    def fake_get(url: str, timeout: int) -> FakeResponse:
        """Stands in for `requests.get` against a healthy upstream."""
        del timeout
        calls.append(url)
        return FakeResponse(text=payload)

    monkeypatch.setattr("discordbot.utils.model_pricing.requests.get", fake_get)
    return calls


def _refuse(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """Fails every fetch the way an unreachable upstream does; returns the url log."""
    calls: list[str] = []

    def fake_get(url: str, timeout: int) -> FakeResponse:
        """Stands in for `requests.get` with no route to the host."""
        del timeout
        calls.append(url)
        raise requests.ConnectionError("name or service not known")

    monkeypatch.setattr("discordbot.utils.model_pricing.requests.get", fake_get)
    return calls


def test_load_model_info_is_read_only_and_never_fetches_upstream(
    monkeypatch: pytest.MonkeyPatch, model_price_mirror_isolated: Path
) -> None:
    """Synchronous lookups read only memory + local disk mirror so the event loop never blocks."""
    calls = _serve(monkeypatch=monkeypatch, payload=json.dumps(obj=_TABLE))

    assert load_model_info() == {}
    assert get_token_rates(model_name=_MODEL) is None
    assert calls == []

    # With a mirror on disk and an unprimed cache, load_model_info reads the mirror without HTTP.
    monkeypatch.setattr("discordbot.utils.model_pricing._LOADED_TABLE", None)
    model_price_mirror_isolated.write_text(json.dumps(obj=_TABLE), encoding="utf-8")

    assert get_token_rates(model_name=_MODEL) == (1.0, 2.0)
    assert calls == []


def test_a_fetched_price_table_is_mirrored_to_disk(
    monkeypatch: pytest.MonkeyPatch, model_price_mirror_isolated: Path
) -> None:
    """The mirror is written from the fetch, so a later start without upstream has rates."""
    _serve(monkeypatch=monkeypatch, payload=json.dumps(obj=_TABLE))
    refresh_model_info()

    assert get_token_rates(model_name=_MODEL) == (1.0, 2.0)
    assert json.loads(s=model_price_mirror_isolated.read_text(encoding="utf-8")) == _TABLE


def test_a_failed_fetch_serves_the_mirrored_table(
    monkeypatch: pytest.MonkeyPatch, model_price_mirror_isolated: Path
) -> None:
    """An unreachable upstream costs nothing while a mirror is on disk."""
    model_price_mirror_isolated.write_text(json.dumps(obj=_TABLE), encoding="utf-8")
    _refuse(monkeypatch=monkeypatch)
    refresh_model_info()

    assert get_token_rates(model_name=_MODEL) == (1.0, 2.0)
    assert get_supported_modalities(model_name=_MODEL) == {"text", "image", "video"}


def test_an_unreadable_upstream_payload_keeps_the_mirror(
    monkeypatch: pytest.MonkeyPatch, model_price_mirror_isolated: Path
) -> None:
    """An upstream that answers 200 with something else must not become the new mirror."""
    model_price_mirror_isolated.write_text(json.dumps(obj=_TABLE), encoding="utf-8")
    _serve(monkeypatch=monkeypatch, payload="<html>404: Not Found</html>")
    refresh_model_info()

    assert get_token_rates(model_name=_MODEL) == (1.0, 2.0)
    assert json.loads(s=model_price_mirror_isolated.read_text(encoding="utf-8")) == _TABLE


def test_an_empty_upstream_answer_keeps_the_mirror(
    monkeypatch: pytest.MonkeyPatch, model_price_mirror_isolated: Path
) -> None:
    """`{}` parses, so only the yielded-an-entry bar stops it destroying the last good table."""
    model_price_mirror_isolated.write_text(json.dumps(obj=_TABLE), encoding="utf-8")
    _serve(monkeypatch=monkeypatch, payload="{}")
    refresh_model_info()

    assert get_token_rates(model_name=_MODEL) == (1.0, 2.0)
    assert json.loads(s=model_price_mirror_isolated.read_text(encoding="utf-8")) == _TABLE


def test_a_non_utf8_mirror_degrades_like_an_absent_one(
    monkeypatch: pytest.MonkeyPatch, model_price_mirror_isolated: Path
) -> None:
    """A corrupt mirror raises UnicodeDecodeError, a ValueError that `except OSError` misses."""
    model_price_mirror_isolated.write_bytes(b'\xff\xfe{"m": {}}')
    _refuse(monkeypatch=monkeypatch)
    refresh_model_info()

    assert load_model_info() == {}
    assert get_token_rates(model_name=_MODEL) is None


def test_one_unreadable_entry_does_not_cost_the_whole_table(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Upstream is a 3000-row community file; one retyped row must not blank the rest."""
    _serve(
        monkeypatch=monkeypatch,
        payload=json.dumps(obj={**_TABLE, "broken": {"input_cost_per_token": None}}),
    )
    refresh_model_info()

    assert get_token_rates(model_name=_MODEL) == (1.0, 2.0)
    assert set(load_model_info()) == {_MODEL}


def test_a_model_listed_at_zero_is_free_and_an_unlisted_one_is_unpriced(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Only a rate the table lists may price a footer at zero; a missing entry has no rates."""
    free = {"input_cost_per_token": 0.0, "output_cost_per_token": 0.0}
    _serve(monkeypatch=monkeypatch, payload=json.dumps(obj={**_TABLE, "free-model": free}))
    refresh_model_info()

    assert get_token_rates(model_name="free-model") == (0.0, 0.0)
    assert get_token_rates(model_name="unlisted-model") is None


def test_a_gemini_model_is_read_off_its_developer_api_entry(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The `gemini/` entry is what the bot is billed at, and the only one a new model may have.

    No other provider prefix stands in for a bare name: a reseller's entry carries its own
    rates, or none at all.
    """
    developer_api = {
        "input_cost_per_token": 5.0,
        "output_cost_per_token": 6.0,
        "supported_modalities": ["text", "audio"],
    }
    _serve(
        monkeypatch=monkeypatch,
        payload=json.dumps(
            obj={
                **_TABLE,
                f"gemini/{_MODEL}": developer_api,
                "gemini/gemini-new": developer_api,
                "reseller/gpt-new": {"input_cost_per_token": 7.0, "output_cost_per_token": 8.0},
            }
        ),
    )
    refresh_model_info()

    assert get_token_rates(model_name=_MODEL) == (5.0, 6.0)
    assert get_token_rates(model_name="gemini-new") == (5.0, 6.0)
    assert get_supported_modalities(model_name="gemini-new") == {"text", "audio"}
    assert get_token_rates(model_name="gpt-new") is None


def test_no_table_anywhere_degrades_to_the_documented_defaults(
    monkeypatch: pytest.MonkeyPatch, model_price_mirror_isolated: Path
) -> None:
    """The empty table keeps every modality the model family accepts and only costs the estimate."""
    _refuse(monkeypatch=monkeypatch)
    refresh_model_info()

    assert load_model_info() == {}
    assert get_token_rates(model_name=_MODEL) is None
    assert get_supported_modalities(model_name=_MODEL) == {"text", "image", "audio", "video"}
    assert get_supported_modalities(model_name="gpt-test") == {"text", "image"}
    assert not model_price_mirror_isolated.exists()


def test_a_gemini_model_the_table_does_not_describe_keeps_audio_and_video(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A Gemini answer model new enough to be missing upstream still gets its clips.

    Whether the entry is absent or only its modality field is, the table says nothing about
    the model, and the text-and-image baseline would drop every audio and video attachment
    before the route or the answer model saw it. A listed set still wins.
    """
    unlisted_field = {"input_cost_per_token": 1.0, "output_cost_per_token": 2.0}
    _serve(
        monkeypatch=monkeypatch,
        payload=json.dumps(obj={**_TABLE, "gemini-no-field": unlisted_field}),
    )
    refresh_model_info()

    full = {"text", "image", "audio", "video"}
    assert get_supported_modalities(model_name="gemini-unlisted") == full
    assert get_supported_modalities(model_name="gemini-no-field") == full
    assert get_supported_modalities(model_name="gpt-unlisted") == {"text", "image"}
    assert get_supported_modalities(model_name=_MODEL) == {"text", "image", "video"}


def test_a_total_outage_is_logged_as_an_error(monkeypatch: pytest.MonkeyPatch) -> None:
    """Nothing reaches the user when there is no table, so this line is the whole signal."""
    recorded = capture_logs(monkeypatch=monkeypatch, level="error")
    _refuse(monkeypatch=monkeypatch)
    refresh_model_info()

    assert load_model_info() == {}
    assert len(recorded) == 1
    assert recorded[0][1]["upstream"] == "unreachable"
    assert recorded[0][1]["mirror"] == "absent"


def test_a_failed_fetch_is_not_retried_by_sync_lookups(monkeypatch: pytest.MonkeyPatch) -> None:
    """After a failed refresh, synchronous lookups stay cache-only and never re-pay HTTP."""
    calls = _refuse(monkeypatch=monkeypatch)
    refresh_model_info()

    for _ in range(3):
        assert get_token_rates(model_name=_MODEL) is None

    assert calls == [MODEL_INFO_URL]


def test_each_mirror_write_uses_its_own_temp_file(
    monkeypatch: pytest.MonkeyPatch, model_price_mirror_isolated: Path
) -> None:
    """A load runs outside the lock, so a shared temp path would be two writers on one file."""
    del model_price_mirror_isolated
    staged: list[Path] = []
    real_replace = Path.replace

    def record(self: Path, target: Path) -> Path:
        """Notes which temp file each write promoted into the mirror."""
        staged.append(self)
        return real_replace(self, target)

    monkeypatch.setattr(Path, "replace", record)
    _write_mirror(payload=json.dumps(obj=_TABLE))
    _write_mirror(payload=json.dumps(obj=_TABLE))

    assert len(set(staged)) == 2


def test_write_mirror_cleans_up_temp_file_on_replace_failure(
    monkeypatch: pytest.MonkeyPatch, model_price_mirror_isolated: Path
) -> None:
    """A failed atomic replace removes its temp file instead of stranding `.tmp` debris."""

    def fail_replace(self: Path, target: Path) -> Path:
        del self, target
        raise OSError("rename failed")

    monkeypatch.setattr(Path, "replace", fail_replace)
    _write_mirror(payload=json.dumps(obj=_TABLE))

    assert list(model_price_mirror_isolated.parent.iterdir()) == []


def test_a_mirror_write_failure_never_costs_the_fetched_table(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """A directory the mirror cannot be written into loses the mirror, never the loaded table."""
    blocker = tmp_path / "blocker"
    blocker.write_text("a file where the mirror wants a directory", encoding="utf-8")
    monkeypatch.setattr(
        "discordbot.utils.model_pricing.MODEL_INFO_CACHE_PATH",
        blocker / "model_prices_and_context_window.json",
    )
    _serve(monkeypatch=monkeypatch, payload=json.dumps(obj=_TABLE))
    refresh_model_info()

    assert get_token_rates(model_name=_MODEL) == (1.0, 2.0)


def test_an_empty_table_recovers_once_upstream_answers(
    monkeypatch: pytest.MonkeyPatch, model_price_mirror_isolated: Path
) -> None:
    """The case #473 is about: a first start with no mirror while upstream is unreachable."""
    _refuse(monkeypatch=monkeypatch)
    refresh_model_info()
    assert load_model_info() == {}

    _serve(monkeypatch=monkeypatch, payload=json.dumps(obj=_TABLE))
    refresh_model_info()

    assert get_token_rates(model_name=_MODEL) == (1.0, 2.0)
    # The recovered table is mirrored like any other, so the next start has it too.
    assert json.loads(s=model_price_mirror_isolated.read_text(encoding="utf-8")) == _TABLE


def test_a_mirrored_table_is_upgraded_once_upstream_answers(
    monkeypatch: pytest.MonkeyPatch, model_price_mirror_isolated: Path
) -> None:
    """A mirror keeps a degraded process serving rates, and they are still the stale ones."""
    model_price_mirror_isolated.write_text(json.dumps(obj=_TABLE), encoding="utf-8")
    _refuse(monkeypatch=monkeypatch)
    assert get_token_rates(model_name=_MODEL) == (1.0, 2.0)

    _serve(monkeypatch=monkeypatch, payload=json.dumps(obj=_FRESH_TABLE))
    refresh_model_info()

    assert get_token_rates(model_name=_MODEL) == (3.0, 4.0)
    assert get_supported_modalities(model_name=_MODEL) == {"text", "image", "video", "audio"}


def test_a_failed_retry_keeps_the_table_already_being_served(
    monkeypatch: pytest.MonkeyPatch, model_price_mirror_isolated: Path
) -> None:
    """Re-running the whole chain here would install `{}` over a table that still works."""
    model_price_mirror_isolated.write_text(json.dumps(obj=_TABLE), encoding="utf-8")
    _refuse(monkeypatch=monkeypatch)
    assert get_token_rates(model_name=_MODEL) == (1.0, 2.0)

    model_price_mirror_isolated.unlink()
    refresh_model_info()

    assert get_token_rates(model_name=_MODEL) == (1.0, 2.0)


def _clock(monkeypatch: pytest.MonkeyPatch, now: float) -> None:
    """Pins the `monotonic()` reading the price table is aged by."""
    monkeypatch.setattr("discordbot.utils.model_pricing.monotonic", lambda: now)


def test_a_served_table_is_refetched_only_once_it_is_a_day_old(
    monkeypatch: pytest.MonkeyPatch, model_price_mirror_isolated: Path
) -> None:
    """A healthy process pays nothing per pass, and a model listed later still arrives."""
    _clock(monkeypatch=monkeypatch, now=1000.0)
    calls = _serve(monkeypatch=monkeypatch, payload=json.dumps(obj=_TABLE))
    refresh_model_info()
    assert get_token_rates(model_name=_MODEL) == (1.0, 2.0)

    _clock(monkeypatch=monkeypatch, now=1000.0 + MODEL_INFO_MAX_AGE_HOURS * 3600 - 1)
    for _ in range(3):
        refresh_model_info()
    assert calls == [MODEL_INFO_URL]

    calls = _serve(monkeypatch=monkeypatch, payload=json.dumps(obj=_FRESH_TABLE))
    _clock(monkeypatch=monkeypatch, now=1000.0 + MODEL_INFO_MAX_AGE_HOURS * 3600)
    refresh_model_info()
    refresh_model_info()

    assert calls == [MODEL_INFO_URL]
    assert get_token_rates(model_name=_MODEL) == (3.0, 4.0)
    assert json.loads(s=model_price_mirror_isolated.read_text(encoding="utf-8")) == _FRESH_TABLE


def test_a_failed_daily_refetch_keeps_the_served_table(monkeypatch: pytest.MonkeyPatch) -> None:
    """Upstream being down the day a refetch is due costs the process nothing it had."""
    _clock(monkeypatch=monkeypatch, now=1000.0)
    _serve(monkeypatch=monkeypatch, payload=json.dumps(obj=_TABLE))
    refresh_model_info()
    assert get_token_rates(model_name=_MODEL) == (1.0, 2.0)

    calls = _refuse(monkeypatch=monkeypatch)
    _clock(monkeypatch=monkeypatch, now=1000.0 + MODEL_INFO_MAX_AGE_HOURS * 3600)
    refresh_model_info()
    refresh_model_info()

    assert get_token_rates(model_name=_MODEL) == (1.0, 2.0)
    # Still due, so every pass retries until upstream answers again.
    assert calls == [MODEL_INFO_URL, MODEL_INFO_URL]


def test_a_refresh_before_any_load_is_the_warm_up(monkeypatch: pytest.MonkeyPatch) -> None:
    """`cli.py` starts with a refresh, so it has to load the table the warm-up used to."""
    calls = _serve(monkeypatch=monkeypatch, payload=json.dumps(obj=_TABLE))

    refresh_model_info()

    assert get_token_rates(model_name=_MODEL) == (1.0, 2.0)
    assert calls == [MODEL_INFO_URL]


def test_cached_token_pricing_uses_cache_rates_and_falls_back_when_none(
    monkeypatch: pytest.MonkeyPatch, model_price_mirror_isolated: Path
) -> None:
    """Cached reads and writes use their own rates when present and fall back to input rate."""
    table = {
        "claude-test": {
            "input_cost_per_token": 1e-6,
            "output_cost_per_token": 5e-6,
            "cache_read_input_token_cost": 1e-7,
            "cache_creation_input_token_cost": 1.25e-6,
        },
        "gemini/gemini-test": {
            "input_cost_per_token": 3e-6,
            "output_cost_per_token": 1e-5,
            "cache_read_input_token_cost": 1.5e-7,
        },
    }
    model_price_mirror_isolated.write_text(json.dumps(obj=table), encoding="utf-8")

    claude = get_token_pricing(model_name="claude-test")
    assert claude is not None
    # 1000 total input = 100 uncached + 800 read + 100 write; 10 output.
    line, cost = render_usage_footer(
        model_name="claude-test",
        label="claude-test",
        input_tokens=1000,
        output_tokens=10,
        cached_tokens=800,
        cache_write_tokens=100,
    )
    expected_claude = 100 * 1e-6 + 800 * 1e-7 + 100 * 1.25e-6 + 10 * 5e-6
    assert cost == pytest.approx(expected_claude)
    assert f"${expected_claude:.8f}" in line

    # Gemini has no cache_creation_input_token_cost -> falls back to input_cost_per_token.
    gemini = get_token_pricing(model_name="gemini-test")
    assert gemini is not None
    assert gemini.cache_creation_input_token_cost is None
    expected_gemini = 100 * 3e-6 + 800 * 1.5e-7 + 100 * 3e-6 + 10 * 1e-5
    assert gemini.estimate_cost_usd(
        input_tokens=1000, output_tokens=10, cached_tokens=800, cache_write_tokens=100
    ) == pytest.approx(expected_gemini)
    # Clamps uncached tokens to 0 if cached + write ever exceeds input_tokens.
    assert gemini.estimate_cost_usd(
        input_tokens=100, output_tokens=0, cached_tokens=200
    ) == pytest.approx(200 * 1.5e-7)


def test_image_pricing_parses_modality_and_flat_fields_and_falls_back(
    model_price_mirror_isolated: Path,
) -> None:
    """Image pricing uses modality token rates when usage exists, else flat per-image rates, else None."""
    table = {
        "gemini/gemini-nano-banana-2.1": {
            "input_cost_per_token": 1.5e-6,
            "cache_read_input_token_cost": 1.5e-7,
            "input_cost_per_image": 0.0011,
            "output_cost_per_token": 7.5e-6,
            "output_cost_per_image_token": 3e-5,
            "output_cost_per_image": 0.0336,
        },
        "gpt-image-1": {
            "input_cost_per_token": 5e-6,
            "input_cost_per_image_token": 1e-5,
            "output_cost_per_image_token": 4e-5,
        },
        "flat-image-only": {"output_cost_per_image": 0.039},
        "free-token-image": {"input_cost_per_token": 0.0, "output_cost_per_token": 0.0},
        "null-token-image": {"output_cost_per_image_token": None},
        "empty-entry": {},
    }
    model_price_mirror_isolated.write_text(json.dumps(obj=table), encoding="utf-8")

    # Token + modality pricing on Gemini image model (prefers gemini/ Developer API entry).
    gemini_usage = MediaUsage(
        input_tokens=300,
        output_tokens=1220,
        cached_tokens=100,
        output_image_tokens=1120,
        output_text_tokens=0,
        output_reasoning_tokens=100,
    )
    expected_gemini = 200 * 1.5e-6 + 100 * 1.5e-7 + 1120 * 3e-5 + 100 * 7.5e-6
    assert estimate_image_cost_usd(
        model_name="gemini-nano-banana-2.1", usage=gemini_usage
    ) == pytest.approx(expected_gemini)

    # Without usage (or zeroed usage), falls back to flat per-image + per-input-image rates.
    assert estimate_image_cost_usd(
        model_name="gemini-nano-banana-2.1", usage=None, image_count=1
    ) == pytest.approx(0.0336)
    assert estimate_image_cost_usd(
        model_name="gemini-nano-banana-2.1", usage=MediaUsage(), image_count=2, input_image_count=1
    ) == pytest.approx(0.0336 * 2 + 0.0011)

    # OpenAI gpt-image-1: unitemized (or zero-filled) output tokens bill at
    # output_cost_per_image_token; missing usage stays None rather than returning $0.00.
    openai_usage = MediaUsage(
        input_tokens=200, output_tokens=4160, input_text_tokens=50, input_image_tokens=150
    )
    expected_openai = 50 * 5e-6 + 150 * 1e-5 + 4160 * 4e-5
    assert estimate_image_cost_usd(model_name="gpt-image-1", usage=openai_usage) == pytest.approx(
        expected_openai
    )
    zero_filled_details = MediaUsage(
        input_tokens=200,
        output_tokens=4160,
        input_text_tokens=50,
        input_image_tokens=150,
        output_image_tokens=0,
        output_text_tokens=0,
    )
    assert estimate_image_cost_usd(
        model_name="gpt-image-1", usage=zero_filled_details
    ) == pytest.approx(expected_openai)
    assert estimate_image_cost_usd(model_name="gpt-image-1", usage=None) is None

    # Hybrid model with input_tokens > 0 and output_tokens == 0 keeps flat per-image output cost.
    assert estimate_image_cost_usd(
        model_name="gemini-nano-banana-2.1",
        usage=MediaUsage(input_tokens=100, output_tokens=0),
        image_count=2,
    ) == pytest.approx(100 * 1.5e-6 + 0.0336 * 2)

    # Flat-only model ignores stray token counts instead of pricing them at default 0.0.
    assert estimate_image_cost_usd(
        model_name="flat-image-only", usage=MediaUsage(input_tokens=10, output_tokens=10)
    ) == pytest.approx(0.039)

    # Explicitly free token model prices at 0.0 with usage and None without usage.
    assert estimate_image_cost_usd(
        model_name="free-token-image", usage=MediaUsage(input_tokens=10, output_tokens=20)
    ) == pytest.approx(0.0)
    assert estimate_image_cost_usd(model_name="free-token-image", usage=None) is None

    # Explicit null token rate, empty entry, and unlisted model stay unpriced (None).
    assert estimate_image_cost_usd(model_name="null-token-image", usage=gemini_usage) is None
    assert estimate_image_cost_usd(model_name="empty-entry", usage=gemini_usage) is None
    assert get_media_pricing(model_name="unknown-image-model") is None
    assert estimate_image_cost_usd(model_name="unknown-image-model", usage=gemini_usage) is None


def test_video_pricing_parses_modality_flat_and_per_second_rates(
    model_price_mirror_isolated: Path,
) -> None:
    """Video pricing supports video-token modality rates, flat per-video, per-second, and None."""
    table = {
        "gemini/gemini-omni-1.2-flash": {
            "input_cost_per_token": 1.5e-6,
            "input_cost_per_image_token": 1.5e-6,
            "input_cost_per_video_token": 2.0e-6,
            "output_cost_per_token": 9e-6,
            "output_cost_per_reasoning_token": 9e-6,
            "output_cost_per_video_token": 1.2e-5,
        },
        "flat-video-model": {"output_cost_per_video": 0.25},
        "hybrid-flat-video": {"input_cost_per_token": 1e-6, "output_cost_per_video": 0.25},
        "hybrid-sec-video": {"input_cost_per_token": 1e-6, "output_cost_per_second": 0.10},
        "per-video-sec-model": {"output_cost_per_video_per_second": 0.15},
        "per-sec-model": {"output_cost_per_second": 0.10},
        "null-token-video": {"output_cost_per_video_token": None},
        "empty-video-entry": {},
    }
    model_price_mirror_isolated.write_text(json.dumps(obj=table), encoding="utf-8")

    # Itemized modality breakdown on omni video render.
    itemized = MediaUsage(
        input_tokens=1000,
        output_tokens=20500,
        input_text_tokens=200,
        input_video_tokens=800,
        output_video_tokens=19800,
        output_text_tokens=200,
        output_reasoning_tokens=500,
    )
    expected_itemized = 200 * 1.5e-6 + 800 * 2.0e-6 + 19800 * 1.2e-5 + 500 * 9e-6 + 200 * 9e-6
    assert estimate_video_cost_usd(
        model_name="gemini-omni-1.2-flash", usage=itemized
    ) == pytest.approx(expected_itemized)

    # Unitemized or zero-filled output tokens on a video render default to output_cost_per_video_token.
    unitemized = MediaUsage(input_tokens=1000, output_tokens=20000)
    expected_unitemized = 1000 * 1.5e-6 + 20000 * 1.2e-5
    assert estimate_video_cost_usd(
        model_name="gemini-omni-1.2-flash", usage=unitemized
    ) == pytest.approx(expected_unitemized)
    zero_filled_video = MediaUsage(
        input_tokens=1000, output_tokens=20000, output_video_tokens=0, output_text_tokens=0
    )
    assert estimate_video_cost_usd(
        model_name="gemini-omni-1.2-flash", usage=zero_filled_video
    ) == pytest.approx(expected_unitemized)

    # Token-only video model with no usage returns None rather than $0.00.
    assert estimate_video_cost_usd(model_name="gemini-omni-1.2-flash", usage=None) is None

    # Hybrid video models with input_tokens > 0 and output_tokens == 0 keep flat/per-second output cost.
    assert estimate_video_cost_usd(
        model_name="hybrid-flat-video", usage=MediaUsage(input_tokens=500, output_tokens=0)
    ) == pytest.approx(500 * 1e-6 + 0.25)
    assert estimate_video_cost_usd(
        model_name="hybrid-sec-video",
        usage=MediaUsage(input_tokens=500, output_tokens=0),
        duration_seconds=4.0,
    ) == pytest.approx(500 * 1e-6 + 0.40)

    # Flat per-video and per-second fallbacks.
    assert estimate_video_cost_usd(model_name="flat-video-model") == pytest.approx(0.25)
    assert estimate_video_cost_usd(
        model_name="per-video-sec-model", duration_seconds=6.0
    ) == pytest.approx(0.90)
    assert estimate_video_cost_usd(model_name="per-video-sec-model") is None
    assert estimate_video_cost_usd(
        model_name="per-sec-model", duration_seconds=5.0
    ) == pytest.approx(0.50)

    # Explicit null token rate, empty entry, and unknown model stay None.
    assert estimate_video_cost_usd(model_name="null-token-video", usage=itemized) is None
    assert estimate_video_cost_usd(model_name="empty-video-entry", usage=itemized) is None
    assert estimate_video_cost_usd(model_name="unknown-video-model", usage=itemized) is None


def test_voice_and_music_pricing_covers_tokens_flat_lyria_and_edge_cases(
    model_price_mirror_isolated: Path,
) -> None:
    """Voice and music pricing support Gemini TTS tokens, Lyria flat output_cost_per_image, per-second, and None."""
    table = {
        "gemini/gemini-3.8-flash-tts": {
            "input_cost_per_token": 5e-7,
            "cache_read_input_token_cost": 5e-8,
            "output_cost_per_audio_token": 9e-6,
            "output_cost_per_token": 9e-6,
            "mode": "audio_speech",
        },
        "gemini/lyria-3.5": {
            "input_cost_per_token": 0,
            "output_cost_per_token": 0,
            "output_cost_per_image": 0.08,
            "supported_output_modalities": ["audio"],
        },
        "hybrid-music": {"input_cost_per_token": 1e-6, "output_cost_per_image": 0.08},
        "per-sec-audio": {"output_cost_per_second": 0.02},
        "multimodal-image-and-text": {
            "input_cost_per_token": 1e-6,
            "output_cost_per_token": 2e-6,
            "output_cost_per_image": 0.04,
        },
        "free-audio-model": {"input_cost_per_token": 0.0, "output_cost_per_token": 0.0},
        "null-audio-model": {"output_cost_per_audio_token": None},
        "empty-audio-entry": {},
    }
    model_price_mirror_isolated.write_text(json.dumps(obj=table), encoding="utf-8")

    # Gemini TTS with itemized and unitemized audio output tokens (and cached input).
    tts_itemized = MediaUsage(
        input_tokens=400,
        output_tokens=1100,
        cached_tokens=100,
        output_audio_tokens=1000,
        output_text_tokens=100,
    )
    assert estimate_voice_cost_usd(
        model_name="gemini-3.8-flash-tts", usage=tts_itemized
    ) == pytest.approx(300 * 5e-7 + 100 * 5e-8 + 1000 * 9e-6 + 100 * 9e-6)
    tts_unitemized = MediaUsage(input_tokens=200, output_tokens=1000)
    assert estimate_voice_cost_usd(
        model_name="gemini-3.8-flash-tts", usage=tts_unitemized
    ) == pytest.approx(200 * 5e-7 + 1000 * 9e-6)
    # Token-only TTS model with absent usage returns None (never fabricates $0.00).
    assert estimate_voice_cost_usd(model_name="gemini-3.8-flash-tts", usage=None) is None
    # Voice pricing never borrows `output_cost_per_image` from a multimodal model when usage is absent.
    assert estimate_voice_cost_usd(model_name="multimodal-image-and-text", usage=None) is None

    # Lyria stores flat per-clip cost in `output_cost_per_image` alongside zero token rates:
    # both absent usage and reported token usage must resolve to $0.08 per clip, not $0.00.
    assert estimate_music_cost_usd(model_name="lyria-3.5", usage=None) == pytest.approx(0.08)
    assert estimate_music_cost_usd(
        model_name="lyria-3.5", usage=MediaUsage(input_tokens=50, output_tokens=100)
    ) == pytest.approx(0.08)
    assert estimate_music_cost_usd(model_name="lyria-3.5", clip_count=2) == pytest.approx(0.16)

    # Hybrid music model with input tokens and zero output tokens adds flat clip cost.
    assert estimate_music_cost_usd(
        model_name="hybrid-music", usage=MediaUsage(input_tokens=500, output_tokens=0)
    ) == pytest.approx(500 * 1e-6 + 0.08)

    # Per-second fallback and explicitly free token-only audio models.
    assert estimate_voice_cost_usd(model_name="per-sec-audio", duration_seconds=10.0) == (
        pytest.approx(0.20)
    )
    assert estimate_music_cost_usd(model_name="per-sec-audio", duration_seconds=15.0) == (
        pytest.approx(0.30)
    )
    assert estimate_music_cost_usd(model_name="per-sec-audio") is None
    assert estimate_voice_cost_usd(
        model_name="free-audio-model", usage=tts_unitemized
    ) == pytest.approx(0.0)
    assert estimate_music_cost_usd(
        model_name="free-audio-model", usage=tts_unitemized
    ) == pytest.approx(0.0)

    # Null rate, empty entry, and unknown model degrade cleanly to None.
    assert estimate_voice_cost_usd(model_name="null-audio-model", usage=tts_unitemized) is None
    assert estimate_voice_cost_usd(model_name="empty-audio-entry", usage=tts_unitemized) is None
    assert estimate_voice_cost_usd(model_name="unknown-tts", usage=tts_unitemized) is None
    assert estimate_music_cost_usd(model_name="null-audio-model", usage=tts_unitemized) is None
    assert estimate_music_cost_usd(model_name="empty-audio-entry", usage=tts_unitemized) is None
    assert estimate_music_cost_usd(model_name="unknown-music") is None
