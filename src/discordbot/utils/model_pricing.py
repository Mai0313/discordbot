"""Cached LiteLLM model pricing and input-modality lookup.

`load_model_info` reads only the in-memory table and the local disk mirror at
`MODEL_INFO_CACHE_PATH` so synchronous callers on the event loop never block on HTTP.
`refresh_model_info` (run off the event loop) fetches LiteLLM's upstream price table, mirrors
usable tables to disk, and retries while degraded or past `MODEL_INFO_MAX_AGE_HOURS`. Lookups
never raise: an unavailable upstream degrades to the mirror and then to an empty table (unknown
rates and default modalities).
"""

import json
from time import monotonic
from typing import Any
from pathlib import Path
import secrets
import threading
import contextlib

import logfire
from pydantic import Field, BaseModel, ConfigDict, ValidationError
import requests

from discordbot.typings.timeouts import PRICE_TABLE_FETCH_TIMEOUT_SECONDS

MODEL_INFO_URL = (
    "https://raw.githubusercontent.com/BerriAI/litellm/main/model_prices_and_context_window.json"
)
MODEL_INFO_CACHE_PATH = Path("./data/model_prices_and_context_window.json")
MODEL_INFO_REFRESH_MINUTES = 30.0
MODEL_INFO_MAX_AGE_HOURS = 24.0


class ModelPriceEntry(BaseModel):
    """Subset of one LiteLLM price table entry used by this bot."""

    model_config = ConfigDict(extra="ignore")

    input_cost_per_token: float = Field(
        default=0.0, description="Per-token input price in USD; 0.0 when the entry lists none."
    )
    output_cost_per_token: float = Field(
        default=0.0, description="Per-token output price in USD; 0.0 when the entry lists none."
    )
    cache_read_input_token_cost: float | None = Field(
        default=None,
        description="Per-token cached input read price in USD; None falls back to input rate.",
    )
    cache_creation_input_token_cost: float | None = Field(
        default=None,
        description="Per-token cache write input price in USD; None falls back to input rate.",
    )
    input_cost_per_image_token: float | None = Field(
        default=None,
        description="Per-token image input price in USD; None falls back to input token rate.",
    )
    input_cost_per_video_token: float | None = Field(
        default=None,
        description="Per-token video input price in USD; None falls back to input token rate.",
    )
    input_cost_per_audio_token: float | None = Field(
        default=None,
        description="Per-token audio input price in USD; None falls back to input token rate.",
    )
    input_cost_per_image: float | None = Field(
        default=None,
        description="Flat per-input-image price in USD for flat-priced image edits, or None.",
    )
    output_cost_per_image: float | None = Field(
        default=None,
        description="Flat per-generated-image price in USD when token usage is absent, or None.",
    )
    output_cost_per_image_token: float | None = Field(
        default=None,
        description="Per-token image output price in USD; None falls back to output token rate.",
    )
    output_cost_per_video: float | None = Field(
        default=None,
        description="Flat per-generated-video price in USD when token usage is absent, or None.",
    )
    output_cost_per_video_token: float | None = Field(
        default=None,
        description="Per-token video output price in USD; None falls back to output token rate.",
    )
    output_cost_per_audio_token: float | None = Field(
        default=None,
        description="Per-token audio output price in USD; None falls back to output token rate.",
    )
    output_cost_per_reasoning_token: float | None = Field(
        default=None,
        description="Per-token reasoning output price in USD; None falls back to output token rate.",
    )
    output_cost_per_video_per_second: float | None = Field(
        default=None,
        description="Per-second video output price in USD when duration is known, or None.",
    )
    output_cost_per_second: float | None = Field(
        default=None,
        description="Generic per-second output price in USD when duration is known, or None.",
    )
    supported_modalities: list[str] | None = Field(
        default=None,
        description="Input modalities the model accepts; None when the entry lists none.",
    )


_TOKEN_PRICE_FIELDS = frozenset({
    "input_cost_per_token",
    "output_cost_per_token",
    "input_cost_per_image_token",
    "input_cost_per_video_token",
    "input_cost_per_audio_token",
    "output_cost_per_image_token",
    "output_cost_per_video_token",
    "output_cost_per_audio_token",
    "output_cost_per_reasoning_token",
})


class MediaUsage(BaseModel):
    """Token and optional modality breakdown extracted from one media render."""

    model_config = ConfigDict(frozen=True)

    input_tokens: int = Field(
        default=0, ge=0, description="Total input tokens reported by the media generator."
    )
    output_tokens: int = Field(
        default=0,
        ge=0,
        description="Total output tokens reported by the media generator (including reasoning).",
    )
    cached_tokens: int = Field(
        default=0, ge=0, description="Cached input tokens reported by the media generator."
    )
    input_text_tokens: int | None = Field(
        default=None, ge=0, description="Text input tokens when itemized by the response."
    )
    input_image_tokens: int | None = Field(
        default=None, ge=0, description="Image input tokens when itemized by the response."
    )
    input_video_tokens: int | None = Field(
        default=None, ge=0, description="Video input tokens when itemized by the response."
    )
    input_audio_tokens: int | None = Field(
        default=None, ge=0, description="Audio input tokens when itemized by the response."
    )
    output_text_tokens: int | None = Field(
        default=None, ge=0, description="Text output tokens when itemized by the response."
    )
    output_image_tokens: int | None = Field(
        default=None, ge=0, description="Image output tokens when itemized by the response."
    )
    output_video_tokens: int | None = Field(
        default=None, ge=0, description="Video output tokens when itemized by the response."
    )
    output_audio_tokens: int | None = Field(
        default=None, ge=0, description="Audio output tokens when itemized by the response."
    )
    output_reasoning_tokens: int | None = Field(
        default=None, ge=0, description="Reasoning or thought output tokens when itemized."
    )

    @property
    def has_tokens(self) -> bool:
        """Returns whether any non-zero input or output token count was reported."""
        return self.input_tokens > 0 or self.output_tokens > 0


class MediaPricing(BaseModel):
    """Per-token, per-modality, flat, and per-second USD rates for one media model."""

    model_config = ConfigDict(frozen=True)

    input_cost_per_token: float = Field(
        default=0.0, description="Per-token uncached text input price in USD."
    )
    output_cost_per_token: float = Field(
        default=0.0, description="Per-token text output price in USD."
    )
    cache_read_input_token_cost: float | None = Field(
        default=None,
        description="Per-token cached input read price in USD, or None to fall back to input rate.",
    )
    input_cost_per_image_token: float | None = Field(
        default=None,
        description="Per-token image input price in USD, or None to fall back to input rate.",
    )
    input_cost_per_video_token: float | None = Field(
        default=None,
        description="Per-token video input price in USD, or None to fall back to input rate.",
    )
    input_cost_per_audio_token: float | None = Field(
        default=None,
        description="Per-token audio input price in USD, or None to fall back to input rate.",
    )
    input_cost_per_image: float | None = Field(
        default=None,
        description="Flat per-input-image price in USD for flat-priced image edits, or None.",
    )
    output_cost_per_image: float | None = Field(
        default=None,
        description="Flat per-generated-image price in USD when token usage is absent, or None.",
    )
    output_cost_per_image_token: float | None = Field(
        default=None,
        description="Per-token image output price in USD, or None to fall back to output rate.",
    )
    output_cost_per_video: float | None = Field(
        default=None,
        description="Flat per-generated-video price in USD when token usage is absent, or None.",
    )
    output_cost_per_video_token: float | None = Field(
        default=None,
        description="Per-token video output price in USD, or None to fall back to output rate.",
    )
    output_cost_per_audio_token: float | None = Field(
        default=None,
        description="Per-token audio output price in USD, or None to fall back to output rate.",
    )
    output_cost_per_reasoning_token: float | None = Field(
        default=None,
        description="Per-token reasoning output price in USD, or None to fall back to output rate.",
    )
    output_cost_per_video_per_second: float | None = Field(
        default=None,
        description="Per-second video output price in USD when duration is known, or None.",
    )
    output_cost_per_second: float | None = Field(
        default=None,
        description="Generic per-second output price in USD when duration is known, or None.",
    )
    has_explicit_token_rates: bool = Field(
        default=False,
        description="Whether the underlying price entry explicitly listed any per-token rate.",
    )

    def _estimate_input_token_cost(self, usage: MediaUsage) -> float:
        """Returns estimated input-side USD cost across text, image, video, audio, and cache."""
        cached = min(usage.cached_tokens, usage.input_tokens)
        remaining = max(0, usage.input_tokens - cached)
        in_image = min(usage.input_image_tokens or 0, remaining)
        remaining = max(0, remaining - in_image)
        in_video = min(usage.input_video_tokens or 0, remaining)
        remaining = max(0, remaining - in_video)
        in_audio = min(usage.input_audio_tokens or 0, remaining)
        in_text = max(0, remaining - in_audio)

        cache_read_rate = (
            self.cache_read_input_token_cost
            if self.cache_read_input_token_cost is not None
            else self.input_cost_per_token
        )
        image_rate = (
            self.input_cost_per_image_token
            if self.input_cost_per_image_token is not None
            else self.input_cost_per_token
        )
        video_rate = (
            self.input_cost_per_video_token
            if self.input_cost_per_video_token is not None
            else self.input_cost_per_token
        )
        audio_rate = (
            self.input_cost_per_audio_token
            if self.input_cost_per_audio_token is not None
            else self.input_cost_per_token
        )
        return (
            in_text * self.input_cost_per_token
            + in_image * image_rate
            + in_video * video_rate
            + in_audio * audio_rate
            + cached * cache_read_rate
        )

    def estimate_image_cost_usd(
        self, usage: MediaUsage | None = None, image_count: int = 1, input_image_count: int = 0
    ) -> float | None:
        """Returns estimated USD cost for an image render, or None when no applicable rate exists.

        Prefers token-and-modality pricing when `usage` carries non-zero tokens and the model
        defines token rates; otherwise falls back to flat per-image pricing.
        """
        has_positive_token_rate = any(
            rate > 0
            for rate in (
                self.input_cost_per_token,
                self.output_cost_per_token,
                self.input_cost_per_image_token or 0.0,
                self.input_cost_per_audio_token or 0.0,
                self.output_cost_per_image_token or 0.0,
                self.output_cost_per_audio_token or 0.0,
                self.output_cost_per_reasoning_token or 0.0,
            )
        )
        if (
            usage is not None
            and usage.has_tokens
            and (
                has_positive_token_rate
                or (self.has_explicit_token_rates and self.output_cost_per_image is None)
            )
        ):
            input_cost = self._estimate_input_token_cost(usage=usage)
            if usage.output_tokens == 0 and self.output_cost_per_image is not None:
                return input_cost + self.output_cost_per_image * max(0, image_count)
            out_reasoning = min(usage.output_reasoning_tokens or 0, usage.output_tokens)
            remaining = max(0, usage.output_tokens - out_reasoning)
            has_output_modalities = (
                (usage.output_image_tokens or 0)
                + (usage.output_text_tokens or 0)
                + (usage.output_audio_tokens or 0)
            ) > 0
            if has_output_modalities:
                out_image = min(usage.output_image_tokens or 0, remaining)
                remaining = max(0, remaining - out_image)
                out_audio = min(usage.output_audio_tokens or 0, remaining)
                out_text = max(0, remaining - out_audio)
            else:
                # Unitemized output tokens on an image render are billed at the image-token rate.
                out_image = remaining
                out_audio = 0
                out_text = 0

            image_out_rate = (
                self.output_cost_per_image_token
                if self.output_cost_per_image_token is not None
                else self.output_cost_per_token
            )
            reasoning_rate = (
                self.output_cost_per_reasoning_token
                if self.output_cost_per_reasoning_token is not None
                else self.output_cost_per_token
            )
            audio_out_rate = (
                self.output_cost_per_audio_token
                if self.output_cost_per_audio_token is not None
                else self.output_cost_per_token
            )
            output_cost = (
                out_image * image_out_rate
                + out_reasoning * reasoning_rate
                + out_audio * audio_out_rate
                + out_text * self.output_cost_per_token
            )
            return input_cost + output_cost

        if self.output_cost_per_image is not None:
            cost = self.output_cost_per_image * max(0, image_count)
            if self.input_cost_per_image is not None and input_image_count > 0:
                cost += self.input_cost_per_image * input_image_count
            return cost
        return None

    def estimate_video_cost_usd(
        self, usage: MediaUsage | None = None, duration_seconds: float | None = None
    ) -> float | None:
        """Returns estimated USD cost for a video render, or None when no applicable rate exists.

        Prefers token-and-modality pricing when `usage` carries non-zero tokens and the model
        defines token rates; otherwise falls back to flat per-video or per-second pricing.
        """
        has_positive_token_rate = any(
            rate > 0
            for rate in (
                self.input_cost_per_token,
                self.output_cost_per_token,
                self.input_cost_per_image_token or 0.0,
                self.input_cost_per_video_token or 0.0,
                self.input_cost_per_audio_token or 0.0,
                self.output_cost_per_video_token or 0.0,
                self.output_cost_per_image_token or 0.0,
                self.output_cost_per_audio_token or 0.0,
                self.output_cost_per_reasoning_token or 0.0,
            )
        )
        has_non_token_rate = any(
            rate is not None
            for rate in (
                self.output_cost_per_video,
                self.output_cost_per_video_per_second,
                self.output_cost_per_second,
            )
        )
        per_second = (
            self.output_cost_per_video_per_second
            if self.output_cost_per_video_per_second is not None
            else self.output_cost_per_second
        )
        if (
            usage is not None
            and usage.has_tokens
            and (
                has_positive_token_rate
                or (self.has_explicit_token_rates and not has_non_token_rate)
            )
        ):
            input_cost = self._estimate_input_token_cost(usage=usage)
            if usage.output_tokens == 0:
                if self.output_cost_per_video is not None:
                    return input_cost + self.output_cost_per_video
                if (
                    per_second is not None
                    and duration_seconds is not None
                    and duration_seconds > 0
                ):
                    return input_cost + per_second * duration_seconds
            out_reasoning = min(usage.output_reasoning_tokens or 0, usage.output_tokens)
            remaining = max(0, usage.output_tokens - out_reasoning)
            has_output_modalities = (
                (usage.output_video_tokens or 0)
                + (usage.output_text_tokens or 0)
                + (usage.output_audio_tokens or 0)
                + (usage.output_image_tokens or 0)
            ) > 0
            if has_output_modalities:
                out_video = min(usage.output_video_tokens or 0, remaining)
                remaining = max(0, remaining - out_video)
                out_audio = min(usage.output_audio_tokens or 0, remaining)
                remaining = max(0, remaining - out_audio)
                out_image = min(usage.output_image_tokens or 0, remaining)
                out_text = max(0, remaining - out_image)
            else:
                # Unitemized output tokens on a video render are billed at the video-token rate.
                out_video = remaining
                out_audio = 0
                out_image = 0
                out_text = 0

            video_out_rate = (
                self.output_cost_per_video_token
                if self.output_cost_per_video_token is not None
                else self.output_cost_per_token
            )
            reasoning_rate = (
                self.output_cost_per_reasoning_token
                if self.output_cost_per_reasoning_token is not None
                else self.output_cost_per_token
            )
            audio_out_rate = (
                self.output_cost_per_audio_token
                if self.output_cost_per_audio_token is not None
                else self.output_cost_per_token
            )
            image_out_rate = (
                self.output_cost_per_image_token
                if self.output_cost_per_image_token is not None
                else self.output_cost_per_token
            )
            output_cost = (
                out_video * video_out_rate
                + out_reasoning * reasoning_rate
                + out_audio * audio_out_rate
                + out_image * image_out_rate
                + out_text * self.output_cost_per_token
            )
            return input_cost + output_cost

        if self.output_cost_per_video is not None:
            return self.output_cost_per_video
        if per_second is not None and duration_seconds is not None and duration_seconds > 0:
            return per_second * duration_seconds
        return None

    def _has_positive_audio_token_rate(self) -> bool:
        """Returns whether any token rate relevant to an audio or music render is positive."""
        return any(
            rate > 0
            for rate in (
                self.input_cost_per_token,
                self.output_cost_per_token,
                self.input_cost_per_image_token or 0.0,
                self.input_cost_per_video_token or 0.0,
                self.input_cost_per_audio_token or 0.0,
                self.output_cost_per_audio_token or 0.0,
                self.output_cost_per_image_token or 0.0,
                self.output_cost_per_video_token or 0.0,
                self.output_cost_per_reasoning_token or 0.0,
            )
        )

    def _estimate_audio_token_cost(self, usage: MediaUsage) -> float:
        """Returns token-and-modality USD cost for an audio render (unitemized output -> audio rate)."""
        input_cost = self._estimate_input_token_cost(usage=usage)
        out_reasoning = min(usage.output_reasoning_tokens or 0, usage.output_tokens)
        remaining = max(0, usage.output_tokens - out_reasoning)
        has_output_modalities = (
            (usage.output_audio_tokens or 0)
            + (usage.output_text_tokens or 0)
            + (usage.output_image_tokens or 0)
            + (usage.output_video_tokens or 0)
        ) > 0
        if has_output_modalities:
            out_audio = min(usage.output_audio_tokens or 0, remaining)
            remaining = max(0, remaining - out_audio)
            out_image = min(usage.output_image_tokens or 0, remaining)
            remaining = max(0, remaining - out_image)
            out_video = min(usage.output_video_tokens or 0, remaining)
            out_text = max(0, remaining - out_video)
        else:
            # Unitemized output tokens on an audio render are billed at the audio-token rate.
            out_audio = remaining
            out_image = 0
            out_video = 0
            out_text = 0

        audio_out_rate = (
            self.output_cost_per_audio_token
            if self.output_cost_per_audio_token is not None
            else self.output_cost_per_token
        )
        reasoning_rate = (
            self.output_cost_per_reasoning_token
            if self.output_cost_per_reasoning_token is not None
            else self.output_cost_per_token
        )
        image_out_rate = (
            self.output_cost_per_image_token
            if self.output_cost_per_image_token is not None
            else self.output_cost_per_token
        )
        video_out_rate = (
            self.output_cost_per_video_token
            if self.output_cost_per_video_token is not None
            else self.output_cost_per_token
        )
        output_cost = (
            out_audio * audio_out_rate
            + out_reasoning * reasoning_rate
            + out_image * image_out_rate
            + out_video * video_out_rate
            + out_text * self.output_cost_per_token
        )
        return input_cost + output_cost

    def estimate_voice_cost_usd(
        self, usage: MediaUsage | None = None, duration_seconds: float | None = None
    ) -> float | None:
        """Returns estimated USD cost for a voice (TTS) render, or None when no rate applies.

        Prefers token-and-modality pricing when `usage` carries non-zero tokens and the model
        defines token rates; otherwise falls back to generic per-second pricing.
        """
        has_positive_token_rate = self._has_positive_audio_token_rate()
        has_non_token_rate = self.output_cost_per_second is not None
        if (
            usage is not None
            and usage.has_tokens
            and (
                has_positive_token_rate
                or (self.has_explicit_token_rates and not has_non_token_rate)
            )
        ):
            if (
                usage.output_tokens == 0
                and self.output_cost_per_second is not None
                and duration_seconds is not None
                and duration_seconds > 0
            ):
                return (
                    self._estimate_input_token_cost(usage=usage)
                    + self.output_cost_per_second * duration_seconds
                )
            return self._estimate_audio_token_cost(usage=usage)

        if (
            self.output_cost_per_second is not None
            and duration_seconds is not None
            and duration_seconds > 0
        ):
            return self.output_cost_per_second * duration_seconds
        return None

    def estimate_music_cost_usd(
        self,
        usage: MediaUsage | None = None,
        clip_count: int = 1,
        duration_seconds: float | None = None,
    ) -> float | None:
        """Returns estimated USD cost for a music render, or None when no rate applies.

        Prefers positive token rates when `usage` reports tokens; otherwise falls back to
        LiteLLM's flat per-clip music rate (stored in `output_cost_per_image` on Lyria entries
        alongside zero token rates) or generic per-second pricing.
        """
        has_positive_token_rate = self._has_positive_audio_token_rate()
        # LiteLLM records Lyria's flat per-clip music price in `output_cost_per_image`.
        has_non_token_rate = (
            self.output_cost_per_image is not None or self.output_cost_per_second is not None
        )
        if (
            usage is not None
            and usage.has_tokens
            and (
                has_positive_token_rate
                or (self.has_explicit_token_rates and not has_non_token_rate)
            )
        ):
            if usage.output_tokens == 0:
                input_cost = self._estimate_input_token_cost(usage=usage)
                if self.output_cost_per_image is not None:
                    return input_cost + self.output_cost_per_image * max(0, clip_count)
                if (
                    self.output_cost_per_second is not None
                    and duration_seconds is not None
                    and duration_seconds > 0
                ):
                    return input_cost + self.output_cost_per_second * duration_seconds
            return self._estimate_audio_token_cost(usage=usage)

        if self.output_cost_per_image is not None:
            return self.output_cost_per_image * max(0, clip_count)
        if (
            self.output_cost_per_second is not None
            and duration_seconds is not None
            and duration_seconds > 0
        ):
            return self.output_cost_per_second * duration_seconds
        return None


class TokenPricing(BaseModel):
    """Per-token USD rates for one model, including prompt-cache read and write rates."""

    model_config = ConfigDict(frozen=True)

    input_cost_per_token: float = Field(..., description="Per-token uncached input price in USD.")
    output_cost_per_token: float = Field(..., description="Per-token output price in USD.")
    cache_read_input_token_cost: float | None = Field(
        default=None,
        description="Per-token cached input read price in USD, or None to fall back to input rate.",
    )
    cache_creation_input_token_cost: float | None = Field(
        default=None,
        description="Per-token cache write input price in USD, or None to fall back to input rate.",
    )

    def estimate_cost_usd(
        self,
        input_tokens: int,
        output_tokens: int,
        cached_tokens: int = 0,
        cache_write_tokens: int = 0,
    ) -> float:
        """Returns estimated USD cost, pricing cached and cache-write tokens at their own rates.

        Assumes `input_tokens` includes `cached_tokens` and `cache_write_tokens` (matching
        LiteLLM Responses API and Google Interactions usage accounting).
        """
        uncached_input = max(0, input_tokens - cached_tokens - cache_write_tokens)
        cache_read_rate = (
            self.cache_read_input_token_cost
            if self.cache_read_input_token_cost is not None
            else self.input_cost_per_token
        )
        cache_write_rate = (
            self.cache_creation_input_token_cost
            if self.cache_creation_input_token_cost is not None
            else self.input_cost_per_token
        )
        return (
            self.input_cost_per_token * uncached_input
            + cache_read_rate * cached_tokens
            + cache_write_rate * cache_write_tokens
            + self.output_cost_per_token * output_tokens
        )


class _LoadedTable(BaseModel):
    """The price table this process holds, and when upstream served it."""

    prices: dict[str, ModelPriceEntry] = Field(
        ..., description="Model name to price entry; empty when no table could be loaded."
    )
    served_at: float | None = Field(
        ...,
        description=(
            "`monotonic()` reading when upstream served this table; None when it did not, "
            "which is when recovery is still owed."
        ),
    )


# Guards table swaps only; network fetches run outside the lock.
_LOADED_TABLE_LOCK = threading.Lock()
_LOADED_TABLE: _LoadedTable | None = None


def _decode_table(payload: str, source: str) -> dict[str, ModelPriceEntry] | None:
    """Returns the price table `payload` holds, or None when it cannot be read as one."""
    try:
        data_dict: dict[str, dict[str, Any]] = json.loads(s=payload)
        entries = data_dict.items()
    except Exception as exc:
        # Broad on purpose: this payload is whatever upstream served or whatever the mirror
        # holds, and every way it can fail to be a table at all degrades the same way.
        logfire.warn(
            "model price table is unreadable",
            source=source,
            error_type=type(exc).__name__,
            _exc_info=exc,
        )
        return None

    prices: dict[str, ModelPriceEntry] = {}
    dropped: list[str] = []
    for name, entry in entries:
        try:
            prices[name] = ModelPriceEntry(**entry)
        except (TypeError, ValidationError):
            # Drop malformed rows individually so one bad upstream entry leaves the rest intact.
            dropped.append(name)
    if dropped:
        logfire.warn(
            "model price table has unreadable entries",
            source=source,
            dropped=len(dropped),
            kept=len(prices),
        )
    return prices


def _fetch_table() -> str | None:
    """Returns the upstream price table as raw text, or None when the fetch fails."""
    try:
        response = requests.get(url=MODEL_INFO_URL, timeout=PRICE_TABLE_FETCH_TIMEOUT_SECONDS)
        response.raise_for_status()
        return response.text
    except requests.RequestException as exc:
        logfire.warn(
            "model price table fetch failed",
            url=MODEL_INFO_URL,
            error_type=type(exc).__name__,
            _exc_info=exc,
        )
        return None


def _read_mirror() -> str | None:
    """Returns the mirrored price table as raw text, or None when there is no readable one."""
    try:
        # `errors="replace"` avoids UnicodeDecodeError bypassing except OSError.
        return MODEL_INFO_CACHE_PATH.read_text(encoding="utf-8", errors="replace")
    except FileNotFoundError:
        return None
    except OSError as exc:
        logfire.warn(
            "model price mirror is unreadable", path=str(MODEL_INFO_CACHE_PATH), _exc_info=exc
        )
        return None


def _write_mirror(payload: str) -> None:
    """Atomically mirrors `payload` to `MODEL_INFO_CACHE_PATH` via a unique temp file."""
    # Unique temp name prevents concurrent unlocked cold-start fetches from clobbering each other.
    tmp_path = MODEL_INFO_CACHE_PATH.with_name(
        f"{MODEL_INFO_CACHE_PATH.name}.{secrets.token_urlsafe(8)}.tmp"
    )
    try:
        MODEL_INFO_CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
        tmp_path.write_text(data=payload, encoding="utf-8")
        tmp_path.replace(target=MODEL_INFO_CACHE_PATH)
    except OSError as exc:
        with contextlib.suppress(OSError):
            tmp_path.unlink(missing_ok=True)
        logfire.warn(
            "model price mirror write failed", path=str(MODEL_INFO_CACHE_PATH), _exc_info=exc
        )


def _load_upstream() -> tuple[dict[str, ModelPriceEntry] | None, str]:
    """Returns `(prices, "served")` from upstream (mirroring non-empty), or `(None, reason)`."""
    payload = _fetch_table()
    if payload is None:
        return None, "unreachable"
    prices = _decode_table(payload=payload, source=MODEL_INFO_URL)
    if not prices:
        return None, "unusable"
    _write_mirror(payload=payload)
    return prices, "served"


def _load_mirror() -> tuple[dict[str, ModelPriceEntry], str]:
    """Returns `(prices, status)` from the local disk mirror without touching the network."""
    mirrored = _read_mirror()
    if mirrored is None:
        return {}, "absent"
    prices = _decode_table(payload=mirrored, source=str(MODEL_INFO_CACHE_PATH))
    if prices:
        logfire.info(
            "serving the mirrored model price table",
            path=str(MODEL_INFO_CACHE_PATH),
            entries=len(prices),
        )
        return prices, "served"
    return {}, "unusable"


def _load_table() -> _LoadedTable:
    """Returns the best table there is: upstream, else the mirror, else an empty one."""
    prices, upstream = _load_upstream()
    if prices:
        return _LoadedTable(prices=prices, served_at=monotonic())

    mirrored_prices, mirror = _load_mirror()
    if mirrored_prices:
        return _LoadedTable(prices=mirrored_prices, served_at=None)

    # Log at error since replies still succeed without a price table.
    logfire.error(
        "no model price table available; every model reads as unknown",
        upstream=upstream,
        mirror=mirror,
        url=MODEL_INFO_URL,
        path=str(MODEL_INFO_CACHE_PATH),
    )
    return _LoadedTable(prices={}, served_at=None)


def load_model_info() -> dict[str, ModelPriceEntry]:
    """Returns the cached LiteLLM model info table without performing network I/O.

    Reads the in-memory cache or falls back to the local disk mirror once on first call,
    returning an empty dict if no mirror is available. Upstream HTTP fetches run only in
    `refresh_model_info`.
    """
    global _LOADED_TABLE  # noqa: PLW0603 -- the process-wide price table

    with _LOADED_TABLE_LOCK:
        held = _LOADED_TABLE
    if held is not None:
        return held.prices

    prices, _ = _load_mirror()
    loaded = _LoadedTable(prices=prices, served_at=None)
    with _LOADED_TABLE_LOCK:
        # Keep an upstream table installed by a concurrent refresh instead of overwriting it.
        if _LOADED_TABLE is None:
            _LOADED_TABLE = loaded
        return _LOADED_TABLE.prices


def refresh_model_info() -> None:
    """Loads the price table if unset, or re-fetches upstream when degraded or past max age.

    Retains the currently held table if a refresh attempt fails.
    """
    global _LOADED_TABLE  # noqa: PLW0603 -- the process-wide price table

    with _LOADED_TABLE_LOCK:
        held = _LOADED_TABLE
    if held is None:
        loaded = _load_table()
        with _LOADED_TABLE_LOCK:
            if _LOADED_TABLE is None or loaded.served_at is not None:
                _LOADED_TABLE = loaded
        return
    if (
        held.served_at is not None
        and monotonic() - held.served_at < MODEL_INFO_MAX_AGE_HOURS * 3600
    ):
        return

    prices, _ = _load_upstream()
    if not prices:
        return
    with _LOADED_TABLE_LOCK:
        _LOADED_TABLE = _LoadedTable(prices=prices, served_at=monotonic())
    if held.served_at is None:
        logfire.info("recovered the upstream model price table", entries=len(prices))
    else:
        logfire.info("refreshed the upstream model price table", entries=len(prices))


def _price_entry(model_name: str) -> ModelPriceEntry | None:
    """Returns the table entry for `model_name`, checking `gemini/` before the bare name."""
    model_info = load_model_info()
    # Prefer gemini/ (Developer API) over bare name (Vertex); never try reseller prefixes.
    return model_info.get(f"gemini/{model_name}") or model_info.get(model_name)


def get_token_rates(model_name: str) -> tuple[float, float] | None:
    """Returns `(input_cost_per_token, output_cost_per_token)` for `model_name`, or None if unknown.

    Returns None rather than `(0.0, 0.0)` for unknown models to distinguish them from free models.

    Args:
        model_name (str): Model identifier to look up in the cached price table.
    """
    info = _price_entry(model_name=model_name)
    if info is None:
        return None
    return info.input_cost_per_token, info.output_cost_per_token


def get_token_pricing(model_name: str) -> TokenPricing | None:
    """Returns full `TokenPricing` (including cache rates) for `model_name`, or None if unknown.

    Args:
        model_name (str): Model identifier to look up in the cached price table.
    """
    info = _price_entry(model_name=model_name)
    if info is None:
        return None
    return TokenPricing(
        input_cost_per_token=info.input_cost_per_token,
        output_cost_per_token=info.output_cost_per_token,
        cache_read_input_token_cost=info.cache_read_input_token_cost,
        cache_creation_input_token_cost=info.cache_creation_input_token_cost,
    )


def get_media_pricing(model_name: str) -> MediaPricing | None:
    """Returns `MediaPricing` (token, modality, flat, and per-second rates) for `model_name`, or None.

    Args:
        model_name (str): Model identifier to look up in the cached price table.
    """
    info = _price_entry(model_name=model_name)
    if info is None:
        return None
    return MediaPricing(
        input_cost_per_token=info.input_cost_per_token,
        output_cost_per_token=info.output_cost_per_token,
        cache_read_input_token_cost=info.cache_read_input_token_cost,
        input_cost_per_image_token=info.input_cost_per_image_token,
        input_cost_per_video_token=info.input_cost_per_video_token,
        input_cost_per_audio_token=info.input_cost_per_audio_token,
        input_cost_per_image=info.input_cost_per_image,
        output_cost_per_image=info.output_cost_per_image,
        output_cost_per_image_token=info.output_cost_per_image_token,
        output_cost_per_video=info.output_cost_per_video,
        output_cost_per_video_token=info.output_cost_per_video_token,
        output_cost_per_audio_token=info.output_cost_per_audio_token,
        output_cost_per_reasoning_token=info.output_cost_per_reasoning_token,
        output_cost_per_video_per_second=info.output_cost_per_video_per_second,
        output_cost_per_second=info.output_cost_per_second,
        has_explicit_token_rates=any(
            getattr(info, field) is not None
            for field in info.model_fields_set & _TOKEN_PRICE_FIELDS
        ),
    )


def estimate_image_cost_usd(
    model_name: str,
    usage: MediaUsage | None = None,
    image_count: int = 1,
    input_image_count: int = 0,
) -> float | None:
    """Returns estimated USD cost for an image render on `model_name`, or None when unpriced.

    Args:
        model_name (str): Image model identifier to look up in the cached price table.
        usage (MediaUsage | None): Optional token/modality usage reported by the image endpoint.
        image_count (int): Number of rendered output images (used for flat per-image fallback).
        input_image_count (int): Number of source input images edited (used for flat input fallback).
    """
    pricing = get_media_pricing(model_name=model_name)
    if pricing is None:
        return None
    return pricing.estimate_image_cost_usd(
        usage=usage, image_count=image_count, input_image_count=input_image_count
    )


def estimate_video_cost_usd(
    model_name: str, usage: MediaUsage | None = None, duration_seconds: float | None = None
) -> float | None:
    """Returns estimated USD cost for a video render on `model_name`, or None when unpriced.

    Args:
        model_name (str): Video model identifier to look up in the cached price table.
        usage (MediaUsage | None): Optional token/modality usage reported by the video endpoint.
        duration_seconds (float | None): Known output video duration in seconds for per-second rates.
    """
    pricing = get_media_pricing(model_name=model_name)
    if pricing is None:
        return None
    return pricing.estimate_video_cost_usd(usage=usage, duration_seconds=duration_seconds)


def estimate_voice_cost_usd(
    model_name: str, usage: MediaUsage | None = None, duration_seconds: float | None = None
) -> float | None:
    """Returns estimated USD cost for a voice (TTS) render on `model_name`, or None when unpriced.

    Args:
        model_name (str): TTS model identifier to look up in the cached price table.
        usage (MediaUsage | None): Optional token/modality usage reported by the TTS endpoint.
        duration_seconds (float | None): Known audio duration in seconds for per-second fallback.
    """
    pricing = get_media_pricing(model_name=model_name)
    if pricing is None:
        return None
    return pricing.estimate_voice_cost_usd(usage=usage, duration_seconds=duration_seconds)


def estimate_music_cost_usd(
    model_name: str,
    usage: MediaUsage | None = None,
    clip_count: int = 1,
    duration_seconds: float | None = None,
) -> float | None:
    """Returns estimated USD cost for a music render on `model_name`, or None when unpriced.

    Args:
        model_name (str): Music model identifier to look up in the cached price table.
        usage (MediaUsage | None): Optional token/modality usage reported by the music endpoint.
        clip_count (int): Number of rendered clips (used for Lyria flat per-clip fallback).
        duration_seconds (float | None): Known audio duration in seconds for per-second fallback.
    """
    pricing = get_media_pricing(model_name=model_name)
    if pricing is None:
        return None
    return pricing.estimate_music_cost_usd(
        usage=usage, clip_count=clip_count, duration_seconds=duration_seconds
    )


def get_supported_modalities(model_name: str) -> set[str]:
    """Returns the input modality strings accepted by `model_name`.

    Reads `supported_modalities` from the cached LiteLLM price table. Where the table does
    not say, a Gemini model defaults to `{"text", "image", "audio", "video"}` and any other
    model defaults to `{"text", "image"}`.

    Args:
        model_name (str): Model identifier to look up in the cached price table.
    """
    info = _price_entry(model_name=model_name)
    if info is not None and info.supported_modalities is not None:
        return set(info.supported_modalities)
    if "gemini" in model_name:
        return {"text", "image", "audio", "video"}
    return {"text", "image"}
