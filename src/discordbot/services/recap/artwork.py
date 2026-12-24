"""Best-effort editorial artwork generator for recap Cover (2:3) and Highlights (16:9) cards.

Uses `AsyncOpenAI` (`images.edit` / `images.generate`) through the LiteLLM proxy. Cover artwork
attempts stylized avatar fusion via `images.edit` when a user avatar is available, degrades to
text-only `images.generate` on any edit error or refusal, and returns None on complete failure so
the Pillow renderer draws a clean gradient backdrop.
"""

import base64
from typing import Final
import asyncio
from collections.abc import Mapping

from openai import AsyncOpenAI
import logfire
from pydantic import Field, BaseModel, ConfigDict, SkipValidation

from discordbot.typings.models import ModelSettings, RuntimeModelCatalog
from discordbot.typings.timeouts import INLINE_IMAGE_TIMEOUT_SECONDS
from discordbot.utils.model_pricing import MediaUsage, estimate_image_cost_usd

_ZERO_TEXT_GUARD: Final[str] = (
    "Strictly ZERO text, zero letters, zero words, zero numbers, zero typography, zero logos, "
    "zero watermarks, zero borders, and zero UI overlays anywhere in the image."
)
_COVER_EDIT_PREFIX: Final[str] = (
    "Vertical 2:3 editorial poster illustration fusing the attached reference character portrait(s) "
    "into a cohesive dark-neon night-sky scene with atmospheric rim lighting and dark uncluttered "
    "breathing room at the very top and bottom edges for poster legibility. "
)
_COVER_GENERATE_PREFIX: Final[str] = (
    "Vertical 2:3 editorial poster illustration in a rich dark-neon night aesthetic with luminous "
    "gold and cyan accents, keeping dark uncluttered negative space at the very top and bottom "
    "edges. "
)
_GUILD_COVER_EDIT_PREFIX: Final[str] = (
    "Vertical 2:3 editorial guild poster illustration stylizing and fusing the attached server "
    "emblem and mischievous black-cat companion into a dramatic dark-crimson and warm-gold "
    "night scene with dark uncluttered negative space at the very top and bottom edges for "
    "poster legibility. "
)
_HIGHLIGHTS_PREFIX: Final[str] = (
    "Widescreen 16:9 panoramic editorial banner illustration in a deep emerald-teal and warm gold "
    "night palette with rich storytelling detail. "
)


class RecapArtworkResult(BaseModel):
    """Rendered cover and highlights banner artwork bytes with optional combined USD cost."""

    model_config = ConfigDict(frozen=True)

    cover_art: bytes | None = Field(
        default=None, description="Rendered vertical 2:3 cover artwork bytes, or None on fallback."
    )
    highlights_art: bytes | None = Field(
        default=None, description="Rendered widescreen 16:9 banner bytes, or None on fallback."
    )
    image_model_name: str = Field(
        default="", description="Image model identifier used for artwork requests."
    )
    cost_usd: float | None = Field(
        default=None, description="Estimated combined USD cost for rendered artwork, or None."
    )


def _field_value(container: object, key: str) -> object:
    """Reads `key` from a mapping or attribute-bearing SDK object, returning None if absent."""
    if container is None:
        return None
    if isinstance(container, Mapping):
        return container.get(key)
    return getattr(container, key, None)


def _optional_non_negative_int(container: object, key: str) -> int | None:
    """Returns a non-negative integer for `key` in `container`, or None when absent or non-int."""
    raw = _field_value(container=container, key=key)
    if isinstance(raw, bool) or not isinstance(raw, int):
        return None
    return max(0, raw)


def _extract_image_usage(usage: object) -> MediaUsage | None:
    """Extracts `MediaUsage` from an `ImagesResponse.usage` object, or None when absent/zero."""
    if usage is None:
        return None
    input_tokens = _optional_non_negative_int(container=usage, key="input_tokens") or 0
    output_tokens = _optional_non_negative_int(container=usage, key="output_tokens") or 0
    if input_tokens == 0 and output_tokens == 0:
        return None
    in_details = _field_value(container=usage, key="input_tokens_details")
    out_details = _field_value(container=usage, key="output_tokens_details")
    if out_details is None:
        out_details = _field_value(container=usage, key="completion_tokens_details")
    return MediaUsage(
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        cached_tokens=_optional_non_negative_int(container=in_details, key="cached_tokens") or 0,
        input_text_tokens=_optional_non_negative_int(container=in_details, key="text_tokens"),
        input_image_tokens=_optional_non_negative_int(container=in_details, key="image_tokens"),
        output_text_tokens=_optional_non_negative_int(container=out_details, key="text_tokens"),
        output_image_tokens=_optional_non_negative_int(container=out_details, key="image_tokens"),
        output_audio_tokens=_optional_non_negative_int(container=out_details, key="audio_tokens"),
        output_reasoning_tokens=_optional_non_negative_int(
            container=out_details, key="reasoning_tokens"
        ),
    )


class RecapArtworkGenerator(BaseModel):
    """Best-effort cover and highlights artwork generator over the LiteLLM proxy."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    client: SkipValidation[AsyncOpenAI] = Field(
        ..., description="Shared LiteLLM-proxy `AsyncOpenAI` client."
    )
    image_model: ModelSettings = Field(
        default_factory=lambda: RuntimeModelCatalog().image_model,
        description="Image model settings from `RuntimeModelCatalog`.",
    )

    async def _call_image_endpoint(
        self, prompt: str, end_user_id: str, image_bytes_list: list[bytes] | None = None
    ) -> tuple[bytes, float | None]:
        """Executes one image generation or edit call and returns decoded bytes plus USD cost."""
        async with asyncio.timeout(delay=INLINE_IMAGE_TIMEOUT_SECONDS):
            if image_bytes_list:
                responses = await self.client.images.edit(
                    image=image_bytes_list,
                    prompt=prompt,
                    model=self.image_model.name,
                    n=1,
                    response_format="b64_json",
                    quality="auto",
                    size="auto",
                    extra_headers={"x-litellm-end-user-id": end_user_id},
                )
            else:
                responses = await self.client.images.generate(
                    prompt=prompt,
                    model=self.image_model.name,
                    n=1,
                    response_format="b64_json",
                    quality="auto",
                    size="auto",
                    extra_headers={"x-litellm-end-user-id": end_user_id},
                )
        image_b64 = responses.data[0].b64_json if responses.data else None
        if not image_b64:
            raise ValueError("Image operation returned empty b64_json payload")
        usage = _extract_image_usage(usage=getattr(responses, "usage", None))
        cost_usd = estimate_image_cost_usd(
            model_name=self.image_model.name,
            usage=usage,
            image_count=len(responses.data or ()),
            input_image_count=len(image_bytes_list or ()),
        )
        return base64.b64decode(image_b64), cost_usd

    async def generate_cover_art(
        self,
        prompt: str,
        end_user_id: str,
        user_avatar_bytes: bytes | None = None,
        bot_avatar_bytes: bytes | None = None,
    ) -> tuple[bytes | None, float | None]:
        """Generates 2:3 cover art via avatar-fused `images.edit`, falling back to `images.generate` then None.

        Args:
            prompt (str): Editorial illustration description from `UserRecapCopy.cover_art_prompt`.
            end_user_id (str): End-user identifier sent in `x-litellm-end-user-id`.
            user_avatar_bytes (bytes | None): Optional non-default user avatar PNG/JPEG bytes.
            bot_avatar_bytes (bytes | None): Optional bot avatar bytes for character fusion.
        """
        if user_avatar_bytes:
            edit_images = [user_avatar_bytes]
            if bot_avatar_bytes:
                edit_images.append(bot_avatar_bytes)
            edit_prompt = f"{_COVER_EDIT_PREFIX}{prompt.strip()} {_ZERO_TEXT_GUARD}"
            try:
                return await self._call_image_endpoint(
                    prompt=edit_prompt, end_user_id=end_user_id, image_bytes_list=edit_images
                )
            except Exception as exc:
                # Broad on purpose: avatar-edit refusals, bad bytes, or proxy errors fall back to
                # text-only generation so cover artwork still renders cleanly.
                logfire.warn(
                    "Recap avatar-fused cover edit failed; falling back to text-only generate",
                    model=self.image_model.name,
                    end_user_id=end_user_id,
                    error_type=type(exc).__name__,
                    _exc_info=exc,
                )

        gen_prompt = f"{_COVER_GENERATE_PREFIX}{prompt.strip()} {_ZERO_TEXT_GUARD}"
        try:
            return await self._call_image_endpoint(
                prompt=gen_prompt, end_user_id=end_user_id, image_bytes_list=None
            )
        except Exception as exc:
            # Broad on purpose: best-effort cover art degrades cleanly to Pillow gradient backdrop.
            logfire.warn(
                "Recap cover art generation failed; renderer will use gradient backdrop",
                model=self.image_model.name,
                end_user_id=end_user_id,
                error_type=type(exc).__name__,
                _exc_info=exc,
            )
            return None, None

    async def generate_highlights_art(
        self, prompt: str, end_user_id: str
    ) -> tuple[bytes | None, float | None]:
        """Generates 16:9 highlights banner art via `images.generate`, returning `(None, None)` on failure."""
        gen_prompt = f"{_HIGHLIGHTS_PREFIX}{prompt.strip()} {_ZERO_TEXT_GUARD}"
        try:
            return await self._call_image_endpoint(
                prompt=gen_prompt, end_user_id=end_user_id, image_bytes_list=None
            )
        except Exception as exc:
            # Broad on purpose: best-effort banner degrades cleanly to Pillow geometric backdrop.
            logfire.warn(
                "Recap highlights banner generation failed; renderer will use geometric banner",
                model=self.image_model.name,
                end_user_id=end_user_id,
                error_type=type(exc).__name__,
                _exc_info=exc,
            )
            return None, None

    async def generate_all(
        self,
        cover_prompt: str,
        highlights_prompt: str,
        end_user_id: str,
        user_avatar_bytes: bytes | None = None,
        bot_avatar_bytes: bytes | None = None,
    ) -> RecapArtworkResult:
        """Generates cover and highlights artwork and combines their estimated USD costs."""
        cover_art, cover_cost = await self.generate_cover_art(
            prompt=cover_prompt,
            end_user_id=end_user_id,
            user_avatar_bytes=user_avatar_bytes,
            bot_avatar_bytes=bot_avatar_bytes,
        )
        highlights_art, highlights_cost = await self.generate_highlights_art(
            prompt=highlights_prompt, end_user_id=end_user_id
        )
        costs = [c for c in (cover_cost, highlights_cost) if c is not None]
        return RecapArtworkResult(
            cover_art=cover_art,
            highlights_art=highlights_art,
            image_model_name=self.image_model.name,
            cost_usd=sum(costs) if costs else None,
        )

    async def generate_guild_cover_art(
        self,
        prompt: str,
        end_user_id: str,
        guild_icon_bytes: bytes | None = None,
        bot_avatar_bytes: bytes | None = None,
    ) -> tuple[bytes | None, float | None]:
        """Generates 2:3 guild cover art via emblem-fused `images.edit`, falling back to generate then None."""
        if guild_icon_bytes:
            edit_images = [guild_icon_bytes]
            if bot_avatar_bytes:
                edit_images.append(bot_avatar_bytes)
            edit_prompt = f"{_GUILD_COVER_EDIT_PREFIX}{prompt.strip()} {_ZERO_TEXT_GUARD}"
            try:
                return await self._call_image_endpoint(
                    prompt=edit_prompt, end_user_id=end_user_id, image_bytes_list=edit_images
                )
            except Exception as exc:
                # Broad on purpose: icon-edit refusals or proxy errors fall back to text-only art.
                logfire.warn(
                    "Guild recap emblem-fused cover edit failed; falling back to text-only generate",
                    model=self.image_model.name,
                    end_user_id=end_user_id,
                    error_type=type(exc).__name__,
                    _exc_info=exc,
                )

        gen_prompt = f"{_COVER_GENERATE_PREFIX}{prompt.strip()} {_ZERO_TEXT_GUARD}"
        try:
            return await self._call_image_endpoint(
                prompt=gen_prompt, end_user_id=end_user_id, image_bytes_list=None
            )
        except Exception as exc:
            # Broad on purpose: best-effort cover art degrades cleanly to geometric Pillow cover.
            logfire.warn(
                "Guild recap cover art generation failed; renderer will use geometric backdrop",
                model=self.image_model.name,
                end_user_id=end_user_id,
                error_type=type(exc).__name__,
                _exc_info=exc,
            )
            return None, None

    async def generate_guild_all(
        self,
        cover_prompt: str,
        highlights_prompt: str,
        guild_id: int,
        guild_icon_bytes: bytes | None = None,
        bot_avatar_bytes: bytes | None = None,
    ) -> RecapArtworkResult:
        """Generates guild cover and highlights artwork and combines their estimated USD costs."""
        end_user_id = f"guild:{guild_id}"
        cover_art, cover_cost = await self.generate_guild_cover_art(
            prompt=cover_prompt,
            end_user_id=end_user_id,
            guild_icon_bytes=guild_icon_bytes,
            bot_avatar_bytes=bot_avatar_bytes,
        )
        highlights_art, highlights_cost = await self.generate_highlights_art(
            prompt=highlights_prompt, end_user_id=end_user_id
        )
        costs = [c for c in (cover_cost, highlights_cost) if c is not None]
        return RecapArtworkResult(
            cover_art=cover_art,
            highlights_art=highlights_art,
            image_model_name=self.image_model.name,
            cost_usd=sum(costs) if costs else None,
        )


async def generate_guild_recap_artwork(  # noqa: PLR0913 -- explicit artwork inputs for standalone callers
    client: AsyncOpenAI,
    cover_prompt: str,
    highlights_prompt: str,
    guild_id: int,
    guild_icon_bytes: bytes | None = None,
    bot_avatar_bytes: bytes | None = None,
    image_model: ModelSettings | None = None,
) -> RecapArtworkResult:
    """Generates best-effort guild cover (2:3) and highlights (16:9) artwork via LiteLLM proxy."""
    generator = (
        RecapArtworkGenerator(client=client, image_model=image_model)
        if image_model is not None
        else RecapArtworkGenerator(client=client)
    )
    return await generator.generate_guild_all(
        cover_prompt=cover_prompt,
        highlights_prompt=highlights_prompt,
        guild_id=guild_id,
        guild_icon_bytes=guild_icon_bytes,
        bot_avatar_bytes=bot_avatar_bytes,
    )
