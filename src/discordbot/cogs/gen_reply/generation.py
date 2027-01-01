"""Media-generation services: prompt refinement and image, voice, video, and music renderers."""

import re
import time
import base64
from typing import TYPE_CHECKING, Final, Literal, Protocol, cast
import asyncio
from collections.abc import Mapping, Sequence

from google import genai
from openai import AsyncOpenAI
import logfire
from pydantic import Field, BaseModel, ConfigDict, SkipValidation
from google.genai.interactions import (
    TextContentParam,
    VideoConfigParam,
    ImageContentParam,
    SpeechConfigParam,
    VideoContentParam,
    GenerationConfigParam,
    SpeechAnnotationParam,
    AudioResponseFormatParam,
    VideoResponseFormatParam,
)
from openai.types.responses.response_input_param import ResponseInputParam, EasyInputMessageParam
from openai.types.responses.response_input_text_param import ResponseInputTextParam
from openai.types.responses.response_input_image_param import ResponseInputImageParam

from discordbot.utils.llm import output_text_or_empty
from discordbot.typings.media import LoadedMedia
from discordbot.typings.models import ModelSettings
from discordbot.typings.timeouts import (
    VOICE_TIMEOUT_SECONDS,
    FILES_READY_TIMEOUT_SECONDS,
    INLINE_IMAGE_TIMEOUT_SECONDS,
    MUSIC_RENDER_TIMEOUT_SECONDS,
    VIDEO_RENDER_TIMEOUT_SECONDS,
)
from discordbot.utils.llm_errors import is_safety_refusal_error
from discordbot.utils.model_pricing import (
    MediaUsage,
    estimate_image_cost_usd,
    estimate_music_cost_usd,
    estimate_video_cost_usd,
    estimate_voice_cost_usd,
)
from discordbot.utils.llm_transcript import defuse_separator_fences
from discordbot.cogs.gen_reply.images import to_data_uri
from discordbot.typings.context_budgets import MAX_VIDEO_REFERENCE_IMAGES
from discordbot.cogs.gen_reply.files_api import upload_until_active

if TYPE_CHECKING:
    from google.genai.interactions import ImageContentMimeType
    from openai.types.responses.response_input_file_param import ResponseInputFileParam

TTS_VOICE = "Despina"

# Deterministic tag emitted by `PromptGenerator` when depicting 破貓 herself; keeps plain
# `responses.create` so Gemini built-in search/URL tools keep grounding (structured JSON schema
# drops grounding on Gemini and `responses.parse` rejects Gemini's non-typed tool dicts).
SELF_REFERENCE_TAG: Final[str] = "<self-reference/>"
_SELF_REFERENCE_TAG_RE = re.compile(pattern=r"</?self-reference\s*/?>", flags=re.IGNORECASE)

_MENTION_RE = re.compile(r"<(?:@[!&]?|#)(\d+)>")
_CUSTOM_EMOJI_RE = re.compile(r"<a?:\w+:\d+>")
_TIMESTAMP_RE = re.compile(r"<t:-?\d+(?::[tTdDfFR])?>")
_SLASH_COMMAND_RE = re.compile(r"</([\w ]+):\d+>")
_COLLAPSE_SPACES_RE = re.compile(r"[ \t]{2,}")


class MentionNameResolver(Protocol):
    """Resolves a Discord snowflake (member/role/channel) to a name for the spoken reply."""

    def __call__(self, target_id: int) -> str | None:
        """Returns the spoken name for `target_id`, or None when unresolved.

        Args:
            target_id (int): Discord snowflake id to resolve.
        """
        ...


def speechify_discord_markup(text: str, resolve_name: MentionNameResolver) -> str:
    """Returns `text` with Discord markup rewritten into plain spoken text for TTS synthesis.

    Replaces mentions with `resolve_name` (or drops unresolved ones), strips custom emoji and
    timestamp tags, and keeps only the command words of slash-command references.

    Args:
        text (str): Reply text that may contain Discord markup.
        resolve_name (MentionNameResolver): Resolver for member, role, and channel ids.
    """

    def _named(match: re.Match[str]) -> str:
        return resolve_name(target_id=int(match.group(1))) or ""

    cleaned = _MENTION_RE.sub(_named, text)
    cleaned = _CUSTOM_EMOJI_RE.sub("", cleaned)
    cleaned = _TIMESTAMP_RE.sub("", cleaned)
    cleaned = _SLASH_COMMAND_RE.sub(r"\1", cleaned)
    cleaned = _COLLAPSE_SPACES_RE.sub(" ", cleaned)
    return cleaned.strip()


VoiceOutcome = Literal["ok", "empty", "timeout", "error"]
MediaOutcome = Literal["ok", "safety", "error"]


class MediaRenderTelemetry(BaseModel):
    """Token usage and estimated USD cost captured from one or more media generation calls."""

    model_config = ConfigDict(frozen=True)

    input_tokens: int | None = Field(
        default=None, description="Billed input tokens reported by the media generator, or None."
    )
    output_tokens: int | None = Field(
        default=None, description="Billed output tokens reported by the media generator, or None."
    )
    cached_tokens: int | None = Field(
        default=None, description="Cached input tokens reported by the media generator, or None."
    )
    cost_usd: float | None = Field(
        default=None, description="Estimated USD cost for the media generation call, or None."
    )

    @classmethod
    def combine(cls, items: Sequence["MediaRenderTelemetry"]) -> "MediaRenderTelemetry":
        """Returns accumulated token counts and USD cost across `items`, preserving None when all absent."""
        inputs = [item.input_tokens for item in items if item.input_tokens is not None]
        outputs = [item.output_tokens for item in items if item.output_tokens is not None]
        cached = [item.cached_tokens for item in items if item.cached_tokens is not None]
        costs = [item.cost_usd for item in items if item.cost_usd is not None]
        return cls(
            input_tokens=sum(inputs) if inputs else None,
            output_tokens=sum(outputs) if outputs else None,
            cached_tokens=sum(cached) if cached else None,
            cost_usd=sum(costs) if costs else None,
        )


class VoiceClip(BaseModel):
    """Result of one synthesis attempt: the audio (when produced) plus why it ended.

    A failed attempt carries `audio=None` and a non-`"ok"` `outcome`; the caller always degrades
    to a plain text reply and uses `outcome` to decide its best-effort failure hint.
    """

    audio: bytes | None = Field(
        default=None, description="Rendered WAV bytes, or None when no clip was produced."
    )
    outcome: VoiceOutcome = Field(
        ..., description="Why synthesis ended; drives the caller's best-effort failure hint."
    )
    telemetry: MediaRenderTelemetry = Field(
        default_factory=MediaRenderTelemetry,
        description="Optional token usage and USD cost recorded for this voice render.",
    )


class RenderedMedia(BaseModel):
    """Rendered media bytes paired with optional usage and cost telemetry."""

    model_config = ConfigDict(frozen=True)

    data: bytes = Field(..., description="Rendered media payload bytes (PNG or MP4).")
    telemetry: MediaRenderTelemetry = Field(
        default_factory=MediaRenderTelemetry,
        description="Optional token usage and USD cost recorded for this render.",
    )


class MediaGenerationResult(BaseModel):
    """Best-effort inline media generation outcome carrying rendered bytes or failure reason."""

    model_config = ConfigDict(frozen=True)

    media: RenderedMedia | None = Field(
        default=None,
        description="Rendered media bytes and telemetry, or None when generation failed.",
    )
    outcome: MediaOutcome = Field(
        default="ok",
        description="Whether generation succeeded, was blocked by safety filtering, or failed otherwise.",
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
    """Extracts `MediaUsage` from an OpenAI/LiteLLM `ImagesResponse.usage`, or None if absent/zero."""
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


def _sum_modality_tokens(entries: object) -> dict[str, int]:
    """Aggregates `ModalityTokens` entries into `{lowercase_modality: token_count}`."""
    if not isinstance(entries, Sequence) or isinstance(entries, (str, bytes)):
        return {}
    totals: dict[str, int] = {}
    for entry in entries:
        modality = _field_value(container=entry, key="modality")
        tokens = _optional_non_negative_int(container=entry, key="tokens")
        if isinstance(modality, str) and modality and tokens is not None:
            key = modality.lower()
            totals[key] = totals.get(key, 0) + tokens
    return totals


def _extract_interaction_usage(usage: object) -> MediaUsage | None:
    """Extracts `MediaUsage` from a Gemini Interactions `Usage` object, or None if absent/zero."""
    if usage is None:
        return None
    base_input = _optional_non_negative_int(container=usage, key="total_input_tokens") or 0
    tool_input = _optional_non_negative_int(container=usage, key="total_tool_use_tokens") or 0
    input_tokens = base_input + tool_input
    base_output = _optional_non_negative_int(container=usage, key="total_output_tokens") or 0
    thought_tokens = _optional_non_negative_int(container=usage, key="total_thought_tokens")
    output_tokens = base_output + (thought_tokens or 0)
    if input_tokens == 0 and output_tokens == 0:
        return None
    cached_tokens = _optional_non_negative_int(container=usage, key="total_cached_tokens") or 0

    in_modalities = _sum_modality_tokens(
        entries=_field_value(container=usage, key="input_tokens_by_modality")
    )
    for modality, count in _sum_modality_tokens(
        entries=_field_value(container=usage, key="tool_use_tokens_by_modality")
    ).items():
        in_modalities[modality] = in_modalities.get(modality, 0) + count
    out_modalities = _sum_modality_tokens(
        entries=_field_value(container=usage, key="output_tokens_by_modality")
    )
    return MediaUsage(
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        cached_tokens=cached_tokens,
        input_text_tokens=in_modalities.get("text"),
        input_image_tokens=in_modalities.get("image"),
        input_video_tokens=in_modalities.get("video"),
        input_audio_tokens=in_modalities.get("audio"),
        output_text_tokens=out_modalities.get("text"),
        output_image_tokens=out_modalities.get("image"),
        output_video_tokens=out_modalities.get("video"),
        output_audio_tokens=out_modalities.get("audio"),
        output_reasoning_tokens=thought_tokens,
    )


def _telemetry_from_usage(
    usage: MediaUsage | None, cost_usd: float | None
) -> MediaRenderTelemetry:
    """Builds `MediaRenderTelemetry`, keeping token columns None when no usage was reported."""
    return MediaRenderTelemetry(
        input_tokens=usage.input_tokens if usage is not None else None,
        output_tokens=usage.output_tokens if usage is not None else None,
        cached_tokens=usage.cached_tokens if usage is not None else None,
        cost_usd=cost_usd,
    )


class ImageGenerator(BaseModel):
    """Image renderer through the LiteLLM proxy, in raising (`render`) and best-effort (`generate`) forms."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    client: SkipValidation[AsyncOpenAI] = Field(
        ..., description="Shared LiteLLM-proxy client used for the image render."
    )
    image_model: ModelSettings = Field(
        ..., description="Model settings for image generation and editing."
    )

    async def render(
        self, prompt: str, end_user_id: str, image_bytes_list: list[bytes] | None = None
    ) -> RenderedMedia:
        """Returns rendered PNG bytes and telemetry from `prompt`, editing `image_bytes_list` when provided.

        Retries once on an empty response payload before raising `ValueError`.

        Args:
            prompt (str): Generation or editing prompt.
            end_user_id (str): Discord username sent as the LiteLLM end-user header.
            image_bytes_list (list[bytes] | None): Source image bytes to edit, or None to
                generate a fresh image.

        Raises:
            ValueError: Both attempts returned no image data.
        """

        async def _dispatch() -> tuple[str | None, object | None, int]:
            if image_bytes_list:
                responses = await self.client.images.edit(
                    image=image_bytes_list,
                    prompt=prompt or "Edit or refine according to the attached content.",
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
            return image_b64, getattr(responses, "usage", None), len(responses.data or ())

        for attempt in range(2):
            image_b64, raw_usage, image_count = await _dispatch()
            if image_b64 is not None:
                usage = _extract_image_usage(usage=raw_usage)
                cost_usd = estimate_image_cost_usd(
                    model_name=self.image_model.name,
                    usage=usage,
                    image_count=image_count,
                    input_image_count=len(image_bytes_list or ()),
                )
                return RenderedMedia(
                    data=base64.b64decode(image_b64),
                    telemetry=_telemetry_from_usage(usage=usage, cost_usd=cost_usd),
                )
            if attempt == 0:
                logfire.info(
                    "Image operation returned an empty result; retrying once",
                    model=self.image_model.name,
                    edit=bool(image_bytes_list),
                )
        raise ValueError("Image operation returned no image data after one retry")

    async def generate_result(
        self, user_prompt: str, end_user_id: str, image_bytes_list: list[bytes] | None = None
    ) -> MediaGenerationResult:
        """Returns a `MediaGenerationResult` distinguishing safety refusals from other failures.

        Args:
            user_prompt (str): Image description or edit instructions.
            end_user_id (str): Discord username sent as the LiteLLM end-user header.
            image_bytes_list (list[bytes] | None): Optional source image bytes to edit in place.
        """
        started = time.monotonic()
        try:
            async with asyncio.timeout(delay=INLINE_IMAGE_TIMEOUT_SECONDS):
                rendered = await self.render(
                    prompt=user_prompt, end_user_id=end_user_id, image_bytes_list=image_bytes_list
                )
        except Exception as exc:
            # Broad: inline-marker boundary degrades to no image on timeout, empty data, or error.
            safety_refusal = is_safety_refusal_error(exc=exc)
            logfire.warn(
                "Inline image generation failed; replying without an image",
                model=self.image_model.name,
                error_type=type(exc).__name__,
                safety_refusal=safety_refusal,
                end_user_id=end_user_id,
                edit=bool(image_bytes_list),
                _exc_info=exc,
            )
            return MediaGenerationResult(outcome="safety" if safety_refusal else "error")
        logfire.info(
            "gen_reply inline image generated",
            elapsed_seconds=time.monotonic() - started,
            model=self.image_model.name,
            image_bytes=len(rendered.data),
            cost=rendered.telemetry.cost_usd,
        )
        return MediaGenerationResult(media=rendered, outcome="ok")

    async def generate_with_telemetry(
        self, user_prompt: str, end_user_id: str, image_bytes_list: list[bytes] | None = None
    ) -> RenderedMedia | None:
        """Returns rendered PNG bytes and telemetry from `user_prompt`, or None on failure/timeout.

        Args:
            user_prompt (str): Image description or edit instructions.
            end_user_id (str): Discord username sent as the LiteLLM end-user header.
            image_bytes_list (list[bytes] | None): Optional source image bytes to edit in place.
        """
        result = await self.generate_result(
            user_prompt=user_prompt, end_user_id=end_user_id, image_bytes_list=image_bytes_list
        )
        return result.media

    async def generate(
        self, user_prompt: str, end_user_id: str, image_bytes_list: list[bytes] | None = None
    ) -> bytes | None:
        """Returns PNG bytes rendered from `user_prompt`, or None on any failure or timeout.

        Args:
            user_prompt (str): Image description or edit instructions.
            end_user_id (str): Discord username sent as the LiteLLM end-user header.
            image_bytes_list (list[bytes] | None): Optional source image bytes to edit in place.
        """
        rendered = await self.generate_with_telemetry(
            user_prompt=user_prompt, end_user_id=end_user_id, image_bytes_list=image_bytes_list
        )
        return rendered.data if rendered is not None else None


class RefinedPrompt(BaseModel):
    """Refined media generation prompt paired with whether to append the persona reference image."""

    model_config = ConfigDict(frozen=True)

    prompt: str = Field(
        ..., description="Final self-contained prompt handed to the media renderer."
    )
    include_self_reference: bool = Field(
        default=False,
        description=(
            "Whether the refined request depicts 破貓 herself and should append the configured "
            "persona reference image as the final reference."
        ),
    )


def parse_refined_prompt(raw: str, fallback: str) -> RefinedPrompt:
    """Parses optional `SELF_REFERENCE_TAG` out of `raw`, falling back to `fallback` when empty."""
    include_self_reference = _SELF_REFERENCE_TAG_RE.search(string=raw) is not None
    cleaned = _SELF_REFERENCE_TAG_RE.sub(repl="", string=raw).strip()
    return RefinedPrompt(prompt=cleaned or fallback, include_self_reference=include_self_reference)


class PromptGenerator(BaseModel):
    """Prompt director that expands a user request into a grounded generation prompt on the proxy."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    client: SkipValidation[AsyncOpenAI] = Field(
        ..., description="Shared LiteLLM-proxy client used for the refinement call."
    )
    prompt_model: ModelSettings = Field(
        ..., description="Model settings for the prompt director, which needs the grounding tools."
    )

    async def refine(
        self,
        user_prompt: str,
        instructions: str,
        end_user_id: str,
        image_bytes_list: list[bytes] | None = None,
        conversation_context: str | None = None,
    ) -> RefinedPrompt:
        """Returns a `RefinedPrompt`, falling back to `user_prompt` when the draft is empty.

        Errors and timeouts propagate so the turn fails instead of rendering an ungrounded prompt.

        Args:
            user_prompt (str): Raw user generation request.
            instructions (str): Developer instructions for the refinement pass.
            end_user_id (str): Discord username sent as the LiteLLM end-user header.
            image_bytes_list (list[bytes] | None): Optional source images passed as visual context.
            conversation_context (str | None): Optional recent text-only conversation lines used
                only to resolve references, pronouns, or follow-up edits in `user_prompt`.
        """
        if conversation_context is not None and conversation_context.strip():
            safe_context = defuse_separator_fences(text=conversation_context.strip())
            safe_prompt = defuse_separator_fences(text=user_prompt)
            request_text = (
                f"==== Recent conversation (reference only) ====\n{safe_context}\n"
                f"==== Current generation request ====\n{safe_prompt}"
            )
        else:
            request_text = f"User generation request:\n{user_prompt}"
        director_content: list[
            ResponseInputTextParam | ResponseInputImageParam | ResponseInputFileParam
        ] = [ResponseInputTextParam(text=request_text, type="input_text")]
        for image_bytes in image_bytes_list or []:
            director_content.append(
                ResponseInputImageParam(
                    image_url=to_data_uri(data=image_bytes), detail="auto", type="input_image"
                )
            )
        director_input: list[EasyInputMessageParam] = [
            EasyInputMessageParam(role="user", content=director_content)
        ]
        started = time.monotonic()
        with logfire.span("gen_reply prompt refine", model=self.prompt_model.name):
            responses = await self.client.responses.create(
                model=self.prompt_model.name,
                instructions=instructions,
                input=cast("ResponseInputParam", director_input),
                reasoning=self.prompt_model.reasoning,
                tools=list(self.prompt_model.tools),
                extra_headers={"x-litellm-end-user-id": end_user_id},
            )
        raw_output = output_text_or_empty(responses=responses).strip()
        result = parse_refined_prompt(raw=raw_output, fallback=user_prompt)
        logfire.info(
            "gen_reply prompt refine done",
            elapsed_seconds=time.monotonic() - started,
            model=self.prompt_model.name,
            refined=bool(raw_output),
            include_self_reference=result.include_self_reference,
        )
        return result


class VoiceGenerator(BaseModel):
    """Best-effort text-to-speech renderer on the Interactions API through the LiteLLM proxy.

    Gemini TTS speaks its `text` verbatim, so a delivery style rides beside it as a
    `speech_metadata` annotation, which the proxy's `audio.speech` route cannot carry.
    """

    model_config = ConfigDict(arbitrary_types_allowed=True)

    client: SkipValidation[genai.Client] = Field(
        ..., description="Gemini client pointed at the LiteLLM proxy for the Interactions call."
    )
    model_name: str = Field(..., description="TTS model string dispatched on the proxy.")

    async def generate(self, text: str, end_user_id: str, style: str | None = None) -> VoiceClip:
        """Returns a `VoiceClip` synthesized from `text`, capturing any timeout or error in `outcome`.

        Args:
            text (str): Spoken text to synthesize.
            end_user_id (str): Discord username sent as the LiteLLM end-user header.
            style (str | None): Delivery direction for the whole clip, or None for the voice's own.
        """
        spoken = text.strip()
        if not spoken:
            logfire.info(
                "Voice synthesis skipped: reply text was empty after stripping",
                end_user_id=end_user_id,
            )
            return VoiceClip(outcome="empty")
        content = TextContentParam(type="text", text=spoken)
        if style:
            content["annotations"] = [SpeechAnnotationParam(type="speech_metadata", style=style)]
        try:
            async with asyncio.timeout(delay=VOICE_TIMEOUT_SECONDS):
                responses = await self.client.aio.interactions.create(
                    model=self.model_name,
                    input=[content],
                    response_format=AudioResponseFormatParam(type="audio", mime_type="audio/wav"),
                    generation_config=GenerationConfigParam(
                        speech_config=[SpeechConfigParam(voice=TTS_VOICE)]
                    ),
                    extra_headers={"x-litellm-end-user-id": end_user_id},
                )
            interaction = cast("_InteractionResult", responses)
            rendered = interaction.output_audio
            if rendered is None or not rendered.data:
                raise ValueError("TTS interaction returned no audio")
            audio = base64.b64decode(rendered.data)
            usage = _extract_interaction_usage(usage=getattr(interaction, "usage", None))
            cost_usd = estimate_voice_cost_usd(model_name=self.model_name, usage=usage)
            telemetry = _telemetry_from_usage(usage=usage, cost_usd=cost_usd)
            logfire.debug(
                "Voice synthesis succeeded",
                model=self.model_name,
                end_user_id=end_user_id,
                text_chars=len(spoken),
                styled=bool(style),
                audio_bytes=len(audio),
                input_tokens=telemetry.input_tokens,
                output_tokens=telemetry.output_tokens,
                cost=telemetry.cost_usd,
            )
            return VoiceClip(audio=audio, outcome="ok", telemetry=telemetry)
        except TimeoutError:
            logfire.warn(
                "Voice synthesis timed out; replying without audio",
                model=self.model_name,
                end_user_id=end_user_id,
                text_chars=len(spoken),
                _exc_info=True,
            )
            return VoiceClip(outcome="timeout")
        except Exception as exc:
            # Broad: proxy/provider failures can take any shape; degrade to text reply with hint.
            logfire.warn(
                "Voice synthesis failed; replying without audio",
                model=self.model_name,
                end_user_id=end_user_id,
                text_chars=len(spoken),
                error_type=type(exc).__name__,
                _exc_info=exc,
            )
            return VoiceClip(outcome="error")


class _RenderedVideo(Protocol):
    """The attributes read off a completed omni interaction's `output_video`."""

    @property
    def uri(self) -> str | None: ...


class _RenderedAudio(Protocol):
    """The attributes read off a completed Lyria or TTS interaction's `output_audio`."""

    @property
    def data(self) -> str | None: ...

    @property
    def mime_type(self) -> str | None: ...


class _InteractionModalityTokens(Protocol):
    """Structural view of one modality token breakdown entry on an Interactions `Usage`."""

    @property
    def modality(self) -> str | None: ...

    @property
    def tokens(self) -> int | None: ...


class _InteractionUsage(Protocol):
    """Structural view of token usage on a completed Interactions result."""

    @property
    def total_input_tokens(self) -> int | None: ...

    @property
    def total_output_tokens(self) -> int | None: ...

    @property
    def total_cached_tokens(self) -> int | None: ...

    @property
    def total_thought_tokens(self) -> int | None: ...

    @property
    def total_tool_use_tokens(self) -> int | None: ...

    @property
    def input_tokens_by_modality(self) -> Sequence[_InteractionModalityTokens] | None: ...

    @property
    def output_tokens_by_modality(self) -> Sequence[_InteractionModalityTokens] | None: ...

    @property
    def tool_use_tokens_by_modality(self) -> Sequence[_InteractionModalityTokens] | None: ...


class _InteractionResult(Protocol):
    """Structural view of a non-streaming `interactions.create` result.

    `interactions.create` returns `Interaction | AsyncStream[...]` and `isinstance` against
    `AsyncIterator` does not narrow `AsyncStream`, so callers cast to this Protocol instead.
    """

    @property
    def status(self) -> str: ...

    @property
    def output_text(self) -> str | None: ...

    @property
    def output_video(self) -> _RenderedVideo | None: ...

    @property
    def output_audio(self) -> _RenderedAudio | None: ...

    @property
    def usage(self) -> _InteractionUsage | None: ...


# Gemini Interactions API hard limit on `task="edit"` source video duration.
MAX_VIDEO_EDIT_SOURCE_DURATION_SECONDS: Final[float] = 15.0


class VideoGenerator(BaseModel):
    """Native Gemini (omni) video renderer on the Interactions API, in raising and best-effort forms."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    client: SkipValidation[genai.Client] = Field(
        ...,
        description="Direct-to-Google Gemini client (the Interactions API is Gemini-only, no proxy).",
    )
    video_model: ModelSettings = Field(
        ..., description="Model settings for native Gemini (omni) video generation."
    )

    async def render(
        self,
        prompt: str,
        reference_image_sources: list[LoadedMedia],
        source_video: LoadedMedia | None = None,
    ) -> RenderedMedia:
        """Returns rendered MP4 bytes and telemetry via the native Gemini (omni) Interactions API.

        Uploads `source_video` to the Files API for `task="edit"` when present; otherwise lets
        omni infer the task from `prompt` and up to `MAX_VIDEO_REFERENCE_IMAGES` reference
        images, requesting `delivery="uri"` and downloading the resulting clip.

        Args:
            prompt (str): Video generation or editing prompt.
            reference_image_sources (list[LoadedMedia]): Reference images with MIME types.
            source_video (LoadedMedia | None): Source video clip to edit, or None.

        Raises:
            RuntimeError: The source video upload, generation, or output download failed.
        """
        text = prompt or "Generate a video from the message content."
        content: list[TextContentParam | ImageContentParam | VideoContentParam]
        # Pin task="edit" only for source video; otherwise omni infers the mode from input media.
        generation_config: GenerationConfigParam | None = None
        task_label: str
        # Set 16:9 only for pure text; omni rejects aspect_ratio on edit and may reject it on
        # image_to_video.
        response_format = VideoResponseFormatParam(type="video", delivery="uri")
        if source_video is not None:
            file_uri = await self._upload_source_video(source_video=source_video)
            content = [
                VideoContentParam(type="video", uri=file_uri),
                TextContentParam(type="text", text=text),
            ]
            generation_config = GenerationConfigParam(video_config=VideoConfigParam(task="edit"))
            task_label = "edit"
        elif reference_image_sources:
            content = [TextContentParam(type="text", text=text)]
            # Omni rejects image blocks with an empty mime_type.
            content.extend(
                ImageContentParam(
                    type="image",
                    data=base64.b64encode(loaded.data).decode(),
                    mime_type=cast("ImageContentMimeType", loaded.mime_type),
                )
                for loaded in reference_image_sources[:MAX_VIDEO_REFERENCE_IMAGES]
            )
            task_label = "infer_image"
        else:
            content = [TextContentParam(type="text", text=text)]
            task_label = "infer_text"
            response_format["aspect_ratio"] = "16:9"

        started = time.monotonic()
        async with asyncio.timeout(delay=VIDEO_RENDER_TIMEOUT_SECONDS):
            responses = cast(
                "_InteractionResult",
                await self.client.aio.interactions.create(
                    model=self.video_model.name,
                    input=content,
                    response_format=response_format,
                    generation_config=generation_config,
                ),
            )
        video = responses.output_video
        if responses.status != "completed" or video is None or video.uri is None:
            logfire.warn(
                "gen_reply video generation failed",
                model=self.video_model.name,
                status=str(responses.status),
                task=task_label,
                note=responses.output_text,
            )
            raise RuntimeError(
                f"Video generation failed: status={responses.status} "
                f"note={responses.output_text!r}"
            )
        usage = _extract_interaction_usage(usage=getattr(responses, "usage", None))
        cost_usd = estimate_video_cost_usd(model_name=self.video_model.name, usage=usage)
        telemetry = _telemetry_from_usage(usage=usage, cost_usd=cost_usd)
        logfire.debug(
            "gen_reply video job done",
            model=self.video_model.name,
            task=task_label,
            render_seconds=time.monotonic() - started,
            input_tokens=telemetry.input_tokens,
            output_tokens=telemetry.output_tokens,
            cached_tokens=telemetry.cached_tokens,
            cost=telemetry.cost_usd,
        )
        video_bytes = await self._download_output_video(uri=video.uri)
        return RenderedMedia(data=video_bytes, telemetry=telemetry)

    async def generate_result(
        self, user_prompt: str, reference_image_sources: list[LoadedMedia] | None = None
    ) -> MediaGenerationResult:
        """Returns a `MediaGenerationResult` distinguishing safety refusals from other failures.

        Args:
            user_prompt (str): Video description.
            reference_image_sources (list[LoadedMedia] | None): Optional reference images.
        """
        started = time.monotonic()
        try:
            rendered = await self.render(
                prompt=user_prompt, reference_image_sources=reference_image_sources or []
            )
        except Exception as exc:
            # Broad: inline-marker boundary degrades to no video on timeout, refusal, or error.
            safety_refusal = is_safety_refusal_error(exc=exc)
            logfire.warn(
                "Inline video generation failed; replying without video",
                model=self.video_model.name,
                error_type=type(exc).__name__,
                safety_refusal=safety_refusal,
                _exc_info=exc,
            )
            return MediaGenerationResult(outcome="safety" if safety_refusal else "error")
        logfire.info(
            "gen_reply inline video generated",
            elapsed_seconds=time.monotonic() - started,
            model=self.video_model.name,
            video_bytes=len(rendered.data),
            cost=rendered.telemetry.cost_usd,
        )
        return MediaGenerationResult(media=rendered, outcome="ok")

    async def generate_with_telemetry(
        self, user_prompt: str, reference_image_sources: list[LoadedMedia] | None = None
    ) -> RenderedMedia | None:
        """Returns rendered MP4 bytes and telemetry from `user_prompt`, or None on failure/timeout.

        Args:
            user_prompt (str): Video description.
            reference_image_sources (list[LoadedMedia] | None): Optional reference images.
        """
        result = await self.generate_result(
            user_prompt=user_prompt, reference_image_sources=reference_image_sources
        )
        return result.media

    async def generate(
        self, user_prompt: str, reference_image_sources: list[LoadedMedia] | None = None
    ) -> bytes | None:
        """Returns MP4 bytes rendered from `user_prompt`, or None on any failure or timeout.

        Args:
            user_prompt (str): Video description.
            reference_image_sources (list[LoadedMedia] | None): Optional reference images.
        """
        rendered = await self.generate_with_telemetry(
            user_prompt=user_prompt, reference_image_sources=reference_image_sources
        )
        return rendered.data if rendered is not None else None

    async def _download_output_video(self, uri: str) -> bytes:
        """Downloads a URI-delivered clip within `FILES_READY_TIMEOUT_SECONDS`, retrying while it finalizes."""
        attempt = 0
        failure: Exception | None = None
        try:
            # Covers hung reads as well as retries: google-genai sets no default transport timeout.
            async with asyncio.timeout(delay=FILES_READY_TIMEOUT_SECONDS):
                while True:
                    try:
                        return await self.client.aio.files.download(file=uri)
                    except Exception as exc:
                        failure = exc
                        attempt += 1
                        logfire.debug(
                            "gen_reply video download not ready; retrying",
                            attempt=attempt,
                            error_type=type(exc).__name__,
                            _exc_info=exc,
                        )
                        await asyncio.sleep(2.0)
        except TimeoutError:
            # Surface the last download error; re-raise TimeoutError only if no attempt failed.
            if failure is None:
                raise
            raise failure from None

    async def _upload_source_video(self, source_video: LoadedMedia) -> str:
        """Uploads `source_video` within `FILES_READY_TIMEOUT_SECONDS`, returning its URI."""
        try:
            async with asyncio.timeout(delay=FILES_READY_TIMEOUT_SECONDS):
                uploaded = await upload_until_active(
                    client=self.client,
                    source=source_video.data,
                    mime_type=source_video.mime_type,
                    display_name="source.mp4",
                )
            return uploaded.uri
        except TimeoutError as exc:
            raise RuntimeError("Source video did not become ACTIVE before the deadline") from exc


class MusicClip(BaseModel):
    """A generated music clip: the audio bytes plus the mime type used to pick a file extension."""

    audio: bytes = Field(..., description="Rendered audio bytes for the music clip.")
    mime_type: str = Field(
        ..., description="Audio mime type Lyria reported, e.g. audio/mp3, used to name the file."
    )
    telemetry: MediaRenderTelemetry = Field(
        default_factory=MediaRenderTelemetry,
        description="Optional token usage and USD cost recorded for this music render.",
    )


class MusicGenerator(BaseModel):
    """Best-effort native Lyria music renderer on the Gemini Interactions API."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    client: SkipValidation[genai.Client] = Field(
        ..., description="Direct-to-Google Gemini client for the Lyria Interactions call."
    )
    music_model: ModelSettings = Field(
        ..., description="Model settings for native Gemini (Lyria) music generation."
    )

    async def generate(self, user_prompt: str) -> MusicClip | None:
        """Returns a `MusicClip` rendered from `user_prompt`, or None on any failure or timeout.

        Args:
            user_prompt (str): Music description passed as the plain-string `input`.
        """
        started = time.monotonic()
        # Broad: keep extraction and base64 decode inside the guard so malformed audio drops to
        # None instead of escaping into the streamer's media gather.
        try:
            async with asyncio.timeout(delay=MUSIC_RENDER_TIMEOUT_SECONDS):
                responses = await self.client.aio.interactions.create(
                    model=self.music_model.name, input=user_prompt
                )
            interaction = cast("_InteractionResult", responses)
            audio = interaction.output_audio
            if audio is None or not audio.data:
                logfire.warn(
                    "Inline music generation returned no audio; replying without music",
                    model=self.music_model.name,
                )
                return None
            clip = base64.b64decode(audio.data)
            usage = _extract_interaction_usage(usage=getattr(interaction, "usage", None))
            cost_usd = estimate_music_cost_usd(model_name=self.music_model.name, usage=usage)
            telemetry = _telemetry_from_usage(usage=usage, cost_usd=cost_usd)
        except Exception as exc:
            logfire.warn(
                "Inline music generation failed; replying without music",
                model=self.music_model.name,
                error_type=type(exc).__name__,
                _exc_info=exc,
            )
            return None
        logfire.info(
            "gen_reply inline music generated",
            elapsed_seconds=time.monotonic() - started,
            model=self.music_model.name,
            music_bytes=len(clip),
            mime_type=audio.mime_type,
            cost=telemetry.cost_usd,
        )
        return MusicClip(audio=clip, mime_type=audio.mime_type or "audio/mp3", telemetry=telemetry)
