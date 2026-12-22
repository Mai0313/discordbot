"""The model tiers every runtime call dispatches on, and the shapes a triage call fills in."""

from typing import Literal, cast
from collections.abc import Sequence

from pydantic import Field, BaseModel, ConfigDict
from openai.types.responses.tool_param import ToolParam
from openai.types.shared.reasoning_effort import ReasoningEffort
from openai.types.shared_params.reasoning import Reasoning

from discordbot.typings.config import (
    ModelsConfig,
    SlowEffortGrade,
    SlowUserOverrideConfig,
    load_bot_config,
)
from discordbot.typings.emojis import LinkSourceName

# Plain alias rather than a `type` statement so `RouteClassification`'s JSON schema inlines.
AnswerToolName = Literal["web_search", "url_fetch"]
ANSWER_TOOL_NAMES: tuple[AnswerToolName, ...] = ("web_search", "url_fetch")
_SLOW_EFFORT_RANK: dict[SlowEffortGrade, int] = {"low": 0, "medium": 1, "high": 2}


def clamp_slow_effort(
    effort: SlowEffortGrade, max_effort: SlowEffortGrade | None
) -> SlowEffortGrade:
    """Caps `effort` at `max_effort` (`low < medium < high`), returning `effort` when uncapped."""
    if max_effort is None or _SLOW_EFFORT_RANK[effort] <= _SLOW_EFFORT_RANK[max_effort]:
        return effort
    return max_effort


class ModelSettings(BaseModel):
    """Model name and reasoning effort that should be used together."""

    model_config = ConfigDict(frozen=True)

    name: str = Field(
        ...,
        description="LiteLLM model string dispatched on the Responses API.",
        examples=["gemini-3.8-flash", "gemini-3.1-flash-image"],
    )
    # Default `"minimal"` is only for non-reasoning tiers (image/video/music/TTS/agent);
    # every conversational tier sets `effort` explicitly from the model's supported set.
    effort: ReasoningEffort = Field(
        default="minimal",
        description="Reasoning effort passed to the Responses API for this model.",
    )

    @property
    def reasoning(self) -> Reasoning:
        """Returns Responses API reasoning options with this model's effort and auto summary."""
        return Reasoning(effort=self.effort, summary="auto")

    @property
    def is_gemini(self) -> bool:
        """Returns whether `name` identifies a Gemini model (`"gemini"` in `name`)."""
        return "gemini" in self.name

    @property
    def is_claude(self) -> bool:
        """Returns whether `name` identifies a Claude model (`"claude"` in `name`)."""
        return "claude" in self.name

    @property
    def is_openai(self) -> bool:
        """Returns whether `name` identifies an OpenAI GPT or o-series model."""
        bare = self.name.rsplit("/", maxsplit=1)[-1]
        return bare.startswith(("gpt-", "o1", "o3", "o4")) and (
            bare.startswith("gpt-") or len(bare) == 2 or bare[2] in ("-", ".")
        )

    @property
    def available_tool_names(self) -> tuple[AnswerToolName, ...]:
        """Returns the built-in answer tool names supported by this model's provider."""
        if self.is_gemini or self.is_claude:
            return ("web_search", "url_fetch")
        return ("web_search",)

    def normalize_selected_tools(self, selected: Sequence[str]) -> tuple[AnswerToolName, ...]:
        """Returns the deduplicated subset of `selected` supported by this model in canonical order."""
        requested = set(selected)
        return tuple(tool for tool in self.available_tool_names if tool in requested)

    def tools_for(self, selected: Sequence[str]) -> list[ToolParam]:
        """Returns the built-in tool payloads for `selected` mapped to this model's provider.

        Unknown or unsupported tool names are silently ignored. Code execution is never returned
        because it conflicts with non-code attachment MIME types on Gemini and Claude.
        """
        normalized = self.normalize_selected_tools(selected=selected)
        if not normalized:
            return []
        if self.is_gemini:
            gemini_map: dict[AnswerToolName, dict[str, object]] = {
                "web_search": {"googleSearch": {}},
                "url_fetch": {"urlContext": {}},
            }
            return cast("list[ToolParam]", [gemini_map[tool] for tool in normalized])
        if self.is_claude:
            claude_map: dict[AnswerToolName, dict[str, object]] = {
                "web_search": {"type": "web_search_20260209", "name": "web_search"},
                "url_fetch": {"type": "web_fetch_20260209", "name": "web_fetch"},
            }
            return cast("list[ToolParam]", [claude_map[tool] for tool in normalized])
        if "grok" in self.name:
            return cast("list[ToolParam]", [{"type": "web_search"}, {"type": "x_search"}])
        return [{"type": "web_search"}]

    @property
    def tools(self) -> list[ToolParam]:
        """Returns all built-in search and URL-grounding tool payloads for this model's provider.

        Omits code execution, which conflicts with non-code attachment MIME types on Gemini and
        Claude.
        """
        return self.tools_for(selected=self.available_tool_names)


class SlowModelSettings(ModelSettings):
    """QA answer model settings whose `effort` is restricted to the route's three grades."""

    effort: Literal["low", "medium", "high"] = Field(
        default="low",
        description=(
            "Router-failure fallback reasoning effort for this candidate, or the active grade "
            "chosen by the router for one QA turn."
        ),
    )
    weight: float = Field(
        default=1.0,
        ge=0.0,
        allow_inf_nan=False,
        description=(
            "Relative sampling weight for this candidate; 0 disables it without removing its entry."
        ),
    )


class RuntimeModelCatalog(BaseModel):
    """Runtime model settings used by Discord bot LLM paths, backed by `[global.models]`."""

    @staticmethod
    def _models() -> ModelsConfig:
        """Returns the live `[global.models]` configuration from `config.toml`."""
        return load_bot_config().global_config.models

    @property
    def image_model(self) -> ModelSettings:
        """Returns model settings for `images.generate` and `images.edit`."""
        return ModelSettings(name=self._models().image)

    @property
    def video_model(self) -> ModelSettings:
        """Returns model settings for video generation and editing (`task="edit"`).

        Uses a bare Gemini model name for direct `interactions.create` calls.
        """
        return ModelSettings(name=self._models().video)

    @property
    def music_model(self) -> ModelSettings:
        """Returns model settings for music generation on the native Lyria Interactions API."""
        return ModelSettings(name=self._models().music)

    @property
    def tts_model(self) -> ModelSettings:
        """Returns model settings for spoken-reply synthesis on the proxied Interactions API (`effort` unused)."""
        return ModelSettings(name=self._models().tts)

    @property
    def antigravity_model(self) -> ModelSettings:
        """Returns model settings for the deep-research Antigravity agent.

        `effort` and `tools` are unused.
        """
        return ModelSettings(name=self._models().antigravity)

    @property
    def antigravity_reasoning_model(self) -> ModelSettings:
        """Returns the reasoning model settings passed as `agent_config.model` for deep research.

        Must name a model accepted by the Antigravity agent; `effort` and `tools` are unused.
        """
        return ModelSettings(name=self._models().antigravity_reasoning)

    @property
    def triage_model(self) -> ModelSettings:
        """Returns model settings for fixed-schema triage calls."""
        triage = self._models().triage
        return ModelSettings(name=triage.name, effort=triage.effort)

    @property
    def fast_model(self) -> ModelSettings:
        """Returns model settings for intermediate prose generation short of the final answer."""
        fast = self._models().fast
        return ModelSettings(name=fast.name, effort=fast.effort)

    @property
    def slow_candidates(self) -> tuple[SlowModelSettings, ...]:
        """Active configured QA candidate models with each model's fallback effort and weight.

        Excludes zero-weight entries; sampled by `weight` per QA turn. Every entry should support
        `RouteClassification.effort` (`low`, `medium`, `high`).
        """
        return tuple(
            SlowModelSettings(
                name=candidate.name, effort=candidate.effort, weight=candidate.weight
            )
            for candidate in self._models().slow.candidates
            if candidate.weight > 0
        )

    @property
    def slow_display_name(self) -> str:
        """Optional visible model label masking the real QA model name, or empty."""
        return self._models().slow.display_name

    @property
    def slow_show_effort(self) -> bool:
        """Whether QA replies append the active reasoning effort to the Discord usage footer."""
        return self._models().slow.show_effort

    def _slow_user_override(self, user_id: int | None) -> SlowUserOverrideConfig | None:
        """Returns the configured `[global.models.slow.users.<user_id>]` override, if any."""
        if user_id is None:
            return None
        return self._models().slow.users.get(user_id)

    def slow_candidates_for(self, user_id: int | None = None) -> tuple[SlowModelSettings, ...]:
        """Returns active QA candidate models for `user_id`, falling back to `slow_candidates`."""
        override = self._slow_user_override(user_id=user_id)
        if override is not None and override.candidates is not None:
            return tuple(
                SlowModelSettings(
                    name=candidate.name, effort=candidate.effort, weight=candidate.weight
                )
                for candidate in override.candidates
                if candidate.weight > 0
            )
        return self.slow_candidates

    @property
    def scheduled_tier(self) -> Literal["fast", "slow"]:
        """Returns which tier answers schedule-triggered QA turns."""
        return self._models().scheduled

    def scheduled_candidates_for(
        self, user_id: int | None = None
    ) -> tuple[SlowModelSettings, ...]:
        """Returns QA candidate models for a schedule-triggered turn owned by `user_id`."""
        if self.scheduled_tier == "slow":
            return self.slow_candidates_for(user_id=user_id)
        # Drops the tier's own effort, which may be a grade the QA route never picks.
        return (SlowModelSettings(name=self.fast_model.name),)

    def slow_display_name_for(self, user_id: int | None = None) -> str:
        """Returns the visible QA model label for `user_id`, falling back to `slow_display_name`.

        An explicit `display_name = ""` on the user override returns `""` (unmasking the global
        label), while `None` inherits `slow_display_name`.
        """
        override = self._slow_user_override(user_id=user_id)
        if override is not None and override.display_name is not None:
            return override.display_name
        return self.slow_display_name

    def slow_show_effort_for(self, user_id: int | None = None) -> bool:
        """Returns whether QA replies append reasoning effort to the footer for `user_id`."""
        override = self._slow_user_override(user_id=user_id)
        if override is not None and override.show_effort is not None:
            return override.show_effort
        return self.slow_show_effort

    def slow_max_effort_for(self, user_id: int | None = None) -> SlowEffortGrade | None:
        """Returns the optional QA reasoning-effort ceiling for `user_id`, or None when uncapped."""
        override = self._slow_user_override(user_id=user_id)
        return override.max_effort if override is not None else None

    @property
    def slow_model(self) -> SlowModelSettings:
        """Returns the primary slow model (first active configured QA candidate).

        Callers also inspect `name` to determine provider and supported input modalities.
        """
        return self.slow_candidates[0]

    @property
    def memory_model(self) -> ModelSettings:
        """Returns model settings for background long-term memory evaluation and consolidation."""
        # Keep effort="medium": high exhausts compaction output tokens; low trips deletion guard.
        memory = self._models().memory
        return ModelSettings(name=memory.name, effort=memory.effort)


class RouteClassification(BaseModel):
    """Structured reply-mode classification returned by the route model."""

    decision: Literal["IMAGE", "VIDEO", "QA"] = Field(
        ..., description="Reply mode selected for the incoming Discord message."
    )
    watch_video: bool = Field(
        default=False,
        description=(
            "Set true only when the message links a YouTube video AND the user wants its "
            "content analyzed, summarized, or asked about; false when the link is incidental. "
            "Consumed only on the QA route to decide whether to watch the video."
        ),
    )
    link_context_sources: list[LinkSourceName] = Field(
        default_factory=list,
        description=(
            "Registered linked-post sources whose actual content the user wants analyzed, "
            "summarized, or discussed. Empty when every matching link is incidental. Consumed "
            "only on the QA route to decide which source builders may start."
        ),
    )
    # Overrides `slow_model.effort` on QA; every literal must be supported by `slow_model`,
    # by `fast_model` while it answers scheduled turns, and by their proxy fallback chains.
    effort: Literal["low", "medium", "high"] = Field(
        default="medium",
        description=(
            "Reasoning effort the answer model should spend. medium is the ordinary grade and "
            "the answer whenever you are unsure. Use low only for a message that asks for "
            "nothing, looks nothing up and works nothing out — banter and greetings, even when "
            "phrased as a question — and that is fully answerable from what you were shown. "
            "Use high only for work that needs real reasoning: writing or debugging code, "
            "maths, or a multi-step analysis, comparison or plan, including a follow-up that "
            "asks to fix or extend code or a calculation you were shown."
        ),
    )
    select_tools: list[AnswerToolName] = Field(
        default_factory=list,
        description=(
            "Built-in answer tools to attach on the QA route. Include `web_search` when answering "
            "may need live/recent facts, verifying or identifying a named person, handle, "
            "nickname, meme, slang term, show, product, or event, fact-checking a claim, or a "
            "short ambiguous follow-up pointing at unseen context; include `url_fetch` only when "
            "a non-social webpage URL needs to be read directly. Empty when no external lookup is "
            "needed; consumed only on the QA route."
        ),
    )


# The route's schema on a turn that offers optional recall candidates. No docstring on purpose:
# under `text_format=` a class docstring is sent as the schema's description, and this shape was
# measured without one.
class RecallRouteClassification(RouteClassification):
    recall_user_ids: list[str] = Field(
        default_factory=list,
        description=(
            "Ids from the additional-members block whose long-term memory the latest message "
            "obliquely refers to. Empty is the normal case."
        ),
    )
