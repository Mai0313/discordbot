"""Runtime LLM configuration: proxy/provider credentials from env and switches from TOML."""

from pydantic import Field, BaseModel, AliasChoices, field_validator, model_validator
from pydantic_settings import BaseSettings

from discordbot.typings.config import (
    DEFAULT_COOLDOWN_NOTICE,
    DEFAULT_COOLDOWN_SECONDS,
    DEFAULT_BANNED_USER_NOTICE,
    DEFAULT_TEMP_BANNED_USER_NOTICE,
    DEFAULT_COOLDOWN_AUTO_BAN_STRIKES,
    DEFAULT_COOLDOWN_ESCALATION_SECONDS,
    DEFAULT_COOLDOWN_AUTO_BAN_WINDOW_HOURS,
    DEFAULT_COOLDOWN_ESCALATION_WINDOW_HOURS,
    load_bot_config,
    validate_positive_int,
    validate_non_negative_int,
    validate_positive_int_list,
)


class LLMCredentials(BaseSettings):
    """LLM API credentials and endpoint URLs loaded from environment variables."""

    # Credentials default to empty for credential-less tests; missing `OPENAI_API_KEY` fails on
    # first client construction, while missing `GEMINI_API_KEY` disables or falls back off
    # direct-to-Google paths.
    base_url: str = Field(
        default="",
        description="The base url for the OpenAI API or a compatible endpoint.",
        examples=["https://api.openai.com/v1"],
        validation_alias=AliasChoices("OPENAI_BASE_URL"),
    )
    api_key: str = Field(
        default="",
        description="The api key from openai for calling models.",
        examples=["sk-proj-..."],
        validation_alias=AliasChoices("OPENAI_API_KEY"),
    )
    gemini_api_key: str = Field(
        default="",
        description=(
            "The Google AI Studio key for every direct-to-Google path, Gemini Files API "
            "uploads among them. One key serves the whole deployment: a file is readable "
            "only by the project that uploaded it, so the key that uploads has to be the "
            "key that answers."
        ),
        examples=["AIza..."],
        validation_alias=AliasChoices("GEMINI_API_KEY"),
    )
    anthropic_api_key: str = Field(
        default="",
        description=(
            "Anthropic API key for direct Anthropic Files API uploads on Claude answer models. "
            "Must belong to the same Anthropic workspace as the proxy's Claude deployments so "
            "uploaded file IDs are readable at answer time."
        ),
        examples=["sk-ant-..."],
        validation_alias=AliasChoices("ANTHROPIC_API_KEY"),
    )
    xai_api_key: str = Field(
        default="",
        description=(
            "Reserved xAI API key for the scaffolded direct xAI Files API uploader (not enabled "
            "at runtime)."
        ),
        examples=["xai-..."],
        validation_alias=AliasChoices("XAI_API_KEY"),
    )


class LLMConfig(BaseModel):
    """Runtime LLM settings combining env credentials with `[global.reply]` TOML switches."""

    base_url: str = Field(
        default="",
        description="The base url for the OpenAI API or a compatible endpoint.",
        examples=["https://api.openai.com/v1"],
    )
    api_key: str = Field(
        default="",
        description="The api key from openai for calling models.",
        examples=["sk-proj-..."],
    )
    gemini_api_key: str = Field(
        default="",
        description="The Google AI Studio key for every direct-to-Google path.",
        examples=["AIza..."],
    )
    anthropic_api_key: str = Field(
        default="",
        description="Anthropic API key for direct Anthropic Files API uploads on Claude answer models.",
        examples=["sk-ant-..."],
    )
    xai_api_key: str = Field(
        default="",
        description="Reserved xAI API key for the scaffolded direct Files API uploader.",
        examples=["xai-..."],
    )
    feedback_enabled: bool = Field(
        default=True,
        description=(
            "Whether finalized replies attach persistent thumbs-up/thumbs-down feedback buttons "
            "(plus a `🔄` regenerate button on normal gateway QA replies) and persist turn "
            "snapshots in `reply.db`; when false replies omit the buttons, skip turn snapshots, "
            "and refuse `🔄` regeneration clicks."
        ),
    )
    feedback_context_enabled: bool = Field(
        default=True,
        description=(
            "Whether per-participant feedback history from `reply.db` is injected into `Current "
            "Turn Context`; when false the feedback context section is omitted."
        ),
    )
    cooldown_enabled: bool = Field(
        default=True,
        description=(
            "Whether QA replies offer the `<cooldown>` marker and AI entry points enforce active "
            "temporary cooldowns; when false `<cooldown>` tags are still stripped silently without "
            "persisting or enforcing cooldowns."
        ),
    )
    schedules_enabled: bool = Field(
        default=True,
        description=(
            "Whether inline scheduled tasks (`<set-schedule>`, `<stop-schedule>`, "
            "`<remove-schedule>`) are offered in QA replies and executed by the background "
            "scheduler; when false schedule tag instructions, turn-context schedule summaries, "
            "marker writes, and background task dispatch are all skipped while schedule tags "
            "remain stripped silently."
        ),
    )
    cooldown_seconds: int = Field(
        default=DEFAULT_COOLDOWN_SECONDS,
        ge=1,
        description=(
            "Duration in seconds of a button-spam cooldown, and of a model-triggered temporary AI "
            "cooldown when escalation is disabled."
        ),
        examples=[600],
    )
    cooldown_escalation_window_hours: int = Field(
        default=DEFAULT_COOLDOWN_ESCALATION_WINDOW_HOURS,
        ge=0,
        description=(
            "Rolling window in hours over which prior model-triggered AI cooldowns count toward "
            "escalation; `0` disables escalation."
        ),
        examples=[720],
    )
    cooldown_escalation_seconds: list[int] = Field(
        default_factory=lambda: list(DEFAULT_COOLDOWN_ESCALATION_SECONDS),
        description=(
            "Model-triggered AI cooldown durations in seconds by strike within the window (index "
            "0 is the first strike, the last entry caps every later one); empty disables "
            "escalation."
        ),
        examples=[[600, 86400]],
    )
    cooldown_auto_ban_window_hours: int = Field(
        default=DEFAULT_COOLDOWN_AUTO_BAN_WINDOW_HOURS,
        ge=0,
        description=(
            "Rolling window in hours over which prior model-triggered AI cooldowns count toward an "
            "automatic permanent ban; `0` disables auto-ban."
        ),
        examples=[720],
    )
    cooldown_auto_ban_strikes: int = Field(
        default=DEFAULT_COOLDOWN_AUTO_BAN_STRIKES,
        ge=0,
        description=(
            "Model-triggered AI cooldown strike within the auto-ban window that becomes a permanent "
            "ban instead; `0` disables auto-ban."
        ),
        examples=[3],
    )
    cooldown_notice: str = Field(
        default=DEFAULT_COOLDOWN_NOTICE,
        description=(
            "Notice sent to users under an active temporary AI cooldown (`{reason}` and "
            "`{remaining}` are substituted at send time)."
        ),
    )
    file_api_enabled: bool = Field(
        default=True,
        description=(
            "Whether media may reach the answer model as a provider Files API reference; when "
            "false attachments and linked-post images inline as base64 instead, while "
            "linked-post video clips are skipped. Provider-agnostic on purpose: the switch "
            "answers the same question for every uploader."
        ),
    )
    banned_user_notice: str = Field(
        default=DEFAULT_BANNED_USER_NOTICE,
        description=(
            "Notice sent to permanently banned users when AI entry points or feedback buttons "
            "refuse them."
        ),
    )
    temp_banned_user_notice: str = Field(
        default=DEFAULT_TEMP_BANNED_USER_NOTICE,
        description=(
            "Notice sent to temporarily banned users when AI entry points or feedback buttons "
            "refuse them."
        ),
    )

    @field_validator("cooldown_seconds", mode="before")
    @classmethod
    def _validate_cooldown_seconds(cls, value: object) -> int:
        """Rejects booleans and non-positive integers for `cooldown_seconds`."""
        return validate_positive_int(value=value)

    @field_validator(
        "cooldown_escalation_window_hours",
        "cooldown_auto_ban_window_hours",
        "cooldown_auto_ban_strikes",
        mode="before",
    )
    @classmethod
    def _validate_non_negative_cooldown_counts(cls, value: object) -> int:
        """Rejects booleans and negative integers for escalation and auto-ban counts."""
        return validate_non_negative_int(value=value)

    @field_validator("cooldown_escalation_seconds", mode="before")
    @classmethod
    def _validate_cooldown_escalation_seconds(cls, value: object) -> list[int]:
        """Rejects booleans and non-positive integers in `cooldown_escalation_seconds`."""
        return validate_positive_int_list(value=value)

    @field_validator("banned_user_notice", "temp_banned_user_notice", "cooldown_notice")
    @classmethod
    def _validate_non_blank_notice(cls, value: str) -> str:
        """Strips surrounding whitespace and rejects blank notices."""
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("must not be blank")
        return cleaned

    @model_validator(mode="before")
    @classmethod
    def _populate_from_runtime_sources(cls, data: object) -> object:
        """Fills omitted fields from `LLMCredentials` and `[global.reply]` in `config.toml`."""
        if not isinstance(data, dict):
            return data
        credentials = LLMCredentials()
        reply = load_bot_config().global_config.reply
        defaults: dict[str, object] = {
            "base_url": credentials.base_url,
            "api_key": credentials.api_key,
            "gemini_api_key": credentials.gemini_api_key,
            "anthropic_api_key": credentials.anthropic_api_key,
            "xai_api_key": credentials.xai_api_key,
            "feedback_enabled": reply.feedback_enabled,
            "feedback_context_enabled": reply.feedback_context_enabled,
            "cooldown_enabled": reply.cooldown_enabled,
            "schedules_enabled": reply.schedules_enabled,
            "cooldown_seconds": reply.cooldown_seconds,
            "cooldown_escalation_window_hours": reply.cooldown_escalation_window_hours,
            "cooldown_escalation_seconds": reply.cooldown_escalation_seconds,
            "cooldown_auto_ban_window_hours": reply.cooldown_auto_ban_window_hours,
            "cooldown_auto_ban_strikes": reply.cooldown_auto_ban_strikes,
            "cooldown_notice": reply.cooldown_notice,
            "file_api_enabled": reply.file_api_enabled,
            "banned_user_notice": reply.banned_user_notice,
            "temp_banned_user_notice": reply.temp_banned_user_notice,
        }
        return {**defaults, **data}

    @property
    def gemini_key_configured(self) -> bool:
        """Returns whether a non-blank direct Gemini API key is configured."""
        return bool(self.gemini_api_key.strip())

    @property
    def anthropic_key_configured(self) -> bool:
        """Returns whether a non-blank direct Anthropic API key is configured."""
        return bool(self.anthropic_api_key.strip())
