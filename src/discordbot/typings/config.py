"""Environment-backed core credentials and TOML-backed bot configuration."""

import os
import math
import stat
from typing import Any, Final, Literal
from pathlib import Path
import tomllib
from datetime import date

import logfire
from pydantic import (
    Field,
    HttpUrl,
    BaseModel,
    ConfigDict,
    AliasChoices,
    ValidationError,
    field_validator,
)
from pydantic_settings import BaseSettings

from discordbot.typings.media import LoadedMedia

AutoExpandPlatform = Literal[
    "twitter", "threads", "facebook", "instagram", "douyin", "xiaohongshu", "tiktok"
]
QuotaWindowMode = Literal["anchored", "rolling"]
ReasoningEffortGrade = Literal["none", "minimal", "low", "medium", "high", "xhigh", "max"]
SlowEffortGrade = Literal["low", "medium", "high"]
LocalConfigSignature = tuple[str | None, bool, int, int]
PersonaReferenceSignature = tuple[str, int, int]

DEFAULT_CONFIG_PATH: Final[Path] = Path(__file__).resolve().parents[1] / "config.toml"
LOCAL_CONFIG_PATH: Path = Path("./data/config.toml")
DEFAULT_BANNED_USER_NOTICE: Final[str] = (
    "好了啦下去 你已經被永久禁止使用機器人功能\n\n-# 原因: {reason}"
)
DEFAULT_TEMP_BANNED_USER_NOTICE: Final[str] = (
    "好了啦下去 你已被暫時禁止使用機器人功能\n\n-# 原因: {reason}\n-# 還剩 {remaining}"
)
DEFAULT_COOLDOWN_NOTICE: Final[str] = (
    "下去冷靜冷靜 冷靜時間還沒到\n\n-# 原因: {reason}\n-# 還剩 {remaining}"
)
DEFAULT_QUOTA_NOTICE: Final[str] = (
    "你這輪的 AI 額度用完了 休息一下再來\n\n-# 距離重置還剩 {remaining}"
)

_cached_bot_config: "BotConfig | None" = None
_cached_bot_config_signature: LocalConfigSignature | None = None
_cached_persona_reference: LoadedMedia | None = None
_cached_persona_reference_signature: PersonaReferenceSignature | None = None


class DiscordConfig(BaseSettings):
    """Discord gateway credentials loaded from environment variables."""

    discord_bot_token: str = Field(
        ...,
        description="The token from Discord the bot authenticates its gateway session with.",
        examples=["MTEz-..."],
        validation_alias=AliasChoices("DISCORD_BOT_TOKEN"),
    )


class LoggingConfig(BaseModel):
    """Console and log-file settings loaded from `[global.logging]`."""

    model_config = ConfigDict(extra="forbid")

    level: Literal["trace", "debug", "info", "notice", "warn", "warning", "error", "fatal"] = (
        Field(
            default="debug",
            description=(
                "Lowest severity written to the console and to ./data/logs. Defaults to debug so the "
                "log file keeps the full trace; raise it to info on a deployment that only wants "
                "outcomes."
            ),
            examples=["debug", "info"],
        )
    )
    retention_days: int = Field(
        default=14,
        ge=0,
        strict=True,
        description=(
            "Number of days to keep `./data/logs/*.log` files before pruning expired files on "
            "startup; 0 disables automatic pruning."
        ),
        examples=[14, 0],
    )


class UsageLogConfig(BaseModel):
    """Feature-usage recording settings loaded from `[global.usage]` (`data/database/reply.db`)."""

    model_config = ConfigDict(extra="forbid")

    enabled: bool = Field(
        default=True,
        description=(
            "Whether feature usage is recorded to `data/database/reply.db` (`feature_usage`); "
            "when false no rows are written."
        ),
        examples=[True],
    )


class AttachmentArchiveConfig(BaseModel):
    """Local content-addressed archiving settings loaded from `[global.attachment_archive]`."""

    model_config = ConfigDict(extra="forbid")

    enabled: bool = Field(
        default=True,
        description=(
            "Whether AI-seen Discord image and video attachments are archived locally and indexed "
            "in `reply.db`."
        ),
        examples=[True],
    )
    directory: str = Field(
        default="./data/attachments",
        description="Root directory where content-addressed attachment blobs are stored.",
        examples=["./data/attachments"],
    )
    archive_images: bool = Field(
        default=True,
        description="Whether AI-seen Discord image attachments are archived when archiving is enabled.",
        examples=[True],
    )
    archive_videos: bool = Field(
        default=True,
        description="Whether AI-seen Discord video attachments are archived when archiving is enabled.",
        examples=[True],
    )

    @field_validator("directory")
    @classmethod
    def _validate_directory(cls, value: str) -> str:
        """Strips surrounding whitespace and rejects blank archive directory paths."""
        return _require_non_blank(value=value)


class MemoryConfig(BaseModel):
    """Deployment settings for long-term memory storage loaded from `[global.memory]`."""

    model_config = ConfigDict(extra="forbid")

    git_enabled: bool = Field(
        default=True,
        description=(
            "Whether memory changes are committed to the store's git repository. Best-effort "
            "either way: the bot never creates that repository, and a missing one disables "
            "this silently."
        ),
    )


class MediaHostingConfig(BaseModel):
    """Configuration for the external static media host loaded from `[global.media_hosting]`."""

    model_config = ConfigDict(extra="forbid")

    enabled: bool = Field(
        default=True,
        description=(
            "Kill-switch for hosting oversized media externally and linking it; when false the "
            "URL fallback is inert and every oversize item takes the call site's host-free path."
        ),
    )
    base_url: str = Field(
        default="",
        description="Public base URL the external static host serves from.",
        examples=["https://media.mai0313.com"],
    )
    serve_dir: str = Field(
        default="",
        description=(
            "In-container directory (bind-mounted from the host) hosted files are written into; "
            "nginx serves those same files from the host path."
        ),
        examples=["/mnt/share/media"],
    )
    max_bytes: int = Field(
        default=8 * 1024**3,
        description="Soft cap on total hosted bytes; oldest files are evicted past it (<=0 disables).",
    )
    retention_hours: float = Field(
        default=168.0,
        description="Hosted files older than this many hours are reaped, cap or not (<=0 disables).",
    )

    @property
    def available(self) -> bool:
        """Returns whether hosting can run: enabled and both base URL and serve dir are set."""
        return self.enabled and bool(self.base_url.strip()) and bool(self.serve_dir.strip())

    @property
    def cleanup_enabled(self) -> bool:
        """Returns whether the cleanup loop should run: hosting available and at least one cap is set."""
        return self.available and (self.max_bytes > 0 or self.retention_hours > 0)


class EconomyConfig(BaseModel):
    """Economy feature settings loaded from `[global.economy]`."""

    model_config = ConfigDict(extra="forbid")

    allow_central_bank_self_approval: bool = Field(
        default=False,
        description="Allow central-bank borrowers to approve their own loan requests for local testing.",
        examples=[False],
    )


class RecapConfig(BaseModel):
    """Year-in-review button settings loaded from `[global.recap]`."""

    model_config = ConfigDict(extra="forbid")

    label: str = Field(
        default="2026 回顧",
        min_length=1,
        max_length=80,
        description="Text on the server link button; Discord caps a button label at 80 characters.",
    )
    until: date = Field(
        default=date(2027, 6, 30),
        description="Last day in Asia/Taipei on which new replies carry the buttons.",
    )
    links: dict[int, HttpUrl] = Field(
        default_factory=dict,
        description="Page URL per Discord server ID; a server without an entry shows no button.",
        examples=[{123456789012345678: "https://recap.example.com/token.html"}],
    )
    user_links: dict[int, HttpUrl] = Field(
        default_factory=dict,
        description=(
            "Personal page URL per Discord user ID. A page can quote direct messages, so its URL "
            "goes only in a message that user alone can see."
        ),
        examples=[{123456789012345678: "https://recap.example.com/token.html"}],
    )

    def url_for(self, guild_id: int | None, today: date) -> str | None:
        """Returns the page URL a reply in this server links to on this day, if any."""
        if guild_id is None or today > self.until:
            return None
        url = self.links.get(guild_id)
        return None if url is None else str(url)

    def personal_url_for(self, user_id: int) -> str | None:
        """Returns this user's own page URL, if any, whatever the day: buttons outlive `until`."""
        url = self.user_links.get(user_id)
        return None if url is None else str(url)


class BotAppearanceConfig(BaseModel):
    """Bot-wide presence settings loaded from `[global.bot]`."""

    model_config = ConfigDict(extra="forbid")

    activity: str = Field(
        default="Discord",
        description="Playing-activity label shown in the bot's Discord presence.",
        examples=["Discord"],
    )


class PersonaConfig(BaseModel):
    """Bot visual-persona reference asset settings loaded from `[global.persona]`."""

    model_config = ConfigDict(extra="forbid")

    reference_image: str = Field(
        default="",
        description=(
            "Optional path to a local character reference image appended when generating media "
            "depicting the bot itself; blank disables reference-image injection."
        ),
        examples=["", "./data/assets/pocat_turnaround.jpg"],
    )

    @field_validator("reference_image")
    @classmethod
    def _validate_reference_image(cls, value: str) -> str:
        """Strips surrounding whitespace and rejects multiline paths."""
        if "\n" in value or "\r" in value:
            raise ValueError("reference_image must be a single line")
        return value.strip()


class EmojiConfig(BaseModel):
    """Discord reaction and status emojis loaded from `[global.emojis]`."""

    model_config = ConfigDict(extra="forbid")

    facebook: str = Field(
        default="📘",
        description="Reaction emoji marking a Facebook link.",
        examples=["📘", "<:facebook:1234567890123456789>"],
    )
    instagram: str = Field(
        default="📷",
        description="Reaction emoji marking an Instagram link.",
        examples=["📷", "<:instagram:1234567890123456789>"],
    )
    threads: str = Field(
        default="🧵",
        description="Reaction emoji marking a Threads link.",
        examples=["🧵", "<:threads:1234567890123456789>"],
    )
    twitter: str = Field(
        default="🐦",
        description="Reaction emoji marking a Twitter/X link.",
        examples=["🐦", "<:twitter:1234567890123456789>"],
    )
    douyin: str = Field(
        default="🎵",
        description="Reaction emoji marking a Douyin link.",
        examples=["🎵", "<:douyin:1234567890123456789>"],
    )
    bilibili: str = Field(
        default="📺",
        description="Reaction emoji marking a Bilibili link.",
        examples=["📺", "<:bilibili:1234567890123456789>"],
    )
    xiaohongshu: str = Field(
        default="📕",
        description="Reaction emoji marking a Xiaohongshu link.",
        examples=["📕", "<:xiaohongshu:1234567890123456789>"],
    )
    tiktok: str = Field(
        default="🎶",
        description="Reaction emoji marking a TikTok link.",
        examples=["🎶", "<:tiktok:1234567890123456789>"],
    )
    image: str = Field(
        default="🖼️",
        description="Reaction emoji shown when generating an image.",
        examples=["🖼️", "<:image:1234567890123456789>"],
    )
    video: str = Field(
        default="🎬",
        description="Reaction emoji shown when generating a video.",
        examples=["🎬", "<:video:1234567890123456789>"],
    )
    answer: str = Field(
        default="💬",
        description="Reaction and thinking-preview emoji shown while streaming an answer.",
        examples=["💬", "<:message:1234567890123456789>"],
    )
    voice: str = Field(
        default="🗣️",
        description="Reaction emoji shown when generating an inline voice clip.",
        examples=["🗣️", "<:voice:1234567890123456789>"],
    )
    youtube: str = Field(
        default="▶️",
        description="Reaction emoji shown when watching a linked YouTube video.",
        examples=["▶️", "<:youtube:1234567890123456789>"],
    )
    research: str = Field(
        default="🔬",
        description="Reaction emoji placed on the anchor message of a deep-research thread.",
        examples=["🔬", "<:dino:1234567890123456789>"],
    )


def _require_non_blank(value: str) -> str:
    """Strips `value` and rejects empty or whitespace-only strings."""
    cleaned = value.strip()
    if not cleaned:
        raise ValueError("must not be blank")
    return cleaned


def validate_positive_int(value: object) -> int:
    """Rejects booleans, floats, strings, and non-positive integers."""
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError("must be a positive integer")
    return value


def validate_non_negative_int(value: object) -> int:
    """Rejects booleans, floats, strings, and negative integers."""
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError("must be a non-negative integer")
    return value


def validate_positive_int_list(value: object) -> list[int]:
    """Rejects non-lists and any item that is not a positive integer (booleans included)."""
    if not isinstance(value, list | tuple):
        raise ValueError("must be a list of positive integers")
    return [validate_positive_int(value=item) for item in value]


def _validate_positive_float(value: object) -> float:
    """Rejects booleans, non-numbers, non-finite floats, and values <= 0."""
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise ValueError("must be a positive number")
    parsed = float(value)
    if not math.isfinite(parsed) or parsed <= 0.0:
        raise ValueError("must be a positive finite number")
    return parsed


def _validate_unit_ratio(value: object) -> float:
    """Rejects booleans, non-numbers, non-finite floats, and values outside [0.0, 1.0]."""
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise ValueError("must be a number between 0.0 and 1.0")
    parsed = float(value)
    if not math.isfinite(parsed) or not (0.0 <= parsed <= 1.0):
        raise ValueError("must be a finite number between 0.0 and 1.0")
    return parsed


def _validate_positive_user_id_key(raw_key: object, field_name: str) -> int:
    """Parses a positive Discord user ID from an `int` or canonical ASCII digit string."""
    if isinstance(raw_key, bool):
        raise ValueError(f"{field_name} keys must be positive Discord user IDs")
    if isinstance(raw_key, int):
        if raw_key < 1:
            raise ValueError(f"{field_name} keys must be positive Discord user IDs")
        return raw_key
    if isinstance(raw_key, str) and raw_key.isascii() and raw_key.isdigit():
        parsed = int(raw_key)
        if parsed >= 1 and str(parsed) == raw_key:
            return parsed
    raise ValueError(f"{field_name} keys must be positive Discord user IDs")


def _validate_user_id_dict(value: object, field_name: str) -> object:
    """Parses TOML string keys to positive Discord user IDs and rejects invalid or duplicate keys."""
    if not isinstance(value, dict):
        return value
    parsed: dict[int, object] = {}
    for raw_key, entry in value.items():
        user_id = _validate_positive_user_id_key(raw_key=raw_key, field_name=field_name)
        if user_id in parsed:
            raise ValueError(f"duplicate {field_name} entry for user ID {user_id}")
        parsed[user_id] = entry
    return parsed


class CooldownConfig(BaseModel):
    """AI cooldown, strike ladder, and automatic bot-ban settings loaded from `[global.reply.cooldown]`."""

    model_config = ConfigDict(extra="forbid")

    enabled: bool = Field(
        default=True,
        description=(
            "Whether the QA prompt offers the `<cooldown>` marker and AI entry points enforce "
            "active AI cooldowns; when false `<cooldown>` tags are still stripped silently without "
            "persisting or enforcing cooldowns."
        ),
    )
    button_spam_seconds: int = Field(
        default=600,
        ge=1,
        description=(
            "Fixed duration in seconds of a cooldown triggered by spamming feedback or regenerate "
            "buttons; it never counts toward the AI strike ladder."
        ),
        examples=[600],
    )
    window_hours: int = Field(
        default=720,
        ge=0,
        description=(
            "Rolling window in hours over which prior model-triggered AI cooldowns count as "
            "strikes; `0` stops counting, so every AI cooldown takes the first ladder step and "
            "none becomes an automatic ban."
        ),
        examples=[720],
    )
    durations_seconds: list[int] = Field(
        default_factory=lambda: [600, 86400],
        min_length=1,
        description=(
            "Non-empty ladder of model-triggered AI cooldown durations in seconds, one per strike "
            "within the window (the first entry is the first strike)."
        ),
        examples=[[600, 86400]],
    )
    auto_ban_after_ladder: bool = Field(
        default=True,
        description=(
            "Whether the strike past the last ladder step becomes a permanent bot ban "
            '(`kind="ban"`, `source="ai"`); when false every later strike repeats the last step.'
        ),
    )
    notice: str = Field(
        default=DEFAULT_COOLDOWN_NOTICE,
        description=(
            "Notice sent to users under an active AI cooldown (`{reason}` and `{remaining}` are "
            "substituted when present; outer whitespace is stripped)."
        ),
    )

    @field_validator("button_spam_seconds", mode="before")
    @classmethod
    def _validate_button_spam_seconds(cls, value: object) -> int:
        """Rejects booleans and non-positive integers for `button_spam_seconds`."""
        return validate_positive_int(value=value)

    @field_validator("window_hours", mode="before")
    @classmethod
    def _validate_window_hours(cls, value: object) -> int:
        """Rejects booleans and negative integers for `window_hours`."""
        return validate_non_negative_int(value=value)

    @field_validator("durations_seconds", mode="before")
    @classmethod
    def _validate_durations_seconds(cls, value: object) -> list[int]:
        """Rejects booleans and non-positive integers in `durations_seconds`."""
        return validate_positive_int_list(value=value)

    @field_validator("notice")
    @classmethod
    def _validate_notice(cls, value: str) -> str:
        """Strips surrounding whitespace/newlines and rejects a blank notice."""
        return _require_non_blank(value=value)


class ResolvedQuotaPolicy(BaseModel):
    """Effective per-user AI spend quota policy after merging user overrides over global defaults."""

    model_config = ConfigDict(extra="forbid")

    enabled: bool = Field(..., description="Whether quota enforcement applies to this user.")
    window_hours: float = Field(..., description="Quota window length in hours.")
    window_mode: QuotaWindowMode = Field(
        ..., description="Quota window mode (`anchored` or `rolling`)."
    )
    max_cost_usd: float = Field(..., description="Maximum AI spend in USD allowed per window.")
    warning_threshold: float = Field(
        ...,
        description="Fraction of `max_cost_usd` in `[0.0, 1.0]` that triggers the near-limit footer (`0.0` disables it).",
    )
    usage_footer_note: str = Field(
        ..., description="Optional short footer note shown in `/usage` (empty disables it)."
    )
    notice: str = Field(..., description="Notice template rendered when this user exceeds quota.")


class QuotaUserOverrideConfig(BaseModel):
    """Per-user AI spend quota override loaded from `[global.reply.quota.users.<user_id>]`."""

    model_config = ConfigDict(extra="forbid")

    enabled: bool | None = Field(
        default=None,
        strict=True,
        description="Optional per-user override for whether AI spend quota is enforced.",
    )
    window_hours: float | None = Field(
        default=None,
        gt=0.0,
        allow_inf_nan=False,
        description="Optional per-user quota window length in hours (> 0).",
    )
    window_mode: QuotaWindowMode | None = Field(
        default=None, description="Optional per-user quota window mode (`anchored` or `rolling`)."
    )
    max_cost_usd: float | None = Field(
        default=None,
        gt=0.0,
        allow_inf_nan=False,
        description="Optional per-user maximum AI spend in USD per window (> 0).",
    )
    warning_threshold: float | None = Field(
        default=None,
        ge=0.0,
        le=1.0,
        allow_inf_nan=False,
        description="Optional per-user warning threshold fraction in `[0.0, 1.0]` (`0.0` disables the footer).",
    )
    usage_footer_note: str | None = Field(
        default=None,
        description=(
            "Optional per-user short footer note for `/usage`; None inherits the global value, "
            "and empty string explicitly clears it."
        ),
    )
    notice: str | None = Field(
        default=None,
        description="Optional per-user quota-exceeded notice template (outer whitespace is stripped).",
    )

    @field_validator("window_hours", "max_cost_usd", mode="before")
    @classmethod
    def _validate_optional_positive_float(cls, value: object) -> float | None:
        """Rejects booleans, non-finite numbers, and non-positive values when set."""
        if value is None:
            return None
        return _validate_positive_float(value=value)

    @field_validator("warning_threshold", mode="before")
    @classmethod
    def _validate_optional_warning_threshold(cls, value: object) -> float | None:
        """Rejects booleans, non-finite numbers, and values outside `[0.0, 1.0]` when set."""
        if value is None:
            return None
        return _validate_unit_ratio(value=value)

    @field_validator("usage_footer_note")
    @classmethod
    def _validate_optional_usage_footer_note(cls, value: str | None) -> str | None:
        """Strips surrounding whitespace and enforces single-line footer notes when set."""
        if value is None:
            return None
        if "\n" in value or "\r" in value:
            raise ValueError("usage_footer_note must be a single line")
        return value.strip()

    @field_validator("notice")
    @classmethod
    def _validate_optional_notice(cls, value: str | None) -> str | None:
        """Strips surrounding whitespace and rejects blank notices when set."""
        if value is None:
            return None
        return _require_non_blank(value=value)


class QuotaConfig(BaseModel):
    """Per-user AI spend quota settings loaded from `[global.reply.quota]`."""

    model_config = ConfigDict(extra="forbid")

    enabled: bool = Field(
        default=False,
        strict=True,
        description=(
            "Whether per-user AI spend quota is enforced by default; individual users can opt in "
            "or out via `[global.reply.quota.users.<user_id>].enabled`."
        ),
    )
    window_hours: float = Field(
        default=20.0,
        gt=0.0,
        allow_inf_nan=False,
        description="Default quota window length in hours (> 0).",
        examples=[20.0],
    )
    window_mode: QuotaWindowMode = Field(
        default="anchored",
        description=(
            "Default quota window mode: `anchored` starts on a user's first AI turn after "
            "inactivity/expiry, while `rolling` sums spend over the trailing `window_hours`."
        ),
        examples=["anchored", "rolling"],
    )
    max_cost_usd: float = Field(
        default=10.0,
        gt=0.0,
        allow_inf_nan=False,
        description="Default maximum AI spend in USD allowed per window (> 0).",
        examples=[10.0],
    )
    warning_threshold: float = Field(
        default=0.8,
        ge=0.0,
        le=1.0,
        allow_inf_nan=False,
        description=(
            "Fraction of `max_cost_usd` in `[0.0, 1.0]` at which QA replies append a subtle "
            "near-limit footer (`0.0` disables the footer)."
        ),
        examples=[0.8, 0.0],
    )
    usage_footer_note: str = Field(
        default="",
        description="Optional short single-line footer note shown in `/usage` (empty disables it).",
        examples=[""],
    )
    notice: str = Field(
        default=DEFAULT_QUOTA_NOTICE,
        description=(
            "Notice sent when a user reaches their AI spend quota (`{remaining}`, `{reset_at}`, "
            "and `{used_pct}` are substituted safely without exposing USD amounts)."
        ),
    )
    users: dict[int, QuotaUserOverrideConfig] = Field(
        default_factory=dict,
        description=(
            "Optional per-user quota overrides keyed by positive Discord user ID; omitted fields "
            "inherit from `[global.reply.quota]`."
        ),
    )

    @field_validator("window_hours", "max_cost_usd", mode="before")
    @classmethod
    def _validate_positive_float_field(cls, value: object) -> float:
        """Rejects booleans, non-finite numbers, and non-positive values."""
        return _validate_positive_float(value=value)

    @field_validator("warning_threshold", mode="before")
    @classmethod
    def _validate_warning_threshold(cls, value: object) -> float:
        """Rejects booleans, non-finite numbers, and values outside `[0.0, 1.0]`."""
        return _validate_unit_ratio(value=value)

    @field_validator("usage_footer_note")
    @classmethod
    def _validate_usage_footer_note(cls, value: str) -> str:
        """Strips surrounding whitespace and enforces a single-line footer note."""
        if "\n" in value or "\r" in value:
            raise ValueError("usage_footer_note must be a single line")
        return value.strip()

    @field_validator("notice")
    @classmethod
    def _validate_notice(cls, value: str) -> str:
        """Strips surrounding whitespace/newlines and rejects a blank notice."""
        return _require_non_blank(value=value)

    @field_validator("users", mode="before")
    @classmethod
    def _validate_users(cls, value: object) -> object:
        """Parses TOML string keys to positive Discord user IDs and rejects invalid or duplicate keys."""
        return _validate_user_id_dict(value=value, field_name="quota.users")

    def for_user(self, user_id: int) -> ResolvedQuotaPolicy:
        """Returns the effective quota policy for `user_id` with any per-user overrides applied."""
        override = self.users.get(user_id)
        if override is None:
            return ResolvedQuotaPolicy(
                enabled=self.enabled,
                window_hours=self.window_hours,
                window_mode=self.window_mode,
                max_cost_usd=self.max_cost_usd,
                warning_threshold=self.warning_threshold,
                usage_footer_note=self.usage_footer_note,
                notice=self.notice,
            )
        return ResolvedQuotaPolicy(
            enabled=self.enabled if override.enabled is None else override.enabled,
            window_hours=(
                self.window_hours if override.window_hours is None else override.window_hours
            ),
            window_mode=(
                self.window_mode if override.window_mode is None else override.window_mode
            ),
            max_cost_usd=(
                self.max_cost_usd if override.max_cost_usd is None else override.max_cost_usd
            ),
            warning_threshold=(
                self.warning_threshold
                if override.warning_threshold is None
                else override.warning_threshold
            ),
            usage_footer_note=(
                self.usage_footer_note
                if override.usage_footer_note is None
                else override.usage_footer_note
            ),
            notice=self.notice if override.notice is None else override.notice,
        )


class ReplyGlobalConfig(BaseModel):
    """Operator-only AI reply switches loaded from `[global.reply]`."""

    model_config = ConfigDict(extra="forbid")

    file_api_enabled: bool = Field(
        default=True,
        description=(
            "Whether media may reach the answer model as a provider Files API reference; when "
            "false attachments and linked-post images inline as base64 instead, while "
            "linked-post video clips are skipped."
        ),
    )
    feedback_enabled: bool = Field(
        default=True,
        description=(
            "Whether finalized replies attach persistent feedback/regenerate buttons and persist "
            "turn snapshots in `reply.db`."
        ),
    )
    feedback_context_enabled: bool = Field(
        default=True,
        description=(
            "Whether per-participant feedback history from `reply.db` is injected into `Current "
            "Turn Context`; when false the feedback context section is omitted."
        ),
    )
    schedules_enabled: bool = Field(
        default=True,
        description=(
            "Whether inline scheduled tasks (`<set-schedule>`, `<stop-schedule>`, "
            "`<remove-schedule>`) are offered and executed by the background scheduler; when false "
            "schedule tags are omitted from prompts, stripped silently without DB writes, skipped "
            "in turn context, and the scheduler loop does not fire tasks."
        ),
    )
    triage_tool_selection_enabled: bool = Field(
        default=False,
        description=(
            "Whether triage selects built-in QA answer tools (`select_tools`) per turn; when "
            "false triage leaves `select_tools` empty and every QA turn attaches all built-in "
            "tools supported by the chosen answer model."
        ),
    )
    banned_user_notice: str = Field(
        default=DEFAULT_BANNED_USER_NOTICE,
        description=(
            "Notice sent to permanently banned users when bot commands, UI controls, or AI entry "
            "points refuse them (`{reason}` is substituted when recorded; outer whitespace is "
            "stripped)."
        ),
    )
    temp_banned_user_notice: str = Field(
        default=DEFAULT_TEMP_BANNED_USER_NOTICE,
        description=(
            "Notice sent to temporarily banned users when bot commands, UI controls, or AI entry "
            "points refuse them (`{reason}` and `{remaining}` are substituted at send time; outer "
            "whitespace is stripped)."
        ),
    )
    cooldown: CooldownConfig = Field(
        default_factory=CooldownConfig,
        description="AI cooldown, strike ladder, and automatic bot-ban settings.",
    )
    quota: QuotaConfig = Field(
        default_factory=QuotaConfig, description="Per-user AI spend quota settings."
    )

    @field_validator("banned_user_notice", "temp_banned_user_notice")
    @classmethod
    def _validate_non_blank_notice(cls, value: str) -> str:
        """Strips surrounding whitespace/newlines and rejects blank notices."""
        return _require_non_blank(value=value)


class ReasoningModelConfig(BaseModel):
    """Model name and Responses API reasoning effort loaded from `[global.models]`."""

    model_config = ConfigDict(extra="forbid")

    name: str = Field(..., description="LiteLLM model string dispatched on the Responses API.")
    effort: ReasoningEffortGrade = Field(
        ..., description="Reasoning effort passed to the Responses API for this tier."
    )

    @field_validator("name")
    @classmethod
    def _validate_name(cls, value: str) -> str:
        """Rejects blank model names."""
        return _require_non_blank(value=value)


class SlowModelCandidate(BaseModel):
    """One QA answer model candidate, its router-failure fallback effort, and sampling weight."""

    model_config = ConfigDict(extra="forbid")

    name: str = Field(..., description="LiteLLM model string dispatched for QA replies.")
    effort: SlowEffortGrade = Field(
        default="low",
        description="Fallback reasoning effort used only when the triage router fails.",
    )
    weight: float = Field(
        default=1.0,
        ge=0.0,
        allow_inf_nan=False,
        description=(
            "Relative sampling weight for this candidate; 0 disables it without removing its entry."
        ),
        examples=[1.0, 70, 0],
    )

    @field_validator("name")
    @classmethod
    def _validate_name(cls, value: str) -> str:
        """Rejects blank candidate model names."""
        return _require_non_blank(value=value)


def _validate_single_line_display_name(value: str) -> str:
    """Rejects multiline display labels so usage-footer parsing stays single-line."""
    if "\n" in value or "\r" in value:
        raise ValueError("display_name must be a single line")
    return value.strip()


def _validate_slow_candidates(value: list[SlowModelCandidate]) -> list[SlowModelCandidate]:
    """Rejects empty pools, duplicate model names, and all-zero weight pools."""
    if not value:
        raise ValueError("slow.candidates must not be empty")
    names = [candidate.name for candidate in value]
    if len(set(names)) != len(names):
        raise ValueError("slow.candidates must not contain duplicate model names")
    if sum(candidate.weight for candidate in value) <= 0:
        raise ValueError("slow.candidates must have a positive total weight")
    return value


class SlowUserOverrideConfig(BaseModel):
    """Per-user QA slow-model override loaded from `[global.models.slow.users.<user_id>]`."""

    model_config = ConfigDict(extra="forbid")

    display_name: str | None = Field(
        default=None,
        description=(
            "Optional single-line display label masking the system prompt and Discord usage "
            "footer for this user; None inherits `[global.models.slow].display_name`, empty "
            "string explicitly unmasks to the real model name, and non-empty masks with this label."
        ),
        examples=[None, "", "gemini-4-neon"],
    )
    show_effort: bool | None = Field(
        default=None,
        strict=True,
        description=(
            "Optional override for appending the active reasoning effort to the QA Discord usage "
            "footer for this user; None inherits `[global.models.slow].show_effort`."
        ),
        examples=[None, False, True],
    )
    max_effort: SlowEffortGrade | None = Field(
        default=None,
        description=(
            "Optional ceiling clamping router-selected, fallback, and regenerated QA reasoning "
            "efforts down to at most this grade (`low < medium < high`)."
        ),
        examples=[None, "low", "medium", "high"],
    )
    candidates: list[SlowModelCandidate] | None = Field(
        default=None,
        description=(
            "Optional weighted QA candidate pool overriding `[global.models.slow].candidates` "
            "for this user; None inherits the global pool."
        ),
    )

    @field_validator("display_name")
    @classmethod
    def _validate_display_name(cls, value: str | None) -> str | None:
        """Validates single-line display labels when an override is provided."""
        if value is None:
            return None
        return _validate_single_line_display_name(value=value)

    @field_validator("candidates")
    @classmethod
    def _validate_candidates(
        cls, value: list[SlowModelCandidate] | None
    ) -> list[SlowModelCandidate] | None:
        """Validates non-empty, distinct, positive-weight candidate pools when provided."""
        if value is None:
            return None
        return _validate_slow_candidates(value=value)


class SlowModelsConfig(BaseModel):
    """QA answer candidate pool and footer display settings loaded from `[global.models.slow]`."""

    model_config = ConfigDict(extra="forbid")

    display_name: str = Field(
        default="",
        description=(
            "Optional single-line display label shown in the system prompt and Discord usage "
            "footer in place of the real model name (empty shows the real model name)."
        ),
        examples=["", "Gemini Next"],
    )
    show_effort: bool = Field(
        default=False,
        strict=True,
        description=(
            "Whether to append the active reasoning effort (e.g. `(low)`) to the QA Discord "
            "usage footer; logs and `reply_turn` always record the real effort."
        ),
        examples=[False, True],
    )
    candidates: list[SlowModelCandidate] = Field(
        default_factory=lambda: [SlowModelCandidate(name="gemini-4-neon", effort="low")],
        min_length=1,
        description=(
            "Non-empty list of distinct QA candidate models sampled by `weight` per turn; each "
            "entry's `effort` acts as the router-failure fallback for turns drawing that candidate."
        ),
    )
    users: dict[int, SlowUserOverrideConfig] = Field(
        default_factory=dict,
        description=(
            "Optional per-user QA overrides keyed by positive Discord user ID; omitted fields "
            "inherit from `[global.models.slow]`."
        ),
    )

    @field_validator("display_name")
    @classmethod
    def _validate_display_name(cls, value: str) -> str:
        """Rejects multiline display labels so usage-footer parsing stays single-line."""
        return _validate_single_line_display_name(value=value)

    @field_validator("candidates")
    @classmethod
    def _validate_candidates(cls, value: list[SlowModelCandidate]) -> list[SlowModelCandidate]:
        """Rejects duplicate model names and all-zero weight pools."""
        return _validate_slow_candidates(value=value)

    @field_validator("users", mode="before")
    @classmethod
    def _validate_users(cls, value: object) -> object:
        """Parses TOML string keys to positive Discord user IDs and rejects invalid or duplicate keys."""
        return _validate_user_id_dict(value=value, field_name="slow.users")


class ModelsConfig(BaseModel):
    """Runtime model tiers loaded from `[global.models]`."""

    model_config = ConfigDict(extra="forbid")

    image: str = Field(
        default="gemini-nano-banana-2.1",
        description="Model string for `images.generate` and `images.edit`.",
    )
    video: str = Field(
        default="gemini-omni-1.2-flash",
        description="Bare Gemini model name for direct `interactions.create` video generation.",
    )
    music: str = Field(
        default="lyria-3.5",
        description="Bare Gemini model name for direct `interactions.create` music generation.",
    )
    tts: str = Field(
        default="gemini-3.8-flash-tts",
        description="Model string for spoken-reply synthesis on the proxy's Interactions route.",
    )
    antigravity: str = Field(
        default="antigravity-preview-09-2026",
        description="Managed agent identifier for direct-to-Google deep research.",
    )
    antigravity_reasoning: str = Field(
        default="gemini-4-hydrogen",
        description="Reasoning model passed as `agent_config.model` for deep research.",
    )
    triage: ReasoningModelConfig = Field(
        default_factory=lambda: ReasoningModelConfig(
            name="gemini-3.5-flash-lite", effort="minimal"
        ),
        description="Model and effort for fixed-schema route/effort/recall triage calls.",
    )
    fast: ReasoningModelConfig = Field(
        default_factory=lambda: ReasoningModelConfig(name="gemini-helium", effort="low"),
        description=(
            "Model and effort for prompt refinement and media persona replies. While `scheduled` "
            "is `fast` it also answers schedule-triggered replies, so the model must then support "
            "every QA effort (`low`, `medium`, `high`) and agentic video."
        ),
    )
    memory: ReasoningModelConfig = Field(
        default_factory=lambda: ReasoningModelConfig(name="gemini-4-neon", effort="medium"),
        description="Model and effort for background long-term memory review and consolidation.",
    )
    scheduled: Literal["fast", "slow"] = Field(
        default="fast",
        description=(
            "Tier answering schedule-triggered QA turns: `fast` uses the `fast` model name, `slow` "
            "the same candidate pool as other QA replies. The router picks the effort either way."
        ),
    )
    slow: SlowModelsConfig = Field(
        default_factory=SlowModelsConfig,
        description="QA answer candidate pool and optional display-label mask.",
    )

    @field_validator("image", "video", "music", "tts", "antigravity", "antigravity_reasoning")
    @classmethod
    def _validate_model_name(cls, value: str) -> str:
        """Rejects blank model identifiers."""
        return _require_non_blank(value=value)


class GlobalConfig(BaseModel):
    """Bot-wide configuration loaded from `[global]` (not overridable per server)."""

    model_config = ConfigDict(extra="forbid")

    bot: BotAppearanceConfig = Field(
        default_factory=BotAppearanceConfig, description="Bot presence settings."
    )
    persona: PersonaConfig = Field(
        default_factory=PersonaConfig, description="Bot visual-persona reference asset settings."
    )
    logging: LoggingConfig = Field(
        default_factory=LoggingConfig, description="Console and log-file verbosity settings."
    )
    usage: UsageLogConfig = Field(
        default_factory=UsageLogConfig,
        description="Feature-usage recording settings for `data/database/reply.db`.",
    )
    attachment_archive: AttachmentArchiveConfig = Field(
        default_factory=AttachmentArchiveConfig,
        description="Local archiving settings for AI-seen Discord image and video attachments.",
    )
    memory: MemoryConfig = Field(
        default_factory=MemoryConfig, description="Long-term memory deployment settings."
    )
    media_hosting: MediaHostingConfig = Field(
        default_factory=MediaHostingConfig,
        description="External static media hosting configuration.",
    )
    economy: EconomyConfig = Field(
        default_factory=EconomyConfig, description="Economy feature settings."
    )
    recap: RecapConfig = Field(
        default_factory=RecapConfig, description="Year-in-review buttons on replies."
    )
    emojis: EmojiConfig = Field(
        default_factory=EmojiConfig, description="Reaction and status emoji markers."
    )
    reply: ReplyGlobalConfig = Field(
        default_factory=ReplyGlobalConfig, description="Operator-only AI reply switches."
    )
    models: ModelsConfig = Field(
        default_factory=ModelsConfig, description="Runtime model catalog configuration."
    )


class AutoExpandConfig(BaseModel):
    """Default per-platform link auto-expansion flags loaded from `[server.auto_expand]`."""

    model_config = ConfigDict(extra="forbid")

    twitter: bool = Field(
        default=True, description="Whether Twitter/X post links auto-expand by default."
    )
    threads: bool = Field(
        default=True, description="Whether Threads post links auto-expand by default."
    )
    facebook: bool = Field(
        default=True, description="Whether Facebook post links auto-expand by default."
    )
    instagram: bool = Field(
        default=True, description="Whether Instagram post links auto-expand by default."
    )
    douyin: bool = Field(
        default=True, description="Whether Douyin post links auto-expand by default."
    )
    xiaohongshu: bool = Field(
        default=True, description="Whether Xiaohongshu post links auto-expand by default."
    )
    tiktok: bool = Field(
        default=True, description="Whether TikTok video links auto-expand by default."
    )

    def enabled_for(self, platform: AutoExpandPlatform) -> bool:
        """Returns the default auto-expansion flag for `platform`.

        Args:
            platform (AutoExpandPlatform): Expansion platform key.
        """
        return bool(getattr(self, platform))


class ServerDefaultsConfig(BaseModel):
    """Default per-server settings loaded from `[server]` (overridable per guild)."""

    model_config = ConfigDict(extra="forbid")

    auto_expand: AutoExpandConfig = Field(
        default_factory=AutoExpandConfig,
        description="Default per-platform link auto-expansion switches.",
    )


class BotConfig(BaseModel):
    """Root TOML configuration combining packaged defaults and optional local overrides."""

    # A validation error is logged and would otherwise quote the bad value, which can be a private
    # `[global.recap.user_links]` URL. Pydantic reads this only from the root model.
    model_config = ConfigDict(extra="forbid", populate_by_name=True, hide_input_in_errors=True)

    global_config: GlobalConfig = Field(
        default_factory=GlobalConfig,
        alias="global",
        description="Bot-wide settings that apply to the whole deployment.",
    )
    server: ServerDefaultsConfig = Field(
        default_factory=ServerDefaultsConfig,
        description="Default per-server settings overridable per guild via `/settings`.",
    )


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    """Returns a new dict with nested dicts in `override` recursively merged onto `base`."""
    merged = dict(base)
    for key, value in override.items():
        existing = merged.get(key)
        if isinstance(existing, dict) and isinstance(value, dict):
            merged[key] = _deep_merge(base=existing, override=value)
        else:
            merged[key] = value
    return merged


def _local_config_signature(override_path: Path | None) -> LocalConfigSignature:
    """Returns `(path, is_file, st_mtime_ns, st_size)` for hot-reload change detection."""
    if override_path is None:
        return (None, False, 0, 0)
    try:
        st = override_path.stat()
    except OSError:
        return (str(override_path), False, 0, 0)
    if not stat.S_ISREG(st.st_mode):
        return (str(override_path), False, 0, 0)
    return (str(override_path), True, st.st_mtime_ns, st.st_size)


def clear_bot_config_cache() -> None:
    """Clears the process-wide cached `BotConfig` so the next load re-reads TOML files."""
    global _cached_bot_config, _cached_bot_config_signature  # noqa: PLW0603 -- process-wide config cache reset seam
    _cached_bot_config = None
    _cached_bot_config_signature = None


def load_bot_config(local_path: Path | None = None) -> BotConfig:
    """Loads `src/discordbot/config.toml` deep-merged with optional local overrides.

    When `local_path` is omitted, reads `LOCAL_CONFIG_PATH` (`./data/config.toml`) if present
    (unless `DISCORDBOT_LOCAL_CONFIG_DISABLED=1`), caches the validated result, and hot-reloads
    whenever the local file's `(exists, st_mtime_ns, st_size)` signature changes. If a hot-reload
    fails after a valid config is already cached, logs a warning and keeps serving the last good
    config. Passing `local_path` bypasses the cache and reads that path directly when it exists.

    Args:
        local_path (Path | None): Explicit override TOML file path, or None for `LOCAL_CONFIG_PATH`.
    """
    global _cached_bot_config, _cached_bot_config_signature  # noqa: PLW0603 -- process-wide config cache
    override_path: Path | None
    if local_path is not None:
        override_path = local_path
    elif os.environ.get("DISCORDBOT_LOCAL_CONFIG_DISABLED") == "1":
        override_path = None
    else:
        override_path = LOCAL_CONFIG_PATH

    current_signature: LocalConfigSignature | None = None
    if local_path is None:
        current_signature = _local_config_signature(override_path=override_path)
        if _cached_bot_config is not None and _cached_bot_config_signature == current_signature:
            return _cached_bot_config

    try:
        raw: dict[str, Any] = tomllib.loads(DEFAULT_CONFIG_PATH.read_text(encoding="utf-8"))
        if override_path is not None and override_path.is_file():
            override = tomllib.loads(override_path.read_text(encoding="utf-8"))
            raw = _deep_merge(base=raw, override=override)
        config = BotConfig.model_validate(obj=raw)
    except (tomllib.TOMLDecodeError, ValidationError, OSError) as exc:
        if local_path is None and _cached_bot_config is not None:
            logfire.warn(
                "Failed to hot-reload local bot config; keeping last valid config",
                path=str(override_path) if override_path is not None else "",
                error=str(exc),
                _exc_info=exc,
            )
            _cached_bot_config_signature = current_signature
            return _cached_bot_config
        raise

    if local_path is None:
        _cached_bot_config = config
        _cached_bot_config_signature = current_signature
    return config


def _detect_persona_image_mime(data: bytes) -> str | None:
    """Returns the MIME type for JPEG, PNG, or WebP bytes, or None for unsupported payloads."""
    if data.startswith(b"\xff\xd8\xff"):
        return "image/jpeg"
    if data.startswith(b"\x89PNG\r\n\x1a\n"):
        return "image/png"
    if len(data) >= 12 and data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return "image/webp"
    return None


def clear_persona_reference_cache() -> None:
    """Clears the cached persona reference image so the next load re-reads from disk."""
    global _cached_persona_reference, _cached_persona_reference_signature  # noqa: PLW0603 -- process-wide asset cache reset seam
    _cached_persona_reference = None
    _cached_persona_reference_signature = None


def _stat_persona_file(path: Path) -> os.stat_result | None:
    """Returns `stat` for regular file `path`, logging a warning and returning None otherwise."""
    try:
        st = path.stat()
    except OSError as exc:
        logfire.warn(
            "Persona reference image is missing or inaccessible; continuing without it",
            path=str(path),
            error_type=type(exc).__name__,
        )
        return None
    if not stat.S_ISREG(st.st_mode):
        logfire.warn(
            "Persona reference image path is not a regular file; continuing without it",
            path=str(path),
        )
        return None
    return st


def load_persona_reference_image(reference_image: str | Path | None = None) -> LoadedMedia | None:
    """Loads the configured local character reference image, cached by `(path, mtime_ns, size)`.

    Returns `None` silently when the configured path is blank. When a non-blank path is missing,
    not a regular file, unreadable, or not JPEG/PNG/WebP, logs a warning and degrades to `None`
    without creating any directory or failing the caller.

    Args:
        reference_image (str | Path | None): Optional explicit path override; defaults to
            `load_bot_config().global_config.persona.reference_image`.
    """
    global _cached_persona_reference, _cached_persona_reference_signature  # noqa: PLW0603 -- process-wide asset cache
    raw_path = (
        load_bot_config().global_config.persona.reference_image
        if reference_image is None
        else str(reference_image)
    ).strip()
    if not raw_path:
        return None
    resolved = Path(raw_path).expanduser().resolve()
    st = _stat_persona_file(path=resolved)
    if st is None:
        return None
    signature: PersonaReferenceSignature = (str(resolved), st.st_mtime_ns, st.st_size)
    if _cached_persona_reference is not None and _cached_persona_reference_signature == signature:
        return _cached_persona_reference
    try:
        data = resolved.read_bytes()
    except OSError as exc:
        logfire.warn(
            "Failed to read persona reference image; continuing without it",
            path=str(resolved),
            error_type=type(exc).__name__,
            _exc_info=exc,
        )
        return None
    mime_type = _detect_persona_image_mime(data=data)
    if mime_type is None:
        logfire.warn(
            "Persona reference image has an unsupported format; expected JPEG, PNG, or WebP",
            path=str(resolved),
            size_bytes=len(data),
        )
        return None
    loaded = LoadedMedia(data=data, mime_type=mime_type)
    _cached_persona_reference = loaded
    _cached_persona_reference_signature = signature
    return loaded
