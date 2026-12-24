"""Pydantic domain models and structured LLM output schemas for annual recaps."""

from typing import Literal
from datetime import datetime

from pydantic import Field, BaseModel, ConfigDict

RecapScopeType = Literal["user", "guild"]
RecapStatus = Literal["pending", "generating", "ready", "failed"]
RecapEnsureOutcome = Literal["ready", "queued", "ineligible", "closed"]
RecapAwardTheme = Literal["gold", "coral", "emerald", "cyan"]
RecapRankGrade = Literal["SSS", "SS", "S", "A+", "A", "B"]


class CatchphraseStat(BaseModel):
    """One mined catchphrase and its full-year message frequency."""

    model_config = ConfigDict(frozen=True)

    phrase: str = Field(..., description="Short recurring phrase mined from the user's messages.")
    count: int = Field(
        ..., ge=0, description="Number of messages in the target year containing this phrase."
    )
    share_ratio: float = Field(
        default=0.0,
        ge=0.0,
        le=1.0,
        description="Fraction of total messages in the year containing this phrase.",
    )


class LinkDomainBreakdown(BaseModel):
    """Categorized counts of external social and media URLs shared during the year."""

    model_config = ConfigDict(frozen=True)

    total_links: int = Field(
        default=0, ge=0, description="Total external links shared (excluding Discord CDN uploads)."
    )
    threads: int = Field(default=0, ge=0, description="Links pointing to Threads.")
    youtube: int = Field(default=0, ge=0, description="Links pointing to YouTube.")
    douyin_tiktok: int = Field(default=0, ge=0, description="Links pointing to Douyin or TikTok.")
    other: int = Field(
        default=0, ge=0, description="Links pointing to other domains such as X, Facebook, or web."
    )


class ChannelActivityStat(BaseModel):
    """Message activity summary for one Discord channel or DM conversation."""

    model_config = ConfigDict(frozen=True)

    channel_id: str = Field(..., description="String channel or DM partner ID from `messages.db`.")
    channel_name: str = Field(..., description="Cleaned display name for the channel or DM.")
    count: int = Field(..., ge=0, description="Number of messages sent in this channel.")
    share_pct: float = Field(
        default=0.0,
        ge=0.0,
        le=100.0,
        description="Percentage of the user's yearly messages posted in this channel.",
    )
    rank_in_channel: int | None = Field(
        default=None,
        ge=1,
        description="Optional 1-based activity rank of the user among all authors in this channel.",
    )


class MentionStat(BaseModel):
    """Frequency of `@user` mentions directed at another Discord user."""

    model_config = ConfigDict(frozen=True)

    user_id: str = Field(..., description="Mentioned Discord user ID as a decimal string.")
    display_name: str = Field(..., description="Best resolved display name or username.")
    count: int = Field(
        ..., ge=0, description="Total number of times the user mentioned this target."
    )


class PeakDayStat(BaseModel):
    """Single calendar day (Asia/Taipei) with the highest message count."""

    model_config = ConfigDict(frozen=True)

    date: str = Field(..., description="Peak calendar date in `YYYY-MM-DD` (Asia/Taipei).")
    count: int = Field(..., ge=0, description="Total messages sent on the peak date.")
    sample_context: str = Field(
        default="",
        description="Short sanitized snippet summarizing representative topics from that day.",
    )


class UserRecapStats(BaseModel):
    """Aggregated yearly message and bot-interaction metrics for one Discord user."""

    model_config = ConfigDict(frozen=True)

    user_id: int = Field(..., ge=1, description="Discord user ID.")
    year: int = Field(
        ..., ge=2000, description="Calendar year (Asia/Taipei) covered by the stats."
    )
    username: str = Field(
        default="", description="Latest known Discord username, or empty when unavailable."
    )
    display_name: str = Field(
        default="", description="Latest known global display name, falling back to username."
    )
    first_message_date: str | None = Field(
        default=None, description="Earliest message date (`YYYY-MM-DD`, Asia/Taipei) in the year."
    )
    last_message_date: str | None = Field(
        default=None, description="Latest message date (`YYYY-MM-DD`, Asia/Taipei) in the year."
    )
    total_msgs: int = Field(default=0, ge=0, description="Total logged messages in the year.")
    total_chars: int = Field(default=0, ge=0, description="Sum of message character lengths.")
    avg_chars: float = Field(
        default=0.0, ge=0.0, description="Average message length in characters."
    )
    active_days: int = Field(
        default=0,
        ge=0,
        description="Number of distinct Asia/Taipei dates with at least one message.",
    )
    longest_streak: int = Field(
        default=0, ge=0, description="Longest consecutive-day activity streak in Asia/Taipei."
    )
    streak_end_date: str | None = Field(
        default=None, description="End date (`YYYY-MM-DD`, Asia/Taipei) of the longest streak."
    )
    peak_day: PeakDayStat | None = Field(
        default=None,
        description="Busiest single Asia/Taipei calendar day, or None if no messages.",
    )
    hourly_counts: list[int] = Field(
        default_factory=lambda: [0] * 24,
        min_length=24,
        max_length=24,
        description="Message counts indexed by Asia/Taipei hour `0..23`.",
    )
    monthly_counts: list[int] = Field(
        default_factory=lambda: [0] * 12,
        min_length=12,
        max_length=12,
        description="Message counts indexed by Asia/Taipei month `0..11` (Jan..Dec).",
    )
    night_owl_count: int = Field(
        default=0, ge=0, description="Messages sent between 00:00 and 05:59 Asia/Taipei."
    )
    night_owl_pct: float = Field(
        default=0.0,
        ge=0.0,
        le=100.0,
        description="Percentage of yearly messages sent between 00:00 and 05:59 Asia/Taipei.",
    )
    quietest_hours: list[int] = Field(
        default_factory=lambda: [5, 6],
        min_length=2,
        max_length=2,
        description="Two consecutive Asia/Taipei hours with the lowest combined message volume.",
    )
    quietest_hours_count: int = Field(
        default=0, ge=0, description="Combined messages sent during `quietest_hours`."
    )
    catchphrases: list[CatchphraseStat] = Field(
        default_factory=list, description="Top mined recurring catchphrases ordered by frequency."
    )
    links: LinkDomainBreakdown = Field(
        default_factory=LinkDomainBreakdown, description="External link breakdown by platform."
    )
    top_channels: list[ChannelActivityStat] = Field(
        default_factory=list, description="Most active channels ordered by message count."
    )
    top_mentions: list[MentionStat] = Field(
        default_factory=list, description="Most frequently mentioned Discord users."
    )
    bot_reply_count: int = Field(
        default=0, ge=0, description="Total finalized bot AI replies for this user in the year."
    )
    bot_usage_rank: int | None = Field(
        default=None,
        ge=1,
        description="1-based global rank of this user's bot reply count in the year, or None.",
    )
    bot_total_ranked_users: int = Field(
        default=0, ge=0, description="Total distinct users who received bot replies in the year."
    )
    bot_feature_count: int = Field(
        default=0, ge=0, description="Total feature usage events recorded in `feature_usage`."
    )
    bot_feedback_up: int = Field(
        default=0, ge=0, description="Total thumbs-up votes cast by this user in the year."
    )
    bot_feedback_down: int = Field(
        default=0, ge=0, description="Total thumbs-down votes cast by this user in the year."
    )
    bot_research_count: int = Field(
        default=0,
        ge=0,
        description="Total deep-research threads launched by this user in the year.",
    )


class RecapAward(BaseModel):
    """One bold, scannable award stamp card rendered in the Card 4 2x2 award grid."""

    model_config = ConfigDict(frozen=True)

    badge: str = Field(
        ...,
        description=(
            "Short 3-6 Traditional Chinese character award category pill without emoji, such as "
            "'最強執念獎', '最深悔意獎', or '夜貓代表獎'."
        ),
    )
    headline: str = Field(
        ...,
        description=(
            "Bold 4-10 Traditional Chinese character poster headline naming the concrete highlight "
            "or inside joke; keep it ultra-short and punchy."
        ),
    )
    kicker: str = Field(
        ...,
        description=(
            "One crisp, witty Traditional Chinese punchline (12-26 characters max, no prose walls) "
            "grounded in real stats or memory facts."
        ),
    )
    theme: RecapAwardTheme = Field(
        ...,
        description="Visual accent palette for this award tile: gold, coral, emerald, or cyan.",
    )


class RecapRadarAxis(BaseModel):
    """One axis and integer score (10-100) for the Card 5 four-axis character radar chart."""

    model_config = ConfigDict(frozen=True)

    label: str = Field(
        ...,
        description=(
            "Exactly 4 Traditional Chinese characters naming a personal trait grounded in stats, "
            "such as '凌晨夜貓', '脆文巡邏', '破貓依賴', or '話癆火力'."
        ),
    )
    score: int = Field(
        ...,
        ge=10,
        le=100,
        description="Integer score from 10 to 100 grounded honestly in the user's real metrics.",
    )


class UserRecapCopy(BaseModel):
    """Structured Traditional Chinese recap copy and zero-text art prompts generated via Responses API."""

    model_config = ConfigDict(frozen=True)

    annual_title: str = Field(
        ...,
        description=(
            "Punchy 4-8 Traditional Chinese character annual persona title for the cover and ID "
            "card, such as '午夜毒舌教父' or '脆文巡邏隊長'. No emoji or punctuation."
        ),
    )
    cover_subtitle: str = Field(
        ...,
        description=(
            "Two short Traditional Chinese lines separated by a single newline (16-24 characters "
            "per line) capturing the user's year with humor and warmth."
        ),
    )
    profile_tags: list[str] = Field(
        ...,
        min_length=3,
        max_length=3,
        description=(
            "Exactly 3 short Traditional Chinese hashtag chips starting with '#' (each <= 10 chars, "
            "e.g. '#笑死 1,294', '#夜貓族', '#脆文控') for the Card 5 ID header."
        ),
    )
    rank_grade: RecapRankGrade = Field(
        ...,
        description=(
            "Single character-card rank stamp ('SSS', 'SS', 'S', 'A+', 'A', or 'B') reflecting "
            "overall yearly activity and bond with 破貓."
        ),
    )
    awards: list[RecapAward] = Field(
        ...,
        min_length=4,
        max_length=4,
        description=(
            "Exactly 4 distinct personal awards for the Card 4 2x2 grid, using each theme "
            "('gold', 'coral', 'emerald', 'cyan') once."
        ),
    )
    roast_one_liner: str = Field(
        ...,
        description=(
            "One sharp, affectionate 破貓 roast sentence in Traditional Chinese (24-48 characters, "
            "never sappy or corporate) summarizing the user's year."
        ),
    )
    radar_axes: list[RecapRadarAxis] = Field(
        ...,
        min_length=4,
        max_length=4,
        description="Exactly 4 trait axes with 10-100 scores grounded in real yearly statistics.",
    )
    next_year_watchpoints: list[str] = Field(
        ...,
        min_length=2,
        max_length=3,
        description=(
            "2 to 3 crisp single-line Traditional Chinese outlook items for next year (18-32 chars "
            "each, no emoji) grounded strictly in the user's real memories and open storylines "
            "(e.g. ongoing hobbies, goals, habits, or recurring server arcs). Strictly ZERO "
            "fortune-telling, superstition, luck grades (大吉/中吉), or almanac 宜/忌."
        ),
    )
    cover_art_prompt: str = Field(
        ...,
        description=(
            "Vivid English editorial illustration prompt for a vertical 2:3 night-neon cover "
            "poster reflecting the user's vibe with a mischievous black-cat companion; leave clean "
            "negative space at top and bottom for UI overlays. MUST specify strictly zero text, "
            "zero letters, zero numbers, zero logos, and zero watermarks."
        ),
    )
    highlights_art_prompt: str = Field(
        ...,
        description=(
            "Vivid English editorial illustration prompt for a widescreen 16:9 emerald-and-gold "
            "banner montage of the user's year highlights and hobbies. MUST specify strictly zero "
            "text, zero letters, zero numbers, zero logos, and zero watermarks."
        ),
    )


class RecapMeta(BaseModel):
    """Persisted metadata saved alongside rendered PNG cards in `meta.json`."""

    model_config = ConfigDict(frozen=True)

    scope_type: RecapScopeType = Field(
        ..., description="Whether this recap is for a user or guild."
    )
    scope_id: int = Field(..., ge=1, description="Discord user ID or guild ID.")
    year: int = Field(..., ge=2000, description="Calendar year covered by the recap.")
    title: str = Field(..., description="Generated annual title for display in UI lists.")
    card_count: int = Field(..., ge=1, description="Number of rendered PNG cards saved.")
    generated_at: datetime = Field(
        ..., description="Asia/Taipei timestamp when the recap finished rendering."
    )
    model_name: str = Field(default="", description="LLM model identifier used for copywriting.")
    image_model_name: str = Field(
        default="", description="Image model identifier used for artwork generation."
    )
    cost_usd: float | None = Field(
        default=None, description="Estimated total USD cost across copywriting and artwork."
    )
    total_msgs: int = Field(default=0, ge=0, description="Total messages summarized by the recap.")
    has_cover_art: bool = Field(
        default=False, description="Whether Card 1 used AI-generated cover art."
    )
    has_highlights_art: bool = Field(
        default=False, description="Whether Card 4 used AI-generated highlights banner art."
    )
    has_share_card: bool = Field(
        default=False, description="Whether a consolidated 5-in-1 `share_card.png` was rendered."
    )


class BatchPrewarmReport(BaseModel):
    """Outcome summary returned by `RecapOrchestrator.prewarm_all_eligible`."""

    model_config = ConfigDict(frozen=True)

    year: int = Field(..., ge=2000, description="Target calendar year processed by the batch run.")
    eligible_count: int = Field(
        default=0, ge=0, description="Total eligible user IDs considered in this run."
    )
    skipped_ready: int = Field(
        default=0, ge=0, description="Users skipped because their recap was already ready."
    )
    generated: int = Field(
        default=0, ge=0, description="Users whose recaps were generated successfully."
    )
    failed: int = Field(
        default=0, ge=0, description="Users whose recap generation failed after retries."
    )
    dry_run: bool = Field(
        default=False, description="Whether this batch run was a dry run without generating."
    )
    user_ids: list[int] = Field(
        default_factory=list, description="Ordered list of candidate user IDs inspected."
    )
    failed_user_ids: list[int] = Field(
        default_factory=list, description="User IDs whose generation failed."
    )
    total_cost_usd: float = Field(
        default=0.0, ge=0.0, description="Sum of estimated USD costs for newly generated recaps."
    )
