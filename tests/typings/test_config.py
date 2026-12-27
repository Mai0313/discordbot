"""Tests for TOML bot configuration loading, deep-merging, strict validation, and LLMConfig wiring."""

import os
from typing import get_args
from pathlib import Path
import tomllib

import pytest
from pydantic import ValidationError
from logfire._internal.constants import LEVEL_NUMBERS

from discordbot.typings.llm import LLMConfig
from discordbot.typings.config import (
    DEFAULT_CONFIG_PATH,
    DEFAULT_QUOTA_NOTICE,
    BotConfig,
    QuotaConfig,
    LoggingConfig,
    PersonaConfig,
    CooldownConfig,
    SlowModelsConfig,
    SlowUserOverrideConfig,
    QuotaUserOverrideConfig,
    load_bot_config,
    clear_bot_config_cache,
    load_persona_reference_image,
    clear_persona_reference_cache,
)
from discordbot.utils.usage_log import UsageRecorder
from discordbot.cogs.economy.cog import EconomyCogs
from discordbot.utils.media_delivery import build_media_delivery_planner
from discordbot.cogs.media_cleanup.cog import MediaCleanupCogs

from tests.helpers.discord_mocks import stub_bot


def test_log_level_setting_accepts_only_real_logfire_levels() -> None:
    """`[global.logging].level` is checked against logfire's own table, not a hand-copied list."""
    accepted = set(get_args(LoggingConfig.model_fields["level"].annotation))
    assert accepted == set(LEVEL_NUMBERS)


def test_logging_retention_days_accepts_zero_and_positive_overrides(tmp_path: Path) -> None:
    """`[global.logging].retention_days` accepts `0` (disabled) and positive integers."""
    disabled_file = tmp_path / "disabled.toml"
    disabled_file.write_text(data="[global.logging]\nretention_days = 0\n", encoding="utf-8")
    disabled = load_bot_config(local_path=disabled_file)
    assert disabled.global_config.logging.retention_days == 0
    assert disabled.global_config.logging.level == "debug"

    custom_file = tmp_path / "custom.toml"
    custom_file.write_text(data="[global.logging]\nretention_days = 30\n", encoding="utf-8")
    custom = load_bot_config(local_path=custom_file)
    assert custom.global_config.logging.retention_days == 30
    assert custom.global_config.logging.level == "debug"


def test_recap_links_parse_from_toml_and_reject_a_url_discord_would_refuse(tmp_path: Path) -> None:
    """`[global.recap.links]` maps server IDs to URLs, since a bad button URL fails the whole reply."""
    valid = tmp_path / "valid.toml"
    valid.write_text(
        data='[global.recap.links]\n123 = "https://recap.example/t.html"\n', encoding="utf-8"
    )
    recap = load_bot_config(local_path=valid).global_config.recap
    assert recap.url_for(guild_id=123, today=recap.until) == "https://recap.example/t.html"

    invalid = tmp_path / "invalid.toml"
    invalid.write_text(data='[global.recap.links]\n123 = "recap.example"\n', encoding="utf-8")
    with pytest.raises(expected_exception=ValidationError):
        load_bot_config(local_path=invalid)


def test_a_bad_personal_recap_link_is_refused_without_quoting_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The error text reaches the logs on a hot reload, so it names the user ID and never the URL."""
    local = tmp_path / "config.toml"
    monkeypatch.setattr("discordbot.typings.config.LOCAL_CONFIG_PATH", local)
    monkeypatch.delenv(name="DISCORDBOT_LOCAL_CONFIG_DISABLED", raising=False)
    warnings: list[dict[str, object]] = []
    monkeypatch.setattr(
        "discordbot.typings.config.logfire.warn",
        lambda _message, **fields: warnings.append(fields),
    )
    clear_bot_config_cache()
    try:
        local.write_text(
            data='[global.recap.user_links]\n123 = "https://recap.example/t.html"\n',
            encoding="utf-8",
        )
        recap = load_bot_config().global_config.recap
        assert recap.personal_url_for(user_id=123) == "https://recap.example/t.html"
        assert recap.personal_url_for(user_id=456) is None

        local.write_text(
            data='[global.recap.user_links]\n123 = "recap.example/private-token"\n',
            encoding="utf-8",
        )
        assert load_bot_config().global_config.recap == recap
    finally:
        clear_bot_config_cache()

    (fields,) = warnings
    assert "user_links.123" in str(fields["error"])
    assert "private-token" not in f"{fields['error']}{fields['_exc_info']}"


def test_packaged_config_toml_parses_cleanly_with_expected_defaults() -> None:
    """Packaged `src/discordbot/config.toml` validates cleanly with neutral defaults."""
    assert DEFAULT_CONFIG_PATH.is_file()

    config = load_bot_config()

    assert isinstance(config, BotConfig)
    assert config.global_config.bot.activity == "Discord"
    assert config.global_config.persona == PersonaConfig(reference_image="")
    assert config.global_config.logging.level == "debug"
    assert config.global_config.logging.retention_days == 14
    assert config.global_config.usage.enabled is True
    assert config.global_config.attachment_archive.enabled is True
    assert config.global_config.attachment_archive.directory == "./data/attachments"
    assert config.global_config.attachment_archive.archive_images is True
    assert config.global_config.attachment_archive.archive_videos is True
    assert config.global_config.memory.git_enabled is True
    assert config.global_config.media_hosting.enabled is True
    assert config.global_config.media_hosting.available is False
    assert config.global_config.media_hosting.cleanup_enabled is False
    assert config.global_config.economy.allow_central_bank_self_approval is False
    assert config.global_config.emojis.twitter == "🐦"
    assert config.global_config.emojis.xiaohongshu == "📕"
    assert config.global_config.emojis.tiktok == "🎶"
    assert config.global_config.reply.file_api_enabled is True
    assert config.global_config.reply.feedback_enabled is True
    assert (
        config.global_config.reply.banned_user_notice
        == "好了啦下去 你已經被永久禁止使用機器人功能\n\n-# 原因: {reason}"
    )
    assert (
        config.global_config.reply.temp_banned_user_notice
        == "好了啦下去 你已被暫時禁止使用機器人功能\n\n-# 原因: {reason}\n-# 還剩 {remaining}"
    )
    assert config.global_config.models.image == "gemini-nano-banana-2.1"
    assert config.global_config.models.video == "gemini-omni-1.2-flash"
    assert config.global_config.models.music == "lyria-3.5"
    assert config.global_config.models.tts == "gemini-3.8-flash-tts"
    assert config.global_config.models.antigravity == "antigravity-preview-09-2026"
    assert config.global_config.models.antigravity_reasoning == "gemini-4-hydrogen"
    assert (
        config.global_config.models.triage.name,
        config.global_config.models.triage.effort,
    ) == ("gemini-3.5-flash-lite", "minimal")
    assert (config.global_config.models.fast.name, config.global_config.models.fast.effort) == (
        "gemini-helium",
        "low",
    )
    assert (
        config.global_config.models.memory.name,
        config.global_config.models.memory.effort,
    ) == ("gemini-4-neon", "medium")
    assert config.global_config.models.slow.display_name == ""
    assert config.global_config.models.slow.show_effort is False
    assert config.global_config.models.slow.users == {}
    assert [(c.name, c.effort, c.weight) for c in config.global_config.models.slow.candidates] == [
        ("gemini-4-neon", "low", 1.0)
    ]
    assert config.server.auto_expand.model_dump() == {
        "twitter": True,
        "threads": True,
        "facebook": True,
        "instagram": True,
        "douyin": True,
        "xiaohongshu": True,
        "tiktok": True,
    }


def test_local_config_toml_deep_merges_partial_overrides(bot_config_isolated: Path) -> None:
    """Partial tables in local `config.toml` override only the named keys and preserve siblings."""
    bot_config_isolated.write_text(
        data=(
            '[global.bot]\nactivity = "破貓上線"\n\n'
            '[global.logging]\nlevel = "info"\n\n'
            "[global.usage]\nenabled = false\n\n"
            '[global.attachment_archive]\ndirectory = "./custom/att"\narchive_videos = false\n\n'
            "[global.memory]\ngit_enabled = false\n\n"
            '[global.media_hosting]\nbase_url = "https://media.example"\nserve_dir = "/srv/media"\n\n'
            "[global.economy]\nallow_central_bank_self_approval = true\n\n"
            '[global.emojis]\ntwitter = "<:twitter:1234567890>"\n\n'
            "[global.reply]\nfile_api_enabled = false\n\n"
            '[global.models]\nimage = "gemini-image-override"\n'
            'fast = { effort = "medium" }\n\n'
            '[global.models.slow]\ndisplay_name = "Gemini Next"\n'
            "show_effort = true\n"
            "candidates = [\n"
            '  { name = "gemini-4-neon", effort = "low" },\n'
            '  { name = "gemini-4-hydrogen", effort = "medium" },\n'
            "]\n\n"
            "[server.auto_expand]\ntwitter = false\n"
        ),
        encoding="utf-8",
    )

    config = load_bot_config()

    assert config.global_config.bot.activity == "破貓上線"
    assert config.global_config.logging.level == "info"
    assert config.global_config.logging.retention_days == 14
    assert config.global_config.usage.enabled is False
    assert config.global_config.attachment_archive.enabled is True
    assert config.global_config.attachment_archive.directory == "./custom/att"
    assert config.global_config.attachment_archive.archive_images is True
    assert config.global_config.attachment_archive.archive_videos is False
    assert config.global_config.memory.git_enabled is False
    assert config.global_config.media_hosting.available is True
    assert config.global_config.media_hosting.max_bytes == 8 * 1024**3
    assert config.global_config.media_hosting.retention_hours == 168.0
    assert config.global_config.economy.allow_central_bank_self_approval is True
    assert config.global_config.emojis.twitter == "<:twitter:1234567890>"
    assert config.global_config.emojis.threads == "🧵"
    assert config.global_config.reply.file_api_enabled is False
    assert config.global_config.reply.feedback_enabled is True
    assert config.global_config.models.image == "gemini-image-override"
    assert config.global_config.models.video == "gemini-omni-1.2-flash"
    assert (config.global_config.models.fast.name, config.global_config.models.fast.effort) == (
        "gemini-helium",
        "medium",
    )
    assert config.global_config.models.slow.display_name == "Gemini Next"
    assert config.global_config.models.slow.show_effort is True
    assert [(c.name, c.effort) for c in config.global_config.models.slow.candidates] == [
        ("gemini-4-neon", "low"),
        ("gemini-4-hydrogen", "medium"),
    ]
    assert config.server.auto_expand.twitter is False
    assert config.server.auto_expand.threads is True


@pytest.mark.parametrize(
    "bad_toml",
    [
        "unknown_top = true\n",
        "[global]\nunknown_global = true\n",
        "[global.bot]\nunknown_bot = true\n",
        "[global.persona]\nunknown_persona = true\n",
        '[global.persona]\nreference_image = "line1\\nline2"\n',
        "[global.logging]\nunknown_logging = true\n",
        "[global.logging]\nretention_days = -1\n",
        "[global.logging]\nretention_days = true\n",
        "[global.logging]\nretention_days = false\n",
        '[global.logging]\nretention_days = "14"\n',
        "[global.logging]\nretention_days = 14.0\n",
        "[global.usage]\nunknown_usage = true\n",
        '[global.usage]\ndirectory = "./data/usage"\n',
        "[global.attachment_archive]\nunknown_archive = true\n",
        '[global.attachment_archive]\ndirectory = ""\n',
        '[global.attachment_archive]\ndirectory = "   "\n',
        "[global.memory]\nunknown_memory = true\n",
        "[global.media_hosting]\nunknown_host = true\n",
        "[global.economy]\nunknown_economy = true\n",
        '[global.emojis]\nunknown_emoji = "x"\n',
        "[global.reply]\nstreaming_enabled = false\n",
        "[global.reply]\nanswer_streaming_enabled = false\n",
        "[global.reply]\nslow_model_blind_test_enabled = true\n",
        "[global.reply]\nbanned_user_ids = [123]\n",
        '[global.reply]\nbanned_user_notice = ""\n',
        '[global.reply]\nbanned_user_notice = "   "\n',
        '[global.reply]\nbanned_user_notice = """\n   \n"""\n',
        '[global.reply]\ntemp_banned_user_notice = ""\n',
        '[global.reply]\ntemp_banned_user_notice = "   "\n',
        '[global.models]\nunknown_tier = "x"\n',
        '[global.models]\nimage = "   "\n',
        '[global.models]\ntriage = { name = "gemini-3.5-flash-lite", effort = "minimal", extra = 1 }\n',
        "[global.models.slow]\nunknown_slow = true\n",
        "[global.models.slow]\ncandidates = []\n",
        '[global.models.slow]\ncandidates = [{ name = "gemini-4-neon", effort = "low" }, { name = "gemini-4-neon", effort = "medium" }]\n',
        '[global.models.slow]\ncandidates = [{ name = "gemini-4-neon", effort = "low", weight = 1 }, { name = "gemini-4-neon", effort = "medium", weight = 0 }]\n',
        '[global.models.slow]\ncandidates = [{ name = "gemini-4-neon", effort = "minimal" }]\n',
        '[global.models.slow]\ncandidates = [{ name = "gemini-4-neon", effort = "low", weight = 10 }, { name = "gemini-4-hydrogen", effort = "medium", weight = -1 }]\n',
        '[global.models.slow]\ncandidates = [{ name = "gemini-4-neon", effort = "low", weight = nan }]\n',
        '[global.models.slow]\ncandidates = [{ name = "gemini-4-neon", effort = "low", weight = inf }]\n',
        '[global.models.slow]\ncandidates = [{ name = "gemini-4-neon", effort = "low", weight = -inf }]\n',
        '[global.models.slow]\ncandidates = [{ name = "gemini-4-neon", effort = "low", weight = 0 }]\n',
        '[global.models.slow]\ncandidates = [{ name = "gemini-4-neon", effort = "low", weight = 0 }, { name = "gemini-4-hydrogen", effort = "medium", weight = 0.0 }]\n',
        '[global.models.slow]\ndisplay_name = "line1\\nline2"\n',
        '[global.models.slow]\nshow_effort = "false"\n',
        "[global.models.slow]\nshow_effort = 1\n",
        "[global.models.slow.users.123456789012345678]\nunknown_user_key = true\n",
        '[global.models.slow.users.0]\ndisplay_name = "x"\n',
        '[global.models.slow.users."-1"]\ndisplay_name = "x"\n',
        '[global.models.slow.users.abc]\ndisplay_name = "x"\n',
        '[global.models.slow.users.0123]\ndisplay_name = "x"\n',
        '[global.models.slow.users."+123"]\ndisplay_name = "x"\n',
        '[global.models.slow.users."123 456"]\ndisplay_name = "x"\n',
        '[global.models.slow.users."١٢٣"]\ndisplay_name = "x"\n',
        '[global.models.slow.users.123456789012345678]\ndisplay_name = "line1\\nline2"\n',
        '[global.models.slow.users.123456789012345678]\ndisplay_name = "line1\\rline2"\n',
        '[global.models.slow.users.123456789012345678]\nshow_effort = "true"\n',
        "[global.models.slow.users.123456789012345678]\nshow_effort = 1\n",
        '[global.models.slow.users.123456789012345678]\nmax_effort = "minimal"\n',
        '[global.models.slow.users.123456789012345678]\nmax_effort = "xhigh"\n',
        "[global.models.slow.users.123456789012345678]\ncandidates = []\n",
        '[global.models.slow.users.123456789012345678]\ncandidates = [{ name = "gemini-4-neon", effort = "low" }, { name = "gemini-4-neon", effort = "high" }]\n',
        '[global.models.slow.users.123456789012345678]\ncandidates = [{ name = "gemini-4-neon", effort = "low", weight = 0 }]\n',
        "[server]\nunknown_server = true\n",
        "[server.auto_expand]\nbilibili = true\n",
    ],
    ids=[
        "root",
        "global",
        "bot",
        "persona-extra",
        "persona-multiline",
        "logging",
        "logging-negative-retention-days",
        "logging-bool-true-retention-days",
        "logging-bool-false-retention-days",
        "logging-str-retention-days",
        "logging-float-retention-days",
        "usage",
        "usage-removed-directory",
        "attachment-archive-extra",
        "attachment-archive-empty-dir",
        "attachment-archive-blank-dir",
        "memory",
        "media-hosting",
        "economy",
        "emojis",
        "removed-streaming-enabled",
        "reply",
        "removed-blind-test-flag",
        "removed-banned-user-ids",
        "reply-ban-notice-empty",
        "reply-ban-notice-spaces",
        "reply-ban-notice-multiline-blank",
        "reply-temp-ban-notice-empty",
        "reply-temp-ban-notice-spaces",
        "models-extra",
        "models-blank-name",
        "reasoning-model-extra",
        "slow-extra",
        "slow-empty-candidates",
        "slow-duplicate-candidates",
        "slow-duplicate-candidate-with-zero-weight",
        "slow-invalid-effort",
        "slow-negative-weight",
        "slow-nan-weight",
        "slow-inf-weight",
        "slow-neg-inf-weight",
        "slow-single-zero-weight",
        "slow-all-zero-weights",
        "slow-multiline-display-name",
        "slow-str-show-effort",
        "slow-int-show-effort",
        "slow-user-extra",
        "slow-user-zero-id",
        "slow-user-negative-id",
        "slow-user-non-digit-id",
        "slow-user-leading-zero-id",
        "slow-user-plus-sign-id",
        "slow-user-space-id",
        "slow-user-unicode-digit-id",
        "slow-user-multiline-lf-display-name",
        "slow-user-multiline-cr-display-name",
        "slow-user-str-show-effort",
        "slow-user-int-show-effort",
        "slow-user-invalid-max-effort-minimal",
        "slow-user-invalid-max-effort-xhigh",
        "slow-user-empty-candidates",
        "slow-user-duplicate-candidates",
        "slow-user-zero-weight-candidates",
        "server",
        "auto-expand",
    ],
)
def test_unknown_keys_fail_fast_at_every_nesting_level(tmp_path: Path, bad_toml: str) -> None:
    """Every config model forbids extra keys so typos fail at load rather than silently."""
    bad_file = tmp_path / "bad.toml"
    bad_file.write_text(data=bad_toml, encoding="utf-8")

    with pytest.raises(ValidationError):
        load_bot_config(local_path=bad_file)


def test_slow_candidates_parse_optional_weights(tmp_path: Path) -> None:
    """Slow candidate weights default to 1.0 and accept integers, floats, and zero alongside active entries."""
    override = tmp_path / "weights.toml"
    override.write_text(
        data=(
            "[global.models.slow]\n"
            "candidates = [\n"
            '  { name = "gemini-4-parked", effort = "low", weight = 0 },\n'
            '  { name = "gemini-4-neon", effort = "low", weight = 70 },\n'
            '  { name = "gemini-4-hydrogen", effort = "medium", weight = 0.3 },\n'
            '  { name = "gemini-4-default", effort = "high" },\n'
            "]\n"
        ),
        encoding="utf-8",
    )

    config = load_bot_config(local_path=override)

    assert [(c.name, c.effort, c.weight) for c in config.global_config.models.slow.candidates] == [
        ("gemini-4-parked", "low", 0.0),
        ("gemini-4-neon", "low", 70.0),
        ("gemini-4-hydrogen", "medium", 0.3),
        ("gemini-4-default", "high", 1.0),
    ]


def test_explicit_missing_local_path_falls_back_to_packaged_defaults(tmp_path: Path) -> None:
    """Passing a non-existent `local_path` returns the packaged defaults cleanly."""
    config = load_bot_config(local_path=tmp_path / "missing.toml")

    assert config.global_config.bot.activity == "Discord"
    assert config.server.auto_expand.twitter is True


def test_llm_config_combines_env_credentials_with_toml_reply_switches(
    bot_config_isolated: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`LLMConfig()` loads API credentials from env and switches from `[global.reply]`."""
    monkeypatch.setenv(name="OPENAI_BASE_URL", value="http://localhost:4000/v1")
    monkeypatch.setenv(name="OPENAI_API_KEY", value="sk-test")
    monkeypatch.setenv(name="GEMINI_API_KEY", value="AIza-test")
    bot_config_isolated.write_text(
        data=("[global.reply]\nfile_api_enabled = false\nfeedback_enabled = false\n"),
        encoding="utf-8",
    )
    clear_bot_config_cache()

    loaded = LLMConfig()
    assert loaded.base_url == "http://localhost:4000/v1"
    assert loaded.api_key == "sk-test"
    assert loaded.gemini_api_key == "AIza-test"
    assert loaded.file_api_enabled is False
    assert loaded.feedback_enabled is False

    # Explicit kwargs override both env and TOML, while `model_construct` stays pure static.
    overridden = LLMConfig(api_key="explicit", feedback_enabled=True)
    assert overridden.api_key == "explicit"
    assert overridden.feedback_enabled is True
    assert overridden.file_api_enabled is False

    constructed = LLMConfig.model_construct()
    assert constructed.api_key == ""
    assert constructed.feedback_enabled is True
    assert constructed.file_api_enabled is True


def test_operational_consumers_read_local_config_overrides(
    bot_config_isolated: Path, tmp_path: Path
) -> None:
    """Media hosting, economy, and usage consumers reflect local `config.toml` overrides."""
    serve_dir = tmp_path / "media"
    serve_dir.mkdir()
    bot_config_isolated.write_text(
        data=(
            "[global.usage]\nenabled = false\n\n"
            f'[global.media_hosting]\nbase_url = "https://media.example"\nserve_dir = "{serve_dir}"\n\n'
            "[global.economy]\nallow_central_bank_self_approval = true\n"
        ),
        encoding="utf-8",
    )
    clear_bot_config_cache()

    planner = build_media_delivery_planner()
    assert planner.media_hosting.config.available is True
    assert planner.media_hosting.config.serve_dir == str(serve_dir)

    bot = stub_bot()
    cleanup_cog = MediaCleanupCogs(bot=bot)
    assert cleanup_cog.media_hosting.config.available is True

    economy_cog = EconomyCogs(bot=bot)
    assert economy_cog.economy_config.allow_central_bank_self_approval is True

    assert UsageRecorder().config.enabled is False


def test_restriction_notices_strip_toml_multiline_outer_newlines_and_reject_blank(
    bot_config_isolated: Path,
) -> None:
    """Multiline TOML restriction notices strip outer newlines and reject blank values."""
    bot_config_isolated.write_text(
        data=(
            "[global.reply]\n"
            'banned_user_notice = """\n'
            "好了啦下去 你已經被永久禁止使用機器人功能\n"
            "\n"
            "-# 原因: {reason}\n"
            '"""\n'
            'temp_banned_user_notice = """\n'
            "好了啦下去 你已被暫時禁止使用機器人功能\n"
            "\n"
            "-# 原因: {reason}\n"
            "-# 還剩 {remaining}\n"
            '"""\n'
        ),
        encoding="utf-8",
    )
    clear_bot_config_cache()

    config = load_bot_config()
    assert (
        config.global_config.reply.banned_user_notice
        == "好了啦下去 你已經被永久禁止使用機器人功能\n\n-# 原因: {reason}"
    )
    assert (
        config.global_config.reply.temp_banned_user_notice
        == "好了啦下去 你已被暫時禁止使用機器人功能\n\n-# 原因: {reason}\n-# 還剩 {remaining}"
    )

    llm_config = LLMConfig()
    assert llm_config.banned_user_notice == config.global_config.reply.banned_user_notice
    assert llm_config.temp_banned_user_notice == config.global_config.reply.temp_banned_user_notice

    with pytest.raises(ValidationError):
        LLMConfig(banned_user_notice="   \n  ")
    with pytest.raises(ValidationError):
        LLMConfig(temp_banned_user_notice="   \n  ")


def test_feedback_context_and_cooldown_config_defaults_overrides_and_validation(
    bot_config_isolated: Path,
) -> None:
    """`feedback_context_enabled` and `[global.reply.cooldown]` load defaults, strip multiline notices, and validate."""
    default_config = load_bot_config()
    reply = default_config.global_config.reply
    assert reply.feedback_context_enabled is True
    assert reply.triage_tool_selection_enabled is False
    assert reply.cooldown == CooldownConfig(
        enabled=True,
        button_spam_seconds=600,
        window_hours=720,
        durations_seconds=[600, 86400],
        auto_ban_after_ladder=True,
        notice="下去冷靜冷靜 冷靜時間還沒到\n\n-# 原因: {reason}\n-# 還剩 {remaining}",
    )

    default_llm = LLMConfig()
    assert default_llm.feedback_context_enabled is True
    assert default_llm.triage_tool_selection_enabled is False
    assert default_llm.cooldown == reply.cooldown

    bot_config_isolated.write_text(
        data=(
            "[global.reply]\n"
            "feedback_context_enabled = false\n"
            "triage_tool_selection_enabled = true\n"
            "\n"
            "[global.reply.cooldown]\n"
            "enabled = false\n"
            "button_spam_seconds = 120\n"
            "window_hours = 0\n"
            "durations_seconds = [60]\n"
            "auto_ban_after_ladder = false\n"
            'notice = """\n'
            "先冷靜一下\n"
            "\n"
            "-# 還剩 {remaining}\n"
            '"""\n'
        ),
        encoding="utf-8",
    )
    clear_bot_config_cache()

    overridden = load_bot_config().global_config.reply
    assert overridden.feedback_context_enabled is False
    assert overridden.triage_tool_selection_enabled is True
    assert overridden.cooldown == CooldownConfig(
        enabled=False,
        button_spam_seconds=120,
        window_hours=0,
        durations_seconds=[60],
        auto_ban_after_ladder=False,
        notice="先冷靜一下\n\n-# 還剩 {remaining}",
    )

    llm_overridden = LLMConfig()
    assert llm_overridden.feedback_context_enabled is False
    assert llm_overridden.triage_tool_selection_enabled is True
    assert llm_overridden.cooldown == overridden.cooldown

    for bad_kwargs in (
        {"button_spam_seconds": 0},
        {"button_spam_seconds": -10},
        {"button_spam_seconds": True},
        {"button_spam_seconds": False},
        {"window_hours": -1},
        {"window_hours": True},
        {"window_hours": 1.5},
        {"durations_seconds": []},
        {"durations_seconds": [600, 0]},
        {"durations_seconds": [600, -1]},
        {"durations_seconds": [True]},
        {"durations_seconds": 600},
        {"notice": ""},
        {"notice": "  \n  "},
        {"cooldown_seconds": 600},
    ):
        with pytest.raises(ValidationError):
            CooldownConfig.model_validate(obj=bad_kwargs)

    # The flat `[global.reply]` keys this table replaced are rejected rather than silently ignored.
    bot_config_isolated.write_text(
        data="[global.reply]\ncooldown_seconds = 600\n", encoding="utf-8"
    )
    clear_bot_config_cache()
    with pytest.raises(ValidationError):
        load_bot_config()


def test_slow_user_overrides_deep_merge_partial_inheritance_and_python_key_validation(
    tmp_path: Path,
) -> None:
    """`[global.models.slow.users.<id>]` merges cleanly on top of packaged defaults and rejects bad keys."""
    override = tmp_path / "user_overrides.toml"
    override.write_text(
        data=(
            "[global.models.slow]\n"
            'display_name = "Global Mask"\n'
            "show_effort = true\n\n"
            "[global.models.slow.users.123456789012345678]\n"
            'display_name = "  gemini-4-neon  "\n'
            "show_effort = false\n"
            'max_effort = "low"\n'
            "candidates = [\n"
            '  { name = "gemini-4-parked", effort = "high", weight = 0 },\n'
            '  { name = "gemini-4-hydrogen", effort = "medium", weight = 5 },\n'
            "]\n\n"
            '[global.models.slow.users."987654321098765432"]\n'
            'display_name = ""\n'
            'max_effort = "medium"\n'
        ),
        encoding="utf-8",
    )

    config = load_bot_config(local_path=override)
    slow = config.global_config.models.slow
    assert slow.display_name == "Global Mask"
    assert slow.show_effort is True
    # Packaged global candidates remain untouched when only `users` and top-level display fields override.
    assert [c.name for c in slow.candidates] == ["gemini-4-neon"]

    full_user = slow.users[123456789012345678]
    assert full_user.display_name == "gemini-4-neon"
    assert full_user.show_effort is False
    assert full_user.max_effort == "low"
    assert full_user.candidates is not None
    assert [(c.name, c.effort, c.weight) for c in full_user.candidates] == [
        ("gemini-4-parked", "high", 0.0),
        ("gemini-4-hydrogen", "medium", 5.0),
    ]

    partial_user = slow.users[987654321098765432]
    assert partial_user.display_name == ""
    assert partial_user.show_effort is None
    assert partial_user.max_effort == "medium"
    assert partial_user.candidates is None

    # Direct Python construction accepts positive int keys and rejects bools, non-positive ints, floats, and duplicates.
    valid_py = SlowModelsConfig(users={42: SlowUserOverrideConfig(max_effort="high")})
    assert valid_py.users[42].max_effort == "high"

    for bad_users in ({0: {}}, {-7: {}}, {True: {}}, {False: {}}, {1.5: {}}, {123: {}, "123": {}}):
        with pytest.raises(ValidationError):
            SlowModelsConfig.model_validate(obj={"users": bad_users})


def test_quota_config_defaults_all_field_per_user_overrides_and_validation(tmp_path: Path) -> None:
    """`[global.reply.quota]` exposes defaults, full per-user overrides, and strict validation."""
    default_quota = load_bot_config().global_config.reply.quota
    assert default_quota.enabled is False
    assert default_quota.window_hours == 20.0
    assert default_quota.window_mode == "anchored"
    assert default_quota.max_cost_usd == 10.0
    assert default_quota.warning_threshold == 0.8
    assert default_quota.usage_footer_note == ""
    assert default_quota.notice == DEFAULT_QUOTA_NOTICE
    assert default_quota.users == {}

    inherited = default_quota.for_user(user_id=999)
    assert inherited.enabled is False
    assert inherited.window_hours == 20.0
    assert inherited.window_mode == "anchored"
    assert inherited.max_cost_usd == 10.0
    assert inherited.warning_threshold == 0.8
    assert inherited.usage_footer_note == ""
    assert inherited.notice == DEFAULT_QUOTA_NOTICE

    override = tmp_path / "quota_overrides.toml"
    override.write_text(
        data=(
            "[global.reply.quota]\n"
            "enabled = true\n"
            "window_hours = 12.5\n"
            'window_mode = "rolling"\n'
            "max_cost_usd = 5.0\n"
            "warning_threshold = 0.75\n"
            'usage_footer_note = "  Contact admin for more  "\n'
            'notice = """\n'
            "Global quota hit {remaining}\n"
            '"""\n\n'
            "[global.reply.quota.users.1010833712956592200]\n"
            "enabled = false\n"
            "window_hours = 48.0\n"
            'window_mode = "anchored"\n'
            "max_cost_usd = 100.0\n"
            "warning_threshold = 0.0\n"
            'usage_footer_note = ""\n'
            'notice = "Owner custom {reset_at} ({used_pct})"\n\n'
            '[global.reply.quota.users."222222222222222222"]\n'
            "max_cost_usd = 25.0\n"
        ),
        encoding="utf-8",
    )

    quota = load_bot_config(local_path=override).global_config.reply.quota
    assert quota.usage_footer_note == "Contact admin for more"
    assert quota.notice == "Global quota hit {remaining}"

    full_policy = quota.for_user(user_id=1010833712956592200)
    assert full_policy.enabled is False
    assert full_policy.window_hours == 48.0
    assert full_policy.window_mode == "anchored"
    assert full_policy.max_cost_usd == 100.0
    assert full_policy.warning_threshold == 0.0
    assert full_policy.usage_footer_note == ""
    assert full_policy.notice == "Owner custom {reset_at} ({used_pct})"

    partial_policy = quota.for_user(user_id=222222222222222222)
    assert partial_policy.enabled is True
    assert partial_policy.window_hours == 12.5
    assert partial_policy.window_mode == "rolling"
    assert partial_policy.max_cost_usd == 25.0
    assert partial_policy.warning_threshold == 0.75
    assert partial_policy.usage_footer_note == "Contact admin for more"
    assert partial_policy.notice == "Global quota hit {remaining}"

    for bad_kwargs in (
        {"enabled": "yes"},
        {"enabled": 1},
        {"window_hours": 0},
        {"window_hours": -2.0},
        {"window_hours": True},
        {"window_hours": float("nan")},
        {"window_hours": float("inf")},
        {"window_mode": "sliding"},
        {"max_cost_usd": 0.0},
        {"max_cost_usd": -1.0},
        {"max_cost_usd": False},
        {"max_cost_usd": float("inf")},
        {"warning_threshold": -0.1},
        {"warning_threshold": 1.01},
        {"warning_threshold": True},
        {"warning_threshold": float("nan")},
        {"usage_footer_note": "line1\nline2"},
        {"notice": "   \n  "},
        {"unknown_key": 1},
        {"users": {0: {}}},
        {"users": {-1: {}}},
        {"users": {True: {}}},
        {"users": {"0123": {}}},
        {"users": {123: {}, "123": {}}},
    ):
        with pytest.raises(ValidationError):
            QuotaConfig.model_validate(obj=bad_kwargs)

    for bad_user_override in (
        {"enabled": 1},
        {"window_hours": 0.0},
        {"window_hours": True},
        {"window_mode": "fixed"},
        {"max_cost_usd": -5.0},
        {"warning_threshold": 1.5},
        {"warning_threshold": False},
        {"usage_footer_note": "a\nb"},
        {"notice": "  "},
        {"extra_key": True},
    ):
        with pytest.raises(ValidationError):
            QuotaUserOverrideConfig.model_validate(obj=bad_user_override)


def test_load_bot_config_hot_reloads_and_preserves_last_good_config_on_error(
    bot_config_isolated: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`load_bot_config()` hot-reloads on disk edits and keeps last good config on malformed edits."""
    first = load_bot_config()
    assert first.global_config.reply.quota.enabled is False

    # Creating `./data/config.toml` triggers a hot-reload without clearing the cache.
    bot_config_isolated.write_text(
        data="[global.reply.quota]\nenabled = true\nmax_cost_usd = 12.5\n", encoding="utf-8"
    )
    second = load_bot_config()
    assert second.global_config.reply.quota.enabled is True
    assert second.global_config.reply.quota.max_cost_usd == 12.5
    # Unchanged file returns the exact cached instance.
    assert load_bot_config() is second

    # Updating the file with a bumped mtime/content hot-reloads new values.
    bot_config_isolated.write_text(
        data="[global.reply.quota]\nenabled = true\nmax_cost_usd = 25.0\n", encoding="utf-8"
    )
    st = bot_config_isolated.stat()
    os.utime(path=bot_config_isolated, ns=(st.st_atime_ns, st.st_mtime_ns + 1_000_000))
    third = load_bot_config()
    assert third.global_config.reply.quota.max_cost_usd == 25.0

    # Malformed TOML while a valid config is cached warns and keeps serving `third`.
    warnings: list[str] = []
    monkeypatch.setattr(
        "discordbot.typings.config.logfire.warn",
        lambda message, **_kwargs: warnings.append(message),
    )
    bot_config_isolated.write_text(data="[global.reply.quota\nbroken =", encoding="utf-8")
    st = bot_config_isolated.stat()
    os.utime(path=bot_config_isolated, ns=(st.st_atime_ns, st.st_mtime_ns + 2_000_000))
    after_bad_toml = load_bot_config()
    assert after_bad_toml is third
    assert len(warnings) == 1
    # Re-reading the same broken file does not spam warnings until the file changes again.
    assert load_bot_config() is third
    assert len(warnings) == 1

    # Validation errors on hot-reload also keep serving the last good config.
    bot_config_isolated.write_text(
        data="[global.reply.quota]\nmax_cost_usd = -5.0\n", encoding="utf-8"
    )
    st = bot_config_isolated.stat()
    os.utime(path=bot_config_isolated, ns=(st.st_atime_ns, st.st_mtime_ns + 3_000_000))
    assert load_bot_config() is third
    assert len(warnings) == 2

    # Fixing the file recovers and hot-reloads the new valid config.
    bot_config_isolated.write_text(
        data="[global.reply.quota]\nenabled = true\nmax_cost_usd = 30.0\n", encoding="utf-8"
    )
    st = bot_config_isolated.stat()
    os.utime(path=bot_config_isolated, ns=(st.st_atime_ns, st.st_mtime_ns + 4_000_000))
    recovered = load_bot_config()
    assert recovered.global_config.reply.quota.max_cost_usd == 30.0

    # Removing the local override file reverts to packaged defaults.
    bot_config_isolated.unlink()
    reverted = load_bot_config()
    assert reverted.global_config.reply.quota.enabled is False

    # Initial load (cache cleared) still raises on malformed TOML instead of swallowing startup errors.
    bot_config_isolated.write_text(data="[global.reply.quota\nbroken =", encoding="utf-8")
    clear_bot_config_cache()
    with pytest.raises(tomllib.TOMLDecodeError):
        load_bot_config()

    # Setting `DISCORDBOT_LOCAL_CONFIG_DISABLED=1` ignores the local file completely.
    monkeypatch.setenv(name="DISCORDBOT_LOCAL_CONFIG_DISABLED", value="1")
    disabled_local = load_bot_config()
    assert disabled_local.global_config.reply.quota.enabled is False


def test_persona_reference_image_loader_formats_and_caching(
    bot_config_isolated: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`load_persona_reference_image` validates JPEG/PNG/WebP and caches by `(path, mtime, size)`."""
    warnings: list[str] = []
    monkeypatch.setattr(
        "discordbot.typings.config.logfire.warn",
        lambda message, **_kwargs: warnings.append(message),
    )

    # Blank default returns None silently with no warning.
    assert load_persona_reference_image() is None
    assert warnings == []

    # JPEG, PNG, and WebP payloads resolve their real MIME types.
    jpeg_bytes = b"\xff\xd8\xff\xe0" + b"jpeg-body"
    png_bytes = b"\x89PNG\r\n\x1a\n" + b"png-body"
    webp_bytes = b"RIFF\x10\x00\x00\x00WEBP" + b"webp-body"
    for filename, payload, expected_mime in (
        ("ref.jpg", jpeg_bytes, "image/jpeg"),
        ("ref.png", png_bytes, "image/png"),
        ("ref.webp", webp_bytes, "image/webp"),
    ):
        asset = tmp_path / filename
        asset.write_bytes(data=payload)
        loaded = load_persona_reference_image(reference_image=asset)
        assert loaded is not None
        assert loaded.data == payload
        assert loaded.mime_type == expected_mime
    assert warnings == []

    # Reads from `[global.persona].reference_image` and caches by `(path, mtime_ns, size)`.
    sheet = tmp_path / "turnaround.jpg"
    sheet.write_bytes(data=jpeg_bytes)
    bot_config_isolated.write_text(
        data=f'[global.persona]\nreference_image = "  {sheet}  "\n', encoding="utf-8"
    )
    first = load_persona_reference_image()
    second = load_persona_reference_image()
    assert first is not None
    assert second is first

    # Replacing the file invalidates the cache on size or mtime change.
    updated_bytes = b"\xff\xd8\xff\xe0" + b"updated-jpeg-body"
    sheet.write_bytes(data=updated_bytes)
    st = sheet.stat()
    os.utime(path=sheet, ns=(st.st_atime_ns, st.st_mtime_ns + 2_000_000))
    third = load_persona_reference_image()
    assert third is not None
    assert third is not first
    assert third.data == updated_bytes

    clear_persona_reference_cache()
    reloaded = load_persona_reference_image()
    assert reloaded is not None
    assert reloaded is not third
    assert reloaded.data == updated_bytes


def test_persona_reference_image_loader_degrades_gracefully(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Missing, directory, unreadable, or unsupported persona assets warn and degrade to None."""
    warnings: list[str] = []
    monkeypatch.setattr(
        "discordbot.typings.config.logfire.warn",
        lambda message, **_kwargs: warnings.append(message),
    )

    # Missing path degrades to None at warn and never creates missing parent directories.
    missing = tmp_path / "never_created" / "missing.jpg"
    assert load_persona_reference_image(reference_image=missing) is None
    assert not missing.parent.exists()
    assert len(warnings) == 1

    # Directory path degrades cleanly.
    assert load_persona_reference_image(reference_image=tmp_path) is None
    assert len(warnings) == 2

    # Unsupported format (GIF / empty) degrades cleanly.
    gif = tmp_path / "anim.gif"
    gif.write_bytes(data=b"GIF89a" + b"body")
    assert load_persona_reference_image(reference_image=gif) is None
    assert len(warnings) == 3

    empty = tmp_path / "empty.jpg"
    empty.write_bytes(data=b"")
    assert load_persona_reference_image(reference_image=empty) is None
    assert len(warnings) == 4

    # Read errors (`OSError`) degrade cleanly.
    sheet = tmp_path / "turnaround.jpg"
    sheet.write_bytes(data=b"\xff\xd8\xff\xe0" + b"jpeg-body")

    def _fail_read(_self: Path) -> bytes:
        raise PermissionError("denied")

    clear_persona_reference_cache()
    monkeypatch.setattr(Path, "read_bytes", _fail_read)
    assert load_persona_reference_image(reference_image=sheet) is None
    assert len(warnings) == 5
