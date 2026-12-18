"""Tests for the public self-only `/usage` slash command and embed rendering."""

import os
from pathlib import Path
from datetime import datetime, timedelta
from unittest.mock import MagicMock

import pytest
from nextcord import Embed

from discordbot.cogs.usage.cog import (
    UsageCogs,
    setup,
    build_usage_embed,
    format_window_hours,
    render_progress_bar,
    format_compact_tokens,
)
from discordbot.typings.config import QuotaWindowMode, QuotaProgressBarStyle
from discordbot.utils.ai_quota import (
    QuotaStatus,
    UserQuotaWindowRow,
    ensure_anchored_window_started,
)
from discordbot.utils.timezone import TAIWAN_TIMEZONE, database_now
from discordbot.utils.sqlite_config import open_reply_session
from discordbot.cogs.gen_reply.feedback_store import ReplyTurnRow

from tests.helpers.casting import as_bot, as_interaction
from tests.helpers.discord_mocks import FakeUser, FakeInteraction, stub_bot


def _write_toml(path: Path, body: str) -> None:
    """Writes `body` to `path` with a strictly newer mtime so hot-reload always detects it."""
    prev_mtime = path.stat().st_mtime_ns if path.exists() else 0
    path.write_text(data=body, encoding="utf-8")
    st = path.stat()
    if st.st_mtime_ns <= prev_mtime:
        os.utime(path=path, ns=(st.st_atime_ns, prev_mtime + 1_000_000))


def _make_status(  # noqa: PLR0913 -- optional knobs for deterministic QuotaStatus test fixtures
    enabled: bool = True,
    window_mode: QuotaWindowMode = "anchored",
    window_hours: float = 20.0,
    max_cost_usd: float = 10.0,
    warning_threshold: float = 0.8,
    progress_bar_style: QuotaProgressBarStyle = "line",
    usage_footer_note: str = "",
    window_active: bool = True,
    used_cost_usd: float = 4.2,
    input_tokens: int = 12_000,
    output_tokens: int = 6_400,
    reset_at: datetime | None = None,
    exceeded: bool = False,
) -> QuotaStatus:
    """Builds a deterministic `QuotaStatus` fixture for embed unit tests."""
    return QuotaStatus(
        user_id=42,
        enabled=enabled,
        window_mode=window_mode,
        window_hours=window_hours,
        max_cost_usd=max_cost_usd,
        warning_threshold=warning_threshold,
        progress_bar_style=progress_bar_style,
        usage_footer_note=usage_footer_note,
        notice="notice",
        window_active=window_active,
        window_started_at=datetime(2026, 12, 20, 10, 0, tzinfo=TAIWAN_TIMEZONE)
        if window_active
        else None,
        used_cost_usd=used_cost_usd,
        remaining_cost_usd=max(0.0, max_cost_usd - used_cost_usd),
        used_ratio=used_cost_usd / max_cost_usd,
        turns_in_window=3 if window_active else 0,
        input_tokens_in_window=input_tokens,
        output_tokens_in_window=output_tokens,
        total_tokens_in_window=input_tokens + output_tokens,
        reset_at=reset_at,
        remaining_seconds=3600 if reset_at is not None else None,
        exceeded=exceeded,
    )


def _field_map(embed: Embed) -> dict[str, str]:
    """Maps embed field names to values for concise assertions."""
    return {str(f.name): str(f.value) for f in embed.fields}


def _all_embed_text(embed: Embed) -> str:
    """Concatenates all visible text of `embed` for leakage checks."""
    parts = [
        str(embed.title or ""),
        str(embed.description or ""),
        str(embed.author.name or ""),
        str(embed.footer.text or ""),
    ]
    for field in embed.fields:
        parts.extend((str(field.name or ""), str(field.value or "")))
    return "\n".join(parts)


def test_format_compact_tokens_and_window_hours() -> None:
    """Formats total token counts compactly and formats hour/minute durations cleanly."""
    assert format_compact_tokens(total_tokens=0) == "0"
    assert format_compact_tokens(total_tokens=842) == "842"
    assert format_compact_tokens(total_tokens=18_400) == "18.4k"
    assert format_compact_tokens(total_tokens=10_000) == "10k"
    assert format_compact_tokens(total_tokens=1_420_000) == "1.42M"
    assert format_compact_tokens(total_tokens=1_500_000_000) == "1.5B"

    assert format_window_hours(window_hours=20.0) == "20 小時"
    assert format_window_hours(window_hours=1.5) == "1.5 小時"
    assert format_window_hours(window_hours=0.5) == "30 分鐘"


def test_render_progress_bar_supports_line_and_blocks_styles() -> None:
    """Renders 12-slot bars in both styles and avoids falsely showing 100% before exhaustion."""
    assert render_progress_bar(used_ratio=0.42, style="line") == "━━━━━─────── 42%"
    assert render_progress_bar(used_ratio=0.42, style="blocks") == "█████░░░░░░░ 42%"
    assert render_progress_bar(used_ratio=0.0, style="line") == "──────────── 0%"
    assert (
        render_progress_bar(used_ratio=0.996, style="line", exceeded=False) == "━━━━━━━━━━━─ 99%"
    )
    assert (
        render_progress_bar(used_ratio=1.2, style="blocks", exceeded=True) == "████████████ 100%"
    )


def test_build_usage_embed_anchored_and_disabled_states_without_usd() -> None:
    """Verifies disabled, anchored inactive, active normal, and active warning states."""
    reset_at = datetime(2026, 12, 21, 6, 0, tzinfo=TAIWAN_TIMEZONE)
    unix = int(reset_at.timestamp())

    # 1. Disabled / unlimited (footer note suppressed when disabled).
    disabled = build_usage_embed(
        status=_make_status(
            enabled=False, used_cost_usd=3.75, max_cost_usd=10.0, usage_footer_note="should hide"
        ),
        display_name="Wei",
        avatar_url="https://example.test/wei.png",
    )
    assert disabled.color is not None
    assert disabled.color.value == 0x949BA4
    assert disabled.author.name == "Wei 的 AI 額度"
    assert disabled.description == "目前沒有啟用 AI 用量上限"
    assert _field_map(embed=disabled) == {"額度狀態": "無限制，盡情跟破貓聊吧"}
    assert disabled.footer.text is None
    assert "3.75" not in _all_embed_text(embed=disabled)
    assert "$" not in _all_embed_text(embed=disabled)

    # 2. Anchored inactive (0%).
    inactive = build_usage_embed(
        status=_make_status(
            window_active=False, used_cost_usd=0.0, input_tokens=0, output_tokens=0, reset_at=None
        ),
        display_name="Wei",
    )
    assert inactive.color is not None
    assert inactive.color.value == 0x5865F2
    assert "──────────── 0%" in str(inactive.description)
    assert "已用 0% · 剩餘 100%" in str(inactive.description)
    assert _field_map(embed=inactive) == {
        "輪次狀態": "尚未開始，下次與破貓互動起算 20 小時",
        "本輪消耗": "0 tokens",
    }

    # 3. Anchored active normal (< warning_threshold).
    normal = build_usage_embed(
        status=_make_status(
            used_cost_usd=4.2,
            max_cost_usd=10.0,
            input_tokens=12_000,
            output_tokens=6_400,
            reset_at=reset_at,
        ),
        display_name="Wei",
    )
    assert normal.color is not None
    assert normal.color.value == 0x23A55A
    assert "━━━━━─────── 42%" in str(normal.description)
    assert "已用 42% · 剩餘 58%" in str(normal.description)
    assert "(快用完囉)" not in str(normal.description)
    assert _field_map(embed=normal) == {
        "重置時間": f"<t:{unix}:t> (<t:{unix}:R>)",
        "計算方式": "20 小時起始計時",
        "本輪消耗": "18.4k tokens",
    }
    assert "12,000" not in _all_embed_text(embed=normal)
    assert "4.2" not in _all_embed_text(embed=normal)
    assert "10.0" not in _all_embed_text(embed=normal)

    # 4. Anchored active warning (>= warning_threshold, < 100%, blocks style + custom footer).
    warning = build_usage_embed(
        status=_make_status(
            used_cost_usd=8.5,
            max_cost_usd=10.0,
            warning_threshold=0.8,
            progress_bar_style="blocks",
            usage_footer_note="  額度不夠用可找管理員調整  ",
            input_tokens=1_000_000,
            output_tokens=420_000,
            reset_at=reset_at,
        ),
        display_name="Wei",
    )
    assert warning.color is not None
    assert warning.color.value == 0xF0B232
    assert "██████████░░ 85%" in str(warning.description)
    assert "已用 85% · 剩餘 15% (快用完囉)" in str(warning.description)
    assert _field_map(embed=warning)["本輪消耗"] == "1.42M tokens"
    assert warning.footer.text == "額度不夠用可找管理員調整"
    assert "8.5" not in _all_embed_text(embed=warning)


def test_build_usage_embed_exhausted_and_rolling_states() -> None:
    """Verifies exhausted (100%) and rolling active (populated and empty) states."""
    reset_at = datetime(2026, 12, 21, 6, 0, tzinfo=TAIWAN_TIMEZONE)
    unix = int(reset_at.timestamp())

    # 5. Exhausted (>= 100%, anchored or rolling).
    exhausted = build_usage_embed(
        status=_make_status(
            window_mode="rolling",
            used_cost_usd=10.5,
            max_cost_usd=10.0,
            exceeded=True,
            reset_at=reset_at,
        ),
        display_name="Wei",
    )
    assert exhausted.color is not None
    assert exhausted.color.value == 0xDA373C
    assert "━━━━━━━━━━━━ 100%" in str(exhausted.description)
    assert "已用 100% · 本輪額度已用完" in str(exhausted.description)
    assert _field_map(embed=exhausted) == {
        "預計恢復": f"<t:{unix}:t> (<t:{unix}:R>)",
        "計算方式": "過去 20 小時滾動累計",
        "本輪消耗": "18.4k tokens",
    }

    # 6. Rolling active (< 100%, with and without turns).
    rolling_active = build_usage_embed(
        status=_make_status(
            window_mode="rolling",
            used_cost_usd=2.5,
            max_cost_usd=10.0,
            input_tokens=500,
            output_tokens=342,
            reset_at=reset_at,
        ),
        display_name="Wei",
    )
    assert rolling_active.color is not None
    assert rolling_active.color.value == 0x00A8FC
    assert "已用 25% · 剩餘 75%" in str(rolling_active.description)
    assert _field_map(embed=rolling_active) == {
        "釋放預估": f"最早一筆將於 <t:{unix}:R> 開始釋放",
        "計算方式": "過去 20 小時滾動累計",
        "本輪消耗": "842 tokens",
    }

    rolling_empty = build_usage_embed(
        status=_make_status(
            window_mode="rolling",
            window_active=False,
            used_cost_usd=0.0,
            max_cost_usd=10.0,
            input_tokens=0,
            output_tokens=0,
            reset_at=None,
        ),
        display_name="Wei",
    )
    assert rolling_empty.color is not None
    assert rolling_empty.color.value == 0x00A8FC
    assert _field_map(embed=rolling_empty)["釋放預估"] == "目前無累計消耗"


async def test_usage_slash_command_is_public_read_only_and_uses_live_config(
    bot_config_isolated: Path,
) -> None:
    """`/usage` responds publicly with a static embed, reads live DB/config, and writes no anchor."""
    user_id = 8801
    _write_toml(
        path=bot_config_isolated,
        body=(
            "[global.reply.quota]\n"
            "enabled = true\n"
            "window_hours = 20.0\n"
            'window_mode = "anchored"\n'
            "max_cost_usd = 10.0\n"
            'progress_bar_style = "blocks"\n'
            'usage_footer_note = "有需要請聯絡管理員"\n'
        ),
    )

    cog = UsageCogs(bot=stub_bot())
    # Before any AI turn, `/usage` must show inactive 0% and NEVER create a `user_quota_window` row.
    ix_inactive = FakeInteraction(
        user=FakeUser(user_id=user_id, display_name="Momo"), slash_command=True
    )
    await UsageCogs.usage.callback(cog, as_interaction(fake=ix_inactive))
    assert ix_inactive.response.deferred is True
    assert ix_inactive.response.deferred_ephemeral is False
    assert len(ix_inactive.followup.sent) == 1
    payload = ix_inactive.followup.sent[0]
    assert payload.get("ephemeral", False) is False
    assert "view" not in payload
    embed = payload["embed"]
    assert isinstance(embed, Embed)
    assert embed.author.name == "Momo 的 AI 額度"
    assert embed.color is not None
    assert embed.color.value == 0x5865F2
    assert "░░░░░░░░░░░░ 0%" in str(embed.description)
    assert embed.footer.text == "有需要請聯絡管理員"

    async with open_reply_session() as session:
        assert await session.get(UserQuotaWindowRow, user_id) is None

    # After an active window + spend, `/usage` reflects live spend and total tokens without USD.
    now = database_now()
    await ensure_anchored_window_started(user_id=user_id, now=now - timedelta(hours=2))
    async with open_reply_session() as session, session.begin():
        session.add(
            instance=ReplyTurnRow(
                reply_message_id=9901,
                source_message_id=9902,
                guild_id=1,
                channel_id=2,
                author_id=user_id,
                surface="gateway",
                route="QA",
                model="gemini-4-neon",
                effort="low",
                backend="responses",
                question="hi",
                answer="hello",
                cost_usd=4.2,
                input_tokens=15_000,
                output_tokens=3_400,
                created_at=now - timedelta(minutes=10),
            )
        )

    ix_active = FakeInteraction(
        user=FakeUser(user_id=user_id, display_name="Momo"), slash_command=True
    )
    await UsageCogs.usage.callback(cog, as_interaction(fake=ix_active))
    active_embed = ix_active.followup.sent[0]["embed"]
    assert isinstance(active_embed, Embed)
    assert active_embed.color is not None
    assert active_embed.color.value == 0x23A55A
    assert "█████░░░░░░░ 42%" in str(active_embed.description)
    assert _field_map(embed=active_embed)["本輪消耗"] == "18.4k tokens"
    assert "4.2" not in _all_embed_text(embed=active_embed)


def test_usage_setup_registers_cog(monkeypatch: pytest.MonkeyPatch) -> None:
    """`setup` upgrades `reply.db` and registers `UsageCogs` with `override=True`."""
    upgraded: list[str] = []

    def _record_upgrade(section: str) -> None:
        upgraded.append(section)

    monkeypatch.setattr("discordbot.cogs.usage.cog.ensure_database_upgraded", _record_upgrade)
    fake_bot = MagicMock()
    setup(bot=as_bot(fake=fake_bot))
    assert upgraded == ["reply"]
    fake_bot.add_cog.assert_called_once()
    registered = (
        fake_bot.add_cog.call_args.args[0]
        if fake_bot.add_cog.call_args.args
        else fake_bot.add_cog.call_args.kwargs["cog"]
    )
    assert isinstance(registered, UsageCogs)
    assert fake_bot.add_cog.call_args.kwargs["override"] is True
