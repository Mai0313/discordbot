"""Tests for the public self-only `/usage` Components V2 card and progress bar PNG."""

from io import BytesIO
import os
import json
from pathlib import Path
from datetime import datetime, timedelta
from unittest.mock import MagicMock

from PIL import Image, ImageFont
import pytest
from nextcord import File, MessageFlags
from nextcord.components import Section, Container, Separator, Thumbnail, TextDisplay, MediaGallery
from nextcord.webhook.async_ import handle_message_parameters

from discordbot.typings.media import USAGE_BAR_FILENAME
from discordbot.cogs.usage.cog import UsageCogs, setup, build_usage_message, format_window_hours
from discordbot.typings.config import QuotaWindowMode
from discordbot.utils.ai_quota import (
    QuotaStatus,
    UserQuotaWindowRow,
    used_percent,
    format_compact_tokens,
    ensure_anchored_window_started,
)
from discordbot.utils.timezone import TAIWAN_TIMEZONE, database_now
from discordbot.utils.sqlite_config import open_reply_session
from discordbot.cogs.usage.progress_bar import (
    PROGRESS_BAR_WIDTH,
    PROGRESS_BAR_HEIGHT,
    _load_bold_font,
    render_usage_progress_bar,
)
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
    usage_footer_note: str = "",
    window_active: bool = True,
    used_cost_usd: float = 4.2,
    input_tokens: int = 12_000,
    output_tokens: int = 6_400,
    reset_at: datetime | None = None,
    exceeded: bool = False,
) -> QuotaStatus:
    """Builds a deterministic `QuotaStatus` fixture for `/usage` unit tests."""
    return QuotaStatus(
        user_id=42,
        enabled=enabled,
        window_mode=window_mode,
        window_hours=window_hours,
        max_cost_usd=max_cost_usd,
        warning_threshold=warning_threshold,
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


def _all_container_text(container: Container) -> str:
    """Concatenates all `TextDisplay` contents inside `container` for leakage assertions."""
    texts: list[str] = []
    for item in container.components:
        if isinstance(item, TextDisplay):
            texts.append(item.content)
        elif isinstance(item, Section):
            texts.extend(sub.content for sub in item.components if isinstance(sub, TextDisplay))
    return "\n".join(texts)


def _pixel_rgb(png_bytes: bytes, x: int, y: int) -> tuple[int, int, int]:
    """Reads the RGB tuple at `(x, y)` from rendered PNG bytes."""
    with Image.open(fp=BytesIO(png_bytes)) as img:
        pixel = img.convert(mode="RGBA").getpixel(xy=(x, y))
    assert isinstance(pixel, tuple)
    return (int(pixel[0]), int(pixel[1]), int(pixel[2]))


def _close_rgb(actual: tuple[int, int, int], expected: tuple[int, int, int]) -> bool:
    """Checks whether two RGB pixels match within LANCZOS resampling tolerance."""
    return all(abs(a - b) <= 6 for a, b in zip(actual, expected, strict=True))


def test_format_compact_tokens_window_hours_and_used_percent() -> None:
    """Formats token totals, window labels, and clamped usage percentages cleanly."""
    assert format_compact_tokens(total_tokens=0) == "0"
    assert format_compact_tokens(total_tokens=842) == "842"
    assert format_compact_tokens(total_tokens=18_400) == "18.4k"
    assert format_compact_tokens(total_tokens=10_000) == "10k"
    assert format_compact_tokens(total_tokens=1_420_000) == "1.42M"
    assert format_compact_tokens(total_tokens=1_500_000_000) == "1.5B"

    assert format_window_hours(window_hours=20.0) == "20 小時"
    assert format_window_hours(window_hours=1.5) == "1.5 小時"
    assert format_window_hours(window_hours=0.5) == "30 分鐘"

    assert used_percent(used_ratio=-0.2, exceeded=False) == 0
    assert used_percent(used_ratio=0.0, exceeded=False) == 0
    assert used_percent(used_ratio=0.42, exceeded=False) == 42
    assert used_percent(used_ratio=0.996, exceeded=False) == 99
    assert used_percent(used_ratio=1.2, exceeded=True) == 100


def test_render_usage_progress_bar_png_dimensions_fill_and_colors(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Renders crisp 600x60 RGBA PNGs with empty 0% track, accurate fills, and font fallbacks."""
    track_rgb = (53, 55, 60)
    green_rgb = (35, 165, 90)
    amber_rgb = (240, 178, 50)
    red_rgb = (218, 55, 60)
    blue_rgb = (0, 168, 252)
    mid_y = PROGRESS_BAR_HEIGHT // 2

    # 0% renders a clean empty track with zero accent fill pixels.
    zero_png = render_usage_progress_bar(used_ratio=0.0, fill_color=0x23A55A, exceeded=False)
    assert zero_png.startswith(b"\x89PNG\r\n\x1a\n")
    with Image.open(fp=BytesIO(zero_png)) as img:
        assert img.size == (PROGRESS_BAR_WIDTH, PROGRESS_BAR_HEIGHT)
        assert img.mode == "RGBA"
    assert _close_rgb(actual=_pixel_rgb(png_bytes=zero_png, x=30, y=mid_y), expected=track_rgb)
    assert _close_rgb(actual=_pixel_rgb(png_bytes=zero_png, x=260, y=mid_y), expected=track_rgb)
    assert _close_rgb(actual=_pixel_rgb(png_bytes=zero_png, x=480, y=mid_y), expected=track_rgb)

    # 50% normal green fills left half and leaves right half empty track.
    half_png = render_usage_progress_bar(used_ratio=0.5, fill_color=0x23A55A, exceeded=False)
    assert _close_rgb(actual=_pixel_rgb(png_bytes=half_png, x=30, y=mid_y), expected=green_rgb)
    assert _close_rgb(actual=_pixel_rgb(png_bytes=half_png, x=480, y=mid_y), expected=track_rgb)

    # 85% warning amber fills past 80% and leaves far right as track.
    warn_png = render_usage_progress_bar(used_ratio=0.85, fill_color=0xF0B232, exceeded=False)
    assert _close_rgb(actual=_pixel_rgb(png_bytes=warn_png, x=30, y=mid_y), expected=amber_rgb)
    assert _close_rgb(actual=_pixel_rgb(png_bytes=warn_png, x=400, y=mid_y), expected=amber_rgb)
    assert _close_rgb(actual=_pixel_rgb(png_bytes=warn_png, x=480, y=mid_y), expected=track_rgb)

    # 100% / exceeded red fills the entire track end-to-end.
    full_png = render_usage_progress_bar(used_ratio=1.2, fill_color=0xDA373C, exceeded=True)
    assert _close_rgb(actual=_pixel_rgb(png_bytes=full_png, x=30, y=mid_y), expected=red_rgb)
    assert _close_rgb(actual=_pixel_rgb(png_bytes=full_png, x=480, y=mid_y), expected=red_rgb)

    # Rolling blue fills left side with #00A8FC.
    rolling_png = render_usage_progress_bar(used_ratio=0.35, fill_color=0x00A8FC, exceeded=False)
    assert _close_rgb(actual=_pixel_rgb(png_bytes=rolling_png, x=30, y=mid_y), expected=blue_rgb)
    assert _close_rgb(actual=_pixel_rgb(png_bytes=rolling_png, x=480, y=mid_y), expected=track_rgb)

    # Fallback to Pillow default font when no system TrueType font paths exist on disk.
    real_truetype = ImageFont.truetype

    def _fail_path_truetype(
        font: object = None, *args: object, **kwargs: object
    ) -> ImageFont.FreeTypeFont:
        if isinstance(font, str):
            raise OSError("font missing")
        return real_truetype(font, *args, **kwargs)  # ty: ignore[invalid-argument-type] -- pass-through to Pillow

    _load_bold_font.cache_clear()
    monkeypatch.setattr(ImageFont, "truetype", _fail_path_truetype)
    try:
        fallback_png = render_usage_progress_bar(
            used_ratio=0.42, fill_color=0x23A55A, exceeded=False
        )
        assert fallback_png.startswith(b"\x89PNG\r\n\x1a\n")
        with Image.open(fp=BytesIO(fallback_png)) as img:
            assert img.size == (PROGRESS_BAR_WIDTH, PROGRESS_BAR_HEIGHT)
    finally:
        _load_bold_font.cache_clear()


def test_build_usage_message_disabled_and_idle_states() -> None:
    """Verifies disabled (gray, no PNG/footer) and idle 0% (green, empty track, avatar fallback)."""
    # 1. Disabled / unlimited: gray accent, no PNG, no footer, Section with avatar thumbnail.
    disabled, disabled_png = build_usage_message(
        status=_make_status(
            enabled=False, used_cost_usd=3.75, max_cost_usd=10.0, usage_footer_note="should hide"
        ),
        display_name="Wei",
        avatar_url="https://example.test/wei.png",
    )
    assert disabled_png is None
    assert disabled.accent_color == 0x949BA4
    assert len(disabled.components) == 3
    header = disabled.components[0]
    assert isinstance(header, Section)
    assert isinstance(header.accessory, Thumbnail)
    assert header.accessory.media.url == "https://example.test/wei.png"
    assert isinstance(header.components[0], TextDisplay)
    assert header.components[0].content == "### Wei 的 AI 額度\n目前沒有啟用 AI 用量上限"
    assert isinstance(disabled.components[1], Separator)
    assert isinstance(disabled.components[2], TextDisplay)
    assert disabled.components[2].content == "無限制，盡情跟破貓聊吧"
    disabled_text = _all_container_text(container=disabled)
    assert "should hide" not in disabled_text
    assert "3.75" not in disabled_text
    assert "$" not in disabled_text

    # 2. Idle 0% (anchored inactive): green accent (NOT blurple), empty track PNG, no avatar fallback.
    idle, idle_png = build_usage_message(
        status=_make_status(
            window_active=False, used_cost_usd=0.0, input_tokens=0, output_tokens=0, reset_at=None
        ),
        display_name="Wei",
        avatar_url=None,
    )
    assert idle_png is not None
    assert idle.accent_color == 0x23A55A
    assert len(idle.components) == 4
    assert isinstance(idle.components[0], TextDisplay)
    assert idle.components[0].content == "### Wei 的 AI 額度\n已用 0% · 剩餘 100%"
    gallery = idle.components[1]
    assert isinstance(gallery, MediaGallery)
    assert gallery.items[0].media.url == f"attachment://{USAGE_BAR_FILENAME}"
    assert isinstance(idle.components[2], Separator)
    details = idle.components[3]
    assert isinstance(details, TextDisplay)
    assert details.content == (
        "**輪次狀態:** 尚未開始，下次與破貓互動起算 20 小時\n**本輪消耗:** 0 tokens · 20 小時起始計時"
    )
    assert _close_rgb(
        actual=_pixel_rgb(png_bytes=idle_png, x=30, y=PROGRESS_BAR_HEIGHT // 2),
        expected=(53, 55, 60),
    )


def test_build_usage_message_active_ok_and_warning_states_without_usd() -> None:
    """Verifies anchored active normal (green) and warning (amber + footer) without USD figures."""
    reset_at = datetime(2026, 12, 21, 6, 0, tzinfo=TAIWAN_TIMEZONE)
    unix = int(reset_at.timestamp())

    # 3. Anchored active normal (< warning_threshold): green accent, pure total tokens, no USD.
    normal, normal_png = build_usage_message(
        status=_make_status(
            used_cost_usd=4.2,
            max_cost_usd=10.0,
            input_tokens=12_000,
            output_tokens=6_400,
            reset_at=reset_at,
        ),
        display_name="Wei",
        avatar_url="https://example.test/wei.png",
    )
    assert normal_png is not None
    assert normal.accent_color == 0x23A55A
    assert len(normal.components) == 4
    normal_text = _all_container_text(container=normal)
    assert "### Wei 的 AI 額度\n已用 42% · 剩餘 58%" in normal_text
    assert "(快用完囉)" not in normal_text
    assert f"**重置時間:** <t:{unix}:t> (<t:{unix}:R>)" in normal_text
    assert "**本輪消耗:** 18.4k tokens · 20 小時起始計時" in normal_text
    assert "12,000" not in normal_text
    assert "4.2" not in normal_text
    assert "10.0" not in normal_text

    # 4. Anchored active warning (>= warning_threshold, < 100%, optional footer note).
    warning, warning_png = build_usage_message(
        status=_make_status(
            used_cost_usd=8.5,
            max_cost_usd=10.0,
            warning_threshold=0.8,
            usage_footer_note="  額度不夠用可找管理員調整  ",
            input_tokens=1_000_000,
            output_tokens=420_000,
            reset_at=reset_at,
        ),
        display_name="Wei",
        avatar_url="https://example.test/wei.png",
    )
    assert warning_png is not None
    assert warning.accent_color == 0xF0B232
    assert len(warning.components) == 6
    assert isinstance(warning.components[4], Separator)
    assert isinstance(warning.components[5], TextDisplay)
    assert warning.components[5].content == "-# 額度不夠用可找管理員調整"
    warning_text = _all_container_text(container=warning)
    assert "已用 85% · 剩餘 15% (快用完囉)" in warning_text
    assert "**本輪消耗:** 1.42M tokens · 20 小時起始計時" in warning_text
    assert "8.5" not in warning_text


def test_build_usage_message_exhausted_and_rolling_states() -> None:
    """Verifies exhausted (100%) and rolling active/empty states."""
    reset_at = datetime(2026, 12, 21, 6, 0, tzinfo=TAIWAN_TIMEZONE)
    unix = int(reset_at.timestamp())

    # 5. Exhausted (>= 100%, anchored or rolling).
    exhausted, exhausted_png = build_usage_message(
        status=_make_status(
            window_mode="rolling",
            used_cost_usd=10.5,
            max_cost_usd=10.0,
            exceeded=True,
            reset_at=reset_at,
        ),
        display_name="Wei",
        avatar_url="https://example.test/wei.png",
    )
    assert exhausted_png is not None
    assert exhausted.accent_color == 0xDA373C
    exhausted_text = _all_container_text(container=exhausted)
    assert "已用 100% · 本輪額度已用完" in exhausted_text
    assert f"**預計恢復:** <t:{unix}:t> (<t:{unix}:R>)" in exhausted_text
    assert "**本輪消耗:** 18.4k tokens · 過去 20 小時滾動累計" in exhausted_text

    # 6. Rolling active (< 100%, with and without turns).
    rolling_active, rolling_png = build_usage_message(
        status=_make_status(
            window_mode="rolling",
            used_cost_usd=2.5,
            max_cost_usd=10.0,
            input_tokens=500,
            output_tokens=342,
            reset_at=reset_at,
        ),
        display_name="Wei",
        avatar_url="https://example.test/wei.png",
    )
    assert rolling_png is not None
    assert rolling_active.accent_color == 0x00A8FC
    rolling_text = _all_container_text(container=rolling_active)
    assert "已用 25% · 剩餘 75%" in rolling_text
    assert f"**釋放預估:** 最早一筆將於 <t:{unix}:t> (<t:{unix}:R>) 開始釋放" in rolling_text
    assert "**本輪消耗:** 842 tokens · 過去 20 小時滾動累計" in rolling_text

    rolling_empty, rolling_empty_png = build_usage_message(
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
        avatar_url="https://example.test/wei.png",
    )
    assert rolling_empty_png is not None
    assert rolling_empty.accent_color == 0x00A8FC
    assert "**釋放預估:** 目前無累計消耗" in _all_container_text(container=rolling_empty)


def test_handle_message_parameters_serializes_components_v2_payload() -> None:
    """`nextcord.webhook.async_.handle_message_parameters` accepts our V2 payload cleanly."""
    reset_at = datetime(2026, 12, 21, 6, 0, tzinfo=TAIWAN_TIMEZONE)
    container, png_bytes = build_usage_message(
        status=_make_status(used_cost_usd=4.2, reset_at=reset_at, usage_footer_note="聯絡管理員"),
        display_name="Wei",
        avatar_url="https://example.test/wei.png",
    )
    assert png_bytes is not None
    v2_flag = MessageFlags(is_components_v2=True)

    enabled_params = handle_message_parameters(
        components=[container],
        flags=v2_flag,
        file=File(fp=BytesIO(png_bytes), filename=USAGE_BAR_FILENAME),
    )
    assert enabled_params.payload is None
    assert enabled_params.multipart is not None
    assert len(enabled_params.multipart) == 2
    payload_json = json.loads(enabled_params.multipart[0]["value"])
    assert payload_json["flags"] == v2_flag.value
    assert "content" not in payload_json
    assert "embeds" not in payload_json
    assert payload_json["attachments"][0]["filename"] == USAGE_BAR_FILENAME
    assert payload_json["components"][0]["type"] == 17
    assert payload_json["components"][0]["accent_color"] == 0x23A55A
    gallery_dict = payload_json["components"][0]["components"][1]
    assert gallery_dict["items"][0]["media"]["url"] == f"attachment://{USAGE_BAR_FILENAME}"
    assert enabled_params.multipart[1]["filename"] == USAGE_BAR_FILENAME

    disabled_container, disabled_png = build_usage_message(
        status=_make_status(enabled=False), display_name="Wei", avatar_url=None
    )
    assert disabled_png is None
    disabled_params = handle_message_parameters(components=[disabled_container], flags=v2_flag)
    assert disabled_params.multipart == []
    assert disabled_params.payload is not None
    assert disabled_params.payload["flags"] == v2_flag.value
    assert "content" not in disabled_params.payload
    assert "embeds" not in disabled_params.payload
    assert "attachments" not in disabled_params.payload
    assert disabled_params.payload["components"][0]["type"] == 17


async def test_usage_slash_command_disabled_sends_v2_without_file(
    bot_config_isolated: Path,
) -> None:
    """`/usage` under disabled quota sends a public Components V2 container with no file or embed."""
    _ = bot_config_isolated
    cog = UsageCogs(bot=stub_bot())
    ix = FakeInteraction(user=FakeUser(user_id=8800, display_name="Momo"), slash_command=True)
    await UsageCogs.usage.callback(cog, as_interaction(fake=ix))

    assert ix.response.deferred is True
    assert ix.response.deferred_ephemeral is False
    payload = ix.followup.sent[0]
    assert payload.get("ephemeral", False) is False
    for forbidden in ("embed", "embeds", "content", "view", "file"):
        assert forbidden not in payload
    flags = payload["flags"]
    assert isinstance(flags, MessageFlags)
    assert flags.is_components_v2 is True
    components = payload["components"]
    assert components is not None
    assert isinstance(components[0], Container)
    assert components[0].accent_color == 0x949BA4


async def test_usage_slash_command_is_public_read_only_and_uses_live_config(
    bot_config_isolated: Path,
) -> None:
    """`/usage` hot-reloads config, stays read-only on idle, and attaches a live progress PNG."""
    user_id = 8801
    _write_toml(
        path=bot_config_isolated,
        body=(
            "[global.reply.quota]\n"
            "enabled = true\n"
            "window_hours = 20.0\n"
            'window_mode = "anchored"\n'
            "max_cost_usd = 10.0\n"
            'usage_footer_note = "有需要請聯絡管理員"\n'
        ),
    )

    cog = UsageCogs(bot=stub_bot())
    # Before any AI turn, `/usage` shows green idle 0% + PNG and NEVER creates a window row.
    ix_inactive = FakeInteraction(
        user=FakeUser(user_id=user_id, display_name="Momo"), slash_command=True
    )
    await UsageCogs.usage.callback(cog, as_interaction(fake=ix_inactive))
    payload = ix_inactive.followup.sent[0]
    assert payload.get("ephemeral", False) is False
    for forbidden in ("embed", "embeds", "content", "view"):
        assert forbidden not in payload
    flags = payload["flags"]
    assert isinstance(flags, MessageFlags)
    assert flags.is_components_v2 is True
    components = payload["components"]
    assert components is not None
    container = components[0]
    assert isinstance(container, Container)
    assert container.accent_color == 0x23A55A
    inactive_text = _all_container_text(container=container)
    assert "### Momo 的 AI 額度\n已用 0% · 剩餘 100%" in inactive_text
    assert "-# 有需要請聯絡管理員" in inactive_text
    bar_file = payload["file"]
    assert isinstance(bar_file, File)
    assert bar_file.filename == USAGE_BAR_FILENAME
    assert bar_file.fp.read().startswith(b"\x89PNG\r\n\x1a\n")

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
    active_payload = ix_active.followup.sent[0]
    active_components = active_payload["components"]
    assert active_components is not None
    active_container = active_components[0]
    assert isinstance(active_container, Container)
    assert active_container.accent_color == 0x23A55A
    active_text = _all_container_text(container=active_container)
    assert "已用 42% · 剩餘 58%" in active_text
    assert "**本輪消耗:** 18.4k tokens · 20 小時起始計時" in active_text
    assert "4.2" not in active_text
    active_file = active_payload["file"]
    assert isinstance(active_file, File)
    assert active_file.filename == USAGE_BAR_FILENAME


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
