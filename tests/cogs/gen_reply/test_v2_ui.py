"""Tests for Components V2 system notice cards, legacy V2 readback, and plain-text long replies."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, cast

import pytest
from nextcord.components import ActionRow, Container, Separator, TextDisplay, resolve_component

from discordbot.typings.colors import DISCORD_RED, NEUTRAL_BLUE
from discordbot.cogs.gen_reply.v2_ui import (
    SYSTEM_WARN_COLOR,
    DISCORD_V2_TEXT_LIMIT,
    V2StaticView,
    v2_message_flags,
    build_failure_notice_container,
    render_failure_notice_plain_text,
    build_restriction_notice_container,
    extract_component_text_without_usage_footer,
)
from discordbot.utils.discord_embeds import (
    DISCORD_MESSAGE_LIMIT,
    DISCORD_V2_BYTE_LIMIT,
    utf16_length,
)
from discordbot.utils.llm_transcript import USAGE_FOOTER_RE
from discordbot.utils.media_delivery import MediaItem, MediaPlan, MediaDeliveryPlanner
from discordbot.utils.discord_components import v2_tree_utf8_bytes, extract_component_text
from discordbot.cogs.gen_reply.references import message_link_texts
from discordbot.cogs.gen_reply.inline_media import InlineMediaAttacher
from discordbot.cogs.gen_reply.feedback_views import ReplyFeedbackView

from tests.helpers.casting import as_message
from tests.helpers.reply_fakes import (
    FakeAuthor,
    FakeMessage,
    FakeSnapshot,
    _streamer,
    _text_event,
    _media_builder,
    _completed_event,
    _stream_events_from,
)

if TYPE_CHECKING:
    from discordbot.utils.ai_ban import AccessRestriction


def _legacy_v2_bot_reply_card(
    body: str, footer_lines: str, feedback_view: ReplyFeedbackView | None = None
) -> Container:
    """Builds a historical V2 reply Container matching messages already stored in Discord channels."""
    rows = (
        [
            cast("ActionRow", resolve_component(cast("Any", row)))
            for row in feedback_view.to_components()
        ]
        if feedback_view is not None
        else []
    )
    return Container(
        accent_color=NEUTRAL_BLUE,
        components=[
            TextDisplay(content=body),
            Separator(divider=True),
            *rows,
            TextDisplay(content=footer_lines.lstrip("\n")),
        ],
    )


def _container_utf16_len(container: Container) -> int:
    """Returns total UTF-16 code units across every `TextDisplay` inside `container`."""
    return sum(
        utf16_length(value=item.content)
        for item in container.components
        if isinstance(item, TextDisplay)
    )


async def test_build_failure_notice_container_and_plain_text_fallback_enforce_limits() -> None:
    """Failure cards keep red accent, heading, error type, and clip oversized partial/error text."""
    card = build_failure_notice_container(
        friendly_error="上游服務忙碌中",
        error_type="RateLimitError",
        partial_body="已經輸出的前半段答案",
    )
    assert card.accent_color == DISCORD_RED
    rendered = extract_component_text(components=[card])
    assert "已經輸出的前半段答案" in rendered
    assert "### ⚠️ 暫時無法產生回覆" in rendered
    assert "上游服務忙碌中" in rendered
    assert "-# 錯誤類型: `RateLimitError`" in rendered
    assert _container_utf16_len(container=card) <= DISCORD_V2_TEXT_LIMIT
    payload = V2StaticView(components=[card]).to_components()
    assert len(payload) == 1
    assert payload[0]["type"] == 17

    oversized = build_failure_notice_container(
        friendly_error="錯" * 5000, error_type="RuntimeError", partial_body="😀" * 3000
    )
    assert _container_utf16_len(container=oversized) <= DISCORD_V2_TEXT_LIMIT
    assert v2_tree_utf8_bytes(components=[oversized]) <= DISCORD_V2_BYTE_LIMIT
    assert "-# 錯誤類型: `RuntimeError`" in extract_component_text(components=[oversized])

    cjk_oversized = build_failure_notice_container(
        friendly_error="目前系統忙碌中，請稍後再試。",
        error_type="HTTPException",
        partial_body="繁體中文長文測試" * 500,
    )
    assert _container_utf16_len(container=cjk_oversized) <= DISCORD_V2_TEXT_LIMIT
    assert v2_tree_utf8_bytes(components=[cjk_oversized]) <= DISCORD_V2_BYTE_LIMIT
    assert "繁體中文長文測試" in extract_component_text(components=[cjk_oversized])
    assert "-# 錯誤類型: `HTTPException`" in extract_component_text(components=[cjk_oversized])

    blank = build_failure_notice_container(friendly_error="  ", error_type="")
    blank_text = extract_component_text(components=[blank])
    assert "發生未知錯誤" in blank_text
    assert "-# 錯誤類型: `Exception`" in blank_text

    plain = render_failure_notice_plain_text(friendly_error="😀" * 1500, error_type="TimeoutError")
    assert utf16_length(value=plain) <= DISCORD_MESSAGE_LIMIT
    assert plain.startswith("### ⚠️ 暫時無法產生回覆")


@pytest.mark.parametrize(
    ("restriction", "expected_color", "expected_heading"),
    [
        ("ban", DISCORD_RED, "### ⛔ 帳號已被停權"),
        ("cooldown", SYSTEM_WARN_COLOR, "### 🧊 AI 冷靜期生效中"),
        ("quota", SYSTEM_WARN_COLOR, "### ⏳ 本輪 AI 額度已用完"),
    ],
)
def test_build_restriction_notice_container_preserves_wording_and_splits_subtext_footer(
    restriction: AccessRestriction, expected_color: int, expected_heading: str
) -> None:
    """Restriction cards preserve all configured wording and split trailing `-# ` lines below a divider."""
    configured = "請稍候 4 分鐘後再試。\n原因: 測試原因\n-# 剩餘時間: 4 分鐘"
    card = build_restriction_notice_container(restriction=restriction, notice=configured)
    assert card.accent_color == expected_color
    assert len(card.components) == 3
    assert isinstance(card.components[1], Separator)
    assert isinstance(card.components[0], TextDisplay)
    assert isinstance(card.components[2], TextDisplay)
    assert card.components[0].content.startswith(expected_heading)
    assert "請稍候 4 分鐘後再試。" in card.components[0].content
    assert "原因: 測試原因" in card.components[0].content
    assert card.components[2].content == "-# 剩餘時間: 4 分鐘"
    assert _container_utf16_len(container=card) <= DISCORD_V2_TEXT_LIMIT

    plain_notice = build_restriction_notice_container(
        restriction=restriction, notice="純文字自訂提醒（無 subtext）"
    )
    assert len(plain_notice.components) == 1
    assert "純文字自訂提醒（無 subtext）" in extract_component_text(components=[plain_notice])

    huge_notice = build_restriction_notice_container(
        restriction=restriction, notice=f"{'限' * 4500}\n-# {'資' * 2500}"
    )
    assert _container_utf16_len(container=huge_notice) <= DISCORD_V2_TEXT_LIMIT
    assert v2_tree_utf8_bytes(components=[huge_notice]) <= DISCORD_V2_BYTE_LIMIT


async def test_extract_component_text_without_usage_footer_strips_standalone_and_keeps_regular_cards() -> (
    None
):
    """Footer stripping removes trailing bot usage TextDisplays while keeping non-footer cards intact."""
    reply_card = _legacy_v2_bot_reply_card(
        body="這是完整回覆內容。",
        footer_lines=(
            "-# ✏️ 記憶已更新\n-# ⏰ 已建立排程\n\n"
            "-# test-llm-model (high) · ⬆ 120 ⬇ 340 · $0.0020\n"
            "-# 💡 若覺得回覆有幫助或有問題，歡迎點擊下方按鈕回饋"
        ),
        feedback_view=ReplyFeedbackView(allow_regen=True),
    )
    cleaned = extract_component_text_without_usage_footer(components=[reply_card])
    assert cleaned == "這是完整回覆內容。"
    assert "test-llm-model" not in cleaned
    assert not USAGE_FOOTER_RE.search(cleaned)

    user_card = Container(
        accent_color=NEUTRAL_BLUE,
        components=[
            TextDisplay(content="使用者分享的卡片"),
            Separator(divider=True),
            TextDisplay(content="-# 不是機器人計費頁尾"),
        ],
    )
    assert (
        extract_component_text_without_usage_footer(components=[user_card])
        == "使用者分享的卡片\n-# 不是機器人計費頁尾"
    )
    assert extract_component_text_without_usage_footer(components=[]) == ""


async def test_long_replies_use_plain_text_chunking_with_feedback_and_inline_media_on_final_chunk(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Long replies (> 2,000 chars) chunk as plain text (never V2) with media and notes on tail."""

    async def fake_collect(self: InlineMediaAttacher) -> list[MediaItem]:
        del self
        return [
            MediaItem(source=b"png-bytes", filename="generated.png"),
            MediaItem(source=b"wav-bytes", filename="voice_reply.wav"),
        ]

    async def fake_plan(self: MediaDeliveryPlanner, **_kwargs: object) -> MediaPlan:
        del self
        return MediaPlan(
            native=[
                MediaItem(source=b"png-bytes", filename="generated.png"),
                MediaItem(source=b"wav-bytes", filename="voice_reply.wav"),
            ],
            hosted_urls=["https://media.example.test/large.mp4"],
        )

    monkeypatch.setattr(InlineMediaAttacher, "_collect_generated_media", fake_collect)
    monkeypatch.setattr(MediaDeliveryPlanner, "plan", fake_plan)

    message = FakeMessage()
    feedback_view = ReplyFeedbackView(allow_regen=True)
    streamer = _streamer(message=message, feedback_view=feedback_view)
    await streamer.consume(
        responses=_stream_events_from(
            events=[
                _text_event(("詳細說明文字。" * 350) + "<write-memory>記住這個</write-memory>"),
                _completed_event(10, 20),
            ]
        )
    )
    await streamer._write_preview_snapshot()
    await streamer.finalize_reply()

    # The preview is edited in place for chunk 1 (no V2 replacement/delete) and chunk 2 follows up.
    assert len(message.replies) == 1
    parent = message.replies[0]
    assert parent.deleted is False
    assert parent.flags is None
    assert parent.components == []
    assert parent.view is None
    assert len(parent.replies) == 1
    tail = parent.replies[0]
    assert tail.flags is None
    assert tail.components == []
    assert tail.view is feedback_view
    assert tail.files is not None
    assert [file.filename for file in tail.files] == ["generated.png", "voice_reply.wav"]
    assert "https://media.example.test/large.mp4" in (tail.content or "")

    await streamer.set_schedule_note(line="-# ⏰ 已設定每日提醒")
    await streamer.set_cooldown_note(line="-# 🧊 已進入冷靜期")
    await streamer.set_quota_note(line="-# ⏳ 剩餘額度 20%")
    await streamer.set_memory_note(line="-# ✏️ 已更新你的長期記憶")
    await streamer._write_hint_line(notices=("影片生成失敗",))

    tail_content = tail.content or ""
    assert len(tail_content) <= DISCORD_MESSAGE_LIMIT
    assert "https://media.example.test/large.mp4" in tail_content
    assert "-# ⏰ 已設定每日提醒" in tail_content
    assert "-# 🧊 已進入冷靜期" in tail_content
    assert "-# ⏳ 剩餘額度 20%" in tail_content
    assert "-# ✏️ 已更新你的長期記憶" in tail_content
    assert "-# 影片生成失敗" in tail_content


async def test_v2_reply_readback_strips_bot_usage_footer_in_input_snapshot_and_links() -> None:
    """History, forwarded snapshots, and link extraction strip historical bot V2 footers."""
    builder = _media_builder()
    bot_card = _legacy_v2_bot_reply_card(
        body="看這個連結 https://example.test/post/123",
        footer_lines=(
            "\n\n-# test-llm-model (medium) · ⬆ 10 ⬇ 20 · $0.0001\n"
            "-# 💡 若覺得回覆有幫助或有問題，歡迎點擊下方按鈕回饋"
        ),
        feedback_view=ReplyFeedbackView(allow_regen=True),
    )

    bot_message = FakeMessage(content="", author=FakeAuthor(bot=True, user_id=999))
    bot_message.components = [bot_card]
    cleaned_bot = builder.get_cleaned_content(message=as_message(fake=bot_message))
    assert cleaned_bot == "看這個連結 https://example.test/post/123"
    assert "test-llm-model" not in cleaned_bot

    other_message = FakeMessage(content="", author=FakeAuthor(bot=False, user_id=42))
    other_message.components = [bot_card]
    cleaned_other = builder.get_cleaned_content(message=as_message(fake=other_message))
    assert "test-llm-model" in cleaned_other

    forwarded_message = FakeMessage(content="", author=FakeAuthor(bot=False, user_id=42))
    forwarded_message.snapshots = [FakeSnapshot(content="", components=[bot_card])]
    forwarded_text = builder.get_cleaned_content(message=as_message(fake=forwarded_message))
    assert "看這個連結 https://example.test/post/123" in forwarded_text
    assert "test-llm-model" not in forwarded_text

    stripped_links = message_link_texts(
        message=as_message(fake=bot_message), strip_usage_footer=True
    )
    unstripped_links = message_link_texts(
        message=as_message(fake=bot_message), strip_usage_footer=False
    )
    assert stripped_links == ["", "看這個連結 https://example.test/post/123"]
    assert "test-llm-model" in unstripped_links[1]
    assert v2_message_flags(ephemeral=True).is_components_v2 is True
    assert v2_message_flags(ephemeral=True).ephemeral is True
