"""Tests for Components V2 builders, length-split cards, V2 post-finalization edits, and readback."""

from __future__ import annotations

from typing import TYPE_CHECKING, cast

import pytest
from nextcord.components import (
    Section,
    ActionRow,
    Container,
    Separator,
    Thumbnail,
    FileDisplay,
    TextDisplay,
    MediaGallery,
    UnfurledMedia,
)

from discordbot.typings.colors import DISCORD_RED, NEUTRAL_BLUE
from discordbot.cogs.gen_reply.v2_ui import (
    SYSTEM_WARN_COLOR,
    DISCORD_V2_TEXT_LIMIT,
    V2_REPLY_ACCENT_COLOR,
    DISCORD_V2_MAX_COMPONENTS,
    V2StaticView,
    v2_message_flags,
    count_v2_components,
    build_v2_reply_container,
    container_text_utf16_length,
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
from discordbot.cogs.gen_reply.chunking import (
    V2_CARD_BODY_BUDGET,
    DISCORD_V2_CARD_BYTE_LIMIT,
    DISCORD_V2_CARD_TEXT_LIMIT,
    V2_FINAL_CARD_NOTE_HEADROOM,
    split_reply_for_v2_cards,
)
from discordbot.utils.discord_components import v2_tree_utf8_bytes, extract_component_text
from discordbot.cogs.gen_reply.references import message_link_texts
from discordbot.cogs.gen_reply.inline_media import InlineMediaAttacher
from discordbot.cogs.gen_reply.feedback_views import (
    FEEDBACK_UP_CUSTOM_ID,
    FEEDBACK_DOWN_CUSTOM_ID,
    FEEDBACK_REGEN_CUSTOM_ID,
    ReplyFeedbackView,
)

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


def _action_row_custom_ids(container: Container) -> list[str]:
    """Collects every button custom_id from ActionRows inside a V2 Container."""
    ids: list[str] = []
    for child in container.components:
        if isinstance(child, ActionRow):
            for item in child.children:
                custom_id = getattr(item, "custom_id", None)
                if isinstance(custom_id, str):
                    ids.append(custom_id)
    return ids


async def test_build_v2_reply_container_embeds_media_hosted_notes_footer_and_feedback_buttons() -> (
    None
):
    """V2 reply cards route images to MediaGallery, other files to FileDisplay, and keep custom IDs."""
    feedback_view = ReplyFeedbackView(allow_regen=True)
    container = build_v2_reply_container(
        body="Detailed long analysis body.",
        media_filenames=("generated.png", "cover.WEBP", "reply.wav", "clip.mp4"),
        hosted_block="-# 媒體過大，改用連結\nhttps://media.example.test/clip.mp4",
        status_notes=("-# ✏️ 記憶已更新", "-# ⏰ 已建立排程"),
        footer_lines="\n\n-# test-llm-model · ⬆ 100 ⬇ 200 · $0.0010",
        feedback_view=feedback_view,
    )

    assert container.accent_color == V2_REPLY_ACCENT_COLOR == NEUTRAL_BLUE
    galleries = [item for item in container.components if isinstance(item, MediaGallery)]
    files = [item for item in container.components if isinstance(item, FileDisplay)]
    separators = [item for item in container.components if isinstance(item, Separator)]
    assert len(galleries) == 1
    assert [item.media.url for item in galleries[0].items] == [
        "attachment://generated.png",
        "attachment://cover.WEBP",
    ]
    assert [item.file.url for item in files] == ["attachment://reply.wav", "attachment://clip.mp4"]
    assert len(separators) == 1
    assert _action_row_custom_ids(container=container) == [
        FEEDBACK_UP_CUSTOM_ID,
        FEEDBACK_DOWN_CUSTOM_ID,
        FEEDBACK_REGEN_CUSTOM_ID,
    ]
    text = extract_component_text(components=[container])
    assert "Detailed long analysis body." in text
    assert "https://media.example.test/clip.mp4" in text
    assert "-# ✏️ 記憶已更新" in text
    assert "-# ⏰ 已建立排程" in text
    assert "-# test-llm-model · ⬆ 100 ⬇ 200 · $0.0010" in text

    payload = V2StaticView(components=[container]).to_components()
    assert len(payload) == 1
    assert payload[0]["type"] == 17
    assert count_v2_components(components=payload) <= DISCORD_V2_MAX_COMPONENTS
    assert container_text_utf16_length(container=container) <= DISCORD_V2_TEXT_LIMIT


def test_build_v2_reply_container_empty_inputs_and_utf16_section_counting() -> None:
    """Empty inputs still emit a valid non-empty TextDisplay, and UTF-16 counts astral pairs."""
    empty_card = build_v2_reply_container(body="")
    assert len(empty_card.components) == 1
    assert isinstance(empty_card.components[0], TextDisplay)
    assert empty_card.components[0].content == " "

    section_card = Container(
        accent_color=NEUTRAL_BLUE,
        components=[
            Section(
                components=[TextDisplay(content="a😀")],
                accessory=Thumbnail(media=UnfurledMedia(url="https://example.test/a.png")),
            )
        ],
    )
    # "a" (1) + "😀" (2 UTF-16 code units) = 3.
    assert container_text_utf16_length(container=section_card) == 3
    assert count_v2_components(components=[section_card.to_dict()]) == 4


def test_build_failure_notice_container_and_plain_text_fallback_enforce_limits() -> None:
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
    assert container_text_utf16_length(container=card) <= DISCORD_V2_TEXT_LIMIT

    oversized = build_failure_notice_container(
        friendly_error="錯" * 5000, error_type="RuntimeError", partial_body="😀" * 3000
    )
    assert container_text_utf16_length(container=oversized) <= DISCORD_V2_TEXT_LIMIT
    assert v2_tree_utf8_bytes(components=[oversized]) <= DISCORD_V2_BYTE_LIMIT
    assert "-# 錯誤類型: `RuntimeError`" in extract_component_text(components=[oversized])

    cjk_oversized = build_failure_notice_container(
        friendly_error="目前系統忙碌中，請稍後再試。",
        error_type="HTTPException",
        partial_body="繁體中文長文測試" * 500,
    )
    assert container_text_utf16_length(container=cjk_oversized) <= DISCORD_V2_TEXT_LIMIT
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
    assert container_text_utf16_length(container=card) <= DISCORD_V2_TEXT_LIMIT

    plain_notice = build_restriction_notice_container(
        restriction=restriction, notice="純文字自訂提醒（無 subtext）"
    )
    assert len(plain_notice.components) == 1
    assert "純文字自訂提醒（無 subtext）" in extract_component_text(components=[plain_notice])

    huge_notice = build_restriction_notice_container(
        restriction=restriction, notice=f"{'限' * 4500}\n-# {'資' * 2500}"
    )
    assert container_text_utf16_length(container=huge_notice) <= DISCORD_V2_TEXT_LIMIT
    assert v2_tree_utf8_bytes(components=[huge_notice]) <= DISCORD_V2_BYTE_LIMIT


async def test_extract_component_text_without_usage_footer_strips_standalone_and_keeps_regular_cards() -> (
    None
):
    """Footer stripping removes trailing bot usage TextDisplays while keeping non-footer cards intact."""
    reply_card = build_v2_reply_container(
        body="這是完整回覆內容。",
        status_notes=("-# ✏️ 記憶已更新", "-# ⏰ 已建立排程"),
        footer_lines=(
            "\n\n-# test-llm-model (high) · ⬆ 120 ⬇ 340 · $0.0020\n"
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


def test_split_reply_for_v2_cards_preserves_code_fences_utf16_and_footer_headroom() -> None:
    """V2 chunking closes/reopens code fences, honors UTF-16 astral lengths, and guards oversized footers."""
    code_body = "```python\n" + ("print('hello world')\n" * 240) + "```"
    chunks = split_reply_for_v2_cards(content=code_body, footer_utf16=200)
    assert len(chunks) >= 2
    for index, chunk in enumerate(chunks):
        limit = (
            DISCORD_V2_CARD_TEXT_LIMIT - 200 - V2_FINAL_CARD_NOTE_HEADROOM
            if index == len(chunks) - 1
            else V2_CARD_BODY_BUDGET
        )
        assert utf16_length(value=chunk) <= limit
        assert chunk.count("```") % 2 == 0
    assert chunks[1].startswith("```python\n")

    # Astral emoji counts as 2 UTF-16 code units per Python char.
    emoji_body = "😀" * 2500
    emoji_chunks = split_reply_for_v2_cards(content=emoji_body, footer_utf16=100)
    assert len(emoji_chunks) >= 2
    assert all(utf16_length(value=chunk) <= V2_CARD_BODY_BUDGET for chunk in emoji_chunks)
    assert "".join(emoji_chunks) == emoji_body

    with pytest.raises(ValueError, match="too long"):
        split_reply_for_v2_cards(content="hello", footer_utf16=DISCORD_V2_CARD_TEXT_LIMIT)
    with pytest.raises(ValueError, match="too long"):
        split_reply_for_v2_cards(content="hello", footer_bytes=DISCORD_V2_CARD_BYTE_LIMIT)


async def test_cjk_heavy_v2_reply_splits_within_serialized_byte_cap_and_rejects_oversized_edits() -> (
    None
):
    """A 3,650-char CJK essay (< 4,000 UTF-16, > 10.9 KiB UTF-8) splits into safe <= 9,500-byte cards."""
    cjk_essay = (
        "這是一段非常詳細的繁體中文分析文章內容，涵蓋歷史背景、人物關係與細節整理。\n"
    ) * 95
    assert 3_000 < utf16_length(value=cjk_essay) < DISCORD_V2_CARD_TEXT_LIMIT

    message = FakeMessage()
    streamer = _streamer(message=message, feedback_view=ReplyFeedbackView(allow_regen=True))
    await streamer.consume(
        responses=_stream_events_from(events=[_text_event(cjk_essay), _completed_event(100, 200)])
    )
    await streamer.finalize_reply()

    assert len(streamer.reply_messages) >= 2
    for sent in streamer.reply_messages:
        card = cast("Container", sent.components[0])
        assert container_text_utf16_length(container=card) <= DISCORD_V2_TEXT_LIMIT
        assert count_v2_components(components=[card.to_dict()]) <= DISCORD_V2_MAX_COMPONENTS
        assert v2_tree_utf8_bytes(components=[card]) <= DISCORD_V2_BYTE_LIMIT

    # A single card under 4,000 UTF-16 but past 9,500 UTF-8 bytes fails `_v2_container_fits`.
    oversized_cjk_card = build_v2_reply_container(body="字" * 3_300)
    assert container_text_utf16_length(container=oversized_cjk_card) <= DISCORD_V2_TEXT_LIMIT
    assert streamer._v2_container_fits(container=oversized_cjk_card) is False


async def test_length_split_boundary_and_media_persona_plain_text_invariant() -> None:
    """Replies <= 2,000 stay plain text; > 2,000 upgrade to V2; media persona never upgrades."""
    short_message = FakeMessage()
    short_streamer = _streamer(
        message=short_message, feedback_view=ReplyFeedbackView(allow_regen=True)
    )
    await short_streamer.consume(
        responses=_stream_events_from(events=[_text_event("a" * 1800), _completed_event(10, 20)])
    )
    await short_streamer.finalize_reply()
    assert len(short_message.replies) == 1
    assert short_message.replies[0].components == []
    assert short_message.replies[0].flags is None

    # Just over 2,000 chars with a landed plain-text preview: sends V2 card first, then deletes preview.
    long_message = FakeMessage()
    long_streamer = _streamer(
        message=long_message, feedback_view=ReplyFeedbackView(allow_regen=True)
    )
    await long_streamer.consume(
        responses=_stream_events_from(
            events=[_text_event("長回覆段落。" * 420), _completed_event(10, 20)]
        )
    )
    await long_streamer._write_preview_snapshot()
    await long_streamer.finalize_reply()
    assert len(long_message.replies) == 2
    preview_reply, v2_card_reply = long_message.replies
    assert preview_reply.deleted is True
    assert v2_card_reply.flags is not None
    assert v2_card_reply.flags.is_components_v2 is True
    assert len(v2_card_reply.components) == 1
    card = cast("Container", v2_card_reply.components[0])
    assert card.accent_color == V2_REPLY_ACCENT_COLOR
    assert _action_row_custom_ids(container=card) == [
        FEEDBACK_UP_CUSTOM_ID,
        FEEDBACK_DOWN_CUSTOM_ID,
        FEEDBACK_REGEN_CUSTOM_ID,
    ]
    assert container_text_utf16_length(container=card) <= DISCORD_V2_TEXT_LIMIT
    assert count_v2_components(components=[card.to_dict()]) <= DISCORD_V2_MAX_COMPONENTS

    # Media persona reply (carries_turn_notices=False) never replaces the delivered media message.
    media_message = FakeMessage()
    media_streamer = _streamer(
        message=media_message,
        carries_turn_notices=False,
        feedback_view=ReplyFeedbackView(allow_regen=True),
    )
    await media_streamer.consume(
        responses=_stream_events_from(
            events=[_text_event("配文" * 1200), _completed_event(10, 20)]
        )
    )
    await media_streamer.finalize_reply()
    assert len(media_message.replies) == 1
    assert media_message.replies[0].deleted is False
    assert media_message.replies[0].components == []
    assert len(media_message.replies[0].replies) >= 1


async def test_v2_post_finalization_notes_and_inline_media_preserve_card_structure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Inline media (MediaGallery + FileDisplay + hosted link) and later notes survive V2 edits."""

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
    streamer = _streamer(message=message, feedback_view=ReplyFeedbackView(allow_regen=True))
    await streamer.consume(
        responses=_stream_events_from(
            events=[
                _text_event(("詳細說明文字。" * 350) + "<write-memory>記住這個</write-memory>"),
                _completed_event(10, 20),
            ]
        )
    )
    await streamer.finalize_reply()

    v2_reply = message.replies[-1]
    assert v2_reply.edits == []
    assert v2_reply.files is not None
    assert [file.filename for file in v2_reply.files] == ["generated.png", "voice_reply.wav"]

    # Post-finalization note updates re-render via V2 view edits while keeping media + buttons.
    await streamer.set_schedule_note(line="-# ⏰ 已設定每日提醒")
    await streamer.set_cooldown_note(line="-# 🧊 已進入冷靜期")
    await streamer.set_quota_note(line="-# ⏳ 剩餘額度 20%")
    await streamer.set_memory_note(line="-# ✏️ 已更新你的長期記憶")
    await streamer._write_hint_line(notices=("影片生成失敗",))

    assert v2_reply.edits == []
    final_card = cast("Container", v2_reply.components[0])
    galleries = [item for item in final_card.components if isinstance(item, MediaGallery)]
    file_displays = [item for item in final_card.components if isinstance(item, FileDisplay)]
    assert len(galleries) == 1
    assert [item.media.url for item in galleries[0].items] == ["attachment://generated.png"]
    assert [item.file.url for item in file_displays] == ["attachment://voice_reply.wav"]
    assert _action_row_custom_ids(container=final_card) == [
        FEEDBACK_UP_CUSTOM_ID,
        FEEDBACK_DOWN_CUSTOM_ID,
        FEEDBACK_REGEN_CUSTOM_ID,
    ]
    rendered = extract_component_text(components=[final_card])
    assert "https://media.example.test/large.mp4" in rendered
    assert "-# ⏰ 已設定每日提醒" in rendered
    assert "-# 🧊 已進入冷靜期" in rendered
    assert "-# ⏳ 剩餘額度 20%" in rendered
    assert "-# ✏️ 已更新你的長期記憶" in rendered
    assert "-# 影片生成失敗" in rendered
    assert container_text_utf16_length(container=final_card) <= DISCORD_V2_TEXT_LIMIT
    assert count_v2_components(components=[final_card.to_dict()]) <= DISCORD_V2_MAX_COMPONENTS


async def test_v2_inline_media_hosted_overflow_falls_back_to_follow_up(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """When a hosted URL block overflows a V2 card, native files still edit in and links follow up."""
    huge_url = "https://media.example.test/" + ("x" * 700)

    async def fake_collect(self: InlineMediaAttacher) -> list[MediaItem]:
        del self
        return [MediaItem(source=b"png-bytes", filename="generated.png")]

    async def fake_plan(self: MediaDeliveryPlanner, **_kwargs: object) -> MediaPlan:
        del self
        return MediaPlan(
            native=[MediaItem(source=b"png-bytes", filename="generated.png")],
            hosted_urls=[huge_url],
        )

    monkeypatch.setattr(InlineMediaAttacher, "_collect_generated_media", fake_collect)
    monkeypatch.setattr(MediaDeliveryPlanner, "plan", fake_plan)

    message = FakeMessage()
    streamer = _streamer(message=message, feedback_view=ReplyFeedbackView(allow_regen=True))
    # Fill the single V2 card close to its budget so adding the 700-char hosted URL overflows 4,000.
    await streamer.consume(
        responses=_stream_events_from(events=[_text_event("a" * 3450), _completed_event(10, 20)])
    )
    await streamer.finalize_reply()

    v2_reply = message.replies[-1]
    assert v2_reply.files is not None
    assert [file.filename for file in v2_reply.files] == ["generated.png"]
    final_card = cast("Container", v2_reply.components[0])
    assert container_text_utf16_length(container=final_card) <= DISCORD_V2_TEXT_LIMIT
    assert len(v2_reply.replies) == 1
    assert v2_reply.replies[0].content is not None
    assert huge_url in v2_reply.replies[0].content


async def test_v2_reply_readback_strips_bot_usage_footer_in_input_snapshot_and_links() -> None:
    """History, forwarded snapshots, and link extraction strip bot V2 footers but keep user cards."""
    builder = _media_builder()
    bot_card = build_v2_reply_container(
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
