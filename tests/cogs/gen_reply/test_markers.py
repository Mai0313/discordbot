"""Tests for parsing the inline markers out of an answer."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest

if TYPE_CHECKING:
    from collections.abc import Callable

from discordbot.cogs.gen_reply.markers import (
    MAX_MEMORY_NOTES,
    MAX_INLINE_IMAGES,
    CooldownRequest,
    InlineMediaPrompt,
    extract_inline_markers,
    scrub_markers_for_preview,
)
from discordbot.cogs.gen_reply.link_sources import defuse_markers


def test_extract_inline_markers_voice_keeps_content() -> None:
    """A <generate-voice> segment stays in the visible text; only the tags are stripped."""
    markers = extract_inline_markers(text="嗆爆你 <generate-voice>聽好了</generate-voice> 滾")
    assert markers.cleaned_text == "嗆爆你 聽好了 滾"
    assert markers.voice_text == "聽好了"
    assert markers.voice_requested is True
    assert markers.image_prompts == []


def test_extract_inline_markers_multiple_voice_segments_concatenate() -> None:
    """Multiple <generate-voice> segments concatenate into one spoken input, all content kept."""
    markers = extract_inline_markers(
        text="<generate-voice>第一</generate-voice>中間<generate-voice>第二</generate-voice>"
    )
    assert markers.voice_text == "第一\n第二"
    assert markers.cleaned_text == "第一中間第二"


def test_extract_inline_markers_voice_style_is_pulled_and_never_spoken() -> None:
    """A <voice-style> direction is hidden from the reply and kept out of the spoken text."""
    markers = extract_inline_markers(
        text="<voice-style>whispering</voice-style><generate-voice>晚安</generate-voice>"
        "<voice-style>shouting</voice-style>"
    )
    assert markers.voice_style == "whispering"
    assert markers.voice_text == "晚安"
    assert markers.cleaned_text == "晚安"


def test_extract_inline_markers_image_block_removed() -> None:
    """An <generate-image> block (tags AND content) is pulled from the visible reply."""
    markers = extract_inline_markers(
        text="看這張\n<generate-image>a red cat on a sofa</generate-image>"
    )
    assert markers.image_prompts == [
        InlineMediaPrompt(prompt="a red cat on a sofa", use_self_reference=False)
    ]
    assert "<generate-image>" not in markers.cleaned_text
    assert "a red cat" not in markers.cleaned_text
    assert markers.cleaned_text == "看這張"
    assert markers.voice_requested is False


def test_extract_inline_markers_multiple_image_blocks_in_order() -> None:
    """Every <generate-image> block becomes an image request, kept in document order."""
    markers = extract_inline_markers(
        text="先看\n<generate-image>a red cat</generate-image>\n再看\n<generate-image>a blue dog</generate-image>"
    )
    assert markers.image_prompts == [
        InlineMediaPrompt(prompt="a red cat"),
        InlineMediaPrompt(prompt="a blue dog"),
    ]
    assert "<generate-image>" not in markers.cleaned_text
    assert "red cat" not in markers.cleaned_text
    assert "blue dog" not in markers.cleaned_text


def test_extract_inline_markers_closed_then_unclosed_image_both_pulled() -> None:
    """A complete block plus a trailing unclosed <generate-image> are both captured, in order."""
    markers = extract_inline_markers(
        text="看\n<generate-image>a red cat</generate-image>\n還有\n<generate-image>a blue dog"
    )
    assert markers.image_prompts == [
        InlineMediaPrompt(prompt="a red cat"),
        InlineMediaPrompt(prompt="a blue dog"),
    ]
    assert "<generate-image>" not in markers.cleaned_text


def test_extract_inline_markers_unclosed_image_is_pulled() -> None:
    """An unclosed trailing <generate-image> (model forgot to close) never leaks its description."""
    markers = extract_inline_markers(text="來囉\n<generate-image>a sunset over the sea")
    assert markers.image_prompts == [InlineMediaPrompt(prompt="a sunset over the sea")]
    assert "<generate-image>" not in markers.cleaned_text
    assert "sunset" not in markers.cleaned_text
    assert markers.cleaned_text == "來囉"


_CLIP_MARKERS = pytest.mark.parametrize(
    ("tag", "field", "expected"),
    [
        ("generate-music", "music_prompt", lambda body: body),
        ("generate-video", "video_prompt", lambda body: InlineMediaPrompt(prompt=body)),
    ],
)


@_CLIP_MARKERS
def test_extract_inline_markers_clip_block_removed(
    tag: str, field: str, expected: Callable[[str], object]
) -> None:
    """A `<generate-music>` / `<generate-video>` block (tags AND content) is pulled from the reply."""
    markers = extract_inline_markers(text=f"動起來\n<{tag}>a wave crashing on rocks</{tag}>")
    assert getattr(markers, field) == expected("a wave crashing on rocks")
    assert f"<{tag}>" not in markers.cleaned_text
    assert "wave" not in markers.cleaned_text
    assert markers.cleaned_text == "動起來"


@_CLIP_MARKERS
def test_extract_inline_markers_only_first_clip_block_kept(
    tag: str, field: str, expected: Callable[[str], object]
) -> None:
    """Only the first non-empty clip block is kept (a single clip per reply)."""
    markers = extract_inline_markers(
        text=f"<{tag}>first scene</{tag}>中間<{tag}>second scene</{tag}>"
    )
    assert getattr(markers, field) == expected("first scene")
    assert f"<{tag}>" not in markers.cleaned_text
    assert "second scene" not in markers.cleaned_text


@_CLIP_MARKERS
def test_extract_inline_markers_unclosed_clip_is_pulled(
    tag: str, field: str, expected: Callable[[str], object]
) -> None:
    """An unclosed trailing clip tag (model forgot to close) never leaks its description."""
    markers = extract_inline_markers(text=f"等我一下\n<{tag}>a slow zoom over a city")
    assert getattr(markers, field) == expected("a slow zoom over a city")
    assert f"<{tag}>" not in markers.cleaned_text
    assert "zoom" not in markers.cleaned_text
    assert markers.cleaned_text == "等我一下"


def test_extract_inline_markers_ignores_real_html_svg_ssml_tags() -> None:
    """A reply that only SHOWS `<video>` / `<image>` / `<voice>` example markup is left untouched.

    The markers are hyphenated (`generate-*`) precisely so a real HTML `<video>`, SVG `<image>`, or
    SSML `<voice>` tag the answer is explaining is never mistaken for a generation request, even
    when it is not wrapped in a code block.
    """
    text = (
        "HTML 的 <video></video> 嵌入影片,SVG 用 <image href='a.png'/>,"
        "SSML 用 <voice>Hi</voice> 指定嗓音。"
    )
    markers = extract_inline_markers(text=text)
    # No generation is triggered and the whole explanation survives verbatim.
    assert markers.video_prompt is None
    assert markers.image_prompts == []
    assert markers.voice_requested is False
    assert markers.cleaned_text == text


def test_extract_inline_markers_memory_notes_are_pulled_per_kind() -> None:
    """The three memory tags are collected separately and none of them reaches the reader.

    A note is instruction to the memory pipeline, so it is pulled whole like an image block
    rather than left visible like a voice span: a reply that recites what it just recorded reads
    as the bot talking about itself instead of answering.
    """
    markers = extract_inline_markers(
        text=(
            "沒問題<write-memory>使用者希望用繁體中文回覆</write-memory>"
            "<forget-memory>使用者已經不住台中了</forget-memory>"
            "<write-server-memory>這個社群把週五叫做炸雞日</write-server-memory>,還有什麼要問的"
        )
    )
    assert markers.memory_notes == ["使用者希望用繁體中文回覆"]
    assert markers.forget_notes == ["使用者已經不住台中了"]
    assert markers.server_memory_notes == ["這個社群把週五叫做炸雞日"]
    assert markers.cleaned_text == "沒問題,還有什麼要問的"


def test_extract_inline_markers_server_memory_tag_is_not_read_as_a_user_one() -> None:
    """`<write-server-memory>` shares a prefix with `<write-memory>` and must not be split by it."""
    markers = extract_inline_markers(
        text="<write-server-memory>這裡週五吃炸雞</write-server-memory>"
    )
    assert markers.server_memory_notes == ["這裡週五吃炸雞"]
    assert markers.memory_notes == []
    assert markers.cleaned_text == ""


def test_extract_inline_markers_unclosed_memory_note_is_pulled() -> None:
    """An unclosed trailing memory tag still never leaks the note into the visible reply."""
    markers = extract_inline_markers(text="好喔\n<forget-memory>使用者不再玩那款遊戲")
    assert markers.forget_notes == ["使用者不再玩那款遊戲"]
    assert markers.cleaned_text == "好喔"


def test_extract_inline_markers_caps_memory_notes_per_kind() -> None:
    """A model that emits a note per sentence is trimmed rather than trusted.

    The cap is a sanity bound, not a Discord limit: the evaluator downstream still decides
    whether any kept note survives, but a turn producing twenty notes has misread the
    instruction and should not be able to flood the raw file with them.
    """
    text = "".join(f"<write-memory>note {index}</write-memory>" for index in range(12))
    markers = extract_inline_markers(text=text)
    assert markers.memory_notes == [f"note {index}" for index in range(MAX_MEMORY_NOTES)]


def test_extract_inline_markers_caps_images_but_counts_every_request() -> None:
    """Extraction keeps the first `MAX_INLINE_IMAGES` descriptions and still counts the rest."""
    text = "".join(
        f"<generate-image>image {index}</generate-image>" for index in range(MAX_INLINE_IMAGES + 3)
    )
    markers = extract_inline_markers(text=text)
    assert markers.image_prompts == [
        InlineMediaPrompt(prompt=f"image {index}") for index in range(MAX_INLINE_IMAGES)
    ]
    assert markers.image_requests == MAX_INLINE_IMAGES + 3


def test_scrub_markers_for_preview_hides_a_streaming_memory_note() -> None:
    """A half-streamed memory tag must not flicker into the live preview.

    The preview is edited as deltas arrive, so a note that becomes invisible only at finalize
    time would still be readable in the channel for the seconds before that.
    """
    assert scrub_markers_for_preview(text="好的 <write-memory>使用者喜歡") == "好的"
    assert scrub_markers_for_preview(text="好的 <write-mem") == "好的"
    assert scrub_markers_for_preview(text="好的 <write-server-memory>這裡") == "好的"


def test_scrub_markers_for_preview_hides_streaming_fragments() -> None:
    """Markers arriving mid-stream are hidden from the live preview before the final extract."""
    # A partial trailing tag is trimmed; the content before it stays.
    assert scrub_markers_for_preview(text="嗆你 <generate-voi") == "嗆你"
    # A complete <generate-voice> pair is stripped but its content stays visible.
    assert (
        scrub_markers_for_preview(text="嗆你 <generate-voice>聽好</generate-voice>") == "嗆你 聽好"
    )
    # An unclosed <generate-image> open and everything after it is hidden whole (the block is pulled).
    assert scrub_markers_for_preview(text="看這 <generate-image>a red ca") == "看這"
    # A complete <generate-image> block is removed whole.
    assert (
        scrub_markers_for_preview(text="看這<generate-image>a cat</generate-image>之後")
        == "看這之後"
    )
    # A still-streaming <generate-video> open and a complete block are both hidden whole.
    assert scrub_markers_for_preview(text="動起來 <generate-video>a wa") == "動起來"
    assert (
        scrub_markers_for_preview(text="看這<generate-video>a wave</generate-video>之後")
        == "看這之後"
    )
    assert scrub_markers_for_preview(text="正常文字") == "正常文字"


def test_deep_research_block_is_pulled_and_brief_captured() -> None:
    markers = extract_inline_markers(
        text="好喔幫你查 <deep-research>研究 TPU 的競爭格局</deep-research> 等等貼到 thread"
    )
    assert markers.research_brief == "研究 TPU 的競爭格局"
    assert "TPU" not in markers.cleaned_text
    assert "thread" in markers.cleaned_text


def test_unclosed_trailing_deep_research_is_still_pulled() -> None:
    markers = extract_inline_markers(text="開查囉 <deep-research>研究量子計算最新進展")
    assert markers.research_brief == "研究量子計算最新進展"
    assert "量子" not in markers.cleaned_text


def test_deep_research_coexists_with_voice() -> None:
    markers = extract_inline_markers(
        text="<generate-voice>馬上幫你查</generate-voice> <deep-research>研究 X</deep-research>"
    )
    assert markers.voice_requested
    assert "馬上幫你查" in markers.cleaned_text
    assert markers.research_brief == "研究 X"
    assert "X" not in markers.cleaned_text


def test_scrub_hides_deep_research_mid_stream() -> None:
    assert "TPU" not in scrub_markers_for_preview(text="好喔 <deep-research>研究 TPU")


def test_no_marker_leaves_text_and_brief_untouched() -> None:
    markers = extract_inline_markers(text="這只是一般回覆,沒有任何 marker")
    assert markers.research_brief is None
    assert markers.cooldown is None
    assert markers.cleaned_text == "這只是一般回覆,沒有任何 marker"


def test_cooldown_marker_parses_speaker_and_user_id_variants_with_cap_one() -> None:
    """`<cooldown>` supports bare and `user_id` forms (quoted/unquoted/case-insensitive), cap 1."""
    speaker = extract_inline_markers(
        text='下去冷靜冷靜<cooldown>repeated spam</cooldown><cooldown user_id="222">second</cooldown>'
    )
    assert speaker.cleaned_text == "下去冷靜冷靜"
    assert speaker.cooldown == CooldownRequest(target_user_id=None, reason="repeated spam")

    for tag in (
        '<cooldown user_id="123456">troll</cooldown>',
        "<cooldown user_id='123456'>troll</cooldown>",
        "<cooldown user_id=123456>troll</cooldown>",
        '<COOLDOWN  USER_ID = "123456" >troll</COOLDOWN>',
    ):
        parsed = extract_inline_markers(text=f"送你大禮包\n{tag}")
        assert parsed.cleaned_text == "送你大禮包"
        assert parsed.cooldown == CooldownRequest(target_user_id=123456, reason="troll")


def test_cooldown_marker_strips_invalid_empty_unclosed_and_stray_tags() -> None:
    """Invalid attributes, empty bodies, unclosed tags, and stray tags never leak to Discord."""
    for bad in (
        '滾 <cooldown user_id="abc">bad</cooldown>',
        '滾 <cooldown user_id="0">zero</cooldown>',
        '滾 <cooldown foo="123">unknown</cooldown>',
        "滾 <cooldown>   </cooldown>",
        "滾 </cooldown>",
        '滾 <cooldown user_id="123">',
        '滾 <cooldown user_id="123',
    ):
        parsed = extract_inline_markers(text=bad)
        assert parsed.cooldown is None
        assert parsed.cleaned_text == "滾"

    unclosed = extract_inline_markers(text='下去 <cooldown user_id="987">flooding gibberish')
    assert unclosed.cleaned_text == "下去"
    assert unclosed.cooldown == CooldownRequest(target_user_id=987, reason="flooding gibberish")


def test_scrub_markers_for_preview_and_defuse_markers_handle_cooldown_attributes() -> None:
    """Streaming preview hides partial `<cooldown...` tags and `defuse_markers` neutralizes attrs."""
    for partial in (
        "下去 <co",
        "下去 <cooldown",
        "下去 <cooldown ",
        '下去 <cooldown user_id="123',
        '下去 <cooldown user_id="123">spam',
        '下去 <cooldown user_id="123">spam</cooldown>',
    ):
        assert scrub_markers_for_preview(text=partial) == "下去"

    assert (
        defuse_markers(text='<cooldown user_id="12345">spam</cooldown>')
        == "(cooldown)spam(cooldown)"
    )
    assert defuse_markers(text="<COOLDOWN>spam</COOLDOWN>") == "(COOLDOWN)spam(COOLDOWN)"


@pytest.mark.parametrize(
    "emoji",
    [
        "😂",
        "💀",
        "🤨",
        "❤️",
        "❤",
        "🔥",
        "✨",
        "👍🏽",
        "👨‍👩‍👧‍👦",
        "👩‍💻",
        "🏳️‍🌈",
        "❤️‍🔥",
        "🐦‍🔥",
        "🇹🇼",
        "🇺🇸",
        "🏴󠁧󠁢󠁥󠁮󠁧󠁿",
        "1️⃣",
        "#️⃣",
        "*️⃣",
    ],
)
def test_react_marker_accepts_single_standard_unicode_emoji(emoji: str) -> None:
    """`<react>` accepts one standard Unicode emoji (including VS16, skin tone, ZWJ, flags, keycaps)."""
    markers = extract_inline_markers(text=f"笑死<react> {emoji} </react>")
    assert markers.reaction_emoji == emoji
    assert markers.cleaned_text == "笑死"


@pytest.mark.parametrize(
    "invalid",
    [
        "<:pepe:123456789>",
        "<a:dance:123456789>",
        ":joy:",
        "haha",
        "123",
        "1",
        "#",
        "*",
        "!",
        "好",
        "   ",
        "",
        "😂😂",
        "😂 💀",
        "🇹🇼🇺🇸",
        "🇹",
        "🏽",
        "😂\u200d",
        "\u200d😂",
        "❤\ufe0e",
    ],
)
def test_react_marker_rejects_non_single_standard_unicode_emoji(invalid: str) -> None:
    """Custom Discord emoji, shortcodes, plain text, whitespace, and multi-emoji are ignored cleanly."""
    markers = extract_inline_markers(text=f"普通回覆<react>{invalid}</react>")
    assert markers.reaction_emoji is None
    assert markers.cleaned_text == "普通回覆"


def test_react_marker_keeps_first_valid_and_strips_all_including_unclosed() -> None:
    """Multiple `<react>` blocks keep the first valid emoji; unclosed trailing opens never leak."""
    both_valid = extract_inline_markers(text="好笑<react>😂</react><react>💀</react>")
    assert both_valid.reaction_emoji == "😂"
    assert both_valid.cleaned_text == "好笑"

    invalid_then_valid = extract_inline_markers(text="好笑<react>:joy:</react><react>🤨</react>")
    assert invalid_then_valid.reaction_emoji == "🤨"
    assert invalid_then_valid.cleaned_text == "好笑"

    unclosed_valid = extract_inline_markers(text="太扯<react>💀")
    assert unclosed_valid.reaction_emoji == "💀"
    assert unclosed_valid.cleaned_text == "太扯"

    unclosed_invalid = extract_inline_markers(text="太扯<react>not an emoji")
    assert unclosed_invalid.reaction_emoji is None
    assert unclosed_invalid.cleaned_text == "太扯"


def test_scrub_markers_for_preview_and_defuse_markers_handle_react() -> None:
    """Live preview hides partial/unclosed/complete `<react>` tags and `defuse_markers` neutralizes them."""
    for partial in ("笑死 <re", "笑死 <react", "笑死 <react>😂", "笑死 <react>😂</react>"):
        assert scrub_markers_for_preview(text=partial) == "笑死"

    assert defuse_markers(text="<react>😂</react>") == "(react)😂(react)"
    assert defuse_markers(text="<REACT>💀</REACT>") == "(REACT)💀(REACT)"


def test_media_markers_parse_self_attribute_variants_and_mixed_blocks() -> None:
    """`<generate-image>` and `<generate-video>` support optional `self="true"` cleanly."""
    for tag in (
        '<generate-image self="true">drinking coffee</generate-image>',
        "<generate-image self='true'>drinking coffee</generate-image>",
        "<generate-image self=true>drinking coffee</generate-image>",
        '<GENERATE-IMAGE  SELF = "TRUE" >drinking coffee</GENERATE-IMAGE>',
    ):
        parsed = extract_inline_markers(text=f"來囉\n{tag}")
        assert parsed.cleaned_text == "來囉"
        assert parsed.image_prompts == [
            InlineMediaPrompt(prompt="drinking coffee", use_self_reference=True)
        ]

    for tag in (
        '<generate-image self="false">a plain apple</generate-image>',
        '<generate-image notself="true">a plain apple</generate-image>',
        '<generate-image self="trueish">a plain apple</generate-image>',
    ):
        parsed = extract_inline_markers(text=f"看\n{tag}")
        assert parsed.cleaned_text == "看"
        assert parsed.image_prompts == [
            InlineMediaPrompt(prompt="a plain apple", use_self_reference=False)
        ]

    mixed = extract_inline_markers(
        text=(
            '兩張<generate-image self="true">pocat smiling</generate-image>'
            "<generate-image>an apple</generate-image>"
        )
    )
    assert mixed.cleaned_text == "兩張"
    assert mixed.image_prompts == [
        InlineMediaPrompt(prompt="pocat smiling", use_self_reference=True),
        InlineMediaPrompt(prompt="an apple", use_self_reference=False),
    ]

    unclosed_img = extract_inline_markers(text='看\n<generate-image self="true">pocat waving')
    assert unclosed_img.cleaned_text == "看"
    assert unclosed_img.image_prompts == [
        InlineMediaPrompt(prompt="pocat waving", use_self_reference=True)
    ]

    video = extract_inline_markers(
        text='動起來<generate-video self="true">pocat dancing</generate-video>'
    )
    assert video.cleaned_text == "動起來"
    assert video.video_prompt == InlineMediaPrompt(prompt="pocat dancing", use_self_reference=True)

    unclosed_vid = extract_inline_markers(text="動起來\n<generate-video self='true'>pocat waving")
    assert unclosed_vid.cleaned_text == "動起來"
    assert unclosed_vid.video_prompt == InlineMediaPrompt(
        prompt="pocat waving", use_self_reference=True
    )

    for stray in (
        '嗯 <generate-image self="true">',
        '嗯 <generate-image self="tr',
        "嗯 </generate-image>",
        '嗯 <generate-video self="true">',
        '嗯 <generate-video self="tr',
        "嗯 </generate-video>",
    ):
        parsed = extract_inline_markers(text=stray)
        assert parsed.cleaned_text == "嗯"
        assert parsed.image_prompts == []
        assert parsed.video_prompt is None


def test_scrub_markers_for_preview_and_defuse_markers_handle_media_self_attributes() -> None:
    """Streaming preview hides partial attribute-bearing media tags and `defuse_markers` neutralizes them."""
    for partial in (
        "看 <generate-im",
        "看 <generate-image",
        "看 <generate-image ",
        '看 <generate-image self="tr',
        '看 <generate-image self="true">pocat',
        '看 <generate-image self="true">pocat</generate-image>',
        "動 <generate-vi",
        "動 <generate-video",
        '動 <generate-video self="tr',
        '動 <generate-video self="true">pocat',
        '動 <generate-video self="true">pocat</generate-video>',
    ):
        assert scrub_markers_for_preview(text=partial) == partial[0]

    assert (
        defuse_markers(text='<generate-image self="true">pocat</generate-image>')
        == "(generate-image)pocat(generate-image)"
    )
    assert (
        defuse_markers(text="<GENERATE-VIDEO SELF='true'>pocat</GENERATE-VIDEO>")
        == "(GENERATE-VIDEO)pocat(GENERATE-VIDEO)"
    )
