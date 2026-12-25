"""Tests for the capability reference block a reply carries."""

from typing import TYPE_CHECKING, cast
from difflib import SequenceMatcher

import pytest

from discordbot.typings.llm import LLMConfig
from discordbot.typings.config import CooldownConfig
from discordbot.typings.models import RuntimeModelCatalog
from discordbot.cogs.gen_reply.context import ReplyContext
from discordbot.cogs.gen_reply.markers import (
    IMAGE_OPEN,
    MUSIC_OPEN,
    VIDEO_OPEN,
    VOICE_OPEN,
    DEEP_RESEARCH_OPEN,
)
from discordbot.cogs.gen_reply.prompts import (
    REPLY_PROMPT,
    MUSIC_INSTRUCTION,
    VIDEO_INSTRUCTION,
    INLINE_IMAGE_INSTRUCTION,
    DEEP_RESEARCH_INSTRUCTION,
    inline_tags_section,
    format_identity_model,
)
from discordbot.cogs.gen_reply.capabilities import CAPABILITIES_DOC, render_capabilities_block

from tests.helpers.casting import as_message
from tests.helpers.llm_input import request_input, iter_text_blocks
from tests.helpers.reply_fakes import (
    FakeAuthor,
    FakeMessage,
    _cog,
    _answer,
    _recorded,
    _text_event,
    _config_stub,
    _run_pipeline,
    _completed_event,
)

if TYPE_CHECKING:
    from openai.types.responses.response_input_param import EasyInputMessageParam

# Every switch at its default, which is on, plus a key: what the capability document describes.
_ALL_ON = LLMConfig.model_construct(gemini_api_key="test-key")


def test_capabilities_block_is_a_system_reference_block() -> None:
    """The reference rides as a `system` block so Gemini and Anthropic cache it across channels.

    With every switch on and a key the document goes out verbatim, so the block keeps the bytes
    a prefix cache has already seen.
    """
    block = render_capabilities_block(config=_ALL_ON)
    assert block["role"] == "system"
    content = block["content"]
    assert isinstance(content, str)
    assert content.partition("\n\n")[2] == CAPABILITIES_DOC


def _added_words(before: str, after: str) -> list[str]:
    """The words `after` says that `before` does not, read off a word-level diff."""
    old, new = before.split(), after.split()
    opcodes = SequenceMatcher(a=old, b=new, autojunk=False).get_opcodes()
    return [
        word
        for tag, _, _, start, end in opcodes
        if tag in ("replace", "insert")
        for word in new[start:end]
    ]


@pytest.mark.parametrize(
    argnames=("switched_off", "promises", "says_instead"),
    argvalues=[
        (
            {"feedback_enabled": False},
            ("feedback buttons", "regenerate the answer", "year-in-review", "recap button"),
            False,
        ),
        (
            {"cooldown": CooldownConfig(enabled=False)},
            ("AI-only cooldown", "cooldown notice"),
            False,
        ),
        (
            {"schedules_enabled": False},
            ("recurring reminders and tasks", "minimum 1-hour interval"),
            False,
        ),
        (
            {"file_api_enabled": False},
            (
                "to watch it and answer",
                "watch the TikTok video",
                "watch videos",
                "watch videos and Reels",
                "watch its video",
            ),
            True,
        ),
        (
            {"gemini_api_key": ""},
            (
                "write and record a short song",
                "generate a short video",
                "an image or a video (or",
                "YouTube",
                "to watch the video and answer",
                "to watch it and answer",
                "watch the TikTok video",
                "watch videos",
                "watch videos and Reels",
                "watch its video",
                "cited research report",
            ),
            True,
        ),
    ],
    ids=["feedback", "cooldown", "schedules", "file-api", "keyless"],
)
def test_capabilities_block_drops_each_promise_its_switch_turns_off(
    switched_off: dict[str, object], promises: tuple[str, ...], says_instead: bool
) -> None:
    """Each switch off, or the key gone, takes back exactly what it stops the bot delivering.

    A case names the promise by the document's own words, so a document edit that stops a gated
    passage matching fails here instead of reaching every such deployment. Each promise has to
    be in the full document first, or a stale one would pass by never having been there. Where
    the feature still exists in a lesser form (a link read as text, a command that only says it
    is off), the passage is reworded rather than cut, so the reference keeps describing it.
    """
    all_on = render_capabilities_block(config=_ALL_ON)["content"]
    content = render_capabilities_block(config=_ALL_ON.model_copy(update=switched_off))["content"]
    assert isinstance(all_on, str)
    assert isinstance(content, str)
    assert [promise for promise in promises if promise not in all_on] == []
    assert [promise for promise in promises if promise in content] == []
    assert "\n\n\n" not in content
    if says_instead:
        assert _added_words(before=all_on, after=content)


def test_capabilities_block_keeps_operator_only_ban_lift_when_cooldown_disabled() -> None:
    """Turning off `cooldown.enabled` strips only the cooldown sentence, keeping ban-lift text."""
    content = render_capabilities_block(
        config=_ALL_ON.model_copy(update={"cooldown": CooldownConfig(enabled=False)})
    )["content"]
    assert isinstance(content, str)
    assert "; only the operator can lift a ban." in content
    assert "AI-only cooldown" not in content


@pytest.mark.parametrize(
    argnames="switched_off",
    argvalues=[{"file_api_enabled": False}, {"gemini_api_key": ""}],
    ids=["file-api-off", "keyless"],
)
def test_capabilities_block_rewrites_social_video_sources_to_links_when_video_ingest_is_off(
    switched_off: dict[str, object],
) -> None:
    """When Files API video ingest is unavailable, Facebook/Instagram/Twitter fall back to link wording."""
    content = render_capabilities_block(config=_ALL_ON.model_copy(update=switched_off))["content"]
    assert isinstance(content, str)
    assert "mention to read post and loaded comments (videos stay links)." in content
    assert "mention to read post and comments (videos and Reels stay links)." in content
    assert (
        "mention (or in a reply) to read post, thread, and top replies (videos stay links)."
        in content
    )
    assert (
        "- **TikTok**: paste a public video link to expand it; mention (or in a reply) to answer from its caption."
        in content
    )


def _media_sentence(content: str) -> str:
    """The sentence listing the media a reply can produce, unwrapped onto one line."""
    after = content.split("when the moment calls for it: ", maxsplit=1)[1]
    return " ".join(after.split(" Attach", maxsplit=1)[0].split())


def test_capabilities_block_lists_the_media_still_on_as_one_sentence() -> None:
    """Without a Gemini key, the media list keeps voice and images as a natural sentence."""
    all_on = render_capabilities_block(config=_ALL_ON)["content"]
    assert isinstance(all_on, str)
    full = _media_sentence(content=all_on).removesuffix(".").split(", ")
    speak, images, _song, _video = (phrase.removeprefix("or ") for phrase in full)
    config = _ALL_ON.model_copy(update={"gemini_api_key": ""})
    content = render_capabilities_block(config=config)["content"]
    assert isinstance(content, str)
    assert _media_sentence(content=content) == f"{speak} or {images}."


@pytest.mark.parametrize("has_key", [True, False], ids=["with-key", "keyless"])
@pytest.mark.usefixtures("no_memory_review")
async def test_the_answer_is_told_only_what_the_deployment_can_run(has_key: bool) -> None:
    """The QA turn's reference and instructions follow whether a Gemini key is configured.

    With a key is the default deployment, whose prompt has to keep its bytes for the prefix
    cache: the reference is the document verbatim and the instructions are the reply prompt with
    every marker instruction appended. Keyless, voice and inline image stay on while the
    direct-to-Google markers are omitted and the reference is the gated render.
    """
    cog = _cog()
    cog.config = _config_stub(gemini_api_key="test-key" if has_key else "")
    message = FakeMessage(content="<@999> can you make me a song?", author=FakeAuthor(user_id=1))
    await _answer(cog=cog, message=as_message(fake=message)).stream_answer(
        system_prompt=REPLY_PROMPT, context=ReplyContext(), allow_research=True
    )

    (instructions,) = _recorded(cog).responses.create_instructions
    (answer_input,) = _recorded(cog).responses.create_inputs
    reference = cast("EasyInputMessageParam", answer_input[0])["content"]
    assert isinstance(reference, str)
    formatted_reply_prompt = format_identity_model(
        system_prompt=REPLY_PROMPT, model_label=RuntimeModelCatalog().slow_model.name
    )
    turn_context = next(
        text for _role, text in iter_text_blocks(request=answer_input) if "Available tags:" in text
    )
    available_tags_line = next(
        line for line in turn_context.splitlines() if line.startswith("Available tags:")
    )
    if has_key:
        expected_tags = inline_tags_section(gemini_key_configured=True, cooldown_enabled=True)
        assert instructions == f"{formatted_reply_prompt}\n{expected_tags}"
        assert reference.endswith(CAPABILITIES_DOC)
        assert MUSIC_OPEN in available_tags_line
        assert VIDEO_OPEN in available_tags_line
        assert DEEP_RESEARCH_OPEN in available_tags_line
    else:
        expected_tags = inline_tags_section(gemini_key_configured=False, cooldown_enabled=True)
        assert instructions == f"{formatted_reply_prompt}\n{expected_tags}"
        assert VOICE_OPEN in instructions
        assert INLINE_IMAGE_INSTRUCTION in instructions
        assert MUSIC_INSTRUCTION not in instructions
        assert VIDEO_INSTRUCTION not in instructions
        assert DEEP_RESEARCH_INSTRUCTION not in instructions
        assert VOICE_OPEN in available_tags_line
        assert IMAGE_OPEN in available_tags_line
        assert MUSIC_OPEN not in available_tags_line
        assert VIDEO_OPEN not in available_tags_line
        assert DEEP_RESEARCH_OPEN not in available_tags_line
        assert reference == render_capabilities_block(config=cog.config)["content"]
        assert "write and record a short song" not in reference


@pytest.mark.usefixtures("no_memory_review")
async def test_handle_message_reply_leads_with_the_capability_reference() -> None:
    """The feature reference leads the answer input.

    It is the one block that is byte-identical on every reply, so it rides in front of history
    where it costs the least against a prefix cache.
    """
    cog = _cog()

    message = FakeMessage(content="<@999> 你會做什麼", author=FakeAuthor(user_id=1))
    _recorded(cog).responses.stream_queue = [
        [_text_event(delta="好"), _completed_event(input_tokens=1, output_tokens=1)]
    ]

    await _run_pipeline(cog=cog, message=message)

    header = str(render_capabilities_block(config=cog.config)["content"]).split("\n", 1)[0]
    blocks = list(iter_text_blocks(request=request_input(responses=_recorded(cog).responses)))
    carried = [index for index, (_role, text) in enumerate(blocks) if text.startswith(header)]
    assert carried == [0]
    assert blocks[0][0] == "system"
    assert blocks[0][1] == str(render_capabilities_block(config=cog.config)["content"])
