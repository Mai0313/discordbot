"""Tests for the route and answer prompts."""

from __future__ import annotations

import pytest

from discordbot.cogs.gen_reply.recall import RecallCandidate
from discordbot.cogs.gen_reply.markers import (
    IMAGE_OPEN,
    MUSIC_OPEN,
    REACT_OPEN,
    VIDEO_OPEN,
    VOICE_OPEN,
    COOLDOWN_OPEN,
    WRITE_MEMORY_OPEN,
    DEEP_RESEARCH_OPEN,
    FORGET_MEMORY_OPEN,
    WRITE_SERVER_MEMORY_OPEN,
)
from discordbot.cogs.gen_reply.prompts import (
    IMAGE_PROMPT,
    REPLY_PROMPT,
    VIDEO_PROMPT,
    PERSONA_CHOICES,
    POCAT_APPEARANCE,
    REACT_INSTRUCTION,
    VIDEO_INSTRUCTION,
    ROUTE_RECALL_SECTION,
    INLINE_IMAGE_INSTRUCTION,
    route_prompt,
    inline_tags_section,
)
from discordbot.typings.context_budgets import LINK_REPLY_CHAIN_MAX_DEPTH
from discordbot.typings.discord_markdown import DISCORD_MARKDOWN_RULES
from discordbot.cogs.gen_reply.generation import SELF_REFERENCE_TAG
from discordbot.cogs.gen_reply.link_sources.registry import LINK_CONTEXT_SOURCES

from tests.helpers.casting import as_message
from tests.helpers.reply_fakes import (
    _ROUTE_CURRENT,
    _ROUTE_REFERENCE,
    FakeAuthor,
    FakeMessage,
    _cog,
    _recorded,
    _classifier,
    _run_pipeline,
)


def test_the_route_prompt_says_qa_draws_inline() -> None:
    """The route prompt tells the classifier that QA can draw illustrations inline."""
    prompt = route_prompt()

    assert "inline" in prompt
    assert "only possible on this route" not in prompt


def test_the_route_prompt_names_the_link_sources_as_measured() -> None:
    """Every registered link source is named in the route prompt with unified reply-chain rules."""
    prompt = route_prompt()

    for source in LINK_CONTEXT_SOURCES:
        assert f"`{source.name}`" in prompt
    assert f"up to {LINK_REPLY_CHAIN_MAX_DEPTH} hops up the reply chain" in prompt
    assert "must be in the latest message" not in prompt


@pytest.mark.usefixtures("no_memory_review")
async def test_the_route_call_uses_route_prompt() -> None:
    """A turn's route call sends `route_prompt()` matching `triage_tool_selection_enabled`."""
    cog = _cog()
    await _run_pipeline(
        cog=cog, message=FakeMessage(content="<@999> hi", author=FakeAuthor(user_id=1))
    )

    cog.config.triage_tool_selection_enabled = True
    await _run_pipeline(
        cog=cog, message=FakeMessage(content="<@999> hi again", author=FakeAuthor(user_id=1))
    )

    assert _recorded(cog).responses.parse_instructions == [
        route_prompt(available_tools=()),
        route_prompt(),
    ]


async def test_a_recall_turn_appends_its_section_to_route_prompt() -> None:
    """The recall section follows the route prompt when recall candidates exist."""
    cog = _cog()

    await _classifier(cog=cog, message=as_message(fake=FakeMessage())).classify(
        reference_messages=_ROUTE_REFERENCE,
        current_message=_ROUTE_CURRENT,
        recall_candidates={42: RecallCandidate(prompt_label="Boss(社群暱稱:李董)")},
        server_memory_block=None,
    )

    assert _recorded(cog).responses.parse_instructions == [route_prompt() + ROUTE_RECALL_SECTION]


def test_route_prompt_marks_bare_youtube_links_as_watch_video() -> None:
    """A bare YouTube link (or short nudge) addressed to the bot asks the bot to watch it."""
    prompt = route_prompt()

    assert "contains ONLY a YouTube link" in prompt
    assert "set `watch_video` to `true`" in prompt


@pytest.mark.parametrize("prompt_text", [IMAGE_PROMPT, VIDEO_PROMPT], ids=["image", "video"])
def test_media_refine_prompts_scope_recent_conversation_to_references(prompt_text: str) -> None:
    """Both media refine prompts restrict Recent conversation to resolving references only."""
    assert "Recent conversation" in prompt_text
    assert "resolve references, pronouns, or follow-up edits" in prompt_text


def test_the_route_prompt_defines_all_three_effort_grades() -> None:
    """The route prompt names only the three grades (`low`, `medium`, `high`)."""
    prompt = route_prompt()
    for grade in ("`low`", "`medium`", "`high`"):
        assert grade in prompt
    assert "three grades" in prompt
    assert "xhigh" not in prompt


def test_persona_choices_and_reply_prompt_discourage_repetitive_openers() -> None:
    """Persona and reply prompts keep tone-note examples optional and suppress clock-time openers."""
    assert "never a mandatory opening prefix" in PERSONA_CHOICES
    assert "Vary how you open replies" in PERSONA_CHOICES
    assert "never a mandatory opening prefix" in REPLY_PROMPT
    assert "message_created_at_asia_taipei" in REPLY_PROMPT
    assert (
        "do not open replies by announcing or commenting on the current clock time" in REPLY_PROMPT
    )


def test_persona_choices_overrides_banter_with_warmth_on_genuine_vulnerability() -> None:
    """Empathy guidance lives in `PERSONA_CHOICES`, overrides tone-note banter, and avoids disclaimers."""
    for prompt in (PERSONA_CHOICES, REPLY_PROMPT):
        assert "genuinely hurting, lonely, struggling, or expressing hopelessness" in prompt
        assert "set harsh banter, sarcasm, and roasting aside" in prompt
        assert "even if their tone note asks for teasing or profanity" in prompt
        assert "steady, authentic warmth" in prompt
        assert "canned disclaimers" in prompt


def test_route_prompt_renders_only_offered_answer_tools() -> None:
    """`route_prompt` exposes only the tools supported by the turn's answer model."""
    both = route_prompt(available_tools=("web_search", "url_fetch"))
    assert "`web_search`" in both
    assert "`url_fetch`" in both
    assert "`select_tools`" in both

    search_only = route_prompt(available_tools=("web_search",))
    assert "`web_search`" in search_only
    assert "url_fetch" not in search_only

    none = route_prompt(available_tools=())
    assert "leave it empty (`[]`)" in none
    assert "`web_search`" not in none
    assert "`url_fetch`" not in none


def test_reply_prompt_gates_tool_instructions_on_available_tools_context() -> None:
    """`REPLY_PROMPT` stays static and points the model at `Available tools` in turn context."""
    assert "Check `Available tools` in `Current Turn Context`" in REPLY_PROMPT
    assert "When `web_search` is listed in `Available tools`" in REPLY_PROMPT
    assert "When `url_fetch` is listed in `Available tools`" in REPLY_PROMPT
    assert "When a tool is NOT listed in `Available tools`" in REPLY_PROMPT


def test_reply_prompt_forbids_claiming_search_is_broken_when_tool_absent() -> None:
    """A missing `web_search` reflects the router's per-turn selection, never an outage."""
    assert "only reflects what the router selected for this single turn" in REPLY_PROMPT
    assert "never claim offline mode or broken search" in REPLY_PROMPT


def test_route_prompt_keeps_web_search_for_retry_nudges() -> None:
    """Retry and continuation nudges on an earlier lookup topic still select `web_search`."""
    prompt = route_prompt(available_tools=("web_search",))
    assert "`再講一次`" in prompt
    assert "`卡住了`" in prompt
    assert "`接續`" in prompt
    # The router sees no channel history, so the nudge must not depend on a visible earlier topic.
    assert "the topic it continues is not visible here" in prompt


def test_image_prompt_separates_in_place_edit_from_style_reference() -> None:
    """A style reference for another subject must not carry the reference subject's features."""
    assert "Edit it in place" in IMAGE_PROMPT
    assert "Borrow its art style" in IMAGE_PROMPT
    assert "Never copy the reference subject's hair, eyes, outfit" in IMAGE_PROMPT


def test_inline_tags_section_gates_deployment_switches_statically() -> None:
    """`inline_tags_section` unifies all 9 tags and gates only Gemini-key and cooldown switches."""
    always_on = (
        VOICE_OPEN,
        IMAGE_OPEN,
        WRITE_MEMORY_OPEN,
        FORGET_MEMORY_OPEN,
        WRITE_SERVER_MEMORY_OPEN,
        REACT_OPEN,
    )
    gemini_tags = (MUSIC_OPEN, VIDEO_OPEN, DEEP_RESEARCH_OPEN)

    all_on = inline_tags_section(gemini_key_configured=True, cooldown_enabled=True)
    assert "Available tags" in all_on
    for tag in (*always_on, *gemini_tags, COOLDOWN_OPEN):
        assert tag in all_on

    keyless = inline_tags_section(gemini_key_configured=False, cooldown_enabled=True)
    for tag in (*always_on, COOLDOWN_OPEN):
        assert tag in keyless
    for tag in gemini_tags:
        assert tag not in keyless

    no_cooldown = inline_tags_section(gemini_key_configured=True, cooldown_enabled=False)
    for tag in (*always_on, *gemini_tags):
        assert tag in no_cooldown
    assert COOLDOWN_OPEN not in no_cooldown


def test_route_prompt_covers_terse_image_edits_and_format_conversions() -> None:
    """Tightened IMAGE/VIDEO rules scope terse edits to bot images and keep non-media turns in QA."""
    prompt = route_prompt()

    assert "[attachment: image]" in prompt
    assert (
        "Without `[attachment: image]` on the current or Reference Message, NEVER route to IMAGE"
        in prompt
    )
    assert "explicitly asks to visually modify, edit, alter, transform" in prompt
    assert "Terse visual adjustment or refinement follow-ups" in prompt
    assert "qualify ONLY when directly replying to a Reference Message from the bot" in prompt
    assert "never when replying to another user's message" in prompt
    assert "Mixed turns that also ask a substantive text question" in prompt
    assert (
        "software, OS, game, or app UI how-to and troubleshooting questions on a screenshot"
        in prompt
    )
    assert "finding or searching for an existing image" in prompt
    assert "fetch, download, or repost an existing video from a URL" in prompt
    assert "music/audio/accompaniment/sheet-music requests" in prompt
    assert "轉成gif" in prompt
    assert "must NEVER route to VIDEO" in prompt
    assert "cannot transcode formats" in prompt
    assert "animate still image(s)" in prompt
    assert "belongs to VIDEO, not IMAGE" in prompt


def test_inline_image_instruction_forbids_claiming_completion_as_accomplished_fact() -> None:
    """Inline images render asynchronously, so prose must never claim they are already delivered."""
    assert "render asynchronously after your text reply" in INLINE_IMAGE_INSTRUCTION
    assert "never claim in prose that the image is already finished or delivered" in (
        INLINE_IMAGE_INSTRUCTION
    )
    assert INLINE_IMAGE_INSTRUCTION in inline_tags_section()


def test_reply_prompt_treats_speaker_quota_context_as_ground_truth_without_nagging() -> None:
    """`REPLY_PROMPT` treats speaker quota status as ground truth without nagging or USD leaks."""
    assert "Current speaker's AI quota status in `Current Turn Context`" in REPLY_PROMPT
    assert "authoritative ground truth" in REPLY_PROMPT
    assert "never invent dollar/USD limits" in REPLY_PROMPT
    assert "never nag unprompted" in REPLY_PROMPT
    assert "never cite `Current Turn Context`, databases, or internal mechanics" in REPLY_PROMPT


def test_react_instruction_enforces_restrained_single_unicode_emoji_policy() -> None:
    """`<react>` instruction enforces restrained triggering, single standard Unicode emoji, and full reply."""
    assert REACT_INSTRUCTION in inline_tags_section()
    assert "Default to omitting it" in REACT_INSTRUCTION
    assert "single standard Unicode emoji" in REACT_INSTRUCTION
    assert "custom Discord emoji" in REACT_INSTRUCTION
    assert "never omit your reply" in REACT_INSTRUCTION


def test_discord_markdown_rules_allows_horizontal_rules_for_code_sanitization() -> None:
    """`DISCORD_MARKDOWN_RULES` omits horizontal-rule bans while keeping other Discord limits."""
    assert "horizontal rules" not in DISCORD_MARKDOWN_RULES
    assert "`---`" not in DISCORD_MARKDOWN_RULES
    assert "###" in DISCORD_MARKDOWN_RULES
    assert "tables" in DISCORD_MARKDOWN_RULES
    assert "__text__" in DISCORD_MARKDOWN_RULES


def test_persona_choices_carries_visual_appearance_with_voice_and_outfit_guardrails() -> None:
    """`PERSONA_CHOICES` embeds Pocat's static appearance without altering her natural voice."""
    assert POCAT_APPEARANCE in PERSONA_CHOICES
    assert "describes appearance ONLY" in PERSONA_CHOICES
    assert 'verbal tics (such as "喵")' in PERSONA_CHOICES
    assert "Do not bring up your own appearance unprompted" in PERSONA_CHOICES
    assert "change clothes freely whenever the user asks for another outfit" in PERSONA_CHOICES


def test_media_instructions_and_director_prompts_cover_self_reference_and_concise_refs() -> None:
    """Inline and standalone media prompts cover self-reference, single-scene framing, and concise refs."""
    for instruction in (INLINE_IMAGE_INSTRUCTION, VIDEO_INSTRUCTION):
        assert 'self="true"' in instruction
        assert "3-view character turnaround reference sheet" in instruction
        assert "without redundantly re-describing visual details already clearly visible" in (
            instruction
        )

    for director in (IMAGE_PROMPT, VIDEO_PROMPT):
        assert POCAT_APPEARANCE in director
        assert SELF_REFERENCE_TAG in director
        assert "FINAL reference image" in director
        assert "never a 3-view turnaround sheet layout" in director
        assert "without redundantly re-describing visual details already clearly visible" in (
            director
        )
