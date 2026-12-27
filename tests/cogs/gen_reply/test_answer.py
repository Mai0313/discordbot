"""Tests for the QA answer turn."""

from __future__ import annotations

import json
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, cast
import asyncio
from datetime import UTC, datetime, timedelta

import httpx2
from openai import Timeout, APIError, AsyncOpenAI
import pytest
from openai.types.responses.response_input_param import EasyInputMessageParam
from openai.types.responses.response_input_file_param import ResponseInputFileParam
from openai.types.responses.response_input_text_param import ResponseInputTextParam
from openai.types.responses.response_input_image_param import ResponseInputImageParam

from discordbot.utils.ai_ban import (
    get_active_restriction,
    list_user_restrictions,
    record_user_restriction,
)
from discordbot.typings.config import CooldownConfig
from discordbot.typings.memory import MemoryCredits
from discordbot.typings.models import (
    ModelSettings,
    AnswerToolName,
    SlowModelSettings,
    RouteClassification,
    RuntimeModelCatalog,
    RecallRouteClassification,
)
from discordbot.typings.timeouts import (
    ANSWER_STREAM_MAX_RETRIES,
    ANSWER_STREAM_READ_TIMEOUT_SECONDS,
)
from discordbot.utils.model_pricing import TokenPricing
from discordbot.utils.llm_transcript import USAGE_FOOTER_RE
from discordbot.cogs.gen_reply.answer import (
    RegenOptions,
    count_media_parts,
    apply_anthropic_cache_control,
)
from discordbot.services.memory.store import user_scope, server_scope
from discordbot.cogs.gen_reply.context import ReplyContext, render_turn_context_block
from discordbot.cogs.gen_reply.prompts import COOLDOWN_INSTRUCTION
from discordbot.cogs.gen_reply.surface import TurnSurface, ScheduledTurnTrigger
from discordbot.services.memory.writer import MemoryWriterAI, RawMemoryDraft, MemoryObservation
from discordbot.services.memory.prompts import PHASE1_EVALUATOR_PROMPT
from discordbot.cogs.gen_reply.streaming import MEMORY_PENDING_NOTE, IncompleteAnswerError
from discordbot.cogs.gen_reply.generation import (
    MusicClip,
    RenderedMedia,
    ImageGenerator,
    MusicGenerator,
    VoiceGenerator,
    MediaRenderTelemetry,
    MediaGenerationResult,
)
from discordbot.cogs.gen_reply.status_marks import ANSWER_EMOJI, YOUTUBE_EMOJI
from discordbot.cogs.gen_reply.feedback_store import load_reply_turn
from discordbot.services.memory.server_prompts import SERVER_PHASE1_EVALUATOR_PROMPT

from tests.helpers.memory import FakeMemoryClient, drain_memory_turns, wait_for_persisted_writes
from tests.helpers.casting import as_message, make_forbidden, make_not_found
from tests.helpers.gen_reply import FakeGeminiClient, interactions_turn_events
from tests.helpers.reply_fakes import (
    FAKE_MESSAGE_CREATED_AT,
    FakeAuthor,
    FakeMessage,
    _cog,
    _answer,
    _recorded,
    _seed_fact,
    _seed_alias,
    _text_event,
    _config_stub,
    _run_pipeline,
    _completed_event,
    _incomplete_event,
    _install_streamer,
    _stream_events_from,
    _mid_stream_unavailable,
    _assert_runtime_time_context,
)
from tests.helpers.logfire_capture import capture_logs

if TYPE_CHECKING:
    from collections.abc import AsyncIterator

    from pydantic import BaseModel
    from openai.types.responses import ResponseStreamEvent
    from openai.types.responses.response_input_param import ResponseInputParam

    from discordbot.cogs.gen_reply.cog import ReplyGeneratorCogs


def test_render_turn_context_block_carries_time_location_and_trailing_gap() -> None:
    """Turn context carries Discord's message timestamp, id-only location, and optional gap.

    Deliberately id-only: the guild NAME is owner-controlled text so it must never appear.
    """
    message = FakeMessage(content="hi")

    guild_block = render_turn_context_block(
        message_created_at=message.created_at,
        guild_id=424242,
        trailing_gap="==== 2 hours later ====",
        guild_member_count=3,
    )
    guild_text = cast("list[dict[str, str]]", guild_block["content"])[0]["text"]
    assert guild_block["role"] == "user"
    assert "2026-06-10T11:04:05+08:00" in guild_text
    assert "Treat `message_created_at_asia_taipei` as now for this reply." in guild_text
    assert "guild id 424242, 3 members including bots" in guild_text
    assert "Test Guild" not in guild_text
    assert "==== 2 hours later ====" in guild_text

    singular_block = render_turn_context_block(
        message_created_at=message.created_at, guild_id=424242, guild_member_count=1
    )
    singular_text = cast("list[dict[str, str]]", singular_block["content"])[0]["text"]
    assert "guild id 424242, 1 member including bots" in singular_text

    no_count_block = render_turn_context_block(
        message_created_at=message.created_at, guild_id=424242, guild_member_count=0
    )
    no_count_text = cast("list[dict[str, str]]", no_count_block["content"])[0]["text"]
    assert "guild id 424242)" in no_count_text
    assert "including bots" not in no_count_text

    bool_count_block = render_turn_context_block(
        message_created_at=message.created_at, guild_id=424242, guild_member_count=True
    )
    bool_count_text = cast("list[dict[str, str]]", bool_count_block["content"])[0]["text"]
    assert "guild id 424242)" in bool_count_text
    assert "including bots" not in bool_count_text

    dm_block = render_turn_context_block(
        message_created_at=message.created_at, guild_id=None, guild_member_count=5
    )
    dm_text = cast("list[dict[str, str]]", dm_block["content"])[0]["text"]
    assert "424242" not in dm_text
    assert "including bots" not in dm_text
    assert "direct message (DM)" in dm_text
    assert "later ====" not in dm_text


@pytest.mark.parametrize(argnames="guild_id", argvalues=[424242, None], ids=["guild", "dm"])
@pytest.mark.usefixtures("no_memory_review")
async def test_the_answer_is_told_where_its_turn_happens(guild_id: int | None) -> None:
    """Per-turn location and time ride in `input` while `instructions` stays 100% static."""
    cog = _cog()
    message = FakeMessage(content="<@999> hi", author=FakeAuthor(user_id=1))
    message.guild = None
    typed_message = as_message(fake=message)
    surface = TurnSurface(
        message=typed_message, guild_id=guild_id, guild_member_count=3 if guild_id else None
    )

    await _run_pipeline(cog=cog, message=message, surface=surface)

    (instructions,) = _recorded(cog).responses.create_instructions
    (answer_input,) = _recorded(cog).responses.create_inputs
    assert "424242" not in instructions
    assert "including bots" not in instructions
    assert "2026-06-10T11:04:05+08:00" not in instructions
    input_text = str(answer_input)
    assert ("guild id 424242, 3 members including bots" in input_text) is (guild_id is not None)
    assert ("direct message (DM)" in input_text) is (guild_id is None)
    assert "2026-06-10T11:04:05+08:00" in input_text


@pytest.mark.parametrize("has_key", [True, False], ids=["with-key", "keyless"])
@pytest.mark.usefixtures("no_memory_review")
async def test_answer_passes_inline_generators_for_configured_backends(
    monkeypatch: pytest.MonkeyPatch, has_key: bool
) -> None:
    """Image always rides QA; voice requires the proxy key, music and video `gemini_api_key`."""
    cog = _cog()
    cog.config = _config_stub(
        api_key="proxy-key" if has_key else "", gemini_api_key="test-key" if has_key else ""
    )
    cog.toolkit.__dict__["voice_generator"] = VoiceGenerator(
        client=FakeGeminiClient(), model_name="tts-test"
    )
    built = _install_streamer(monkeypatch=monkeypatch)
    logged = capture_logs(monkeypatch=monkeypatch, level="info")

    message = FakeMessage(content="<@999> hi", author=FakeAuthor(user_id=1))
    await _answer(cog=cog, message=as_message(fake=message)).stream_answer(
        system_prompt="SYS", context=ReplyContext(), allow_research=True
    )

    assert isinstance(built[0]["voice_generator"], VoiceGenerator) is has_key
    assert isinstance(built[0]["image_generator"], ImageGenerator)
    assert (built[0]["music_generator"] is not None) is has_key
    assert (built[0]["video_generator"] is not None) is has_key
    dispatch = next(fields for text, fields in logged if text == "gen_reply answer dispatch")
    assert dispatch["markers"] == (
        "generate-voice,voice-style,generate-image,generate-music,generate-video,deep-research,write-memory,forget-memory,write-server-memory,set-schedule,stop-schedule,remove-schedule,cooldown,react"
        if has_key
        else "generate-voice,voice-style,generate-image,write-memory,forget-memory,write-server-memory,set-schedule,stop-schedule,remove-schedule,cooldown,react"
    )


@pytest.mark.parametrize("is_regen", [False, True], ids=["first-reply", "regen"])
@pytest.mark.usefixtures("no_memory_review")
async def test_only_a_first_reply_may_repost_its_buried_preview(
    monkeypatch: pytest.MonkeyPatch, is_regen: bool
) -> None:
    """A regeneration replaces a reply the user asked about, so it stays where it landed."""
    cog = _cog()
    built = _install_streamer(monkeypatch=monkeypatch)
    message = FakeMessage(content="<@999> hi", author=FakeAuthor(user_id=1))

    await _answer(cog=cog, message=as_message(fake=message)).stream_answer(
        system_prompt="SYS",
        context=ReplyContext(),
        regen=RegenOptions(regen_of_reply_message_id=100, regen_count=1) if is_regen else None,
    )

    assert built[0]["repost_buried_preview"] is not is_regen


class _FakeInteractionsResource:
    """Records Interactions answer calls and returns a fake event stream."""

    def __init__(self, events: list[SimpleNamespace]) -> None:
        """Stores the events each create() will stream and a call recorder."""
        self._events = events
        self.calls: list[SimpleNamespace] = []

    async def create(  # noqa: PLR0913 -- mirrors the Interactions create signature
        self,
        model: str,
        system_instruction: str,
        input: list[object],  # noqa: A002 -- SDK parameter
        environment: str,
        generation_config: object,
        stream: bool,
        tools: list[object] | None = None,
    ) -> AsyncIterator[ResponseStreamEvent]:
        """Records the call and returns the fake Interactions event stream."""
        del environment, stream
        self.calls.append(
            SimpleNamespace(
                model=model,
                system_instruction=system_instruction,
                input=input,
                generation_config=generation_config,
                tools=tools,
            )
        )
        return _stream_events_from(events=self._events)


@pytest.mark.usefixtures("no_memory_review")
async def test_youtube_qa_uses_interactions_backend(monkeypatch: pytest.MonkeyPatch) -> None:
    """A watched YouTube URL streams the answer through Interactions, not Responses.

    The graded effort is sent straight through as the Interactions thinking_level.
    """
    monkeypatch.setattr(
        RuntimeModelCatalog,
        "slow_candidates",
        property(lambda _self: (SlowModelSettings(name="gemini-test", effort="high"),)),
    )
    cog = _cog()
    cog.config = _config_stub(gemini_api_key="test-key")
    interactions = _FakeInteractionsResource(events=interactions_turn_events())
    cog.toolkit.__dict__["gemini_client"] = FakeGeminiClient(interactions=interactions)

    url = "https://youtu.be/jNQXAC9IVRw"
    message = FakeMessage(content=f"<@999> 總結這影片 {url}", author=FakeAuthor(user_id=1))
    assert message.guild is not None
    message.guild.id = 424242
    turn_context = render_turn_context_block(
        message_created_at=message.created_at, guild_id=424242
    )
    await _answer(cog=cog, message=as_message(fake=message)).stream_answer(
        system_prompt="SYS",
        context=ReplyContext(turn_context_block=turn_context),
        effort="medium",
        yt_url=url,
    )

    # The Responses answer stream was never used; the Interactions one was, with the video part.
    assert _recorded(cog).responses.create_streams == []
    assert len(interactions.calls) == 1
    assert interactions.calls[0].generation_config["thinking_level"] == "medium"
    last_step_parts = interactions.calls[0].input[-1]["content"]
    assert {"type": "video", "uri": url, "processing": "agentic"} in last_step_parts
    # System instructions stay static; per-turn time and guild id coalesce into the user input.
    _assert_runtime_time_context(
        instructions=interactions.calls[0].system_instruction, system_prompt="SYS"
    )
    assert "424242" in str(last_step_parts)
    assert "2026-06-10T11:04:05+08:00" in str(last_step_parts)
    # The shared streamer rendered the reply and a footer from the Interactions usage.
    reply_content = message.replies[0].content or ""
    assert "Hello world" in reply_content
    footer_match = USAGE_FOOTER_RE.search(reply_content)
    assert footer_match is not None
    assert "12" in footer_match.group()
    assert "34" in footer_match.group()
    # A persistent watch reaction marks that the reply was grounded in the video.
    assert YOUTUBE_EMOJI in message.added_reactions


def test_count_media_parts_counts_only_the_shapes_media_reaches_the_model_in() -> None:
    """`media_parts` is the one number saying an attachment survived into the request.

    A silent zero would be worse than no field, so the walk is pinned against the shapes the
    assembled input actually mixes: string shorthand, text parts, and both media parts.
    """
    answer_input = cast(
        "ResponseInputParam",
        [
            EasyInputMessageParam(role="user", content="string shorthand carries no parts"),
            EasyInputMessageParam(
                role="user",
                content=[
                    ResponseInputTextParam(type="input_text", text="look at this"),
                    ResponseInputImageParam(type="input_image", detail="auto", image_url="data:"),
                    ResponseInputFileParam(type="input_file", file_id="https://x/files/a"),
                ],
            ),
            EasyInputMessageParam(
                role="user",
                content=[ResponseInputFileParam(type="input_file", file_id="https://x/files/b")],
            ),
        ],
    )

    assert count_media_parts(answer_input=answer_input) == 3


@pytest.mark.parametrize("scenario", ["non_gemini_model", "no_url", "no_key"])
@pytest.mark.usefixtures("no_memory_review")
async def test_youtube_qa_falls_back_to_responses(
    monkeypatch: pytest.MonkeyPatch, scenario: str
) -> None:
    """Without a watchable Gemini video turn, the answer stays on the Responses path."""
    cog = _cog()
    cog.config = _config_stub(gemini_api_key="" if scenario == "no_key" else "test-key")
    slow_name = "gpt-5-mini" if scenario == "non_gemini_model" else "gemini-test"
    monkeypatch.setattr(
        RuntimeModelCatalog,
        "slow_candidates",
        property(lambda _self: (SlowModelSettings(name=slow_name, effort="high"),)),
    )
    interactions = _FakeInteractionsResource(events=interactions_turn_events())
    cog.toolkit.__dict__["gemini_client"] = FakeGeminiClient(interactions=interactions)
    logged = capture_logs(monkeypatch=monkeypatch, level="info")

    url = "https://youtu.be/jNQXAC9IVRw"
    yt_url = None if scenario == "no_url" else url
    message = FakeMessage(content=f"<@999> {url}", author=FakeAuthor(user_id=1))
    await _answer(cog=cog, message=as_message(fake=message)).stream_answer(
        system_prompt="SYS", context=ReplyContext(), yt_url=yt_url
    )

    assert interactions.calls == []
    assert _recorded(cog).responses.create_streams == [True]
    # The fallback is silent to the user, so the log is the only place the reason survives. A
    # `no_url` turn never asked for the swap here, so it names no reason.
    declines = [fields for text, fields in logged if "youtube watch declined" in text]
    expected_reason = {"non_gemini_model": "model", "no_key": "no-gemini-key"}.get(scenario)
    assert [fields.get("reason") for fields in declines] == (
        [expected_reason] if expected_reason else []
    )
    dispatch = next(fields for text, fields in logged if text == "gen_reply answer dispatch")
    assert dispatch["backend"] == "responses"


async def test_the_answer_turn_retries_once_then_propagates_a_stream_failure() -> None:
    """The QA answer path retries a pre-content transient failure once before letting it propagate."""
    cog = _cog()
    message = FakeMessage(content="hi")
    _recorded(cog).responses.stream_queue = [_mid_stream_unavailable(), _mid_stream_unavailable()]

    with pytest.raises(APIError, match="MidStreamFallbackError"):
        await _run_pipeline(cog=cog, message=message)

    assert _recorded(cog).responses.create_streams.count(True) == 2
    assert message.replies == []


async def test_a_cut_off_answer_acts_on_none_of_its_markers(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A note or a picture asked for in an answer that never finished is not the answer's word.

    The stream is filtered after the markers have streamed, so all that keeps them from running
    is the turn failing before the reply is finalized.
    """
    cog = _cog()
    cog.config = _config_stub()
    scheduled: list[dict[str, object]] = []
    monkeypatch.setattr(
        "discordbot.cogs.gen_reply.answer.schedule_memory_update",
        lambda **kwargs: scheduled.append(kwargs),
    )
    partial = "<write-memory>likes cats</write-memory><generate-image>a cat</generate-image>half"
    _recorded(cog).responses.stream_queue = [
        [_text_event(delta=partial), _incomplete_event(reason="content_filter")]
    ]

    with pytest.raises(IncompleteAnswerError):
        await _run_pipeline(cog=cog, message=FakeMessage(content="<@999> hi"))

    assert _recorded(cog).responses.create_streams.count(True) == 1
    assert scheduled == []
    assert _recorded(cog).images.generate_calls == 0


async def test_memory_markers_route_by_the_message_not_by_the_note(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Whose memory a note lands in is decided from the message, never from the marker body.

    This is what keeps the compartment boundary structural now that the answer model, rather
    than a separate extraction pass, proposes what to write: a note claiming to be about
    someone else still goes to the author's scope, and the community note goes to the guild
    the message was sent in.
    """
    cog = _cog()

    scheduled: list[dict[str, object]] = []

    def fake_schedule(**kwargs: object) -> None:
        """Records each scheduled memory update."""
        scheduled.append(kwargs)

    _install_streamer(
        monkeypatch=monkeypatch,
        memory_notes=("使用者偏好繁體中文",),
        forget_notes=("使用者不再玩那款遊戲",),
        server_memory_notes=("這個社群週五都在講炸雞",),
    )
    monkeypatch.setattr("discordbot.cogs.gen_reply.answer.schedule_memory_update", fake_schedule)

    message = FakeMessage(content="<@999> hi", author=FakeAuthor(user_id=1))
    await _run_pipeline(cog=cog, message=message)

    by_scope = {str(update["scope"]): update for update in scheduled}
    personal = by_scope[user_scope(user_id=1)]
    assert personal["remember_notes"] == ("使用者偏好繁體中文",)
    assert personal["forget_notes"] == ("使用者不再玩那款遊戲",)
    community = by_scope[server_scope(server_id=1)]
    assert community["remember_notes"] == ("這個社群週五都在講炸雞",)
    # The community update never carries a forget: `<forget-memory>` is a per-user marker.
    assert "forget_notes" not in community


@pytest.mark.parametrize(
    ("memory_notes", "server_memory_notes", "prompt"),
    [
        (("使用者偏好繁體中文",), (), PHASE1_EVALUATOR_PROMPT),
        ((), ("這個社群週五都在講炸雞",), SERVER_PHASE1_EVALUATOR_PROMPT),
    ],
    ids=["user", "server"],
)
async def test_a_memory_note_is_reviewed_under_its_scopes_own_prompt(
    monkeypatch: pytest.MonkeyPatch,
    memory_notes: tuple[str, ...],
    server_memory_notes: tuple[str, ...],
    prompt: str,
) -> None:
    """A note is reviewed under the evaluator prompt of the scope it lands in."""
    cog = _cog()
    _install_streamer(
        monkeypatch=monkeypatch, memory_notes=memory_notes, server_memory_notes=server_memory_notes
    )

    await _run_pipeline(
        cog=cog, message=FakeMessage(content="<@999> hi", author=FakeAuthor(user_id=1))
    )
    await drain_memory_turns(scopes=(user_scope(user_id=1), server_scope(server_id=1)))
    await wait_for_persisted_writes()

    responses = _recorded(cog).responses
    reviews = [
        instructions
        for instructions, text_format in zip(
            responses.parse_instructions, responses.parse_text_formats, strict=True
        )
        if text_format is RawMemoryDraft
    ]
    assert reviews == [prompt]


@pytest.mark.parametrize(
    ("failure", "expected_trace"),
    [
        (make_forbidden(message="Missing Access", code=50001), False),
        (make_not_found(message="Unknown Webhook", code=10015), True),
    ],
    ids=["forbidden_no_trace", "not_found_keeps_trace"],
)
async def test_media_persona_reply_drops_forbidden_trace_and_keeps_not_found_trace(
    monkeypatch: pytest.MonkeyPatch, failure: Exception, expected_trace: bool
) -> None:
    """Media persona failures drop 403 tracebacks while preserving 404 traces at `warn`."""
    cog = _cog()
    message = as_message(fake=FakeMessage(content="畫一隻貓"))
    turn = _answer(cog=cog, message=message)
    warns = capture_logs(monkeypatch=monkeypatch, level="warn")

    async def failing_context() -> ReplyContext:
        raise failure

    context_task = asyncio.create_task(coro=failing_context())
    await turn.stream_media_persona_reply(
        reply=None,
        context_task=context_task,
        system_prompt="SYS",
        focus_part=ResponseInputImageParam(
            detail="auto", image_url="https://example.test/cat.png", type="input_image"
        ),
        media_noun="image",
    )

    assert len(warns) == 1
    _, fields = warns[0]
    assert fields["error_type"] == type(failure).__name__
    assert "code" in fields
    assert ("_exc_info" in fields) is expected_trace


@pytest.mark.parametrize(
    ("model_name", "expected"),
    [
        ("gpt-5.4", True),
        ("openai/gpt-5.4", True),
        ("o1", True),
        ("o1-mini", True),
        ("o3", True),
        ("o3-mini", True),
        ("o4-mini", True),
        ("grok-4", False),
        ("gemini-4-neon", False),
        ("claude-sonnet-5-5", False),
        ("o365-custom", False),
    ],
)
def test_model_settings_is_openai(model_name: str, expected: bool) -> None:
    """`is_openai` matches OpenAI GPT / o-series models and never matches Grok/Gemini/Claude."""
    assert ModelSettings(name=model_name).is_openai is expected


def test_apply_anthropic_cache_control_marks_prefix_without_mutating_context() -> None:
    """Marks at most 3 QA boundaries (skipping empty history items) without mutating context."""
    hist_non_empty = EasyInputMessageParam(role="assistant", content="earlier reply")
    hist_empty = EasyInputMessageParam(role="user", content="")
    server_mem = EasyInputMessageParam(role="user", content="server mem")
    user_mem = EasyInputMessageParam(role="user", content="user mem")
    tone = EasyInputMessageParam(role="user", content="tone")
    context = ReplyContext(
        server_memory_block=server_mem,
        memory_block=user_mem,
        tone_block=tone,
        hist_messages=[hist_non_empty, hist_empty],
        current_message=[EasyInputMessageParam(role="user", content="now")],
    )
    raw_items = context.answer_input(config=_config_stub())

    marked = apply_anthropic_cache_control(
        items=raw_items, context=context, include_capabilities=True
    )
    marked_indices = [
        i for i, item in enumerate(marked) if "cache_control" in cast("dict[str, object]", item)
    ]
    # Index 0 = capabilities (1h TTL), 1 = server_memory_block (5m), 2 = hist_non_empty (5m, skipping empty idx 3).
    assert marked_indices == [0, 1, 2]
    assert cast("dict[str, object]", marked[0])["cache_control"] == {
        "type": "ephemeral",
        "ttl": "1h",
    }
    assert cast("dict[str, object]", marked[1])["cache_control"] == {"type": "ephemeral"}
    assert cast("dict[str, object]", marked[2])["cache_control"] == {"type": "ephemeral"}
    # Original context dicts must stay unmutated (used later by memory review).
    assert "cache_control" not in cast("dict[str, object]", server_mem)
    assert "cache_control" not in cast("dict[str, object]", hist_non_empty)

    # Media persona marks at most 2 items (5m TTL only): last non-empty hist + last of (memory_block, tone_block).
    persona_raw = context.persona_input()
    persona_marked = apply_anthropic_cache_control(
        items=persona_raw, context=context, include_capabilities=False
    )
    persona_marked_indices = [
        i
        for i, item in enumerate(persona_marked)
        if "cache_control" in cast("dict[str, object]", item)
    ]
    # Index 0 = hist_non_empty (skipping empty idx 1), 3 = tone_block.
    assert persona_marked_indices == [0, 3]
    assert cast("dict[str, object]", persona_marked[0])["cache_control"] == {"type": "ephemeral"}
    assert cast("dict[str, object]", persona_marked[3])["cache_control"] == {"type": "ephemeral"}

    # Adding active restriction lines to `turn_context_block` keeps identical prefix mark indices.
    restricted_turn_context = render_turn_context_block(
        message_created_at=FAKE_MESSAGE_CREATED_AT,
        guild_id=100,
        restriction_lines=[
            "Active AI restrictions for relevant participants:",
            "- Bob (bob) [id: 400]: permanently banned from the bot (by operator, since 2026-12-02T14:30:00+08:00)",
        ],
    )
    restricted_context = context.model_copy(update={"turn_context_block": restricted_turn_context})
    restricted_marked = apply_anthropic_cache_control(
        items=restricted_context.answer_input(config=_config_stub()),
        context=restricted_context,
        include_capabilities=True,
    )
    restricted_indices = [
        i
        for i, item in enumerate(restricted_marked)
        if "cache_control" in cast("dict[str, object]", item)
    ]
    assert restricted_indices == marked_indices
    assert "cache_control" not in cast("dict[str, object]", restricted_turn_context)


@pytest.mark.parametrize(
    ("has_server", "has_hist", "has_user_or_tone", "expected_indices"),
    [
        (True, True, True, [0, 1, 2]),
        (True, True, False, [0, 1, 2]),
        (True, False, True, [0, 1, 3]),
        (True, False, False, [0, 1]),
        (False, True, True, [0, 1, 3]),
        (False, True, False, [0, 1]),
        (False, False, True, [0, 2]),
        (False, False, False, [0]),
    ],
)
def test_apply_anthropic_cache_control_qa_combinations_stay_within_three_marks(
    has_server: bool, has_hist: bool, has_user_or_tone: bool, expected_indices: list[int]
) -> None:
    """Every `(has_server, has_hist, has_user_or_tone)` QA shape keeps `<= 3` marks and 1h-before-5m."""
    context = ReplyContext(
        server_memory_block=(
            EasyInputMessageParam(role="assistant", content="server") if has_server else None
        ),
        hist_messages=[EasyInputMessageParam(role="user", content="hist")] if has_hist else [],
        memory_block=(
            EasyInputMessageParam(role="assistant", content="user") if has_user_or_tone else None
        ),
        tone_block=(
            EasyInputMessageParam(role="assistant", content="tone") if has_user_or_tone else None
        ),
        current_message=[EasyInputMessageParam(role="user", content="now")],
    )
    raw_items = context.answer_input(config=_config_stub())

    marked = apply_anthropic_cache_control(
        items=raw_items, context=context, include_capabilities=True
    )
    marked_indices = [
        i for i, item in enumerate(marked) if "cache_control" in cast("dict[str, object]", item)
    ]

    assert marked_indices == expected_indices
    assert len(marked_indices) <= 3
    assert cast("dict[str, object]", marked[0])["cache_control"] == {
        "type": "ephemeral",
        "ttl": "1h",
    }
    for idx in marked_indices[1:]:
        assert cast("dict[str, object]", marked[idx])["cache_control"] == {"type": "ephemeral"}


@pytest.mark.parametrize(
    ("model_name", "expect_extra_body", "expect_cache_key", "expect_item_marks"),
    [
        ("claude-sonnet-5-5", {"cache_control": {"type": "ephemeral"}}, None, True),
        ("gpt-5.4", None, "discordbot:ch:456", False),
        ("gemini-4-neon", None, None, False),
        ("grok-4", None, None, False),
    ],
    ids=["claude", "openai", "gemini", "grok"],
)
@pytest.mark.usefixtures("no_memory_review")
async def test_provider_gated_prompt_caching_on_qa_answer(
    monkeypatch: pytest.MonkeyPatch,
    model_name: str,
    expect_extra_body: dict[str, object] | None,
    expect_cache_key: str | None,
    expect_item_marks: bool,
) -> None:
    """QA dispatches Anthropic cache_control, OpenAI prompt_cache_key, and nothing for Gemini/Grok."""
    cog = _cog()
    cog.config = _config_stub()
    _install_streamer(monkeypatch=monkeypatch)
    message = FakeMessage(content="<@999> hi", author=FakeAuthor(user_id=1))
    message.channel.id = 456
    context = ReplyContext(
        hist_messages=[EasyInputMessageParam(role="user", content="prev")],
        current_message=[EasyInputMessageParam(role="user", content="now")],
    )

    await _answer(cog=cog, message=as_message(fake=message)).stream_answer(
        system_prompt="SYS",
        context=context,
        slow_model=SlowModelSettings(name=model_name, effort="medium"),
    )

    rec = _recorded(cog).responses
    assert rec.create_extra_bodies == [expect_extra_body]
    assert rec.create_prompt_cache_keys == [expect_cache_key]
    has_marks = any(
        "cache_control" in cast("dict[str, object]", item) for item in rec.create_inputs[0]
    )
    assert has_marks is expect_item_marks


@pytest.mark.usefixtures("no_memory_review")
async def test_cached_token_usage_is_captured_and_logged_on_finalization(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """ResponseStreamer captures cached_tokens and cache_write_tokens and logs them on finalize."""
    cog = _cog()
    cog.config = _config_stub()
    logged = capture_logs(monkeypatch=monkeypatch, level="info")
    _recorded(cog).responses.stream_queue = [
        [
            _text_event(delta="cached ok"),
            SimpleNamespace(
                type="response.completed",
                response=SimpleNamespace(
                    model="claude-haiku-5-5",
                    usage=SimpleNamespace(
                        input_tokens=1000,
                        output_tokens=20,
                        output_tokens_details=None,
                        input_tokens_details=SimpleNamespace(
                            cached_tokens=800, cache_write_tokens=100
                        ),
                    ),
                    output=[],
                ),
            ),
        ]
    ]
    message = FakeMessage(content="<@999> hi", author=FakeAuthor(user_id=1))
    await _answer(cog=cog, message=as_message(fake=message)).stream_answer(
        system_prompt="SYS", context=ReplyContext()
    )

    finalized = next(fields for text, fields in logged if text == "gen_reply reply finalized")
    assert finalized["input_tokens"] == 1000
    assert finalized["cached_tokens"] == 800
    assert finalized["cache_write_tokens"] == 100


@pytest.mark.usefixtures("no_memory_review")
async def test_qa_and_media_turns_persist_expected_telemetry_on_reply_turn(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """QA persists all 26 telemetry fields (including TTFR/TTFT/cost/fallback); IMAGE keeps QA fields NULL."""
    cog = _cog()
    cog.config = _config_stub(gemini_api_key="test-key", feedback_enabled=True)
    monkeypatch.setattr(
        "discordbot.cogs.gen_reply.answer.maybe_launch_research",
        lambda **_kwargs: asyncio.sleep(0),
    )
    monkeypatch.setattr(
        "discordbot.utils.llm_transcript.get_token_pricing",
        lambda **_kwargs: TokenPricing(
            input_cost_per_token=1e-6,
            output_cost_per_token=2e-6,
            cache_read_input_token_cost=1e-7,
            cache_creation_input_token_cost=1.25e-6,
        ),
    )
    _recorded(cog).responses.stream_queue = [
        [
            SimpleNamespace(type="response.reasoning_summary_text.delta", delta="\n\n"),
            SimpleNamespace(type="response.reasoning_summary_text.delta", delta="thinking step"),
            SimpleNamespace(type="response.output_text.delta", delta="\n"),
            _text_event(delta="Hello! <deep-research>topic X</deep-research>"),
            SimpleNamespace(
                type="response.completed",
                response=SimpleNamespace(
                    model="gemini-4-neon",
                    usage=SimpleNamespace(
                        input_tokens=2000,
                        output_tokens=150,
                        output_tokens_details=None,
                        input_tokens_details=SimpleNamespace(
                            cached_tokens=1000, cache_write_tokens=200
                        ),
                    ),
                    output=[
                        SimpleNamespace(
                            type="web_search_call", action=SimpleNamespace(type="search")
                        )
                    ],
                ),
            ),
        ]
    ]
    qa_context = ReplyContext(
        history_message_count=5,
        anchor_reused=True,
        server_memory_block=EasyInputMessageParam(role="user", content="srv"),
        memory_block=EasyInputMessageParam(role="user", content="usr"),
        tone_block=EasyInputMessageParam(role="user", content="tone"),
        link_blocks=[EasyInputMessageParam(role="user", content="link")],
        memory_credits=MemoryCredits(named=("alice", "bob"), unnamed=1),
        current_message=[
            EasyInputMessageParam(
                role="user",
                content=[
                    ResponseInputTextParam(type="input_text", text="look"),
                    ResponseInputImageParam(type="input_image", detail="auto", image_url="data:"),
                ],
            )
        ],
    )
    qa_msg = FakeMessage(content="<@999> check this", author=FakeAuthor(user_id=10))
    reply_id = await _answer(cog=cog, message=as_message(fake=qa_msg)).stream_answer(
        system_prompt="SYS",
        context=qa_context,
        allow_research=True,
        question="check this",
        slow_model=SlowModelSettings(name="gemini-4-carbon", effort="high"),
    )
    assert reply_id is not None
    qa_row = await load_reply_turn(reply_message_id=reply_id)
    assert qa_row is not None
    assert qa_row.requested_model == "gemini-4-carbon"
    assert qa_row.model == "gemini-4-neon"
    assert qa_row.streaming is True
    assert qa_row.input_tokens == 2000
    assert qa_row.output_tokens == 150
    assert qa_row.cached_tokens == 1000
    assert qa_row.cache_write_tokens == 200
    assert qa_row.cost_usd is not None
    assert qa_row.cost_usd > 0
    assert qa_row.first_reasoning_seconds is not None
    assert qa_row.first_reasoning_seconds >= 0
    assert qa_row.first_token_seconds is not None
    assert qa_row.first_token_seconds >= 0
    assert qa_row.reasoning_chars == len("thinking step")
    assert qa_row.history_count == 5
    assert qa_row.anchor_reused is True
    assert qa_row.media_parts == 1
    assert qa_row.link_blocks == 1
    assert qa_row.has_server_memory is True
    assert qa_row.has_user_memory is True
    assert qa_row.has_tone is True
    assert qa_row.memory_users_count == 3
    assert qa_row.web_search_queries == 1
    assert qa_row.url_fetches is None
    assert qa_row.url_citations == 0
    assert qa_row.inline_voice is False
    assert qa_row.inline_images == 0
    assert qa_row.inline_music is False
    assert qa_row.inline_video is False
    assert qa_row.inline_research is True


@pytest.mark.usefixtures("no_memory_review")
async def test_media_persona_turn_persists_non_contaminating_telemetry() -> None:
    """IMAGE persona turn persists context metadata while keeping QA token/cost/tool fields NULL."""
    cog = _cog()
    cog.config = _config_stub(gemini_api_key="test-key", feedback_enabled=True)
    _recorded(cog).responses.stream_queue = [
        [
            _text_event(delta="Here is your cat!"),
            SimpleNamespace(
                type="response.completed",
                response=SimpleNamespace(
                    model="gemini-4-hydrogen",
                    usage=SimpleNamespace(
                        input_tokens=500,
                        output_tokens=50,
                        output_tokens_details=None,
                        input_tokens_details=None,
                    ),
                    output=[],
                ),
            ),
        ]
    ]
    img_msg = FakeMessage(content="<@999> draw a cat", author=FakeAuthor(user_id=20))
    img_context = ReplyContext(
        history_message_count=3,
        anchor_reused=False,
        memory_block=EasyInputMessageParam(role="user", content="usr"),
        tone_block=None,
    )

    async def _ctx() -> ReplyContext:
        return img_context

    await _answer(cog=cog, message=as_message(fake=img_msg)).stream_media_persona_reply(
        reply=None,
        context_task=asyncio.create_task(coro=_ctx()),
        system_prompt="SYS",
        focus_part=ResponseInputImageParam(
            detail="auto", image_url="https://example.test/cat.png", type="input_image"
        ),
        media_noun="image",
        media_model="gemini-nano-banana-2.1",
        question="draw a cat",
        answer_seconds=4.2,
    )
    assert img_msg.replies
    img_row = await load_reply_turn(reply_message_id=img_msg.replies[-1].id)
    assert img_row is not None
    assert img_row.route == "IMAGE"
    assert img_row.model == "gemini-nano-banana-2.1"
    assert img_row.requested_model == "gemini-nano-banana-2.1"
    assert img_row.streaming is True
    assert img_row.history_count == 3
    assert img_row.anchor_reused is False
    assert img_row.has_user_memory is True
    assert img_row.has_tone is False
    assert img_row.input_tokens is None
    assert img_row.output_tokens is None
    assert img_row.cached_tokens is None
    assert img_row.cost_usd is None
    assert img_row.web_search_queries is None
    assert img_row.inline_images is None


@pytest.mark.usefixtures("no_memory_review")
async def test_media_persona_turn_records_passed_media_telemetry_without_persona_tokens() -> None:
    """`stream_media_persona_reply` persists `media_telemetry` while never leaking persona usage."""
    cog = _cog()
    cog.config = _config_stub(gemini_api_key="test-key", feedback_enabled=True)
    _recorded(cog).responses.stream_queue = [
        [
            _text_event(delta="Here is your cat!"),
            SimpleNamespace(
                type="response.completed",
                response=SimpleNamespace(
                    model="gemini-4-hydrogen",
                    usage=SimpleNamespace(
                        input_tokens=999,
                        output_tokens=88,
                        output_tokens_details=None,
                        input_tokens_details=None,
                    ),
                    output=[],
                ),
            ),
        ]
    ]
    img_msg = FakeMessage(content="<@999> draw a cat", author=FakeAuthor(user_id=21))

    async def _ctx() -> ReplyContext:
        return ReplyContext()

    await _answer(cog=cog, message=as_message(fake=img_msg)).stream_media_persona_reply(
        reply=None,
        context_task=asyncio.create_task(coro=_ctx()),
        system_prompt="SYS",
        focus_part=ResponseInputImageParam(
            detail="auto", image_url="https://example.test/cat.png", type="input_image"
        ),
        media_noun="image",
        media_model="gemini-nano-banana-2.1",
        question="draw a cat",
        answer_seconds=3.5,
        media_telemetry=MediaRenderTelemetry(
            input_tokens=None, output_tokens=None, cached_tokens=None, cost_usd=0.0336
        ),
    )
    assert img_msg.replies
    img_row = await load_reply_turn(reply_message_id=img_msg.replies[-1].id)
    assert img_row is not None
    assert img_row.route == "IMAGE"
    assert img_row.model == "gemini-nano-banana-2.1"
    assert img_row.input_tokens is None
    assert img_row.output_tokens is None
    assert img_row.cached_tokens is None
    assert img_row.cost_usd == pytest.approx(0.0336)


@pytest.mark.usefixtures("no_memory_review")
async def test_deep_research_instructions_stay_static_while_turn_context_signals_availability(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`instructions` stays byte-identical across DM/guild while `turn_context_block` signals eligibility."""
    cog = _cog()
    cog.config = _config_stub(gemini_api_key="test-key")
    logged = capture_logs(monkeypatch=monkeypatch, level="info")
    launched: list[str] = []

    async def fake_launch(**kwargs: object) -> None:
        launched.append(str(kwargs["brief"]))

    monkeypatch.setattr("discordbot.cogs.gen_reply.answer.maybe_launch_research", fake_launch)

    msg = FakeMessage(content="<@999> research this", author=FakeAuthor(user_id=1))
    turn_context = render_turn_context_block(
        message_created_at=msg.created_at,
        guild_id=123,
        restriction_lines=[
            "Active AI restrictions for relevant participants:",
            "- Bob (bob) [id: 400]: permanently banned from the bot (by operator, since 2026-12-02T14:30:00+08:00)",
        ],
    )
    original_turn_context_text = cast("list[dict[str, str]]", turn_context["content"])[0]["text"]
    current_msg = EasyInputMessageParam(role="user", content="research this")
    model = SlowModelSettings(name="gemini-4-neon", effort="medium")

    _recorded(cog).responses.stream_queue = [
        [
            _text_event(delta="ok <deep-research>topic A</deep-research>"),
            _completed_event(input_tokens=10, output_tokens=5),
        ],
        [
            _text_event(delta="ok <deep-research>topic B</deep-research>"),
            _completed_event(input_tokens=10, output_tokens=5),
        ],
        [_text_event(delta="ok"), _completed_event(input_tokens=10, output_tokens=5)],
    ]

    await _answer(cog=cog, message=as_message(fake=msg)).stream_answer(
        system_prompt="SYS",
        context=ReplyContext(turn_context_block=turn_context, current_message=[current_msg]),
        allow_research=True,
        slow_model=model,
    )
    await _answer(cog=cog, message=as_message(fake=msg)).stream_answer(
        system_prompt="SYS",
        context=ReplyContext(turn_context_block=turn_context, current_message=[current_msg]),
        allow_research=False,
        slow_model=model,
    )
    # Also verify direct `stream_answer` with `turn_context_block=None` still injects the marker.
    await _answer(cog=cog, message=as_message(fake=msg)).stream_answer(
        system_prompt="SYS",
        context=ReplyContext(current_message=[current_msg]),
        allow_research=False,
        slow_model=model,
    )

    rec = _recorded(cog).responses
    assert rec.create_instructions[0] == rec.create_instructions[1]
    assert "<deep-research>" in rec.create_instructions[0]
    assert "Available tags" in rec.create_instructions[0]
    # Original `turn_context_block` dict must not be mutated.
    assert cast("list[dict[str, str]]", turn_context["content"])[0]["text"] == (
        original_turn_context_text
    )

    # Tail `turn_context_block` sits immediately before `current_message` with per-turn availability.
    avail_parts = cast(
        "list[dict[str, str]]", cast("EasyInputMessageParam", rec.create_inputs[0][-2])["content"]
    )
    unavail_parts = cast(
        "list[dict[str, str]]", cast("EasyInputMessageParam", rec.create_inputs[1][-2])["content"]
    )
    none_parts = cast(
        "list[dict[str, str]]", cast("EasyInputMessageParam", rec.create_inputs[2][-2])["content"]
    )
    assert len(avail_parts) == 1
    assert len(unavail_parts) == 1
    assert len(none_parts) == 1
    assert (
        "Available tags: <generate-voice>, <voice-style>, <generate-image>, <generate-music>, <generate-video>, <deep-research>, <write-memory>, <forget-memory>, <write-server-memory>, <set-schedule>, <stop-schedule>, <remove-schedule>, <cooldown>, <react>"
        in avail_parts[0]["text"]
    )
    assert "Active AI restrictions for relevant participants:" in avail_parts[0]["text"]
    assert (
        avail_parts[0]["text"].index("Active AI restrictions")
        < avail_parts[0]["text"].index("Available tools:")
        < avail_parts[0]["text"].index("Available tags:")
    )
    expected_without_research = "Available tags: <generate-voice>, <voice-style>, <generate-image>, <generate-music>, <generate-video>, <write-memory>, <forget-memory>, <write-server-memory>, <set-schedule>, <stop-schedule>, <remove-schedule>, <cooldown>, <react>"
    assert expected_without_research in unavail_parts[0]["text"]
    assert "<deep-research>" not in unavail_parts[0]["text"]
    assert expected_without_research in none_parts[0]["text"]
    assert "<deep-research>" not in none_parts[0]["text"]

    # Code-side launch gate and `markers` dispatch log still honor `allow_research`.
    assert launched == ["topic A"]
    dispatches = [fields for text, fields in logged if text == "gen_reply answer dispatch"]
    assert "deep-research" in str(dispatches[0]["markers"]).split(",")
    assert "deep-research" not in str(dispatches[1]["markers"]).split(",")


@pytest.mark.usefixtures("no_memory_review")
async def test_cooldown_marker_persists_on_qa_turn() -> None:
    """`<cooldown>` applies for speaker or whitelisted user on streaming QA turns."""
    cog = _cog()
    cog.config = _config_stub(cooldown=CooldownConfig(enabled=True))
    msg = FakeMessage(content="<@999> 刷屏", author=FakeAuthor(user_id=50))
    raw_text = '下去冷靜冷靜，送你六百秒大禮包<cooldown user_id="60">repeated spam</cooldown>'
    _recorded(cog).responses.stream_queue = [
        [_text_event(delta=raw_text), _completed_event(input_tokens=10, output_tokens=5)]
    ]

    await _answer(cog=cog, message=as_message(fake=msg)).stream_answer(
        system_prompt="SYS", context=ReplyContext(scoped_user_ids=frozenset({50, 60}))
    )

    assert len(msg.replies) == 1
    assert "<cooldown" not in (msg.replies[0].content or "")
    assert "下去冷靜冷靜" in (msg.replies[0].content or "")
    active = await get_active_restriction(user_id=60)
    assert active is not None
    assert active.kind == "cooldown"
    assert active.source == "ai"
    assert active.target_user_id == 60
    assert active.triggered_by_user_id == 50
    assert active.reason == "repeated spam"
    assert active.reply_message_id == msg.replies[0].id
    assert await get_active_restriction(user_id=50) is None


async def _seed_prior_ai_cooldowns(user_id: int, hours_ago: list[float]) -> None:
    """Seeds expired model-triggered cooldowns for `user_id` created `hours_ago` before now."""
    now = datetime.now(tz=UTC)
    for hours in hours_ago:
        created = now - timedelta(hours=hours)
        await record_user_restriction(
            target_user_id=user_id,
            kind="cooldown",
            source="ai",
            reason="earlier",
            expires_at=created + timedelta(seconds=600),
            created_at=created,
        )


async def _run_cooldown_turn(cog: ReplyGeneratorCogs, user_id: int) -> str:
    """Runs one QA turn whose answer cools down its own speaker and returns the reply text."""
    msg = FakeMessage(content="<@999> 刷屏", author=FakeAuthor(user_id=user_id))
    _recorded(cog).responses.stream_queue = [
        [
            _text_event(delta="下去冷靜冷靜<cooldown>跳針</cooldown>"),
            _completed_event(input_tokens=10, output_tokens=5),
        ]
    ]
    await _answer(cog=cog, message=as_message(fake=msg)).stream_answer(
        system_prompt="SYS", context=ReplyContext(scoped_user_ids=frozenset({user_id}))
    )
    return msg.replies[0].content or ""


@pytest.mark.usefixtures("no_memory_review")
@pytest.mark.parametrize(
    ("hours_ago", "expected_seconds", "expected_note"),
    [
        ([], 600, "-# 🧊 已套用 AI 冷靜 10 分\n"),
        ([20.0], 600, "-# 🧊 已套用 AI 冷靜 10 分（7 天內第 2 次）\n"),
        ([100.0, 20.0], 3600, "-# 🧊 已套用 AI 冷靜 1 小時（7 天內第 3 次，累犯加重）\n"),
        ([150.0, 100.0, 20.0], 86400, "-# 🧊 已套用 AI 冷靜 1 天（7 天內第 4 次，累犯加重）\n"),
        # Outside the 7-day window: counts as a first strike again.
        ([169.0, 200.0], 600, "-# 🧊 已套用 AI 冷靜 10 分\n"),
    ],
    ids=["first", "second", "third_escalated", "fourth_capped", "outside_window"],
)
async def test_cooldown_marker_escalates_by_strikes_in_window_and_notes_it(
    hours_ago: list[float], expected_seconds: int, expected_note: str
) -> None:
    """The ladder step follows prior AI cooldowns in the window, and the footer says so."""
    cog = _cog()
    cog.config = _config_stub(
        cooldown=CooldownConfig(window_hours=168, durations_seconds=[600, 600, 3600, 86400])
    )
    await _seed_prior_ai_cooldowns(user_id=61, hours_ago=hours_ago)

    content = await _run_cooldown_turn(cog=cog, user_id=61)

    active = await get_active_restriction(user_id=61)
    assert active is not None
    assert active.kind == "cooldown"
    assert active.expires_at is not None
    assert (active.expires_at - active.created_at).total_seconds() == expected_seconds
    assert expected_note in content
    assert content.index("下去冷靜冷靜") < content.index("-# 🧊") < content.index("\n\n-# ")


@pytest.mark.usefixtures("no_memory_review")
async def test_cooldown_marker_takes_first_step_and_never_bans_when_window_is_zero() -> None:
    """A zero window stops counting strikes, so every AI cooldown takes the first ladder step."""
    cog = _cog()
    cog.config = _config_stub(
        cooldown=CooldownConfig(
            window_hours=0, durations_seconds=[120], auto_ban_after_ladder=True
        )
    )
    await _seed_prior_ai_cooldowns(user_id=62, hours_ago=[1.0, 2.0, 3.0])

    content = await _run_cooldown_turn(cog=cog, user_id=62)

    active = await get_active_restriction(user_id=62)
    assert active is not None
    assert active.expires_at is not None
    assert (active.expires_at - active.created_at).total_seconds() == 120
    assert "-# 🧊 已套用 AI 冷靜 2 分\n" in content


@pytest.mark.usefixtures("no_memory_review")
async def test_cooldown_marker_auto_bans_on_strike_past_the_ladder() -> None:
    """The strike after the last ladder step becomes a permanent `ai` ban with a ⛔ footer."""
    cog = _cog()
    cog.config = _config_stub(
        cooldown=CooldownConfig(window_hours=720, durations_seconds=[600, 600, 3600, 86400])
    )
    # A prior strike older than the window does not count toward the ladder.
    await _seed_prior_ai_cooldowns(user_id=63, hours_ago=[800.0, 600.0, 400.0, 200.0, 20.0])

    content = await _run_cooldown_turn(cog=cog, user_id=63)

    active = await get_active_restriction(user_id=63)
    assert active is not None
    assert active.kind == "ban"
    assert active.source == "ai"
    assert active.expires_at is None
    assert active.reason == "跳針"
    assert "-# ⛔ 已達累犯上限（30 天內第 5 次），永久禁止使用機器人功能\n" in content
    assert "🧊" not in content
    rows = await list_user_restrictions(include_inactive=True)
    assert sum(1 for row in rows if row.target_user_id == 63 and row.kind == "cooldown") == 5


@pytest.mark.usefixtures("no_memory_review")
async def test_cooldown_marker_caps_at_last_step_when_auto_ban_disabled() -> None:
    """With auto-ban off, strikes past the ladder stay on its last step."""
    cog = _cog()
    cog.config = _config_stub(
        cooldown=CooldownConfig(
            window_hours=168,
            durations_seconds=[600, 600, 3600, 86400],
            auto_ban_after_ladder=False,
        )
    )
    await _seed_prior_ai_cooldowns(user_id=64, hours_ago=[50.0, 40.0, 30.0, 20.0, 10.0])

    content = await _run_cooldown_turn(cog=cog, user_id=64)

    active = await get_active_restriction(user_id=64)
    assert active is not None
    assert active.kind == "cooldown"
    assert active.expires_at is not None
    assert (active.expires_at - active.created_at).total_seconds() == 86400
    assert "（7 天內第 6 次，累犯加重）" in content


@pytest.mark.usefixtures("no_memory_review")
async def test_cooldown_marker_guardrails_reject_out_of_scope_bot_owner_banned_active_and_disabled(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Whitelist, bot-self, owner, banned, already-active, and kill-switch guardrails all hold."""
    cog = _cog(bot_user_id=999)
    owner_user_id = 777
    monkeypatch.setattr(cog.bot, "owner_id", owner_user_id, raising=False)

    # Pre-seed an already-active cooldown for user 300 and an active ban for user 400.
    now = datetime.now(tz=UTC)
    existing_id = await record_user_restriction(
        target_user_id=300,
        kind="cooldown",
        source="ai",
        triggered_by_user_id=300,
        guild_id=100,
        channel_id=200,
        source_message_id=1,
        reply_message_id=2,
        model="gemini-4-neon",
        reason="original",
        expires_at=now + timedelta(seconds=120),
        created_at=now,
    )
    ban_id = await record_user_restriction(
        target_user_id=400,
        kind="ban",
        source="operator",
        reason="permanent ban",
        expires_at=None,
        created_at=now,
    )

    cog.config = _config_stub(cooldown=CooldownConfig(enabled=True))

    cases = [
        # (target_in_tag, scoped_ids, expected_unchanged_user_id)
        (888, frozenset({50}), 888),  # outside scoped_user_ids
        (999, frozenset({50, 999}), 999),  # bot itself
        (owner_user_id, frozenset({50, owner_user_id}), owner_user_id),  # bot owner
        (400, frozenset({50, 400}), 400),  # permanently banned user
        (300, frozenset({50, 300}), 300),  # already active cooldown
    ]
    for target_id, scoped, checked_id in cases:
        msg = FakeMessage(content="<@999> test", author=FakeAuthor(user_id=50))
        _recorded(cog).responses.stream_queue = [
            [
                _text_event(delta=f'好喔<cooldown user_id="{target_id}">abuse</cooldown>'),
                _completed_event(input_tokens=10, output_tokens=5),
            ]
        ]
        await _answer(cog=cog, message=as_message(fake=msg)).stream_answer(
            system_prompt="SYS", context=ReplyContext(scoped_user_ids=scoped)
        )
        assert "<cooldown" not in (msg.replies[0].content or "")
        if checked_id == 300:
            active = await get_active_restriction(user_id=300)
            assert active is not None
            assert active.id == existing_id
            assert active.reason == "original"
        elif checked_id == 400:
            active_ban = await get_active_restriction(user_id=400)
            assert active_ban is not None
            assert active_ban.id == ban_id
            assert active_ban.kind == "ban"
        else:
            assert await get_active_restriction(user_id=checked_id) is None

    # Kill-switch `cooldown.enabled=False` omits prompt instruction AND ignores emitted tag.
    cog.config = _config_stub(cooldown=CooldownConfig(enabled=False))
    msg_off = FakeMessage(content="<@999> test", author=FakeAuthor(user_id=55))
    _recorded(cog).responses.stream_queue = [
        [
            _text_event(delta="好喔<cooldown>should be ignored</cooldown>"),
            _completed_event(input_tokens=10, output_tokens=5),
        ]
    ]
    await _answer(cog=cog, message=as_message(fake=msg_off)).stream_answer(
        system_prompt="SYS", context=ReplyContext(scoped_user_ids=frozenset({55}))
    )
    assert COOLDOWN_INSTRUCTION not in _recorded(cog).responses.create_instructions[-1]
    assert "<cooldown>" not in str(_recorded(cog).responses.create_inputs[-1])
    assert "<cooldown" not in (msg_off.replies[0].content or "")
    assert await get_active_restriction(user_id=55) is None


@pytest.mark.parametrize("surface_kind", ["public_guild", "private_guild", "dm"])
async def test_server_memory_only_turn_gates_pending_note_and_report_by_channel_eligibility(
    monkeypatch: pytest.MonkeyPatch, surface_kind: str
) -> None:
    """`<write-server-memory>` shows a pending note and schedules server memory only in public guilds."""
    cog = _cog()
    cog.config = _config_stub()
    scheduled: list[dict[str, object]] = []
    monkeypatch.setattr(
        "discordbot.cogs.gen_reply.answer.schedule_memory_update",
        lambda **kwargs: scheduled.append(kwargs),
    )
    _recorded(cog).responses.stream_queue = [
        [
            _text_event(delta="好喔<write-server-memory>週五都在聊炸雞</write-server-memory>"),
            _completed_event(input_tokens=10, output_tokens=5),
        ]
    ]

    message = FakeMessage(content="<@999> 記下來", author=FakeAuthor(user_id=77))
    if surface_kind == "dm":
        message.guild = None
    elif surface_kind == "private_guild":
        monkeypatch.setattr(
            "discordbot.cogs.gen_reply.answer.channel_is_public", lambda **_: False
        )
    await _answer(cog=cog, message=as_message(fake=message)).stream_answer(
        system_prompt="SYS", context=ReplyContext()
    )
    reply_content = message.replies[0].content or ""

    expected_server = surface_kind == "public_guild"
    assert (MEMORY_PENDING_NOTE in reply_content) is expected_server
    # Instructions stay deployment-static (`<write-server-memory>` always defined), while
    # `Available tags` exposes it only on eligible public guild channels.
    assert "<write-server-memory>" in _recorded(cog).responses.create_instructions[-1]
    turn_ctx_text = str(_recorded(cog).responses.create_inputs[-1][-1])
    assert ("<write-server-memory>" in turn_ctx_text) is expected_server
    server_calls = [call for call in scheduled if call["scope"] == server_scope(server_id=1)]
    assert bool(server_calls) is expected_server
    if expected_server:
        assert server_calls[0]["remember_notes"] == ("週五都在聊炸雞",)
        assert server_calls[0]["report"] is not None


@pytest.mark.usefixtures("memory_isolated_dir")
async def test_combined_user_and_server_memory_turn_merges_both_footers_end_to_end(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A public-guild QA turn writing both personal and server memory merges both into the reply footer."""
    cog = _cog()
    cog.config = _config_stub()
    _recorded(cog).responses.stream_queue = [
        [
            _text_event(
                delta=(
                    "了解"
                    "<write-memory>使用者偏好繁體中文</write-memory>"
                    "<write-server-memory>本群週五都在聊炸雞</write-server-memory>"
                )
            ),
            _completed_event(input_tokens=10, output_tokens=5),
        ]
    ]

    def _obs(summary: str, key: str) -> MemoryObservation:
        return MemoryObservation(
            category="stable_preference",
            subject_is_target_user=True,
            evidence_kind="explicit_preference",
            confidence="high",
            durability="stable",
            promotion_eligible=True,
            normalized_key=key,
            sharing="global",
            summary_zh=summary,
            evidence_quote=summary,
        )

    async def review_answer(body: str, text_format: type[BaseModel]) -> BaseModel:
        del text_format
        if "target_server_id" in body:
            return RawMemoryDraft(
                has_signal=True, observations=(_obs("週五都在聊炸雞", "culture.friday_chicken"),)
            )
        return RawMemoryDraft(
            has_signal=True, observations=(_obs("偏好繁體中文", "preference.lang"),)
        )

    fake_memory_client = FakeMemoryClient()
    fake_memory_client.responses.answer = review_answer
    writer = MemoryWriterAI(
        client=cast("Any", fake_memory_client),
        model=ModelSettings(name="test-memories-model", effort="minimal"),
    )
    monkeypatch.setattr(type(cog.toolkit), "memory_writer", property(lambda _self: writer))

    message = FakeMessage(content="<@999> 嗨", author=FakeAuthor(user_id=88))
    context = ReplyContext(
        current_message=[EasyInputMessageParam(role="user", content="Alice (alice) [id: 88]: 嗨")]
    )
    await _answer(cog=cog, message=as_message(fake=message)).stream_answer(
        system_prompt="SYS", context=context
    )
    await drain_memory_turns(scopes=(user_scope(user_id=88), server_scope(server_id=1)))
    await wait_for_persisted_writes()

    content = message.replies[0].content or ""
    assert MEMORY_PENDING_NOTE not in content
    assert "-# ✏️ 記下了 偏好繁體中文；群組記憶：週五都在聊炸雞" in content
    assert USAGE_FOOTER_RE.sub("", content) == "了解"


@pytest.mark.usefixtures("no_memory_review")
async def test_answer_turn_omits_empty_tools_and_injects_available_tools_into_turn_context(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`selected_tools` controls attached tools and `Available tools:` while keeping `instructions` static."""
    logged = capture_logs(monkeypatch=monkeypatch, level="info")
    cog = _cog()
    cog.config = _config_stub(gemini_api_key="test-key")
    model = SlowModelSettings(name="gemini-4-neon", effort="medium")
    msg = FakeMessage(content="<@999> hi", author=FakeAuthor(user_id=1))
    turn_context = render_turn_context_block(message_created_at=msg.created_at, guild_id=123)
    current = EasyInputMessageParam(role="user", content="hi")

    cases: list[tuple[list[AnswerToolName] | None, list[object] | None, str, str]] = [
        ([], None, "Available tools: none", "none"),
        (["web_search"], [{"googleSearch": {}}], "Available tools: web_search", "web_search"),
        (
            ["url_fetch", "web_search"],
            [{"googleSearch": {}}, {"urlContext": {}}],
            "Available tools: web_search, url_fetch",
            "web_search,url_fetch",
        ),
        (
            None,
            [{"googleSearch": {}}, {"urlContext": {}}],
            "Available tools: web_search, url_fetch",
            "web_search,url_fetch",
        ),
    ]

    for selected_tools, _, _, _ in cases:
        await _answer(cog=cog, message=as_message(fake=msg)).stream_answer(
            system_prompt="SYS",
            context=ReplyContext(turn_context_block=turn_context, current_message=[current]),
            allow_research=True,
            slow_model=model,
            selected_tools=selected_tools,
        )

    rec = _recorded(cog).responses
    # Instructions never vary by selected tools (prefix caching).
    assert len(set(rec.create_instructions)) == 1
    assert rec.create_tools == [expected_tools for _, expected_tools, _, _ in cases]
    dispatches = [fields for text, fields in logged if text == "gen_reply answer dispatch"]
    assert [d["tools"] for d in dispatches] == [expected_log for _, _, _, expected_log in cases]
    for idx, (_, _, expected_line, _) in enumerate(cases):
        tc_parts = cast(
            "list[dict[str, str]]",
            cast("EasyInputMessageParam", rec.create_inputs[idx][-2])["content"],
        )
        expected_tags = "Available tags: <generate-voice>, <voice-style>, <generate-image>, <generate-music>, <generate-video>, <deep-research>, <write-memory>, <forget-memory>, <write-server-memory>, <set-schedule>, <stop-schedule>, <remove-schedule>, <cooldown>, <react>"
        assert f"{expected_line}\n{expected_tags}" in tc_parts[0]["text"]


@pytest.mark.parametrize(
    ("selected_tools", "expected_tools"),
    [([], None), (["web_search"], [{"googleSearch": {}}])],
    ids=["none", "web_search"],
)
@pytest.mark.usefixtures("no_memory_review")
async def test_qa_response_serializes_no_tools_key_when_selected_tools_is_empty(
    selected_tools: list[AnswerToolName], expected_tools: list[dict[str, object]] | None
) -> None:
    """An empty `selected_tools` omits the `tools` JSON field on the wire via `openai.omit`."""
    bodies: list[dict[str, object]] = []

    def handler(request: httpx2.Request) -> httpx2.Response:
        bodies.append(json.loads(request.content))
        delta_event = {
            "type": "response.output_text.delta",
            "sequence_number": 0,
            "item_id": "msg_1",
            "output_index": 0,
            "content_index": 0,
            "delta": "ok",
            "logprobs": [],
        }
        completed_event = {
            "type": "response.completed",
            "sequence_number": 1,
            "response": {
                "id": "resp_1",
                "object": "response",
                "created_at": 0,
                "model": "gemini-4-neon",
                "status": "completed",
                "output": [
                    {
                        "id": "msg_1",
                        "type": "message",
                        "status": "completed",
                        "role": "assistant",
                        "content": [{"type": "output_text", "text": "ok", "annotations": []}],
                    }
                ],
                "parallel_tool_calls": True,
                "tool_choice": "auto",
                "tools": [],
                "usage": {
                    "input_tokens": 1,
                    "input_tokens_details": {"cached_tokens": 0},
                    "output_tokens": 1,
                    "output_tokens_details": {"reasoning_tokens": 0},
                    "total_tokens": 2,
                },
            },
        }
        sse_body = (
            f"event: response.output_text.delta\ndata: {json.dumps(delta_event)}\n\n"
            f"event: response.completed\ndata: {json.dumps(completed_event)}\n\n"
        )
        return httpx2.Response(
            status_code=200,
            headers={"content-type": "text/event-stream"},
            content=sse_body.encode("utf-8"),
        )

    cog = _cog()
    cog.config = _config_stub()
    cog.toolkit.__dict__["openai_client"] = AsyncOpenAI(
        api_key="test",
        http_client=httpx2.AsyncClient(transport=httpx2.MockTransport(handler=handler)),
    )
    model = SlowModelSettings(name="gemini-4-neon", effort="low")
    msg = FakeMessage(content="<@999> hi", author=FakeAuthor(user_id=1))

    await _answer(cog=cog, message=as_message(fake=msg)).stream_answer(
        system_prompt="SYS",
        context=ReplyContext(),
        slow_model=model,
        selected_tools=selected_tools,
    )

    assert len(bodies) == 1
    if expected_tools is None:
        assert "tools" not in bodies[0]
    else:
        assert bodies[0]["tools"] == expected_tools


@pytest.mark.usefixtures("no_memory_review")
async def test_youtube_qa_threads_selected_tools_into_interactions(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """YouTube QA Interactions turns forward `selected_tools` and omit `tools` when empty."""
    monkeypatch.setattr(
        RuntimeModelCatalog,
        "slow_candidates",
        property(lambda _self: (SlowModelSettings(name="gemini-test", effort="high"),)),
    )
    cog = _cog()
    cog.config = _config_stub(gemini_api_key="test-key")
    interactions = _FakeInteractionsResource(events=interactions_turn_events())
    cog.toolkit.__dict__["gemini_client"] = FakeGeminiClient(interactions=interactions)

    url = "https://youtu.be/jNQXAC9IVRw"
    message = FakeMessage(content=f"<@999> 總結這影片 {url}", author=FakeAuthor(user_id=1))
    await _answer(cog=cog, message=as_message(fake=message)).stream_answer(
        system_prompt="SYS", context=ReplyContext(), effort="medium", yt_url=url, selected_tools=[]
    )
    await _answer(cog=cog, message=as_message(fake=message)).stream_answer(
        system_prompt="SYS",
        context=ReplyContext(),
        effort="medium",
        yt_url=url,
        selected_tools=["web_search"],
    )

    assert interactions.calls[0].tools is None
    assert interactions.calls[1].tools is not None
    assert [tool.type for tool in interactions.calls[1].tools] == ["google_search"]


@pytest.mark.usefixtures("no_memory_review", "memory_isolated_dir")
async def test_qa_pipeline_persists_debug_telemetry_including_markers_and_domains(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """QA turns record triage metrics, pre-answer timing, cited domains, and inline side effects."""
    cog = _cog()
    cog.config = _config_stub(
        feedback_enabled=True,
        cooldown=CooldownConfig(enabled=True),
        triage_tool_selection_enabled=True,
    )
    cog.toolkit.config = cog.config
    monkeypatch.setattr(
        RuntimeModelCatalog,
        "slow_candidates",
        property(lambda _self: (SlowModelSettings(name="gemini-4-neon", effort="high"),)),
    )
    _recorded(cog).responses.output_parsed = RecallRouteClassification(
        decision="QA",
        effort="medium",
        watch_video=False,
        link_context_sources=["twitter"],
        recall_user_ids=["42"],
        select_tools=["web_search"],
    )
    _recorded(cog).responses.stream_queue = [
        [
            _text_event(
                delta=(
                    "Done!"
                    "<write-memory>likes cats</write-memory>"
                    "<write-server-memory>server plays mario kart</write-server-memory>"
                    "<forget-memory>old hobby</forget-memory>"
                    "<cooldown>spam</cooldown>"
                )
            ),
            SimpleNamespace(
                type="response.completed",
                response=SimpleNamespace(
                    model="gemini-4-neon",
                    usage=SimpleNamespace(
                        input_tokens=100, output_tokens=50, input_tokens_details=None
                    ),
                    output=[
                        SimpleNamespace(
                            type="message",
                            content=[
                                SimpleNamespace(
                                    type="output_text",
                                    annotations=[
                                        SimpleNamespace(
                                            type="url_citation",
                                            url="https://docs.python.org/3/",
                                            title="Python",
                                        ),
                                        SimpleNamespace(
                                            type="url_citation",
                                            url="https://example.com/a",
                                            title="Example",
                                        ),
                                        SimpleNamespace(
                                            type="url_citation",
                                            url="https://docs.python.org/3/library/",
                                            title="Library",
                                        ),
                                    ],
                                )
                            ],
                        )
                    ],
                ),
            ),
        ]
    ]
    # Make `channel_is_public` True for public server-memory write eligibility.
    monkeypatch.setattr("discordbot.cogs.gen_reply.answer.channel_is_public", lambda **_kw: True)
    # Seed a recall candidate so `RecallRouteClassification` is offered.
    _seed_alias(subject_id=42, text="Boss(社群暱稱:李董)")
    _seed_fact(scope=user_scope(user_id=42), text="喜歡貓")

    message = FakeMessage(content="<@999> 問一下李董", author=FakeAuthor(user_id=10))
    await _run_pipeline(cog=cog, message=message)
    assert message.replies

    row = await load_reply_turn(reply_message_id=message.replies[-1].id)
    assert row is not None
    assert row.selected_tools == '["web_search"]'
    assert row.triage_model == cog.toolkit.runtime_models.triage_model.name
    assert row.triage_seconds is not None
    assert row.triage_seconds >= 0
    assert row.triage_fallback is False
    assert row.watch_video is False
    assert row.link_context_sources == '["twitter"]'
    assert row.recall_user_ids == '["42"]'
    assert row.pre_answer_seconds is not None
    assert row.pre_answer_seconds >= 0
    assert row.cited_domains == '["docs.python.org", "example.com"]'
    assert row.inline_memory_writes == 2
    assert row.inline_memory_forgets == 1
    assert row.inline_cooldown is True


@pytest.mark.usefixtures("no_memory_review", "memory_isolated_dir")
async def test_qa_private_channel_and_triage_fallback_telemetry(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Private channels exclude server memory writes, disabled cooldown stays False, and fallback sets True."""
    cog = _cog()
    cog.config = _config_stub(feedback_enabled=True, cooldown=CooldownConfig(enabled=False))
    cog.toolkit.config = cog.config
    monkeypatch.setattr(
        RuntimeModelCatalog,
        "slow_candidates",
        property(lambda _self: (SlowModelSettings(name="gemini-4-neon", effort="low"),)),
    )
    monkeypatch.setattr("discordbot.cogs.gen_reply.answer.channel_is_public", lambda **_kw: False)
    _recorded(cog).responses.output_parsed = None
    _recorded(cog).responses.stream_queue = [
        [
            _text_event(
                delta=(
                    "OK"
                    "<write-memory>personal note</write-memory>"
                    "<write-server-memory>blocked private server note</write-server-memory>"
                    "<cooldown>ignored while disabled</cooldown>"
                )
            ),
            _completed_event(input_tokens=50, output_tokens=20),
        ]
    ]
    message = FakeMessage(content="<@999> secret", author=FakeAuthor(user_id=10))
    await _run_pipeline(cog=cog, message=message)
    assert message.replies

    row = await load_reply_turn(reply_message_id=message.replies[-1].id)
    assert row is not None
    assert row.triage_fallback is True
    assert row.selected_tools == '["web_search", "url_fetch"]'
    assert row.link_context_sources == "[]"
    assert row.recall_user_ids == "[]"
    assert row.cited_domains == "[]"
    assert row.inline_memory_writes == 1
    assert row.inline_memory_forgets == 0
    assert row.inline_cooldown is False


@pytest.mark.usefixtures("no_memory_review", "memory_isolated_dir")
async def test_image_pipeline_persists_triage_and_pre_answer_telemetry_without_qa_fields() -> None:
    """IMAGE turns record triage and pre-answer telemetry while leaving QA-only columns NULL."""
    cog = _cog()
    cog.config = _config_stub(feedback_enabled=True)
    cog.toolkit.config = cog.config
    _recorded(cog).responses.output_parsed = RouteClassification(
        decision="IMAGE", effort="low", watch_video=False, link_context_sources=[]
    )
    _recorded(cog).responses.stream_queue = [
        [
            _text_event(delta="Here is your cat!"),
            _completed_event(input_tokens=50, output_tokens=10),
        ]
    ]
    message = FakeMessage(content="<@999> draw a cat", author=FakeAuthor(user_id=20))
    await _run_pipeline(cog=cog, message=message)
    assert message.replies

    row = await load_reply_turn(reply_message_id=message.replies[-1].id)
    assert row is not None
    assert row.route == "IMAGE"
    assert row.triage_model == cog.toolkit.runtime_models.triage_model.name
    assert row.triage_seconds is not None
    assert row.triage_seconds >= 0
    assert row.triage_fallback is False
    assert row.watch_video is False
    assert row.link_context_sources == "[]"
    assert row.recall_user_ids == "[]"
    assert row.pre_answer_seconds is not None
    assert row.pre_answer_seconds >= 0
    assert row.selected_tools is None
    assert row.cited_domains is None
    assert row.inline_memory_writes is None
    assert row.inline_memory_forgets is None
    assert row.inline_cooldown is None


@pytest.mark.usefixtures("no_memory_review")
async def test_qa_with_inline_media_persists_combined_cost_onto_reply_turn(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`reply_turn.cost_usd` includes QA cost plus accumulated inline media costs (and handles unpriced QA)."""
    qa_pricing = TokenPricing(input_cost_per_token=1e-6, output_cost_per_token=2e-6)
    monkeypatch.setattr(
        "discordbot.utils.llm_transcript.get_token_pricing",
        lambda model_name: qa_pricing if model_name == "priced-qa" else None,
    )

    class _PricedImageGen:
        async def generate_result(
            self, user_prompt: str, end_user_id: str, image_bytes_list: list[bytes] | None = None
        ) -> MediaGenerationResult:
            del user_prompt, end_user_id, image_bytes_list
            return MediaGenerationResult(
                media=RenderedMedia(
                    data=b"\x89PNG-fake",
                    telemetry=MediaRenderTelemetry(input_tokens=100, cost_usd=0.04),
                ),
                outcome="ok",
            )

    class _PricedMusicGen:
        async def generate(self, user_prompt: str) -> MusicClip:
            del user_prompt
            return MusicClip(
                audio=b"ID3-fake",
                mime_type="audio/mp3",
                telemetry=MediaRenderTelemetry(cost_usd=0.08),
            )

    cog = _cog()
    cog.config = _config_stub(feedback_enabled=True, gemini_api_key="test-key")
    cog.toolkit.config = cog.config
    monkeypatch.setattr(cog.toolkit, "image_generator", cast("ImageGenerator", _PricedImageGen()))
    monkeypatch.setattr(cog.toolkit, "music_generator", cast("MusicGenerator", _PricedMusicGen()))

    # 1. Priced QA + 2 inline images ($0.04 each) + 1 inline music ($0.08).
    _recorded(cog).responses.stream_queue = [
        [
            _text_event(
                delta=(
                    "Here you go "
                    "<generate-image>cat</generate-image>"
                    "<generate-image>dog</generate-image>"
                    "<generate-music>lofi</generate-music>"
                )
            ),
            SimpleNamespace(
                type="response.completed",
                response=SimpleNamespace(
                    model="priced-qa",
                    usage=SimpleNamespace(
                        input_tokens=1000, output_tokens=500, input_tokens_details=None
                    ),
                    output=[],
                ),
            ),
        ]
    ]
    msg1 = FakeMessage(content="<@999> make art and music", author=FakeAuthor(user_id=31))
    reply_id1 = await _answer(cog=cog, message=as_message(fake=msg1)).stream_answer(
        system_prompt="SYS",
        context=ReplyContext(),
        allow_research=False,
        question="make art and music",
        slow_model=SlowModelSettings(name="priced-qa", effort="low"),
    )
    assert reply_id1 is not None
    row1 = await load_reply_turn(reply_message_id=reply_id1)
    assert row1 is not None
    expected_qa_cost = 1000 * 1e-6 + 500 * 2e-6
    assert row1.cost_usd == pytest.approx(expected_qa_cost + 0.04 + 0.04 + 0.08)

    # 2. Unpriced QA (`cost_usd=None` on initial insert) + priced inline music ($0.08).
    _recorded(cog).responses.stream_queue = [
        [
            _text_event(delta="Music only <generate-music>ambient</generate-music>"),
            SimpleNamespace(
                type="response.completed",
                response=SimpleNamespace(
                    model="unpriced-qa",
                    usage=SimpleNamespace(
                        input_tokens=1000, output_tokens=500, input_tokens_details=None
                    ),
                    output=[],
                ),
            ),
        ]
    ]
    msg2 = FakeMessage(content="<@999> make music", author=FakeAuthor(user_id=31))
    reply_id2 = await _answer(cog=cog, message=as_message(fake=msg2)).stream_answer(
        system_prompt="SYS",
        context=ReplyContext(),
        allow_research=False,
        question="make music",
        slow_model=SlowModelSettings(name="unpriced-qa", effort="low"),
    )
    assert reply_id2 is not None
    row2 = await load_reply_turn(reply_message_id=reply_id2)
    assert row2 is not None
    assert row2.cost_usd == pytest.approx(0.08)


@pytest.mark.usefixtures("no_memory_review")
async def test_react_marker_coexists_with_answer_emoji_and_ignores_invalid() -> None:
    """Valid `<react>` adds a reaction alongside `ANSWER_EMOJI`; invalid `<react>` adds nothing."""
    cog = _cog()
    _recorded(cog).responses.stream_queue = [
        [
            _text_event(delta="笑死你真的假的<react>😂</react>"),
            _completed_event(input_tokens=10, output_tokens=5),
        ],
        [
            _text_event(delta="正常回你<react>:joy:</react>"),
            _completed_event(input_tokens=10, output_tokens=5),
        ],
    ]

    msg_valid = FakeMessage(content="<@999> 我今天把咖啡倒進鍵盤了", author=FakeAuthor(user_id=71))
    await _run_pipeline(cog=cog, message=msg_valid)
    assert msg_valid.added_reactions == [ANSWER_EMOJI, "😂"]
    assert msg_valid.removed_reactions == []
    valid_content = msg_valid.replies[0].content
    assert valid_content is not None
    assert "笑死你真的假的" in valid_content
    assert "<react>" not in valid_content

    msg_invalid = FakeMessage(content="<@999> 幫我查個東西", author=FakeAuthor(user_id=72))
    await _run_pipeline(cog=cog, message=msg_invalid)
    assert msg_invalid.added_reactions == [ANSWER_EMOJI]
    invalid_content = msg_invalid.replies[0].content
    assert invalid_content is not None
    assert "正常回你" in invalid_content
    assert "<react>" not in invalid_content


@pytest.mark.usefixtures("no_memory_review")
async def test_react_marker_omitted_and_ignored_on_scheduled_turn() -> None:
    """Scheduled turns omit `<react>` from `Available tags` and ignore `<react>` if emitted."""
    cog = _cog()
    _recorded(cog).responses.stream_queue = [
        [
            _text_event(delta="早安提醒<react>☀️</react>"),
            _completed_event(input_tokens=10, output_tokens=5),
        ]
    ]
    msg = FakeMessage(content="早安提醒", author=FakeAuthor(user_id=73))
    surface = TurnSurface.for_scheduled(
        message=as_message(fake=msg),
        trigger=ScheduledTurnTrigger(
            task_id=1,
            owner_id=73,
            schedule_summary="daily at 09:00 Asia/Taipei",
            scheduled_for=datetime(2026, 12, 20, 1, 0, tzinfo=UTC),
        ),
        guild_id=10,
        is_direct_message=False,
    )
    await _answer(cog=cog, message=as_message(fake=msg), surface=surface).stream_answer(
        system_prompt="SYS", context=ReplyContext(), allow_research=False
    )

    assert msg.added_reactions == []
    tc_item = cast("EasyInputMessageParam", _recorded(cog).responses.create_inputs[0][-2])
    assert "<react>" not in str(tc_item["content"])


@pytest.mark.usefixtures("no_memory_review")
@pytest.mark.parametrize("model_name", ["gemini-test", "claude-sonnet-4-6", "gpt-5.4"])
async def test_qa_stream_overrides_read_timeout_and_max_retries(model_name: str) -> None:
    """Streaming QA Responses calls override per-read timeout and SDK retries on every provider branch."""
    cog = _cog()
    msg = FakeMessage(content="<@999> hi", author=FakeAuthor(user_id=81))

    await _answer(cog=cog, message=as_message(fake=msg)).stream_answer(
        system_prompt="SYS",
        context=ReplyContext(),
        slow_model=SlowModelSettings(name=model_name, effort="low"),
    )

    options_calls = _recorded(cog).responses.create_client_options
    assert len(options_calls) == 1
    timeout = options_calls[0]["timeout"]
    assert isinstance(timeout, Timeout)
    assert timeout.connect == 5.0
    assert timeout.read == ANSWER_STREAM_READ_TIMEOUT_SECONDS
    assert timeout.write == 60.0
    assert timeout.pool == 60.0
    assert options_calls[0]["max_retries"] == ANSWER_STREAM_MAX_RETRIES


@pytest.mark.usefixtures("no_memory_review")
async def test_media_persona_stream_overrides_read_timeout_and_max_retries() -> None:
    """Streaming media-persona Responses calls override per-read timeout and SDK retries."""
    cog = _cog()
    msg = FakeMessage(content="<@999> draw a cat", author=FakeAuthor(user_id=82))
    delivered = await msg.reply(content="")
    context_task = asyncio.create_task(coro=asyncio.sleep(delay=0, result=ReplyContext()))

    await _answer(cog=cog, message=as_message(fake=msg)).stream_media_persona_reply(
        reply=as_message(fake=delivered),
        context_task=context_task,
        system_prompt="SYS",
        focus_part=ResponseInputImageParam(
            detail="auto", image_url="data:image/png;base64,AA==", type="input_image"
        ),
        media_noun="image",
    )

    options_calls = _recorded(cog).responses.create_client_options
    assert len(options_calls) == 1
    timeout = options_calls[0]["timeout"]
    assert isinstance(timeout, Timeout)
    assert timeout.connect == 5.0
    assert timeout.read == ANSWER_STREAM_READ_TIMEOUT_SECONDS
    assert timeout.write == 60.0
    assert timeout.pool == 60.0
    assert options_calls[0]["max_retries"] == ANSWER_STREAM_MAX_RETRIES


async def test_non_streaming_image_generator_keeps_default_client_timeout() -> None:
    """Non-streaming `ImageGenerator` calls stay on the client's 600s default without `with_options`."""
    cog = _cog()
    image_gen = ImageGenerator(
        client=cog.openai_client, image_model=RuntimeModelCatalog().image_model
    )

    data = await image_gen.generate(user_prompt="a cat", end_user_id="alice")
    assert data is not None
    assert _recorded(cog).options_calls == []
