"""Tests for the QA answer turn."""

from __future__ import annotations

from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, cast
import asyncio

from openai import APIError
import pytest
from nextcord.enums import InteractionContextType
from openai.types.responses.response_input_param import EasyInputMessageParam
from openai.types.responses.response_input_file_param import ResponseInputFileParam
from openai.types.responses.response_input_text_param import ResponseInputTextParam
from openai.types.responses.response_input_image_param import ResponseInputImageParam

from discordbot.typings.llm import LLMConfig
from discordbot.typings.models import SlowModelSettings, RuntimeModelCatalog
from discordbot.utils.llm_transcript import USAGE_FOOTER_RE
from discordbot.cogs.gen_reply.answer import AnswerTurn, count_media_parts
from discordbot.services.memory.store import user_scope, server_scope
from discordbot.cogs.gen_reply.context import ReplyContext, render_turn_context_block
from discordbot.cogs.gen_reply.surface import TurnSurface
from discordbot.services.memory.writer import RawMemoryDraft
from discordbot.services.memory.prompts import PHASE1_EVALUATOR_PROMPT
from discordbot.cogs.gen_reply.streaming import ResponseStreamer, IncompleteAnswerError
from discordbot.cogs.gen_reply.generation import ImageGenerator, VoiceGenerator
from discordbot.cogs.gen_reply.status_marks import YOUTUBE_EMOJI
from discordbot.services.memory.server_prompts import SERVER_PHASE1_EVALUATOR_PROMPT

from tests.helpers.memory import drain_memory_turns, wait_for_persisted_writes
from tests.helpers.casting import as_message, make_forbidden, make_not_found
from tests.helpers.gen_reply import FakeGeminiClient, interactions_turn_events
from tests.helpers.reply_fakes import (
    FakeAuthor,
    FakeMessage,
    _cog,
    _answer,
    _recorded,
    _text_event,
    _config_stub,
    _run_pipeline,
    _incomplete_event,
    _install_streamer,
    _stream_events_from,
    _mid_stream_unavailable,
    _assert_runtime_time_context,
)
from tests.helpers.link_sources import hosting_off_planner
from tests.helpers.ask_interaction import ASKER_ID, GUILD_ID, _toolkit, _interaction
from tests.helpers.logfire_capture import capture_logs

if TYPE_CHECKING:
    from collections.abc import AsyncIterator

    from openai.types.responses import ResponseStreamEvent
    from openai.types.responses.response_input_param import ResponseInputParam


def test_render_turn_context_block_carries_time_location_and_trailing_gap() -> None:
    """Turn context carries Discord's message timestamp, id-only location, and optional gap.

    Deliberately id-only: the guild NAME is owner-controlled text so it must never appear.
    """
    message = FakeMessage(content="hi")

    guild_block = render_turn_context_block(
        message_created_at=message.created_at,
        guild_id=424242,
        trailing_gap="==== 2 hours later ====",
    )
    guild_text = cast("list[dict[str, str]]", guild_block["content"])[0]["text"]
    assert guild_block["role"] == "user"
    assert "2026-06-10T11:04:05+08:00" in guild_text
    assert "Treat `message_created_at_asia_taipei` as now for this reply." in guild_text
    assert "guild id 424242" in guild_text
    assert "Test Guild" not in guild_text
    assert "==== 2 hours later ====" in guild_text

    dm_block = render_turn_context_block(message_created_at=message.created_at, guild_id=None)
    dm_text = cast("list[dict[str, str]]", dm_block["content"])[0]["text"]
    assert "424242" not in dm_text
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
    surface = TurnSurface(message=typed_message, guild_id=guild_id)

    await _run_pipeline(cog=cog, message=message, surface=surface)

    (instructions,) = _recorded(cog).responses.create_instructions
    (answer_input,) = _recorded(cog).responses.create_inputs
    assert "424242" not in instructions
    assert "2026-06-10T11:04:05+08:00" not in instructions
    input_text = str(answer_input)
    assert ("guild id 424242" in input_text) is (guild_id is not None)
    assert ("direct message (DM)" in input_text) is (guild_id is None)
    assert "2026-06-10T11:04:05+08:00" in input_text


@pytest.mark.parametrize("has_key", [True, False], ids=["with-key", "keyless"])
@pytest.mark.usefixtures("no_memory_review")
async def test_answer_passes_inline_generators_for_configured_backends(
    monkeypatch: pytest.MonkeyPatch, has_key: bool
) -> None:
    """Voice and image generators always ride QA; music and video require `gemini_api_key`."""
    cog = _cog()
    cog.config = _config_stub(gemini_api_key="test-key" if has_key else "")
    built = _install_streamer(monkeypatch=monkeypatch)
    logged = capture_logs(monkeypatch=monkeypatch, level="info")

    message = FakeMessage(content="<@999> hi", author=FakeAuthor(user_id=1))
    await _answer(cog=cog, message=as_message(fake=message)).stream_answer(
        system_prompt="SYS", context=ReplyContext(), allow_research=True
    )

    assert isinstance(built[0]["voice_generator"], VoiceGenerator)
    assert isinstance(built[0]["image_generator"], ImageGenerator)
    assert (built[0]["music_generator"] is not None) is has_key
    assert (built[0]["video_generator"] is not None) is has_key
    dispatch = next(fields for text, fields in logged if text == "gen_reply answer dispatch")
    assert dispatch["markers"] == (
        "voice,image,music,video,research" if has_key else "voice,image"
    )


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
        tools: list[object],
        stream: bool,
    ) -> AsyncIterator[ResponseStreamEvent]:
        """Records the call and returns the fake Interactions event stream."""
        del environment, tools, stream
        self.calls.append(
            SimpleNamespace(
                model=model,
                system_instruction=system_instruction,
                input=input,
                generation_config=generation_config,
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


async def test_the_answer_turn_propagates_a_stream_failure_without_retrying() -> None:
    """The QA answer path runs a single attempt and lets provider stream errors propagate."""
    cog = _cog()
    message = FakeMessage(content="hi")
    _recorded(cog).responses.stream_queue = [_mid_stream_unavailable()]

    with pytest.raises(APIError, match="MidStreamFallbackError"):
        await _run_pipeline(cog=cog, message=message)

    assert _recorded(cog).responses.create_streams.count(True) == 1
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
    ("context", "guild_id", "expected_source"),
    [
        (InteractionContextType.guild, GUILD_ID, f"source: guild {GUILD_ID}"),
        (InteractionContextType.bot_dm, None, "source: dm"),
    ],
)
def test_an_ask_turn_stamps_its_memory_with_where_it_happens(
    monkeypatch: pytest.MonkeyPatch,
    context: InteractionContextType,
    guild_id: int | None,
    expected_source: str,
) -> None:
    """The read and the write must name the same compartment, or memory goes in and never out.

    `Message.guild` is None here whatever the interaction says, so a source stamp taken from
    the message would file a server turn's `source_only` observations under `dm/` while the next
    turn in the same server read only `global` and that guild's own.
    """
    scheduled: list[dict[str, Any]] = []
    monkeypatch.setattr(
        "discordbot.cogs.gen_reply.answer.schedule_memory_update",
        lambda **kwargs: scheduled.append(kwargs),
    )
    interaction = _interaction(guild_id=guild_id, context=context)
    surface = TurnSurface.for_interaction(interaction=interaction, question="在幹嘛")
    turn = AnswerTurn(
        config=LLMConfig.model_construct(),
        media_delivery=hosting_off_planner(),
        toolkit=_toolkit(interaction=interaction),
        surface=surface,
    )

    turn._schedule_memory_updates(
        context=ReplyContext(),
        full_reply="好",
        streamer=ResponseStreamer(
            message=surface.message, surface=surface, media_delivery=hosting_off_planner()
        ),
    )

    assert [update["subject"] for update in scheduled] == [
        f"target_user_id: {ASKER_ID}\n{expected_source}"
    ]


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
    """Media persona failures drop 403 tracebacks while preserving `/ask` 404 traces at `warn`."""
    interaction = _interaction()
    surface = TurnSurface.for_interaction(interaction=interaction, question="畫一隻貓")
    turn = AnswerTurn(
        config=LLMConfig.model_construct(),
        media_delivery=hosting_off_planner(),
        toolkit=_toolkit(interaction=interaction),
        surface=surface,
    )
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
