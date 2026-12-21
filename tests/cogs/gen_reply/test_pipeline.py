"""Tests for one reply turn: routing, dispatch and linked-post context."""

from __future__ import annotations

import time
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, Literal
import asyncio
from datetime import UTC, datetime
from collections import Counter

import pytest
from nextcord import ButtonStyle
from pydantic import Field, BaseModel
from nextcord.components import Button as V2Button
from nextcord.components import ActionRow, Container, TextDisplay

from discordbot.typings.config import clear_bot_config_cache
from discordbot.typings.emojis import (
    DOUYIN_EMOJI,
    TIKTOK_EMOJI,
    THREADS_EMOJI,
    TWITTER_EMOJI,
    BILIBILI_EMOJI,
    FACEBOOK_EMOJI,
    INSTAGRAM_EMOJI,
    XIAOHONGSHU_EMOJI,
)
from discordbot.typings.models import SlowModelSettings, RouteClassification, RuntimeModelCatalog
from discordbot.cogs.gen_reply.answer import AnswerTurn
from discordbot.cogs.gen_reply.context import ReplyContext, ReplyContextBuilder
from discordbot.cogs.gen_reply.routing import RouteClassifier
from discordbot.cogs.gen_reply.surface import TurnSurface
from discordbot.cogs.gen_reply.pipeline import UNROUTED_REPLY, ReplyPipeline
from discordbot.typings.context_budgets import HISTORY_ANCHOR_MESSAGE_LIMIT
from discordbot.cogs.gen_reply.generation import ImageGenerator
from discordbot.cogs.gen_reply.media_reply import MediaReplyRoutes
from discordbot.cogs.gen_reply.speculation import (
    discard_link_tasks,
    run_until_deadline,
    await_deadline_bound_task,
    drain_deadline_bound_task,
)
from discordbot.cogs.gen_reply.link_sources import link_context_blocks
from discordbot.cogs.gen_reply.status_marks import IMAGE_EMOJI, VIDEO_EMOJI, ANSWER_EMOJI
from discordbot.cogs.gen_reply.attachment.inline import InlineRenderer
from discordbot.cogs.gen_reply.attachment.gemini_file_api import GeminiFileUploader

from tests.helpers.casting import as_message
from tests.helpers.llm_input import (
    LINK_SOURCE_BLOCKS,
    block_index,
    request_input,
    has_timeout_notice,
    has_link_context_block,
    extract_link_context_block,
)
from tests.helpers.usage_log import usage_records
from tests.helpers.reply_fakes import (
    _LINK_SOURCES,
    FakeAuthor,
    FakeMessage,
    FakeReference,
    FakeAttachment,
    _cog,
    _recorded,
    _png_bytes,
    _build_stub,
    _config_stub,
    _run_pipeline,
    _classify_stub,
    _install_streamer,
)
from tests.helpers.link_sources import SAMPLE_POST_URLS
from tests.helpers.logfire_capture import capture_logs

if TYPE_CHECKING:
    from pathlib import Path
    from collections.abc import Callable, Awaitable, AsyncIterator

    from openai.types.responses.response_input_param import EasyInputMessageParam

    from discordbot.typings.llm import LLMConfig
    from discordbot.cogs.gen_reply.cog import ReplyGeneratorCogs
    from discordbot.cogs.gen_reply.context import RecallPlan, MessageParts


@pytest.fixture
def quiet_turn(monkeypatch: pytest.MonkeyPatch, no_memory_review: None) -> None:
    """A whole turn with a canned answer and no memory review."""
    _install_streamer(monkeypatch=monkeypatch)


def _failing_build(
    after: Callable[[], Awaitable[object]],
) -> Callable[..., Awaitable[ReplyContext]]:
    """A `ReplyContextBuilder.build` that waits for the route's picks, then `after`, then fails."""

    async def build(
        self: ReplyContextBuilder, recall_picks: asyncio.Future[list[str]], **kwargs: object
    ) -> ReplyContext:
        """Fails once the route has resolved and `after` has returned."""
        del self, kwargs
        await recall_picks
        await after()
        raise RuntimeError("prep exploded")

    return build


def _delayed_build(seconds: float) -> Callable[..., Awaitable[ReplyContext]]:
    """The real `ReplyContextBuilder.build`, started `seconds` after the route's picks land."""
    real_build = ReplyContextBuilder.build

    async def build(
        self: ReplyContextBuilder,
        **kwargs: Any,  # noqa: ANN401 -- forwarded untouched to the real build
    ) -> ReplyContext:
        """Holds the build back past the picks, then runs it unchanged."""
        await kwargs["recall_picks"]
        await asyncio.sleep(seconds)
        return await real_build(self, **kwargs)

    return build


class _CleanupBoundBuilder:
    """A link builder that, once cancelled, holds its cleanup open until `release` is set."""

    def __init__(self) -> None:
        """Starts with no cancellation seen and the cleanup unreleased."""
        self.cleanup_started = asyncio.Event()
        self.release = asyncio.Event()
        self.cancellations = 0

    async def __call__(self, **kwargs: object) -> list[EasyInputMessageParam]:
        """Sleeps until cancelled, then counts every cancellation its cleanup receives."""
        del kwargs
        try:
            await asyncio.sleep(5)
        except asyncio.CancelledError:
            self.cancellations += 1
            self.cleanup_started.set()
            try:
                await self.release.wait()
            except asyncio.CancelledError:
                self.cancellations += 1
                raise
            raise
        return []


@pytest.mark.parametrize(
    argnames=("route", "expected_call"),
    argvalues=[("IMAGE", "handle_image"), ("VIDEO", "handle_video"), ("QA", "stream_answer")],
)
async def test_gen_reply_on_message_dispatches_routes(  # noqa: PLR0915 -- orchestrates per-route stubs
    monkeypatch: pytest.MonkeyPatch, route: Literal["IMAGE", "VIDEO", "QA"], expected_call: str
) -> None:
    """Verifies on_message dispatches each route to the expected handler."""
    cog = _cog()
    # A deployment where every route can run (VIDEO requires a Gemini key) with triage tool selection enabled.
    cog.config.gemini_api_key = "test-key"
    cog.config.triage_tool_selection_enabled = True
    # Distinctive non-fallback grade so the effort reaching the answer model is checked to
    # be the graded value, not the "high" default a failed parse would also produce.
    _recorded(cog).responses.output_parsed = RouteClassification(
        decision=route, effort="low", select_tools=["web_search"]
    )
    calls: list[str] = []
    prompts: list[str] = []
    prep_requests: list[int] = []
    prepared_context = ReplyContext()

    async def fake_prepare(
        self: object, history_limit: int, parts_task: object, recall: object, recall_picks: object
    ) -> ReplyContext:
        """Records context requests while staying off the memory and history paths."""
        del self, parts_task, recall, recall_picks
        prep_requests.append(history_limit)
        return prepared_context

    async def fake_reaction(
        message: FakeMessage, bot_user: object, emoji: str, previous: str | None = None
    ) -> str:
        """Records reaction state transitions."""
        calls.append(f"reaction:{emoji}")
        return emoji

    async def fake_image_handler(
        self: object, user_prompt: str, context_task: asyncio.Task[ReplyContext]
    ) -> None:
        """Records image handler dispatch and drains the handed-over context task."""
        del self
        contexts.append(await context_task)
        prompts.append(user_prompt)
        calls.append("handle_image")

    async def fake_video_handler(
        self: object, user_prompt: str, context_task: asyncio.Task[ReplyContext]
    ) -> None:
        """Records video handler dispatch and drains the handed-over context task."""
        del self
        contexts.append(await context_task)
        prompts.append(user_prompt)
        calls.append("handle_video")

    effort_flags: list[str] = []
    tool_picks: list[object] = []
    contexts: list[ReplyContext] = []

    async def fake_message_handler(  # noqa: PLR0913 -- stub mirrors AnswerTurn.stream_answer's signature
        self: object,
        system_prompt: str,
        context: ReplyContext,
        effort: str = "high",
        allow_research: bool = False,
        yt_url: str | None = None,
        question: str = "",
        regen: object = None,
        slow_model: object = None,
        selected_tools: object = None,
    ) -> int | None:
        """Records slow message handler dispatch."""
        del yt_url, allow_research, question, regen, slow_model
        calls.append("stream_answer")
        effort_flags.append(effort)
        tool_picks.append(selected_tools)
        contexts.append(context)
        return None

    monkeypatch.setattr(ReplyContextBuilder, "build", fake_prepare)
    monkeypatch.setattr("discordbot.cogs.gen_reply.surface.update_reaction", fake_reaction)
    monkeypatch.setattr(MediaReplyRoutes, "handle_image", fake_image_handler)
    monkeypatch.setattr(MediaReplyRoutes, "handle_video", fake_video_handler)
    monkeypatch.setattr(AnswerTurn, "stream_answer", fake_message_handler)

    message = FakeMessage(content="<@!999> hello", author=FakeAuthor(user_id=1))
    await cog.on_message(message=as_message(fake=message))
    expected_route_emoji = {"IMAGE": IMAGE_EMOJI, "VIDEO": VIDEO_EMOJI, "QA": ANSWER_EMOJI}[route]
    # order-contract: route mark is added before the route handler runs.
    assert calls == [f"reaction:{expected_route_emoji}", expected_call]
    # Route, effort and recall are one triage call on every route, IMAGE and VIDEO included.
    assert len(_recorded(cog).responses.parse_models) == 1
    # Every route consumes the one speculative context, IMAGE/VIDEO once their media is on
    # screen, so each issues exactly one prep request and receives that very context instance.
    assert Counter(prep_requests) == Counter([HISTORY_ANCHOR_MESSAGE_LIMIT])
    assert len(contexts) == 1
    assert contexts[0] is prepared_context
    if route in {"IMAGE", "VIDEO"}:
        assert prompts == ["hello"]
        assert effort_flags == []
        assert tool_picks == []
    else:
        # The route's grade and selected tools flow end-to-end into the QA answer model.
        assert effort_flags == ["low"]
        assert tool_picks == [["web_search"]]


async def test_a_reply_records_the_route_it_took(monkeypatch: pytest.MonkeyPatch) -> None:
    """One reply turn is one usage record, named after the route that served it."""
    cog = _cog()

    async def fake_message_handler(self: object, **kwargs: object) -> None:
        """Stands in for the answer so the turn completes without an LLM call."""
        del kwargs

    monkeypatch.setattr(
        RouteClassifier, "classify", _classify_stub(route=RouteClassification(decision="QA"))
    )
    monkeypatch.setattr(ReplyContextBuilder, "build", _build_stub(context=ReplyContext()))
    monkeypatch.setattr(AnswerTurn, "stream_answer", fake_message_handler)

    message = FakeMessage(content="<@999> recap", author=FakeAuthor(user_id=7))
    await cog.on_message(message=as_message(fake=message))

    (record,) = await usage_records()
    assert (record.kind, record.name) == ("reply", "QA")
    assert record.user_id == 7
    assert message.guild is not None
    assert record.guild_id == message.guild.id

    # The empty-prompt `?` reply runs no model and takes no route, so it is a misfire
    # rather than a conversation and stays out of the records.
    empty = FakeMessage(content="<@999>", author=FakeAuthor(user_id=7))
    empty.guild = None
    await cog.on_message(message=as_message(fake=empty))

    assert len(await usage_records()) == 1


async def test_a_failed_reply_records_that_it_never_routed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Someone still talked to the bot, so a failure before the router is still recorded."""
    cog = _cog()

    monkeypatch.setattr(RouteClassifier, "classify", _classify_stub(route=RuntimeError("boom")))
    monkeypatch.setattr(ReplyContextBuilder, "build", _build_stub(context=ReplyContext()))

    message = FakeMessage(content="<@999> hi", author=FakeAuthor(user_id=7))
    await cog.on_message(message=as_message(fake=message))

    (record,) = await usage_records()
    assert (record.kind, record.name) == ("reply", UNROUTED_REPLY)


async def test_a_failed_route_cancels_the_build_waiting_on_its_picks(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The picks are never resolved when the route raises, so the turn must cancel the build."""
    cog = _cog()
    build_cancelled = asyncio.Event()

    async def waiting_prepare(
        self: object, recall_picks: asyncio.Future[list[str]], **kwargs: object
    ) -> ReplyContext:
        """Waits on the picks the way the real build does, and notes being cancelled."""
        del self, kwargs
        try:
            await recall_picks
        except asyncio.CancelledError:
            build_cancelled.set()
            raise
        return ReplyContext()

    monkeypatch.setattr(RouteClassifier, "classify", _classify_stub(route=RuntimeError("boom")))
    monkeypatch.setattr(ReplyContextBuilder, "build", waiting_prepare)

    message = FakeMessage(content="<@999> hi", author=FakeAuthor(user_id=7))
    # Bounded so a turn that leaves the build waiting fails here instead of hanging the suite.
    await asyncio.wait_for(fut=cog.on_message(message=as_message(fake=message)), timeout=5)

    assert build_cancelled.is_set()


@pytest.mark.usefixtures("quiet_turn")
async def test_on_message_answers_a_keyless_video_route_as_qa(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Without a Gemini key a VIDEO route is answered as QA, never handed to the video handler.

    That handler pays for the director and then renders direct to Google, so on a keyless
    deployment it could only fail the whole turn.
    """
    cog = _cog()
    video_prompts: list[str] = []

    async def fake_video_handler(
        self: object, user_prompt: str, context_task: asyncio.Task[ReplyContext]
    ) -> None:
        """Records the dispatch and drains the handed-over context task."""
        del self
        await context_task
        video_prompts.append(user_prompt)

    monkeypatch.setattr(
        RouteClassifier, "classify", _classify_stub(route=RouteClassification(decision="VIDEO"))
    )
    monkeypatch.setattr(ReplyContextBuilder, "build", _build_stub(context=ReplyContext()))
    monkeypatch.setattr(MediaReplyRoutes, "handle_video", fake_video_handler)
    streams = _install_streamer(monkeypatch=monkeypatch)

    message = FakeMessage(content="<@!999> make a video of a cat", author=FakeAuthor(user_id=1))
    await cog.on_message(message=as_message(fake=message))

    assert video_prompts == []
    assert len(streams) == 1


@pytest.mark.parametrize("decision", ["IMAGE", "VIDEO"])
@pytest.mark.parametrize(
    ("user_prompt", "keeps_route"), [("", False), ("   ", False), ("make it blue", True)]
)
def test_media_route_without_an_instruction_is_answered_as_qa(
    bot_config_isolated: Path,
    decision: Literal["IMAGE", "VIDEO"],
    user_prompt: str,
    keeps_route: bool,
) -> None:
    """A media route on a bare attachment answers as QA under the asker's effort cap; text keeps it.

    The media routes render from the request text, so with none they could only guess.
    """
    bot_config_isolated.write_text(
        data='[global.models.slow.users.1]\nmax_effort = "low"\n', encoding="utf-8"
    )
    clear_bot_config_cache()
    cog = _cog()
    cog.config = _config_stub(gemini_api_key="test-key")
    message = as_message(fake=FakeMessage(content="<@!999>", author=FakeAuthor(user_id=1)))
    pipeline = ReplyPipeline(
        config=cog.config,
        media_delivery=cog.media_delivery,
        usage_recorder=cog.usage_recorder,
        toolkit=cog.toolkit,
        surface=TurnSurface.for_message(message=message),
        user_prompt=user_prompt,
    )

    resolved = pipeline._apply_route_overrides(
        route=RouteClassification(decision=decision, effort="high"),
        chosen_slow_model=cog.toolkit.runtime_models.slow_model,
    )

    if keeps_route:
        assert (resolved.decision, resolved.effort, resolved.select_tools) == (
            decision,
            "high",
            [],
        )
    else:
        assert (resolved.decision, resolved.effort, resolved.select_tools) == (
            "QA",
            "low",
            list(cog.toolkit.runtime_models.slow_model.available_tool_names),
        )


def _link_config(gemini_api_key: str) -> LLMConfig:
    """The config fields a QA reply carrying a linked post actually reads."""
    return _config_stub(file_api_enabled=True, gemini_api_key=gemini_api_key)


class _LinkCase(BaseModel):
    """How the pipeline tests drive one registered link source."""

    builder: str = Field(..., description="The `registry` global its builder is patched onto.")
    non_post_url: str = Field(
        ..., description="A link on the same site that names no post, so nothing is read."
    )
    emoji: str = Field(..., description="The marker a read of it leaves on the message.")
    media_switch: str = Field(..., description="The config field that turns its media ingest off.")
    takes_images: bool = Field(
        ..., description="Whether the source's builder accepts `image_renderer` for post images."
    )
    takes_video: bool = Field(
        ..., description="Whether the source's builder accepts `video_client` for video clips."
    )


# Keyed by registry name. Every family below is parametrized over the registry itself, so a source
# added there without a row here fails at collection instead of going untested.
_LINK_CASES: dict[str, _LinkCase] = {
    "threads": _LinkCase(
        builder="build_threads_context_messages",
        non_post_url="https://www.threads.com/@user",
        emoji=THREADS_EMOJI,
        media_switch="file_api_enabled",
        takes_images=True,
        takes_video=True,
    ),
    "facebook": _LinkCase(
        builder="build_facebook_context_messages",
        non_post_url="https://www.facebook.com/groups/123/",
        emoji=FACEBOOK_EMOJI,
        media_switch="file_api_enabled",
        takes_images=True,
        takes_video=True,
    ),
    "instagram": _LinkCase(
        builder="build_instagram_context_messages",
        non_post_url="https://www.instagram.com/instagram/",
        emoji=INSTAGRAM_EMOJI,
        media_switch="file_api_enabled",
        takes_images=True,
        takes_video=True,
    ),
    "twitter": _LinkCase(
        builder="build_twitter_context_messages",
        non_post_url="https://x.com/Dbacks",
        emoji=TWITTER_EMOJI,
        media_switch="file_api_enabled",
        takes_images=True,
        takes_video=True,
    ),
    "xiaohongshu": _LinkCase(
        builder="build_xiaohongshu_context_messages",
        non_post_url="https://www.rednote.com/user/profile/12345",
        emoji=XIAOHONGSHU_EMOJI,
        media_switch="file_api_enabled",
        takes_images=True,
        takes_video=True,
    ),
    "douyin": _LinkCase(
        builder="build_douyin_context_messages",
        non_post_url="https://www.douyin.com/user/MS4wLjABAAAAxyz",
        emoji=DOUYIN_EMOJI,
        media_switch="file_api_enabled",
        takes_images=True,
        takes_video=True,
    ),
    "tiktok": _LinkCase(
        builder="build_tiktok_context_messages",
        non_post_url="https://www.tiktok.com/@alice/photo/7123456789012345678",
        emoji=TIKTOK_EMOJI,
        media_switch="file_api_enabled",
        takes_images=False,
        takes_video=True,
    ),
    "bilibili": _LinkCase(
        builder="build_bilibili_context_messages",
        non_post_url="https://live.bilibili.com/12345",
        emoji=BILIBILI_EMOJI,
        media_switch="file_api_enabled",
        takes_images=False,
        takes_video=True,
    ),
}


_LINK_POST_BODY = "MOCK POST BODY"


class _FakeLinkBuilder:
    """Stands in for one source's builder, returning the block a readable post produces."""

    def __init__(self, source: str, delay: float) -> None:
        """Answers as `source`, `delay` seconds after each call."""
        self.source = source
        self.delay = delay
        self.calls: list[dict[str, object]] = []
        self.cancellations = 0

    async def __call__(self, **kwargs: object) -> list[EasyInputMessageParam]:
        """Records the call's kwargs, and every cancellation that lands while it waits."""
        self.calls.append(kwargs)
        if self.delay:
            try:
                await asyncio.sleep(self.delay)
            except asyncio.CancelledError:
                self.cancellations += 1
                raise
        return link_context_blocks(
            separator=LINK_SOURCE_BLOCKS[self.source].separators[0], text=_LINK_POST_BODY
        )


def _patch_link_builder(
    monkeypatch: pytest.MonkeyPatch, source: str, delay: float = 0
) -> _FakeLinkBuilder:
    """Puts a `_FakeLinkBuilder` where the registry looks `source`'s builder up."""
    builder = _FakeLinkBuilder(source=source, delay=delay)
    monkeypatch.setattr(
        f"discordbot.cogs.gen_reply.link_sources.registry.{_LINK_CASES[source].builder}", builder
    )
    return builder


def _link_cog(
    sources: list[str], decision: str = "QA", gemini_api_key: str = "key"
) -> ReplyGeneratorCogs:
    """A cog under `_link_config` whose route call picks `decision` and selects `sources`.

    The config and the toolkit carry the same Gemini key, as they do when the cog builds its
    toolkit from its own config.
    """
    cog = _cog()
    _recorded(cog).responses.output_parsed = RouteClassification.model_validate({
        "decision": decision,
        "link_context_sources": sources,
    })
    cog.config = _link_config(gemini_api_key=gemini_api_key)
    cog.toolkit.config = cog.config
    return cog


def _link_message(text: str) -> FakeMessage:
    """A message addressed to the bot, so the whole turn runs on it."""
    return FakeMessage(content=f"<@999> {text}", author=FakeAuthor(user_id=1))


@pytest.mark.parametrize("name", _LINK_SOURCES)
@pytest.mark.usefixtures("quiet_turn")
async def test_on_message_does_not_start_incidental_link_context(
    monkeypatch: pytest.MonkeyPatch, name: str
) -> None:
    """An incidental registered link starts no source work and injects no source claim."""
    cog = _link_cog(sources=[])
    builder = _patch_link_builder(monkeypatch=monkeypatch, source=name)

    await cog.on_message(
        message=as_message(fake=_link_message(text=f"unrelated question {SAMPLE_POST_URLS[name]}"))
    )

    assert builder.calls == []
    assert not has_link_context_block(
        request=request_input(responses=_recorded(cog).responses), source=name
    )


@pytest.mark.usefixtures("quiet_turn")
async def test_pipeline_offers_only_chosen_model_tools_to_triage_and_answer(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """With `triage_tool_selection_enabled=True`, `ReplyPipeline` scopes triage and QA tools to `slow_model`."""
    cog = _cog()
    cog.config.triage_tool_selection_enabled = True
    monkeypatch.setattr(
        RuntimeModelCatalog,
        "slow_candidates",
        property(lambda _self: (SlowModelSettings(name="gpt-5.4", effort="low"),)),
    )
    _recorded(cog).responses.output_parsed = RouteClassification(
        decision="QA", effort="medium", select_tools=["url_fetch", "web_search"]
    )

    await cog.on_message(message=as_message(fake=_link_message(text="check https://example.test")))

    rec = _recorded(cog).responses
    assert "url_fetch" not in rec.parse_instructions[0]
    assert "`web_search`" in rec.parse_instructions[0]
    assert rec.create_tools == [[{"type": "web_search"}]]


@pytest.mark.usefixtures("quiet_turn")
async def test_pipeline_attaches_all_model_tools_uniformly_when_triage_tool_selection_disabled(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """By default (`triage_tool_selection_enabled=False`), triage omits tool rules and QA attaches all model tools."""
    cog = _cog()
    assert cog.config.triage_tool_selection_enabled is False
    _recorded(cog).responses.output_parsed = RouteClassification(
        decision="QA", effort="medium", select_tools=[]
    )

    monkeypatch.setattr(
        RuntimeModelCatalog,
        "slow_candidates",
        property(lambda _self: (SlowModelSettings(name="gemini-4-neon", effort="low"),)),
    )
    await cog.on_message(message=as_message(fake=_link_message(text="hi")))

    # Even if triage ignores the empty-list prompt and returns a subset, QA still gets all tools.
    _recorded(cog).responses.output_parsed = RouteClassification(
        decision="QA", effort="medium", select_tools=["web_search"]
    )
    await cog.on_message(message=as_message(fake=_link_message(text="check this")))

    monkeypatch.setattr(
        RuntimeModelCatalog,
        "slow_candidates",
        property(lambda _self: (SlowModelSettings(name="gpt-5.4", effort="low"),)),
    )
    _recorded(cog).responses.output_parsed = RouteClassification(
        decision="QA", effort="medium", select_tools=[]
    )
    await cog.on_message(message=as_message(fake=_link_message(text="hello")))

    rec = _recorded(cog).responses
    for instructions in rec.parse_instructions:
        assert "leave it empty (`[]`)" in instructions
        assert "`web_search`" not in instructions
        assert "`url_fetch`" not in instructions
    assert rec.create_tools == [
        [{"googleSearch": {}}, {"urlContext": {}}],
        [{"googleSearch": {}}, {"urlContext": {}}],
        [{"type": "web_search"}],
    ]
    assert "Available tools: web_search, url_fetch" in str(rec.create_inputs[0])
    assert "Available tools: web_search, url_fetch" in str(rec.create_inputs[1])
    assert "Available tools: web_search" in str(rec.create_inputs[2])
    assert "Available tools: web_search, url_fetch" not in str(rec.create_inputs[2])


@pytest.mark.parametrize("name", _LINK_SOURCES)
@pytest.mark.usefixtures("quiet_turn")
async def test_on_message_injects_a_selected_link_source_before_current(
    monkeypatch: pytest.MonkeyPatch, name: str
) -> None:
    """The post the router selected reaches the answer input, ahead of the current message.

    The message also gets the source's persistent marker, the same one its expansion cog adds; a
    source with no expansion cog is marked by this path alone.
    """
    case = _LINK_CASES[name]
    cog = _link_cog(sources=[name])
    builder = _patch_link_builder(monkeypatch=monkeypatch, source=name)
    message = _link_message(text=f"這在講什麼 {SAMPLE_POST_URLS[name]}")

    await cog.on_message(message=as_message(fake=message))

    (call,) = builder.calls
    assert call["url"] == SAMPLE_POST_URLS[name]
    if case.takes_images:
        assert isinstance(call["image_renderer"], GeminiFileUploader)
    else:
        assert "image_renderer" not in call
    if case.takes_video:
        assert call["video_client"] is cog.toolkit.gemini_client
    else:
        assert "video_client" not in call
    answer = request_input(responses=_recorded(cog).responses)
    assert extract_link_context_block(request=answer, source=name) == _LINK_POST_BODY
    assert block_index(request=answer, kind=name) < block_index(request=answer, kind="current")
    assert case.emoji in message.added_reactions


@pytest.mark.parametrize("name", _LINK_SOURCES)
@pytest.mark.usefixtures("quiet_turn")
async def test_on_message_hands_each_link_build_the_deadline_it_is_held_to(
    monkeypatch: pytest.MonkeyPatch, name: str
) -> None:
    """A builder is told the very deadline its build is cancelled at.

    Its media step stops short of that deadline so the post's text still comes back; told any
    other one, a slow read would again leave the step running into the cancellation.
    """
    cog = _link_cog(sources=[name])
    builder = _patch_link_builder(monkeypatch=monkeypatch, source=name)
    enforced: list[float] = []

    async def recording_run_until_deadline(
        awaitable: Awaitable[list[EasyInputMessageParam]], deadline: float
    ) -> list[EasyInputMessageParam]:
        """Notes the deadline the pipeline holds the build to, then enforces it as usual."""
        enforced.append(deadline)
        return await run_until_deadline(awaitable=awaitable, deadline=deadline)

    monkeypatch.setattr(
        "discordbot.cogs.gen_reply.pipeline.run_until_deadline", recording_run_until_deadline
    )

    await cog.on_message(
        message=as_message(fake=_link_message(text=f"這在講什麼 {SAMPLE_POST_URLS[name]}"))
    )

    (call,) = builder.calls
    assert enforced == [call["deadline"]]


@pytest.mark.parametrize("name", _LINK_SOURCES)
@pytest.mark.usefixtures("quiet_turn")
async def test_on_message_reads_a_linked_post_without_a_gemini_key(
    monkeypatch: pytest.MonkeyPatch, name: str
) -> None:
    """A keyless deployment still gets the linked post's text, not a generic failure.

    The direct client raises on an empty key, so touching it while assembling the builder call
    would fail the whole reply before the builder's own text-only degradation could run. The
    ingest flag needs the key as well, or a builder would be told it may upload while holding no
    client to upload with.
    """
    case = _LINK_CASES[name]
    cog = _link_cog(sources=[name], gemini_api_key="")
    builder = _patch_link_builder(monkeypatch=monkeypatch, source=name)

    await cog.on_message(
        message=as_message(fake=_link_message(text=f"這在講什麼 {SAMPLE_POST_URLS[name]}"))
    )

    (call,) = builder.calls
    if case.takes_images:
        assert isinstance(call["image_renderer"], InlineRenderer)
    else:
        assert "image_renderer" not in call
    if case.takes_video:
        assert call["video_client"] is None
    else:
        assert "video_client" not in call
    assert has_link_context_block(
        request=request_input(responses=_recorded(cog).responses), source=name
    )


@pytest.mark.parametrize("name", _LINK_SOURCES)
@pytest.mark.usefixtures("quiet_turn")
async def test_on_message_link_media_ingest_kill_switch(
    monkeypatch: pytest.MonkeyPatch, name: str
) -> None:
    """With `file_api_enabled=False`, images inline via `InlineRenderer` and video clips skip."""
    case = _LINK_CASES[name]
    cog = _link_cog(sources=[name])
    monkeypatch.setattr(cog.config, case.media_switch, False)
    builder = _patch_link_builder(monkeypatch=monkeypatch, source=name)

    await cog.on_message(
        message=as_message(fake=_link_message(text=f"這在講什麼 {SAMPLE_POST_URLS[name]}"))
    )

    (call,) = builder.calls
    if case.takes_images:
        assert isinstance(call["image_renderer"], InlineRenderer)
    else:
        assert "image_renderer" not in call
    if case.takes_video:
        assert call["video_client"] is None
    else:
        assert "video_client" not in call


@pytest.mark.parametrize("name", _LINK_SOURCES)
@pytest.mark.usefixtures("quiet_turn")
async def test_on_message_uses_inline_images_and_skips_video_for_non_gemini_slow_model(
    monkeypatch: pytest.MonkeyPatch, name: str
) -> None:
    """A non-Gemini slow model inlines linked-post images and skips Gemini-only video ingestion."""
    case = _LINK_CASES[name]
    cog = _link_cog(sources=[name])
    monkeypatch.setattr(
        RuntimeModelCatalog,
        "slow_candidates",
        property(lambda _self: (SlowModelSettings(name="openai/gpt-5.4", effort="low"),)),
    )
    builder = _patch_link_builder(monkeypatch=monkeypatch, source=name)

    await cog.on_message(
        message=as_message(fake=_link_message(text=f"這在講什麼 {SAMPLE_POST_URLS[name]}"))
    )

    (call,) = builder.calls
    if case.takes_images:
        assert isinstance(call["image_renderer"], InlineRenderer)
    else:
        assert "image_renderer" not in call
    if case.takes_video:
        assert call["video_client"] is None
    else:
        assert "video_client" not in call


@pytest.mark.parametrize("name", _LINK_SOURCES)
@pytest.mark.usefixtures("quiet_turn")
async def test_on_message_skips_a_link_that_names_no_post(
    monkeypatch: pytest.MonkeyPatch, name: str
) -> None:
    """A profile, group page or live room is no post, so reading it would only waste a request."""
    cog = _link_cog(sources=[name])
    builder = _patch_link_builder(monkeypatch=monkeypatch, source=name)

    await cog.on_message(
        message=as_message(fake=_link_message(text=f"這是誰 {_LINK_CASES[name].non_post_url}"))
    )

    assert builder.calls == []
    assert not has_link_context_block(
        request=request_input(responses=_recorded(cog).responses), source=name
    )


@pytest.mark.parametrize("name", _LINK_SOURCES)
@pytest.mark.usefixtures("quiet_turn")
async def test_on_message_does_not_start_link_context_on_image_route(
    monkeypatch: pytest.MonkeyPatch, name: str
) -> None:
    """A non-QA route never starts link work even if the router selects that source."""
    cog = _link_cog(sources=[name], decision="IMAGE")
    builder = _patch_link_builder(monkeypatch=monkeypatch, source=name)

    async def drain_context(
        self: MediaReplyRoutes, context_task: asyncio.Task[ReplyContext], **kwargs: object
    ) -> None:
        """Accepts the dispatched image request."""
        del self, kwargs
        await context_task

    monkeypatch.setattr(MediaReplyRoutes, "handle_image", drain_context)

    await cog.on_message(
        message=as_message(fake=_link_message(text=f"畫這個 {SAMPLE_POST_URLS[name]}"))
    )

    assert builder.calls == []


@pytest.mark.parametrize("name", _LINK_SOURCES)
@pytest.mark.usefixtures("quiet_turn")
async def test_on_message_link_grace_timeout_injects_notice(
    monkeypatch: pytest.MonkeyPatch, name: str
) -> None:
    """A build slower than the post-route grace injects the source's timeout notice instead.

    The notice keeps the model from claiming it cannot open the link, and the answer still
    streams.
    """
    cog = _link_cog(sources=[name])
    monkeypatch.setattr("discordbot.cogs.gen_reply.pipeline.LINK_CONTEXT_GRACE_SECONDS", 0.01)
    _patch_link_builder(monkeypatch=monkeypatch, source=name, delay=5)

    await cog.on_message(
        message=as_message(fake=_link_message(text=f"這在講什麼 {SAMPLE_POST_URLS[name]}"))
    )

    assert has_timeout_notice(
        request=request_input(responses=_recorded(cog).responses), source=name
    )


@pytest.mark.parametrize("name", _LINK_SOURCES)
@pytest.mark.usefixtures("quiet_turn")
async def test_on_message_reads_a_replied_to_link_for_every_source(
    monkeypatch: pytest.MonkeyPatch, name: str
) -> None:
    """Every registered source (including Douyin and Bilibili) reads a link in the replied-to message."""
    cog = _link_cog(sources=[name])
    builder = _patch_link_builder(monkeypatch=monkeypatch, source=name)
    parent = FakeMessage(
        content=f"看看這篇 {SAMPLE_POST_URLS[name]}", author=FakeAuthor(user_id=4)
    )
    message = _link_message(text="這個在講什麼")
    message.reference = FakeReference(resolved=parent)

    await cog.on_message(message=as_message(fake=message))

    answer = request_input(responses=_recorded(cog).responses)
    assert [call["url"] for call in builder.calls] == [SAMPLE_POST_URLS[name]]
    assert extract_link_context_block(request=answer, source=name) == _LINK_POST_BODY
    # Hop 1 was already visible to triage in `reference_messages`, so no ancestor hint is injected.
    triage_rendered = str(_recorded(cog).responses.parse_inputs[0])
    assert "Linked posts found earlier in the reply chain" not in triage_rendered


@pytest.mark.parametrize("name", _LINK_SOURCES)
@pytest.mark.usefixtures("quiet_turn")
async def test_on_message_resolves_hop_2_link_once_for_triage_and_dispatch(
    monkeypatch: pytest.MonkeyPatch, name: str
) -> None:
    """Replying to a friend's reply or expansion card surfaces hop 2 to triage and dispatch in one fetch."""
    cog = _link_cog(sources=[name])
    builder = _patch_link_builder(monkeypatch=monkeypatch, source=name)
    origin = FakeMessage(content=f"原連結 {SAMPLE_POST_URLS[name]}", author=FakeAuthor(user_id=3))
    hop1 = FakeMessage(content="笑死他在講啥", author=FakeAuthor(user_id=4))
    hop1.reference = FakeReference(message_id=origin.id)
    message = _link_message(text="幫我看這個")
    message.reference = FakeReference(resolved=hop1)

    fetched_ids: list[int] = []

    async def fake_fetch(message_id: int, /) -> FakeMessage:
        fetched_ids.append(message_id)
        return origin

    message.channel.fetch_message = fake_fetch

    await cog.on_message(message=as_message(fake=message))

    # Reply chain is resolved once per turn and reused across triage and link dispatch.
    assert fetched_ids == [origin.id]
    triage_input = _recorded(cog).responses.parse_inputs[0]
    triage_text = str(triage_input)
    assert "Linked posts found earlier in the reply chain" in triage_text
    assert f"- {name} (2 hops up): {SAMPLE_POST_URLS[name]}" in triage_text
    # Answer context keeps Reference Message strictly on hop 1 while injecting the hop-2 link block.
    answer = request_input(responses=_recorded(cog).responses)
    assert [call["url"] for call in builder.calls] == [SAMPLE_POST_URLS[name]]
    assert extract_link_context_block(request=answer, source=name) == _LINK_POST_BODY
    assert "笑死他在講啥" in str(answer)
    assert "原連結" not in str(answer)


@pytest.mark.usefixtures("quiet_turn")
async def test_on_message_resolves_hop_2_youtube_once_for_triage_and_answer(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A hop-2 YouTube URL reaches both triage (via hint block) and `stream_answer(yt_url=...)`."""
    yt_url = "https://youtu.be/jNQXAC9IVRw"
    cog = _cog()
    _recorded(cog).responses.output_parsed = RouteClassification(
        decision="QA", watch_video=True, effort="medium"
    )
    origin = FakeMessage(content=f"看這支 {yt_url}", author=FakeAuthor(user_id=3))
    friend = FakeMessage(content="笑死他在講啥", author=FakeAuthor(user_id=4))
    friend.reference = FakeReference(message_id=origin.id)
    message = _link_message(text="總結重點")
    message.reference = FakeReference(resolved=friend)

    fetched_ids: list[int] = []

    async def fake_fetch(message_id: int, /) -> FakeMessage:
        fetched_ids.append(message_id)
        return origin

    message.channel.fetch_message = fake_fetch

    seen_yt_urls: list[str | None] = []

    async def capture_stream_answer(
        self: AnswerTurn,
        **kwargs: Any,  # noqa: ANN401 -- mirrors AnswerTurn.stream_answer kwargs
    ) -> int | None:
        del self
        seen_yt_urls.append(kwargs.get("yt_url"))
        return None

    monkeypatch.setattr(AnswerTurn, "stream_answer", capture_stream_answer)

    await cog.on_message(message=as_message(fake=message))

    assert fetched_ids == [origin.id]
    triage_text = str(_recorded(cog).responses.parse_inputs[0])
    assert f"- youtube (2 hops up): {yt_url}" in triage_text
    assert seen_yt_urls == [yt_url]


@pytest.mark.usefixtures("quiet_turn")
async def test_on_message_does_not_reach_hop_3_for_triage_or_dispatch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A link at hop 3 is never fetched, never hinted to triage, and never starts a link build."""
    cog = _link_cog(sources=["bilibili"])
    builder = _patch_link_builder(monkeypatch=monkeypatch, source="bilibili")
    hop3 = FakeMessage(
        content=f"origin {SAMPLE_POST_URLS['bilibili']}", author=FakeAuthor(user_id=2)
    )
    hop2 = FakeMessage(content="hop 2 comment", author=FakeAuthor(user_id=3))
    hop2.reference = FakeReference(message_id=hop3.id)
    hop1 = FakeMessage(content="hop 1 comment", author=FakeAuthor(user_id=4))
    hop1.reference = FakeReference(message_id=hop2.id)
    message = _link_message(text="講什麼")
    message.reference = FakeReference(resolved=hop1)

    fetched_ids: list[int] = []

    async def fake_fetch(message_id: int, /) -> FakeMessage:
        fetched_ids.append(message_id)
        return {hop2.id: hop2, hop3.id: hop3}[message_id]

    message.channel.fetch_message = fake_fetch

    await cog.on_message(message=as_message(fake=message))

    assert fetched_ids == [hop2.id]
    assert "Linked posts found earlier in the reply chain" not in str(
        _recorded(cog).responses.parse_inputs[0]
    )
    assert builder.calls == []


@pytest.mark.usefixtures("quiet_turn")
async def test_on_message_replying_to_v2_expansion_card_lands_on_hop_2_original_url(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Replying to a bot V2 expansion card skips card buttons/text to hint and fetch hop 2's URL."""
    origin_url = SAMPLE_POST_URLS["threads"]
    cog = _link_cog(sources=["threads"])
    builder = _patch_link_builder(monkeypatch=monkeypatch, source="threads")
    origin = FakeMessage(content=f"看看這串 {origin_url}", author=FakeAuthor(user_id=3))
    card = FakeMessage(content="", author=FakeAuthor(bot=True, user_id=999))
    card.components = [
        Container(
            components=[
                TextDisplay(content="expanded card https://www.threads.com/@root/post/WRONG000")
            ]
        ),
        ActionRow(components=[V2Button(style=ButtonStyle.link, label="開啟", url=origin_url)]),
    ]
    card.reference = FakeReference(message_id=origin.id)
    message = _link_message(text="留言區在吵什麼")
    message.reference = FakeReference(resolved=card)

    fetched_ids: list[int] = []

    async def fake_fetch(message_id: int, /) -> FakeMessage:
        fetched_ids.append(message_id)
        return origin

    message.channel.fetch_message = fake_fetch

    await cog.on_message(message=as_message(fake=message))

    assert fetched_ids == [origin.id]
    triage_text = str(_recorded(cog).responses.parse_inputs[0])
    assert f"- threads (2 hops up): {origin_url}" in triage_text
    assert [call["url"] for call in builder.calls] == [origin_url]
    answer = request_input(responses=_recorded(cog).responses)
    assert extract_link_context_block(request=answer, source="threads") == _LINK_POST_BODY


@pytest.mark.usefixtures("quiet_turn")
async def test_on_message_link_context_grace_starts_when_route_finishes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A builder that finishes after the deadline cannot win while preparation is still running."""
    cog = _link_cog(sources=["douyin"])
    monkeypatch.setattr("discordbot.cogs.gen_reply.pipeline.LINK_CONTEXT_GRACE_SECONDS", 0.12)
    # Finishes after the shared grace but before the delayed resolver observes it.
    builder = _patch_link_builder(monkeypatch=monkeypatch, source="douyin", delay=0.14)
    monkeypatch.setattr(ReplyContextBuilder, "build", _delayed_build(seconds=0.18))

    await cog.on_message(
        message=as_message(fake=_link_message(text=f"這在講什麼 {SAMPLE_POST_URLS['douyin']}"))
    )

    answer = request_input(responses=_recorded(cog).responses)
    assert has_timeout_notice(request=answer, source="douyin")
    assert builder.cancellations == 1


@pytest.mark.usefixtures("quiet_turn")
async def test_on_message_keeps_link_context_finished_before_deadline(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A builder completed before the deadline remains usable after delayed preparation."""
    cog = _link_cog(sources=["douyin"])
    monkeypatch.setattr("discordbot.cogs.gen_reply.pipeline.LINK_CONTEXT_GRACE_SECONDS", 0.12)
    _patch_link_builder(monkeypatch=monkeypatch, source="douyin")
    monkeypatch.setattr(ReplyContextBuilder, "build", _delayed_build(seconds=0.18))

    await cog.on_message(
        message=as_message(fake=_link_message(text=f"這在講什麼 {SAMPLE_POST_URLS['douyin']}"))
    )

    answer = request_input(responses=_recorded(cog).responses)
    assert has_link_context_block(request=answer, source="douyin")
    assert not has_timeout_notice(request=answer, source="douyin")


def _build_after(after: Callable[[], Awaitable[object]]) -> Callable[..., Awaitable[ReplyContext]]:
    """A `ReplyContextBuilder.build` that finishes once the route's picks and `after` resolve."""

    async def build(
        self: ReplyContextBuilder, recall_picks: asyncio.Future[list[str]], **kwargs: object
    ) -> ReplyContext:
        """Waits on the picks and `after`, then returns an empty context."""
        del self, kwargs
        await recall_picks
        await after()
        return ReplyContext()

    return build


@pytest.mark.usefixtures("quiet_turn")
async def test_on_message_waits_for_deadline_cancelled_link_cleanup(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Resolver lets a deadline-cancelled builder finish cleanup before injecting its notice."""
    cog = _link_cog(sources=["douyin"])
    monkeypatch.setattr("discordbot.cogs.gen_reply.pipeline.LINK_CONTEXT_GRACE_SECONDS", 0.01)
    builder = _CleanupBoundBuilder()
    resolving = asyncio.Event()

    async def signalling_await(**kwargs: Any) -> list[EasyInputMessageParam]:  # noqa: ANN401 -- forwarded untouched to the real resolver
        """Marks the turn as waiting on the deadline-cancelled build."""
        resolving.set()
        return await await_deadline_bound_task(**kwargs)

    monkeypatch.setattr(
        ReplyContextBuilder, "build", _build_after(after=builder.cleanup_started.wait)
    )
    monkeypatch.setattr(
        "discordbot.cogs.gen_reply.link_sources.registry.build_douyin_context_messages", builder
    )
    monkeypatch.setattr(
        "discordbot.cogs.gen_reply.pipeline.await_deadline_bound_task", signalling_await
    )

    message = _link_message(text=f"這在講什麼 {SAMPLE_POST_URLS['douyin']}")
    message_task = asyncio.create_task(coro=cog.on_message(message=as_message(fake=message)))
    try:
        await asyncio.wait_for(fut=resolving.wait(), timeout=1)
        await asyncio.sleep(0)
        assert builder.cancellations == 1
        assert not message_task.done()
    finally:
        builder.release.set()
        await message_task

    answer = request_input(responses=_recorded(cog).responses)
    assert has_timeout_notice(request=answer, source="douyin")


@pytest.mark.usefixtures("quiet_turn")
async def test_on_message_cancellation_waits_for_deadline_cancelled_link_cleanup(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Outer cancellation waits for a deadline-owned builder cleanup before propagating."""
    cog = _link_cog(sources=["douyin"])
    monkeypatch.setattr("discordbot.cogs.gen_reply.pipeline.LINK_CONTEXT_GRACE_SECONDS", 0.01)
    builder = _CleanupBoundBuilder()
    resolving = asyncio.Event()

    async def signalling_await(**kwargs: Any) -> list[EasyInputMessageParam]:  # noqa: ANN401 -- forwarded untouched to the real resolver
        """Marks the turn as waiting on the deadline-cancelled build."""
        resolving.set()
        return await await_deadline_bound_task(**kwargs)

    monkeypatch.setattr(
        ReplyContextBuilder, "build", _build_after(after=builder.cleanup_started.wait)
    )
    monkeypatch.setattr(
        "discordbot.cogs.gen_reply.link_sources.registry.build_douyin_context_messages", builder
    )
    monkeypatch.setattr(
        "discordbot.cogs.gen_reply.pipeline.await_deadline_bound_task", signalling_await
    )

    message = _link_message(text=f"這在講什麼 {SAMPLE_POST_URLS['douyin']}")
    message_task = asyncio.create_task(coro=cog.on_message(message=as_message(fake=message)))
    await asyncio.wait_for(fut=resolving.wait(), timeout=1)
    await asyncio.sleep(0)
    message_task.cancel()
    try:
        await asyncio.sleep(0)
        assert builder.cancellations == 1
        assert not message_task.done()
    finally:
        builder.release.set()

    with pytest.raises(asyncio.CancelledError):
        await message_task
    assert builder.cancellations == 1


async def test_deadline_bound_task_outer_cancel_before_deadline_cancels_builder() -> None:
    """An outer cancellation before the deadline owns and drains the still-running builder."""
    builder_started = asyncio.Event()
    builder_cancelled = asyncio.Event()

    async def pending_builder() -> None:
        """Runs until the resolver cancellation owns it."""
        builder_started.set()
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            builder_cancelled.set()
            raise

    event_loop = asyncio.get_running_loop()
    deadline = event_loop.time() + 5
    builder_task = asyncio.create_task(
        coro=run_until_deadline(awaitable=pending_builder(), deadline=deadline)
    )
    resolver_task = asyncio.create_task(
        coro=await_deadline_bound_task(
            task=builder_task, deadline=deadline, label="test", message_id=1
        )
    )
    await asyncio.wait_for(fut=builder_started.wait(), timeout=1)
    resolver_task.cancel()

    with pytest.raises(asyncio.CancelledError):
        await resolver_task
    assert builder_cancelled.is_set()
    assert builder_task.done()


@pytest.mark.usefixtures("quiet_turn")
async def test_on_message_cancelled_link_wait_logs_builder_failure_under_its_turn(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A builder failing while a cancelled turn drains it is logged with that turn's message id."""
    cog = _link_cog(sources=["douyin"])
    builder_started = asyncio.Event()
    resolving = asyncio.Event()

    async def failing_builder(**kwargs: object) -> list[EasyInputMessageParam]:
        """Runs until cancelled, then fails instead of cancelling."""
        del kwargs
        builder_started.set()
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            raise RuntimeError("builder cleanup failed") from None
        return []

    async def signalling_await(**kwargs: Any) -> list[EasyInputMessageParam]:  # noqa: ANN401 -- forwarded untouched to the real resolver
        """Marks the turn as waiting on the build, then waits exactly as the pipeline does."""
        resolving.set()
        return await await_deadline_bound_task(**kwargs)

    warned = capture_logs(monkeypatch=monkeypatch, level="warn")
    monkeypatch.setattr(
        "discordbot.cogs.gen_reply.link_sources.registry.build_douyin_context_messages",
        failing_builder,
    )
    monkeypatch.setattr(
        "discordbot.cogs.gen_reply.pipeline.await_deadline_bound_task", signalling_await
    )

    message = _link_message(text=f"這在講什麼 {SAMPLE_POST_URLS['douyin']}")
    message_task = asyncio.create_task(coro=cog.on_message(message=as_message(fake=message)))
    await asyncio.wait_for(fut=builder_started.wait(), timeout=1)
    await asyncio.wait_for(fut=resolving.wait(), timeout=1)
    message_task.cancel()

    with pytest.raises(asyncio.CancelledError):
        await message_task
    assert [
        fields["message_id"] for _, fields in warned if fields.get("task_label") == "douyin"
    ] == [message.id]


async def test_run_until_deadline_keeps_result_completed_before_delayed_resume() -> None:
    """A completed builder wins even if a briefly blocked loop resumes its waiter after deadline."""
    event_loop = asyncio.get_running_loop()
    result_future = event_loop.create_future()
    result_future.add_done_callback(lambda _: time.sleep(0.05))
    event_loop.call_soon(result_future.set_result, "ready")

    result = await run_until_deadline(awaitable=result_future, deadline=event_loop.time() + 0.02)

    assert result == "ready"


@pytest.mark.usefixtures("quiet_turn")
async def test_on_message_selected_link_contexts_share_one_post_route_grace(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Sequential resolution cannot grant every selected builder a fresh timeout."""
    cog = _link_cog(sources=["threads", "douyin"])
    monkeypatch.setattr("discordbot.cogs.gen_reply.pipeline.LINK_CONTEXT_GRACE_SECONDS", 0.12)
    # Threads uses most of the shared budget before the first registry entry resolves; Douyin
    # would finish under a second fresh timeout, but not under the same shared deadline.
    _patch_link_builder(monkeypatch=monkeypatch, source="threads", delay=0.14)
    _patch_link_builder(monkeypatch=monkeypatch, source="douyin", delay=0.22)

    urls = f"{SAMPLE_POST_URLS['threads']} {SAMPLE_POST_URLS['douyin']}"
    await cog.on_message(message=as_message(fake=_link_message(text=f"這兩個在講什麼 {urls}")))

    answer = request_input(responses=_recorded(cog).responses)
    assert has_timeout_notice(request=answer, source="threads")
    assert has_timeout_notice(request=answer, source="douyin")


@pytest.mark.usefixtures("quiet_turn")
async def test_on_message_finally_backstop_cancels_link_tasks(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A failure after QA routing still cancels its selected in-flight link build."""
    cog = _link_cog(sources=["bilibili"])
    builder = _patch_link_builder(monkeypatch=monkeypatch, source="bilibili", delay=30)
    # Yields once after the picks, so the selected builder is in flight when the build fails.
    monkeypatch.setattr(
        ReplyContextBuilder, "build", _failing_build(after=lambda: asyncio.sleep(0))
    )

    await cog.on_message(
        message=as_message(fake=_link_message(text=f"這在講什麼 {SAMPLE_POST_URLS['bilibili']}"))
    )

    assert builder.cancellations == 1


@pytest.mark.usefixtures("quiet_turn")
async def test_on_message_finally_waits_for_deadline_owned_link_cleanup(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A prep failure drains a deadline-owned builder cleanup without cancelling it twice."""
    cog = _link_cog(sources=["bilibili"])
    monkeypatch.setattr("discordbot.cogs.gen_reply.pipeline.LINK_CONTEXT_GRACE_SECONDS", 0.01)
    builder = _CleanupBoundBuilder()
    draining = asyncio.Event()

    async def signalling_discard(**kwargs: Any) -> None:  # noqa: ANN401 -- forwarded untouched to the real drain
        """Marks the finally block as draining the link tasks."""
        draining.set()
        await discard_link_tasks(**kwargs)

    monkeypatch.setattr(
        "discordbot.cogs.gen_reply.link_sources.registry.build_bilibili_context_messages", builder
    )
    monkeypatch.setattr(
        "discordbot.cogs.gen_reply.pipeline.discard_link_tasks", signalling_discard
    )
    # Fails while the selected builder still owns its deadline cancellation cleanup.
    monkeypatch.setattr(
        ReplyContextBuilder, "build", _failing_build(after=builder.cleanup_started.wait)
    )

    message = _link_message(text=f"這在講什麼 {SAMPLE_POST_URLS['bilibili']}")
    message_task = asyncio.create_task(coro=cog.on_message(message=as_message(fake=message)))
    try:
        await asyncio.wait_for(fut=draining.wait(), timeout=1)
        await asyncio.sleep(0)
        assert builder.cancellations == 1
        assert not message_task.done()
    finally:
        builder.release.set()
        await message_task

    assert builder.cancellations == 1


@pytest.mark.parametrize(
    ("selected_sources", "expected_order"),
    [
        (["threads", "douyin", "bilibili"], ["threads", "douyin", "bilibili"]),
        (["bilibili", "threads"], ["threads", "bilibili"]),
    ],
)
@pytest.mark.usefixtures("quiet_turn")
async def test_on_message_orders_selected_link_blocks_in_registry_order(
    monkeypatch: pytest.MonkeyPatch, selected_sources: list[str], expected_order: list[str]
) -> None:
    """Selected sources are injected in registry order, not URL or router-return order.

    The URLs are pasted in reverse registry order on purpose: the splice must follow
    `LINK_CONTEXT_SOURCES` order (threads, douyin, bilibili), not text order, so the answer
    input stays deterministic however the user arranged the links.
    """
    cog = _link_cog(sources=selected_sources)
    patched = ("threads", "douyin", "bilibili")
    for name in patched:
        _patch_link_builder(monkeypatch=monkeypatch, source=name)

    urls = " ".join(SAMPLE_POST_URLS[name] for name in reversed(patched))
    await cog.on_message(message=as_message(fake=_link_message(text=f"這幾個在講什麼 {urls}")))

    answer = request_input(responses=_recorded(cog).responses)
    positions = [block_index(request=answer, kind=name) for name in expected_order]
    assert positions == sorted(positions)
    assert positions[-1] < block_index(request=answer, kind="current")
    for name in set(patched) - set(expected_order):
        assert not has_link_context_block(request=answer, source=name)


@pytest.mark.parametrize("effort", ["low", "medium", "high"])
async def test_handle_message_reply_uses_route_effort(
    effort: Literal["low", "medium", "high"],
) -> None:
    """The answer request's reasoning effort follows the route's grade, whichever it is."""
    cog = _cog()
    _recorded(cog).responses.output_parsed = RouteClassification(decision="QA", effort=effort)
    message = FakeMessage(content="<@999> why", author=FakeAuthor(user_id=1))

    await _run_pipeline(cog=cog, message=message)

    assert _recorded(cog).responses.create_reasonings[-1]["effort"] == effort


async def test_drain_deadline_bound_task_reraises_outer_cancellation_after_cleanup() -> None:
    """An outer cancellation during drain still finishes waiting for cleanup, then propagates."""
    cleanup_started = asyncio.Event()
    release_cleanup = asyncio.Event()
    cleanup_finished = asyncio.Event()

    async def cleaning_task() -> str:
        cleanup_started.set()
        await release_cleanup.wait()
        cleanup_finished.set()
        return "done"

    task = asyncio.create_task(coro=cleaning_task())
    await cleanup_started.wait()
    # Past deadline so `drain_deadline_bound_task` waits for cleanup instead of cancelling `task`.
    past_deadline = asyncio.get_running_loop().time() - 1.0
    drainer = asyncio.create_task(
        coro=drain_deadline_bound_task(
            task=task, deadline=past_deadline, label="bilibili", message_id=1
        )
    )
    await asyncio.sleep(0)
    drainer.cancel()
    await asyncio.sleep(0)
    assert not drainer.done(), "drainer must wait for cleanup before propagating cancellation"
    assert not cleanup_finished.is_set()

    release_cleanup.set()
    with pytest.raises(asyncio.CancelledError):
        await drainer
    assert cleanup_finished.is_set()


@pytest.mark.usefixtures("quiet_turn")
async def test_on_message_drains_link_tasks_if_marking_raises(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`link_builds` is bound before `_mark_link_sources` so a mark failure still cancels builds."""
    cog = _link_cog(sources=["bilibili"])
    builder = _patch_link_builder(monkeypatch=monkeypatch, source="bilibili", delay=30)

    async def fail_mark(self: object, emoji: str) -> None:
        del self, emoji
        await asyncio.sleep(0)
        raise RuntimeError("reaction failed")

    monkeypatch.setattr("discordbot.cogs.gen_reply.surface.TurnSurface.mark", fail_mark)

    await cog.on_message(
        message=as_message(fake=_link_message(text=f"這在講什麼 {SAMPLE_POST_URLS['bilibili']}"))
    )

    assert builder.cancellations == 1


def _media_bucket_cog(
    monkeypatch: pytest.MonkeyPatch,
    route: Literal["IMAGE", "VIDEO"],
    slow_model_name: str,
    file_api_enabled: bool = True,
) -> ReplyGeneratorCogs:
    """Returns a cog configured with both provider keys, `slow_model_name`, and `route`."""
    cog = _cog(file_api_enabled=file_api_enabled)
    cog.config = _config_stub(
        file_api_enabled=file_api_enabled,
        gemini_api_key="test-gemini-key",
        anthropic_api_key="sk-ant-test",
    )
    cog.toolkit.config = cog.config
    monkeypatch.setattr(
        RuntimeModelCatalog,
        "slow_candidates",
        property(lambda _self: (SlowModelSettings(name=slow_model_name, effort="high"),)),
    )
    _recorded(cog).responses.output_parsed = RouteClassification(decision=route, effort="low")
    return cog


async def _hold_until_cancelled(started: asyncio.Event, cancelled: asyncio.Event) -> None:
    """Marks `started`, waits forever, and marks `cancelled` when cancellation arrives."""
    started.set()
    try:
        await asyncio.Event().wait()
    except asyncio.CancelledError:
        cancelled.set()
        raise


def _extract_input_file_ids(request: object) -> list[str]:
    """Returns every `input_file` `file_id` found across a Responses API `input` list."""
    assert isinstance(request, list)
    file_ids: list[str] = []
    for item in request:
        content = item.get("content") if isinstance(item, dict) else None
        if not isinstance(content, list):
            continue
        for part in content:
            if isinstance(part, dict) and part.get("type") == "input_file":
                file_id = part.get("file_id")
                if isinstance(file_id, str):
                    file_ids.append(file_id)
    return file_ids


@pytest.mark.parametrize("route", ["IMAGE", "VIDEO"])
@pytest.mark.usefixtures("quiet_turn")
async def test_media_route_rebuilds_persona_context_on_attachment_bucket_mismatch(
    monkeypatch: pytest.MonkeyPatch, route: Literal["IMAGE", "VIDEO"]
) -> None:
    """A Claude slow model's Anthropic file handles never reach Gemini's media persona reply."""
    cog = _media_bucket_cog(
        monkeypatch=monkeypatch, route=route, slow_model_name="claude-sonnet-test"
    )
    anthropic_uploads = 0
    claude_uploaded = asyncio.Event()

    class _FakeAnthropicFiles:
        async def upload(self, **kwargs: object) -> SimpleNamespace:
            nonlocal anthropic_uploads
            del kwargs
            anthropic_uploads += 1
            claude_uploaded.set()
            return SimpleNamespace(
                id="file_011anthropic", expires_at=datetime(2099, 1, 1, tzinfo=UTC)
            )

    cog.toolkit.__dict__["anthropic_client"] = SimpleNamespace(files=_FakeAnthropicFiles())

    png = _png_bytes()
    history_msg = FakeMessage(content="earlier photo", author=FakeAuthor(user_id=2))
    history_msg.attachments = [
        FakeAttachment(
            filename="hist.png", content_type="image/png", payload=png, attachment_id=101
        )
    ]
    message = FakeMessage(content="<@999> make it dramatic", author=FakeAuthor(user_id=1))
    message.attachments = [
        FakeAttachment(
            filename="cur.png", content_type="image/png", payload=png, attachment_id=102
        )
    ]

    async def fake_history(limit: int, before: FakeMessage) -> AsyncIterator[FakeMessage]:
        del limit, before
        yield history_msg

    message.channel.history = fake_history

    real_plan_recall = ReplyContextBuilder.plan_recall
    plan_recall_count = 0

    def spy_plan_recall(self: ReplyContextBuilder) -> RecallPlan:
        nonlocal plan_recall_count
        plan_recall_count += 1
        return real_plan_recall(self)

    real_build = ReplyContextBuilder.build
    build_models: list[str] = []
    claude_build_started = asyncio.Event()

    async def spy_build(
        self: ReplyContextBuilder,
        **kwargs: Any,  # noqa: ANN401 -- forwarded untouched to the real build
    ) -> ReplyContext:
        assert self.slow_model is not None
        build_models.append(self.slow_model.name)
        if self.slow_model.name == "claude-sonnet-test":
            claude_build_started.set()
        return await real_build(self, **kwargs)

    real_classify = RouteClassifier.classify

    async def waiting_classify(
        self: RouteClassifier,
        **kwargs: Any,  # noqa: ANN401 -- forwarded untouched to the real classifier
    ) -> RouteClassification:
        # Hold routing until Claude's speculative upload and build have actually started, matching
        # production where the speculative Claude prep runs while the route HTTP call is in flight.
        await asyncio.wait_for(fut=claude_build_started.wait(), timeout=5)
        await asyncio.wait_for(fut=claude_uploaded.wait(), timeout=5)
        return await real_classify(self, **kwargs)

    monkeypatch.setattr(ReplyContextBuilder, "plan_recall", spy_plan_recall)
    monkeypatch.setattr(ReplyContextBuilder, "build", spy_build)
    monkeypatch.setattr(RouteClassifier, "classify", waiting_classify)

    await cog.on_message(message=as_message(fake=message))

    fast_model_name = cog.toolkit.runtime_models.fast_model.name
    assert anthropic_uploads >= 1
    assert plan_recall_count == 1
    assert Counter(build_models) == Counter(["claude-sonnet-test", fast_model_name])

    # The final streaming Responses call is the media persona reply on `fast_model`.
    assert _recorded(cog).responses.create_models[-1] == fast_model_name
    assert _recorded(cog).responses.create_streams[-1] is True
    file_ids = _extract_input_file_ids(request=_recorded(cog).responses.create_inputs[-1])
    # History + current attachments (plus the uploaded video focus part on VIDEO).
    assert len(file_ids) >= (3 if route == "VIDEO" else 2)
    assert all(file_id.startswith("https://files.test/") for file_id in file_ids)
    assert not any(file_id.startswith("file_") for file_id in file_ids)


@pytest.mark.usefixtures("quiet_turn")
async def test_media_route_discards_mismatched_speculative_tasks_and_drains_rebuilt_parts(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Bucket mismatch cancels old prep/parts and keeps active media parts drained on failure."""
    cog = _media_bucket_cog(
        monkeypatch=monkeypatch, route="IMAGE", slow_model_name="claude-sonnet-test"
    )
    started = {key: asyncio.Event() for key in ("old_prep", "old_parts", "new_prep", "new_parts")}
    cancelled = {key: asyncio.Event() for key in started}
    seen_recalls: list[tuple[RecallPlan, asyncio.Future[list[str]]]] = []
    real_render_parts = ReplyContextBuilder.render_parts

    async def holding_render_parts(
        self: ReplyContextBuilder, text_only: bool = False
    ) -> MessageParts:
        if text_only:
            return await real_render_parts(self, text_only=True)
        assert self.slow_model is not None
        slot = "old_parts" if self.slow_model.name == "claude-sonnet-test" else "new_parts"
        await _hold_until_cancelled(started=started[slot], cancelled=cancelled[slot])
        return ([], [])

    async def holding_build(
        self: ReplyContextBuilder,
        history_limit: int,
        parts_task: asyncio.Task[MessageParts],
        recall: RecallPlan,
        recall_picks: asyncio.Future[list[str]],
    ) -> ReplyContext:
        del history_limit, parts_task
        seen_recalls.append((recall, recall_picks))
        assert self.slow_model is not None
        slot = "old_prep" if self.slow_model.name == "claude-sonnet-test" else "new_prep"
        await _hold_until_cancelled(started=started[slot], cancelled=cancelled[slot])
        return ReplyContext()

    real_classify = RouteClassifier.classify

    async def waiting_classify(
        self: RouteClassifier,
        **kwargs: Any,  # noqa: ANN401 -- forwarded untouched to the real classifier
    ) -> RouteClassification:
        await asyncio.wait_for(fut=started["old_prep"].wait(), timeout=5)
        await asyncio.wait_for(fut=started["old_parts"].wait(), timeout=5)
        return await real_classify(self, **kwargs)

    async def failing_image_render(self: ImageGenerator, **kwargs: object) -> bytes:
        del self, kwargs
        await asyncio.wait_for(fut=started["new_prep"].wait(), timeout=5)
        await asyncio.wait_for(fut=started["new_parts"].wait(), timeout=5)
        raise RuntimeError("image backend failed")

    monkeypatch.setattr(ReplyContextBuilder, "render_parts", holding_render_parts)
    monkeypatch.setattr(ReplyContextBuilder, "build", holding_build)
    monkeypatch.setattr(RouteClassifier, "classify", waiting_classify)
    monkeypatch.setattr(ImageGenerator, "render", failing_image_render)

    message = FakeMessage(content="<@999> draw a cat", author=FakeAuthor(user_id=1))
    await asyncio.wait_for(fut=cog.on_message(message=as_message(fake=message)), timeout=5)

    assert all(event.is_set() for event in cancelled.values())
    assert len(seen_recalls) == 2
    assert seen_recalls[0][0] is seen_recalls[1][0]
    assert seen_recalls[0][1] is seen_recalls[1][1]


@pytest.mark.parametrize(
    ("route", "slow_model_name", "file_api_enabled"),
    [
        ("IMAGE", "gemini-4-neon", True),
        ("VIDEO", "gemini-4-neon", True),
        ("IMAGE", "claude-sonnet-test", False),
    ],
)
@pytest.mark.usefixtures("quiet_turn")
async def test_media_route_reuses_speculative_context_when_attachment_buckets_match(
    monkeypatch: pytest.MonkeyPatch,
    route: Literal["IMAGE", "VIDEO"],
    slow_model_name: str,
    file_api_enabled: bool,
) -> None:
    """Matching slow and fast attachment buckets reuse the speculative context without rebuilding."""
    cog = _media_bucket_cog(
        monkeypatch=monkeypatch,
        route=route,
        slow_model_name=slow_model_name,
        file_api_enabled=file_api_enabled,
    )

    prepared_context = ReplyContext()
    build_models: list[str] = []
    full_render_calls = 0
    received_contexts: list[ReplyContext] = []
    real_render_parts = ReplyContextBuilder.render_parts

    async def spy_render_parts(self: ReplyContextBuilder, text_only: bool = False) -> MessageParts:
        nonlocal full_render_calls
        if not text_only:
            full_render_calls += 1
        return await real_render_parts(self, text_only=text_only)

    async def spy_build(self: ReplyContextBuilder, **kwargs: object) -> ReplyContext:
        del kwargs
        assert self.slow_model is not None
        build_models.append(self.slow_model.name)
        return prepared_context

    async def capture_media(
        self: MediaReplyRoutes, user_prompt: str, context_task: asyncio.Task[ReplyContext]
    ) -> None:
        del self, user_prompt
        received_contexts.append(await context_task)

    monkeypatch.setattr(ReplyContextBuilder, "render_parts", spy_render_parts)
    monkeypatch.setattr(ReplyContextBuilder, "build", spy_build)
    monkeypatch.setattr(
        MediaReplyRoutes, "handle_image" if route == "IMAGE" else "handle_video", capture_media
    )

    message = FakeMessage(content="<@999> draw a cat", author=FakeAuthor(user_id=1))
    await cog.on_message(message=as_message(fake=message))

    assert build_models == [slow_model_name]
    assert full_render_calls == 1
    assert len(received_contexts) == 1
    assert received_contexts[0] is prepared_context
