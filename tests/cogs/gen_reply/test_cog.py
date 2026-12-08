"""Tests for the reply cog's listeners and its `/ask` command."""

from __future__ import annotations

from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, Literal, cast
import asyncio
from datetime import UTC, datetime, timedelta
import contextlib

import httpx2
from openai import APIError
import pytest
from nextcord import Attachment
from sqlalchemy import select

from discordbot.typings.llm import LLMConfig
from discordbot.utils.ai_ban import AccessDenialRow, record_user_restriction
from discordbot.cogs.gen_reply import cog as gen_reply_cog
from discordbot.typings.models import SlowModelSettings, RouteClassification, RuntimeModelCatalog
from discordbot.cogs.gen_reply.cog import ReplyGeneratorCogs
from discordbot.utils.sqlite_config import open_reply_session
from discordbot.cogs.gen_reply.context import ReplyContext, ReplyContextBuilder
from discordbot.cogs.gen_reply.routing import RouteClassifier
from discordbot.cogs.gen_reply.pipeline import ReplyPipeline
from discordbot.cogs.gen_reply.streaming import AnswerStreamError
from discordbot.cogs.gen_reply.turn_state import (
    dispatched_model,
    turn_diagnostics,
    current_answer_streamer,
)
from discordbot.cogs.gen_reply.status_marks import FAILED_EMOJI, EMPTY_PROMPT_EMOJI
from discordbot.cogs.gen_reply.feedback_store import ReplyFailureRow

from tests.helpers.casting import (
    as_bot,
    as_message,
    make_forbidden,
    make_not_found,
    make_invalid_form_body,
)
from tests.helpers.reply_fakes import (
    FakeAuthor,
    FakeMessage,
    FakeSnapshot,
    _cog,
    _route,
    _recorded,
    _build_stub,
    _media_routes,
    _classify_stub,
    _recorded_video,
    _ready_context_task,
)
from tests.helpers.discord_mocks import FakeUser, stub_bot
from tests.helpers.ask_interaction import (
    GUILD_ID,
    _CAT_PNG,
    BOT_USER_ID,
    ASK_SNOWFLAKE,
    _toolkit,
    _interaction,
)
from tests.helpers.logfire_capture import capture_logs

if TYPE_CHECKING:
    from collections.abc import Callable, Awaitable

    from nextcord.types.message import Attachment as AttachmentPayload

    from discordbot.cogs.gen_reply.surface import TurnSurface


async def test_gen_reply_routes_and_handlers_without_api() -> None:
    """Verifies route, video, and image handlers using fake APIs."""
    cog = _cog()
    message = FakeMessage(content="make a summary", author=FakeAuthor(user_id=1))
    _recorded(cog).responses.output_parsed = RouteClassification(decision="IMAGE")
    assert (await _route(cog=cog, message=message)).decision == "IMAGE"
    assert _recorded(cog).responses.parse_models[0] == cog.toolkit.runtime_models.triage_model.name

    await _media_routes(cog=cog, message=as_message(fake=message)).handle_video(
        user_prompt="video", context_task=_ready_context_task()
    )
    assert len(message.replies) == 1
    # Text-to-video: the fake director returns no draft, so `refine` falls back to the raw
    # request, which reaches omni as the interaction input text.
    create_input = _recorded_video(cog).create_inputs[0]
    assert [part["text"] for part in create_input if part["type"] == "text"] == ["video"]

    await _media_routes(cog=cog, message=as_message(fake=message)).handle_image(
        user_prompt="image", context_task=_ready_context_task()
    )
    assert _recorded(cog).images.generate_calls
    # The director returns no draft here either, so images.generate gets the raw request.
    assert _recorded(cog).images.generate_prompts == ["image"]
    # The image is delivered first, then a conversational reply streams onto that same
    # message via the flash fast_model with no tools.
    assert message.replies[-1].file is not None
    assert _recorded(cog).responses.create_models[-1] == cog.toolkit.runtime_models.fast_model.name
    assert _recorded(cog).responses.create_streams[-1] is True
    assert _recorded(cog).responses.create_tools[-1] is None


async def test_gen_reply_on_message_early_returns_and_errors(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verifies bot messages, unmentioned guild messages, empty prompts, and errors."""
    cog = _cog()
    bot_authored = FakeMessage(content="<@999> hi", author=FakeAuthor(bot=True))
    await cog.on_message(message=as_message(fake=bot_authored))
    assert bot_authored.replies == []

    unmentioned = FakeMessage(content="hello", author=FakeAuthor(user_id=1))
    await cog.on_message(message=as_message(fake=unmentioned))
    assert unmentioned.replies == []

    dm_empty = FakeMessage(content="<@999>", author=FakeAuthor(user_id=1))
    dm_empty.guild = None
    await cog.on_message(message=as_message(fake=dm_empty))
    assert dm_empty.replies[0].embed is None
    assert _recorded(cog).responses.parse_models == []

    monkeypatch.setattr(RouteClassifier, "classify", _classify_stub(route=RuntimeError("boom")))
    monkeypatch.setattr(ReplyContextBuilder, "build", _build_stub(context=ReplyContext()))
    failed = FakeMessage(content="<@999> fail", author=FakeAuthor(user_id=1))
    await cog.on_message(message=as_message(fake=failed))
    notice = failed.replies[0].embed
    assert notice is not None
    assert notice.footer.text == "RuntimeError"

    # Source deleted before the error embed lands: it falls back to an unparented send.
    deleted = FakeMessage(content="<@999> fail", author=FakeAuthor(user_id=1))
    deleted.reply_error = make_invalid_form_body()
    await cog.on_message(message=as_message(fake=deleted))
    assert deleted.replies == []
    assert deleted.channel.sent[0].embed is not None


async def test_a_turn_without_a_proxy_key_still_reports_its_failure() -> None:
    """Reading the request builds the toolkit, whose client the SDK refuses without a key."""
    cog = ReplyGeneratorCogs(
        bot=as_bot(
            fake=SimpleNamespace(
                user=SimpleNamespace(id=999, name="bot"), get_cog=lambda name: None
            )
        )
    )
    cog.config = LLMConfig.model_construct()
    message = FakeMessage(content="<@999> hi", author=FakeAuthor(user_id=1))

    await cog.on_message(message=as_message(fake=message))

    notice = message.replies[0].embed
    assert notice is not None
    assert notice.footer.text == "OpenAIError"
    assert message.added_reactions == [FAILED_EMOJI]


async def test_an_empty_mention_is_marked_as_well_as_answered() -> None:
    """A mention with nothing else in it gets marked on the message beside its plain reply."""
    cog = _cog()
    message = FakeMessage(content="<@999>", author=FakeAuthor(user_id=1))

    await cog.on_message(message=as_message(fake=message))

    assert message.added_reactions == [EMPTY_PROMPT_EMOJI]
    assert len(message.replies) == 1
    assert message.replies[0].embed is None


async def test_an_empty_mention_deleted_before_its_answer_gets_nothing() -> None:
    """An empty mention answers nothing once its message is gone, so no error notice lands."""
    cog = _cog()
    message = FakeMessage(content="<@999>", author=FakeAuthor(user_id=1))
    message.reply_error = make_invalid_form_body()

    await cog.on_message(message=as_message(fake=message))

    assert message.added_reactions == [EMPTY_PROMPT_EMOJI]
    assert message.channel.sent == []


@pytest.mark.parametrize(
    ("content", "in_guild", "expected_prompt"),
    [("", False, "draw a cat"), ("<@999> please", True, "please\ndraw a cat")],
    ids=["pure-dm-forward", "commented-guild-forward"],
)
async def test_on_message_folds_a_forward_into_the_prompt(
    monkeypatch: pytest.MonkeyPatch, content: str, in_guild: bool, expected_prompt: str
) -> None:
    """A forward's request reaches the pipeline as the prompt, after any comment of its own.

    A pure forward (empty content, payload only in snapshots) is not gated as an empty `?`, so an
    IMAGE/VIDEO route is not blank, and a commented one keeps the forwarded request rather than
    dropping it because the comment is non-empty. A guild forward triggers only via the mention.
    """
    cog = _cog()
    calls: list[tuple[FakeMessage, str]] = []

    async def record_pipeline(self: ReplyPipeline) -> None:
        """Records the prompt the pipeline receives."""
        calls.append((cast("FakeMessage", self.message), self.user_prompt))

    monkeypatch.setattr(ReplyPipeline, "run", record_pipeline)

    message = FakeMessage(content=content, author=FakeAuthor(user_id=1))
    if not in_guild:
        message.guild = None
    message.snapshots = [FakeSnapshot(content="draw a cat")]
    await cog.on_message(message=as_message(fake=message))

    assert message.replies == []
    assert calls == [(message, expected_prompt)]


@pytest.mark.usefixtures("no_memory_review")
async def test_a_failed_turn_records_the_model_it_dispatched(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`gen_reply failed` names the model the turn was on when it broke.

    The failure surfaces in `on_message`, frames above every place that picks a model, and a
    provider error rarely names the model it refused ("This model is currently experiencing
    high demand" names none). With many turns interleaved in one log file, re-deriving it from
    a neighbouring record means trusting that nothing else wrote between them.
    """
    cog = _cog()
    monkeypatch.setattr(
        RuntimeModelCatalog,
        "slow_candidates",
        property(lambda _self: (SlowModelSettings(name="gemini-answer-tier", effort="high"),)),
    )

    async def failing_create(**kwargs: object) -> object:
        """Fails the answer turn the way a provider outage does."""
        del kwargs
        raise RuntimeError("This model is currently experiencing high demand")

    monkeypatch.setattr(_recorded(cog).responses, "create", failing_create)
    failures = capture_logs(monkeypatch=monkeypatch, level="error")

    # The route fake answers QA, so the answer is the turn's only `responses.create`.
    message = FakeMessage(content="<@999> 幫我總結", author=FakeAuthor(user_id=1))
    await cog.on_message(message=as_message(fake=message))

    # The answer tier, not the triage tier the route ran on a moment earlier.
    assert [fields.get("model") for text, fields in failures if text == "gen_reply failed"] == [
        "gemini-answer-tier"
    ]
    assert dispatched_model.get() is None
    assert current_answer_streamer.get() is None


@pytest.mark.usefixtures("no_memory_review")
async def test_run_turn_clears_contextvars_after_success() -> None:
    """Normal turns clear `dispatched_model` and `current_answer_streamer` before returning."""
    cog = _cog()
    message = FakeMessage(content="<@999> 你好", author=FakeAuthor(user_id=1))
    await cog.on_message(message=as_message(fake=message))

    assert dispatched_model.get() is None
    assert current_answer_streamer.get() is None


def test_the_cog_builds_no_toolkit_until_a_reply_needs_one(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An unconfigured deployment never constructs a Gemini client it can never use."""
    monkeypatch.setenv(name="OPENAI_BASE_URL", value="https://example.test/v1")
    monkeypatch.setenv(name="OPENAI_API_KEY", value="test-key")
    cog = ReplyGeneratorCogs(bot=stub_bot())
    assert "toolkit" not in cog.__dict__


async def test_on_ready_resume_runs_once(monkeypatch: pytest.MonkeyPatch) -> None:
    """on_ready guards the resume and price-table loop so reconnects start each only once."""
    cog = _cog(bot_user_id=999)
    calls = 0

    async def fake_resume_after_restart(**_kwargs: object) -> None:
        nonlocal calls
        calls += 1

    monkeypatch.setattr(gen_reply_cog, "resume_after_restart", fake_resume_after_restart)
    starts = 0
    real_start = cog.price_table_task.start

    def recording_start() -> asyncio.Task[None]:
        nonlocal starts
        starts += 1
        return real_start()

    monkeypatch.setattr(cog.price_table_task, "start", recording_start)
    try:
        await cog.on_ready()
        await cog.on_ready()
        while cog._tasks:
            await asyncio.gather(*list(cog._tasks))
        assert calls == 1
        assert starts == 1
        assert cog.price_table_task.is_running()
    finally:
        task = cog.price_table_task.get_task()
        cog.cog_unload()
        if task is not None:
            with contextlib.suppress(asyncio.CancelledError):
                await task
    assert not cog.price_table_task.is_running()


async def test_price_table_task_logs_error_type_on_failure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Broad catch in `price_table_task` attaches both `error_type` and `_exc_info`."""
    errors = capture_logs(monkeypatch=monkeypatch, level="error")

    def boom() -> None:
        raise ValueError("price refresh blew up")

    monkeypatch.setattr(target=gen_reply_cog, name="refresh_model_info", value=boom)

    await ReplyGeneratorCogs.price_table_task.coro(_cog(bot_user_id=999))

    assert len(errors) == 1
    _, fields = errors[0]
    assert fields["error_type"] == "ValueError"
    assert isinstance(fields["_exc_info"], ValueError)


def _ask_cog(
    interaction: Any,  # noqa: ANN401 -- see `_interaction`
    monkeypatch: pytest.MonkeyPatch,
    run: Callable[[ReplyPipeline], Awaitable[None]],
) -> ReplyGeneratorCogs:
    """A cog whose `/ask` gets as far as handing the pipeline the turn, and no further."""
    cog = ReplyGeneratorCogs(
        bot=stub_bot(user=FakeUser(user_id=BOT_USER_ID, name="pocat", bot=True))
    )
    cog.__dict__["toolkit"] = _toolkit(interaction=interaction)
    monkeypatch.setattr(ReplyPipeline, "run", run)
    return cog


async def test_ask_defers_before_anything_slower_than_three_seconds(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The token dies after three seconds, and every phase of a turn is slower than that."""
    ran: list[tuple[TurnSurface, str, bool]] = []

    async def _run(pipeline: ReplyPipeline) -> None:
        """Records the turn the command would have run and whether the defer had already landed."""
        ran.append((pipeline.surface, pipeline.user_prompt, interaction.deferred))

    interaction = _interaction()
    cog = _ask_cog(interaction=interaction, monkeypatch=monkeypatch, run=_run)

    await cog.ask(interaction, question="在幹嘛", attachment=None)

    surface, user_prompt, deferred_first = ran[0]
    assert deferred_first is True
    assert user_prompt == "在幹嘛"
    assert surface.interaction is interaction
    assert surface.guild_id == GUILD_ID
    assert surface.message.id == ASK_SNOWFLAKE


async def test_an_ask_turn_never_reacts_to_its_synthesized_message(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Nobody posted that message, so every status reaction would be a REST call that 404s."""
    enabled: list[bool] = []

    async def _run(pipeline: ReplyPipeline) -> None:
        """Records whether the turn's status chain would react."""
        enabled.append(pipeline.reactions.enabled)

    interaction = _interaction()
    cog = _ask_cog(interaction=interaction, monkeypatch=monkeypatch, run=_run)

    await cog.ask(interaction, question="在幹嘛", attachment=None)

    assert enabled == [False]


async def test_ask_answers_a_blank_question_without_running_a_turn(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A whitespace-only option would otherwise route on nothing at all."""

    async def _never(pipeline: ReplyPipeline) -> None:
        """Fails if a blank question ever reaches the pipeline."""
        del pipeline
        raise AssertionError("a blank question must not run a turn")

    interaction = _interaction()
    cog = _ask_cog(interaction=interaction, monkeypatch=monkeypatch, run=_never)

    await cog.ask(interaction, question="   ", attachment=None)

    (edit,) = interaction.edits
    assert "embed" not in edit


async def test_ask_answers_an_attachment_sent_without_a_question(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A file on its own is something to answer, not an empty prompt.

    The attachment reaches the turn only through the synthesized message, so that message is
    what the empty-prompt check has to read.
    """
    ran: list[tuple[TurnSurface, str]] = []

    async def _run(pipeline: ReplyPipeline) -> None:
        """Records the turn the command would have run."""
        ran.append((pipeline.surface, pipeline.user_prompt))

    interaction = _interaction()
    cog = _ask_cog(interaction=interaction, monkeypatch=monkeypatch, run=_run)
    interaction.data = {"resolved": {"attachments": {"9": _CAT_PNG}}}

    await cog.ask(
        interaction,
        question="   ",
        attachment=Attachment(data=cast("AttachmentPayload", _CAT_PNG), state=interaction._state),
    )

    assert interaction.edits == []
    ((surface, user_prompt),) = ran
    assert user_prompt == ""
    assert [attachment.filename for attachment in surface.message.attachments] == ["cat.png"]


async def test_ask_without_a_proxy_key_answers_its_deferred_response() -> None:
    """Otherwise the asker is left on Discord's "thinking" state with nothing ever landing."""
    cog = ReplyGeneratorCogs(
        bot=stub_bot(user=FakeUser(user_id=BOT_USER_ID, name="pocat", bot=True))
    )
    cog.config = LLMConfig.model_construct()
    interaction = _interaction()

    await cog.ask(interaction, question="在幹嘛", attachment=None)

    (edit,) = interaction.edits
    assert edit["embed"].footer.text == "OpenAIError"


async def test_on_message_blocks_banned_user_with_anti_flood_and_zero_llm_calls(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Banned gateway messages get one public notice per 5 min per channel, then stay silent."""
    cog = ReplyGeneratorCogs(
        bot=as_bot(
            fake=SimpleNamespace(
                user=SimpleNamespace(id=999, name="bot"), get_cog=lambda _name: None
            )
        )
    )
    cog.config = LLMConfig.model_construct(banned_user_notice="banned line 1\nbanned line 2")
    await record_user_restriction(
        target_user_id=777, kind="ban", source="operator", reason="洗頻", expires_at=None
    )
    now = 1000.0
    monkeypatch.setattr("discordbot.utils.ai_ban.monotonic", lambda: now)
    infos = capture_logs(monkeypatch=monkeypatch, level="info")

    # Unmentioned guild messages from a banned user are still ignored completely.
    unmentioned = FakeMessage(content="just chatting", author=FakeAuthor(user_id=777))
    await cog.on_message(message=as_message(fake=unmentioned))
    assert unmentioned.replies == []
    assert infos == []

    # First mention replies publicly with notice, adds no reactions, and never builds toolkit.
    first = FakeMessage(content="<@999> hi", author=FakeAuthor(user_id=777))
    await cog.on_message(message=as_message(fake=first))
    assert [reply.content for reply in first.replies] == ["banned line 1\nbanned line 2"]
    assert first.added_reactions == []
    assert "toolkit" not in cog.__dict__
    assert any(
        msg == "gen_reply blocked banned user" and fields.get("notice_sent") is True
        for msg, fields in infos
    )

    # Second mention in the same channel within 5 minutes is silently suppressed.
    now = 1100.0
    second = FakeMessage(content="<@999> spam", author=FakeAuthor(user_id=777))
    await cog.on_message(message=as_message(fake=second))
    assert second.replies == []
    assert second.added_reactions == []
    assert any(
        msg == "gen_reply blocked banned user" and fields.get("notice_sent") is False
        for msg, fields in infos
    )

    # A different channel still receives its own public notice.
    other_channel = FakeMessage(content="<@999> other", author=FakeAuthor(user_id=777))
    other_channel.channel.id = 888
    await cog.on_message(message=as_message(fake=other_channel))
    assert [reply.content for reply in other_channel.replies] == ["banned line 1\nbanned line 2"]

    # After 300 seconds, the original channel receives the public notice again.
    now = 1300.0
    later = FakeMessage(content="<@999> again", author=FakeAuthor(user_id=777))
    await cog.on_message(message=as_message(fake=later))
    assert [reply.content for reply in later.replies] == ["banned line 1\nbanned line 2"]
    assert "toolkit" not in cog.__dict__

    async with open_reply_session() as session:
        denials = list(
            (await session.execute(select(AccessDenialRow).order_by(AccessDenialRow.id))).scalars()
        )
    assert [(row.surface, row.restriction, row.notice_sent, row.content) for row in denials] == [
        ("gateway", "ban", "public", "<@999> hi"),
        ("gateway", "ban", "suppressed", "<@999> spam"),
        ("gateway", "ban", "public", "<@999> other"),
        ("gateway", "ban", "public", "<@999> again"),
    ]
    assert [row.source_message_id for row in denials] == [
        first.id,
        second.id,
        other_channel.id,
        later.id,
    ]


@pytest.mark.parametrize(
    ("error", "expected_level", "expect_exc_info"),
    [
        (make_forbidden(message="missing access"), "warn", False),
        (make_not_found(message="deleted"), "info", False),
        (make_invalid_form_body(), "info", False),
    ],
    ids=["forbidden-403", "not-found", "reply-target-gone-50035"],
)
async def test_on_message_ban_notice_handles_discord_errors_without_crashing(
    monkeypatch: pytest.MonkeyPatch,
    error: Exception,
    expected_level: Literal["debug", "info", "warn", "error"],
    expect_exc_info: bool,
) -> None:
    """Ban notice reply errors (403, NotFound, 50035) log cleanly without escaping."""
    cog = _cog()
    cog.config = LLMConfig.model_construct(banned_user_notice="blocked")
    await record_user_restriction(
        target_user_id=777, kind="ban", source="operator", reason="洗頻", expires_at=None
    )
    records = capture_logs(monkeypatch=monkeypatch, level=expected_level)

    message = FakeMessage(content="<@999> hi", author=FakeAuthor(user_id=777))
    message.reply_error = error
    await cog.on_message(message=as_message(fake=message))

    assert message.replies == []
    assert message.channel.sent == []
    matching = [fields for msg, fields in records if "ban notice" in msg]
    assert len(matching) == 1
    assert matching[0]["user_id"] == 777
    assert matching[0]["message_id"] == message.id
    assert ("_exc_info" in matching[0]) is expect_exc_info

    async with open_reply_session() as session:
        denials = list((await session.execute(select(AccessDenialRow))).scalars())
    assert len(denials) == 1
    assert denials[0].surface == "gateway"
    assert denials[0].restriction == "ban"
    assert denials[0].notice_sent == "suppressed"
    assert denials[0].content == "<@999> hi"


async def test_ask_blocks_banned_user_before_defer_with_public_then_ephemeral_anti_flood(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`/ask` rejects banned users before `defer()`: public first, ephemeral inside 5-min window."""

    async def _never(pipeline: ReplyPipeline) -> None:
        del pipeline
        raise AssertionError("banned /ask invocation must never reach ReplyPipeline")

    now = 2000.0
    monkeypatch.setattr("discordbot.utils.ai_ban.monotonic", lambda: now)

    first = _interaction()
    cog = _ask_cog(interaction=first, monkeypatch=monkeypatch, run=_never)
    cog.config = LLMConfig.model_construct(banned_user_notice="blocked notice")
    await record_user_restriction(
        target_user_id=first.user.id, kind="ban", source="operator", reason="洗頻", expires_at=None
    )

    await cog.ask(first, question="hi", attachment=None)
    assert first.deferred is False
    assert first.edits == []
    assert len(first.sent) == 1
    assert first.sent[0]["content"] == "blocked notice"
    assert first.sent[0]["ephemeral"] is False

    # Second `/ask` in the same channel within 5 minutes answers ephemerally.
    now = 2060.0
    second = _interaction()
    await cog.ask(second, question="spam", attachment=None)
    assert second.deferred is False
    assert len(second.sent) == 1
    assert second.sent[0]["content"] == "blocked notice"
    assert second.sent[0]["ephemeral"] is True

    # After 300 seconds, `/ask` answers publicly again.
    now = 2300.0
    third = _interaction()
    await cog.ask(third, question="later", attachment=None)
    assert third.deferred is False
    assert third.sent[0]["ephemeral"] is False

    # A gateway mention in the same channel right after `/ask`'s public notice is suppressed.
    now = 2310.0
    follow_up_msg = FakeMessage(
        content="<@999> follow-up", author=FakeAuthor(user_id=first.user.id)
    )
    follow_up_msg.channel.id = first.channel_id
    await cog.on_message(message=as_message(fake=follow_up_msg))
    assert follow_up_msg.replies == []

    async with open_reply_session() as session:
        denials = list(
            (await session.execute(select(AccessDenialRow).order_by(AccessDenialRow.id))).scalars()
        )
    assert [(row.surface, row.notice_sent, row.content) for row in denials] == [
        ("ask", "public", "hi"),
        ("ask", "ephemeral", "spam"),
        ("ask", "public", "later"),
        ("gateway", "suppressed", "<@999> follow-up"),
    ]
    assert [row.source_message_id for row in denials] == [
        first.id,
        second.id,
        third.id,
        follow_up_msg.id,
    ]


async def test_gateway_and_ask_block_cooled_down_user_with_shared_anti_flood_and_zero_llm_calls(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Active cooldown blocks gateway `on_message` and `/ask` before LLM calls, sharing 5-min anti-flood."""

    async def _never(pipeline: ReplyPipeline) -> None:
        del pipeline
        raise AssertionError("cooled-down invocation must never reach ReplyPipeline")

    now_mono = 6000.0
    monkeypatch.setattr("discordbot.utils.ai_ban.monotonic", lambda: now_mono)

    ask_first = _interaction()
    cog = _ask_cog(interaction=ask_first, monkeypatch=monkeypatch, run=_never)
    cog.config = LLMConfig.model_construct(
        cooldown_enabled=True, cooldown_notice="下去冷靜\n-# 還剩 {remaining}"
    )

    now_utc = datetime.now(tz=UTC)
    await record_user_restriction(
        target_user_id=ask_first.user.id,
        kind="cooldown",
        source="ai",
        triggered_by_user_id=ask_first.user.id,
        guild_id=100,
        channel_id=ask_first.channel_id,
        source_message_id=1,
        reply_message_id=2,
        model="gemini-4-neon",
        reason="spam",
        expires_at=now_utc + timedelta(seconds=300),
        created_at=now_utc,
    )

    # First gateway mention gets public cooldown notice with remaining duration and zero mentions.
    msg1 = FakeMessage(content="<@999> ping1", author=FakeAuthor(user_id=ask_first.user.id))
    msg1.channel.id = ask_first.channel_id
    await cog.on_message(message=as_message(fake=msg1))
    assert len(msg1.replies) == 1
    assert "下去冷靜" in (msg1.replies[0].content or "")
    assert "還剩" in (msg1.replies[0].content or "")

    # Second gateway mention inside 5-min window stays silent.
    now_mono = 6020.0
    msg2 = FakeMessage(content="<@999> ping2", author=FakeAuthor(user_id=ask_first.user.id))
    msg2.channel.id = ask_first.channel_id
    await cog.on_message(message=as_message(fake=msg2))
    assert msg2.replies == []

    # `/ask` in same channel inside 5-min window answers ephemerally before `defer()`.
    now_mono = 6040.0
    await cog.ask(ask_first, question="hi", attachment=None)
    assert ask_first.deferred is False
    assert len(ask_first.sent) == 1
    assert "下去冷靜" in ask_first.sent[0]["content"]
    assert ask_first.sent[0]["ephemeral"] is True

    # After 300 seconds, `/ask` answers publicly again.
    now_mono = 6310.0
    ask_second = _interaction()
    await cog.ask(ask_second, question="hi again", attachment=None)
    assert ask_second.deferred is False
    assert ask_second.sent[0]["ephemeral"] is False
    assert "下去冷靜" in ask_second.sent[0]["content"]


async def test_run_turn_records_pre_route_failure_on_gateway_and_ask() -> None:
    """Pre-route errors persist `reply_failure` rows with `route=None` and `model=None`."""
    cog = ReplyGeneratorCogs(
        bot=as_bot(
            fake=SimpleNamespace(
                user=FakeUser(user_id=BOT_USER_ID, name="pocat", bot=True),
                get_cog=lambda name: None,
            )
        )
    )
    cog.config = LLMConfig.model_construct(feedback_enabled=False)

    gateway_msg = FakeMessage(content=f"<@{BOT_USER_ID}> hi", author=FakeAuthor(user_id=10))
    await cog.on_message(message=as_message(fake=gateway_msg))

    ask_interaction = _interaction()
    await cog.ask(ask_interaction, question="hello", attachment=None)

    async with open_reply_session() as session:
        rows = list(
            (await session.execute(select(ReplyFailureRow).order_by(ReplyFailureRow.id))).scalars()
        )
    assert len(rows) == 2
    gw_row, ask_row = rows

    assert gw_row.surface == "gateway"
    assert gw_row.source_message_id == gateway_msg.id
    assert gw_row.route is None
    assert gw_row.model is None
    assert gw_row.effort is None
    assert gw_row.backend is None
    assert gw_row.selected_tools is None
    assert gw_row.error_type == "OpenAIError"
    assert gw_row.had_reasoning is False
    assert gw_row.had_content is False
    assert gw_row.elapsed_seconds >= 0

    assert ask_row.surface == "ask"
    assert ask_row.source_message_id == ASK_SNOWFLAKE
    assert ask_row.route is None
    assert ask_row.model is None
    assert ask_row.error_type == "OpenAIError"
    assert turn_diagnostics.get() is None


@pytest.mark.usefixtures("no_memory_review", "memory_isolated_dir")
async def test_run_turn_records_mid_thinking_and_mid_content_failures_even_with_feedback_off(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Mid-stream errors capture `had_reasoning`, `had_content`, status code, and QA diagnostics."""
    cog = _cog()
    cog.config = LLMConfig.model_construct(
        base_url="http://127.0.0.1/v1",
        api_key="test-key",
        feedback_enabled=False,
        answer_streaming_enabled=True,
    )
    cog.toolkit.config = cog.config
    monkeypatch.setattr(
        RuntimeModelCatalog,
        "slow_candidates",
        property(lambda _self: (SlowModelSettings(name="gemini-answer-tier", effort="high"),)),
    )
    _recorded(cog).responses.output_parsed = RouteClassification(
        decision="QA", effort="medium", select_tools=["web_search"]
    )
    request = httpx2.Request(method="POST", url="http://127.0.0.1/v1/responses")
    created_ev = SimpleNamespace(
        type="response.created", response=SimpleNamespace(model="gemini-answer-tier")
    )
    reasoning_ev = SimpleNamespace(
        type="response.reasoning_summary_text.delta", delta="thinking..."
    )
    content_ev = SimpleNamespace(type="response.output_text.delta", delta="partial answer")

    def _failing_stream(events: tuple[object, ...], exc: Exception) -> Any:  # noqa: ANN401 -- test double
        async def _create(**_kwargs: object) -> Any:  # noqa: ANN401 -- test async generator
            async def _gen() -> Any:  # noqa: ANN401 -- test async generator
                for event in events:
                    yield event
                raise exc

            return _gen()

        return _create

    monkeypatch.setattr(
        _recorded(cog).responses,
        "create",
        _failing_stream(
            events=(created_ev, reasoning_ev),
            exc=APIError(message="upstream overloaded 503", request=request, body={"code": "503"}),
        ),
    )
    msg_thinking = FakeMessage(content="<@999> explain", author=FakeAuthor(user_id=11))
    await cog.on_message(message=as_message(fake=msg_thinking))

    monkeypatch.setattr(
        _recorded(cog).responses,
        "create",
        _failing_stream(
            events=(created_ev, reasoning_ev, content_ev),
            exc=AnswerStreamError(message="rate limited", code="rate_limit_exceeded"),
        ),
    )
    msg_content = FakeMessage(content="<@999> keep going", author=FakeAuthor(user_id=12))
    await cog.on_message(message=as_message(fake=msg_content))

    async with open_reply_session() as session:
        rows = list(
            (await session.execute(select(ReplyFailureRow).order_by(ReplyFailureRow.id))).scalars()
        )
    assert len(rows) == 2
    thinking_row, content_row = rows

    assert (
        thinking_row.source_message_id,
        thinking_row.route,
        thinking_row.model,
        thinking_row.effort,
        thinking_row.backend,
        thinking_row.streaming,
        thinking_row.selected_tools,
        thinking_row.error_type,
        thinking_row.status_code,
        thinking_row.had_reasoning,
        thinking_row.had_content,
    ) == (
        msg_thinking.id,
        "QA",
        "gemini-answer-tier",
        "medium",
        "responses",
        True,
        '["web_search"]',
        "APIError",
        503,
        True,
        False,
    )
    assert "upstream overloaded 503" in thinking_row.error_message

    assert (
        content_row.source_message_id,
        content_row.route,
        content_row.model,
        content_row.error_type,
        content_row.status_code,
        content_row.error_message,
        content_row.had_reasoning,
        content_row.had_content,
    ) == (
        msg_content.id,
        "QA",
        "gemini-answer-tier",
        "AnswerStreamError",
        429,
        "rate limited",
        True,
        True,
    )
    assert (dispatched_model.get(), current_answer_streamer.get(), turn_diagnostics.get()) == (
        None,
        None,
        None,
    )


async def test_failure_telemetry_db_error_does_not_block_user_failure_notice(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A DB failure inside `record_reply_failure` logs a warning and still delivers the error embed."""
    cog = _cog()
    monkeypatch.setattr(RouteClassifier, "classify", _classify_stub(route=RuntimeError("boom")))
    monkeypatch.setattr(ReplyContextBuilder, "build", _build_stub(context=ReplyContext()))

    async def broken_record(**_kwargs: object) -> None:
        raise RuntimeError("database is locked")

    monkeypatch.setattr(gen_reply_cog, "record_reply_failure", broken_record)
    warnings = capture_logs(monkeypatch=monkeypatch, level="warn")

    message = FakeMessage(content="<@999> fail cleanly", author=FakeAuthor(user_id=15))
    await cog.on_message(message=as_message(fake=message))

    assert len(message.replies) == 1
    assert message.replies[0].embed is not None
    assert message.replies[0].embed.footer.text == "RuntimeError"
    assert any(
        msg == "Failed to record reply_failure telemetry"
        and fields.get("error_type") == "RuntimeError"
        for msg, fields in warnings
    )


async def test_run_turn_records_post_route_pre_dispatch_failure_with_model_none(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Failures after triage finishes but before answer/media dispatch record `model=None`."""
    cog = _cog()
    _recorded(cog).responses.output_parsed = RouteClassification(
        decision="QA", effort="medium", select_tools=["web_search"]
    )

    async def failing_build(self: object, **_kwargs: object) -> ReplyContext:
        del self
        raise RuntimeError("history fetch exploded")

    monkeypatch.setattr(ReplyContextBuilder, "build", failing_build)

    message = FakeMessage(content="<@999> recap", author=FakeAuthor(user_id=16))
    await cog.on_message(message=as_message(fake=message))

    async with open_reply_session() as session:
        rows = list((await session.execute(select(ReplyFailureRow))).scalars())
    assert len(rows) == 1
    row = rows[0]
    assert row.source_message_id == message.id
    assert row.route == "QA"
    assert row.effort == "medium"
    assert row.selected_tools == '["web_search"]'
    assert row.backend is None
    assert row.model is None
    assert row.error_type == "RuntimeError"
    assert row.error_message == "history fetch exploded"
    assert row.had_reasoning is False
    assert row.had_content is False
