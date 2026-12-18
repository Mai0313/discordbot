"""Tests for the deep-research cog: launches, refusals, the resume sweep and every run exit."""

from types import SimpleNamespace
from typing import TYPE_CHECKING, NoReturn, cast
import asyncio
import sqlite3
from datetime import UTC, datetime, timedelta
from unittest.mock import AsyncMock, MagicMock

import httpx2
import pytest
from nextcord import Thread, Permissions, MessageFlags, AllowedMentions, PartialMessageable
from sqlalchemy import select
from sqlalchemy.exc import OperationalError

from discordbot.typings.llm import LLMConfig
from discordbot.utils.ai_ban import AccessDenialRow, record_user_restriction
from discordbot.cogs.research import cog as research_cog
from discordbot.cogs.research import database as rdb
from discordbot.typings.colors import DISCORD_RED, NEUTRAL_BLUE, DISCORD_GREEN
from discordbot.typings.config import CooldownConfig
from discordbot.utils.timezone import database_now
from discordbot.utils.model_pricing import ModelPriceEntry
from discordbot.utils.sqlite_config import open_reply_session
from discordbot.utils.llm_transcript import render_usage_footer
from discordbot.cogs.research.streaming import (
    RESEARCHING_PREFIX,
    V2_RESEARCHING_HEADING,
    build_progress_container,
)

from tests.helpers.casting import (
    as_bot,
    as_client,
    as_message,
    as_interaction,
    make_forbidden,
    make_not_found,
    make_server_error,
    make_invalid_form_body,
)
from tests.helpers.research import (
    _OWNER_ID,
    _THREAD_ID,
    _v2_text,
    _RunThread,
    _FakeStream,
    _fake_client,
    _v2_container,
    _FakeV2Message,
    _created_event,
    _completed_event,
    _terminal_interaction,
)
from tests.helpers.gen_reply import FakeGeminiClient
from tests.helpers.discord_mocks import (
    FakeUser,
    FakeInteraction,
    FakeDiscordMessage,
    stub_bot,
    text_channel_granting,
)
from tests.helpers.logfire_capture import capture_logs, capture_levels

if TYPE_CHECKING:
    from discordbot.utils.media_delivery import MediaDeliveryPlanner

# ----- research module helpers --------------------------------------------------------------


def test_fallback_thread_name_uses_first_line() -> None:
    name = research_cog._fallback_thread_name(brief="研究 TPU 的歷史與競爭格局\n更多細節")
    assert name.startswith("研究 TPU")
    assert "\n" not in name
    assert research_cog._fallback_thread_name(brief="   ")


def test_terminal_phase_mapping() -> None:
    assert research_cog._terminal_phase(status="completed") == "done"
    assert research_cog._terminal_phase(status="cancelled") == "cancelled"
    assert research_cog._terminal_phase(status="budget_exceeded") == "failed"


def test_failure_text_distinguishes_budget() -> None:
    texts = [
        research_cog._failure_text(status=status)
        for status in ("budget_exceeded", "cancelled", "failed")
    ]
    assert all(texts)
    assert len(set(texts)) == 3


async def test_interactions_client_pins_v1beta_api_version(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Preview research agents run against `v1beta` rather than `google-genai`'s `v1` default."""
    paths: list[str] = []

    async def fake_send(
        _self: httpx2.AsyncClient, request: httpx2.Request, **_kwargs: object
    ) -> httpx2.Response:
        paths.append(request.url.path)
        return httpx2.Response(
            status_code=200, request=request, json={"id": "int_1", "status": "completed"}
        )

    monkeypatch.setattr(target=httpx2.AsyncClient, name="send", value=fake_send)
    cog = _research_cog()
    await cog.interactions_client.aio.interactions.get(id="int_1")
    assert paths == ["/v1beta/interactions/int_1"]


# ----- restart resume sweep -----------------------------------------------------------------


def _research_cog(gemini_api_key: str = "AIza-key") -> research_cog.ResearchCogs:
    """A cog on a bot with no gateway, whose config no deployment's `.env` reaches."""
    cog = research_cog.ResearchCogs(bot=stub_bot())
    cog.config = LLMConfig.model_construct(gemini_api_key=gemini_api_key)
    return cog


async def _seed_researching(
    thread_id: int,
    owner_id: int,
    stored_id: bool = True,
    agent: str = "antigravity-preview-09-2026",
) -> None:
    """Seeds one in-flight row, as a launch that never reached a terminal phase left it.

    `stored_id=False` is a launch that restarted before its interaction id was persisted.
    """
    await rdb.insert_session(
        thread_id=thread_id,
        owner_id=owner_id,
        channel_id=1,
        guild_id=1,
        source_message_id=1,
        agent=agent,
        brief="b",
    )
    if stored_id:
        await rdb.set_interaction(thread_id=thread_id, interaction_id=f"int_{thread_id}")


async def test_resume_sweep_stays_off_without_a_gemini_key(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def _boom(**_kwargs: object) -> None:
        raise AssertionError("a keyless deployment must not reach the provider")

    monkeypatch.setattr(research_cog, "resume_research_stream", _boom)
    # The gate is `gemini_key_configured`, so a keyless deployment leaves in-flight rows intact
    # rather than failing inside `genai.Client`.
    await _seed_researching(thread_id=35, owner_id=350)
    cog = _research_cog(gemini_api_key="   ")

    await cog._resume_all()

    assert not cog._tasks
    assert cog._active_threads == set()
    assert [
        session.thread_id for session in await rdb.list_resumable(created_before=database_now())
    ] == [35]


async def test_resume_sweep_resumes_when_gemini_key_is_configured(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    await _seed_researching(thread_id=40, owner_id=400)
    cog = _research_cog()
    resumed: list[int] = []

    async def _fake_resume_one(session: rdb.PersistentResearchSession) -> None:
        resumed.append(session.thread_id)

    monkeypatch.setattr(cog, "_resume_one", _fake_resume_one)

    await cog._resume_all()
    await asyncio.gather(*cog._tasks)

    assert resumed == [40]
    assert cog._active_threads == {40}
    # The sweep leaves the phase alone: the resumed run decides its own terminal phase.
    assert [
        session.thread_id for session in await rdb.list_resumable(created_before=database_now())
    ] == [40]


async def test_resume_sweep_leaves_the_runs_this_process_started(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A launch runs before `on_ready` does, and the research it started is still running.

    Its row is `researching` exactly like one an earlier process left, so only the cog's own
    start tells them apart; resuming it would run the report twice, or abandon a live run.
    """
    await _seed_researching(thread_id=50, owner_id=500)
    cog = _research_cog()
    await _seed_researching(thread_id=51, owner_id=510, stored_id=False)
    resumed: list[int] = []

    async def _fake_resume_one(session: rdb.PersistentResearchSession) -> None:
        resumed.append(session.thread_id)

    monkeypatch.setattr(cog, "_resume_one", _fake_resume_one)

    await cog._resume_all()
    await asyncio.gather(*cog._tasks)

    assert resumed == [50]
    assert cog._active_threads == {50}
    assert await rdb.active_thread_for_owner(owner_id=510) == 51


# ----- permission refusals ------------------------------------------------------------------


class _ResearchInteraction(FakeInteraction):
    """A `/deep_research` invocation from a guild text channel whose posts the test decides."""

    def __init__(self, channel: MagicMock) -> None:
        """Initializes the shared fake plus the channel the command was run in."""
        super().__init__()
        self.channel = channel


class _Anchor(FakeDiscordMessage):
    """A message the research thread hangs off, refusing it with `error` or opening `thread`."""

    def __init__(
        self, channel: MagicMock, error: Exception | None = None, thread: object = None
    ) -> None:
        """Initializes the identity `_start_for` reads on top of the shared message fake."""
        super().__init__()
        self.id = 10
        self.guild = SimpleNamespace(id=1)
        self.channel = channel
        self.author = FakeUser(user_id=300)
        self.error = error
        self.thread = thread

    async def create_thread(self, **_kwargs: object) -> object:
        """Opens `thread`, or fails the way Discord fails the thread."""
        if self.error is not None:
            raise self.error
        return self.thread


def _launching_cog(monkeypatch: pytest.MonkeyPatch) -> research_cog.ResearchCogs:
    """A cog that gets as far as `create_thread` without a title model behind it."""
    cog = _research_cog()

    async def _title(brief: str) -> str:
        del brief
        return "research"

    monkeypatch.setattr(target=cog, name="_generate_thread_name", value=_title)
    return cog


async def test_deep_research_refuses_without_a_gemini_key() -> None:
    """A keyless deployment refuses `/deep_research` ephemerally without touching the channel."""
    interaction = _ResearchInteraction(channel=text_channel_granting())

    await _research_cog(gemini_api_key="").deep_research(
        as_interaction(fake=interaction), topic="topic"
    )

    assert interaction.response.sent == [{"content": "深度研究目前停用中", "ephemeral": True}]


async def test_deep_research_answers_when_the_bot_cannot_post_in_the_channel(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A slash command reaches a channel the bot may not post in, so the answer rides the token."""
    channel = text_channel_granting()
    channel.send = AsyncMock(side_effect=make_forbidden(message="Missing Access"))
    interaction = _ResearchInteraction(channel=channel)
    warns = capture_logs(monkeypatch=monkeypatch, level="warn")

    await _launching_cog(monkeypatch=monkeypatch).deep_research(
        as_interaction(fake=interaction), topic="topic"
    )

    assert interaction.response.deferred is True
    assert [edit.get("content") for edit in interaction.edits] == [
        research_cog._launch_reply(outcome="forbidden", thread_id=None)
    ]
    assert [fields for _, fields in warns] == [
        {"channel_id": 20, "owner_id": 1, "code": 0, "error_type": "Forbidden"}
    ], "a permission the bot cannot earn needs the ids, code, error_type, and no traceback"


@pytest.mark.parametrize(
    ("error", "error_type"),
    [(make_server_error(), "HTTPException"), (OSError("connection reset"), "OSError")],
    ids=["server_error", "transport"],
)
async def test_deep_research_answers_when_its_anchor_fails_for_another_reason(
    monkeypatch: pytest.MonkeyPatch, error: Exception, error_type: str
) -> None:
    """Only a refusal drops the traceback; any other failure still answers on the token."""
    channel = text_channel_granting()
    channel.send = AsyncMock(side_effect=error)
    interaction = _ResearchInteraction(channel=channel)
    errors = capture_logs(monkeypatch=monkeypatch, level="error")

    await _launching_cog(monkeypatch=monkeypatch).deep_research(
        as_interaction(fake=interaction), topic="topic"
    )

    assert [edit.get("content") for edit in interaction.edits] == [
        research_cog._launch_reply(outcome="error", thread_id=None)
    ]
    expected: dict[str, object] = {
        "channel_id": 20,
        "owner_id": 1,
        "error_type": error_type,
        "_exc_info": error,
    }
    if error_type == "HTTPException":
        expected["code"] = 0
    assert [fields for _, fields in errors] == [expected]


async def test_deep_research_withdraws_its_anchor_when_the_thread_is_refused(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The anchor posted but the thread did not, so the requester is told why, not to retry."""
    channel = text_channel_granting()
    anchor = _Anchor(error=make_forbidden(message="Missing Permissions"), channel=channel)
    channel.send = AsyncMock(return_value=anchor)
    interaction = _ResearchInteraction(channel=channel)
    warns = capture_logs(monkeypatch=monkeypatch, level="warn")

    await _launching_cog(monkeypatch=monkeypatch).deep_research(
        as_interaction(fake=interaction), topic="topic"
    )

    assert anchor.deleted is True
    assert [edit.get("content") for edit in interaction.edits] == [
        research_cog._launch_reply(outcome="forbidden", thread_id=None)
    ]
    assert [fields for _, fields in warns] == [
        {"message_id": 10, "owner_id": 1, "channel_id": 20, "code": 0, "error_type": "Forbidden"}
    ]


async def test_a_marker_launch_says_so_when_the_thread_is_refused(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The `<deep-research>` entry shares `_start_for`, so it answers the refusal the same way."""
    anchor = _Anchor(
        error=make_forbidden(message="Missing Permissions"), channel=text_channel_granting()
    )
    warns = capture_logs(monkeypatch=monkeypatch, level="warn")

    await _launching_cog(monkeypatch=monkeypatch).launch(
        message=as_message(fake=anchor), brief="b"
    )

    assert [reply.get("content") for reply in anchor.replies] == [
        research_cog._launch_reply(outcome="forbidden", thread_id=None)
    ]
    assert [fields for _, fields in warns] == [
        {"message_id": 10, "owner_id": 300, "channel_id": 20, "code": 0, "error_type": "Forbidden"}
    ]


async def test_both_entry_points_name_the_owners_running_research_alike(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A second launch points at the running thread in one wording, however it was asked for."""
    await _seed_researching(thread_id=_THREAD_ID, owner_id=_OWNER_ID)
    channel = text_channel_granting()
    request = _Anchor(channel=channel)
    slash_anchor = _Anchor(channel=channel)
    channel.send = AsyncMock(return_value=slash_anchor)
    interaction = _ResearchInteraction(channel=channel)
    interaction.user = FakeUser(user_id=_OWNER_ID)
    cog = _launching_cog(monkeypatch=monkeypatch)

    await cog.launch(message=as_message(fake=request), brief="b")
    await cog.deep_research(as_interaction(fake=interaction), topic="topic")

    running = research_cog._launch_reply(outcome="exists", thread_id=_THREAD_ID)
    assert [reply.get("content") for reply in request.replies] == [running]
    assert [edit.get("content") for edit in interaction.edits] == [running]
    # Pre-check rejects before posting a public anchor so the user never gets a ghost ping.
    channel.send.assert_not_called()
    assert slash_anchor.deleted is False


async def test_a_thread_failure_that_is_not_a_refusal_keeps_its_traceback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The carve-out is for `Forbidden` alone; a 5xx is still something to look at."""
    anchor = _Anchor(error=make_server_error(), channel=text_channel_granting())
    errors = capture_logs(monkeypatch=monkeypatch, level="error")

    await _launching_cog(monkeypatch=monkeypatch).launch(
        message=as_message(fake=anchor), brief="b"
    )

    assert [reply.get("content") for reply in anchor.replies] == [
        research_cog._launch_reply(outcome="error", thread_id=None)
    ]
    assert len(errors) == 1
    assert errors[0][1].get("_exc_info") is not None, (
        "a transport failure still needs its traceback"
    )


@pytest.mark.parametrize(
    ("failure", "level", "traceback"),
    [
        (make_forbidden(message="Missing Permissions"), "warn", False),
        (make_not_found(message="Unknown Message"), "info", False),
        (make_invalid_form_body(), "info", False),
        (make_server_error(), "warn", True),
    ],
    ids=["refused", "message_gone", "reply_target_gone", "broke"],
)
async def test_a_launch_that_cannot_say_why_it_stopped_logs_it(
    monkeypatch: pytest.MonkeyPatch, failure: Exception, level: str, traceback: bool
) -> None:
    """The launch has already ended, so its notice failing is logged here and raises nothing."""
    anchor = _Anchor(error=make_server_error(), channel=text_channel_granting())

    async def refuse(**kwargs: object) -> NoReturn:
        """Fails the reply the way Discord does."""
        del kwargs
        raise failure

    anchor.reply = refuse
    records = capture_levels(monkeypatch=monkeypatch, levels=("info", "warn"))

    await _launching_cog(monkeypatch=monkeypatch).launch(
        message=as_message(fake=anchor), brief="b"
    )

    assert [
        (name, fields["message_id"], fields["channel_id"], "_exc_info" in fields)
        for name, _, fields in records
    ] == [(level, 10, 20, traceback)]


@pytest.mark.parametrize(
    ("failure", "level"),
    [(make_not_found(message="Unknown Channel"), "info"), (make_forbidden(), "warn")],
    ids=["deleted", "shut_out"],
)
async def test_a_thread_the_bot_lost_access_to_is_not_reported_as_deleted(
    monkeypatch: pytest.MonkeyPatch, failure: Exception, level: str
) -> None:
    """Both end the resume the same way, but only a deletion is the owner's doing."""
    cog = _research_cog()
    cog.bot = as_bot(
        fake=SimpleNamespace(
            get_channel=lambda channel_id: None, fetch_channel=AsyncMock(side_effect=failure)
        )
    )
    records = capture_levels(monkeypatch=monkeypatch, levels=("info", "warn"))

    assert await cog._fetch_thread(thread_id=5) is None
    assert [(name, fields) for name, _, fields in records] == [
        (level, {"thread_id": 5, "code": 0, "error_type": type(failure).__name__})
    ]


async def test_deep_research_refuses_up_front_where_it_cannot_open_a_thread(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The channel already says so, so nothing is posted, pinged or titled before the refusal."""
    channel = text_channel_granting(
        permissions=Permissions(
            view_channel=True, send_messages=True, send_messages_in_threads=True, attach_files=True
        )
    )
    channel.send = AsyncMock()
    interaction = _ResearchInteraction(channel=channel)

    await _launching_cog(monkeypatch=monkeypatch).deep_research(
        as_interaction(fake=interaction), topic="topic"
    )

    assert interaction.response.deferred is False
    assert interaction.response.sent == [
        {
            "content": research_cog._launch_reply(outcome="forbidden", thread_id=None),
            "ephemeral": True,
        }
    ]
    channel.send.assert_not_called()
    channel.permissions_for.assert_called_once_with(channel.guild.me)


async def test_a_marker_launch_refuses_up_front_where_it_lacks_channel_permissions(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`_start_for` shares the channel check, refusing before titling or opening a thread."""
    channel = text_channel_granting(
        permissions=Permissions(
            view_channel=True, send_messages=True, create_public_threads=True, attach_files=True
        )
    )
    anchor = _Anchor(channel=channel)
    anchor.create_thread = AsyncMock()
    cog = _launching_cog(monkeypatch=monkeypatch)
    titled = AsyncMock(return_value="research")
    monkeypatch.setattr(target=cog, name="_generate_thread_name", value=titled)

    await cog.launch(message=as_message(fake=anchor), brief="b")

    assert [reply.get("content") for reply in anchor.replies] == [
        research_cog._launch_reply(outcome="forbidden", thread_id=None)
    ]
    titled.assert_not_awaited()
    anchor.create_thread.assert_not_awaited()


@pytest.mark.parametrize(
    ("channel_type", "bot_in_guild", "guild_id", "is_unjoined_server"),
    [
        (PartialMessageable, False, 100, True),
        (PartialMessageable, False, None, False),
        (Thread, True, 100, False),
    ],
    ids=["server_without_the_bot", "dm", "thread"],
)
async def test_deep_research_names_why_it_cannot_open_here(
    monkeypatch: pytest.MonkeyPatch,
    channel_type: type,
    bot_in_guild: bool,
    guild_id: int | None,
    is_unjoined_server: bool,
) -> None:
    """A server the bot was never added to is distinguished from a DM or a thread refusal."""
    channel = MagicMock(spec=channel_type)
    channel.send = AsyncMock()
    interaction = _ResearchInteraction(channel=channel)
    if not bot_in_guild:
        interaction.guild = None
    interaction.guild_id = guild_id

    await _launching_cog(monkeypatch=monkeypatch).deep_research(
        as_interaction(fake=interaction), topic="topic"
    )

    (sent,) = interaction.response.sent
    assert sent["ephemeral"] is True
    unsupported = research_cog._launch_reply(outcome="unsupported", thread_id=None)
    if is_unjoined_server:
        assert sent["content"]
        assert sent["content"] != unsupported
    else:
        assert sent["content"] == unsupported
    channel.send.assert_not_called()


async def test_a_refused_thread_write_is_reported_without_a_traceback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A permission that changed mid-run is expected, so it is a warn carrying only the id."""
    warns = capture_logs(monkeypatch=monkeypatch, level="warn")
    thread = _RunThread(error=make_forbidden(message="Missing Permissions"), status_posts=False)

    sent = await _research_cog()._safe_send_v2(
        thread=cast("Thread", thread),
        container=build_progress_container(label=research_cog.RESEARCH_LABEL),
    )

    assert sent is None
    assert [fields for _, fields in warns] == [
        {"thread_id": _THREAD_ID, "code": 0, "error_type": "Forbidden"}
    ]


# ----- run exits ----------------------------------------------------------------------------


class _ThreadBot:
    """The bot surface a run reads: its own user, and the thread lookup a resume starts from."""

    user = FakeUser(user_id=900, name="bot", bot=True)

    def __init__(self, thread: _RunThread | None) -> None:
        """Initializes the one thread the cache holds; None is a thread deleted meanwhile."""
        self.thread = thread

    def get_channel(self, channel_id: int) -> MagicMock | None:
        """Answers the cache with the thread dressed as the nextcord `Thread` a resume wants."""
        if self.thread is None or channel_id != self.thread.id:
            return None
        channel = MagicMock(spec=Thread)
        channel.id = self.thread.id
        channel.name = self.thread.name
        channel.guild = self.thread.guild
        channel.send = self.thread.send
        channel.history = self.thread.history
        return channel

    async def fetch_channel(self, channel_id: int) -> None:
        """Answers the REST lookup the way Discord does for a deleted thread."""
        del channel_id
        raise make_not_found(message="Unknown Channel")


def _settling_client(status: str) -> FakeGeminiClient:
    """A Gemini client whose research streams to its end and settles with `status`."""
    return _fake_client(
        streams=[_FakeStream([_created_event(), _completed_event()])],
        terminal=_terminal_interaction(status=status, input_tokens=1234, output_tokens=567),
    )


def _failing_client(error: Exception) -> FakeGeminiClient:
    """A Gemini client whose research create fails outright."""

    async def create(**_kwargs: object) -> None:
        raise error

    return FakeGeminiClient(interactions=SimpleNamespace(create=create))


def _running_cog(
    monkeypatch: pytest.MonkeyPatch, client: object, thread: _RunThread | None = None
) -> research_cog.ResearchCogs:
    """A cog that runs research on `client` end to end and delivers with hosting off.

    `thread` is what a resume finds by id. The price table lists no agent, as production's does
    not, so the usage footer is what a report really ends with rather than whatever price
    table the worker holds.
    """
    cog = _launching_cog(monkeypatch=monkeypatch)
    cog.bot = as_bot(fake=_ThreadBot(thread=thread))
    cog.interactions_client = as_client(fake=client)
    monkeypatch.setattr("discordbot.utils.model_pricing.load_model_info", lambda: {})
    return cog


async def _launch_run(cog: research_cog.ResearchCogs, thread: _RunThread) -> None:
    """Launches a research from a marker and waits out the run it spawned."""
    anchor = _Anchor(channel=text_channel_granting(), thread=thread)
    await cog.launch(message=as_message(fake=anchor), brief="b")
    await asyncio.gather(*cog._tasks)


async def _resume_run(
    cog: research_cog.ResearchCogs,
    stored_id: bool = True,
    agent: str = "antigravity-preview-09-2026",
) -> None:
    """Resumes the owner's in-flight row after a restart and waits out the run it spawned."""
    await _seed_researching(
        thread_id=_THREAD_ID, owner_id=_OWNER_ID, stored_id=stored_id, agent=agent
    )
    # The restart comes after the run that left the row.
    cog._started_at = database_now()
    await cog._resume_all()
    await asyncio.gather(*cog._tasks)


async def _assert_owner_released(cog: research_cog.ResearchCogs, phase: str) -> None:
    """The run's row ended in `phase` and nothing holds its owner's one slot any more."""
    async with rdb.open_session() as session:
        row = await session.get(entity=rdb.ResearchSessionRow, ident=_THREAD_ID)
    assert row is not None
    assert row.phase == phase
    assert await rdb.active_thread_for_owner(owner_id=_OWNER_ID) is None
    assert cog._active_threads == set()


def _assert_pings_only_the_owner(write: dict[str, object]) -> None:
    """The write mentions its owner, and its mention policy lets nobody else be pinged."""
    text = _v2_text(write=write) if "view" in write else str(write["content"])
    assert f"<@{_OWNER_ID}>" in text
    mentions = cast("AllowedMentions", write["allowed_mentions"])
    assert mentions.everyone is False
    assert mentions.roles is False
    assert isinstance(mentions.users, list)
    assert [user.id for user in mentions.users] == [_OWNER_ID]


def _assert_v2_progress_card(write: dict[str, object]) -> None:
    """The write is a blue V2 progress card with no legacy `content` or `embed`."""
    assert "content" not in write
    assert "embed" not in write
    assert cast("MessageFlags", write["flags"]).is_components_v2 is True
    assert _v2_container(write=write).accent_color == NEUTRAL_BLUE
    assert _v2_text(write=write).startswith(f"{V2_RESEARCHING_HEADING} · ")


def _assert_v2_failure_card(write: dict[str, object]) -> None:
    """The write is a red V2 failure card with no legacy `content` or `embed`."""
    assert "content" not in write
    assert "embed" not in write
    assert cast("MessageFlags", write["flags"]).is_components_v2 is True
    assert _v2_container(write=write).accent_color == DISCORD_RED
    assert _v2_text(write=write).startswith("### ❌ 深度研究失敗 · ")


@pytest.mark.parametrize(
    ("settles", "phase"),
    [
        ("completed", "done"),
        ("cancelled", "cancelled"),
        ("budget_exceeded", "failed"),
        (RuntimeError("quota"), "failed"),
    ],
    ids=["completed", "cancelled", "budget_exceeded", "create_fails"],
)
async def test_every_exit_of_a_launched_run_records_its_phase_and_frees_the_owner(
    monkeypatch: pytest.MonkeyPatch, settles: str | Exception, phase: str
) -> None:
    client = (
        _failing_client(error=settles)
        if isinstance(settles, Exception)
        else _settling_client(status=settles)
    )
    cog = _running_cog(monkeypatch=monkeypatch, client=client)

    await _launch_run(cog=cog, thread=_RunThread())

    await _assert_owner_released(cog=cog, phase=phase)


@pytest.mark.parametrize("resumed", [False, True], ids=["launched", "resumed"])
async def test_a_run_whose_delivery_raises_still_ends_failed_and_frees_the_owner(
    monkeypatch: pytest.MonkeyPatch, resumed: bool
) -> None:
    thread = _RunThread()
    cog = _running_cog(
        monkeypatch=monkeypatch, client=_settling_client(status="completed"), thread=thread
    )
    cog.media_delivery = cast(
        "MediaDeliveryPlanner", SimpleNamespace(plan=AsyncMock(side_effect=OSError("host down")))
    )

    if resumed:
        await _resume_run(cog=cog)
    else:
        await _launch_run(cog=cog, thread=thread)

    await _assert_owner_released(cog=cog, phase="failed")
    _assert_v2_progress_card(write=thread.writes[0])
    _assert_v2_failure_card(write=thread.writes[1])
    _assert_pings_only_the_owner(write=thread.writes[1])
    assert thread.sent_messages[0].deleted is True


def _lock_reply_db(
    monkeypatch: pytest.MonkeyPatch, call: str
) -> list[tuple[str, dict[str, object]]]:
    """Makes one research store call fail the way a locked `reply.db` does; returns the errors."""

    async def _locked(**_kwargs: object) -> None:
        raise OperationalError("research", None, sqlite3.OperationalError("database is locked"))

    monkeypatch.setattr(target=rdb, name=call, value=_locked)
    return capture_logs(monkeypatch=monkeypatch, level="error")


@pytest.mark.parametrize("resumed", [False, True], ids=["launched", "resumed"])
async def test_a_delivered_report_stays_delivered_when_its_phase_write_fails(
    monkeypatch: pytest.MonkeyPatch, resumed: bool
) -> None:
    errors = _lock_reply_db(monkeypatch=monkeypatch, call="set_phase")
    thread = _RunThread()
    cog = _running_cog(
        monkeypatch=monkeypatch, client=_settling_client(status="completed"), thread=thread
    )

    if resumed:
        await _resume_run(cog=cog)
    else:
        await _launch_run(cog=cog, thread=thread)

    # Opening V2 progress card was dismissed; plain-text report body + V2 green completion card landed.
    _assert_v2_progress_card(write=thread.writes[0])
    assert thread.sent_messages[0].deleted is True
    assert str(thread.writes[1]["content"]).startswith("# Report")
    assert _v2_container(write=thread.writes[2]).accent_color == DISCORD_GREEN
    assert [fields.get("phase") for _, fields in errors] == ["done"]
    assert errors[0][1].get("_exc_info") is not None
    assert cog._active_threads == set()


@pytest.mark.parametrize(
    ("settles", "expected_phases"),
    [("cancelled", ["cancelled"]), (RuntimeError("quota"), [None, "failed"]), (None, ["failed"])],
    ids=["cancelled", "create_fails", "resume_lost"],
)
async def test_a_failed_run_whose_phase_write_fails_still_tells_its_owner_and_frees_its_thread(
    monkeypatch: pytest.MonkeyPatch,
    settles: str | Exception | None,
    expected_phases: list[str | None],
) -> None:
    errors = _lock_reply_db(monkeypatch=monkeypatch, call="set_phase")
    thread = _RunThread()
    if settles is None:
        # A resumed row whose interaction id was never stored has nothing to re-attach to.
        cog = _running_cog(monkeypatch=monkeypatch, client=SimpleNamespace(), thread=thread)
        await _resume_run(cog=cog, stored_id=False)
        _assert_v2_failure_card(write=thread.writes[0])
        _assert_pings_only_the_owner(write=thread.writes[0])
    else:
        client = (
            _failing_client(error=settles)
            if isinstance(settles, Exception)
            else _settling_client(status=settles)
        )
        cog = _running_cog(monkeypatch=monkeypatch, client=client)
        await _launch_run(cog=cog, thread=thread)
        _assert_v2_progress_card(write=thread.writes[0])
        _assert_v2_failure_card(write=thread.writes[1])
        _assert_pings_only_the_owner(write=thread.writes[1])
        assert thread.sent_messages[0].deleted is True

    assert [fields.get("phase") for _, fields in errors] == expected_phases
    assert cog._active_threads == set()


@pytest.mark.parametrize("call", ["active_thread_for_owner", "insert_session"])
async def test_deep_research_answers_and_withdraws_its_posts_when_reply_db_fails(
    monkeypatch: pytest.MonkeyPatch, call: str
) -> None:
    errors = _lock_reply_db(monkeypatch=monkeypatch, call=call)
    channel = text_channel_granting()
    thread = _RunThread()
    anchor = _Anchor(channel=channel, thread=thread)
    channel.send = AsyncMock(return_value=anchor)
    interaction = _ResearchInteraction(channel=channel)
    cog = _running_cog(monkeypatch=monkeypatch, client=SimpleNamespace())

    await cog.deep_research(as_interaction(fake=interaction), topic="topic")

    assert [edit.get("content") for edit in interaction.edits] == [
        research_cog._launch_reply(outcome="error", thread_id=None)
    ]
    if call == "active_thread_for_owner":
        channel.send.assert_not_called()
        assert anchor.deleted is False
    else:
        assert anchor.deleted is True
    # Only the insert comes after the thread is opened, and a thread with no row is not a run.
    assert thread.deleted is (call == "insert_session")
    assert thread.writes == []
    assert cog._active_threads == set()
    assert not cog._tasks
    assert len(errors) == 1
    assert errors[0][1].get("_exc_info") is not None


@pytest.mark.parametrize("refused", [False, True], ids=["deleted", "delete_refused"])
async def test_a_marker_launch_says_so_and_withdraws_its_thread_when_reply_db_fails(
    monkeypatch: pytest.MonkeyPatch, refused: bool
) -> None:
    _lock_reply_db(monkeypatch=monkeypatch, call="insert_session")
    warns = capture_logs(monkeypatch=monkeypatch, level="warn")
    thread = _RunThread(error=make_forbidden(message="Missing Permissions") if refused else None)
    anchor = _Anchor(channel=text_channel_granting(), thread=thread)
    cog = _running_cog(monkeypatch=monkeypatch, client=SimpleNamespace())

    await cog.launch(message=as_message(fake=anchor), brief="b")

    assert [reply.get("content") for reply in anchor.replies] == [
        research_cog._launch_reply(outcome="error", thread_id=None)
    ]
    assert thread.deleted is not refused
    # The marker's anchor is the reply that promised the run, so it stays.
    assert anchor.deleted is False
    assert cog._active_threads == set()
    # A launch never asks for the Manage Threads a delete takes, so a refusal logs without trace.
    assert [fields for _, fields in warns] == (
        [{"thread_id": _THREAD_ID, "owner_id": _OWNER_ID, "code": 0, "error_type": "Forbidden"}]
        if refused
        else []
    )


@pytest.mark.parametrize("stored_id", [True, False], ids=["resume_fails", "no_stored_id"])
async def test_a_resume_that_cannot_reattach_frees_the_owner_and_tells_only_them(
    monkeypatch: pytest.MonkeyPatch, stored_id: bool
) -> None:
    async def _expired(**_kwargs: object) -> None:
        raise RuntimeError("interaction expired")

    monkeypatch.setattr(target=research_cog, name="resume_research_stream", value=_expired)
    thread = _RunThread()
    cog = _running_cog(monkeypatch=monkeypatch, client=SimpleNamespace(), thread=thread)

    await _resume_run(cog=cog, stored_id=stored_id)

    await _assert_owner_released(cog=cog, phase="failed")
    _assert_pings_only_the_owner(write=thread.writes[-1])


async def test_a_resume_that_cannot_reattach_ends_its_own_status_as_failed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def _expired(**_kwargs: object) -> None:
        raise RuntimeError("interaction expired")

    monkeypatch.setattr(target=research_cog, name="resume_research_stream", value=_expired)
    thread = _RunThread()
    cog = _running_cog(monkeypatch=monkeypatch, client=SimpleNamespace(), thread=thread)
    errors = capture_logs(monkeypatch=monkeypatch, level="error")

    await _resume_run(cog=cog)

    # The same failure a fresh run reports at `error`: the report it was waiting for is lost.
    assert [fields["error_type"] for _, fields in errors] == ["RuntimeError"]
    _assert_v2_progress_card(write=thread.writes[0])
    _assert_v2_failure_card(write=thread.writes[1])
    _assert_pings_only_the_owner(write=thread.writes[1])
    assert thread.sent_messages[0].deleted is True
    assert thread.sends == 2, "the resume opens one progress card and one failure card"


@pytest.mark.parametrize("prior_kind", ["legacy", "v2"], ids=["legacy_text", "v2_card"])
@pytest.mark.parametrize(
    ("settles", "stored_id"),
    [("completed", True), (RuntimeError("interaction expired"), True), ("completed", False)],
    ids=["delivers", "resume_fails", "no_stored_id"],
)
async def test_a_resume_ends_the_status_line_posted_before_the_restart(
    monkeypatch: pytest.MonkeyPatch, prior_kind: str, settles: str | Exception, stored_id: bool
) -> None:
    """Restart resume detects and cleanly dismisses both legacy plain-text and V2 status cards."""
    if isinstance(settles, Exception):

        async def _expired(**_kwargs: object) -> None:
            raise settles

        monkeypatch.setattr(target=research_cog, name="resume_research_stream", value=_expired)
    if prior_kind == "legacy":
        before_restart = FakeDiscordMessage(
            author=_ThreadBot.user,
            content=f"{RESEARCHING_PREFIX} (Antigravity, 12m30s)\n-# Weighing",
        )
    else:
        before_restart = _FakeV2Message(
            author=_ThreadBot.user,
            components=[
                build_progress_container(label=research_cog.RESEARCH_LABEL, elapsed_seconds=750)
            ],
        )
    # Neither a member's copy of the line nor a bot line of another kind is the status.
    thread = _RunThread(
        earlier=[
            FakeDiscordMessage(
                author=FakeUser(user_id=_OWNER_ID), content=f"{RESEARCHING_PREFIX} ?"
            ),
            FakeDiscordMessage(author=_ThreadBot.user, content="-# Research failed (Antigravity)"),
            before_restart,
        ]
    )
    cog = _running_cog(
        monkeypatch=monkeypatch, client=_settling_client(status="completed"), thread=thread
    )

    await _resume_run(cog=cog, stored_id=stored_id)

    assert before_restart.deleted is True
    # No duplicate progress card was posted because the pre-restart status was found and reused.
    assert not any(
        "view" in write and _v2_text(write=write).startswith(V2_RESEARCHING_HEADING)
        for write in thread.writes
    )


@pytest.mark.parametrize("refused", [True, False], ids=["missing_access", "failing"])
async def test_a_resume_whose_history_read_fails_runs_on_a_status_line_of_its_own(
    monkeypatch: pytest.MonkeyPatch, refused: bool
) -> None:
    """A 403 is the server's setting and logs the id alone; any other failure keeps its trace."""
    error = make_forbidden(message="Missing Access") if refused else make_server_error()
    warns = capture_logs(monkeypatch=monkeypatch, level="warn")
    thread = _RunThread()

    def _failed(**_kwargs: object) -> NoReturn:
        raise error

    monkeypatch.setattr(target=thread, name="history", value=_failed)
    cog = _running_cog(
        monkeypatch=monkeypatch, client=_settling_client(status="completed"), thread=thread
    )

    await _resume_run(cog=cog)

    await _assert_owner_released(cog=cog, phase="done")
    _assert_v2_progress_card(write=thread.writes[0])
    assert [fields for _, fields in warns] == [
        {"thread_id": _THREAD_ID, "code": 0, "error_type": "Forbidden"}
        if refused
        else {
            "thread_id": _THREAD_ID,
            "code": 0,
            "error_type": "HTTPException",
            "_exc_info": error,
        }
    ]


@pytest.mark.parametrize(
    "failure",
    [make_not_found(message="Unknown Channel"), make_forbidden(message="Missing Access")],
    ids=["not_found", "forbidden"],
)
async def test_a_resume_whose_thread_is_permanently_gone_releases_without_streaming(
    monkeypatch: pytest.MonkeyPatch, failure: Exception
) -> None:
    """Permanent `NotFound`/`Forbidden` releases immediately without wasting minutes streaming."""
    streamed = False

    async def _must_not_stream(**_kwargs: object) -> NoReturn:
        nonlocal streamed
        streamed = True
        raise AssertionError("permanent thread loss must not stream")

    monkeypatch.setattr(target=research_cog, name="resume_research_stream", value=_must_not_stream)
    cog = _running_cog(monkeypatch=monkeypatch, client=SimpleNamespace())
    cog.bot = as_bot(
        fake=SimpleNamespace(
            user=_ThreadBot.user,
            get_channel=lambda channel_id: None,
            fetch_channel=AsyncMock(side_effect=failure),
        )
    )

    await _resume_run(cog=cog)

    assert streamed is False
    await _assert_owner_released(cog=cog, phase="cancelled")


@pytest.mark.parametrize("recovers", [True, False], ids=["recovers_for_delivery", "stays_down"])
async def test_a_resume_with_a_transient_thread_fetch_error_streams_and_refetches(
    monkeypatch: pytest.MonkeyPatch, recovers: bool
) -> None:
    """A transient Discord error streams headless and re-fetches before discarding the result."""
    thread = _RunThread()
    thread_mock = _ThreadBot(thread=thread).get_channel(channel_id=_THREAD_ID)
    attempts = 0

    async def _flaky_fetch(channel_id: int) -> MagicMock:
        nonlocal attempts
        assert channel_id == _THREAD_ID
        attempts += 1
        if attempts == 1 or not recovers:
            raise make_server_error()
        assert thread_mock is not None
        return thread_mock

    cog = _running_cog(
        monkeypatch=monkeypatch, client=_settling_client(status="completed"), thread=None
    )
    cog.bot = as_bot(
        fake=SimpleNamespace(
            user=_ThreadBot.user, get_channel=lambda channel_id: None, fetch_channel=_flaky_fetch
        )
    )

    await _resume_run(cog=cog)

    assert attempts == 2
    await _assert_owner_released(cog=cog, phase="done")
    if recovers:
        assert any("# Report" in str(write.get("content", "")) for write in thread.writes)
    else:
        assert thread.writes == []


@pytest.mark.parametrize(
    ("settles", "reason", "error_type"),
    [
        (RuntimeError("quota"), "quota", "RuntimeError"),
        ("cancelled", research_cog._failure_text(status="cancelled"), None),
    ],
    ids=["create_fails", "cancelled"],
)
async def test_a_failed_run_tells_only_its_owner_why(
    monkeypatch: pytest.MonkeyPatch, settles: str | Exception, reason: str, error_type: str | None
) -> None:
    client = (
        _failing_client(error=settles)
        if isinstance(settles, Exception)
        else _settling_client(status=settles)
    )
    thread = _RunThread()

    await _launch_run(cog=_running_cog(monkeypatch=monkeypatch, client=client), thread=thread)

    _assert_v2_progress_card(write=thread.writes[0])
    assert thread.sent_messages[0].deleted is True
    notice = thread.writes[1]
    _assert_v2_failure_card(write=notice)
    _assert_pings_only_the_owner(write=notice)
    card_text = _v2_text(write=notice)
    assert reason in card_text
    if error_type is not None:
        assert f"錯誤類型: `{error_type}`" in card_text
    else:
        assert "錯誤類型" not in card_text


async def test_a_delivered_report_pings_only_its_owner_over_the_runs_own_usage(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cog = _running_cog(monkeypatch=monkeypatch, client=_settling_client(status="completed"))
    thread = _RunThread()

    await _launch_run(cog=cog, thread=thread)

    # Report body lands as plain text; usage footer + owner ping ride the V2 completion card.
    assert str(thread.writes[-2]["content"]).startswith("# Report\nbody")
    completion_card = thread.writes[-1]
    agent_name = cog.runtime_models.antigravity_model.name
    footer, _ = render_usage_footer(
        model_name=agent_name, label=agent_name, input_tokens=1234, output_tokens=567
    )
    card_text = _v2_text(write=completion_card)
    assert card_text.endswith(f"\n\n{footer}")
    assert "$" not in card_text
    _assert_pings_only_the_owner(write=completion_card)


async def test_a_resumed_report_pings_only_its_owner_over_the_runs_own_usage(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    thread = _RunThread()
    cog = _running_cog(
        monkeypatch=monkeypatch, client=_settling_client(status="completed"), thread=thread
    )

    # The row's own agent, not the catalog's: a restart after a repoint still names and prices
    # the agent the run was launched on, which a table pricing only the catalog's leaves unpriced.
    rates = {
        cog.runtime_models.antigravity_model.name: ModelPriceEntry(
            input_cost_per_token=1e-6, output_cost_per_token=2e-6
        )
    }
    monkeypatch.setattr("discordbot.utils.model_pricing.load_model_info", lambda: rates)
    agent_name = "antigravity-launched-agent"
    await _resume_run(cog=cog, agent=agent_name)

    await _assert_owner_released(cog=cog, phase="done")
    assert str(thread.writes[-2]["content"]).startswith("# Report\nbody")
    completion_card = thread.writes[-1]
    footer, _ = render_usage_footer(
        model_name=agent_name, label=agent_name, input_tokens=1234, output_tokens=567
    )
    card_text = _v2_text(write=completion_card)
    assert card_text.endswith(f"\n\n{footer}")
    assert "$" not in card_text
    _assert_pings_only_the_owner(write=completion_card)


# What each write of a failing run logs when Discord refuses it, and when it fails otherwise.
_FAILED_RUN_WRITE_LOGS = {
    "status": ("research thread refused a message", "failed to send research thread message"),
    "notice": (
        "research thread refused the failure notice",
        "failed to post research failure notice",
    ),
    "status delete": (
        "research thread refused status cleanup",
        "failed to delete research status message",
    ),
    "status edit": (
        "research thread refused the status edit",
        "failed to edit research status message",
    ),
}


@pytest.mark.parametrize("refused", [True, False], ids=["refused", "failing"])
@pytest.mark.parametrize(
    ("status_posts", "refused_writes", "failing_writes"),
    [
        (True, ("notice", "status delete"), ("notice", "status delete", "status edit")),
        (False, ("status", "notice"), ("status", "notice")),
    ],
    ids=["status_posted", "status_lost"],
)
async def test_a_failed_run_on_a_broken_thread_logs_each_write_and_still_ends(
    monkeypatch: pytest.MonkeyPatch,
    refused: bool,
    status_posts: bool,
    refused_writes: tuple[str, ...],
    failing_writes: tuple[str, ...],
) -> None:
    """A refusal is the server's setting and logs the id alone; any other failure keeps its trace."""
    error = make_forbidden(message="Missing Access") if refused else make_server_error()
    records = capture_levels(monkeypatch=monkeypatch, levels=("warn", "error"))
    cog = _running_cog(
        monkeypatch=monkeypatch, client=_failing_client(error=RuntimeError("quota"))
    )

    await _launch_run(cog=cog, thread=_RunThread(error=error, status_posts=status_posts))

    writes = refused_writes if refused else failing_writes
    trace = (
        {"code": 0, "error_type": "Forbidden"}
        if refused
        else {"code": 0, "error_type": "HTTPException", "_exc_info": error}
    )
    assert [(message, fields) for level, message, fields in records if level == "warn"] == [
        (_FAILED_RUN_WRITE_LOGS[write][0 if refused else 1], {"thread_id": _THREAD_ID, **trace})
        for write in writes
    ]
    assert [message for level, message, _ in records if level == "error"] == ["research failed"]
    await _assert_owner_released(cog=cog, phase="failed")


async def test_a_refused_report_logs_each_write_without_a_traceback_and_still_ends(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    records = capture_levels(monkeypatch=monkeypatch, levels=("warn", "error"))
    cog = _running_cog(monkeypatch=monkeypatch, client=_settling_client(status="completed"))

    await _launch_run(cog=cog, thread=_RunThread(error=make_forbidden(message="Missing Access")))

    trace = {"code": 0, "error_type": "Forbidden"}
    assert [(level, fields) for level, _, fields in records] == [
        ("warn", {"thread_id": _THREAD_ID, "chunk_index": 0, **trace}),
        ("warn", {"thread_id": _THREAD_ID, "is_last": True, "has_files": True, **trace}),
        ("warn", {"thread_id": _THREAD_ID, **trace}),
    ]
    await _assert_owner_released(cog=cog, phase="done")


async def test_a_failing_report_logs_each_write_with_its_traceback_and_still_ends(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    error = make_server_error()
    records = capture_levels(monkeypatch=monkeypatch, levels=("warn", "error"))
    cog = _running_cog(monkeypatch=monkeypatch, client=_settling_client(status="completed"))

    await _launch_run(cog=cog, thread=_RunThread(error=error))

    trace = {"code": 0, "error_type": "HTTPException", "_exc_info": error}
    # The completion card carries the files, ping and footer, so losing it is an error.
    assert [(level, fields) for level, _, fields in records] == [
        ("warn", {"thread_id": _THREAD_ID, "chunk_index": 0, **trace}),
        ("error", {"thread_id": _THREAD_ID, "is_last": True, "has_files": True, **trace}),
        ("warn", {"thread_id": _THREAD_ID, **trace}),
        ("warn", {"thread_id": _THREAD_ID, **trace}),
    ]
    await _assert_owner_released(cog=cog, phase="done")


async def test_deep_research_starts_under_its_first_line_when_no_proxy_client_can_be_built(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The title is best-effort: an empty proxy key costs the generated title, not the run."""
    thread = _RunThread()
    cog = _running_cog(monkeypatch=monkeypatch, client=_settling_client(status="completed"))
    # The real title generator, which `_launching_cog` stubs out.
    monkeypatch.delattr(target=cog, name="_generate_thread_name")
    cog.config.api_key = ""
    channel = text_channel_granting()
    anchor = _Anchor(channel=channel, thread=thread)
    anchor.create_thread = AsyncMock(return_value=thread)
    channel.send = AsyncMock(return_value=anchor)
    interaction = _ResearchInteraction(channel=channel)
    infos = capture_logs(monkeypatch=monkeypatch, level="info")

    await cog.deep_research(as_interaction(fake=interaction), topic="TPU landscape\nand history")
    await asyncio.gather(*cog._tasks)

    anchor.create_thread.assert_awaited_once()
    assert anchor.create_thread.await_args is not None
    assert anchor.create_thread.await_args.kwargs["name"] == "TPU landscape"
    assert [edit.get("content") for edit in interaction.edits] == [
        research_cog._launch_reply(outcome="started", thread_id=_THREAD_ID)
    ]
    assert anchor.deleted is False
    assert (
        "no proxy key for the deep research thread title; using the brief's first line",
        {},
    ) in infos, "an unset key is an unconfigured-feature skip, so it carries no traceback"


async def test_completed_research_persists_token_and_cost_usage_in_reply_db(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Completing a research run persists input, output, cached tokens, and USD cost onto `research`."""
    client = _settling_client(status="completed")
    cog = _running_cog(monkeypatch=monkeypatch, client=client)
    agent_name = cog.runtime_models.antigravity_model.name
    rates = {
        agent_name: ModelPriceEntry(
            input_cost_per_token=1e-6, output_cost_per_token=2e-6, cache_read_input_token_cost=1e-7
        )
    }
    monkeypatch.setattr("discordbot.utils.model_pricing.load_model_info", lambda: rates)

    await _launch_run(cog=cog, thread=_RunThread())

    async with rdb.open_session() as session:
        row = await session.get(entity=rdb.ResearchSessionRow, ident=_THREAD_ID)
    assert row is not None
    assert row.phase == "done"
    assert row.input_tokens == 1234
    assert row.output_tokens == 567
    assert row.cached_tokens == 0
    assert row.cost_usd == pytest.approx(1234 * 1e-6 + 567 * 2e-6)


async def test_completed_research_leaves_cost_none_for_unpriced_agent(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Missing price entry (e.g. antigravity-preview-09-2026) keeps tokens and stores cost_usd=None."""
    cog = _running_cog(monkeypatch=monkeypatch, client=_settling_client(status="completed"))
    monkeypatch.setattr("discordbot.utils.model_pricing.load_model_info", dict)
    await _launch_run(cog=cog, thread=_RunThread())

    async with rdb.open_session() as session:
        unpriced_row = await session.get(entity=rdb.ResearchSessionRow, ident=_THREAD_ID)
    assert unpriced_row is not None
    assert unpriced_row.phase == "done"
    assert unpriced_row.input_tokens == 1234
    assert unpriced_row.output_tokens == 567
    assert unpriced_row.cost_usd is None


async def test_headless_resumed_research_persists_usage_and_cost(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Headless resumed completion (thread unreachable) still records usage and priced cost_usd."""

    async def _always_fail_fetch(channel_id: int) -> MagicMock:
        del channel_id
        raise make_server_error()

    cog = _running_cog(
        monkeypatch=monkeypatch, client=_settling_client(status="completed"), thread=None
    )
    cog.bot = as_bot(
        fake=SimpleNamespace(
            user=_ThreadBot.user,
            get_channel=lambda channel_id: None,
            fetch_channel=_always_fail_fetch,
        )
    )
    agent_name = cog.runtime_models.antigravity_model.name
    rates = {
        agent_name: ModelPriceEntry(
            input_cost_per_token=1e-6, output_cost_per_token=2e-6, cache_read_input_token_cost=1e-7
        )
    }
    monkeypatch.setattr("discordbot.utils.model_pricing.load_model_info", lambda: rates)

    await _resume_run(cog=cog)

    async with rdb.open_session() as session:
        headless_row = await session.get(entity=rdb.ResearchSessionRow, ident=_THREAD_ID)
    assert headless_row is not None
    assert headless_row.phase == "done"
    assert headless_row.input_tokens == 1234
    assert headless_row.output_tokens == 567
    assert headless_row.cost_usd == pytest.approx(1234 * 1e-6 + 567 * 2e-6)


async def test_deep_research_blocks_banned_user_before_defer_with_public_then_ephemeral_anti_flood(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`/deep_research` blocks banned users before key/access checks and `defer()` with 5-min anti-flood."""
    # Even without a Gemini key, banned users receive the ban notice rather than the disabled notice.
    cog = _research_cog(gemini_api_key="")
    cog.config.banned_user_notice = "blocked from research"
    await record_user_restriction(
        target_user_id=300, kind="ban", source="operator", reason="洗頻", expires_at=None
    )
    now = 3000.0
    monkeypatch.setattr("discordbot.utils.ai_ban.monotonic", lambda: now)

    channel = text_channel_granting()
    channel.send = AsyncMock(side_effect=AssertionError("banned user must not post an anchor"))

    first = _ResearchInteraction(channel=channel)
    first.user = FakeUser(user_id=300)
    first.channel_id = 404
    await cog.deep_research(as_interaction(fake=first), topic="AI safety")
    assert first.response.deferred is False
    assert len(first.response.sent) == 1
    assert first.response.sent[0]["content"] == "blocked from research"
    assert first.response.sent[0]["ephemeral"] is False
    assert not cog._tasks

    # Second call in the same channel within 5 minutes answers ephemerally.
    now = 3050.0
    second = _ResearchInteraction(channel=channel)
    second.user = FakeUser(user_id=300)
    second.channel_id = 404
    await cog.deep_research(as_interaction(fake=second), topic="spam topic")
    assert second.response.deferred is False
    assert len(second.response.sent) == 1
    assert second.response.sent[0]["content"] == "blocked from research"
    assert second.response.sent[0]["ephemeral"] is True

    # After 300 seconds, answers publicly again.
    now = 3300.0
    third = _ResearchInteraction(channel=channel)
    third.user = FakeUser(user_id=300)
    third.channel_id = 404
    await cog.deep_research(as_interaction(fake=third), topic="after cooldown")
    assert third.response.deferred is False
    assert third.response.sent[0]["ephemeral"] is False

    async with open_reply_session() as session:
        denials = list(
            (await session.execute(select(AccessDenialRow).order_by(AccessDenialRow.id))).scalars()
        )
    assert [(row.surface, row.restriction, row.notice_sent, row.content) for row in denials] == [
        ("deep_research", "ban", "public", "AI safety"),
        ("deep_research", "ban", "ephemeral", "spam topic"),
        ("deep_research", "ban", "public", "after cooldown"),
    ]


async def test_deep_research_blocks_cooled_down_user_before_defer_with_anti_flood(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`/deep_research` blocks cooled-down users before defer with public-then-ephemeral anti-flood."""
    cog = _research_cog(gemini_api_key="test-key")
    cog.config.cooldown = CooldownConfig(enabled=True, notice="冷靜冷靜\n-# 還剩 {remaining}")
    now_utc = datetime.now(tz=UTC)
    await record_user_restriction(
        target_user_id=301,
        kind="cooldown",
        source="ai",
        triggered_by_user_id=301,
        guild_id=10,
        channel_id=405,
        source_message_id=1,
        reply_message_id=2,
        model="gemini-4-neon",
        reason="spam",
        expires_at=now_utc + timedelta(seconds=240),
        created_at=now_utc,
    )
    now = 3500.0
    monkeypatch.setattr("discordbot.utils.ai_ban.monotonic", lambda: now)

    channel = text_channel_granting()
    channel.send = AsyncMock(
        side_effect=AssertionError("cooled-down user must not post an anchor")
    )

    first = _ResearchInteraction(channel=channel)
    first.user = FakeUser(user_id=301)
    first.channel_id = 405
    await cog.deep_research(as_interaction(fake=first), topic="AI")
    assert first.response.deferred is False
    assert "冷靜冷靜" in (first.response.sent[0]["content"] or "")
    assert first.response.sent[0]["ephemeral"] is False
    assert not cog._tasks

    now = 3530.0
    second = _ResearchInteraction(channel=channel)
    second.user = FakeUser(user_id=301)
    second.channel_id = 405
    await cog.deep_research(as_interaction(fake=second), topic="AI 2")
    assert second.response.deferred is False
    assert "冷靜冷靜" in (second.response.sent[0]["content"] or "")
    assert second.response.sent[0]["ephemeral"] is True
