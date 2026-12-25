"""Tests for persistent feedback buttons, ephemeral reason picker, modal, and pipeline wiring."""

from types import SimpleNamespace
from typing import Any, Unpack, cast
import asyncio
from pathlib import Path
from datetime import UTC, datetime, timedelta
import contextlib
from collections.abc import AsyncIterator

import pytest
from nextcord import DMChannel, GroupChannel
from sqlalchemy import select
from nextcord.ui import Button
from nextcord.components import Container
from openai.types.responses import ResponseStreamEvent

from discordbot.typings.llm import LLMConfig
from discordbot.utils.ai_ban import (
    BUTTON_SPAM_COOLDOWN_REASON,
    AccessDenialRow,
    get_active_restriction,
    record_user_restriction,
    persist_button_spam_cooldown,
)
from discordbot.typings.colors import DISCORD_RED
from discordbot.typings.config import (
    BotConfig,
    RecapConfig,
    CooldownConfig,
    clear_bot_config_cache,
)
from discordbot.typings.models import SlowModelSettings
from discordbot.utils.timezone import TAIWAN_TIMEZONE
from discordbot.utils.logged_ui import LABEL_COMPONENT_TYPE
from discordbot.cogs.gen_reply.v2_ui import SYSTEM_WARN_COLOR
from discordbot.cogs.gen_reply.answer import AnswerTurn, RegenOptions
from discordbot.cogs.gen_reply.context import ReplyContext
from discordbot.cogs.gen_reply.surface import TurnSurface, ScheduledTurnTrigger
from discordbot.cogs.gen_reply.streaming import ResponseStreamer
from discordbot.utils.discord_components import extract_component_text
from discordbot.cogs.gen_reply.feedback_store import (
    ReplyTurnRow,
    ReplyFeedbackRow,
    open_session,
    record_reply_turn,
    toggle_feedback_vote,
)
from discordbot.cogs.gen_reply.feedback_views import (
    DOWNVOTE_REASONS,
    FEEDBACK_POLICY_NOTE,
    FEEDBACK_UP_CUSTOM_ID,
    FEEDBACK_DOWN_CUSTOM_ID,
    FEEDBACK_REGEN_CUSTOM_ID,
    PERSONAL_RECAP_CUSTOM_ID,
    DOWNVOTE_REASON_TAG_CUSTOM_ID,
    DOWNVOTE_REASON_TEXT_CUSTOM_ID,
    DownvoteModal,
    ReplyFeedbackView,
    UpvoteConfirmView,
    DownvoteConfirmView,
    PersonalRecapButton,
    _CancelVoteButton,
)

from tests.helpers.casting import as_message, as_interaction
from tests.helpers.reply_fakes import (
    FakeGuild,
    FakeAuthor,
    FakeMessage,
    _cog,
    _stream,
    _streamer,
    _text_event,
    _completed_event,
    _stream_events_from,
    hosting_off_planner,
)
from tests.helpers.discord_mocks import (
    FakeUser,
    DiscordPayload,
    FakeInteraction,
    FakeDiscordMessage,
)
from tests.helpers.logfire_capture import capture_logs


def _feedback_interaction(
    reply_message_id: int, user_id: int = 100, display_name: str = "Alice"
) -> FakeInteraction:
    """Builds a component interaction targeting `reply_message_id`."""
    message = FakeDiscordMessage()
    message.id = reply_message_id
    return FakeInteraction(
        user=FakeUser(user_id=user_id, name=f"user{user_id}", display_name=display_name),
        message=message,
    )


async def _seed_turn(reply_message_id: int = 7001, author_id: int = 100) -> None:
    """Seeds one `reply_turn` row so view interactions find it."""
    await record_reply_turn(
        reply_message_id=reply_message_id,
        source_message_id=6001,
        guild_id=10,
        channel_id=20,
        author_id=author_id,
        surface="gateway",
        route="QA",
        model="gemini-4-neon",
        effort="medium",
        backend="responses",
        question="hi",
        answer="hello",
    )


def _button_by_id(view: ReplyFeedbackView, custom_id: str) -> Button[ReplyFeedbackView]:
    """Finds the registered button on `view` matching `custom_id`."""
    for child in view.children:
        if isinstance(child, Button) and child.custom_id == custom_id:
            return child
    raise AssertionError(f"missing button {custom_id}")


def _populate_downvote_modal(
    modal: DownvoteModal, tag: str | None = None, details: str = ""
) -> None:
    """Simulates a Discord modal submission refreshing `Label` select/text children."""
    components: list[dict[str, object]] = [
        {
            "type": LABEL_COMPONENT_TYPE,
            "component": {
                "type": 3,
                "custom_id": DOWNVOTE_REASON_TAG_CUSTOM_ID,
                "values": [] if tag is None else [tag],
            },
        },
        {
            "type": LABEL_COMPONENT_TYPE,
            "component": {
                "type": 4,
                "custom_id": DOWNVOTE_REASON_TEXT_CUSTOM_ID,
                "value": details,
            },
        },
    ]
    fake_submit = SimpleNamespace(data={"components": components}, _state=None, guild=None)
    modal._refresh_submitted_children(interaction=cast("Any", fake_submit))


async def test_feedback_view_records_switches_and_cancels_votes() -> None:
    """`👍` toggles directly; `👎` opens single-step modal, switches cleanly, and re-click cancels."""
    await _seed_turn(reply_message_id=7001)
    view = ReplyFeedbackView()
    up_btn = _button_by_id(view=view, custom_id=FEEDBACK_UP_CUSTOM_ID)
    down_btn = _button_by_id(view=view, custom_id=FEEDBACK_DOWN_CUSTOM_ID)

    up = _feedback_interaction(reply_message_id=7001, display_name="First Nick")
    await up_btn.callback(as_interaction(fake=up))
    assert up.response.deferred is True
    assert up.response.deferred_ephemeral is True
    assert up.response.deferred_with_message is True
    assert up.edits[-1]["content"] == f"已記錄 👍\n{FEEDBACK_POLICY_NOTE}"
    up_view = up.edits[-1].get("view")
    assert isinstance(up_view, UpvoteConfirmView)
    assert len(up_view.children) == 1

    async with open_session() as session:
        up_row = await session.get(entity=ReplyFeedbackRow, ident=(7001, 100))
    assert up_row is not None
    assert up_row.user_name == "user100"
    assert up_row.user_display_name == "First Nick"

    # Clicking `👎` opens the single-step `DownvoteModal` directly without mutating DB yet.
    down = _feedback_interaction(reply_message_id=7001, display_name="Second Nick")
    await down_btn.callback(as_interaction(fake=down))
    assert down.response.deferred is False
    modal = down.response.opened_modal
    assert isinstance(modal, DownvoteModal)
    assert modal.is_asker is True

    _populate_downvote_modal(modal=modal, tag="inaccurate")
    submit = _feedback_interaction(reply_message_id=7001, display_name="Second Nick")
    await modal.callback(as_interaction(fake=submit))
    assert submit.edits[-1]["content"] == f"已改為 👎（資訊錯誤）\n{FEEDBACK_POLICY_NOTE}"
    confirm_view = submit.edits[-1].get("view")
    assert isinstance(confirm_view, DownvoteConfirmView)
    assert len(confirm_view.children) == 1

    async with open_session() as session:
        down_row = await session.get(entity=ReplyFeedbackRow, ident=(7001, 100))
    assert down_row is not None
    assert down_row.vote == "down"
    assert down_row.reason_tag == "inaccurate"
    assert down_row.reason_text is None
    assert down_row.user_display_name == "Second Nick"

    # Re-clicking `👎` while already holding vote="down" cancels immediately without reopening modal.
    cancel = _feedback_interaction(reply_message_id=7001)
    await down_btn.callback(as_interaction(fake=cancel))
    assert cancel.response.opened_modal is None
    assert cancel.edits[-1]["content"] == "已取消評分"
    assert FEEDBACK_POLICY_NOTE not in cancel.edits[-1]["content"]


async def test_feedback_view_handles_unknown_reply_without_error() -> None:
    """Clicking buttons on an unrecorded reply reports expiry cleanly."""
    view = ReplyFeedbackView()
    interaction = _feedback_interaction(reply_message_id=404404)

    await _button_by_id(view=view, custom_id=FEEDBACK_UP_CUSTOM_ID).callback(
        as_interaction(fake=interaction)
    )

    assert interaction.edits[-1]["content"] == "這則回覆已超過可評分範圍"


async def test_downvote_modal_single_step_label_schema_and_submit() -> None:
    """Single-step `DownvoteModal` emits `Label` (`type: 18`) with no default option and saves in one step."""
    await _seed_turn(reply_message_id=7002)
    feedback_view = ReplyFeedbackView()
    down = _feedback_interaction(reply_message_id=7002)
    await _button_by_id(view=feedback_view, custom_id=FEEDBACK_DOWN_CUSTOM_ID).callback(
        as_interaction(fake=down)
    )
    modal = down.response.opened_modal
    assert isinstance(modal, DownvoteModal)

    wire = modal.to_components()
    assert len(wire) == 2
    assert [entry["type"] for entry in wire] == [LABEL_COMPONENT_TYPE, LABEL_COMPONENT_TYPE]

    select_payload = wire[0]["component"]
    assert select_payload["type"] == 3
    assert select_payload["custom_id"] == DOWNVOTE_REASON_TAG_CUSTOM_ID
    assert select_payload["required"] is True
    assert select_payload["min_values"] == 1
    assert select_payload["max_values"] == 1
    assert "disabled" not in select_payload
    assert [(opt["value"], opt["label"], opt["default"]) for opt in select_payload["options"]] == [
        (tag, label, False) for tag, label in DOWNVOTE_REASONS
    ]

    input_payload = wire[1]["component"]
    assert input_payload["type"] == 4
    assert input_payload["custom_id"] == DOWNVOTE_REASON_TEXT_CUSTOM_ID
    assert input_payload["required"] is False
    assert input_payload["max_length"] == 300
    assert "label" not in input_payload

    # Missing category selection is rejected ephemerally with zero DB writes.
    _populate_downvote_modal(modal=modal, tag=None, details="沒有選分類")
    missing_tag = _feedback_interaction(reply_message_id=7002)
    await modal.callback(as_interaction(fake=missing_tag))
    assert missing_tag.response.deferred is False
    assert missing_tag.response.sent[0]["content"] == "請先選擇一個主要問題分類"
    assert missing_tag.response.sent[0]["ephemeral"] is True
    async with open_session() as session:
        assert await session.get(entity=ReplyFeedbackRow, ident=(7002, 100)) is None

    # Valid single-step submit persists both category tag and free-text details in one shot.
    _populate_downvote_modal(modal=modal, tag="other", details="  沒有看我附的圖片  ")
    submit = _feedback_interaction(reply_message_id=7002)
    await modal.callback(as_interaction(fake=submit))
    assert (
        submit.edits[-1]["content"]
        == f"已記錄 👎（其他：沒有看我附的圖片）\n{FEEDBACK_POLICY_NOTE}"
    )
    assert isinstance(submit.edits[-1]["view"], DownvoteConfirmView)

    async with open_session() as session:
        row = await session.get(entity=ReplyFeedbackRow, ident=(7002, 100))
    assert row is not None
    assert row.vote == "down"
    assert row.reason_tag == "other"
    assert row.reason_text == "沒有看我附的圖片"


async def test_streamer_attaches_feedback_view_only_on_final_chunk() -> None:
    """On a chunked plain-text reply, feedback buttons land only on the final chunk."""
    message = FakeMessage(content="long question")
    view = ReplyFeedbackView()
    streamer = _streamer(message=message, feedback_view=view)
    completed = _completed_event(input_tokens=10, output_tokens=20)
    completed.response.model = "gemini-4-neon"

    await _stream(
        streamer=streamer,
        responses=_stream_events_from(events=[_text_event(delta="A" * 2300), completed]),
    )

    assert len(message.replies) == 1
    parent = message.replies[0]
    assert parent.flags is None
    assert parent.components == []
    assert parent.view is None
    assert len(parent.replies) == 1
    tail = parent.replies[0]
    assert tail.flags is None
    assert tail.components == []
    assert tail.view is view
    assert streamer.last_reply is tail


async def test_answer_turn_records_real_post_fallback_model_and_respects_kill_switch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`reply_turn` records the actual answered model, and `feedback_enabled=False` turns both off."""
    cog = _cog()
    message = FakeMessage(content="<@999> 幫我解釋 WAL")

    async def fake_create(**_kwargs: object) -> AsyncIterator[ResponseStreamEvent]:
        completed = _completed_event(input_tokens=10, output_tokens=5)
        # Simulate a LiteLLM fallback answering from a different model than requested.
        completed.response.model = "gemini-4-hydrogen"
        return _stream_events_from(events=[_text_event(delta="WAL 是預寫日誌"), completed])

    monkeypatch.setattr(cog.openai_client.responses, "create", fake_create)
    monkeypatch.setattr(AnswerTurn, "_schedule_memory_updates", lambda *_args, **_kwargs: None)

    turn = AnswerTurn(
        config=cog.config,
        media_delivery=hosting_off_planner(),
        toolkit=cog.toolkit,
        surface=TurnSurface.for_message(message=as_message(fake=message)),
    )
    await turn.stream_answer(
        system_prompt="Be concise.", context=ReplyContext(), effort="high", question="幫我解釋 WAL"
    )

    assert len(message.replies) == 1
    assert isinstance(message.replies[0].view, ReplyFeedbackView)
    assert f"\n{FEEDBACK_POLICY_NOTE}" in (message.replies[0].content or "")
    async with open_session() as session:
        rows = list((await session.execute(select(ReplyTurnRow))).scalars())
    assert len(rows) == 1
    assert rows[0].route == "QA"
    assert rows[0].model == "gemini-4-hydrogen"
    assert rows[0].effort == "high"
    assert rows[0].author_name == message.author.name
    assert rows[0].author_display_name == message.author.display_name
    assert rows[0].question == "幫我解釋 WAL"
    assert rows[0].answer == "WAL 是預寫日誌"
    assert rows[0].answer_seconds is not None
    assert rows[0].answer_seconds >= 0.0

    # With kill-switch off, no buttons or policy note are attached and no row is inserted.
    cog.config.feedback_enabled = False
    message_off = FakeMessage(content="<@999> 第二題")
    turn_off = AnswerTurn(
        config=cog.config,
        media_delivery=hosting_off_planner(),
        toolkit=cog.toolkit,
        surface=TurnSurface.for_message(message=as_message(fake=message_off)),
    )
    await turn_off.stream_answer(
        system_prompt="Be concise.", context=ReplyContext(), effort="low", question="第二題"
    )
    assert message_off.replies[0].view is None
    assert FEEDBACK_POLICY_NOTE not in (message_off.replies[0].content or "")
    async with open_session() as session:
        rows_after = list((await session.execute(select(ReplyTurnRow))).scalars())
    assert len(rows_after) == 1


async def test_media_persona_reply_records_media_route_and_generator_model(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """IMAGE persona replies attach feedback buttons and record `route='IMAGE'` with `image_model`."""
    cog = _cog()
    message = FakeMessage(content="<@999> 畫一隻貓")
    delivered = await message.reply(content="<@12345>")

    async def fake_create(**_kwargs: object) -> AsyncIterator[ResponseStreamEvent]:
        completed = _completed_event(input_tokens=10, output_tokens=5)
        completed.response.model = "gemini-4-hydrogen"
        return _stream_events_from(events=[_text_event(delta="畫好了!"), completed])

    monkeypatch.setattr(cog.openai_client.responses, "create", fake_create)
    context_task: asyncio.Task[ReplyContext] = asyncio.create_task(
        coro=asyncio.sleep(0, result=ReplyContext())
    )
    turn = AnswerTurn(
        config=cog.config,
        media_delivery=hosting_off_planner(),
        toolkit=cog.toolkit,
        surface=TurnSurface.for_message(message=as_message(fake=message)),
    )
    await turn.stream_media_persona_reply(
        reply=as_message(fake=delivered),
        context_task=context_task,
        system_prompt="Reply about the image.",
        focus_part={
            "type": "input_image",
            "image_url": "data:image/png;base64,AA==",
            "detail": "auto",
        },
        media_noun="image",
        media_model="gemini-nano-banana-2.1",
        question="畫一隻貓",
        answer_seconds=4.25,
    )

    assert isinstance(delivered.view, ReplyFeedbackView)
    assert f"\n{FEEDBACK_POLICY_NOTE}" in (delivered.content or "")
    async with open_session() as session:
        row = await session.get(entity=ReplyTurnRow, ident=delivered.id)
    assert row is not None
    assert row.route == "IMAGE"
    assert row.model == "gemini-nano-banana-2.1"
    assert row.question == "畫一隻貓"
    assert row.answer == "畫好了!"
    assert row.answer_seconds == pytest.approx(expected=4.25)


async def test_on_ready_registers_persistent_feedback_view_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Persistent feedback view is registered once on first ready, surviving reconnects."""
    cog = _cog()

    async def noop_resume(**_kwargs: object) -> None:
        return None

    monkeypatch.setattr("discordbot.cogs.gen_reply.cog.resume_after_restart", noop_resume)

    try:
        await cog.on_ready()
        await cog.on_ready()
        while cog._tasks:
            await asyncio.gather(*list(cog._tasks))
    finally:
        task = cog.price_table_task.get_task()
        scheduler_task = cog.scheduler._runner_task
        cog.cog_unload()
        if task is not None:
            with contextlib.suppress(asyncio.CancelledError):
                await task
        if scheduler_task is not None:
            with contextlib.suppress(asyncio.CancelledError):
                await scheduler_task

    added = getattr(cog.bot, "added_views", [])
    assert len(added) == 1
    assert isinstance(added[0], ReplyFeedbackView)
    custom_ids = [child.custom_id for child in added[0].children if isinstance(child, Button)]
    assert custom_ids == [
        FEEDBACK_UP_CUSTOM_ID,
        FEEDBACK_DOWN_CUSTOM_ID,
        FEEDBACK_REGEN_CUSTOM_ID,
        PERSONAL_RECAP_CUSTOM_ID,
    ]
    assert added[0].is_persistent() is True
    assert added[0]._on_regen is not None


def test_response_streamer_defaults_feedback_view_to_none() -> None:
    """Callers that omit `feedback_view` keep default None without touching views."""
    message = FakeMessage(content="plain")
    streamer = ResponseStreamer(
        message=as_message(fake=message),
        surface=TurnSurface.for_message(message=as_message(fake=message)),
        media_delivery=hosting_off_planner(),
    )
    assert streamer.feedback_view is None
    assert streamer.last_reply is None


async def test_persistent_feedback_view_skips_per_message_view_store() -> None:
    """`ReplyFeedbackView` stays persistent for `bot.add_view` with or without the regen button."""
    without_regen = ReplyFeedbackView(allow_regen=False)
    assert without_regen.is_persistent() is True
    assert without_regen.prevent_update is False
    assert [c.custom_id for c in without_regen.children if isinstance(c, Button)] == [
        FEEDBACK_UP_CUSTOM_ID,
        FEEDBACK_DOWN_CUSTOM_ID,
    ]

    called: list[int] = []

    async def on_regen(interaction: object) -> None:
        called.append(getattr(getattr(interaction, "message", None), "id", 0))

    with_regen = ReplyFeedbackView(allow_regen=True, on_regen=on_regen)
    assert with_regen.is_persistent() is True
    assert with_regen.prevent_update is False
    assert [c.custom_id for c in with_regen.children if isinstance(c, Button)] == [
        FEEDBACK_UP_CUSTOM_ID,
        FEEDBACK_DOWN_CUSTOM_ID,
        FEEDBACK_REGEN_CUSTOM_ID,
    ]

    regen_btn = _button_by_id(view=with_regen, custom_id=FEEDBACK_REGEN_CUSTOM_ID)
    click = _feedback_interaction(reply_message_id=7099)
    await regen_btn.callback(as_interaction(fake=click))
    assert called == [7099]

    unwired = ReplyFeedbackView(allow_regen=True, on_regen=None)
    unwired_click = _feedback_interaction(reply_message_id=7098)
    await _button_by_id(view=unwired, custom_id=FEEDBACK_REGEN_CUSTOM_ID).callback(
        as_interaction(fake=unwired_click)
    )
    assert unwired_click.response.sent == [
        {"content": "目前無法重新生成這則回覆", "ephemeral": True}
    ]


@pytest.mark.parametrize(
    argnames=("guild_id", "today", "expected_url"),
    argvalues=[
        (
            100,
            datetime(2027, 1, 31, 23, 59, tzinfo=TAIWAN_TIMEZONE),
            "https://recap.example/t.html",
        ),
        (100, datetime(2027, 2, 1, 0, 0, tzinfo=TAIWAN_TIMEZONE), None),
        (200, datetime(2027, 1, 1, tzinfo=TAIWAN_TIMEZONE), None),
        (None, datetime(2027, 1, 1, tzinfo=TAIWAN_TIMEZONE), None),
    ],
    ids=["last_day", "day_after", "server_without_a_page", "direct_message"],
)
async def test_recap_link_is_the_rightmost_button_only_where_and_while_it_applies(
    monkeypatch: pytest.MonkeyPatch,
    guild_id: int | None,
    today: datetime,
    expected_url: str | None,
) -> None:
    """The recap link follows `👍`/`👎`/`🔄` in listed servers through its last Taipei day."""
    config = BotConfig()
    config.global_config.recap = RecapConfig.model_validate(
        obj={
            "label": "2026 回顧",
            "until": "2027-01-31",
            "links": {"100": "https://recap.example/t.html"},
        }
    )
    monkeypatch.setattr("discordbot.cogs.gen_reply.answer.load_bot_config", lambda: config)
    monkeypatch.setattr("discordbot.cogs.gen_reply.answer.database_now", lambda: today)
    cog = _cog()
    message = FakeMessage()
    message.guild = None if guild_id is None else FakeGuild(guild_id=guild_id)
    turn = AnswerTurn(
        config=cog.config,
        media_delivery=hosting_off_planner(),
        toolkit=cog.toolkit,
        surface=TurnSurface.for_message(message=as_message(fake=message)),
    )

    view = turn._feedback_view(allow_regen=True)

    assert view is not None
    buttons = [child for child in view.children if isinstance(child, Button)]
    votes = [FEEDBACK_UP_CUSTOM_ID, FEEDBACK_DOWN_CUSTOM_ID, FEEDBACK_REGEN_CUSTOM_ID]
    assert [button.custom_id for button in buttons[:3]] == votes
    assert [(button.label, button.url) for button in buttons[3:]] == (
        [] if expected_url is None else [("2026 回顧", expected_url)]
    )
    assert view.is_persistent() is True


def _config_with_personal_recaps() -> BotConfig:
    """Builds a config where users 100 and 300 have a page of their own and server 10 has one."""
    config = BotConfig()
    config.global_config.recap = RecapConfig.model_validate(
        obj={
            "until": "2027-01-31",
            "links": {"10": "https://recap.example/server.html"},
            "user_links": {
                "100": "https://recap.example/private-100.html",
                "300": "https://recap.example/private-300.html",
            },
        }
    )
    return config


@pytest.mark.parametrize(
    argnames=("author_id", "place", "day", "expected"),
    argvalues=[
        (
            100,
            "server",
            31,
            [
                ("2026 回顧", "https://recap.example/server.html", None),
                ("🔒 我的 2026 (只有本人能開)", None, PERSONAL_RECAP_CUSTOM_ID),
            ],
        ),
        (200, "server", 31, [("2026 回顧", "https://recap.example/server.html", None)]),
        (100, "bot_dm", 31, [("🔒 我的 2026 (只有本人能開)", None, PERSONAL_RECAP_CUSTOM_ID)]),
        (100, "group_dm", 31, [("🔒 我的 2026 (只有本人能開)", None, PERSONAL_RECAP_CUSTOM_ID)]),
        (100, "server", 32, []),
    ],
    ids=["server", "server_no_page", "dm", "group_dm", "server_day_after"],
)
async def test_personal_recap_button_never_puts_the_url_on_a_reply(
    monkeypatch: pytest.MonkeyPatch,
    author_id: int,
    place: str,
    day: int,
    expected: list[tuple[str, str | None, str | None]],
) -> None:
    """Everywhere the asker has a page, the reply carries the private button and no URL of theirs."""
    config = _config_with_personal_recaps()
    today = datetime(2026, 12, 31, 12, 0, tzinfo=TAIWAN_TIMEZONE) + timedelta(days=day)
    monkeypatch.setattr("discordbot.cogs.gen_reply.answer.load_bot_config", lambda: config)
    monkeypatch.setattr("discordbot.cogs.gen_reply.answer.database_now", lambda: today)
    cog = _cog()
    message = FakeMessage(author=FakeAuthor(user_id=author_id))
    message.guild = FakeGuild(guild_id=10) if place == "server" else None
    if place != "server":
        channel_type = DMChannel if place == "bot_dm" else GroupChannel
        message.channel = cast("Any", channel_type.__new__(channel_type))
    turn = AnswerTurn(
        config=cog.config,
        media_delivery=hosting_off_planner(),
        toolkit=cog.toolkit,
        surface=TurnSurface.for_message(message=as_message(fake=message)),
    )

    view = turn._feedback_view(allow_regen=True)

    assert view is not None
    buttons = [child for child in view.children if isinstance(child, Button)]
    assert [(button.label, button.url, button.custom_id) for button in buttons[3:]] == expected
    # Discord allows five buttons in a row.
    assert len(view.to_components()) == 1
    assert view.is_persistent() is True


@pytest.mark.parametrize(
    argnames=("clicker_id", "expected_content", "expected_url"),
    argvalues=[
        (100, "這是你的 2026 回顧, 別人看不到這則訊息", "https://recap.example/private-100.html"),
        (
            200,
            "目前還沒有你的 2026 回顧, 可能是平常跟我聊得比較少, 或還在整理中, 以後多來找我聊吧",
            None,
        ),
        (300, "這是你的 2026 回顧, 別人看不到這則訊息", "https://recap.example/private-300.html"),
    ],
    ids=["owner", "someone_else", "someone_else_with_their_own_page"],
)
async def test_personal_recap_click_answers_by_who_clicked_and_only_to_them(
    monkeypatch: pytest.MonkeyPatch,
    clicker_id: int,
    expected_content: str,
    expected_url: str | None,
) -> None:
    """Whoever clicks gets their own page or a refusal, always ephemerally."""
    config = _config_with_personal_recaps()
    monkeypatch.setattr("discordbot.cogs.gen_reply.feedback_views.load_bot_config", lambda: config)
    interaction = _feedback_interaction(reply_message_id=7001, user_id=clicker_id)
    infos = capture_logs(monkeypatch=monkeypatch, level="info")

    await PersonalRecapButton().callback(as_interaction(fake=interaction))

    clicks = [fields for message, fields in infos if message == "gen_reply personal recap click"]
    assert len(clicks) == 1
    assert clicks[0]["user_id"] == clicker_id
    assert clicks[0]["has_recap"] is (expected_url is not None)

    assert len(interaction.response.sent) == 1
    sent = interaction.response.sent[0]
    assert sent.get("ephemeral") is True
    assert sent.get("content") == expected_content
    view = sent.get("view")
    links = [] if view is None else [child for child in view.children if isinstance(child, Button)]
    assert [(link.label, link.url) for link in links] == (
        [] if expected_url is None else [("打開我的回顧", expected_url)]
    )


async def test_answer_turn_attaches_regen_button_only_for_gateway_qa_under_cap(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Gateway QA attaches `🔄` below `max_regens`; scheduled, IMAGE, and capped turns omit it."""
    cog = _cog()

    async def fake_create(**kwargs: object) -> object:
        if kwargs.get("stream") is False:
            return SimpleNamespace(
                status="completed",
                model="gemini-4-neon",
                output=[],
                output_text="ok",
                usage=SimpleNamespace(input_tokens=10, output_tokens=5, input_tokens_details=None),
                error=None,
                incomplete_details=None,
            )
        completed = _completed_event(input_tokens=10, output_tokens=5)
        completed.response.model = "gemini-4-neon"
        return _stream_events_from(events=[_text_event(delta="ok"), completed])

    monkeypatch.setattr(cog.openai_client.responses, "create", fake_create)
    monkeypatch.setattr(AnswerTurn, "_schedule_memory_updates", lambda *_args, **_kwargs: None)

    def _has_regen(view: object) -> bool:
        assert isinstance(view, ReplyFeedbackView)
        return any(
            isinstance(child, Button) and child.custom_id == FEEDBACK_REGEN_CUSTOM_ID
            for child in view.children
        )

    # Gateway QA regen=None -> has 🔄; regen_count=1 (blind test off, max=1) -> omits 🔄.
    msg0 = FakeMessage(content="<@999> q0")
    turn0 = AnswerTurn(
        config=cog.config,
        media_delivery=hosting_off_planner(),
        toolkit=cog.toolkit,
        surface=TurnSurface.for_message(message=as_message(fake=msg0)),
    )
    await turn0.stream_answer(system_prompt="Be concise.", context=ReplyContext())
    assert _has_regen(view=msg0.replies[0].view) is True

    msg1 = FakeMessage(content="<@999> q1")
    turn1 = AnswerTurn(
        config=cog.config,
        media_delivery=hosting_off_planner(),
        toolkit=cog.toolkit,
        surface=TurnSurface.for_message(message=as_message(fake=msg1)),
    )
    await turn1.stream_answer(
        system_prompt="Be concise.",
        context=ReplyContext(),
        regen=RegenOptions(regen_of_reply_message_id=100, regen_count=1),
    )
    assert _has_regen(view=msg1.replies[0].view) is False

    # With 2 candidates -> max_regens=1: regen=None shows 🔄, regen_count=1 hides it.
    monkeypatch.setattr(
        type(cog.toolkit.runtime_models),
        "slow_candidates",
        property(
            lambda _self: (
                SlowModelSettings(name="gemini-4-neon", effort="low"),
                SlowModelSettings(name="gemini-4-hydrogen", effort="medium"),
            )
        ),
    )
    msg_b0 = FakeMessage(content="<@999> qb0")
    turn_b0 = AnswerTurn(
        config=cog.config,
        media_delivery=hosting_off_planner(),
        toolkit=cog.toolkit,
        surface=TurnSurface.for_message(message=as_message(fake=msg_b0)),
    )
    await turn_b0.stream_answer(system_prompt="Be concise.", context=ReplyContext())
    assert _has_regen(view=msg_b0.replies[0].view) is True

    msg_b1 = FakeMessage(content="<@999> qb1")
    turn_b1 = AnswerTurn(
        config=cog.config,
        media_delivery=hosting_off_planner(),
        toolkit=cog.toolkit,
        surface=TurnSurface.for_message(message=as_message(fake=msg_b1)),
    )
    await turn_b1.stream_answer(
        system_prompt="Be concise.",
        context=ReplyContext(),
        regen=RegenOptions(regen_of_reply_message_id=101, regen_count=1),
    )
    assert _has_regen(view=msg_b1.replies[0].view) is False

    # With 3 candidates -> max_regens=2: regen_count=1 still shows 🔄, regen_count=2 hides it.
    monkeypatch.setattr(
        type(cog.toolkit.runtime_models),
        "slow_candidates",
        property(
            lambda _self: (
                SlowModelSettings(name="gemini-4-neon", effort="low"),
                SlowModelSettings(name="gemini-4-hydrogen", effort="medium"),
                SlowModelSettings(name="gemini-4-extra", effort="medium"),
            )
        ),
    )
    msg_b1_three = FakeMessage(content="<@999> qb1_3")
    turn_b1_three = AnswerTurn(
        config=cog.config,
        media_delivery=hosting_off_planner(),
        toolkit=cog.toolkit,
        surface=TurnSurface.for_message(message=as_message(fake=msg_b1_three)),
    )
    await turn_b1_three.stream_answer(
        system_prompt="Be concise.",
        context=ReplyContext(),
        regen=RegenOptions(regen_of_reply_message_id=102, regen_count=1),
    )
    assert _has_regen(view=msg_b1_three.replies[0].view) is True

    msg_b2 = FakeMessage(content="<@999> qb2")
    turn_b2 = AnswerTurn(
        config=cog.config,
        media_delivery=hosting_off_planner(),
        toolkit=cog.toolkit,
        surface=TurnSurface.for_message(message=as_message(fake=msg_b2)),
    )
    await turn_b2.stream_answer(
        system_prompt="Be concise.",
        context=ReplyContext(),
        regen=RegenOptions(regen_of_reply_message_id=103, regen_count=2),
    )
    assert _has_regen(view=msg_b2.replies[0].view) is False

    # Scheduled turns omit 🔄 even at regen=None.
    scheduled_msg = FakeMessage(content="scheduled q")
    scheduled_surface = TurnSurface.for_scheduled(
        message=as_message(fake=scheduled_msg),
        trigger=ScheduledTurnTrigger(
            task_id=1,
            owner_id=100,
            schedule_summary="daily at 09:00",
            scheduled_for=datetime(2026, 12, 14, 9, 0, tzinfo=UTC),
        ),
        guild_id=None,
        is_direct_message=True,
    )
    scheduled_turn = AnswerTurn(
        config=cog.config,
        media_delivery=hosting_off_planner(),
        toolkit=cog.toolkit,
        surface=scheduled_surface,
    )
    await scheduled_turn.stream_answer(system_prompt="Be concise.", context=ReplyContext())
    assert _has_regen(view=scheduled_msg.channel.sent[-1].view) is False


async def test_reply_turn_persists_before_inline_media_attaches(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Buttons clicked while slow inline media runs already find a persisted `reply_turn` row."""
    cog = _cog()
    message = FakeMessage(content="<@999> 說個故事")
    vote_during_media: list[object] = []

    async def fake_create(**_kwargs: object) -> AsyncIterator[ResponseStreamEvent]:
        completed = _completed_event(input_tokens=5, output_tokens=5)
        completed.response.model = "gemini-4-neon"
        return _stream_events_from(events=[_text_event(delta="從前從前"), completed])

    async def fake_attach_media(self: ResponseStreamer) -> list[str]:
        assert self.last_reply is not None
        vote_during_media.append(
            await toggle_feedback_vote(
                reply_message_id=self.last_reply.id, user_id=12345, user_name="tester", vote="up"
            )
        )
        return []

    monkeypatch.setattr(cog.openai_client.responses, "create", fake_create)
    monkeypatch.setattr(ResponseStreamer, "_attach_generated_media", fake_attach_media)
    monkeypatch.setattr(AnswerTurn, "_schedule_memory_updates", lambda *_args, **_kwargs: None)

    turn = AnswerTurn(
        config=cog.config,
        media_delivery=hosting_off_planner(),
        toolkit=cog.toolkit,
        surface=TurnSurface.for_message(message=as_message(fake=message)),
    )
    await turn.stream_answer(
        system_prompt="Be concise.", context=ReplyContext(), effort="medium", question="說個故事"
    )

    assert len(vote_during_media) == 1
    assert vote_during_media[0] is not None


def _assert_v2_ephemeral_card(payload: DiscordPayload, accent_color: int | None = None) -> str:
    """Asserts an ephemeral V2 Container payload and returns its extracted component text."""
    assert payload["ephemeral"] is True
    flags = payload["flags"]
    assert flags is not None
    assert flags.is_components_v2
    components = payload["components"]
    assert components is not None
    assert isinstance(components[0], Container)
    if accent_color is not None:
        assert components[0].accent_color == accent_color
    return extract_component_text(components=components)


async def _submit_downvote_via_button(
    down_btn: Button[ReplyFeedbackView], reply_message_id: int, tag: str
) -> FakeInteraction:
    """Clicks `👎`, selects `tag` in `DownvoteModal`, submits, and returns the submit interaction."""
    down = _feedback_interaction(reply_message_id=reply_message_id)
    await down_btn.callback(as_interaction(fake=down))
    modal = cast("DownvoteModal", down.response.opened_modal)
    _populate_downvote_modal(modal=modal, tag=tag)
    submit = _feedback_interaction(reply_message_id=reply_message_id)
    await modal.callback(as_interaction(fake=submit))
    return submit


async def test_cancel_vote_button_clears_matching_vote_and_rejects_stale_clicks(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`取消評分` clears matching 👍/👎 votes, logs `action='clear'`, and rejects stale buttons."""
    await _seed_turn(reply_message_id=7010, author_id=100)
    feedback_logs: list[dict[str, object]] = []
    monkeypatch.setattr(
        "discordbot.cogs.gen_reply.feedback_views.logfire.info",
        lambda msg, **kwargs: (
            feedback_logs.append(kwargs) if msg == "gen_reply feedback" else None
        ),
    )
    view = ReplyFeedbackView()
    up_btn = _button_by_id(view=view, custom_id=FEEDBACK_UP_CUSTOM_ID)
    down_btn = _button_by_id(view=view, custom_id=FEEDBACK_DOWN_CUSTOM_ID)

    # Upvote -> click `取消評分` on row 0 clears the upvote and logs action="clear".
    up = _feedback_interaction(reply_message_id=7010)
    await up_btn.callback(as_interaction(fake=up))
    up_view = cast("UpvoteConfirmView", up.edits[-1]["view"])
    up_cancel = next(c for c in up_view.children if isinstance(c, _CancelVoteButton))
    assert (up_cancel.row, up_cancel.label) == (0, "取消評分")
    cancel_up = _feedback_interaction(reply_message_id=7010)
    await up_cancel.callback(as_interaction(fake=cancel_up))
    assert cancel_up.response.deferred is True
    assert cancel_up.edits[-1] == {"content": "已取消評分", "view": None}
    assert (feedback_logs[-1]["action"], feedback_logs[-1]["vote"]) == ("clear", "up")
    async with open_session() as session:
        assert await session.get(entity=ReplyFeedbackRow, ident=(7010, 100)) is None

    # Downvote via single-step modal -> click `取消評分` on row 0 clears the downvote.
    down_submit = await _submit_downvote_via_button(
        down_btn=down_btn, reply_message_id=7010, tag="tone"
    )
    down_view = cast("DownvoteConfirmView", down_submit.edits[-1]["view"])
    down_cancel = next(c for c in down_view.children if isinstance(c, _CancelVoteButton))
    assert down_cancel.row == 0
    cancel_down = _feedback_interaction(reply_message_id=7010)
    await down_cancel.callback(as_interaction(fake=cancel_down))
    assert cancel_down.edits[-1] == {"content": "已取消評分", "view": None}
    assert (feedback_logs[-1]["action"], feedback_logs[-1]["vote"]) == ("clear", "down")

    # Stale cancel button after switching from 👍 to 👎 must not delete the new 👎 vote.
    up2 = _feedback_interaction(reply_message_id=7010)
    await up_btn.callback(as_interaction(fake=up2))
    stale_up_view = cast("UpvoteConfirmView", up2.edits[-1]["view"])
    stale_up_cancel = next(c for c in stale_up_view.children if isinstance(c, _CancelVoteButton))
    await _submit_downvote_via_button(down_btn=down_btn, reply_message_id=7010, tag="verbose")
    stale_click = _feedback_interaction(reply_message_id=7010)
    await stale_up_cancel.callback(as_interaction(fake=stale_click))
    assert stale_click.edits[-1] == {"content": "你已變更或取消這則評分", "view": None}
    async with open_session() as session:
        row = await session.get(entity=ReplyFeedbackRow, ident=(7010, 100))
    assert row is not None
    assert row.vote == "down"


async def test_feedback_buttons_always_reject_banned_user_ephemerally_without_db_writes(
    bot_config_isolated: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`👍`/`👎` always answer banned users ephemerally (including via global persistent view) with 0 DB writes."""
    await _seed_turn(reply_message_id=7020, author_id=100)
    await record_user_restriction(
        target_user_id=555, kind="ban", source="operator", reason="洗頻", expires_at=None
    )
    await record_user_restriction(
        target_user_id=666, kind="ban", source="operator", reason="洗頻", expires_at=None
    )
    bot_config_isolated.write_text(  # noqa: ASYNC240 -- a tmp_path entry, not blocking IO
        data='[global.reply]\nbanned_user_notice = "banned via live config\\n-# 原因: {reason}"\n',
        encoding="utf-8",
    )
    clear_bot_config_cache()

    cog = _cog()
    cog.config = LLMConfig.model_construct(
        banned_user_notice="banned via cog config\n-# 原因: {reason}"
    )

    async def noop_resume(**_kwargs: object) -> None:
        return None

    monkeypatch.setattr("discordbot.cogs.gen_reply.cog.resume_after_restart", noop_resume)
    try:
        await cog.on_ready()
        while cog._tasks:
            await asyncio.gather(*list(cog._tasks))
    finally:
        task = cog.price_table_task.get_task()
        scheduler_task = cog.scheduler._runner_task
        cog.cog_unload()
        if task is not None:
            with contextlib.suppress(asyncio.CancelledError):
                await task
        if scheduler_task is not None:
            with contextlib.suppress(asyncio.CancelledError):
                await scheduler_task

    registered_view = cast("ReplyFeedbackView", getattr(cog.bot, "added_views", [])[0])
    for view, banned_id, expected_lines in (
        (registered_view, 555, ("banned via cog config", "-# 原因: 洗頻")),
        (ReplyFeedbackView(), 666, ("banned via live config", "-# 原因: 洗頻")),
    ):
        for custom_id in (FEEDBACK_UP_CUSTOM_ID, FEEDBACK_DOWN_CUSTOM_ID):
            click = _feedback_interaction(reply_message_id=7020, user_id=banned_id)
            await _button_by_id(view=view, custom_id=custom_id).callback(
                as_interaction(fake=click)
            )
            assert click.response.deferred is False
            assert len(click.response.sent) == 1
            rendered = _assert_v2_ephemeral_card(
                payload=click.response.sent[0], accent_color=DISCORD_RED
            )
            for expected_line in expected_lines:
                assert expected_line in rendered

    async with open_session() as session:
        rows = list((await session.execute(select(ReplyFeedbackRow))).scalars())
        denials = list(
            (await session.execute(select(AccessDenialRow).order_by(AccessDenialRow.id))).scalars()
        )
    assert rows == []
    assert [
        (row.user_id, row.surface, row.restriction, row.source_message_id, row.content)
        for row in denials
    ] == [
        (555, "feedback_button", "ban", 7020, "vote:up"),
        (555, "feedback_button", "ban", 7020, "vote:down"),
        (666, "feedback_button", "ban", 7020, "vote:up"),
        (666, "feedback_button", "ban", 7020, "vote:down"),
    ]


async def test_bystander_downvote_opens_mandatory_modal_without_writing_until_valid_submit() -> (
    None
):
    """Non-asker `👎` opens neutral modal with 0 DB writes on cancel and validates >=4 chars."""
    await _seed_turn(reply_message_id=7030, author_id=100)
    view = ReplyFeedbackView()
    up_btn = _button_by_id(view=view, custom_id=FEEDBACK_UP_CUSTOM_ID)
    down_btn = _button_by_id(view=view, custom_id=FEEDBACK_DOWN_CUSTOM_ID)

    # Missing turn -> ephemeral expiry notice without opening modal.
    missing = _feedback_interaction(reply_message_id=799999, user_id=200)
    await down_btn.callback(as_interaction(fake=missing))
    assert missing.response.opened_modal is None
    assert missing.response.sent[0]["content"] == "這則回覆已超過可評分範圍"
    assert missing.response.sent[0]["ephemeral"] is True

    # Bystander (200) first casts an upvote so we verify cancelling modal preserves prior vote.
    prior_up = _feedback_interaction(reply_message_id=7030, user_id=200, display_name="Bob")
    await up_btn.callback(as_interaction(fake=prior_up))

    # Bystander clicks `👎`: opens single-step modal with mandatory details (>= 4 chars), 0 DB write.
    click_down = _feedback_interaction(reply_message_id=7030, user_id=200, display_name="Bob")
    await down_btn.callback(as_interaction(fake=click_down))
    assert click_down.response.deferred is False
    modal = click_down.response.opened_modal
    assert isinstance(modal, DownvoteModal)
    assert modal.is_asker is False
    assert modal.title == "回饋這則回覆 (👎)"
    assert all(opt.default is False for opt in modal.reason_select.options)
    assert modal.reason_input.min_length == 4
    assert modal.reason_input.max_length == 300
    assert modal.reason_input.required is True

    # Submitting < 4 non-whitespace chars rejects ephemerally with ZERO DB write (prior up intact).
    _populate_downvote_modal(modal=modal, tag="inaccurate", details="  abc  ")
    too_short = _feedback_interaction(reply_message_id=7030, user_id=200, display_name="Bob")
    await modal.callback(as_interaction(fake=too_short))
    assert too_short.response.deferred is False
    assert too_short.response.sent[0]["content"] == "請至少填寫 4 個字的具體原因"
    assert too_short.response.sent[0]["ephemeral"] is True
    async with open_session() as session:
        still_up = await session.get(entity=ReplyFeedbackRow, ident=(7030, 200))
    assert still_up is not None
    assert still_up.vote == "up"


async def test_bystander_downvote_modal_submit_persists_logs_and_toggles_off(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Valid bystander modal submit upserts downvote + tag + reason, logs both, and re-click cancels."""
    await _seed_turn(reply_message_id=7031, author_id=100)
    logged: list[tuple[str, dict[str, object]]] = []
    monkeypatch.setattr(
        "discordbot.cogs.gen_reply.feedback_views.logfire.info",
        lambda msg, **kwargs: logged.append((msg, kwargs)),
    )
    view = ReplyFeedbackView()
    down_btn = _button_by_id(view=view, custom_id=FEEDBACK_DOWN_CUSTOM_ID)

    click_down = _feedback_interaction(reply_message_id=7031, user_id=200, display_name="Bob")
    await down_btn.callback(as_interaction(fake=click_down))
    modal = click_down.response.opened_modal
    assert isinstance(modal, DownvoteModal)
    assert modal.is_asker is False

    _populate_downvote_modal(modal=modal, tag="inaccurate", details="  程式碼有錯而且漏看圖片  ")
    valid_submit = _feedback_interaction(reply_message_id=7031, user_id=200, display_name="Bob")
    await modal.callback(as_interaction(fake=valid_submit))
    assert valid_submit.response.deferred is True
    assert valid_submit.response.deferred_ephemeral is True
    assert valid_submit.edits[-1]["content"] == (
        f"已記錄 👎（資訊錯誤：程式碼有錯而且漏看圖片）\n{FEEDBACK_POLICY_NOTE}"
    )
    confirm_view = valid_submit.edits[-1].get("view")
    assert isinstance(confirm_view, DownvoteConfirmView)
    assert any(isinstance(c, _CancelVoteButton) for c in confirm_view.children)
    async with open_session() as session:
        down_row = await session.get(entity=ReplyFeedbackRow, ident=(7031, 200))
    assert down_row is not None
    assert down_row.vote == "down"
    assert down_row.reason_tag == "inaccurate"
    assert down_row.reason_text == "程式碼有錯而且漏看圖片"
    logged_names = [name for name, _fields in logged]
    assert "gen_reply feedback" in logged_names
    assert "gen_reply feedback reason" in logged_names

    # Clicking `👎` again while already holding vote="down" clears it without reopening modal.
    toggle_off = _feedback_interaction(reply_message_id=7031, user_id=200, display_name="Bob")
    await down_btn.callback(as_interaction(fake=toggle_off))
    assert toggle_off.response.opened_modal is None
    assert toggle_off.response.deferred is True
    assert toggle_off.edits[-1]["content"] == "已取消評分"
    async with open_session() as session:
        assert await session.get(entity=ReplyFeedbackRow, ident=(7031, 200)) is None


async def test_feedback_buttons_reject_cooled_down_user_ephemerally_without_db_writes() -> None:
    """Active cooldown refuses `👍`/`👎` (and modal submits) with V2 ephemeral cards and 0 DB writes."""
    await _seed_turn(reply_message_id=7040, author_id=100)
    now = datetime.now(tz=UTC)
    await record_user_restriction(
        target_user_id=200,
        kind="cooldown",
        source="ai",
        triggered_by_user_id=200,
        guild_id=10,
        channel_id=20,
        source_message_id=6001,
        reply_message_id=7040,
        model="gemini-4-neon",
        reason="troll",
        expires_at=now + timedelta(seconds=300),
        created_at=now,
    )
    cfg = LLMConfig.model_construct(
        cooldown=CooldownConfig(enabled=True, notice="下去冷靜\n-# 還剩 {remaining}")
    )
    view = ReplyFeedbackView(config=cfg)

    for custom_id in (FEEDBACK_UP_CUSTOM_ID, FEEDBACK_DOWN_CUSTOM_ID):
        click = _feedback_interaction(reply_message_id=7040, user_id=200)
        await _button_by_id(view=view, custom_id=custom_id).callback(as_interaction(fake=click))
        assert click.response.deferred is False
        assert click.response.opened_modal is None
        assert "下去冷靜" in _assert_v2_ephemeral_card(
            payload=click.response.sent[0], accent_color=SYSTEM_WARN_COLOR
        )

    # Submitting an already-open modal after being placed on cooldown also refuses with 0 DB writes.
    modal = DownvoteModal(reply_message_id=7040, is_asker=False, config=cfg)
    _populate_downvote_modal(modal=modal, tag="other", details="這是一段超過四個字的理由")
    submit = _feedback_interaction(reply_message_id=7040, user_id=200)
    await modal.callback(as_interaction(fake=submit))
    assert submit.response.deferred is False
    assert "下去冷靜" in _assert_v2_ephemeral_card(payload=submit.response.sent[0])

    async with open_session() as session:
        rows = list((await session.execute(select(ReplyFeedbackRow))).scalars())
        denials = list(
            (await session.execute(select(AccessDenialRow).order_by(AccessDenialRow.id))).scalars()
        )
    assert rows == []
    assert [
        (row.surface, row.restriction, row.source_message_id, row.content, row.notice_sent)
        for row in denials
    ] == [
        ("feedback_button", "cooldown", 7040, "vote:up", "ephemeral"),
        ("feedback_button", "cooldown", 7040, "vote:down", "ephemeral"),
        ("feedback_button", "cooldown", 7040, "vote:down", "ephemeral"),
    ]
    assert all(row.remaining_seconds is not None and row.remaining_seconds > 0 for row in denials)


async def test_feedback_button_denial_acks_interaction_before_recording(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Blocked feedback button presses always send the ephemeral refusal before SQLite auditing."""
    events: list[str] = []

    async def _record_spy(**_kwargs: object) -> int:
        events.append("record")
        return 1

    monkeypatch.setattr(
        "discordbot.cogs.gen_reply.feedback_views.record_access_denial", _record_spy
    )
    await record_user_restriction(
        target_user_id=200, kind="ban", source="operator", reason="洗頻", expires_at=None
    )
    cfg = LLMConfig.model_construct(banned_user_notice="nope")
    view = ReplyFeedbackView(config=cfg)
    click = _feedback_interaction(reply_message_id=7041, user_id=200)
    original_send = click.response.send_message

    async def _ack_spy(**kwargs: Unpack[DiscordPayload]) -> None:
        events.append("ack")
        await original_send(**kwargs)

    monkeypatch.setattr(click.response, "send_message", _ack_spy)

    await _button_by_id(view=view, custom_id=FEEDBACK_UP_CUSTOM_ID).callback(
        as_interaction(fake=click)
    )
    # order-contract: Discord interaction ack must precede SQLite audit write.
    assert events == ["ack", "record"]


async def test_feedback_button_spam_triggers_cooldown_acks_before_write_and_exempts_owner(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """7th click in 60s acks ephemerally before persisting cooldown with 0 vote write; owner is exempt."""
    await _seed_turn(reply_message_id=7050, author_id=100)
    await _seed_turn(reply_message_id=7051, author_id=100)
    now = 5000.0
    monkeypatch.setattr("discordbot.utils.ai_ban.monotonic", lambda: now)

    owner_id = 999
    bot = _cog().bot
    monkeypatch.setattr(bot, "owner_id", owner_id, raising=False)
    cfg = LLMConfig.model_construct(
        cooldown=CooldownConfig(
            enabled=True,
            button_spam_seconds=900,
            notice="冷靜冷靜\n\n-# 原因: {reason}\n-# 還剩 {remaining}",
        )
    )
    view = ReplyFeedbackView(config=cfg, bot=bot)
    up_btn = _button_by_id(view=view, custom_id=FEEDBACK_UP_CUSTOM_ID)

    # First 6 clicks succeed normally (alternating toggle on/off leaves 0 vote after click 6).
    for i in range(6):
        now = 5000.0 + i
        click = _feedback_interaction(reply_message_id=7050, user_id=100)
        await up_btn.callback(as_interaction(fake=click))
        assert click.response.deferred is True

    # 7th click triggers button-spam cooldown: acks BEFORE persisting, skips vote write on 7051.
    events: list[str] = []
    original_persist = persist_button_spam_cooldown

    async def _persist_spy(**kwargs: Any) -> None:  # noqa: ANN401 -- test spy forwarding kwargs
        events.append("persist")
        await original_persist(**kwargs)

    monkeypatch.setattr(
        "discordbot.cogs.gen_reply.feedback_views.persist_button_spam_cooldown", _persist_spy
    )

    now = 5010.0
    seventh = _feedback_interaction(reply_message_id=7051, user_id=100)
    original_send = seventh.response.send_message

    async def _ack_spy(**kwargs: Unpack[DiscordPayload]) -> None:
        events.append("ack")
        await original_send(**kwargs)

    monkeypatch.setattr(seventh.response, "send_message", _ack_spy)
    await up_btn.callback(as_interaction(fake=seventh))

    # order-contract: Discord ephemeral V2 ack must precede SQLite cooldown and audit writes.
    assert events == ["ack", "persist"]
    assert seventh.response.deferred is False
    spam_text = _assert_v2_ephemeral_card(
        payload=seventh.response.sent[0], accent_color=SYSTEM_WARN_COLOR
    )
    assert BUTTON_SPAM_COOLDOWN_REASON in spam_text
    assert "15 分" in spam_text

    active = await get_active_restriction(user_id=100)
    assert active is not None
    assert (active.kind, active.source, active.reason, active.source_message_id) == (
        "cooldown",
        "button_spam",
        BUTTON_SPAM_COOLDOWN_REASON,
        7051,
    )
    async with open_session() as session:
        assert await session.get(entity=ReplyFeedbackRow, ident=(7051, 100)) is None
        denials = list((await session.execute(select(AccessDenialRow))).scalars())
    assert len(denials) == 1
    assert (denials[0].restriction, denials[0].surface, denials[0].remaining_seconds) == (
        "cooldown",
        "feedback_button",
        900,
    )

    # Owner can click 8 times in 60s and never triggers button-spam cooldown.
    for i in range(8):
        now = 5020.0 + i
        owner_click = _feedback_interaction(reply_message_id=7050, user_id=owner_id)
        await up_btn.callback(as_interaction(fake=owner_click))
        assert owner_click.response.deferred is True
    assert await get_active_restriction(user_id=owner_id) is None
