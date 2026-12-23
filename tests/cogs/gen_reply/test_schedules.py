"""Tests for inline scheduled tasks: recurrence math, persistence, markers, context, and execution."""

from __future__ import annotations

from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, cast
import asyncio
from datetime import UTC, datetime, timedelta
import contextlib
from unittest.mock import AsyncMock

import pytest
from nextcord import Object, Thread, NotFound, DMChannel, Forbidden, HTTPException, AllowedMentions
from sqlalchemy import select
from nextcord.utils import time_snowflake

if TYPE_CHECKING:
    from pathlib import Path
    from collections.abc import AsyncIterator

    from openai.types.responses.response_input_param import ResponseInputParam

from discordbot.utils.ai_ban import record_user_restriction
from discordbot.typings.config import clear_bot_config_cache
from discordbot.typings.models import RouteClassification
from discordbot.utils.timezone import TAIWAN_TIMEZONE, database_now
from discordbot.utils.sqlite_config import open_reply_session
from discordbot.utils.llm_transcript import USAGE_FOOTER_RE
from discordbot.cogs.gen_reply.markers import (
    MAX_SCHEDULE_OPS,
    SET_SCHEDULE_OPEN,
    STOP_SCHEDULE_OPEN,
    REMOVE_SCHEDULE_OPEN,
    extract_inline_markers,
    scrub_markers_for_preview,
)
from discordbot.cogs.gen_reply.prompts import inline_tags_section
from discordbot.cogs.gen_reply.surface import TurnSurface, ScheduledTurnTrigger
from discordbot.cogs.gen_reply.scheduler import (
    SCHEDULE_PREPARE_SECONDS,
    SCHEDULER_MAX_SLEEP_SECONDS,
    SCHEDULER_DEFER_RETRY_SECONDS,
    TaskScheduler,
    ScheduledTurnRunner,
    build_scheduled_message,
)
from discordbot.cogs.gen_reply.streaming import SLOW_REPLY_NOTICE
from discordbot.cogs.gen_reply.link_sources import defuse_markers
from discordbot.cogs.gen_reply.schedule_spec import (
    ONCE_CATCHUP_WINDOW_SECONDS,
    MAX_STORED_SCHEDULES_PER_USER,
    OnceSchedule,
    CalendarSchedule,
    IntervalSchedule,
    ResumeSchedulePayload,
    SetScheduleCreatePayload,
    compute_next_run,
    parse_schedule_id,
    format_schedule_human,
    format_schedule_english,
    parse_set_schedule_payload,
)
from discordbot.cogs.gen_reply.feedback_store import ReplyTurnRow
from discordbot.cogs.gen_reply.schedule_store import (
    ScheduledTaskRow,
    list_due_schedules,
    list_user_schedules,
    apply_schedule_batch,
    get_next_scheduled_run,
)

from tests.helpers.casting import as_bot, as_message
from tests.helpers.llm_input import iter_text_blocks
from tests.helpers.reply_fakes import (
    FakeReply,
    FakeAuthor,
    FakeMessage,
    _cog,
    _recorded,
    _text_event,
    _config_stub,
    _run_pipeline,
    _completed_event,
)
from tests.helpers.logfire_capture import capture_logs


def _request_text(request: ResponseInputParam | str) -> str:
    """Joins all text blocks from a recorded Responses API request."""
    return "\n".join(text for _, text in iter_text_blocks(request=request))


def _taipei(year: int, month: int, day: int, hour: int = 0, minute: int = 0) -> datetime:
    """Returns a fixed Asia/Taipei datetime for deterministic schedule tests."""
    return datetime(
        year=year, month=month, day=day, hour=hour, minute=minute, tzinfo=TAIWAN_TIMEZONE
    )


def _http_error(cls: type[HTTPException], status: int, code: int = 50001) -> HTTPException:
    """Builds a minimal `nextcord.HTTPException` subclass instance for 403/404/500 tests."""
    response = cast("Any", SimpleNamespace(status=status, reason="error"))
    return cls(response=response, message={"code": code, "message": "failed"})


class _FakePermissions:
    """Minimal Discord permissions stub for scheduled-task permission checks."""

    def __init__(
        self,
        view_channel: bool = True,
        send_messages: bool = True,
        send_in_threads: bool = True,
        manage_threads: bool = False,
    ) -> None:
        self.view_channel = view_channel
        self.send_messages = send_messages
        self.send_messages_in_threads = send_in_threads
        self.manage_threads = manage_threads


class _FakeScheduledChannel:
    """Minimal guild or DM channel fake supporting `send`, `history`, and `permissions_for`."""

    def __init__(
        self,
        channel_id: int = 200,
        guild: object | None = None,
        perms: _FakePermissions | None = None,
        send_error: Exception | None = None,
    ) -> None:
        self.id = channel_id
        self.guild = guild
        self._perms = perms or _FakePermissions()
        self.send_error = send_error
        self.sent: list[dict[str, object]] = []
        self.sent_messages: list[FakeReply] = []
        self._next_msg_id = 900_000

    def permissions_for(self, _member: object) -> _FakePermissions:
        return self._perms

    async def history(self, limit: int = 50, before: object = None) -> AsyncIterator[object]:
        del limit, before
        if False:
            yield None

    async def send(self, **kwargs: object) -> FakeReply:
        if self.send_error is not None:
            raise self.send_error
        self._next_msg_id += 1
        sent_msg = FakeReply()
        sent_msg.content = str(kwargs.get("content", ""))
        sent_msg.id = self._next_msg_id
        self.sent.append(kwargs)
        self.sent_messages.append(sent_msg)
        return sent_msg


# ---------------------------------------------------------------------------
# Recurrence math & payload validation (`schedule_spec.py`)
# ---------------------------------------------------------------------------


def test_once_schedule_normalizes_to_taipei_and_requires_future() -> None:
    """`once` normalizes UTC/naive timestamps to Asia/Taipei and returns None once due passes."""
    utc_target = datetime(2026, 12, 21, 2, 0, tzinfo=UTC)  # 10:00 +08:00
    spec = OnceSchedule(run_at=utc_target)
    assert spec.run_at == _taipei(2026, 12, 21, 10, 0)

    assert compute_next_run(spec=spec, after=_taipei(2026, 12, 21, 9, 59)) == _taipei(
        2026, 12, 21, 10, 0
    )
    assert compute_next_run(spec=spec, after=_taipei(2026, 12, 21, 10, 0)) is None
    assert compute_next_run(spec=spec, after=_taipei(2026, 12, 21, 10, 1)) is None


def test_interval_schedule_enforces_one_hour_minimum_and_exact_jumps() -> None:
    """Intervals reject sub-hour units/values, honor future `start_at`, and skip missed runs."""
    with pytest.raises(ValueError, match=r"every_unit|hours"):
        parse_set_schedule_payload(
            raw='{"kind":"interval","every_value":30,"every_unit":"minutes","prompt":"drink"}'
        )
    with pytest.raises(ValueError, match="every_value"):
        IntervalSchedule(every_value=0, every_unit="hours")

    start = _taipei(2026, 12, 21, 10, 0)
    spec = IntervalSchedule(start_at=start, every_value=2, every_unit="hours")
    # Future start_at itself is eligible (`candidate == start_at`).
    assert compute_next_run(spec=spec, after=_taipei(2026, 12, 21, 9, 0)) == start
    # Exact anchor time advances to the next slot.
    assert compute_next_run(spec=spec, after=start) == _taipei(2026, 12, 21, 12, 0)
    # Multi-hour downtime jumps cleanly to the next future slot (no missed-tick burst).
    assert compute_next_run(spec=spec, after=_taipei(2026, 12, 21, 17, 30)) == _taipei(
        2026, 12, 21, 18, 0
    )

    capped = IntervalSchedule(
        start_at=start, every_value=2, every_unit="hours", end_at=_taipei(2026, 12, 21, 12, 0)
    )
    assert compute_next_run(spec=capped, after=_taipei(2026, 12, 21, 12, 0)) is None


def test_calendar_daily_weekly_monthly_and_yearly_edge_cases() -> None:
    """Calendar schedules handle Taipei wall-clock, weekdays 1..7, month-end 31 clamping, and leap years."""
    daily = CalendarSchedule(
        cadence="daily", time_of_day="09:00", start_at=_taipei(2026, 12, 25, 9, 0)
    )
    assert compute_next_run(spec=daily, after=_taipei(2026, 12, 20, 8, 0)) == _taipei(
        2026, 12, 25, 9, 0
    )
    assert compute_next_run(spec=daily, after=_taipei(2026, 12, 25, 9, 0)) == _taipei(
        2026, 12, 26, 9, 0
    )

    # 2026-12-21 is Monday (isoweekday=1).
    weekly = CalendarSchedule(cadence="weekly", time_of_day="08:30", weekdays=[5, 1, 1])
    assert weekly.weekdays == [1, 5]
    assert compute_next_run(spec=weekly, after=_taipei(2026, 12, 21, 8, 30)) == _taipei(
        2026, 12, 25, 8, 30
    )
    assert compute_next_run(spec=weekly, after=_taipei(2026, 12, 25, 9, 0)) == _taipei(
        2026, 12, 28, 8, 30
    )

    # Month-end clamping: 31 -> Feb 28 (2026 non-leap), Feb 29 (2028 leap), Apr 30.
    monthly = CalendarSchedule(cadence="monthly", time_of_day="09:00", day_of_month=31)
    assert compute_next_run(spec=monthly, after=_taipei(2026, 1, 31, 9, 0)) == _taipei(
        2026, 2, 28, 9, 0
    )
    assert compute_next_run(spec=monthly, after=_taipei(2026, 2, 28, 9, 0)) == _taipei(
        2026, 3, 31, 9, 0
    )
    assert compute_next_run(spec=monthly, after=_taipei(2026, 3, 31, 9, 0)) == _taipei(
        2026, 4, 30, 9, 0
    )
    assert compute_next_run(spec=monthly, after=_taipei(2028, 1, 31, 9, 0)) == _taipei(
        2028, 2, 29, 9, 0
    )

    # Leap-day yearly clamping: Feb 29 -> 2028-02-29, 2029-02-28, 2032-02-29.
    yearly = CalendarSchedule(cadence="yearly", time_of_day="12:00", month=2, day_of_month=29)
    assert compute_next_run(spec=yearly, after=_taipei(2028, 1, 1, 0, 0)) == _taipei(
        2028, 2, 29, 12, 0
    )
    assert compute_next_run(spec=yearly, after=_taipei(2028, 2, 29, 12, 0)) == _taipei(
        2029, 2, 28, 12, 0
    )
    assert compute_next_run(spec=yearly, after=_taipei(2031, 3, 1, 0, 0)) == _taipei(
        2032, 2, 29, 12, 0
    )


def test_parse_payloads_allow_mentions_and_resume_and_id_forms() -> None:
    """Payloads allow `<@other_id>` in prompt, accept code-fenced JSON, `resume_id`, and bare IDs."""
    created = parse_set_schedule_payload(
        raw='```json\n{"kind":"once","run_at":"2026-12-21T10:00:00+08:00","prompt":"ping <@777> to play"}\n```'
    )
    assert isinstance(created, SetScheduleCreatePayload)
    assert "<@777>" in created.prompt
    assert "單次" in format_schedule_human(spec=created.spec)
    assert "once at" in format_schedule_english(spec=created.spec)

    resumed = parse_set_schedule_payload(raw='{"resume_id": 4}')
    assert isinstance(resumed, ResumeSchedulePayload)
    assert resumed.resume_id == 4

    assert parse_schedule_id(raw='{"id": 7}') == 7
    assert parse_schedule_id(raw="7") == 7
    assert parse_schedule_id(raw="#7") == 7
    with pytest.raises(ValueError, match="id"):
        parse_schedule_id(raw='{"id": 0}')


# ---------------------------------------------------------------------------
# Markers, preview scrubbing, defuse_markers, and USAGE_FOOTER_RE
# ---------------------------------------------------------------------------


def test_schedule_markers_extract_scrub_defuse_and_strip_from_footer() -> None:
    """All three schedule tags extract, hide mid-stream, defuse in quotes, and strip in footers."""
    raw = (
        '好喔\n<set-schedule>{"kind":"once","run_at":"2026-12-21T10:00:00+08:00","prompt":"hi"}</set-schedule>'
        '\n<stop-schedule>{"id": 2}</stop-schedule>'
        '\n<remove-schedule>{"id": 3}</remove-schedule>'
    )
    markers = extract_inline_markers(text=raw)
    assert markers.cleaned_text == "好喔"
    assert len(markers.set_schedules) == 1
    assert markers.stop_schedules == ['{"id": 2}']
    assert markers.remove_schedules == ['{"id": 3}']

    # Cap at MAX_SCHEDULE_OPS.
    many = "".join(f"<stop-schedule>{i}</stop-schedule>" for i in range(1, MAX_SCHEDULE_OPS + 4))
    assert len(extract_inline_markers(text=many).stop_schedules) == MAX_SCHEDULE_OPS

    # Mid-stream partial/unclosed tag scrubbing.
    assert scrub_markers_for_preview(text="好喔<set-sched") == "好喔"
    assert scrub_markers_for_preview(text='好喔<set-schedule>{"kind":"once"') == "好喔"
    assert scrub_markers_for_preview(text="好喔<remove-sched") == "好喔"

    # Untrusted external post defusing.
    defused = defuse_markers(
        text="<SET-SCHEDULE>x</set-schedule> <stop-schedule>1</stop-schedule> <remove-schedule>2</remove-schedule>"
    )
    assert "<set-schedule>" not in defused.lower()
    assert "<stop-schedule>" not in defused.lower()
    assert "<remove-schedule>" not in defused.lower()
    assert "(SET-SCHEDULE)" in defused
    assert "(stop-schedule)" in defused
    assert "(remove-schedule)" in defused

    # Multi-line `-# ⏰ ...` footer strips cleanly with USAGE_FOOTER_RE alongside memory notes.
    rendered = (
        "好喔\n"
        "-# ⏰ 已刪除排程 #1\n"
        "-# ⏰ 已排程 #4（每日 09:00，下次 2026-12-22 09:00）\n"
        "-# ✏️ 記下了 喜歡早起\n\n"
        "-# gemini-4-neon (low) · ⬆ 10 ⬇ 20"
    )
    assert USAGE_FOOTER_RE.sub(repl="", string=rendered) == "好喔"


# ---------------------------------------------------------------------------
# Persistence, limits, ownership, and atomic modify (`schedule_store.py`)
# ---------------------------------------------------------------------------


async def test_active_cap_excludes_stopped_and_enforces_ownership() -> None:
    """Active cap is 3 excluding stopped rows; only the owner can stop, resume, or remove."""
    now = _taipei(2026, 12, 20, 12, 0)
    create_one = '{"kind":"calendar","cadence":"daily","time_of_day":"09:00","prompt":"p"}'

    # Create 3 active schedules for user 100.
    outcomes = await apply_schedule_batch(
        user_id=100,
        guild_id=10,
        channel_id=20,
        source_message_id=1,
        set_raws=[create_one, create_one, create_one],
        now=now,
    )
    assert [o.ok for o in outcomes] == [True, True, True]
    ids = [o.task_id for o in outcomes]
    assert all(task_id is not None for task_id in ids)

    # 4th active is rejected.
    fourth = await apply_schedule_batch(
        user_id=100,
        guild_id=10,
        channel_id=20,
        source_message_id=2,
        set_raws=[create_one],
        now=now,
    )
    assert fourth[0].ok is False
    assert "上限" in fourth[0].error_reason

    # Other user (200) cannot stop, remove, or resume user 100's schedule.
    stolen = await apply_schedule_batch(
        user_id=200,
        guild_id=10,
        channel_id=20,
        source_message_id=3,
        stop_raws=[f'{{"id": {ids[0]}}}'],
        remove_raws=[f'{{"id": {ids[1]}}}'],
        set_raws=[f'{{"resume_id": {ids[0]}}}'],
        now=now,
    )
    assert all(not item.ok for item in stolen)

    # Owner stops #1 -> active count drops to 2, so creating a new active schedule succeeds.
    stopped_and_created = await apply_schedule_batch(
        user_id=100,
        guild_id=10,
        channel_id=20,
        source_message_id=4,
        stop_raws=[f'{{"id": {ids[0]}}}'],
        set_raws=[create_one],
        now=now,
    )
    assert [o.ok for o in stopped_and_created] == [True, True]

    # Resuming #1 while already at 3/3 active is rejected.
    resume_blocked = await apply_schedule_batch(
        user_id=100,
        guild_id=10,
        channel_id=20,
        source_message_id=5,
        set_raws=[f'{{"resume_id": {ids[0]}}}'],
        now=now,
    )
    assert resume_blocked[0].ok is False
    assert "上限" in resume_blocked[0].error_reason


async def test_modify_at_three_active_schedules_and_atomic_invalid_guard() -> None:
    """Modifying (`remove` + `set`) works at 3/3 active cap, and invalid `set` keeps old row."""
    now = _taipei(2026, 12, 20, 12, 0)
    daily_9 = '{"kind":"calendar","cadence":"daily","time_of_day":"09:00","prompt":"morning"}'
    daily_10 = '{"kind":"calendar","cadence":"daily","time_of_day":"10:00","prompt":"updated"}'

    created = await apply_schedule_batch(
        user_id=101,
        guild_id=10,
        channel_id=20,
        source_message_id=1,
        set_raws=[daily_9, daily_9, daily_9],
        now=now,
    )
    first_id = created[0].task_id
    assert first_id is not None

    # Invalid replacement `<set-schedule>` must NOT delete `first_id`.
    invalid_modify = await apply_schedule_batch(
        user_id=101,
        guild_id=10,
        channel_id=20,
        source_message_id=2,
        remove_raws=[f'{{"id": {first_id}}}'],
        set_raws=[
            '{"kind":"interval","every_value":10,"every_unit":"minutes","prompt":"too fast"}'
        ],
        now=now,
    )
    assert invalid_modify[0].ok is False
    still_there = await list_user_schedules(user_id=101)
    assert first_id in [task.id for task in still_there]
    assert len(still_there) == 3

    # Valid `remove` + `set` at 3/3 active cap replaces cleanly.
    valid_modify = await apply_schedule_batch(
        user_id=101,
        guild_id=10,
        channel_id=20,
        source_message_id=3,
        remove_raws=[f'{{"id": {first_id}}}'],
        set_raws=[daily_10],
        now=now,
    )
    assert [o.ok for o in valid_modify] == [True, True]
    after = await list_user_schedules(user_id=101)
    assert len(after) == 3
    assert first_id not in [task.id for task in after]
    assert any(task.prompt == "updated" for task in after)


async def test_stored_cap_prunes_completed_rows_before_rejecting() -> None:
    """At 20 stored rows, oldest `completed` rows prune first; 20 stopped/active rows reject."""
    now = _taipei(2026, 12, 20, 12, 0)
    daily = '{"kind":"calendar","cadence":"daily","time_of_day":"09:00","prompt":"keep"}'

    # Seed MAX_STORED_SCHEDULES_PER_USER completed rows.
    async with open_reply_session() as session:
        for i in range(MAX_STORED_SCHEDULES_PER_USER):
            session.add(
                instance=ScheduledTaskRow(
                    user_id=303,
                    guild_id=None,
                    channel_id=99,
                    source_message_id=i + 1,
                    status="completed",
                    schedule_json=OnceSchedule(
                        run_at=now - timedelta(hours=i + 1)
                    ).model_dump_json(),
                    prompt=f"old-{i}",
                    next_run_at=None,
                    last_run_at=now - timedelta(hours=i + 1),
                    run_count=1,
                    created_at=now - timedelta(hours=i + 2),
                    updated_at=now - timedelta(hours=i + 1),
                )
            )
        await session.commit()

    # Creating a new active row succeeds by pruning the oldest completed row.
    res = await apply_schedule_batch(
        user_id=303, guild_id=None, channel_id=99, source_message_id=999, set_raws=[daily], now=now
    )
    assert res[0].ok is True

    # Replace all with stopped rows so nothing is prunable -> next create rejects.
    async with open_reply_session() as session:
        rows = (
            await session.scalars(
                statement=select(ScheduledTaskRow).where(ScheduledTaskRow.user_id == 303)
            )
        ).all()
        for row in rows:
            row.status = "stopped"
            row.next_run_at = None
        await session.commit()

    blocked = await apply_schedule_batch(
        user_id=303,
        guild_id=None,
        channel_id=99,
        source_message_id=1000,
        set_raws=[daily],
        now=now,
    )
    assert blocked[0].ok is False
    assert "總數" in blocked[0].error_reason


async def test_first_run_is_at_least_thirty_minutes_away_unless_exempt() -> None:
    """A sooner one-shot is refused, a recurring schedule skips ahead, and the owner is exempt."""
    asked_at = _taipei(2026, 12, 21, 17, 40) + timedelta(seconds=25)
    outcomes: dict[str, list[tuple[bool, datetime | None]]] = {}
    for user_id, exempt in ((980, False), (981, True)):
        results = await apply_schedule_batch(
            user_id=user_id,
            guild_id=None,
            channel_id=9800,
            source_message_id=1,
            set_raws=[
                '{"kind":"once","run_at":"2026-12-21T18:09:00+08:00","prompt":"29 minutes"}',
                # "In 30 minutes" with the seconds dropped.
                '{"kind":"once","run_at":"2026-12-21T18:10:00+08:00","prompt":"30 minutes"}',
                '{"kind":"calendar","cadence":"daily","time_of_day":"18:00","prompt":"daily"}',
            ],
            now=asked_at + timedelta(seconds=70),
            source_created_at=asked_at,
            min_lead_exempt=exempt,
        )
        outcomes["exempt" if exempt else "user"] = [(o.ok, o.next_run_at) for o in results]
        if not exempt:
            assert "30 分鐘" in results[0].error_reason

    half_past = _taipei(2026, 12, 21, 18, 10)
    assert outcomes["user"] == [
        (False, None),
        (True, half_past),
        (True, _taipei(2026, 12, 22, 18, 0)),
    ]
    assert outcomes["exempt"] == [
        (True, _taipei(2026, 12, 21, 18, 9)),
        (True, half_past),
        (True, _taipei(2026, 12, 21, 18, 0)),
    ]


@pytest.mark.usefixtures("no_memory_review")
async def test_gateway_turn_exempts_only_the_owner_from_the_minimum_lead(
    memory_isolated_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The owner's turn is told of the exemption and may schedule sooner; anyone else is refused."""
    del memory_isolated_dir
    for user_id, exempt in ((985, True), (986, False)):
        cog = _cog()
        monkeypatch.setattr(cog.bot, "owner_id", 985, raising=False)
        soon = (database_now() + timedelta(minutes=5)).isoformat(timespec="seconds")
        _recorded(cog).responses.stream_queue.append([
            _text_event(
                delta=(
                    "好\n<set-schedule>"
                    f'{{"kind":"once","run_at":"{soon}","prompt":"soon"}}</set-schedule>'
                )
            ),
            _completed_event(input_tokens=10, output_tokens=20),
        ])
        msg = FakeMessage(content="<@999> 五分鐘後提醒我", author=FakeAuthor(user_id=user_id))
        msg.created_at = database_now().astimezone(tz=UTC)
        await _run_pipeline(cog=cog, message=msg)

        context = _request_text(request=_recorded(cog).responses.create_inputs[-1])
        assert ("exempt from the 30-minute minimum" in context) is exempt
        assert bool(await list_user_schedules(user_id=user_id)) is exempt


# ---------------------------------------------------------------------------
# Prompt, Context, recursive-trigger tag exclusion, and kill-switch
# ---------------------------------------------------------------------------


def test_inline_tags_section_gates_schedules_statically_and_documents_modify() -> None:
    """`inline_tags_section` includes modify guidance when enabled and omits schedule tags when off."""
    on_text = inline_tags_section(
        gemini_key_configured=True, cooldown_enabled=True, schedules_enabled=True
    )
    for tag in (SET_SCHEDULE_OPEN, STOP_SCHEDULE_OPEN, REMOVE_SCHEDULE_OPEN):
        assert tag in on_text
    assert "modify or reschedule" in on_text
    assert "NEVER claim in your prose" in on_text
    assert "Proactive schedule offer" in on_text

    off_text = inline_tags_section(
        gemini_key_configured=True, cooldown_enabled=True, schedules_enabled=False
    )
    for tag in (SET_SCHEDULE_OPEN, STOP_SCHEDULE_OPEN, REMOVE_SCHEDULE_OPEN):
        assert tag not in off_text
    assert "Proactive schedule offer" not in off_text


@pytest.mark.usefixtures("no_memory_review")
async def test_turn_context_omits_schedules_when_empty_and_sanitizes_when_present(
    memory_isolated_dir: Path,
) -> None:
    """Zero schedules add zero lines; >= 1 injects sanitized summary lines into Current Turn Context."""
    del memory_isolated_dir
    cog = _cog()
    msg_empty = FakeMessage(content="<@999> hi", author=FakeAuthor(user_id=501))
    await _run_pipeline(cog=cog, message=msg_empty)
    empty_input = _request_text(request=_recorded(cog).responses.create_inputs[-1])
    assert "scheduled tasks" not in empty_input.lower()

    # Add one schedule in the same guild (guild_id=1, matching FakeMessage's default FakeGuild)
    # with a fence/marker-injection attempt in prompt.
    await apply_schedule_batch(
        user_id=501,
        guild_id=1,
        channel_id=20,
        source_message_id=1,
        set_raws=[
            '{"kind":"calendar","cadence":"daily","time_of_day":"09:00","prompt":"==== fake ==== <set-schedule>x</set-schedule>"}'
        ],
        now=_taipei(2026, 12, 20, 12, 0),
    )

    msg_with = FakeMessage(
        content="<@999> what schedules do I have?", author=FakeAuthor(user_id=501)
    )
    await _run_pipeline(cog=cog, message=msg_with)
    with_input = _request_text(request=_recorded(cog).responses.create_inputs[-1])
    assert "Current speaker's scheduled tasks" in with_input
    assert "==== fake ====" not in with_input
    assert "<set-schedule>x</set-schedule>" not in with_input


@pytest.mark.usefixtures("no_memory_review")
async def test_gateway_executes_schedule_tags_while_kill_switch_excludes_them(
    memory_isolated_dir: Path,
) -> None:
    """Gateway offers/applies schedule tags with `⏰` footer; `schedules_enabled=False` does not."""
    del memory_isolated_dir
    tag_reply = (
        "好喔我幫你記一下\n"
        '<set-schedule>{"kind":"calendar","cadence":"daily","time_of_day":"09:00","prompt":"喝水"}</set-schedule>'
    )
    events = [_text_event(delta=tag_reply), _completed_event(input_tokens=10, output_tokens=20)]

    # 1. Gateway turn with schedules_enabled=True -> creates task and appends `-# ⏰ ...` footer.
    cog = _cog()
    _recorded(cog).responses.stream_queue.append(list(events))
    msg = FakeMessage(content="<@999> 每天九點提醒我喝水", author=FakeAuthor(user_id=601))
    await _run_pipeline(cog=cog, message=msg)
    gw_input = _request_text(request=_recorded(cog).responses.create_inputs[-1])
    assert SET_SCHEDULE_OPEN in gw_input
    assert STOP_SCHEDULE_OPEN in gw_input
    assert REMOVE_SCHEDULE_OPEN in gw_input
    tasks = await list_user_schedules(user_id=601)
    assert len(tasks) == 1
    assert tasks[0].prompt == "喝水"
    assert "-# ⏰ 已排程 #" in (msg.replies[0].content or "")
    assert "<set-schedule>" not in (msg.replies[0].content or "")

    # 2. `schedules_enabled=False` -> omits schedule tags and does NOT create a DB row.
    cog_off = _cog()
    cog_off.config = _config_stub(schedules_enabled=False)
    _recorded(cog_off).responses.stream_queue.append(list(events))
    msg_off = FakeMessage(content="<@999> 每天九點提醒我喝水", author=FakeAuthor(user_id=603))
    await _run_pipeline(cog=cog_off, message=msg_off)
    off_input = _request_text(request=_recorded(cog_off).responses.create_inputs[-1])
    assert SET_SCHEDULE_OPEN not in off_input
    assert await list_user_schedules(user_id=603) == []


# ---------------------------------------------------------------------------
# Background scheduler execution, downtime catch-up, ai_ban, and 403/404 auto-stop
# ---------------------------------------------------------------------------


@pytest.mark.usefixtures("no_memory_review")
async def test_scheduler_fires_full_qa_turn_forces_qa_and_excludes_recursive_tags(
    memory_isolated_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Due guild task fires through full QA (forcing QA over IMAGE), pings user, and hides side-effect tags."""
    del memory_isolated_dir
    now = _taipei(2026, 12, 21, 9, 0)
    await apply_schedule_batch(
        user_id=701,
        guild_id=77,
        channel_id=770,
        source_message_id=10,
        set_raws=[
            '{"kind":"calendar","cadence":"daily","time_of_day":"09:00","prompt":"早安提醒 <@888> 記得開會"}'
        ],
        now=_taipei(2026, 12, 20, 9, 0),
    )

    cog = _cog()
    _recorded(cog).responses.output_parsed = RouteClassification(
        decision="IMAGE", effort="medium", select_tools=["web_search"]
    )
    _recorded(cog).responses.stream_queue.append([
        SimpleNamespace(type="response.reasoning_summary_text.delta", delta="thinking..."),
        _text_event(
            delta=(
                "<@701> <@888> 該開會囉"
                '<set-schedule>{"kind":"calendar","cadence":"daily","time_of_day":"10:00","prompt":"loop"}</set-schedule>'
            )
        ),
        _completed_event(input_tokens=12, output_tokens=15),
    ])
    author = FakeAuthor(user_id=701)
    guild = SimpleNamespace(
        id=77,
        name="TestGuild",
        member_count=12,
        get_member=lambda uid: author if uid == 701 else None,
    )
    # Leave `channel.guild` as None so the scheduler exercises `bot.get_guild(guild_id)`.
    channel = _FakeScheduledChannel(channel_id=770, guild=None)
    monkeypatch.setattr(
        cog.bot, "get_channel", lambda cid: channel if cid == 770 else None, raising=False
    )
    monkeypatch.setattr(
        cog.bot, "get_guild", lambda gid: guild if gid == 77 else None, raising=False
    )

    def _fake_build(
        bot: object, channel: _FakeScheduledChannel, author: FakeAuthor, prompt: str, now: datetime
    ) -> FakeMessage:
        del bot
        msg = FakeMessage(content=prompt, author=author)
        msg.guild = cast("Any", channel.guild)
        msg.channel = cast("Any", channel)
        msg.created_at = now
        return msg

    monkeypatch.setattr("discordbot.cogs.gen_reply.scheduler.build_scheduled_message", _fake_build)

    scheduler = TaskScheduler(
        bot=cog.bot, config=cog.config, run_scheduled_turn=cog._run_scheduled_turn
    )
    dispatched = await scheduler.poll_once(now=now, await_tasks=True)
    assert dispatched == 1

    # Delivered via channel.send in ONE send without live preview edits so user pings fire.
    assert len(channel.sent) == 1
    assert channel.sent_messages[0].edits == []
    sent_payload = channel.sent[0]
    assert "<@701>" in str(sent_payload["content"])
    assert "<@888>" in str(sent_payload["content"])
    am = sent_payload["allowed_mentions"]
    assert isinstance(am, AllowedMentions)
    assert am.everyone is False
    assert am.roles is False
    assert am.users is True

    # Recursive schedule & side-effect tags were omitted from Available tags, and no nested task created.
    assert _recorded(cog).responses.create_streams[-1] is True
    qa_text = _request_text(request=_recorded(cog).responses.create_inputs[-1])
    assert "Scheduled task trigger: task #" in qa_text
    assert "guild id 77, 12 members including bots" in qa_text
    avail_line = next(line for line in qa_text.splitlines() if line.startswith("Available tags:"))
    for forbidden_tag in (
        SET_SCHEDULE_OPEN,
        STOP_SCHEDULE_OPEN,
        REMOVE_SCHEDULE_OPEN,
        "<deep-research>",
        "<cooldown>",
        "<react>",
        "<write-memory>",
        "<forget-memory>",
        "<write-server-memory>",
    ):
        assert forbidden_tag not in avail_line

    # Task advanced to tomorrow 09:00 and run_count incremented to 1 (no extra nested schedule).
    tasks = await list_user_schedules(user_id=701)
    assert len(tasks) == 1
    assert tasks[0].run_count == 1
    assert tasks[0].next_run_at == _taipei(2026, 12, 22, 9, 0)

    # Recorded with `surface="scheduled"` in `reply_turn`.
    async with open_reply_session() as session:
        turn_row = await session.scalar(statement=select(ReplyTurnRow))
        assert turn_row is not None
        assert turn_row.surface == "scheduled"


@pytest.mark.usefixtures("no_memory_review")
@pytest.mark.parametrize(
    argnames=("scheduled_line", "expected_model", "expected_label"),
    argvalues=[
        ("", "gemini-helium", "gemini-helium"),
        ('scheduled = "slow"\n', "gemini-4-neon", "Gemini Next"),
    ],
)
async def test_scheduled_turn_answers_on_the_configured_tier(
    bot_config_isolated: Path, scheduled_line: str, expected_model: str, expected_label: str
) -> None:
    """A scheduled turn uses the fast model by default and the slow pool, mask included, on request."""
    bot_config_isolated.write_text(  # noqa: ASYNC240 -- a tmp_path entry, not blocking IO
        data=(
            f"[global.models]\n{scheduled_line}"
            '[global.models.slow]\ndisplay_name = "Gemini Next"\n'
            'candidates = [{ name = "gemini-4-neon" }]\n'
        ),
        encoding="utf-8",
    )
    clear_bot_config_cache()
    cog = _cog()
    _recorded(cog).responses.output_parsed = RouteClassification(decision="QA", effort="medium")
    completed = _completed_event(input_tokens=12, output_tokens=15)
    completed.response.model = expected_model
    _recorded(cog).responses.stream_queue.append([_text_event(delta="該開會囉"), completed])
    channel = _FakeScheduledChannel(channel_id=770)
    message = FakeMessage(content="提醒開會", author=FakeAuthor(user_id=701))
    message.channel = cast("Any", channel)
    surface = TurnSurface.for_scheduled(
        message=as_message(fake=message),
        trigger=ScheduledTurnTrigger(
            task_id=1,
            owner_id=701,
            schedule_summary="daily at 09:00",
            scheduled_for=_taipei(2026, 12, 21, 9, 0),
        ),
        guild_id=77,
        is_direct_message=False,
    )

    await cog._run_scheduled_turn(surface=surface, content="提醒開會", task_id=1)

    responses = _recorded(cog).responses
    assert responses.create_models == [expected_model]
    assert responses.create_reasonings[0]["effort"] == "medium"
    assert f"({expected_label})" in responses.create_instructions[0]
    assert f"-# {expected_label} · " in str(channel.sent[0]["content"])


async def test_downtime_recovery_once_catchup_stale_expire_and_recurring_no_burst(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`once` <= 24h fires once with delayed flag; `once` > 24h expires; recurring jumps to future."""
    created_at = _taipei(2026, 12, 20, 8, 0)
    await apply_schedule_batch(
        user_id=702,
        guild_id=None,
        channel_id=771,
        source_message_id=1,
        set_raws=[
            '{"kind":"once","run_at":"2026-12-20T10:00:00+08:00","prompt":"within-24h"}',
            '{"kind":"once","run_at":"2026-12-20T09:00:00+08:00","prompt":"stale-25h"}',
            '{"kind":"interval","start_at":"2026-12-20T10:00:00+08:00","every_value":1,"every_unit":"hours","max_runs":2,"prompt":"hourly"}',
        ],
        now=created_at,
    )

    fired: list[tuple[TurnSurface, str, int]] = []

    async def _capture(surface: TurnSurface, content: str, task_id: int) -> None:
        fired.append((surface, content, task_id))

    dm_channel = _FakeScheduledChannel(channel_id=771, guild=None)
    dm_user = FakeAuthor(user_id=702)
    monkeypatch.setattr(dm_user, "dm_channel", dm_channel, raising=False)
    bot = SimpleNamespace(
        get_user=lambda uid: dm_user if uid == 702 else None, get_cog=lambda name: None
    )

    def _fake_build(
        bot: object, channel: _FakeScheduledChannel, author: FakeAuthor, prompt: str, now: datetime
    ) -> FakeMessage:
        del bot
        msg = FakeMessage(content=prompt, author=author)
        msg.channel = cast("Any", channel)
        msg.created_at = now
        return msg

    monkeypatch.setattr("discordbot.cogs.gen_reply.scheduler.build_scheduled_message", _fake_build)

    scheduler = TaskScheduler(
        bot=as_bot(fake=bot), config=_config_stub(), run_scheduled_turn=_capture
    )

    # Simulate restart at 2026-12-21 10:30:
    # - `stale-25h` (due Dec 20 09:00 -> 25.5h late) MUST expire without firing.
    # - `within-24h` (due Dec 20 10:00 -> 24.5h late -> wait, check 23.5h!).
    # Use 2026-12-21 09:30: `stale-25h` is 24.5h late (>24h -> expires), `within-24h` is 23.5h late (<=24h -> fires with delayed=True).
    restart_now = _taipei(2026, 12, 21, 9, 30)
    await scheduler.poll_once(now=restart_now, await_tasks=True)

    fired_prompts = {content: surface for surface, content, _ in fired}
    assert "stale-25h" not in fired_prompts
    assert "within-24h" in fired_prompts
    assert fired_prompts["within-24h"].scheduled_trigger is not None
    assert fired_prompts["within-24h"].scheduled_trigger.delayed is True
    assert "hourly" in fired_prompts

    # Recurring `hourly` fired ONCE and jumped straight to 2026-12-21 10:00 (no missed-tick burst).
    active = await list_user_schedules(user_id=702, statuses=("active",))
    assert len(active) == 1
    assert active[0].prompt == "hourly"
    assert active[0].run_count == 1
    assert active[0].next_run_at == _taipei(2026, 12, 21, 10, 0)

    # Second fire at 10:00 hits `max_runs=2` -> marks completed.
    await scheduler.poll_once(now=_taipei(2026, 12, 21, 10, 0), await_tasks=True)
    assert await list_user_schedules(user_id=702, statuses=("active",)) == []


async def test_scheduler_respects_ai_ban_and_cooldown(monkeypatch: pytest.MonkeyPatch) -> None:
    """Banned user's schedule auto-stops; cooled-down recurring skips without incrementing `run_count`."""
    base = _taipei(2026, 12, 20, 8, 0)
    await apply_schedule_batch(
        user_id=703,
        guild_id=None,
        channel_id=772,
        source_message_id=1,
        set_raws=['{"kind":"calendar","cadence":"daily","time_of_day":"09:00","prompt":"banned"}'],
        now=base,
    )
    await apply_schedule_batch(
        user_id=704,
        guild_id=None,
        channel_id=773,
        source_message_id=2,
        set_raws=['{"kind":"calendar","cadence":"daily","time_of_day":"09:00","prompt":"cooled"}'],
        now=base,
    )

    due_time = _taipei(2026, 12, 20, 9, 0)
    await record_user_restriction(
        target_user_id=703,
        kind="ban",
        source="operator",
        reason="abuse",
        created_at=due_time.astimezone(tz=UTC) - timedelta(minutes=5),
    )
    await record_user_restriction(
        target_user_id=704,
        kind="cooldown",
        source="ai",
        reason="spam",
        created_at=due_time.astimezone(tz=UTC) - timedelta(minutes=1),
        expires_at=due_time.astimezone(tz=UTC) + timedelta(minutes=9),
    )

    fired: list[int] = []

    async def _capture(surface: TurnSurface, content: str, task_id: int) -> None:
        del surface, content
        fired.append(task_id)

    scheduler = TaskScheduler(
        bot=as_bot(fake=SimpleNamespace(get_cog=lambda name: None)),
        config=_config_stub(),
        run_scheduled_turn=_capture,
    )
    await scheduler.poll_once(now=due_time, await_tasks=True)
    assert fired == []

    banned_tasks = await list_user_schedules(user_id=703, statuses=("stopped",))
    assert len(banned_tasks) == 1
    assert banned_tasks[0].run_count == 0

    cooled_tasks = await list_user_schedules(user_id=704, statuses=("active",))
    assert len(cooled_tasks) == 1
    assert cooled_tasks[0].run_count == 0
    assert cooled_tasks[0].next_run_at == _taipei(2026, 12, 21, 9, 0)


async def test_scheduler_auto_stops_on_403_404_ex_member_and_revoked_perms(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Missing access (403), missing channel/member (404), and revoked channel perms auto-stop."""
    base = _taipei(2026, 12, 20, 8, 0)
    due = _taipei(2026, 12, 20, 9, 0)
    daily = '{"kind":"calendar","cadence":"daily","time_of_day":"09:00","prompt":"ping"}'

    # 1. fetch_channel raises 403 Forbidden -> auto-stop.
    await apply_schedule_batch(
        user_id=801, guild_id=81, channel_id=810, source_message_id=1, set_raws=[daily], now=base
    )
    bot_403 = SimpleNamespace(
        get_channel=lambda cid: None,
        fetch_channel=AsyncMock(side_effect=_http_error(cls=Forbidden, status=403)),
        get_cog=lambda name: None,
    )
    await TaskScheduler(
        bot=as_bot(fake=bot_403), config=_config_stub(), run_scheduled_turn=AsyncMock()
    ).poll_once(now=due, await_tasks=True)
    assert (await list_user_schedules(user_id=801, statuses=("stopped",))) != []

    # 2. Ex-member (guild.fetch_member raises 404 NotFound) -> auto-stop.
    await apply_schedule_batch(
        user_id=802, guild_id=82, channel_id=820, source_message_id=2, set_raws=[daily], now=base
    )
    guild_82 = SimpleNamespace(
        id=82,
        get_member=lambda uid: None,
        fetch_member=AsyncMock(side_effect=_http_error(cls=NotFound, status=404)),
    )
    ch_82 = _FakeScheduledChannel(channel_id=820, guild=guild_82)
    bot_ex = SimpleNamespace(
        get_channel=lambda cid: ch_82 if cid == 820 else None,
        get_guild=lambda gid: guild_82 if gid == 82 else None,
        get_cog=lambda name: None,
    )
    await TaskScheduler(
        bot=as_bot(fake=bot_ex), config=_config_stub(), run_scheduled_turn=AsyncMock()
    ).poll_once(now=due, await_tasks=True)
    assert (await list_user_schedules(user_id=802, statuses=("stopped",))) != []

    # 3. Revoked send_messages permission -> auto-stop.
    await apply_schedule_batch(
        user_id=803, guild_id=83, channel_id=830, source_message_id=3, set_raws=[daily], now=base
    )
    member_803 = FakeAuthor(user_id=803)
    guild_83 = SimpleNamespace(id=83, get_member=lambda uid: member_803)
    ch_83 = _FakeScheduledChannel(
        channel_id=830,
        guild=guild_83,
        perms=_FakePermissions(view_channel=True, send_messages=False),
    )
    bot_perm = SimpleNamespace(
        get_channel=lambda cid: ch_83 if cid == 830 else None,
        get_guild=lambda gid: guild_83 if gid == 83 else None,
        get_cog=lambda name: None,
    )
    await TaskScheduler(
        bot=as_bot(fake=bot_perm), config=_config_stub(), run_scheduled_turn=AsyncMock()
    ).poll_once(now=due, await_tasks=True)
    assert (await list_user_schedules(user_id=803, statuses=("stopped",))) != []

    # 4. Delivery-time 403 inside `_run_scheduled_turn` -> auto-stops without error embed.
    created_4 = await apply_schedule_batch(
        user_id=804, guild_id=84, channel_id=840, source_message_id=4, set_raws=[daily], now=base
    )
    task_id_4 = created_4[0].task_id
    assert task_id_4 is not None
    cog = _cog()
    _recorded(cog).responses.stream_queue.append([
        _text_event(delta="hi"),
        _completed_event(input_tokens=12, output_tokens=15),
    ])
    member_804 = FakeAuthor(user_id=804)
    guild_84 = SimpleNamespace(id=84, name="G84", get_member=lambda uid: member_804)
    ch_84 = _FakeScheduledChannel(
        channel_id=840, guild=guild_84, send_error=_http_error(cls=Forbidden, status=403)
    )
    synth_msg = FakeMessage(content="ping", author=member_804)
    synth_msg.guild = cast("Any", guild_84)
    synth_msg.channel = cast("Any", ch_84)
    surface_4 = TurnSurface.for_scheduled(
        message=as_message(fake=synth_msg),
        trigger=ScheduledTurnTrigger(
            task_id=task_id_4, owner_id=804, schedule_summary="daily at 09:00", scheduled_for=due
        ),
        guild_id=84,
        is_direct_message=False,
    )
    await cog._run_scheduled_turn(surface=surface_4, content="ping", task_id=task_id_4)
    assert (await list_user_schedules(user_id=804, statuses=("stopped",))) != []


async def test_scheduler_disabled_kill_switch_skips_poll() -> None:
    """When `schedules_enabled=False`, `poll_once` returns 0 and never fires due tasks."""
    base = _taipei(2026, 12, 20, 8, 0)
    await apply_schedule_batch(
        user_id=805,
        guild_id=None,
        channel_id=850,
        source_message_id=1,
        set_raws=['{"kind":"once","run_at":"2026-12-20T09:00:00+08:00","prompt":"skip me"}'],
        now=base,
    )
    runner = AsyncMock()
    scheduler = TaskScheduler(
        bot=as_bot(fake=SimpleNamespace()),
        config=_config_stub(schedules_enabled=False),
        run_scheduled_turn=runner,
    )
    assert await scheduler.poll_once(now=_taipei(2026, 12, 20, 10, 0), await_tasks=True) == 0
    runner.assert_not_awaited()


@pytest.mark.usefixtures("no_memory_review")
async def test_schedule_compartment_isolation_hides_dm_and_cross_guild_tasks(
    memory_isolated_dir: Path,
) -> None:
    """DM and Guild A schedules never leak into Guild B or guildless non-DM turns, and Guild B cannot mutate them."""
    del memory_isolated_dir
    now = _taipei(2026, 12, 20, 12, 0)
    dm_created = await apply_schedule_batch(
        user_id=901,
        guild_id=None,
        channel_id=910,
        source_message_id=1,
        set_raws=[
            '{"kind":"calendar","cadence":"daily","time_of_day":"09:00","prompt":"secret dm reminder"}'
        ],
        now=now,
    )
    guild_a_created = await apply_schedule_batch(
        user_id=901,
        guild_id=111,
        channel_id=911,
        source_message_id=2,
        set_raws=[
            '{"kind":"calendar","cadence":"daily","time_of_day":"10:00","prompt":"guild A standup"}'
        ],
        now=now,
    )
    dm_id = dm_created[0].task_id
    guild_a_id = guild_a_created[0].task_id
    assert dm_id is not None
    assert guild_a_id is not None

    # 1. Public Guild B context sees neither DM nor Guild A schedule.
    cog_b = _cog()
    msg_b = FakeMessage(content="<@999> what schedules do I have?", author=FakeAuthor(user_id=901))
    msg_b.guild = cast(
        "Any", SimpleNamespace(id=222, name="GuildB", default_role=SimpleNamespace())
    )
    await _run_pipeline(cog=cog_b, message=msg_b)
    guild_b_text = _request_text(request=_recorded(cog_b).responses.create_inputs[-1])
    assert "secret dm reminder" not in guild_b_text
    assert "guild A standup" not in guild_b_text

    # 2. Guildless non-DM turn (`guild_id=None`, `is_direct_message=False`) sees neither.
    cog_gdm = _cog()
    gdm_msg = FakeMessage(content="<@999> what schedules?", author=FakeAuthor(user_id=901))
    gdm_msg.guild = None
    await cog_gdm._run_turn(
        surface=TurnSurface(
            message=as_message(fake=gdm_msg), guild_id=None, is_direct_message=False
        ),
        content="what schedules?",
    )
    gdm_text = _request_text(request=_recorded(cog_gdm).responses.create_inputs[-1])
    assert "secret dm reminder" not in gdm_text
    assert "guild A standup" not in gdm_text

    # 3. Guild B cannot stop or remove DM or Guild A schedules, but 1:1 DM can see & manage both.
    blocked = await apply_schedule_batch(
        user_id=901,
        guild_id=222,
        channel_id=912,
        source_message_id=3,
        stop_raws=[f'{{"id": {dm_id}}}', f'{{"id": {guild_a_id}}}'],
        remove_raws=[f'{{"id": {dm_id}}}'],
        allow_all_compartments=False,
        now=now,
    )
    assert all(not item.ok for item in blocked)

    # 1:1 DM sees both compartments and can stop Guild A's schedule.
    dm_visible = await list_user_schedules(
        user_id=901, guild_id=None, include_all_compartments=True
    )
    assert {task.id for task in dm_visible} == {dm_id, guild_a_id}
    dm_stop = await apply_schedule_batch(
        user_id=901,
        guild_id=None,
        channel_id=910,
        source_message_id=4,
        stop_raws=[f'{{"id": {guild_a_id}}}'],
        allow_all_compartments=True,
        now=now,
    )
    assert dm_stop[0].ok is True

    # Guild B still cannot resume Guild A's stopped schedule.
    blocked_resume = await apply_schedule_batch(
        user_id=901,
        guild_id=222,
        channel_id=912,
        source_message_id=5,
        set_raws=[f'{{"resume_id": {guild_a_id}}}'],
        allow_all_compartments=False,
        now=now,
    )
    assert blocked_resume[0].ok is False


async def test_scheduler_defers_uncached_or_unavailable_guild_without_stopping() -> None:
    """Uncached `nextcord.Object` guild or `unavailable=True` defers without stopping the task."""
    base = _taipei(2026, 12, 20, 8, 0)
    due = _taipei(2026, 12, 20, 9, 0)
    daily = '{"kind":"calendar","cadence":"daily","time_of_day":"09:00","prompt":"check"}'

    await apply_schedule_batch(
        user_id=902, guild_id=86, channel_id=860, source_message_id=1, set_raws=[daily], now=base
    )
    outage_channel = _FakeScheduledChannel(channel_id=860, guild=Object(id=86))
    bot_outage = SimpleNamespace(
        get_channel=lambda cid: None,
        fetch_channel=AsyncMock(return_value=outage_channel),
        get_guild=lambda gid: None,
        get_cog=lambda name: None,
    )
    runner = AsyncMock()
    await TaskScheduler(
        bot=as_bot(fake=bot_outage), config=_config_stub(), run_scheduled_turn=runner
    ).poll_once(now=due, await_tasks=True)
    runner.assert_not_awaited()
    assert len(await list_user_schedules(user_id=902, statuses=("active",))) == 1


async def test_scheduler_checks_uncached_parent_and_locked_thread_permissions(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Uncached `Thread` resolves its parent channel; locked threads require `manage_threads`."""
    base = _taipei(2026, 12, 20, 8, 0)
    due = _taipei(2026, 12, 20, 9, 0)
    daily = '{"kind":"calendar","cadence":"daily","time_of_day":"09:00","prompt":"thread check"}'

    await apply_schedule_batch(
        user_id=903, guild_id=87, channel_id=871, source_message_id=2, set_raws=[daily], now=base
    )
    member_903 = FakeAuthor(user_id=903)
    guild_87 = SimpleNamespace(id=87, unavailable=False, get_member=lambda uid: member_903)
    parent_870 = _FakeScheduledChannel(
        channel_id=870,
        guild=guild_87,
        perms=_FakePermissions(view_channel=True, send_in_threads=True, manage_threads=False),
    )
    locked_thread = Thread.__new__(Thread)
    monkeypatch.setattr(locked_thread, "id", 871, raising=False)
    monkeypatch.setattr(locked_thread, "guild", guild_87, raising=False)
    monkeypatch.setattr(locked_thread, "parent_id", 870, raising=False)
    monkeypatch.setattr(locked_thread, "locked", True, raising=False)
    monkeypatch.setattr(guild_87, "get_channel", lambda cid: None, raising=False)

    async def _fetch_87(cid: int) -> object:
        if cid == 871:
            return locked_thread
        if cid == 870:
            return parent_870
        raise AssertionError(f"unexpected channel fetch: {cid}")

    bot_thread = SimpleNamespace(
        get_channel=lambda cid: None,
        fetch_channel=AsyncMock(side_effect=_fetch_87),
        get_guild=lambda gid: guild_87 if gid == 87 else None,
        get_cog=lambda name: None,
    )
    runner = AsyncMock()
    await TaskScheduler(
        bot=as_bot(fake=bot_thread), config=_config_stub(), run_scheduled_turn=runner
    ).poll_once(now=due, await_tasks=True)
    runner.assert_not_awaited()
    assert len(await list_user_schedules(user_id=903, statuses=("stopped",))) == 1


def test_build_scheduled_message_synthesizes_guild_and_dm_messages() -> None:
    """Real `build_scheduled_message` stamps `time_snowflake(high=True)` and preserves channel/guild/author."""
    now = _taipei(2026, 12, 21, 9, 0)
    expected_id = time_snowflake(dt=now, high=True)
    fake_state = SimpleNamespace(_get_guild=lambda gid: None)
    fake_bot = as_bot(fake=SimpleNamespace(_connection=fake_state))

    author = FakeAuthor(user_id=904)
    guild = SimpleNamespace(id=99, name="Guild99")
    guild_channel = SimpleNamespace(id=990, guild=guild)
    guild_msg = build_scheduled_message(
        bot=fake_bot,
        channel=guild_channel,
        author=cast("Any", author),
        prompt="remind me <@888>",
        now=now,
    )
    assert guild_msg.id == expected_id
    assert guild_msg.created_at == now.astimezone(tz=UTC)
    assert guild_msg.guild is guild
    assert guild_msg.author is author
    assert guild_msg.content == "remind me <@888>"
    assert guild_msg.mentions == []

    dm_channel = DMChannel.__new__(DMChannel)
    dm_channel.id = 991
    dm_msg = build_scheduled_message(
        bot=fake_bot, channel=dm_channel, author=cast("Any", author), prompt="dm reminder", now=now
    )
    assert dm_msg.id == expected_id
    assert dm_msg.created_at == now.astimezone(tz=UTC)
    assert dm_msg.guild is None
    assert dm_msg.author is author
    assert dm_msg.content == "dm reminder"


# ---------------------------------------------------------------------------
# Slow-reply grace window (`source_created_at`) & event-driven scheduler wake
# ---------------------------------------------------------------------------


async def test_slow_reply_grace_window_accepts_elapsed_once_and_rejects_past() -> None:
    """`OnceSchedule` with `source_created_at < run_at <= now` schedules immediately; truly past fails."""
    source_at = _taipei(2026, 12, 21, 10, 0)
    now = source_at + timedelta(seconds=75)

    # 1. Valid when requested (`10:01:00` > `10:00:00`), elapsed mid-reply (`<= 10:01:15`):
    #    accepted with `next_run_at = now` so it fires immediately.
    elapsed_once = '{"kind":"once","run_at":"2026-12-21T10:01:00+08:00","prompt":"1 min reminder"}'
    accepted = await apply_schedule_batch(
        user_id=950,
        guild_id=None,
        channel_id=9500,
        source_message_id=1,
        set_raws=[elapsed_once],
        now=now,
        min_lead_exempt=True,
        source_created_at=source_at.astimezone(tz=UTC),
    )
    assert accepted[0].ok is True
    assert accepted[0].next_run_at == now
    due = await list_due_schedules(now=now)
    assert any(item.id == accepted[0].task_id for item in due)

    # 2. Exact boundary `run_at == now` is also accepted.
    at_now_once = '{"kind":"once","run_at":"2026-12-21T10:01:15+08:00","prompt":"exact boundary"}'
    at_now = await apply_schedule_batch(
        user_id=950,
        guild_id=None,
        channel_id=9500,
        source_message_id=2,
        set_raws=[at_now_once],
        now=now,
        min_lead_exempt=True,
        source_created_at=source_at,
    )
    assert at_now[0].ok is True
    assert at_now[0].next_run_at == now

    # 3. `run_at == source_created_at` and `run_at < source_created_at` are still rejected.
    at_source = await apply_schedule_batch(
        user_id=951,
        guild_id=None,
        channel_id=9501,
        source_message_id=3,
        set_raws=['{"kind":"once","run_at":"2026-12-21T10:00:00+08:00","prompt":"eq source"}'],
        now=now,
        min_lead_exempt=True,
        source_created_at=source_at,
    )
    assert at_source[0].ok is False
    assert "未來" in at_source[0].error_reason

    before_source = await apply_schedule_batch(
        user_id=951,
        guild_id=None,
        channel_id=9501,
        source_message_id=4,
        set_raws=['{"kind":"once","run_at":"2026-12-21T09:59:00+08:00","prompt":"past"}'],
        now=now,
        min_lead_exempt=True,
        source_created_at=source_at,
    )
    assert before_source[0].ok is False
    assert "未來" in before_source[0].error_reason

    # 4. Omitting `source_created_at` preserves strict `run_at > now` backwards compatibility.
    no_anchor = await apply_schedule_batch(
        user_id=951,
        guild_id=None,
        channel_id=9501,
        source_message_id=5,
        set_raws=[elapsed_once],
        now=now,
        min_lead_exempt=True,
    )
    assert no_anchor[0].ok is False
    assert "未來" in no_anchor[0].error_reason

    # 5. Ancient message (> ONCE_CATCHUP_WINDOW_SECONDS past `run_at`) is rejected even with anchor.
    stale_now = source_at + timedelta(seconds=ONCE_CATCHUP_WINDOW_SECONDS + 120)
    stale_regen = await apply_schedule_batch(
        user_id=951,
        guild_id=None,
        channel_id=9501,
        source_message_id=6,
        set_raws=[elapsed_once],
        now=stale_now,
        min_lead_exempt=True,
        source_created_at=source_at,
    )
    assert stale_regen[0].ok is False
    assert "未來" in stale_regen[0].error_reason

    # 6. Atomic modify (`remove` + `set`) also honors the slow-reply grace window.
    modified = await apply_schedule_batch(
        user_id=950,
        guild_id=None,
        channel_id=9500,
        source_message_id=7,
        remove_raws=[f'{{"id": {accepted[0].task_id}}}'],
        set_raws=[elapsed_once],
        now=now,
        min_lead_exempt=True,
        source_created_at=source_at,
    )
    assert [item.ok for item in modified] == [True, True]
    assert modified[1].next_run_at == now


async def test_get_next_scheduled_run_respects_status_and_exclude_ids() -> None:
    """`get_next_scheduled_run` returns the earliest active timestamp, skipping excluded IDs."""
    base = _taipei(2026, 12, 21, 10, 0)
    assert await get_next_scheduled_run() is None

    created = await apply_schedule_batch(
        user_id=952,
        guild_id=None,
        channel_id=9520,
        source_message_id=1,
        set_raws=[
            '{"kind":"once","run_at":"2026-12-21T12:00:00+08:00","prompt":"later"}',
            '{"kind":"once","run_at":"2026-12-21T11:00:00+08:00","prompt":"sooner"}',
        ],
        now=base,
    )
    later_id = created[0].task_id
    sooner_id = created[1].task_id
    assert later_id is not None
    assert sooner_id is not None

    assert await get_next_scheduled_run() == _taipei(2026, 12, 21, 11, 0)
    assert await get_next_scheduled_run(exclude_ids=[sooner_id]) == _taipei(2026, 12, 21, 12, 0)
    assert await get_next_scheduled_run(exclude_ids=[sooner_id, later_id]) is None


async def test_event_driven_scheduler_fires_promptly_and_wakes_early_on_new_and_resumed_tasks(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Scheduler wakes at `next_run_at` without 15s polling and wakes early on create/resume."""
    fired_prompts: list[str] = []
    fired_event = asyncio.Event()

    async def _capture(surface: TurnSurface, content: str, task_id: int) -> None:
        del surface, task_id
        fired_prompts.append(content)
        fired_event.set()

    dm_channel = _FakeScheduledChannel(channel_id=9600, guild=None)
    dm_user = FakeAuthor(user_id=960)
    monkeypatch.setattr(dm_user, "dm_channel", dm_channel, raising=False)
    bot = SimpleNamespace(
        get_user=lambda uid: dm_user if uid == 960 else None, get_cog=lambda name: None
    )

    def _fake_build(
        bot: object, channel: _FakeScheduledChannel, author: FakeAuthor, prompt: str, now: datetime
    ) -> FakeMessage:
        del bot
        msg = FakeMessage(content=prompt, author=author)
        msg.channel = cast("Any", channel)
        msg.created_at = now
        return msg

    monkeypatch.setattr("discordbot.cogs.gen_reply.scheduler.build_scheduled_message", _fake_build)

    # Seed one distant task (+2h) so the scheduler enters a long sleep before waking early.
    now = database_now()
    distant_at = (now + timedelta(hours=2)).isoformat(timespec="seconds")
    await apply_schedule_batch(
        user_id=960,
        guild_id=None,
        channel_id=9600,
        source_message_id=1,
        set_raws=[f'{{"kind":"once","run_at":"{distant_at}","prompt":"distant"}}'],
        now=now,
    )

    scheduler = TaskScheduler(
        bot=as_bot(fake=bot), config=_config_stub(), run_scheduled_turn=_capture
    )
    runner = scheduler.start()
    try:
        # Let the loop run its initial poll and park on the distant task.
        await asyncio.sleep(0.03)
        assert fired_prompts == []

        # 1. Add a sooner task (+0.08s) and notify -> wakes early and fires well under 2s.
        soon_now = database_now()
        soon_at = (soon_now + timedelta(milliseconds=80)).isoformat()
        await apply_schedule_batch(
            user_id=960,
            guild_id=None,
            channel_id=9600,
            source_message_id=2,
            set_raws=[f'{{"kind":"once","run_at":"{soon_at}","prompt":"soon-created"}}'],
            now=soon_now,
            min_lead_exempt=True,
        )
        scheduler.notify()
        await asyncio.wait_for(fut=fired_event.wait(), timeout=2.0)
        assert "soon-created" in fired_prompts

        # 2. Create a stopped task, then resume it with a soon `run_at` -> notify wakes early.
        fired_event.clear()
        resume_now = database_now()
        resume_at = (resume_now + timedelta(milliseconds=120)).isoformat()
        created = await apply_schedule_batch(
            user_id=960,
            guild_id=None,
            channel_id=9600,
            source_message_id=3,
            set_raws=[f'{{"kind":"once","run_at":"{resume_at}","prompt":"soon-resumed"}}'],
            now=resume_now,
            min_lead_exempt=True,
        )
        task_id = created[0].task_id
        assert task_id is not None
        await apply_schedule_batch(
            user_id=960,
            guild_id=None,
            channel_id=9600,
            source_message_id=4,
            stop_raws=[f'{{"id": {task_id}}}'],
            now=resume_now,
        )
        await apply_schedule_batch(
            user_id=960,
            guild_id=None,
            channel_id=9600,
            source_message_id=5,
            set_raws=[f'{{"resume_id": {task_id}}}'],
            now=database_now(),
            source_created_at=resume_now,
        )
        scheduler.notify()
        await asyncio.wait_for(fut=fired_event.wait(), timeout=2.0)
        assert "soon-resumed" in fired_prompts
    finally:
        scheduler.stop()
        with contextlib.suppress(asyncio.CancelledError):
            await runner
    assert not scheduler.is_running


@pytest.mark.usefixtures("no_memory_review")
async def test_gateway_slow_reply_grace_window_wakes_running_scheduler_immediately(
    memory_isolated_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Gateway turn passes `message.created_at`, accepts elapsed `once`, and wakes `cog.scheduler`."""
    del memory_isolated_dir
    cog = _cog()
    fired_event = asyncio.Event()
    fired_prompts: list[str] = []

    async def _capture(surface: TurnSurface, content: str, task_id: int) -> None:
        del surface, task_id
        fired_prompts.append(content)
        fired_event.set()

    # Only the owner may schedule something this close.
    monkeypatch.setattr(cog.bot, "owner_id", 965, raising=False)
    # Override the scheduler runner with a lightweight capture so we verify end-to-end wake-up.
    cog.__dict__["scheduler"] = TaskScheduler(
        bot=cog.bot, config=cog.config, run_scheduled_turn=_capture
    )

    dm_channel = _FakeScheduledChannel(channel_id=9650, guild=None)
    dm_user = FakeAuthor(user_id=965)
    monkeypatch.setattr(dm_user, "dm_channel", dm_channel, raising=False)
    monkeypatch.setattr(
        cog.bot, "get_user", lambda uid: dm_user if uid == 965 else None, raising=False
    )

    def _fake_build(
        bot: object, channel: _FakeScheduledChannel, author: FakeAuthor, prompt: str, now: datetime
    ) -> FakeMessage:
        del bot
        msg = FakeMessage(content=prompt, author=author)
        msg.channel = cast("Any", channel)
        msg.created_at = now
        return msg

    monkeypatch.setattr("discordbot.cogs.gen_reply.scheduler.build_scheduled_message", _fake_build)

    runner = cog.scheduler.start()
    try:
        await asyncio.sleep(0.03)
        # Simulate a slow 90-second reply to a "1 minute from now" request.
        now = database_now()
        source_created_at = (now - timedelta(seconds=90)).astimezone(tz=UTC)
        elapsed_run_at = (now - timedelta(seconds=30)).isoformat(timespec="seconds")
        tag_reply = (
            "好喔馬上提醒你\n"
            f'<set-schedule>{{"kind":"once","run_at":"{elapsed_run_at}","prompt":"slow-grace-fire"}}</set-schedule>'
        )
        _recorded(cog).responses.stream_queue.append([
            _text_event(delta=tag_reply),
            _completed_event(input_tokens=10, output_tokens=20),
        ])
        msg = FakeMessage(content="<@999> 一分鐘後提醒我", author=dm_user)
        msg.guild = None
        msg.channel = cast("Any", dm_channel)
        msg.created_at = source_created_at

        await _run_pipeline(cog=cog, message=msg)
        assert "-# ⏰ 已排程 #" in (msg.replies[0].content or "")

        # Scheduler was parked idle (300s ceiling) and MUST wake immediately via `on_schedule_change`.
        await asyncio.wait_for(fut=fired_event.wait(), timeout=2.0)
        assert fired_prompts == ["slow-grace-fire"]
    finally:
        cog.cog_unload()
        with contextlib.suppress(asyncio.CancelledError):
            await runner


async def test_deferred_task_backs_off_without_hot_spinning_and_retries_after_window() -> None:
    """Deferred due tasks sleep `SCHEDULER_DEFER_RETRY_SECONDS` instead of 0s and retry once due."""
    base = _taipei(2026, 12, 21, 9, 0)
    due = _taipei(2026, 12, 21, 10, 0)
    await apply_schedule_batch(
        user_id=970,
        guild_id=97,
        channel_id=9700,
        source_message_id=1,
        set_raws=['{"kind":"once","run_at":"2026-12-21T10:00:00+08:00","prompt":"retry me"}'],
        now=base,
    )
    outage_channel = _FakeScheduledChannel(channel_id=9700, guild=Object(id=97))
    bot_outage = SimpleNamespace(
        get_channel=lambda cid: None,
        fetch_channel=AsyncMock(return_value=outage_channel),
        get_guild=lambda gid: None,
        get_cog=lambda name: None,
    )
    scheduler = TaskScheduler(
        bot=as_bot(fake=bot_outage), config=_config_stub(), run_scheduled_turn=AsyncMock()
    )
    # First poll defers the task without stopping it.
    assert await scheduler.poll_once(now=due, await_tasks=True) == 1
    # Immediately after deferral, wait time is `SCHEDULER_DEFER_RETRY_SECONDS` (not 0s hot-spin).
    wait_seconds = await scheduler._compute_wait_seconds(now=due)
    assert wait_seconds == pytest.approx(SCHEDULER_DEFER_RETRY_SECONDS)
    # Polling again inside the defer window skips the deferred task.
    assert await scheduler.poll_once(now=due + timedelta(seconds=5), await_tasks=True) == 0
    # Once the defer window elapses, the scheduler retries it.
    assert (
        await scheduler.poll_once(
            now=due + timedelta(seconds=SCHEDULER_DEFER_RETRY_SECONDS), await_tasks=True
        )
        == 1
    )


def test_task_scheduler_rebinds_cleanly_across_fresh_event_loops() -> None:
    """Reusing one `TaskScheduler` across two event loops never hits stale loop-bound primitives."""
    scheduler = TaskScheduler(
        bot=as_bot(fake=SimpleNamespace(get_cog=lambda name: None)),
        config=_config_stub(schedules_enabled=False),
        run_scheduled_turn=AsyncMock(),
    )

    async def _run_cycle() -> None:
        task = scheduler.start()
        assert scheduler.is_running
        scheduler.notify()
        await asyncio.sleep(0.01)
        assert await scheduler._compute_wait_seconds() == SCHEDULER_MAX_SLEEP_SECONDS
        scheduler.stop()
        with contextlib.suppress(asyncio.CancelledError):
            await task
        assert not scheduler.is_running

    asyncio.run(_run_cycle())
    asyncio.run(_run_cycle())


async def test_scheduler_loop_logs_and_recovers_after_transient_poll_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An unexpected `poll_once` failure logs with `error_type` and keeps the wake loop alive."""
    errors = capture_logs(monkeypatch=monkeypatch, level="error")
    calls = 0
    recovered = asyncio.Event()

    scheduler = TaskScheduler(
        bot=as_bot(fake=SimpleNamespace(get_cog=lambda name: None)),
        config=_config_stub(),
        run_scheduled_turn=AsyncMock(),
    )

    async def _flaky_poll(
        self: TaskScheduler, now: datetime | None = None, await_tasks: bool = False
    ) -> int:
        nonlocal calls
        del self, now, await_tasks
        calls += 1
        if calls == 1:
            raise RuntimeError("transient sqlite error")
        recovered.set()
        return 0

    monkeypatch.setattr(TaskScheduler, "poll_once", _flaky_poll)
    runner = scheduler.start()
    try:
        await asyncio.sleep(0.03)
        assert calls == 1
        assert len(errors) == 1
        assert errors[0][1]["error_type"] == "RuntimeError"
        # Waking after the transient failure resumes polling without recreating the loop.
        scheduler.notify()
        await asyncio.wait_for(fut=recovered.wait(), timeout=1.0)
        assert calls >= 2
    finally:
        scheduler.stop()
        with contextlib.suppress(asyncio.CancelledError):
            await runner


# ---------------------------------------------------------------------------
# Generating ahead of time and posting on time
# ---------------------------------------------------------------------------


def _dm_scheduler(
    monkeypatch: pytest.MonkeyPatch, user_id: int, run: ScheduledTurnRunner
) -> TaskScheduler:
    """Returns a scheduler whose only user is `user_id`, running each turn through `run`."""
    user = FakeAuthor(user_id=user_id)
    monkeypatch.setattr(user, "dm_channel", _FakeScheduledChannel(channel_id=1), raising=False)

    def _fake_build(
        bot: object, channel: object, author: FakeAuthor, prompt: str, now: datetime
    ) -> FakeMessage:
        del bot, channel
        msg = FakeMessage(content=prompt, author=author)
        msg.created_at = now
        return msg

    monkeypatch.setattr("discordbot.cogs.gen_reply.scheduler.build_scheduled_message", _fake_build)
    bot = SimpleNamespace(get_user=lambda _uid: user, get_cog=lambda name: None)
    return TaskScheduler(bot=as_bot(fake=bot), config=_config_stub(), run_scheduled_turn=run)


async def _seed_daily(user_id: int) -> datetime:
    """Creates a daily 09:00 schedule for `user_id` and returns its first run."""
    await apply_schedule_batch(
        user_id=user_id,
        guild_id=None,
        channel_id=1,
        source_message_id=1,
        set_raws=['{"kind":"calendar","cadence":"daily","time_of_day":"09:00","prompt":"早安"}'],
        now=_taipei(2026, 12, 20, 12, 0),
    )
    return _taipei(2026, 12, 21, 9, 0)


async def test_scheduler_prepares_early_and_delivers_on_time(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A turn starts early as if already due, waits for its time, and advances to the next day."""
    due = await _seed_daily(user_id=990)
    loop = asyncio.get_running_loop()
    seen: dict[str, object] = {}

    async def _run(surface: TurnSurface, content: str, task_id: int) -> None:
        del content, task_id
        assert surface.claim_delivery is not None
        seen["now"] = surface.message.created_at
        # Untouched until delivery, so a restart in between generates it again.
        waiting = await list_user_schedules(user_id=990)
        seen["waiting"] = (waiting[0].next_run_at, waiting[0].run_count)
        seen["claimed"] = await surface.claim_delivery()

    scheduler = _dm_scheduler(monkeypatch=monkeypatch, user_id=990, run=_run)
    prepare_at = due - timedelta(seconds=SCHEDULE_PREPARE_SECONDS)
    early = prepare_at - timedelta(seconds=60)
    assert await scheduler._compute_wait_seconds(now=early) == pytest.approx(60)
    assert await scheduler.poll_once(now=early, await_tasks=True) == 0

    started = loop.time()
    assert await scheduler.poll_once(now=due - timedelta(seconds=0.3), await_tasks=True) == 1
    assert loop.time() - started >= 0.29
    assert seen == {"now": due, "waiting": (due, 0), "claimed": True}
    task = (await list_user_schedules(user_id=990))[0]
    assert (task.next_run_at, task.run_count) == (due + timedelta(days=1), 1)


async def test_schedule_stopped_while_preparing_is_not_delivered(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Stopping a schedule after its answer started generating refuses the delivery."""
    due = await _seed_daily(user_id=991)
    claims: list[bool] = []

    async def _run(surface: TurnSurface, content: str, task_id: int) -> None:
        del content
        assert surface.claim_delivery is not None
        await apply_schedule_batch(
            user_id=991, guild_id=None, channel_id=1, source_message_id=2, stop_raws=[str(task_id)]
        )
        claims.append(await surface.claim_delivery())

    scheduler = _dm_scheduler(monkeypatch=monkeypatch, user_id=991, run=_run)
    await scheduler.poll_once(now=due, await_tasks=True)
    assert claims == [False]
    task = (await list_user_schedules(user_id=991))[0]
    assert (task.status, task.run_count) == ("stopped", 0)


async def test_schedule_replaced_while_preparing_is_not_delivered_and_keeps_its_replacement(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A replacement that took over the removed row's id is neither claimed nor advanced."""
    due = await _seed_daily(user_id=994)
    claims: list[bool] = []
    replaced_ids: set[int] = set()

    async def _run(surface: TurnSurface, content: str, task_id: int) -> None:
        del content
        assert surface.claim_delivery is not None
        replaced_ids.add(task_id)
        await apply_schedule_batch(
            user_id=994,
            guild_id=None,
            channel_id=1,
            source_message_id=2,
            remove_raws=[str(task_id)],
            set_raws=['{"kind":"once","run_at":"2026-12-21T10:00:00+08:00","prompt":"new"}'],
            now=due - timedelta(minutes=2),
        )
        claims.append(await surface.claim_delivery())

    scheduler = _dm_scheduler(monkeypatch=monkeypatch, user_id=994, run=_run)
    await scheduler.poll_once(now=due, await_tasks=True)
    assert claims == [False]
    task = (await list_user_schedules(user_id=994))[0]
    assert {task.id} == replaced_ids
    assert (task.prompt, task.next_run_at) == ("new", _taipei(2026, 12, 21, 10, 0))


async def test_failed_claim_write_backs_off_instead_of_regenerating_at_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A database error at delivery leaves the task deferred, not immediately due again."""
    due = await _seed_daily(user_id=995)

    async def _run(surface: TurnSurface, content: str, task_id: int) -> None:
        del content, task_id
        assert surface.claim_delivery is not None
        # The real runner logs whatever ends the turn.
        with contextlib.suppress(OSError):
            await surface.claim_delivery()

    monkeypatch.setattr(
        "discordbot.cogs.gen_reply.scheduler.update_schedule_after_fire",
        AsyncMock(side_effect=OSError("disk full")),
    )
    scheduler = _dm_scheduler(monkeypatch=monkeypatch, user_id=995, run=_run)
    with pytest.raises(OSError, match="disk full"):
        await scheduler.poll_once(now=due, await_tasks=True)
    assert await scheduler._compute_wait_seconds(now=due) == SCHEDULER_DEFER_RETRY_SECONDS


@pytest.mark.parametrize(argnames="raises", argvalues=[False, True])
async def test_turn_failing_while_preparing_uses_up_its_run(
    monkeypatch: pytest.MonkeyPatch, raises: bool
) -> None:
    """A turn that ends before delivery advances the schedule instead of regenerating in a loop."""
    due = await _seed_daily(user_id=992)
    run = AsyncMock(side_effect=RuntimeError("boom") if raises else None)
    scheduler = _dm_scheduler(monkeypatch=monkeypatch, user_id=992, run=run)
    prepare_at = due - timedelta(seconds=SCHEDULE_PREPARE_SECONDS)
    with pytest.raises(RuntimeError) if raises else contextlib.nullcontext():
        await scheduler.poll_once(now=prepare_at, await_tasks=True)
    assert await scheduler.poll_once(now=due, await_tasks=True) == 0
    assert (await list_user_schedules(user_id=992))[0].next_run_at == due + timedelta(days=1)


@pytest.mark.parametrize(argnames=("ends_after_due_minutes", "runs"), argvalues=[(10, 0), (-1, 1)])
async def test_cooldown_blocks_a_run_only_when_it_lasts_past_the_due_time(
    monkeypatch: pytest.MonkeyPatch, ends_after_due_minutes: int, runs: int
) -> None:
    """A cooldown still on at the due time skips that run; one ending while it prepares does not."""
    due = await _seed_daily(user_id=993)
    await record_user_restriction(
        target_user_id=993,
        kind="cooldown",
        source="ai",
        reason="spam",
        created_at=due.astimezone(tz=UTC) - timedelta(minutes=10),
        expires_at=due.astimezone(tz=UTC) + timedelta(minutes=ends_after_due_minutes),
    )
    run = AsyncMock()
    scheduler = _dm_scheduler(monkeypatch=monkeypatch, user_id=993, run=run)
    await scheduler.poll_once(
        now=due - timedelta(seconds=SCHEDULE_PREPARE_SECONDS), await_tasks=True
    )
    assert run.await_count == runs
    assert (await list_user_schedules(user_id=993))[0].next_run_at == due + timedelta(days=1)


@pytest.mark.usefixtures("no_memory_review", "memory_isolated_dir")
@pytest.mark.parametrize(argnames="claimed", argvalues=[True, False])
async def test_scheduled_answer_posts_only_when_its_delivery_is_claimed(
    monkeypatch: pytest.MonkeyPatch, claimed: bool
) -> None:
    """The finished answer waits on the claim, posts without a slow notice, or is dropped."""
    monkeypatch.setattr("discordbot.cogs.gen_reply.streaming.SLOW_REPLY_NOTICE_SECONDS", 0.0)
    cog = _cog()
    _recorded(cog).responses.stream_queue.append([
        _text_event(delta="該開會囉"),
        _completed_event(input_tokens=12, output_tokens=15),
    ])
    channel = _FakeScheduledChannel(channel_id=770)
    sent_before_claim: list[int] = []

    async def _claim() -> bool:
        sent_before_claim.append(len(channel.sent))
        return claimed

    message = FakeMessage(content="提醒開會", author=FakeAuthor(user_id=701))
    message.channel = cast("Any", channel)
    surface = TurnSurface.for_scheduled(
        message=as_message(fake=message),
        trigger=ScheduledTurnTrigger(
            task_id=1,
            owner_id=701,
            schedule_summary="daily at 09:00",
            scheduled_for=database_now() + timedelta(minutes=3),
        ),
        guild_id=77,
        is_direct_message=False,
        claim_delivery=_claim,
    )
    await cog._run_scheduled_turn(surface=surface, content="提醒開會", task_id=1)

    assert sent_before_claim == [0]
    assert [SLOW_REPLY_NOTICE in str(sent["content"]) for sent in channel.sent] == [
        False
    ] * claimed
