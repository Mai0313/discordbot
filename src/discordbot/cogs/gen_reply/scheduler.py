"""Background scheduler, synthetic scheduled-turn builder, and status-footer formatter.

Drives due `scheduled_task` rows through the full QA reply pipeline while enforcing `ai_ban`,
guild membership and channel permissions, downtime catch-up rules, and `403`/`404` auto-stops.
"""

from typing import TYPE_CHECKING, Any, Final, Literal, Protocol, cast
import asyncio
from datetime import datetime, timedelta
import contextlib
from collections.abc import Sequence

import logfire
from nextcord import (
    User,
    Member,
    Thread,
    Message,
    NotFound,
    Forbidden,
    HTTPException,
    ClientException,
)
from pydantic import Field, BaseModel, ConfigDict, PrivateAttr, SkipValidation
from nextcord.ext import commands
from nextcord.utils import time_snowflake
from sqlalchemy.ext.asyncio import AsyncEngine

from discordbot.typings.llm import LLMConfig
from discordbot.utils.ai_ban import AIAccessDenial, record_access_denial, check_ai_access_denial
from discordbot.utils.ai_quota import check_ai_quota_denial
from discordbot.utils.timezone import as_taipei, database_now
from discordbot.utils.asyncio_locks import LoopLocalEvent, LoopLocalRegistry, spawn_tracked
from discordbot.utils.discord_errors import report_discord_failure
from discordbot.cogs.gen_reply.surface import (
    TurnSurface,
    ScheduledTurnTrigger,
    extract_guild_member_count,
)
from discordbot.cogs.gen_reply.status_marks import SCHEDULE_EMOJI
from discordbot.cogs.gen_reply.schedule_spec import (
    ONCE_DELAY_NOTICE_SECONDS,
    ONCE_CATCHUP_WINDOW_SECONDS,
    OnceSchedule,
    compute_next_run,
    format_taipei_short,
    format_schedule_english,
)
from discordbot.cogs.gen_reply.schedule_store import (
    ScheduledTask,
    ScheduleStatus,
    ScheduleOpOutcome,
    list_due_schedules,
    get_next_scheduled_run,
    stop_schedule_by_system,
    update_schedule_after_fire,
)
from discordbot.cogs.gen_reply.research_bridge import in_active_research_thread

if TYPE_CHECKING:
    from nextcord.abc import MessageableChannel
    from nextcord.types.message import Message as MessagePayload

# Safety sleep ceiling when idle or waiting on a distant schedule (covers clock/external drift).
SCHEDULER_MAX_SLEEP_SECONDS: Final[float] = 300.0
# Retry delay for temporarily deferred tasks (active research thread, guild outage, 5xx lookup).
SCHEDULER_DEFER_RETRY_SECONDS: Final[float] = 15.0
# How long before its time a task starts generating, so a slow model or a retry still lands on time.
SCHEDULE_PREPARE_SECONDS: Final[float] = 180.0
# Backoff after an unexpected poll/DB error so the background loop never tight-spins.
SCHEDULER_ERROR_BACKOFF_SECONDS: Final[float] = 15.0

type _ResolvedTarget = (
    tuple[object, User | Member, int | None, bool] | Literal["deferred", "stopped"]
)


class ScheduledTurnRunner(Protocol):
    """Callback executing one scheduled task through `ReplyGeneratorCogs`."""

    async def __call__(self, surface: TurnSurface, content: str, task_id: int) -> None: ...


def format_schedule_outcomes_note(outcomes: Sequence[ScheduleOpOutcome]) -> str:
    """Formats inline schedule operation outcomes as `-# ⏰ ...` subtext lines.

    Every line begins with `-# ⏰ ` so `utils/llm_transcript.py::USAGE_FOOTER_RE` strips the whole
    block cleanly before later turns re-read assistant history.

    Args:
        outcomes (Sequence[ScheduleOpOutcome]): Ordered results from `apply_schedule_batch`.
    """
    lines: list[str] = []
    for outcome in outcomes:
        if not outcome.ok:
            lines.append(f"-# {SCHEDULE_EMOJI} 排程操作失敗：{outcome.error_reason}")
            continue
        if outcome.action == "create":
            if outcome.schedule_label.startswith("單次") or outcome.next_run_at is None:
                lines.append(
                    f"-# {SCHEDULE_EMOJI} 已排程 #{outcome.task_id}（{outcome.schedule_label}）"
                )
            else:
                next_str = format_taipei_short(dt=outcome.next_run_at)
                lines.append(
                    f"-# {SCHEDULE_EMOJI} 已排程 #{outcome.task_id}（{outcome.schedule_label}，下次 {next_str}）"
                )
        elif outcome.action == "resume":
            if outcome.next_run_at is None:
                lines.append(
                    f"-# {SCHEDULE_EMOJI} 已恢復排程 #{outcome.task_id}（{outcome.schedule_label}）"
                )
            else:
                next_str = format_taipei_short(dt=outcome.next_run_at)
                lines.append(
                    f"-# {SCHEDULE_EMOJI} 已恢復排程 #{outcome.task_id}（{outcome.schedule_label}，下次 {next_str}）"
                )
        elif outcome.action == "stop":
            lines.append(f"-# {SCHEDULE_EMOJI} 已暫停排程 #{outcome.task_id}")
        else:
            lines.append(f"-# {SCHEDULE_EMOJI} 已刪除排程 #{outcome.task_id}")
    return "\n".join(lines)


def build_scheduled_message(
    bot: commands.Bot, channel: object, author: User | Member, prompt: str, now: datetime
) -> Message:
    """Synthesizes a `nextcord.Message` representing one scheduled trigger for `ReplyPipeline`.

    Stamps `id` via `time_snowflake(dt=now, high=True)` so `Message.created_at` matches `now` and
    `channel.history(limit=..., before=message)` paginates cleanly in nextcord.

    Args:
        bot (commands.Bot): Bot owning the Discord connection state.
        channel (object): Target Discord channel (`TextChannel`, `Thread`, or `DMChannel`).
        author (User | Member): Resolved task owner (`Member` in guilds, `User` in DMs).
        prompt (str): Standalone task prompt stored on the schedule.
        now (datetime): Trigger wall-clock timestamp.
    """
    message_id = time_snowflake(dt=now, high=True)
    channel_id = getattr(channel, "id", 0)
    payload: dict[str, Any] = {
        "id": str(message_id),
        "channel_id": str(channel_id),
        "content": prompt,
        "edited_timestamp": None,
        "type": 0,
        "pinned": False,
        "mention_everyone": False,
        "tts": False,
        "mentions": [],
        "mention_roles": [],
        "attachments": [],
        "embeds": [],
    }
    guild = getattr(channel, "guild", None)
    if guild is not None:
        payload["guild_id"] = str(guild.id)
    message = Message(
        state=bot._connection,  # noqa: SLF001 -- builds synthetic Message over the live connection state
        channel=cast("MessageableChannel", channel),
        data=cast("MessagePayload", payload),
    )
    message.author = author
    return message


class TaskScheduler(BaseModel):
    """Drives due `scheduled_task` rows through the full QA pipeline on an event-driven wake loop."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    bot: SkipValidation[commands.Bot] = Field(
        ..., description="Discord bot used to resolve target guilds, channels, members, and DMs."
    )
    config: LLMConfig = Field(
        ..., description="Runtime LLM config checked for `schedules_enabled` and `ai_ban` gates."
    )
    run_scheduled_turn: SkipValidation[ScheduledTurnRunner] = Field(
        ..., description="Callback executing one scheduled `TurnSurface` through the QA pipeline."
    )
    engine: SkipValidation[AsyncEngine | None] = Field(
        default=None, description="Optional SQLite engine override for isolated tests."
    )

    _in_flight: LoopLocalRegistry[int, bool] = PrivateAttr(default_factory=LoopLocalRegistry)
    _deferred_until: LoopLocalRegistry[int, datetime] = PrivateAttr(
        default_factory=LoopLocalRegistry
    )
    _wake_event: LoopLocalEvent = PrivateAttr(default_factory=LoopLocalEvent)
    _runner_task: asyncio.Task[None] | None = PrivateAttr(default=None)
    _runner_loop: asyncio.AbstractEventLoop | None = PrivateAttr(default=None)
    _tasks: set[asyncio.Task[None]] = PrivateAttr(default_factory=set)

    @property
    def is_running(self) -> bool:
        """Returns whether the background wake loop is active on the current event loop."""
        if self._runner_task is None or self._runner_task.done():
            return False
        try:
            return self._runner_loop is asyncio.get_running_loop()
        except RuntimeError:
            return False

    def start(self) -> asyncio.Task[None]:
        """Starts the event-driven scheduler loop on the running event loop (idempotent)."""
        loop = asyncio.get_running_loop()
        if self._runner_loop is not None and self._runner_loop is not loop:
            self._runner_task = None
            self._runner_loop = None
            self._tasks = set()
        if self._runner_task is not None and not self._runner_task.done():
            return self._runner_task
        self._runner_loop = loop
        self._runner_task = asyncio.create_task(coro=self._run_loop(), name="scheduled-task-loop")
        return self._runner_task

    def stop(self) -> asyncio.Task[None] | None:
        """Cancels the background scheduler loop if running on the current loop and returns it."""
        task = self._runner_task
        task_loop = self._runner_loop
        self._runner_task = None
        self._runner_loop = None
        if task is None or task.done():
            return None
        try:
            current_loop = asyncio.get_running_loop()
        except RuntimeError:
            return None
        if task_loop is current_loop:
            task.cancel()
            return task
        return None

    def notify(self) -> None:
        """Wakes the scheduler loop immediately to recompute its next wake deadline."""
        self._wake_event.set()

    def _prune_active_deferred(self, now: datetime) -> dict[int, datetime]:
        """Drops expired deferral entries and returns currently active `{task_id: retry_at}`."""
        active: dict[int, datetime] = {}
        for task_id, retry_at in self._deferred_until.items():
            if retry_at <= now:
                self._deferred_until.pop(key=task_id)
            else:
                active[task_id] = retry_at
        return active

    async def _compute_wait_seconds(self, now: datetime | None = None) -> float:
        """Computes seconds to sleep until the next task starts generating or leaves deferral."""
        if not self.config.schedules_enabled:
            return SCHEDULER_MAX_SLEEP_SECONDS
        now_taipei = as_taipei(dt=now) if now is not None else database_now()
        active_deferred = self._prune_active_deferred(now=now_taipei)
        skip_ids = tuple(set(self._in_flight.keys()) | set(active_deferred))
        next_db_run = await get_next_scheduled_run(exclude_ids=skip_ids, engine=self.engine)
        candidates: list[datetime] = list(active_deferred.values())
        if next_db_run is not None:
            candidates.append(next_db_run - timedelta(seconds=SCHEDULE_PREPARE_SECONDS))
        if not candidates:
            return SCHEDULER_MAX_SLEEP_SECONDS
        remaining = (min(candidates) - now_taipei).total_seconds()
        if remaining <= 0:
            return 0.0
        return min(remaining, SCHEDULER_MAX_SLEEP_SECONDS)

    async def _run_loop(self) -> None:
        """Polls due tasks and sleeps until the next deadline or wake notification."""
        while True:
            wake_event = self._wake_event.get()
            # Clear before querying SQLite so any concurrent commit + `notify()` wakes immediately.
            wake_event.clear()
            try:
                await self.poll_once()
                delay = await self._compute_wait_seconds()
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                # Broad on purpose: transient DB/runtime errors must back off rather than stop the
                # background scheduler for the lifetime of the process.
                logfire.error(
                    "scheduled task poll failed; retrying after backoff",
                    error_type=type(exc).__name__,
                    _exc_info=exc,
                )
                delay = SCHEDULER_ERROR_BACKOFF_SECONDS
            if delay <= 0:
                continue
            with contextlib.suppress(TimeoutError):
                await asyncio.wait_for(fut=wake_event.wait(), timeout=delay)

    async def poll_once(self, now: datetime | None = None, await_tasks: bool = False) -> int:
        """Dispatches every eligible task due within `SCHEDULE_PREPARE_SECONDS` and not in flight.

        Args:
            now (datetime | None): Reference timestamp (defaults to current Asia/Taipei time).
            await_tasks (bool): When True, awaits dispatched tasks before returning (for tests).

        Returns:
            int: Number of due tasks dispatched during this poll.
        """
        if not self.config.schedules_enabled:
            return 0
        now_taipei = as_taipei(dt=now) if now is not None else database_now()
        active_deferred = self._prune_active_deferred(now=now_taipei)
        skip_ids = tuple(set(self._in_flight.keys()) | set(active_deferred))
        due_tasks = await list_due_schedules(
            now=now_taipei + timedelta(seconds=SCHEDULE_PREPARE_SECONDS),
            exclude_ids=skip_ids,
            engine=self.engine,
        )
        dispatched = 0
        pending: list[asyncio.Task[None]] = []
        for task in due_tasks:
            if self._in_flight.get(key=task.id):
                continue
            self._in_flight.set(key=task.id, value=True)
            dispatched += 1
            if await_tasks:
                pending.append(
                    asyncio.create_task(
                        coro=self._run_guarded(task=task, now=now_taipei),
                        name=f"scheduled-task-{task.id}",
                    )
                )
            else:
                spawn_tracked(
                    coro=self._run_guarded(task=task, now=now_taipei),
                    tasks=self._tasks,
                    name=f"scheduled-task-{task.id}",
                )
        if pending:
            await asyncio.gather(*pending)
        return dispatched

    async def _run_guarded(self, task: ScheduledTask, now: datetime) -> None:
        """Processes `task`, records defer backoff when untouched, and releases in-flight state."""
        deferred = False
        try:
            deferred = await self._process_due_task(task=task, now=now)
        except Exception:
            # Treat unexpected pre-claim failures as deferred so the loop backs off instead of
            # hot-spinning on an unchanged due row.
            deferred = True
            raise
        finally:
            if deferred:
                self._deferred_until.set(
                    key=task.id, value=now + timedelta(seconds=SCHEDULER_DEFER_RETRY_SECONDS)
                )
            else:
                self._deferred_until.pop(key=task.id)
            self._in_flight.pop(key=task.id)
            self.notify()

    async def _member_can_post_in_guild_channel(
        self, channel: object, member: Member
    ) -> bool | None:
        """Returns whether `member` can view and post in `channel`, or None on unresolvable parent."""
        if isinstance(channel, Thread):
            parent: object | None = channel.parent
            if parent is None and channel.parent_id is not None:
                parent = self.bot.get_channel(channel.parent_id)
                if parent is None:
                    parent = await self.bot.fetch_channel(channel.parent_id)
            perm_target: object = parent if parent is not None else channel
            permissions_for = getattr(perm_target, "permissions_for", None)
            if permissions_for is None:
                return None
            try:
                perms = permissions_for(member)
            except ClientException:
                return None
            return bool(
                perms.view_channel
                and perms.send_messages_in_threads
                and (not channel.locked or perms.manage_threads)
            )
        permissions_for = getattr(channel, "permissions_for", None)
        if permissions_for is None:
            return None
        try:
            perms = permissions_for(member)
        except ClientException:
            return None
        return bool(perms.view_channel and perms.send_messages)

    async def _resolve_guild_target(self, task: ScheduledTask, now: datetime) -> _ResolvedTarget:
        """Resolves guild channel, member, and permissions; defers on outage, auto-stops on revoke."""
        channel = self.bot.get_channel(task.channel_id)
        if channel is None:
            channel = await self.bot.fetch_channel(task.channel_id)
        guild = getattr(channel, "guild", None) or (
            self.bot.get_guild(task.guild_id) if task.guild_id is not None else None
        )
        if (
            guild is None
            or not hasattr(guild, "get_member")
            or getattr(guild, "unavailable", False)
        ):
            # Transient reconnect or Discord guild outage (`fetch_channel` attaches a bare
            # `nextcord.Object`): defer without permanently stopping the schedule.
            logfire.warn(
                "gen_reply scheduled task deferred: guild unavailable or uncached",
                task_id=task.id,
                user_id=task.user_id,
                guild_id=task.guild_id,
                channel_id=task.channel_id,
            )
            return "deferred"
        if guild.id != task.guild_id:
            logfire.warn(
                "gen_reply scheduled task auto-stopped: guild mismatch",
                task_id=task.id,
                user_id=task.user_id,
                guild_id=task.guild_id,
                channel_id=task.channel_id,
            )
            await stop_schedule_by_system(
                task_id=task.id, status="stopped", updated_at=now, engine=self.engine
            )
            return "stopped"
        member = guild.get_member(task.user_id)
        if member is None:
            member = await guild.fetch_member(task.user_id)
        allowed = await self._member_can_post_in_guild_channel(channel=channel, member=member)
        if allowed is None:
            logfire.warn(
                "gen_reply scheduled task auto-stopped: target channel lacks permission checks",
                task_id=task.id,
                user_id=task.user_id,
                guild_id=task.guild_id,
                channel_id=task.channel_id,
            )
            await stop_schedule_by_system(
                task_id=task.id, status="stopped", updated_at=now, engine=self.engine
            )
            return "stopped"
        if not allowed:
            logfire.warn(
                "gen_reply scheduled task auto-stopped: owner lost channel permissions",
                task_id=task.id,
                user_id=task.user_id,
                guild_id=task.guild_id,
                channel_id=task.channel_id,
            )
            await stop_schedule_by_system(
                task_id=task.id, status="stopped", updated_at=now, engine=self.engine
            )
            return "stopped"
        return channel, member, guild.id, False

    async def _resolve_target(self, task: ScheduledTask, now: datetime) -> _ResolvedTarget:
        """Resolves `(channel, author, guild_id, is_direct_message)` or returns `"deferred"`/`"stopped"`."""
        try:
            if task.guild_id is not None:
                return await self._resolve_guild_target(task=task, now=now)
            user = self.bot.get_user(task.user_id)
            if user is None:
                user = await self.bot.fetch_user(task.user_id)
            dm_channel = user.dm_channel or await user.create_dm()
            return dm_channel, user, None, True
        except (Forbidden, NotFound) as exc:
            report_discord_failure(
                error=exc,
                not_found_message="gen_reply scheduled task target not found; auto-stopping",
                not_found_level="warn",
                not_found_exc_info=False,
                forbidden_message="gen_reply scheduled task missing access; auto-stopping",
                other_message="gen_reply scheduled task target resolution failed",
                task_id=task.id,
                user_id=task.user_id,
                guild_id=task.guild_id,
                channel_id=task.channel_id,
            )
            await stop_schedule_by_system(
                task_id=task.id, status="stopped", updated_at=now, engine=self.engine
            )
            return "stopped"
        except HTTPException as exc:
            logfire.warn(
                "gen_reply scheduled task target lookup hit transient Discord error",
                task_id=task.id,
                user_id=task.user_id,
                guild_id=task.guild_id,
                channel_id=task.channel_id,
                status=exc.status,
                code=exc.code,
                _exc_info=exc,
            )
            return "deferred"

    async def _handle_due_task_denial(
        self, task: ScheduledTask, denial: AIAccessDenial, now: datetime
    ) -> None:
        """Stops or advances a denied scheduled task and records quota denials in `reply.db`."""
        if denial.kind == "ban" or isinstance(task.spec, OnceSchedule):
            await stop_schedule_by_system(
                task_id=task.id, status="stopped", updated_at=now, engine=self.engine
            )
            logfire.info(
                "gen_reply scheduled task stopped due to active AI restriction",
                task_id=task.id,
                user_id=task.user_id,
                restriction=denial.kind,
            )
        else:
            next_future = compute_next_run(spec=task.spec, after=now)
            next_status: ScheduleStatus = "active" if next_future is not None else "completed"
            await update_schedule_after_fire(
                task_id=task.id,
                created_at=task.created_at,
                status=next_status,
                next_run_at=next_future,
                last_run_at=None,
                run_count=task.run_count,
                updated_at=now,
                engine=self.engine,
            )
            logfire.info(
                "gen_reply recurring scheduled task skipped due to active AI restriction",
                task_id=task.id,
                user_id=task.user_id,
                restriction=denial.kind,
                next_run_at=(
                    next_future.isoformat(timespec="seconds") if next_future is not None else None
                ),
            )
        if denial.kind == "quota":
            await record_access_denial(
                restriction=denial.kind,
                surface="scheduled",
                user_id=task.user_id,
                guild_id=task.guild_id,
                channel_id=task.channel_id,
                content=task.prompt,
                notice_sent="suppressed",
                remaining_seconds=denial.remaining_seconds,
            )

    async def _process_due_task(self, task: ScheduledTask, now: datetime) -> bool:
        """Applies staleness, research-thread, ban and permission checks, then runs the turn.

        Returns:
            bool: True when the task was temporarily deferred without updating SQLite.
        """
        due_at = task.next_run_at or now
        deliver_at = asyncio.get_running_loop().time() + (due_at - now).total_seconds()
        if (
            isinstance(task.spec, OnceSchedule)
            and (now - due_at).total_seconds() > ONCE_CATCHUP_WINDOW_SECONDS
        ):
            await stop_schedule_by_system(
                task_id=task.id, status="completed", updated_at=now, engine=self.engine
            )
            logfire.info(
                "gen_reply stale one-shot schedule expired without firing",
                task_id=task.id,
                user_id=task.user_id,
                scheduled_for=due_at.isoformat(timespec="seconds"),
            )
            return False

        if in_active_research_thread(bot=self.bot, channel_id=task.channel_id):
            logfire.debug(
                "gen_reply scheduled task deferred: active research thread",
                task_id=task.id,
                channel_id=task.channel_id,
            )
            return True

        # Asked for the run's own time, so a cooldown or quota window ending by then does not block it.
        run_at = max(now, due_at)
        denial = await check_ai_access_denial(user_id=task.user_id, config=self.config, now=run_at)
        if denial is None:
            denial = await check_ai_quota_denial(user_id=task.user_id, now=run_at)
        if denial is not None:
            await self._handle_due_task_denial(task=task, denial=denial, now=run_at)
            return False

        resolved = await self._resolve_target(task=task, now=now)
        if isinstance(resolved, str):
            return resolved == "deferred"
        await self._prepare_and_deliver(
            task=task, target=resolved, now=now, due_at=due_at, deliver_at=deliver_at
        )
        return False

    async def _prepare_and_deliver(
        self,
        task: ScheduledTask,
        target: tuple[object, User | Member, int | None, bool],
        now: datetime,
        due_at: datetime,
        deliver_at: float,
    ) -> None:
        """Generates the answer now and posts it at `deliver_at` on the event loop's clock.

        The row stays untouched until then, so a schedule stopped or removed meanwhile never posts
        and a restart generates it again.
        """
        channel, author, guild_id, is_direct_message = target
        # Everything past this run counts from its own time: from `now`, the next run of a task
        # prepared early would be this same one again.
        run_at = max(now, due_at)
        next_run_count = task.run_count + 1
        if isinstance(task.spec, OnceSchedule):
            post_status: ScheduleStatus = "completed"
            post_next_run: datetime | None = None
        elif task.spec.max_runs is not None and next_run_count >= task.spec.max_runs:
            post_status = "completed"
            post_next_run = None
        else:
            post_next_run = compute_next_run(spec=task.spec, after=run_at)
            post_status = "active" if post_next_run is not None else "completed"

        settled = False

        async def settle_run() -> bool:
            """Advances the row past this run, returning False when it is no longer active."""
            nonlocal settled
            claimed = await update_schedule_after_fire(
                task_id=task.id,
                created_at=task.created_at,
                status=post_status,
                next_run_at=post_next_run,
                last_run_at=run_at,
                run_count=next_run_count,
                updated_at=run_at,
                engine=self.engine,
            )
            settled = True
            return claimed

        async def claim_delivery() -> bool:
            """Waits until the task is due, then settles the run."""
            await asyncio.sleep(max(0.0, deliver_at - asyncio.get_running_loop().time()))
            claimed = await settle_run()
            if not claimed:
                logfire.info(
                    "gen_reply scheduled reply dropped: schedule cancelled before its time",
                    task_id=task.id,
                    user_id=task.user_id,
                )
            return claimed

        delayed = (
            isinstance(task.spec, OnceSchedule)
            and (now - due_at).total_seconds() > ONCE_DELAY_NOTICE_SECONDS
        )
        trigger = ScheduledTurnTrigger(
            task_id=task.id,
            owner_id=task.user_id,
            schedule_summary=format_schedule_english(spec=task.spec),
            scheduled_for=due_at,
            delayed=delayed,
        )
        synthetic_message = build_scheduled_message(
            bot=self.bot, channel=channel, author=author, prompt=task.prompt, now=run_at
        )
        guild_member_count = (
            extract_guild_member_count(guild=getattr(channel, "guild", None))
            or extract_guild_member_count(guild=self.bot.get_guild(guild_id))
            if guild_id is not None
            else None
        )
        surface = TurnSurface.for_scheduled(
            message=synthetic_message,
            trigger=trigger,
            guild_id=guild_id,
            is_direct_message=is_direct_message,
            guild_member_count=guild_member_count,
            claim_delivery=claim_delivery,
        )
        logfire.info(
            "gen_reply scheduled task firing",
            task_id=task.id,
            user_id=task.user_id,
            guild_id=guild_id,
            channel_id=getattr(channel, "id", task.channel_id),
            run_count=next_run_count,
            scheduled_for=due_at.isoformat(timespec="seconds"),
            delayed=delayed,
            prompt_chars=len(task.prompt),
            next_status=post_status,
        )
        try:
            await self.run_scheduled_turn(surface=surface, content=task.prompt, task_id=task.id)
        except Exception:
            if not settled:
                await settle_run()
            raise
        # A turn that failed before delivery still uses up its run, or the loop would regenerate it.
        if not settled:
            await settle_run()
