"""Cog that routes Discord messages and scheduled turns through the AI reply pipeline.

Holds process-wide state (gateway listeners, cached clients and toolkit, restart memory resume,
and last-resort failure reporting), while per-turn execution lives in `pipeline.py`.
"""

import math
import time
from typing import TypedDict, cast
import asyncio
from datetime import timedelta
from functools import cached_property

from openai import AsyncOpenAI
import logfire
from nextcord import Object, Message, NotFound, Forbidden, HTTPException, AllowedMentions
from nextcord.abc import Messageable
from nextcord.ext import tasks, commands

from discordbot.typings.llm import LLMConfig
from discordbot.utils.ai_ban import (
    AccessDenialNotice,
    record_access_denial,
    check_ai_access_denial,
    allow_public_ban_notice,
)
from discordbot.utils.ai_quota import check_ai_quota_denial, allow_public_quota_notice
from discordbot.utils.mentions import is_addressed_to_bot
from discordbot.utils.timezone import as_taipei, database_now
from discordbot.utils.usage_log import UsageRecorder
from discordbot.utils.llm_errors import llm_status_code, extract_friendly_error
from discordbot.utils.reply_users import extract_reply_user_identity
from discordbot.utils.asyncio_locks import spawn_tracked
from discordbot.utils.model_pricing import MODEL_INFO_REFRESH_MINUTES, refresh_model_info
from discordbot.utils.sqlite_config import ensure_database_upgraded
from discordbot.cogs.gen_reply.regen import ReplyRegenerator
from discordbot.cogs.gen_reply.v2_ui import (
    V2StaticView,
    v2_message_flags,
    build_failure_notice_container,
    render_failure_notice_plain_text,
    build_restriction_notice_container,
)
from discordbot.utils.discord_errors import (
    is_payload_too_large,
    is_reply_target_gone,
    report_discord_failure,
)
from discordbot.utils.llm_transcript import USAGE_FOOTER_RE
from discordbot.utils.media_delivery import MediaDeliveryPlanner, build_media_delivery_planner
from discordbot.cogs.gen_reply.answer import RegenOptions
from discordbot.cogs.gen_reply.context import current_turn_text_file_bytes
from discordbot.cogs.gen_reply.surface import TurnSurface
from discordbot.cogs.gen_reply.toolkit import ReplyToolkit
from discordbot.cogs.gen_reply.pipeline import ReplyPipeline
from discordbot.typings.context_budgets import MAX_CURRENT_TURN_TEXT_FILE_BYTES
from discordbot.cogs.gen_reply.scheduler import TaskScheduler
from discordbot.services.memory.pipeline import resume_after_restart
from discordbot.cogs.gen_reply.turn_state import (
    TurnDiagnostics,
    dispatched_model,
    turn_diagnostics,
    current_answer_streamer,
)
from discordbot.services.memory.git_history import memory_git
from discordbot.cogs.gen_reply.feedback_store import (
    InterruptedTurnRow,
    record_reply_failure,
    save_interrupted_turn,
    claim_interrupted_turns,
)
from discordbot.cogs.gen_reply.feedback_views import ReplyFeedbackView, PersonalRecapButton
from discordbot.cogs.gen_reply.schedule_store import stop_schedule_by_system
from discordbot.cogs.gen_reply.research_bridge import in_active_research_thread


class _MessageLogFields(TypedDict):
    """Statically typed non-underscored log fields for `**`-spreading into `logfire` calls."""

    user_id: int
    user_name: str
    display_name: str
    message_id: int
    channel_id: int
    guild_id: int | None
    guild_name: str | None


def _message_log_fields(surface: TurnSurface) -> _MessageLogFields:
    """Returns the standard Discord identifying fields for correlating one reply's logs."""
    message = surface.message
    guild = message.guild
    return {
        "user_id": message.author.id,
        "user_name": message.author.name,
        "display_name": message.author.display_name,
        "message_id": message.id,
        "channel_id": message.channel.id,
        "guild_id": surface.guild_id,
        "guild_name": guild.name if guild else None,
    }


class ReplyGeneratorCogs(commands.Cog):
    """Generates AI replies for Discord messages.

    Attributes:
        bot (commands.Bot): The Discord bot instance that owns this cog.
        config (LLMConfig): The LLM client configuration loaded for reply generation.
        usage_recorder (UsageRecorder): The per-reply usage-record writer.
    """

    def __init__(self, bot: commands.Bot) -> None:
        """Initializes the ReplyGeneratorCogs instance.

        Args:
            bot (commands.Bot): The Discord bot instance.
        """
        self.bot = bot
        self.config = LLMConfig()
        self.usage_recorder = UsageRecorder()
        # Tracked background tasks for the one-shot restart memory resume.
        self._tasks: set[asyncio.Task[None]] = set()
        self._resume_started = False
        # Taken at load, before the gateway connects, as `DiscordBot._started_at` is: the restart
        # sweep must not re-run a review this process stages ahead of `on_ready`.
        self._started_at = database_now()

    @cached_property
    def openai_client(self) -> AsyncOpenAI:
        """Returns the cached `AsyncOpenAI` client for LiteLLM-proxy calls."""
        return AsyncOpenAI(base_url=self.config.base_url, api_key=self.config.api_key)

    @cached_property
    def toolkit(self) -> ReplyToolkit:
        """Returns the process-wide `ReplyToolkit` shared across turns."""
        return ReplyToolkit(
            bot=self.bot,
            openai_client=self.openai_client,
            config=self.config,
            on_schedule_change=self._notify_scheduler,
        )

    @cached_property
    def media_delivery(self) -> MediaDeliveryPlanner:
        """Returns the process-wide `MediaDeliveryPlanner` for attach-vs-host routing."""
        return build_media_delivery_planner()

    @cached_property
    def regenerator(self) -> ReplyRegenerator:
        """Returns the `ReplyRegenerator` handling `🔄` feedback-button clicks."""
        return ReplyRegenerator(
            bot=self.bot,
            config=self.config,
            slow_candidates=lambda user_id=None: self.toolkit.runtime_models.slow_candidates_for(
                user_id=user_id
            ),
            start_turn=self._start_turn,
        )

    @cached_property
    def scheduler(self) -> TaskScheduler:
        """Returns the process-wide `TaskScheduler` driving due inline scheduled tasks."""
        return TaskScheduler(
            bot=self.bot, config=self.config, run_scheduled_turn=self._run_scheduled_turn
        )

    def _notify_scheduler(self) -> None:
        """Wakes the background scheduler loop if it has been constructed."""
        if "scheduler" in self.__dict__:
            self.scheduler.notify()

    @commands.Cog.listener()
    async def on_ready(self) -> None:
        """Registers persistent feedback views, starts background loops, and resumes cut-off work."""
        if self._resume_started:
            return
        # Register once regardless of `feedback_enabled` so buttons on earlier replies keep working.
        view = ReplyFeedbackView(
            allow_regen=True, on_regen=self.regenerator.handle, config=self.config, bot=self.bot
        )
        view.add_item(item=PersonalRecapButton())
        self.bot.add_view(view)
        memory_git.start()
        if not self.price_table_task.is_running():
            self.price_table_task.start()
        if not self.scheduler.is_running:
            self.scheduler.start()
        self._resume_started = True
        spawn_tracked(
            coro=resume_after_restart(
                writer=lambda: self.toolkit.memory_writer,
                tasks=self._tasks,
                updated_before=self._started_at,
            ),
            tasks=self._tasks,
            name="memory-resume",
        )
        spawn_tracked(
            coro=self._answer_interrupted_turns(), tasks=self._tasks, name="interrupted-turns"
        )

    def cog_unload(self) -> None:
        """Stops background loops and stops git history if no memory cog remains."""
        self.price_table_task.cancel()
        if "scheduler" in self.__dict__:
            self.scheduler.stop()
        get_cog = getattr(self.bot, "get_cog", None)
        if memory_git.is_running and (get_cog is None or get_cog("MemoryCogs") is None):
            spawn_tracked(coro=memory_git.stop(), tasks=self._tasks, name="memory-git-stop")

    @tasks.loop(minutes=MODEL_INFO_REFRESH_MINUTES)
    async def price_table_task(self) -> None:
        """Refreshes the LiteLLM model price table off the event loop.

        Runs immediately on start to warm the cache, retries while degraded, and refreshes daily
        once upstream has succeeded.
        """
        try:
            await asyncio.to_thread(refresh_model_info)
        except Exception as exc:
            # Broad on purpose: an uncaught exception stops the tasks.loop permanently, and
            # nextcord's bound `_error` crashes silently on class methods (`_injected` arg).
            logfire.error(
                "model price table refresh failed; retrying next pass",
                error_type=type(exc).__name__,
                _exc_info=exc,
            )

    async def _deliver_failure_notice(
        self, surface: TurnSurface, friendly_error: str, error_type: str
    ) -> None:
        """Delivers a Components V2 failure card onto the streamed reply or as a fresh reply.

        Falls back to clipped plain text when Discord refuses the V2 card with `Forbidden` or
        HTTP 413 / `40005`.
        """
        streamer = current_answer_streamer.get()
        if streamer is not None and await streamer.land_failure(
            friendly_error=friendly_error, error_type=error_type
        ):
            return
        message = surface.message
        unparented_log = "Source message deleted before failure notice; sending unparented"
        container = build_failure_notice_container(
            friendly_error=friendly_error, error_type=error_type
        )
        try:
            await surface.send_or_unparented(
                view=V2StaticView(components=[container]),
                flags=v2_message_flags(),
                allowed_mentions=AllowedMentions.none(),
                unparented_log=unparented_log,
            )
            return
        except HTTPException as exc:
            if not (isinstance(exc, Forbidden) or is_payload_too_large(error=exc)):
                raise
            report_discord_failure(
                error=exc,
                forbidden_message="Failure notice V2 card refused; retrying as plain text",
                other_message=(
                    "Failure notice V2 card exceeded Discord payload limit; retrying as plain text"
                ),
                message_id=message.id,
                channel_id=message.channel.id,
                guild_id=surface.guild_id,
            )
        try:
            await surface.send_or_unparented(
                content=render_failure_notice_plain_text(
                    friendly_error=friendly_error, error_type=error_type
                ),
                allowed_mentions=AllowedMentions.none(),
                unparented_log=unparented_log,
            )
        except Forbidden as text_exc:
            report_discord_failure(
                error=text_exc,
                forbidden_message="Failure notice plain text refused; giving up",
                other_message="Failed to send failure notice plain text",
                message_id=message.id,
                channel_id=message.channel.id,
                guild_id=surface.guild_id,
            )

    async def _record_turn_failure(  # noqa: PLR0913 -- maps turn context and failure details to reply_failure
        self,
        surface: TurnSurface,
        exc: Exception,
        model: str | None,
        diagnostics: TurnDiagnostics | None,
        status_code: int | None,
        elapsed_seconds: float,
        had_reasoning: bool,
        had_content: bool,
    ) -> None:
        """Best-effort persists an unhandled turn failure to `reply.db`."""
        message = surface.message
        author_identity = extract_reply_user_identity(user=message.author)
        try:
            await record_reply_failure(
                source_message_id=message.id,
                guild_id=surface.guild_id,
                channel_id=message.channel.id,
                author_id=message.author.id,
                author_name=message.author.name,
                author_display_name=message.author.display_name,
                author_global_name=author_identity.global_name,
                author_avatar_url=author_identity.avatar_url,
                surface=surface.kind,
                route=diagnostics.route if diagnostics is not None else None,
                model=model,
                effort=diagnostics.effort if diagnostics is not None else None,
                backend=diagnostics.backend if diagnostics is not None else None,
                streaming=True,
                selected_tools=diagnostics.selected_tools if diagnostics is not None else None,
                error_type=type(exc).__name__,
                status_code=status_code,
                error_message=str(exc),
                elapsed_seconds=elapsed_seconds,
                had_reasoning=had_reasoning,
                had_content=had_content,
            )
        except Exception as record_error:
            # Broad on purpose: best-effort failure telemetry must never escape `_run_turn`.
            logfire.warn(
                "Failed to record reply_failure telemetry",
                message_id=message.id,
                error_type=type(record_error).__name__,
                _exc_info=record_error,
            )

    async def _save_interrupted_turn(self, surface: TurnSurface, is_rerun: bool) -> None:
        """Keeps a text turn the shutdown is cutting off, unless its answer is already on screen."""
        diagnostics = turn_diagnostics.get()
        if diagnostics is None or diagnostics.answered or diagnostics.route in ("IMAGE", "VIDEO"):
            return
        await save_interrupted_turn(
            source_message_id=surface.message.id,
            channel_id=surface.message.channel.id,
            is_rerun=is_rerun,
        )
        logfire.info("gen_reply turn cut off by shutdown", **_message_log_fields(surface=surface))

    async def _answer_interrupted_turns(self) -> None:
        """Answers again every text turn the previous shutdown cut off."""
        for turn in await claim_interrupted_turns():
            spawn_tracked(
                coro=self._answer_interrupted_turn(turn=turn),
                tasks=self._tasks,
                name="interrupted-turn",
            )

    async def _clear_unfinished_reply(self, channel: Messageable, source_message_id: int) -> bool:
        """Deletes every unfinished reply a cut-off turn left under its message.

        Read off the channel instead of kept at shutdown, since a send the shutdown overtakes
        reaches Discord without its message id ever coming back.

        Args:
            channel (Messageable): Channel the turn ran in.
            source_message_id (int): Message the turn was answering.

        Returns:
            bool: Whether the whole answer landed after all, which stays.
        """
        # Each reply's chunks, keyed by its latest one, since a buried preview is reposted whole.
        replies: dict[int, list[Message]] = {}
        # order-contract: a long answer's chunk replies to the chunk before it.
        async for sent in channel.history(
            limit=100, after=Object(id=source_message_id), oldest_first=True
        ):
            # An unfinished reply is always plain text, so a component card is never one to delete.
            if sent.author != self.bot.user or sent.reference is None or not sent.content:
                continue
            parent_id = sent.reference.message_id
            if parent_id == source_message_id:
                replies[sent.id] = [sent]
            elif parent_id is not None and parent_id in replies:
                replies[sent.id] = [*replies.pop(parent_id), sent]
        answered = False
        for chunks in replies.values():
            if any(USAGE_FOOTER_RE.search(string=f"\n\n{chunk.content}") for chunk in chunks):
                answered = True
                continue
            for chunk in chunks:
                await chunk.delete()
        return answered

    async def _answer_interrupted_turn(self, turn: InterruptedTurnRow) -> None:
        """Clears what `turn` left on screen and answers its message again.

        A turn cut off too long ago, or already on its second try, is only cleared.
        """
        max_downtime = timedelta(minutes=10)
        try:
            channel = cast(
                "Messageable",
                self.bot.get_channel(turn.channel_id)
                or await self.bot.fetch_channel(turn.channel_id),
            )
            answered = await self._clear_unfinished_reply(
                channel=channel, source_message_id=turn.source_message_id
            )
            downtime = database_now() - as_taipei(dt=turn.created_at)
            if answered or turn.is_rerun or downtime > max_downtime:
                return
            message = await channel.fetch_message(turn.source_message_id)
        except HTTPException as exc:
            report_discord_failure(
                error=exc,
                not_found_message="Interrupted turn's message is gone; not answering it",
                forbidden_message="Channel refused access to an interrupted turn",
                other_message="Failed to reach an interrupted turn's message",
                message_id=turn.source_message_id,
                channel_id=turn.channel_id,
            )
            return
        surface = TurnSurface.for_message(message=message)
        logfire.info(
            "gen_reply answering an interrupted turn again", **_message_log_fields(surface=surface)
        )
        await self._run_turn(surface=surface, content=message.content, is_rerun=True)

    async def _run_turn(self, surface: TurnSurface, content: str, is_rerun: bool = False) -> None:
        """Runs one turn and delivers a last-resort failure notice if an unhandled error escapes.

        Args:
            surface (TurnSurface): Where the turn runs.
            content (str): Raw message text of the turn.
            is_rerun (bool): Whether this answers an interrupted turn again. A second shutdown
                gives up on it, so a restart loop cannot keep paying for one message.
        """
        started_at = time.monotonic()
        message = surface.message
        dispatched_model.set(None)
        current_answer_streamer.set(None)
        turn_diagnostics.set(TurnDiagnostics())
        try:
            await self._start_turn(surface=surface, content=content)
        except asyncio.CancelledError:
            # Only a shutdown cancels a turn: `Client.run` cancels every task and waits for them.
            await self._save_interrupted_turn(surface=surface, is_rerun=is_rerun)
            raise
        except Exception as e:
            # `Client.close` can drop its HTTP session before the cancel arrives, and a turn waiting
            # on Discord then fails instead.
            if self.bot.is_closed():
                logfire.warn(
                    "gen_reply turn failed during shutdown",
                    **_message_log_fields(surface=surface),
                    error_type=type(e).__name__,
                    _exc_info=e,
                )
                await self._save_interrupted_turn(surface=surface, is_rerun=is_rerun)
                return
            elapsed_seconds = time.monotonic() - started_at
            status_code = llm_status_code(exc=e)
            model = dispatched_model.get()
            diagnostics = turn_diagnostics.get()
            streamer = current_answer_streamer.get()
            had_reasoning = bool(streamer.reasoning_content) if streamer is not None else False
            had_content = streamer.content_started if streamer is not None else False
            logfire.error(
                "gen_reply failed",
                **_message_log_fields(surface=surface),
                model=model,
                streaming=True,
                elapsed_seconds=elapsed_seconds,
                status_code=status_code,
                error_type=type(e).__name__,
                _exc_info=True,
            )
            try:
                await self._deliver_failure_notice(
                    surface=surface,
                    friendly_error=extract_friendly_error(exc=e),
                    error_type=type(e).__name__,
                )
            except Exception as report_error:
                # Broad on purpose: this is the last-resort user notice; nothing above it can
                # recover, and it must not displace the original failure.
                logfire.warn(
                    "failed to deliver the pipeline failure notice",
                    message_id=message.id,
                    error_type=type(report_error).__name__,
                    _exc_info=report_error,
                )
            await self._record_turn_failure(
                surface=surface,
                exc=e,
                model=model,
                diagnostics=diagnostics,
                status_code=status_code,
                elapsed_seconds=elapsed_seconds,
                had_reasoning=had_reasoning,
                had_content=had_content,
            )
        finally:
            dispatched_model.set(None)
            current_answer_streamer.set(None)
            turn_diagnostics.set(None)

    async def _run_scheduled_turn(self, surface: TurnSurface, content: str, task_id: int) -> None:
        """Runs one scheduled QA turn, auto-stopping on `403`/`404` without posting error embeds."""
        started_at = time.monotonic()
        dispatched_model.set(None)
        current_answer_streamer.set(None)
        turn_diagnostics.set(TurnDiagnostics())
        try:
            await self._start_turn(surface=surface, content=content)
        except (Forbidden, NotFound) as exc:
            report_discord_failure(
                error=exc,
                not_found_message="gen_reply scheduled delivery target not found; auto-stopping",
                not_found_level="warn",
                not_found_exc_info=False,
                forbidden_message="gen_reply scheduled delivery missing access; auto-stopping",
                other_message="gen_reply scheduled delivery failed",
                task_id=task_id,
                **_message_log_fields(surface=surface),
            )
            await stop_schedule_by_system(task_id=task_id, status="stopped")
            self._notify_scheduler()
        except Exception as exc:
            elapsed_seconds = time.monotonic() - started_at
            status_code = llm_status_code(exc=exc)
            model = dispatched_model.get()
            diagnostics = turn_diagnostics.get()
            streamer = current_answer_streamer.get()
            had_reasoning = bool(streamer.reasoning_content) if streamer is not None else False
            had_content = streamer.content_started if streamer is not None else False
            logfire.error(
                "gen_reply scheduled turn failed",
                task_id=task_id,
                **_message_log_fields(surface=surface),
                model=model,
                streaming=True,
                elapsed_seconds=elapsed_seconds,
                status_code=status_code,
                error_type=type(exc).__name__,
                _exc_info=True,
            )
            await self._record_turn_failure(
                surface=surface,
                exc=exc,
                model=model,
                diagnostics=diagnostics,
                status_code=status_code,
                elapsed_seconds=elapsed_seconds,
                had_reasoning=had_reasoning,
                had_content=had_content,
            )
        finally:
            dispatched_model.set(None)
            current_answer_streamer.set(None)
            turn_diagnostics.set(None)

    @staticmethod
    async def _refuse_oversized_text_files(
        surface: TurnSurface, text_file_bytes: int, notify: bool
    ) -> None:
        """Logs a turn refused over `MAX_CURRENT_TURN_TEXT_FILE_BYTES`, replying when `notify` is set."""
        message = surface.message
        logfire.info(
            "gen_reply refused oversized text attachments",
            **_message_log_fields(surface=surface),
            text_file_bytes=text_file_bytes,
            limit_bytes=MAX_CURRENT_TURN_TEXT_FILE_BYTES,
            notify=notify,
        )
        if not notify:
            return
        # Rounded up so a total just past the limit never reads as equal to it.
        size_kb = math.ceil(text_file_bytes / 100) / 10
        limit_kb = MAX_CURRENT_TURN_TEXT_FILE_BYTES // 1000
        try:
            await surface.send(
                content=(
                    f"這次要讀的文字或程式碼檔案（含回覆或轉發訊息裡的）合計約 {size_kb:,.1f} KB，"
                    f"超過單次 {limit_kb} KB 的上限，這則先不處理。"
                    "請把檔案拆成幾次傳，或只貼出需要看的部分。"
                )
            )
        except HTTPException as exc:
            # The notice means nothing without its message, so it is not sent unparented.
            if is_reply_target_gone(error=exc):
                logfire.info(
                    "gen_reply oversized text attachments' message is gone", message_id=message.id
                )
                return
            report_discord_failure(
                error=exc,
                forbidden_message="gen_reply cannot send the oversized text attachment notice",
                other_message="failed to send the oversized text attachment notice",
                message_id=message.id,
                channel_id=message.channel.id,
                guild_id=surface.guild_id,
            )

    async def _start_turn(
        self, surface: TurnSurface, content: str, regen: RegenOptions | None = None
    ) -> int | None:
        """Dispatches `ReplyPipeline` on the turn's prompt, or silently ignores empty prompts.

        Refuses a turn over `MAX_CURRENT_TURN_TEXT_FILE_BYTES` before the pipeline starts, returning
        None (a regen gets no channel notice, as its caller reports the None).
        """
        message = surface.message
        guild = message.guild
        if (
            getattr(guild, "roles", None) is None
            and surface.guild_id is not None
            and hasattr(self.bot, "get_guild")
        ):
            guild = self.bot.get_guild(surface.guild_id)
        user_prompt = self.toolkit.input_builder.get_user_prompt(content=content, guild=guild)
        has_attachment = bool(message.attachments or message.stickers)
        is_forward = bool(message.snapshots)
        # Merge rather than fallback-only: guild forwards carry a `<@bot>` trigger comment that
        # may survive mention-stripping, and media routes still need the forwarded request text.
        if is_forward and (
            forwarded := self.toolkit.input_builder.forwarded_request_text(message=message)
        ):
            user_prompt = f"{user_prompt}\n{forwarded}".strip() if user_prompt else forwarded

        if not user_prompt and not has_attachment and not is_forward:
            if regen is not None:
                return None
            logfire.debug(
                "gen_reply empty prompt; ignored", **_message_log_fields(surface=surface)
            )
            return None

        logfire.info(
            "gen_reply received",
            **_message_log_fields(surface=surface),
            prompt_chars=len(user_prompt),
            has_attachment=has_attachment,
            attachment_count=len(message.attachments),
            sticker_count=len(message.stickers),
            is_dm=surface.guild_id is None,
        )
        text_file_bytes = current_turn_text_file_bytes(
            builder=self.toolkit.input_builder, message=message, guild_id=surface.guild_id
        )
        if text_file_bytes > MAX_CURRENT_TURN_TEXT_FILE_BYTES:
            await self._refuse_oversized_text_files(
                surface=surface, text_file_bytes=text_file_bytes, notify=regen is None
            )
            return None
        return await ReplyPipeline(
            config=self.config,
            media_delivery=self.media_delivery,
            usage_recorder=self.usage_recorder,
            toolkit=self.toolkit,
            surface=surface,
            user_prompt=user_prompt,
            regen=regen,
        ).run()

    @commands.Cog.listener()
    async def on_message(self, message: Message) -> None:
        """Listens for messages and handles AI reply generation.

        Args:
            message (Message): The message that was sent.
        """
        if message.author.bot:
            return

        if not is_addressed_to_bot(message=message, bot_user=self.bot.user):
            return

        denial = await check_ai_access_denial(user_id=message.author.id, config=self.config)
        if denial is None:
            denial = await check_ai_quota_denial(user_id=message.author.id)
        if denial is not None:
            should_post = (
                allow_public_quota_notice(channel_id=message.channel.id, user_id=message.author.id)
                if denial.kind == "quota"
                else allow_public_ban_notice(
                    channel_id=message.channel.id, user_id=message.author.id
                )
            )
            log_event = {
                "ban": "gen_reply blocked banned user",
                "cooldown": "gen_reply blocked cooled-down user",
                "quota": "gen_reply blocked quota-exceeded user",
            }[denial.kind]
            logfire.info(
                log_event,
                restriction=denial.kind,
                remaining_seconds=denial.remaining_seconds,
                user_id=message.author.id,
                user_name=message.author.name,
                display_name=message.author.display_name,
                message_id=message.id,
                channel_id=message.channel.id,
                guild_id=message.guild.id if message.guild else None,
                guild_name=message.guild.name if message.guild else None,
                notice_sent=should_post,
            )
            notice_sent: AccessDenialNotice = "suppressed"
            if should_post:
                try:
                    restriction_card = build_restriction_notice_container(
                        restriction=denial.kind, notice=denial.notice
                    )
                    await message.reply(
                        view=V2StaticView(components=[restriction_card]),
                        flags=v2_message_flags(),
                        allowed_mentions=AllowedMentions.none(),
                    )
                    notice_sent = "public"
                except HTTPException as exc:
                    notice_label = {
                        "ban": "ban notice",
                        "cooldown": "cooldown notice",
                        "quota": "quota notice",
                    }[denial.kind]
                    if not isinstance(exc, NotFound) and is_reply_target_gone(error=exc):
                        logfire.info(
                            f"gen_reply {notice_label}'s message is gone",
                            restriction=denial.kind,
                            message_id=message.id,
                            channel_id=message.channel.id,
                            user_id=message.author.id,
                            code=exc.code,
                            error_type=type(exc).__name__,
                        )
                    else:
                        report_discord_failure(
                            error=exc,
                            not_found_message=f"gen_reply {notice_label}'s message is gone",
                            forbidden_message=f"gen_reply cannot send {notice_label} in this channel",
                            other_message=f"failed to send gen_reply {notice_label}",
                            message_id=message.id,
                            channel_id=message.channel.id,
                            user_id=message.author.id,
                        )
            author_identity = extract_reply_user_identity(user=message.author)
            await record_access_denial(
                restriction=denial.kind,
                surface="gateway",
                user_id=message.author.id,
                user_name=message.author.name,
                user_display_name=message.author.display_name,
                user_global_name=author_identity.global_name,
                user_avatar_url=author_identity.avatar_url,
                guild_id=message.guild.id if message.guild else None,
                channel_id=message.channel.id,
                source_message_id=message.id,
                content=message.content,
                notice_sent=notice_sent,
                remaining_seconds=denial.remaining_seconds,
            )
            return

        # Yield active research threads to `ResearchCogs` until the report lands.
        surface = TurnSurface.for_message(message=message)
        if in_active_research_thread(bot=self.bot, channel_id=message.channel.id):
            logfire.debug(
                "gen_reply skipped: the research cog is still writing into this thread",
                **_message_log_fields(surface=surface),
            )
            return

        await self._run_turn(surface=surface, content=message.content)


def setup(bot: commands.Bot) -> None:
    """Upgrades `reply.db` and adds `ReplyGeneratorCogs` to the bot.

    Args:
        bot (commands.Bot): The Discord bot instance.
    """
    ensure_database_upgraded(section="reply")
    bot.add_cog(cog=ReplyGeneratorCogs(bot=bot), override=True)
