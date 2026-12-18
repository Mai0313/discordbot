"""Deep-research cog: long-running Gemini managed-agent research delivered in a Discord thread.

Triggered either by a `<deep-research>` marker from `gen_reply` or by `/deep_research`. Opens a
thread, runs `RuntimeModelCatalog.antigravity_model` in a tracked background task, and posts the
cited report there while pinging the requester.

Runs the research itself direct to Google (`gemini_api_key`, no proxy) via the Interactions API
(`agent.py`), rides the LiteLLM proxy (`responses_client`) for best-effort thread-title
generation, and persists sessions in `reply.db` for restart resume (`store=True`).
"""

from typing import TYPE_CHECKING, Literal, cast
from functools import cached_property
import contextlib

from google import genai
from openai import AsyncOpenAI, OpenAIError
import logfire
import nextcord
from nextcord import (
    Embed,
    Locale,
    Thread,
    Message,
    NotFound,
    Forbidden,
    Interaction,
    SlashOption,
    HTTPException,
    AllowedMentions,
)
from nextcord.ext import commands
from google.genai.types import HttpOptions

from discordbot.utils.llm import create_text_or_none
from discordbot.typings.llm import LLMConfig
from discordbot.utils.ai_ban import reject_restricted_slash_interaction

# Imported as a module so a test that swaps one store call on it reaches this cog.
from discordbot.cogs.research import database as db
from discordbot.typings.colors import DISCORD_RED
from discordbot.typings.emojis import RESEARCH_EMOJI
from discordbot.typings.models import RuntimeModelCatalog
from discordbot.utils.ai_quota import (
    ensure_anchored_window_started,
    reject_quota_exceeded_slash_interaction,
)
from discordbot.utils.timezone import database_now
from discordbot.utils.reactions import update_reaction
from discordbot.typings.commands import INSTALL_CONTEXTS, INTERACTION_CONTEXTS
from discordbot.typings.timeouts import THREAD_TITLE_TIMEOUT_SECONDS
from discordbot.utils.llm_errors import extract_friendly_error
from discordbot.utils.reply_users import extract_reply_user_identity
from discordbot.cogs.research.agent import (
    ResearchResult,
    stream_antigravity,
    resume_research_stream,
)
from discordbot.utils.asyncio_locks import KeyedLockManager, spawn_tracked
from discordbot.utils.sqlite_config import ensure_database_upgraded
from discordbot.utils.discord_errors import is_reply_target_gone, report_discord_failure
from discordbot.utils.llm_transcript import render_usage_footer
from discordbot.utils.media_delivery import build_media_delivery_planner
from discordbot.cogs.research.prompts import THREAD_TITLE_PROMPT, RESEARCH_SYSTEM_INSTRUCTION
from discordbot.utils.research_access import research_access_denial
from discordbot.cogs.research.delivery import deliver_report, owner_allowed_mentions
from discordbot.cogs.research.streaming import RESEARCHING_PREFIX, ResearchProgressStreamer

if TYPE_CHECKING:
    import asyncio

    from nextcord import Guild, TextChannel

# Shared agent label for the opening status line and live progress header.
RESEARCH_LABEL = "Antigravity"
# Safety margin below Discord's 100-char thread name limit.
THREAD_NAME_MAX = 90

type StartOutcome = Literal["started", "exists", "unsupported", "forbidden", "error"]
RESEARCHING_STATUS = f"{RESEARCHING_PREFIX} ({RESEARCH_LABEL})"
RESEARCH_FAILED_STATUS = f"-# Research failed ({RESEARCH_LABEL})"


def _fallback_thread_name(brief: str) -> str:
    """Returns the brief's first non-empty line, trimmed to `THREAD_NAME_MAX`."""
    first_line = next((line.strip() for line in brief.splitlines() if line.strip()), "")
    title = first_line or "深度研究"
    return title[:THREAD_NAME_MAX]


def _launch_reply(outcome: StartOutcome, thread_id: int | None) -> str:
    """Returns the user-facing status message for a launch that ended with `outcome`."""
    if outcome == "started":
        return f"開好了:<#{thread_id}>"
    if outcome == "exists":
        return f"你已經有一個深度研究在進行了:<#{thread_id}>"
    if outcome == "unsupported":
        return "深度研究只能在伺服器的一般文字頻道開(私訊或討論串裡開不了新的 thread)"
    if outcome == "forbidden":
        return "我在這個頻道的權限不夠,開不了研究串"
    return "開研究串失敗了,等等再試一次"


def _terminal_phase(status: str) -> db.ResearchPhase:
    """Maps a terminal interaction status onto a stored phase."""
    if status == "completed":
        return "done"
    if status == "cancelled":
        return "cancelled"
    return "failed"


class ResearchCogs(commands.Cog):
    """Owns the deep-research thread lifecycle, slash command, and restart resume."""

    def __init__(self, bot: commands.Bot) -> None:
        """Initializes the research cog.

        Args:
            bot (commands.Bot): The Discord bot instance.
        """
        self.bot = bot
        self.config = LLMConfig()
        self.runtime_models = RuntimeModelCatalog()
        self.media_delivery = build_media_delivery_planner()
        # Serializes per-owner check-then-create for the one-active-research limit.
        self._owner_locks: KeyedLockManager[int] = KeyedLockManager()
        self._tasks: set[asyncio.Task[None]] = set()
        # Checked by gen_reply so QA skips threads this cog is actively writing to.
        self._active_threads: set[int] = set()
        self._resume_started = False
        # Captured before on_ready so restart resume skips sessions launched by this process.
        self._started_at = database_now()

    @cached_property
    def interactions_client(self) -> genai.Client:
        """Returns the direct-to-Google Gemini Interactions client, built lazily on first use.

        Raises `ValueError` when `gemini_api_key` is missing.
        """
        # Pinned to v1beta like ReplyToolkit.gemini_client: preview agents are not served on v1.
        return genai.Client(
            api_key=self.config.gemini_api_key, http_options=HttpOptions(api_version="v1beta")
        )

    @cached_property
    def responses_client(self) -> AsyncOpenAI:
        """Returns the LiteLLM-proxy Responses client for thread-title generation."""
        return AsyncOpenAI(base_url=self.config.base_url, api_key=self.config.api_key)

    def is_research_thread(self, channel_id: int) -> bool:
        """Returns whether `channel_id` is a research thread the cog is actively driving.

        Args:
            channel_id (int): Discord channel or thread ID to check.
        """
        return channel_id in self._active_threads

    def _system_instruction(self) -> str:
        """Returns the research agent system instruction with today's date appended."""
        return f"{RESEARCH_SYSTEM_INSTRUCTION}\n\nToday's date: {database_now():%Y-%m-%d}."

    async def _generate_thread_name(self, brief: str) -> str:
        """Returns a short thread title generated via `triage_model`, or `_fallback_thread_name`."""
        try:
            raw = await create_text_or_none(
                client=self.responses_client,
                model=self.runtime_models.triage_model,
                instructions=THREAD_TITLE_PROMPT,
                user_text=brief,
                end_user_id="deep-research",
                timeout_seconds=THREAD_TITLE_TIMEOUT_SECONDS,
            )
        # Raised by responses_client on empty OPENAI_API_KEY; create_text_or_none absorbs calls.
        except OpenAIError:
            logfire.info(
                "no proxy key for the deep research thread title; using the brief's first line"
            )
            raw = None
        title = next(
            (line.strip().strip('"') for line in (raw or "").splitlines() if line.strip()), ""
        )
        return (title or _fallback_thread_name(brief=brief))[:THREAD_NAME_MAX]

    async def launch(
        self, message: "Message", brief: str, anchor: "Message | None" = None
    ) -> None:
        """Opens a thread from a `<deep-research>` QA marker and starts the research run.

        Args:
            message (Message): User message whose author owns the research session.
            brief (str): Research brief extracted from the marker.
            anchor (Message | None): Message to attach the thread to; defaults to `message`.
        """
        if not self.config.gemini_key_configured:
            return
        outcome, thread_id = await self._start_for(
            owner_id=message.author.id, brief=brief, anchor=anchor or message, owner=message.author
        )
        if outcome == "started":
            return
        try:
            await message.reply(content=_launch_reply(outcome=outcome, thread_id=thread_id))
        # Broad: launch already ended; raising would make research_bridge report a dropped brief.
        except Exception as exc:
            if (
                isinstance(exc, HTTPException)
                and not isinstance(exc, NotFound)
                and is_reply_target_gone(error=exc)
            ):
                logfire.info(
                    "deep research's request is gone before it could say why it did not start",
                    message_id=message.id,
                    channel_id=message.channel.id,
                    code=exc.code,
                    error_type=type(exc).__name__,
                )
                return
            report_discord_failure(
                error=exc,
                not_found_message=(
                    "deep research's request is gone before it could say why it did not start"
                ),
                forbidden_message="deep research cannot say why it did not start",
                other_message="failed to say why deep research did not start",
                message_id=message.id,
                channel_id=message.channel.id,
            )

    @nextcord.slash_command(
        name="deep_research",
        description="Kick off a long, cited deep-research report in a thread.",
        name_localizations={Locale.zh_TW: "深度研究", Locale.ja: "ディープリサーチ"},
        description_localizations={
            Locale.zh_TW: "開一條 thread 進行帶引用的深度研究(耗時數分鐘,完成後標記你)",
            Locale.ja: "スレッドで引用付きのディープリサーチを実行します（数分かかり、完了時にメンションします）。",
        },
        nsfw=False,
        integration_types=INSTALL_CONTEXTS,
        contexts=INTERACTION_CONTEXTS,
    )
    async def deep_research(
        self,
        interaction: Interaction[commands.Bot],
        topic: str = SlashOption(
            name="topic",
            description="What to research (a clear, self-contained topic).",
            name_localizations={Locale.zh_TW: "主題", Locale.ja: "トピック"},
            description_localizations={
                Locale.zh_TW: "要研究的主題(清楚、可獨立理解的題目)",
                Locale.ja: "調査するトピック(明確で自己完結したテーマ)。",
            },
            required=True,
        ),
    ) -> None:
        """Opens a research thread for `topic` and starts the research run.

        Args:
            interaction (Interaction[commands.Bot]): The slash command interaction.
            topic (str): The research topic or brief.
        """
        if await reject_restricted_slash_interaction(
            interaction=interaction,
            config=self.config,
            log_event="deep_research blocked restricted user",
            surface="deep_research",
            content=topic,
        ):
            return
        if await reject_quota_exceeded_slash_interaction(
            interaction=interaction,
            log_event="deep_research blocked quota-exceeded user",
            surface="deep_research",
            content=topic,
        ):
            return
        if not self.config.gemini_key_configured:
            await interaction.response.send_message(content="深度研究目前停用中", ephemeral=True)
            return
        # Check channel eligibility and bot permissions before spending a title call or anchor.
        denial = (
            "unsupported"
            if interaction.user is None
            else research_access_denial(channel=interaction.channel, guild=interaction.guild)
        )
        if interaction.user is None or denial is not None:
            # User-installed invocations outside bot guilds carry guild_id with guild=None.
            content = (
                "我沒有被加進這個伺服器,深度研究只能在我所在的伺服器裡開"
                if denial == "unsupported"
                and interaction.guild is None
                and interaction.guild_id is not None
                else _launch_reply(outcome=denial or "unsupported", thread_id=None)
            )
            await interaction.response.send_message(content=content, ephemeral=True)
            return
        channel = cast("TextChannel", interaction.channel)
        await interaction.response.defer(ephemeral=True)
        # Check here before posting a public anchor so an existing run never flashes a ghost ping.
        slot_outcome, existing_thread_id = await self._check_owner_slot(
            owner_id=interaction.user.id, channel_id=channel.id
        )
        if slot_outcome is not None:
            await interaction.edit_original_message(
                content=_launch_reply(outcome=slot_outcome, thread_id=existing_thread_id)
            )
            return
        # Restrict mentions to the requester so user-supplied topic text cannot mass-ping.
        try:
            anchor = await channel.send(
                content=f"{interaction.user.mention} 要研究:{topic[:200]}",
                allowed_mentions=owner_allowed_mentions(owner_id=interaction.user.id),
            )
        # Broad: report anchor failure directly instead of generic command error handling.
        except Exception as exc:
            report_discord_failure(
                error=exc,
                not_found_message="failed to post the deep research anchor",
                not_found_level="error",
                not_found_exc_info=True,
                forbidden_message="deep research cannot post its anchor in this channel",
                other_message="failed to post the deep research anchor",
                other_level="error",
                channel_id=channel.id,
                owner_id=interaction.user.id,
            )
            await interaction.edit_original_message(
                content=_launch_reply(
                    outcome="forbidden" if isinstance(exc, Forbidden) else "error", thread_id=None
                )
            )
            return
        outcome, thread_id = await self._start_for(
            owner_id=interaction.user.id, brief=topic, anchor=anchor, owner=interaction.user
        )
        if outcome != "started":
            # Inert cleanup: the anchor announced a run that is not happening.
            with contextlib.suppress(Exception):
                await anchor.delete()
        await interaction.edit_original_message(
            content=_launch_reply(outcome=outcome, thread_id=thread_id)
        )

    async def _check_owner_slot(
        self, owner_id: int, channel_id: int, message_id: int | None = None
    ) -> tuple[StartOutcome | None, int | None]:
        """Returns `(outcome, thread_id)` when `owner_id` cannot start a run, else `(None, None)`."""
        try:
            existing = await db.active_thread_for_owner(owner_id=owner_id)
        except Exception as exc:
            # Broad: every store failure ends the launch the same way, as an answered error.
            logfire.error(
                "failed to read the owner's research slot",
                channel_id=channel_id,
                message_id=message_id,
                owner_id=owner_id,
                error_type=type(exc).__name__,
                _exc_info=exc,
            )
            return "error", None
        if existing is not None:
            return "exists", existing
        return None, None

    async def _start_for(
        self, owner_id: int, brief: str, anchor: "Message", owner: object | None = None
    ) -> tuple[StartOutcome, int | None]:
        """Claims `owner_id`'s slot, opens the thread, spawns the run, and returns `(outcome, thread_id)`."""
        denial = research_access_denial(channel=anchor.channel, guild=anchor.guild)
        if denial is not None:
            return denial, None
        guild = cast("Guild", anchor.guild)
        async with self._owner_locks.hold(key=owner_id):
            slot_outcome, existing = await self._check_owner_slot(
                owner_id=owner_id, channel_id=anchor.channel.id, message_id=anchor.id
            )
            if slot_outcome is not None:
                return slot_outcome, existing
            name = await self._generate_thread_name(brief=brief)
            try:
                thread = await anchor.create_thread(name=name, auto_archive_duration=1440)
            except Exception as exc:
                # Broad: create_thread can fail on an LLM-authored name Discord rejects or an
                # outage; all of them end the launch the same way.
                report_discord_failure(
                    error=exc,
                    not_found_message="failed to create research thread",
                    not_found_level="error",
                    not_found_exc_info=True,
                    forbidden_message="deep research cannot open a thread in this channel",
                    other_message="failed to create research thread",
                    other_level="error",
                    message_id=anchor.id,
                    owner_id=owner_id,
                    channel_id=anchor.channel.id,
                )
                return ("forbidden" if isinstance(exc, Forbidden) else "error"), None
            agent = self.runtime_models.antigravity_model.name
            owner_identity = extract_reply_user_identity(user=owner) if owner is not None else None
            # Anchor before inserting the session so `research.created_at >= window_started_at`.
            await ensure_anchored_window_started(user_id=owner_id)
            try:
                await db.insert_session(
                    thread_id=thread.id,
                    owner_id=owner_id,
                    channel_id=anchor.channel.id,
                    guild_id=guild.id,
                    source_message_id=anchor.id,
                    agent=agent,
                    brief=brief,
                    owner_name=owner_identity.username if owner_identity is not None else None,
                    owner_global_name=(
                        owner_identity.global_name if owner_identity is not None else None
                    ),
                    owner_avatar_url=(
                        owner_identity.avatar_url if owner_identity is not None else None
                    ),
                )
            except Exception as exc:
                # Broad: store failure aborts launch; delete the newly opened thread below.
                logfire.error(
                    "failed to record research session",
                    message_id=anchor.id,
                    owner_id=owner_id,
                    thread_id=thread.id,
                    error_type=type(exc).__name__,
                    _exc_info=exc,
                )
                try:
                    await thread.delete()
                except Exception as delete_error:
                    # Broad: the launch has already failed, and any failure leaves the thread.
                    # Deleting a thread needs Manage Threads, which launch does not require.
                    report_discord_failure(
                        error=delete_error,
                        not_found_message="failed to delete the research thread of a failed launch",
                        not_found_level="warn",
                        not_found_exc_info=True,
                        forbidden_message="research thread of a failed launch could not be deleted",
                        other_message="failed to delete the research thread of a failed launch",
                        thread_id=thread.id,
                        owner_id=owner_id,
                    )
                return "error", None
            self._active_threads.add(thread.id)
        # Distinct research reaction on the anchor message (best-effort).
        await update_reaction(message=anchor, bot_user=self.bot.user, emoji=RESEARCH_EMOJI)
        spawn_tracked(
            coro=self._run_research(thread=thread, owner_id=owner_id, brief=brief, agent=agent),
            tasks=self._tasks,
            name=f"research-run-{thread.id}",
        )
        return "started", thread.id

    async def _run_research(self, thread: "Thread", owner_id: int, brief: str, agent: str) -> None:
        """Streams the Antigravity research and delivers the report into the thread."""
        status = await self._safe_send(thread=thread, content=RESEARCHING_STATUS)
        streamer = ResearchProgressStreamer(status=status, label=RESEARCH_LABEL)

        async def _persist(interaction_id: str) -> None:
            await db.set_interaction(thread_id=thread.id, interaction_id=interaction_id)

        # Broad: a fire-and-forget task has nobody to raise to. The delivery's own guard sits in
        # `_finish`, which a resumed run shares.
        try:
            result = await stream_antigravity(
                client=self.interactions_client,
                agent=agent,
                brief=brief,
                system_instruction=self._system_instruction(),
                streamer=streamer,
                on_created=_persist,
                reasoning_model=self.runtime_models.antigravity_reasoning_model.name,
            )
        except Exception as exc:
            logfire.error(
                "research failed",
                thread_id=thread.id,
                agent=agent,
                error_type=type(exc).__name__,
                _exc_info=exc,
            )
            await self._fail_run(thread=thread, owner_id=owner_id, status=status, failure=exc)
            return
        await self._finish(
            thread=thread, owner_id=owner_id, result=result, agent=agent, status=status
        )

    async def _fail_run(
        self, thread: "Thread", owner_id: int, status: Message | None, failure: Exception | str
    ) -> None:
        """Notifies `owner_id` of a failed or non-completed run, updates `status`, and releases `thread`."""
        if isinstance(failure, Exception):
            await self._post_failure(thread=thread, owner_id=owner_id, exc=failure)
            phase: db.ResearchPhase = "failed"
        else:
            await self._post_failure(
                thread=thread, owner_id=owner_id, reason=_failure_text(status=failure)
            )
            phase = _terminal_phase(status=failure)
        await self._finalize_status(status=status, thread=thread, content=RESEARCH_FAILED_STATUS)
        await self._release(thread_id=thread.id, phase=phase)

    async def _release(
        self, thread_id: int, phase: db.ResearchPhase, usage: db.ResearchUsage | None = None
    ) -> None:
        """Removes `thread_id` from active threads and records its terminal `phase` best-effort."""
        self._active_threads.discard(thread_id)
        try:
            await db.set_phase(thread_id=thread_id, phase=phase, usage=usage)
        # Broad: whatever the store raised, the row stays `researching` and nothing here can
        # end it, so every failure is the same finding.
        except Exception as exc:
            logfire.error(
                "failed to record how a research run ended",
                thread_id=thread_id,
                phase=phase,
                error_type=type(exc).__name__,
                _exc_info=exc,
            )

    @staticmethod
    def _research_usage_and_footer(
        agent: str, result: ResearchResult
    ) -> tuple[str, db.ResearchUsage]:
        """Returns the formatted usage footer and persisted `ResearchUsage` for `result`."""
        footer, cost = render_usage_footer(
            model_name=agent,
            label=agent,
            input_tokens=result.input_tokens,
            output_tokens=result.output_tokens,
            cached_tokens=result.cached_tokens,
        )
        return footer, db.ResearchUsage(
            input_tokens=result.input_tokens,
            output_tokens=result.output_tokens,
            cached_tokens=result.cached_tokens,
            cost_usd=cost,
        )

    async def _finish(
        self,
        thread: "Thread",
        owner_id: int,
        result: ResearchResult,
        agent: str,
        status: Message | None,
    ) -> None:
        """Delivers `result` on completion or fails the run, then releases `thread`."""
        if not result.ok:
            await self._fail_run(
                thread=thread, owner_id=owner_id, status=status, failure=result.status
            )
            return
        try:
            footer, usage = self._research_usage_and_footer(agent=agent, result=result)
            await deliver_report(
                thread=thread,
                status=status,
                owner_id=owner_id,
                result=result,
                footer=footer,
                media_delivery=self.media_delivery,
            )
        # Broad: a run task has nobody to raise to. Every write `deliver_report` makes is guarded,
        # so whatever it raises came before any of the report landed, and the run ends failed.
        except Exception as exc:
            logfire.error(
                "research delivery failed",
                thread_id=thread.id,
                agent=agent,
                error_type=type(exc).__name__,
                _exc_info=exc,
            )
            await self._fail_run(thread=thread, owner_id=owner_id, status=status, failure=exc)
            return
        await self._release(thread_id=thread.id, phase="done", usage=usage)

    async def _finalize_status(
        self, status: Message | None, thread: "Thread", content: str
    ) -> None:
        """Edits `status` to `content`, falling back to a new message in `thread` if unavailable."""
        if status is not None:
            try:
                await status.edit(content=content, allowed_mentions=AllowedMentions.none())
                return
            except Exception as exc:
                # Broad: any Discord failure is recoverable by the fallback send below.
                report_discord_failure(
                    error=exc,
                    not_found_message="failed to edit research status message",
                    not_found_level="warn",
                    not_found_exc_info=True,
                    forbidden_message="research thread refused the status edit",
                    other_message="failed to edit research status message",
                    thread_id=thread.id,
                )
        await self._safe_send(
            thread=thread,
            content=content,
            refused="research thread refused the terminal status",
            failed="failed to post terminal research status",
        )

    async def _post_failure(
        self,
        thread: "Thread",
        owner_id: int,
        exc: Exception | None = None,
        reason: str | None = None,
    ) -> None:
        """Posts an error embed in `thread` pinging `owner_id` with `exc` or `reason`."""
        if reason is None and exc is not None:
            reason = extract_friendly_error(exc=exc)
        embed = Embed(
            title="深度研究失敗",
            description=f"```\n{reason or '未知錯誤'}\n```",
            color=DISCORD_RED,
        )
        if exc is not None:
            embed.set_footer(text=type(exc).__name__)
        await self._safe_send(
            thread=thread,
            content=f"<@{owner_id}> ⚠️",
            embed=embed,
            allowed_mentions=owner_allowed_mentions(owner_id=owner_id),
            refused="research thread refused the failure notice",
            failed="failed to post research failure notice",
        )

    @commands.Cog.listener()
    async def on_ready(self) -> None:
        """Resumes in-flight research after a restart (runs once)."""
        if self._resume_started:
            return
        self._resume_started = True
        spawn_tracked(coro=self._resume_all(), tasks=self._tasks, name="research-resume")

    async def _resume_all(self) -> None:
        """Resumes sessions left `researching` before startup; leaves rows intact when disabled."""
        sessions = await db.list_resumable(created_before=self._started_at)
        if not sessions:
            return
        if not self.config.gemini_key_configured:
            logfire.info(
                "deep research is unavailable; left in-flight sessions for a later start",
                count=len(sessions),
            )
            return
        for session in sessions:
            self._active_threads.add(session.thread_id)
            spawn_tracked(
                coro=self._resume_one(session=session),
                tasks=self._tasks,
                name=f"research-resume-{session.thread_id}",
            )
        logfire.info("resumed in-flight research sessions", count=len(sessions))

    async def _resume_one(self, session: db.PersistentResearchSession) -> None:
        """Re-attaches to `session`, taking over its prior status message and delivering on completion."""
        try:
            thread = await self._fetch_thread(thread_id=session.thread_id)
        except Exception as exc:
            # Broad: a transient Discord error at boot must not discard a running research job;
            # stream headless and re-fetch before delivering.
            logfire.warn(
                "could not fetch the research thread; resuming without it",
                thread_id=session.thread_id,
                error_type=type(exc).__name__,
                _exc_info=exc,
            )
            thread = None
        else:
            if thread is None:
                await self._release(thread_id=session.thread_id, phase="cancelled")
                return
        status = await self._find_prior_status(thread=thread) if thread is not None else None
        # Restarted before interaction_id was persisted; nothing to re-attach to.
        if session.interaction_id is None:
            await self._abandon_resume(session=session, thread=thread, status=status)
            return
        # Post a fresh status line if none survived; status=None still drives the stream.
        if thread is not None and status is None:
            status = await self._safe_send(thread=thread, content=RESEARCHING_STATUS)
        streamer = ResearchProgressStreamer(status=status, label=RESEARCH_LABEL)
        try:
            result = await resume_research_stream(
                client=self.interactions_client,
                interaction_id=session.interaction_id,
                streamer=streamer,
            )
        except Exception as exc:
            logfire.error(
                "research resume failed",
                thread_id=session.thread_id,
                error_type=type(exc).__name__,
                _exc_info=exc,
            )
            if thread is None:
                thread, status = await self._refetch_thread_for_delivery(
                    thread_id=session.thread_id
                )
            await self._abandon_resume(session=session, thread=thread, status=status)
            return
        if thread is None:
            thread, status = await self._refetch_thread_for_delivery(thread_id=session.thread_id)
        if thread is None:
            usage = (
                self._research_usage_and_footer(agent=session.agent, result=result)[1]
                if result.ok
                else None
            )
            await self._release(
                thread_id=session.thread_id,
                phase=_terminal_phase(status=result.status),
                usage=usage,
            )
            return
        await self._finish(
            thread=thread,
            owner_id=session.owner_id,
            result=result,
            agent=session.agent,
            status=status,
        )

    async def _refetch_thread_for_delivery(
        self, thread_id: int
    ) -> "tuple[Thread | None, Message | None]":
        """Retries fetching a transiently unreachable thread and its pre-restart status line."""
        try:
            thread = await self._fetch_thread(thread_id=thread_id)
        except Exception as exc:
            # Broad: delivery falls back to releasing the session when Discord stays unreachable.
            logfire.warn(
                "could not re-fetch the research thread after streaming",
                thread_id=thread_id,
                error_type=type(exc).__name__,
                _exc_info=exc,
            )
            return None, None
        if thread is None:
            return None, None
        return thread, await self._find_prior_status(thread=thread)

    async def _abandon_resume(
        self,
        session: db.PersistentResearchSession,
        thread: "Thread | None",
        status: Message | None,
    ) -> None:
        """Records a run a restart could not re-attach to as failed, and tells its thread so."""
        await self._release(thread_id=session.thread_id, phase="failed")
        if thread is None:
            return
        await self._finalize_status(status=status, thread=thread, content=RESEARCH_FAILED_STATUS)
        await self._safe_send(
            thread=thread,
            content=f"<@{session.owner_id}> 重啟後沒辦法接回剛剛的研究,麻煩重新發起一次",
            allowed_mentions=owner_allowed_mentions(owner_id=session.owner_id),
        )

    async def _find_prior_status(self, thread: "Thread") -> Message | None:
        """Returns the bot's `RESEARCHING_PREFIX` status message from before the restart, if found."""
        try:
            # after=thread starts at the thread's creation ID, returning oldest messages first.
            async for message in thread.history(after=thread):
                if message.author == self.bot.user and message.content.startswith(
                    RESEARCHING_PREFIX
                ):
                    return message
        except Exception as exc:
            # Broad: a resume must not die on a best-effort lookup it can do without.
            report_discord_failure(
                error=exc,
                not_found_message="failed to read research thread history",
                not_found_level="warn",
                not_found_exc_info=True,
                forbidden_message="research thread refused the history read",
                other_message="failed to read research thread history",
                thread_id=thread.id,
            )
        return None

    async def _fetch_thread(self, thread_id: int) -> "Thread | None":
        """Returns the thread by id, or None when permanently gone (`NotFound`/`Forbidden`).

        Transient REST errors propagate so `_resume_one` can stream headless and re-fetch later.
        """
        cached = self.bot.get_channel(thread_id)
        if isinstance(cached, Thread):
            return cached
        try:
            fetched = await self.bot.fetch_channel(thread_id)
        except (NotFound, Forbidden) as exc:
            report_discord_failure(
                error=exc,
                not_found_message="research thread is gone; skipping",
                forbidden_message="research thread refused the fetch; skipping",
                other_message="failed to fetch research thread",
                thread_id=thread_id,
            )
            return None
        return fetched if isinstance(fetched, Thread) else None

    async def _safe_send(  # noqa: PLR0913 -- one thread post plus the two log lines naming it
        self,
        thread: "Thread",
        content: str,
        embed: Embed | None = None,
        allowed_mentions: "AllowedMentions | None" = None,
        refused: str = "research thread refused a message",
        failed: str = "failed to send research thread message",
    ) -> Message | None:
        """Sends a message to `thread` best-effort, defaulting to `AllowedMentions.none()`."""
        mentions = allowed_mentions if allowed_mentions is not None else AllowedMentions.none()
        try:
            # None of nextcord's send overloads accepts embed=None.
            if embed is None:
                return await thread.send(content=content, allowed_mentions=mentions)
            return await thread.send(content=content, embed=embed, allowed_mentions=mentions)
        except Exception as exc:
            # Broad: missing message is a degraded outcome; failed-run cleanup must still finish.
            report_discord_failure(
                error=exc,
                not_found_message=failed,
                not_found_level="warn",
                not_found_exc_info=True,
                forbidden_message=refused,
                other_message=failed,
                thread_id=thread.id,
            )
            return None


def _failure_text(status: str) -> str:
    """Returns the user-facing Chinese failure message for a non-completed terminal `status`."""
    if status == "budget_exceeded":
        return "研究碰到成本上限了,先到這裡"
    if status == "cancelled":
        return "研究被取消了"
    return "研究沒有順利完成,等等再試試"


def setup(bot: commands.Bot) -> None:
    """Upgrades `reply.db` and adds `ResearchCogs` to the bot.

    Args:
        bot (commands.Bot): The Discord bot instance.
    """
    ensure_database_upgraded(section="reply")
    bot.add_cog(ResearchCogs(bot), override=True)
