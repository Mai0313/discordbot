"""Slash commands for viewing, regenerating, and clearing long-term memory.

`/memory show`, `/memory regenerate` and `/memory clear` operate on the caller's
own per-user memory; `/memory server show` views the bot's per-server
(community) memory for the current guild, and `/memory server catchup` reads the
channel it is used in into that memory. Only the personal scope is erasable
from chat, and only behind a confirmation: server memory stays
operator-maintained.
"""

import asyncio
from functools import cached_property

from openai import AsyncOpenAI, OpenAIError
import logfire
import nextcord
from nextcord import (
    Locale,
    Message,
    Forbidden,
    ButtonStyle,
    Interaction,
    MessageFlags,
    HTTPException,
)
from pydantic import Field, BaseModel, ConfigDict, SkipValidation
from nextcord.abc import Messageable
from nextcord.ext import commands
from nextcord.utils import utcnow
from nextcord.components import Button as ComponentButton
from nextcord.components import (
    Section,
    Component,
    Container,
    Separator,
    TextDisplay,
    SeparatorSpacingSize,
)
from openai.types.responses.response_input_param import EasyInputMessageParam

from discordbot.typings.llm import LLMConfig
from discordbot.utils.ai_ban import reject_restricted_slash_interaction
from discordbot.typings.colors import DISCORD_RED, DISCORD_GREEN, DISCORD_YELLOW
from discordbot.typings.models import RuntimeModelCatalog
from discordbot.utils.ai_quota import (
    ensure_anchored_window_started,
    reject_quota_exceeded_slash_interaction,
)
from discordbot.utils.timezone import database_now
from discordbot.typings.commands import INSTALL_CONTEXTS, INTERACTION_CONTEXTS
from discordbot.typings.timeouts import INTERACTION_DELIVERY_MARGIN_SECONDS
from discordbot.utils.llm_errors import extract_friendly_error
from discordbot.cogs.memory.views import (
    MEMORY_ACCENT_COLOR,
    MEMORY_PAGE_MAX_CHARS,
    V2_MESSAGE_TEXT_LIMIT,
    MemoryPagesView,
    MemoryClearConfirmView,
    compartment_label,
    paginate_sections,
    memory_footer_text,
    build_memory_page_container,
    build_memory_notice_container,
)
from discordbot.utils.asyncio_locks import LoopLocalRegistry, spawn_tracked
from discordbot.utils.sqlite_config import ensure_database_upgraded
from discordbot.utils.discord_embeds import DISCORD_V2_BYTE_LIMIT, utf16_length, clip_to_v2_limits
from discordbot.utils.llm_transcript import render_author_identity, render_server_identity
from discordbot.services.memory.store import (
    DM_COMPARTMENT,
    flavor_of,
    read_tone,
    user_scope,
    server_scope,
    count_raw_entries,
    list_compartments,
    read_memory_document,
)
from discordbot.services.memory.writer import (
    MemoryWriterAI,
    MemoryObservation,
    server_subject,
    transcript_from_messages,
)
from discordbot.services.memory.catchup import (
    catchup_on_cooldown,
    review_catchup_notes,
    start_catchup_cooldown,
    release_catchup_cooldown,
)
from discordbot.typings.context_budgets import HISTORY_MESSAGE_LIMIT
from discordbot.services.memory.pipeline import resume_after_restart
from discordbot.utils.channel_visibility import channel_is_public
from discordbot.utils.discord_components import v2_tree_utf8_bytes
from discordbot.services.memory.git_history import memory_git
from discordbot.services.memory.regeneration import (
    regeneration_on_cooldown,
    regeneration_has_evidence,
    schedule_memory_regeneration,
)
from discordbot.services.memory.consolidation import consolidate_if_needed

_SERVER_MEMORY_TITLE = "🧠 我對這個伺服器的記憶"
_REGEN_TITLE = "🔄 記憶重建"
_CATCHUP_TITLE = "📚 跟上進度"
_CATCHUP_DONE_TITLE = "📚 已跟上頻道進度"
_CATCHUP_RESULT_TITLES = (_CATCHUP_TITLE, _CATCHUP_DONE_TITLE)
_CATCHUP_CHECKPOINT_BUTTON_LABEL = "↗ 檢查點訊息"

# Colors marking completed catchup checkpoints; red (error) and blue (running) do not count.
_CATCHUP_CHECKPOINT_COLORS = (DISCORD_GREEN, DISCORD_YELLOW)

# Per-guild running catchup task to block concurrent catchups in the same server.
_catchup_tasks: LoopLocalRegistry[int, asyncio.Task[None]] = LoopLocalRegistry()

# Finite safety ceiling for `/memory show` (not a reply-prompt budget; paginated by the view).
_SHOW_MAX_CHARS = 200_000


class MemoryCogs(commands.Cog):
    """Provides the long-term memory viewing, regeneration, and clearing commands.

    Attributes:
        bot (commands.Bot): The Discord bot instance that owns this cog.
        config (LLMConfig): The LLM client configuration used for memory regeneration.
        runtime_models (RuntimeModelCatalog): Catalog providing the memory model settings.
    """

    def __init__(self, bot: commands.Bot) -> None:
        """Initializes the memory cog.

        Args:
            bot (commands.Bot): The Discord bot instance.
        """
        self.bot = bot
        self.config = LLMConfig()
        self.runtime_models = RuntimeModelCatalog()
        self._memory_writer: MemoryWriterAI | None = None
        self._tasks: set[asyncio.Task[None]] = set()
        self._ready_started = False
        self._started_at = database_now()

    @cached_property
    def client(self) -> AsyncOpenAI:
        """Returns the cached `AsyncOpenAI` client reused across memory requests."""
        return AsyncOpenAI(base_url=self.config.base_url, api_key=self.config.api_key)

    @property
    def memory_writer(self) -> MemoryWriterAI:
        """Returns the `MemoryWriterAI` bound to this cog's client and current bot user id."""
        bot_user = self.bot.user
        bot_user_id = bot_user.id if bot_user is not None else None
        if self._memory_writer is not None and (
            self._memory_writer.bot_user_id == bot_user_id or bot_user_id is None
        ):
            return self._memory_writer
        writer = MemoryWriterAI(
            client=self.client, model=self.runtime_models.memory_model, bot_user_id=bot_user_id
        )
        if bot_user_id is not None:
            self._memory_writer = writer
        return writer

    @commands.Cog.listener()
    async def on_ready(self) -> None:
        """Starts memory git history and runs the one-shot restart resume."""
        if self._ready_started:
            return
        memory_git.start()
        self._ready_started = True
        spawn_tracked(
            coro=resume_after_restart(
                writer=lambda: self.memory_writer,
                tasks=self._tasks,
                updated_before=self._started_at,
            ),
            tasks=self._tasks,
            name="memory-resume",
        )

    def cog_unload(self) -> None:
        """Stops memory git history when unloading if no reply cog remains to share it."""
        get_cog = getattr(self.bot, "get_cog", None)
        if memory_git.is_running and (get_cog is None or get_cog("ReplyGeneratorCogs") is None):
            spawn_tracked(coro=memory_git.stop(), tasks=self._tasks, name="memory-git-stop")

    @nextcord.slash_command(
        name="memory",
        description="Manage what the bot remembers.",
        name_localizations={Locale.zh_TW: "記憶", Locale.ja: "メモリー"},
        description_localizations={
            Locale.zh_TW: "管理 bot 的長期記憶",
            Locale.ja: "ボットの長期記憶を管理します。",
        },
        nsfw=False,
        integration_types=INSTALL_CONTEXTS,
        contexts=INTERACTION_CONTEXTS,
    )
    async def memory(self, interaction: Interaction[commands.Bot]) -> None:
        """Slash command group for memory management.

        Args:
            interaction (Interaction[commands.Bot]): Discord command interaction.
        """

    @memory.subcommand(
        name="show",
        description="Show what the bot remembers about you.",
        name_localizations={Locale.zh_TW: "查看", Locale.ja: "表示"},
        description_localizations={
            Locale.zh_TW: "查看 bot 對你的長期記憶",
            Locale.ja: "ボットがあなたについて記憶している内容を表示します。",
        },
    )
    async def memory_show(self, interaction: Interaction[commands.Bot]) -> None:
        """Shows the caller's consolidated memory, paginated.

        Args:
            interaction (Interaction[commands.Bot]): Discord command interaction.
        """
        if interaction.user is None:
            return
        scope = user_scope(user_id=interaction.user.id)
        await self._show_memory(
            interaction=interaction,
            scope=scope,
            title="🧠 我對你的記憶",
            empty_description="目前還沒有任何記憶，多跟我聊聊，我會慢慢認識你。",
            pending_template=(
                "我已經記下 {count} 筆對你的觀察，正在整理成長期記憶，"
                "再多聊幾次就會在這裡看到完整內容。"
            ),
            tone_text=read_tone(scope=scope),
            dm_tone_text=read_tone(scope=scope, dm=True),
        )

    @memory.subcommand(
        name="server",
        description="View the bot's memory of this server.",
        name_localizations={Locale.zh_TW: "伺服器", Locale.ja: "サーバー"},
        description_localizations={
            Locale.zh_TW: "查看 bot 對這個伺服器的記憶",
            Locale.ja: "このサーバーについてボットが記憶している内容を確認します。",
        },
    )
    async def memory_server(self, interaction: Interaction[commands.Bot]) -> None:
        """Subcommand group for per-server memory viewing and catchup.

        Args:
            interaction (Interaction[commands.Bot]): Discord command interaction.
        """

    @memory_server.subcommand(
        name="show",
        description="Show what the bot remembers about this server's community.",
        name_localizations={Locale.zh_TW: "查看", Locale.ja: "表示"},
        description_localizations={
            Locale.zh_TW: "查看 bot 對這個伺服器社群的長期記憶",
            Locale.ja: "このサーバーのコミュニティについてボットが記憶している内容を表示します。",
        },
    )
    async def memory_server_show(self, interaction: Interaction[commands.Bot]) -> None:
        """Shows the bot's consolidated memory of the current server, paginated.

        Args:
            interaction (Interaction[commands.Bot]): Discord command interaction.
        """
        if interaction.guild is None:
            # User-installed commands can fire in unjoined guilds (`guild_id` set, `guild` None).
            description = (
                "我沒有被加進這個伺服器，這個指令只能在我所在的伺服器裡使用。"
                if interaction.guild_id is not None
                else "這個指令只能在伺服器裡使用。"
            )
            container = build_memory_notice_container(
                title=_SERVER_MEMORY_TITLE, description=description, accent_color=DISCORD_YELLOW
            )
            await interaction.response.send_message(
                components=[container], flags=MessageFlags(is_components_v2=True), ephemeral=True
            )
            return
        scope = server_scope(server_id=interaction.guild.id)
        await self._show_memory(
            interaction=interaction,
            scope=scope,
            title=_SERVER_MEMORY_TITLE,
            empty_description="我還沒有對這個伺服器的記憶，多在這裡聊聊，我會慢慢認識這個社群。",
            pending_template=(
                "我已經記下 {count} 筆對這個伺服器的觀察，正在整理成長期記憶，"
                "再多聊幾次就會在這裡看到完整內容。"
            ),
        )

    async def _show_memory(  # noqa: PLR0913 -- display strings plus optional global and DM tone sections
        self,
        interaction: Interaction[commands.Bot],
        scope: str,
        title: str,
        empty_description: str,
        pending_template: str,
        tone_text: str = "",
        dm_tone_text: str = "",
    ) -> None:
        """Sends paginated memory (with optional tone sections) or an empty/pending notice."""
        pending_count = count_raw_entries(scope=scope)
        sections: list[str] = []
        if tone_text:
            sections.append(tone_text)
        sections.extend(self._memory_sections(scope=scope, dm_tone_text=dm_tone_text))
        if sections:
            await self._send_memory_pages(
                interaction=interaction,
                sections=sections,
                footer_text=memory_footer_text(pending_count=pending_count),
                title=title,
            )
            return
        # Show pending count when raw observations exist before the first consolidation.
        description = (
            pending_template.format(count=pending_count) if pending_count else empty_description
        )
        container = build_memory_notice_container(
            title=title, description=description, accent_color=MEMORY_ACCENT_COLOR
        )
        await interaction.response.send_message(
            components=[container], flags=MessageFlags(is_components_v2=True), ephemeral=True
        )

    def _memory_sections(self, scope: str, dm_tone_text: str = "") -> list[str]:
        """Returns display sections for `scope` (bare for server, labelled per compartment)."""
        compartments = list_compartments(scope=scope)
        if flavor_of(scope=scope) == "server":
            document = read_memory_document(
                scope=scope, compartments=compartments, max_chars=_SHOW_MAX_CHARS
            )
            return [document] if document else []
        sections: list[str] = []
        dm_rendered = False
        for compartment in compartments:
            document = read_memory_document(
                scope=scope, compartments=[compartment], max_chars=_SHOW_MAX_CHARS
            )
            if compartment == DM_COMPARTMENT:
                parts = [part for part in (dm_tone_text, document) if part]
                if parts:
                    label = compartment_label(compartment=DM_COMPARTMENT, bot=self.bot)
                    sections.append(f"# {label}\n" + "\n\n".join(parts))
                    dm_rendered = True
                continue
            if document:
                label = compartment_label(compartment=compartment, bot=self.bot)
                sections.append(f"# {label}\n{document}")
        if dm_tone_text and not dm_rendered:
            label = compartment_label(compartment=DM_COMPARTMENT, bot=self.bot)
            sections.append(f"# {label}\n{dm_tone_text}")
        return sections

    async def _send_memory_pages(
        self,
        interaction: Interaction[commands.Bot],
        sections: list[str],
        footer_text: str,
        title: str,
    ) -> None:
        """Sends paginated V2 memory cards, attaching the pager view only when needed."""
        pages = paginate_sections(sections=sections, limit=MEMORY_PAGE_MAX_CHARS)
        if len(pages) == 1:
            container = build_memory_page_container(
                page_blocks=pages[0],
                page_index=0,
                page_count=1,
                footer_text=footer_text,
                title=title,
            )
            await interaction.response.send_message(
                components=[container], flags=MessageFlags(is_components_v2=True), ephemeral=True
            )
            return
        view = MemoryPagesView(pages=pages, footer_text=footer_text, title=title)
        await interaction.response.send_message(
            view=view, flags=MessageFlags(is_components_v2=True), ephemeral=True
        )
        view.bind_origin(interaction=interaction)

    @memory_server.subcommand(
        name="catchup",
        description="Read this channel's recent conversation into server memory.",
        name_localizations={Locale.zh_TW: "跟上進度", Locale.ja: "キャッチアップ"},
        description_localizations={
            Locale.zh_TW: "讀這個頻道最近的對話，整理進伺服器記憶",
            Locale.ja: "このチャンネルの最近の会話をサーバーの記憶に取り込みます。",
        },
    )
    async def memory_server_catchup(self, interaction: Interaction[commands.Bot]) -> None:
        """Reads the channel since the last catchup and folds it into the server's memory.

        Every refusal is ephemeral. A run posts a public start card and replaces it with a
        public result card whose checkpoint link points to the newest message read, marking where
        the next catchup in that channel stops reading.

        Args:
            interaction (Interaction[commands.Bot]): Discord command interaction.
        """
        if await reject_restricted_slash_interaction(
            interaction=interaction,
            config=self.config,
            log_event="memory server catchup blocked restricted user",
            surface="memory_catchup",
        ) or await reject_quota_exceeded_slash_interaction(
            interaction=interaction,
            log_event="memory server catchup blocked quota-exceeded user",
            surface="memory_catchup",
        ):
            return
        guild = interaction.guild
        if guild is None:
            # User-installed commands can fire in unjoined guilds (`guild_id` set, `guild` None).
            await self._refuse_catchup(
                interaction=interaction,
                text=(
                    "把老子加進來伺服器"
                    if interaction.guild_id is not None
                    else "這個指令只能在伺服器裡使用。"
                ),
            )
            return
        channel = interaction.channel
        if not isinstance(channel, Messageable) or not channel_is_public(
            guild=guild, channel=channel
        ):
            await self._refuse_catchup(
                interaction=interaction, text="這裡是私人頻道, 不要偷偷幹壞事"
            )
            return
        running = _catchup_tasks.get(key=guild.id)
        if running is not None and not running.done():
            await self._refuse_catchup(
                interaction=interaction,
                text="已經有人在整理這個伺服器的對話，完成後可以用 `/memory server show` 查看。",
            )
            return
        scope = server_scope(server_id=guild.id)
        if catchup_on_cooldown(scope=scope):
            await self._refuse_catchup(interaction=interaction, text="記過了啦 吵啥")
            return
        try:
            writer = self.memory_writer
        except OpenAIError as exc:
            # OpenAI SDK raises if no API key is configured.
            logfire.info("memory catchup needs the proxy key; none is configured", scope=scope)
            container = build_memory_notice_container(
                title=_CATCHUP_TITLE,
                description=f"```\n{extract_friendly_error(exc=exc)}\n```",
                accent_color=DISCORD_RED,
                footer_text=type(exc).__name__,
            )
            await interaction.response.send_message(
                components=[container], flags=MessageFlags(is_components_v2=True), ephemeral=True
            )
            return
        # Claim before the first await to prevent concurrent races; released on any early exit.
        start_catchup_cooldown(scope=scope)
        started = False
        try:
            started = await self._start_catchup(
                interaction=interaction, channel=channel, writer=writer
            )
        finally:
            if not started:
                release_catchup_cooldown(scope=scope)

    async def _start_catchup(
        self, interaction: Interaction[commands.Bot], channel: Messageable, writer: MemoryWriterAI
    ) -> bool:
        """Reads channel history and starts the catchup task, returning whether it started."""
        history = await _read_since_checkpoint(interaction=interaction, channel=channel)
        if history is None:
            await self._refuse_catchup(interaction=interaction, text="看不到啦 不給權限我是要看啥")
            return False
        if not history.messages:
            await self._refuse_catchup(interaction=interaction, text="你們啥也沒聊我是要記個鬼")
            return False
        count = len(history.messages)
        intro = (
            f"讀了上次跟上進度之後的 {count} 則新對話"
            if history.since_checkpoint
            else f"讀了這個頻道最近的 {count} 則對話"
        )
        start = build_memory_notice_container(
            title=_CATCHUP_TITLE,
            description=f"{intro}，正在查看近期對話計入小本本⋯",
            accent_color=MEMORY_ACCENT_COLOR,
        )
        await interaction.response.send_message(
            components=[start], flags=MessageFlags(is_components_v2=True)
        )
        if interaction.user is not None:
            await ensure_anchored_window_started(user_id=interaction.user.id)
        if interaction.guild_id is not None:
            guild_id = interaction.guild_id
            task = asyncio.create_task(
                self._run_catchup(
                    interaction=interaction,
                    messages=history.messages,
                    intro=intro,
                    since_checkpoint=history.since_checkpoint,
                    read_until=history.read_until,
                    writer=writer,
                )
            )
            _catchup_tasks.set(key=guild_id, value=task)
            task.add_done_callback(
                lambda finished: _finish_memory_catchup(guild_id=guild_id, task=finished)
            )
        return True

    async def _run_catchup(  # noqa: PLR0913 -- catchup history metadata plus writer handle
        self,
        interaction: Interaction[commands.Bot],
        messages: list[Message],
        intro: str,
        since_checkpoint: bool,
        read_until: str,
        writer: MemoryWriterAI,
    ) -> None:
        """Reviews messages within the interaction budget, posts the result, and consolidates."""
        guild = interaction.guild
        user = interaction.user
        if guild is None or user is None:
            return
        scope = server_scope(server_id=guild.id)
        transcript = transcript_from_messages(
            message_list=[_catchup_input(message=message) for message in messages], full_reply=""
        )
        budget = (
            interaction.expires_at - utcnow()
        ).total_seconds() - INTERACTION_DELIVERY_MARGIN_SECONDS
        observations: tuple[MemoryObservation, ...] | None
        try:
            async with asyncio.timeout(budget):
                observations = await review_catchup_notes(
                    scope=scope,
                    subject=server_subject(server_id=guild.id),
                    transcript=transcript,
                    writer=writer,
                )
        except TimeoutError as error:
            logfire.warn(
                "Memory catchup ran out of the interaction's time",
                guild_id=guild.id,
                _exc_info=error,
            )
            observations = None
        except Exception as exc:
            # Broad on purpose: this is a detached task, and the start message must still be
            # replaced with a result whatever broke underneath it.
            logfire.error(
                "Memory catchup failed",
                guild_id=guild.id,
                error_type=type(exc).__name__,
                _exc_info=exc,
            )
            observations = None
        await _post_catchup_result(
            interaction=interaction,
            result=_catchup_result(
                intro=intro,
                message_count=len(messages),
                since_checkpoint=since_checkpoint,
                observations=observations,
                invoker=user.display_name,
                read_until=read_until,
            ),
        )
        if observations:
            await consolidate_if_needed(
                scope=scope,
                writer=writer,
                identity=render_server_identity(server_name=guild.name, server_id=guild.id),
            )

    async def _refuse_catchup(self, interaction: Interaction[commands.Bot], text: str) -> None:
        """Tells only the caller why no catchup runs."""
        container = build_memory_notice_container(
            title=_CATCHUP_TITLE, description=text, accent_color=DISCORD_YELLOW
        )
        await interaction.response.send_message(
            components=[container], flags=MessageFlags(is_components_v2=True), ephemeral=True
        )

    @memory.subcommand(
        name="regenerate",
        description="Rebuild what the bot remembers about you from its observation log.",
        name_localizations={Locale.zh_TW: "重建", Locale.ja: "再生成"},
        description_localizations={
            Locale.zh_TW: "只根據觀察記錄，從頭重建 bot 對你的長期記憶",
            Locale.ja: "観察ログだけを使って、あなたに関する記憶を一から作り直します。",
        },
    )
    async def memory_regenerate(self, interaction: Interaction[commands.Bot]) -> None:
        """Schedules a background rebuild of the caller's memory from evidence alone.

        Args:
            interaction (Interaction[commands.Bot]): Discord command interaction.
        """
        if await reject_restricted_slash_interaction(
            interaction=interaction,
            config=self.config,
            log_event="memory regenerate blocked restricted user",
            surface="memory_regenerate",
        ):
            return
        if await reject_quota_exceeded_slash_interaction(
            interaction=interaction,
            log_event="memory regenerate blocked quota-exceeded user",
            surface="memory_regenerate",
        ):
            return
        if interaction.user is None:
            return
        scope = user_scope(user_id=interaction.user.id)
        if regeneration_on_cooldown(scope=scope):
            container = build_memory_notice_container(
                title=_REGEN_TITLE,
                description="記憶重建剛執行過，請稍後再試。",
                accent_color=DISCORD_YELLOW,
            )
            await interaction.response.send_message(
                components=[container], flags=MessageFlags(is_components_v2=True), ephemeral=True
            )
            return
        if not regeneration_has_evidence(scope=scope):
            # Fail fast when no evidence exists rather than scheduling a silent no-op.
            container = build_memory_notice_container(
                title=_REGEN_TITLE,
                description="目前還沒有足夠的觀察記錄可以重建記憶，多跟我聊聊吧。",
                accent_color=DISCORD_YELLOW,
            )
            await interaction.response.send_message(
                components=[container], flags=MessageFlags(is_components_v2=True), ephemeral=True
            )
            return
        try:
            writer = self.memory_writer
        except OpenAIError as exc:
            # OpenAI SDK raises if no API key is configured.
            logfire.info(
                "memory regeneration needs the proxy key; none is configured", scope=scope
            )
            container = build_memory_notice_container(
                title=_REGEN_TITLE,
                description=f"```\n{extract_friendly_error(exc=exc)}\n```",
                accent_color=DISCORD_RED,
                footer_text=type(exc).__name__,
            )
            await interaction.response.send_message(
                components=[container], flags=MessageFlags(is_components_v2=True), ephemeral=True
            )
            return
        # Dispatch in the background because rebuilds exceed Discord's interaction ack window.
        scheduled = schedule_memory_regeneration(
            scope=scope,
            writer=writer,
            identity=render_author_identity(
                display_name=interaction.user.display_name,
                username=interaction.user.name,
                user_id=interaction.user.id,
            ),
        )
        if scheduled:
            await ensure_anchored_window_started(user_id=interaction.user.id)
            description = "已排程重建記憶，整理完成後可以用 `/memory show` 查看。"
            color = DISCORD_GREEN
        else:
            description = "記憶正在重建中，完成後可以用 `/memory show` 查看。"
            color = DISCORD_YELLOW
        container = build_memory_notice_container(
            title=_REGEN_TITLE, description=description, accent_color=color
        )
        await interaction.response.send_message(
            components=[container], flags=MessageFlags(is_components_v2=True), ephemeral=True
        )

    @memory.subcommand(
        name="clear",
        description="Erase everything the bot remembers about you.",
        name_localizations={Locale.zh_TW: "清除", Locale.ja: "削除"},
        description_localizations={
            Locale.zh_TW: "清除 bot 對你的所有長期記憶",
            Locale.ja: "あなたについてボットが記憶している内容をすべて削除します。",
        },
    )
    async def memory_clear(self, interaction: Interaction[commands.Bot]) -> None:
        """Asks for confirmation before erasing the caller's own memory.

        Args:
            interaction (Interaction[commands.Bot]): Discord command interaction.
        """
        if interaction.user is None:
            return
        # Wipe is irreversible and covers undisplayed tiers; delegate execution to the view.
        view = MemoryClearConfirmView(scope=user_scope(user_id=interaction.user.id))
        await interaction.response.send_message(
            view=view, flags=MessageFlags(is_components_v2=True), ephemeral=True
        )
        view.bind_origin(interaction=interaction)


def _finish_memory_catchup(guild_id: int, task: asyncio.Task[None]) -> None:
    """Clears the in-flight slot and logs uncaught failures of a background catchup."""
    if _catchup_tasks.get(key=guild_id) is task:
        _catchup_tasks.pop(key=guild_id)
    if task.cancelled():
        # Cancelled tasks raise CancelledError from result(); skip logging on shutdown.
        return
    try:
        task.result()
    except Exception as exc:
        # Broad on purpose: this is a done-callback boundary, so anything the
        # catchup raised must be swallowed here or asyncio drops it silently.
        logfire.error(
            "Background memory catchup crashed",
            guild_id=guild_id,
            error_type=type(exc).__name__,
            _exc_info=exc,
        )


class _CatchupHistory(BaseModel):
    """What one catchup read off its channel."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    messages: SkipValidation[list[Message]] = Field(
        ..., description="Members' messages to review, oldest first."
    )
    since_checkpoint: bool = Field(
        ..., description="Whether reading stopped at an earlier catchup rather than the limit."
    )
    read_until: str = Field(
        ...,
        description=(
            "Link to the newest message read, which the result carries as the next run's stop."
        ),
    )


async def _read_since_checkpoint(
    interaction: Interaction[commands.Bot], channel: Messageable
) -> _CatchupHistory | None:
    """Returns member messages since the last catchup, or None without history permission."""
    # Check permissions upfront: without read_message_history Discord returns empty pages, not 403.
    permissions = interaction.app_permissions
    if not (permissions.view_channel and permissions.read_message_history):
        logfire.warn(
            "Memory catchup has no permission to read the channel's history",
            guild_id=interaction.guild_id,
            channel_id=interaction.channel_id,
        )
        return None
    messages: list[Message] = []
    newest: Message | None = None
    boundary: int | None = None
    try:
        async for message in channel.history(limit=HISTORY_MESSAGE_LIMIT):
            newest = newest or message
            if boundary is None:
                boundary = _catchup_boundary(message=message, bot=interaction.client)
            if boundary is not None and message.id <= boundary:
                break
            if not message.author.bot and message.content.strip():
                messages.append(message)
    except Forbidden:
        logfire.warn(
            "Memory catchup was refused the channel's history",
            guild_id=interaction.guild_id,
            channel_id=interaction.channel_id,
        )
        return None
    messages.reverse()
    return _CatchupHistory(
        messages=messages,
        since_checkpoint=boundary is not None,
        read_until=newest.jump_url if newest is not None else "",
    )


def _extract_checkpoint_id(url: str | None, fallback_id: int) -> int:
    """Returns the trailing decimal message id in `url`, falling back to `fallback_id`."""
    tail = (url or "").rsplit("/", 1)[-1]
    return int(tail) if tail.isdecimal() else fallback_id


def _has_catchup_heading(content: str) -> bool:
    """Returns whether `content` opens with a catchup result heading."""
    first_line = content.splitlines()[0].strip() if content else ""
    return any(first_line == f"### {title}" for title in _CATCHUP_RESULT_TITLES)


def _v2_catchup_boundary(component: Component, message_id: int) -> int | None:
    """Returns the checkpoint message id from a V2 catchup result `Container`, or None."""
    if not isinstance(component, Container):
        return None
    if component.accent_color not in _CATCHUP_CHECKPOINT_COLORS:
        return None
    has_heading = False
    checkpoint_url: str | None = None
    for child in component.components:
        if isinstance(child, Section):
            for text_child in child.components:
                if isinstance(text_child, TextDisplay) and _has_catchup_heading(
                    content=text_child.content
                ):
                    has_heading = True
            accessory = child.accessory
            if (
                isinstance(accessory, ComponentButton)
                and accessory.style is ButtonStyle.link
                and accessory.url
            ):
                checkpoint_url = accessory.url
        elif isinstance(child, TextDisplay) and _has_catchup_heading(content=child.content):
            has_heading = True
    if not has_heading:
        return None
    return _extract_checkpoint_id(url=checkpoint_url, fallback_id=message_id)


def _catchup_boundary(message: Message, bot: commands.Bot) -> int | None:
    """Returns the checkpoint message id from a finished catchup embed or V2 card, or None."""
    if bot.user is None or message.author.id != bot.user.id:
        return None
    # Live channel history still holds pre-V2 catchup embeds; keep reading both formats.
    for embed in message.embeds:
        if (
            embed.title != _CATCHUP_TITLE
            or embed.colour is None
            or embed.colour.value not in _CATCHUP_CHECKPOINT_COLORS
        ):
            continue
        return _extract_checkpoint_id(url=embed.url, fallback_id=message.id)
    for component in getattr(message, "components", ()):
        boundary = _v2_catchup_boundary(component=component, message_id=message.id)
        if boundary is not None:
            return boundary
    return None


def _catchup_input(message: Message) -> EasyInputMessageParam:
    """Renders one read message the way the reply path renders a member's text."""
    identity = render_author_identity(
        display_name=message.author.display_name,
        username=message.author.name,
        user_id=message.author.id,
    )
    return EasyInputMessageParam(role="user", content=f"{identity}: {message.content.strip()}")


def _catchup_header(title: str, subtitle: str, read_until: str) -> Component:
    """Builds the catchup header `Section` with its checkpoint Link Button when `read_until` exists."""
    header_display = TextDisplay(content=f"### {title}\n-# {subtitle}")
    if read_until:
        return Section(
            accessory=ComponentButton.as_link(
                url=read_until, label=_CATCHUP_CHECKPOINT_BUTTON_LABEL
            ),
            components=[header_display],
        )
    return header_display


def _catchup_result(  # noqa: PLR0913 -- catchup summary copy plus checkpoint metadata
    intro: str,
    message_count: int,
    since_checkpoint: bool,
    observations: tuple[MemoryObservation, ...] | None,
    invoker: str,
    read_until: str,
) -> Container:
    """Builds the public V2 result container linking to `read_until` as the next checkpoint."""
    footer_text = f"-# 由 {invoker} 發起"
    if observations is None:
        accent_color = DISCORD_RED
        title = _CATCHUP_TITLE
        subtitle = intro
        body_text = "整理時出錯，這次沒有記下什麼。請稍後再試。"
    elif not observations:
        accent_color = DISCORD_YELLOW
        title = _CATCHUP_TITLE
        subtitle = intro
        body_text = "你們聊這什麼屌 廢話一堆"
    else:
        accent_color = DISCORD_GREEN
        title = _CATCHUP_DONE_TITLE
        subtitle = (
            f"讀取 {message_count} 則新對話 · 已記入小本本"
            if since_checkpoint
            else f"讀取最近 {message_count} 則對話 · 已記入小本本"
        )
        footer_text = f"{footer_text} · 記下的內容會在背景併入伺服器記憶，過程中可能被合併或捨棄"
        header_block = _catchup_header(title=title, subtitle=subtitle, read_until=read_until)
        header_chars = utf16_length(value=f"### {title}\n-# {subtitle}")
        notes_budget = max(
            1, V2_MESSAGE_TEXT_LIMIT - header_chars - utf16_length(value=footer_text)
        )
        skeleton = Container(
            accent_color=accent_color,
            components=[
                header_block,
                Separator(divider=True, spacing=SeparatorSpacingSize.small),
                TextDisplay(content=""),
                Separator(divider=True, spacing=SeparatorSpacingSize.small),
                TextDisplay(content=footer_text),
            ],
        )
        notes_byte_budget = max(
            1, DISCORD_V2_BYTE_LIMIT - v2_tree_utf8_bytes(components=[skeleton])
        )
        recorded = "\n".join(f"- {observation.summary_zh}" for observation in observations)
        body_text = clip_to_v2_limits(
            text=recorded,
            max_utf16=notes_budget,
            max_bytes=notes_byte_budget,
            notice="\n⋯ 太長了，其餘的用 `/memory server show` 查看",
        )
    return Container(
        accent_color=accent_color,
        components=[
            _catchup_header(title=title, subtitle=subtitle, read_until=read_until),
            Separator(divider=True, spacing=SeparatorSpacingSize.small),
            TextDisplay(content=body_text),
            Separator(divider=True, spacing=SeparatorSpacingSize.small),
            TextDisplay(content=footer_text),
        ],
    )


async def _post_catchup_result(interaction: Interaction[commands.Bot], result: Container) -> None:
    """Posts `result` via followup before deleting the start message so both are never lost."""
    try:
        await interaction.followup.send(  # ty: ignore[no-matching-overload] -- nextcord 3.2.0 Webhook.send overloads omit components
            components=[result], flags=MessageFlags(is_components_v2=True)
        )
    except HTTPException as exc:
        logfire.warn(
            "Could not post a memory catchup's result",
            guild_id=interaction.guild_id,
            channel_id=interaction.channel_id,
            _exc_info=exc,
        )
        return
    try:
        await interaction.delete_original_message()
    except HTTPException as exc:
        logfire.warn(
            "Could not remove a memory catchup's start message",
            guild_id=interaction.guild_id,
            channel_id=interaction.channel_id,
            _exc_info=exc,
        )


def setup(bot: commands.Bot) -> None:
    """Upgrades `reply.db` and adds `MemoryCogs` to the bot.

    Args:
        bot (commands.Bot): The Discord bot instance.
    """
    ensure_database_upgraded(section="reply")
    bot.add_cog(MemoryCogs(bot), override=True)
