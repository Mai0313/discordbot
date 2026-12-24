"""Slash command `/recap` and background orchestration wiring for personal and guild annual recaps.

Personal recaps are strictly private: in guilds and non-bot private channels they are always sent
ephemerally so DM memories never leak, and only 1:1 `bot_dm` interactions post non-ephemerally.
Server (guild) recaps are offered only inside member servers, post publicly to the channel (with
an ephemeral fallback when channel send permission is missing), and never read personal memories.
"""

import asyncio
from pathlib import Path
from functools import cached_property
import contextlib
from collections.abc import Sequence

import logfire
import nextcord
from nextcord import (
    Locale,
    Interaction,
    MessageFlags,
    HTTPException,
    AllowedMentions,
    CategoryChannel,
    InteractionContextType,
)
from nextcord.ext import commands

from discordbot.typings.llm import LLMConfig
from discordbot.utils.ai_ban import check_ai_access_denial
from discordbot.typings.colors import DISCORD_RED, DISCORD_GREEN, DISCORD_YELLOW
from discordbot.typings.config import RecapConfig, load_bot_config
from discordbot.utils.ai_quota import check_ai_quota_denial
from discordbot.utils.timezone import database_now
from discordbot.cogs.recap.views import (
    RECAP_ACCENT_COLOR,
    RecapEntryView,
    RecapFlipperView,
    build_card_file,
    build_recap_notice_container,
)
from discordbot.typings.commands import INSTALL_CONTEXTS, INTERACTION_CONTEXTS
from discordbot.typings.timeouts import IMAGE_FETCH_TIMEOUT_SECONDS
from discordbot.utils.asyncio_locks import LoopLocalRegistry, spawn_tracked
from discordbot.utils.sqlite_config import ensure_database_upgraded
from discordbot.utils.discord_errors import report_discord_failure
from discordbot.services.recap.models import RecapMeta, RecapScopeType, GuildFetchContext
from discordbot.services.recap.storage import RecapStorage
from discordbot.services.recap.database import RecapDatabase
from discordbot.services.recap.orchestrator import RecapOrchestrator

_RECAP_TITLE = "🎁 破貓年度回顧"
_GUILD_RECAP_TITLE = "🏠 破貓群組年度大回顧"


class RecapCogs(commands.Cog):
    """Provides the `/recap` command and exposes `recap_orchestrator` for `gen_reply` hooks.

    Attributes:
        bot (commands.Bot): The Discord bot instance that owns this cog.
        llm_config (LLMConfig): Runtime LLM credentials for the LiteLLM proxy client.
        database (RecapDatabase): Persistence helper for `recap_record` rows in `reply.db`.
    """

    def __init__(self, bot: commands.Bot) -> None:
        """Initializes the recap cog without opening network clients at boot.

        Args:
            bot (commands.Bot): The Discord bot instance.
        """
        self.bot = bot
        self.llm_config = LLMConfig()
        self.database = RecapDatabase()
        self._tasks: set[asyncio.Task[None]] = set()
        self._guild_notify_channels: LoopLocalRegistry[tuple[int, int], int] = LoopLocalRegistry()

    @property
    def recap_config(self) -> RecapConfig:
        """Returns the current `[global.recap]` configuration."""
        return load_bot_config().global_config.recap

    @property
    def storage(self) -> RecapStorage:
        """Returns a `RecapStorage` rooted at the configured recap directory."""
        return RecapStorage(root_dir=Path(self.recap_config.directory))

    @cached_property
    def recap_orchestrator(self) -> RecapOrchestrator:
        """Returns the shared `RecapOrchestrator` used by `/recap` and `gen_reply` hooks."""
        return RecapOrchestrator(
            database=self.database,
            storage=self.storage,
            config_provider=lambda: self.recap_config,
            on_ready_callback=self._deliver_ready_recap_dm,
            avatar_fetcher=self._fetch_avatars_bytes,
            guild_context_fetcher=self._fetch_guild_context,
            talker_avatar_fetcher=self._fetch_talker_avatars,
            on_guild_ready_callback=self._deliver_ready_guild_recap,
        )

    def cog_unload(self) -> None:
        """Schedules graceful shutdown of in-flight recap tasks when the cog unloads."""
        if "recap_orchestrator" not in self.__dict__:
            return
        try:
            asyncio.get_running_loop()
        except RuntimeError:
            return
        spawn_tracked(
            coro=self.recap_orchestrator.shutdown(), tasks=self._tasks, name="recap-shutdown"
        )

    async def _fetch_single_avatar_bytes(self, user_id: int) -> bytes | None:
        """Fetches raw PNG bytes of `user_id`'s custom Discord avatar, returning None for defaults."""
        try:
            async with asyncio.timeout(delay=IMAGE_FETCH_TIMEOUT_SECONDS):
                user = self.bot.get_user(user_id)
                if user is None:
                    user = await self.bot.fetch_user(user_id)
                # Only non-default custom avatars feed `images.edit` character fusion.
                if user.avatar is None:
                    return None
                return await user.avatar.with_format("png").with_size(512).read()
        except Exception as exc:
            # Broad on purpose: best-effort avatar download degrades cleanly to text-only artwork.
            report_discord_failure(
                error=exc,
                not_found_message="Recap avatar lookup could not find user",
                forbidden_message="Recap avatar lookup refused by Discord",
                other_message="Recap avatar download failed; falling back to text-only cover art",
                user_id=user_id,
            )
            return None

    async def _fetch_bot_avatar_bytes(self) -> bytes | None:
        """Fetches raw PNG bytes of the bot's own Discord avatar, returning None on error."""
        bot_user = self.bot.user
        if bot_user is None or bot_user.avatar is None:
            return None
        try:
            async with asyncio.timeout(delay=IMAGE_FETCH_TIMEOUT_SECONDS):
                return await bot_user.avatar.with_format("png").with_size(512).read()
        except Exception as exc:
            # Broad on purpose: bot avatar failure degrades cleanly to user- or icon-only artwork.
            report_discord_failure(
                error=exc,
                not_found_message="Recap bot avatar lookup not found",
                forbidden_message="Recap bot avatar lookup refused",
                other_message="Recap bot avatar download failed; continuing without bot avatar",
                user_id=bot_user.id,
            )
            return None

    async def _fetch_avatars_bytes(self, user_id: int) -> tuple[bytes | None, bytes | None]:
        """Fetches `(user_avatar_bytes, bot_avatar_bytes)` for cover artwork and card rendering.

        Args:
            user_id (int): Discord user id whose custom avatar should be downloaded.
        """
        user_avatar = await self._fetch_single_avatar_bytes(user_id=user_id)
        bot_avatar = await self._fetch_bot_avatar_bytes()
        return user_avatar, bot_avatar

    async def _resolve_guild_member_count(self, guild: nextcord.Guild, guild_id: int) -> int:
        """Reads cached `member_count` or falls back to REST `with_counts=True`."""
        raw_count = guild.member_count or getattr(guild, "approximate_member_count", None)
        if raw_count is None:
            try:
                async with asyncio.timeout(delay=IMAGE_FETCH_TIMEOUT_SECONDS):
                    fetched = await self.bot.fetch_guild(guild_id, with_counts=True)
                    raw_count = fetched.member_count or getattr(
                        fetched, "approximate_member_count", None
                    )
            except Exception as exc:
                report_discord_failure(
                    error=exc,
                    not_found_message="Guild member count lookup not found",
                    forbidden_message="Guild member count lookup refused",
                    other_message="Guild member count fallback fetch failed",
                    guild_id=guild_id,
                )
        return max(0, int(raw_count or 0))

    async def _collect_guild_channel_ids(self, guild: nextcord.Guild, guild_id: int) -> list[int]:
        """Collects non-category channel IDs and cached/active thread IDs for `guild`."""
        channels = list(getattr(guild, "channels", ()))
        if not channels and hasattr(guild, "fetch_channels"):
            try:
                async with asyncio.timeout(delay=IMAGE_FETCH_TIMEOUT_SECONDS):
                    channels = list(await guild.fetch_channels())
            except Exception as exc:
                report_discord_failure(
                    error=exc,
                    not_found_message="Guild channels lookup not found",
                    forbidden_message="Guild channels lookup refused",
                    other_message="Guild channels fallback fetch failed",
                    guild_id=guild_id,
                )

        channel_ids: list[int] = []
        for ch in channels:
            if isinstance(ch, CategoryChannel):
                continue
            ch_id = getattr(ch, "id", None)
            if isinstance(ch_id, int):
                channel_ids.append(ch_id)
            channel_ids.extend(
                thread.id
                for thread in getattr(ch, "threads", ())
                if isinstance(getattr(thread, "id", None), int)
            )

        guild_threads = list(getattr(guild, "threads", ()))
        if not guild_threads and hasattr(guild, "active_threads"):
            try:
                async with asyncio.timeout(delay=IMAGE_FETCH_TIMEOUT_SECONDS):
                    guild_threads = list(await guild.active_threads())
            except Exception as exc:
                report_discord_failure(
                    error=exc,
                    not_found_message="Guild active threads lookup not found",
                    forbidden_message="Guild active threads lookup refused",
                    other_message="Guild active threads lookup failed",
                    guild_id=guild_id,
                )
        channel_ids.extend(
            thread.id for thread in guild_threads if isinstance(getattr(thread, "id", None), int)
        )
        return list(dict.fromkeys(channel_ids))

    async def _fetch_guild_context(self, guild_id: int) -> GuildFetchContext | None:
        """Resolves guild metadata, channel/thread IDs, bot IDs, icon, and bot avatar bytes.

        Safe without `Intents.members`: reads `guild.member_count` (with REST `with_counts=True`
        fallback) and gathers cached bot members alongside `self.bot.user.id`.

        Args:
            guild_id (int): Target Discord guild ID.
        """
        guild = self.bot.get_guild(guild_id)
        if guild is None:
            try:
                async with asyncio.timeout(delay=IMAGE_FETCH_TIMEOUT_SECONDS):
                    guild = await self.bot.fetch_guild(guild_id, with_counts=True)
            except Exception as exc:
                # Broad on purpose: non-member or inaccessible guild degrades cleanly to None.
                report_discord_failure(
                    error=exc,
                    not_found_message="Guild recap lookup could not find guild",
                    forbidden_message="Guild recap lookup refused by Discord",
                    other_message="Guild recap context fetch failed",
                    guild_id=guild_id,
                )
                return None

        member_count = await self._resolve_guild_member_count(guild=guild, guild_id=guild_id)
        channel_ids = await self._collect_guild_channel_ids(guild=guild, guild_id=guild_id)

        bot_ids: list[int] = [self.bot.user.id] if self.bot.user is not None else []
        bot_ids.extend(
            member.id
            for member in getattr(guild, "members", ())
            if getattr(member, "bot", False) and isinstance(getattr(member, "id", None), int)
        )

        guild_icon_bytes: bytes | None = None
        guild_icon = getattr(guild, "icon", None)
        if guild_icon is not None:
            try:
                async with asyncio.timeout(delay=IMAGE_FETCH_TIMEOUT_SECONDS):
                    guild_icon_bytes = await guild_icon.with_format("png").with_size(512).read()
            except Exception as exc:
                # Broad on purpose: icon download failure degrades cleanly to monogram emblem.
                report_discord_failure(
                    error=exc,
                    not_found_message="Guild icon download not found",
                    forbidden_message="Guild icon download refused",
                    other_message="Guild icon download failed; continuing without guild icon",
                    guild_id=guild_id,
                )

        bot_avatar_bytes = await self._fetch_bot_avatar_bytes()
        return GuildFetchContext(
            guild_name=guild.name,
            member_count=member_count,
            channel_ids=channel_ids,
            bot_user_ids=list(dict.fromkeys(bot_ids)),
            guild_icon_bytes=guild_icon_bytes,
            bot_avatar_bytes=bot_avatar_bytes,
        )

    async def _fetch_talker_avatar_one(
        self, guild_id: int, user_id: int
    ) -> tuple[int, bytes | None]:
        """Fetches PNG bytes for one Top 5 talker portrait, returning `(user_id, None)` on error."""
        try:
            async with asyncio.timeout(delay=IMAGE_FETCH_TIMEOUT_SECONDS):
                target: object | None = None
                guild = self.bot.get_guild(guild_id)
                if guild is not None:
                    target = guild.get_member(user_id)
                if target is None:
                    target = self.bot.get_user(user_id)
                if target is None:
                    target = await self.bot.fetch_user(user_id)
                asset = getattr(target, "avatar", None) or getattr(target, "display_avatar", None)
                if asset is None or not hasattr(asset, "with_format"):
                    return user_id, None
                data = await asset.with_format("png").with_size(512).read()
                return user_id, data or None
        except Exception as exc:
            # Broad on purpose: missing or unreachable talker avatar degrades to initial badge.
            report_discord_failure(
                error=exc,
                not_found_message="Guild recap talker avatar user not found",
                forbidden_message="Guild recap talker avatar fetch refused",
                other_message="Guild recap talker avatar download failed; skipping portrait",
                guild_id=guild_id,
                user_id=user_id,
            )
            return user_id, None

    async def _fetch_talker_avatars(
        self, guild_id: int, user_ids: Sequence[int]
    ) -> dict[int, bytes]:
        """Fetches avatar PNG bytes for Top 5 guild talkers concurrently, skipping failures.

        Args:
            guild_id (int): Target Discord guild ID.
            user_ids (Sequence[int]): Ordered top human talker user IDs.
        """
        unique_ids = list(dict.fromkeys(user_ids))
        if not unique_ids:
            return {}
        results = await asyncio.gather(
            *(self._fetch_talker_avatar_one(guild_id=guild_id, user_id=uid) for uid in unique_ids)
        )
        return {uid: data for uid, data in results if data}

    async def _deliver_ready_recap_dm(
        self, user_id: int, year: int, card_paths: list[Path], meta: RecapMeta
    ) -> bool:
        """Sends a finished personal recap to `user_id` via 1:1 DM with `RecapFlipperView`.

        Returns True when the DM landed so `RecapOrchestrator` stamps `notified_dm_at`, and False
        when DMs are closed or delivery fails (recap remains viewable via `/recap`).

        Args:
            user_id (int): Recipient Discord user id.
            year (int): Recap calendar year that finished generating.
            card_paths (list[Path]): Rendered card PNG paths on disk.
            meta (RecapMeta): Saved metadata snapshot carrying the annual title.
        """
        if not card_paths:
            logfire.warn(
                "Recap ready DM skipped because no card PNGs were provided",
                user_id=user_id,
                year=year,
            )
            return False
        share_card_path = self.storage.load_share_card_path(
            scope_type="user", scope_id=user_id, year=year
        )
        try:
            user = self.bot.get_user(user_id)
            if user is None:
                user = await self.bot.fetch_user(user_id)

            async def _mark_dm_viewed() -> None:
                await self.database.mark_viewed(scope_type="user", scope_id=user_id, year=year)

            flipper = RecapFlipperView(
                user_id=user_id,
                year=year,
                title=meta.title,
                card_paths=card_paths,
                share_card_path=share_card_path,
                ephemeral=False,
                on_viewed=_mark_dm_viewed,
            )
            first_file = await asyncio.to_thread(build_card_file, card_paths[0])
            sent = await user.send(
                view=flipper,
                file=first_file,
                flags=MessageFlags(is_components_v2=True),
                allowed_mentions=AllowedMentions.none(),
            )
            flipper.bind_message(message=sent)
            logfire.info(
                "Delivered personal annual recap via DM",
                user_id=user_id,
                year=year,
                message_id=sent.id,
            )
            return True
        except Exception as exc:
            # Broad on purpose: DM callback boundary; closed DMs or transient HTTP failures must
            # never crash the background orchestrator task.
            report_discord_failure(
                error=exc,
                not_found_message="Could not find user to DM finished recap",
                forbidden_message=(
                    "Could not DM finished recap (user DMs closed); recap remains available via /recap"
                ),
                other_message="Failed to DM finished personal recap",
                user_id=user_id,
                year=year,
            )
            return False

    async def _deliver_ready_guild_recap(
        self, guild_id: int, year: int, card_paths: list[Path], meta: RecapMeta
    ) -> bool:
        """Posts a finished guild recap publicly to the originating channel with `RecapFlipperView`.

        Degrades cleanly via `report_discord_failure` on `403 Missing Access` or missing channel
        handles while keeping the finished recap viewable through `/recap`.

        Args:
            guild_id (int): Target Discord guild ID.
            year (int): Recap calendar year that finished generating.
            card_paths (list[Path]): Rendered card PNG paths on disk.
            meta (RecapMeta): Saved metadata snapshot carrying the annual title.
        """
        channel_id = self._guild_notify_channels.pop(key=(guild_id, year))
        if not card_paths:
            logfire.warn(
                "Guild recap ready delivery skipped because no card PNGs were provided",
                guild_id=guild_id,
                year=year,
            )
            return False
        if channel_id is None:
            logfire.info(
                "Guild recap finished with no tracked originating channel; available via /recap",
                guild_id=guild_id,
                year=year,
            )
            return False

        share_card_path = self.storage.load_share_card_path(
            scope_type="guild", scope_id=guild_id, year=year
        )
        guild = self.bot.get_guild(guild_id)
        guild_name = guild.name if guild is not None else None
        try:
            channel = self.bot.get_channel(channel_id)
            if channel is None:
                channel = await self.bot.fetch_channel(channel_id)
            send = getattr(channel, "send", None)
            if send is None:
                logfire.warn(
                    "Guild recap originating channel is not messageable",
                    guild_id=guild_id,
                    channel_id=channel_id,
                    year=year,
                )
                return False

            async def _mark_guild_viewed() -> None:
                await self.database.mark_viewed(scope_type="guild", scope_id=guild_id, year=year)

            flipper = RecapFlipperView(
                user_id=0,
                year=year,
                title=meta.title,
                card_paths=card_paths,
                share_card_path=share_card_path,
                ephemeral=False,
                on_viewed=_mark_guild_viewed,
                scope_type="guild",
                guild_name=guild_name,
                guild_id=guild_id,
            )
            first_file = await asyncio.to_thread(build_card_file, card_paths[0])
            sent = await send(
                view=flipper,
                file=first_file,
                flags=MessageFlags(is_components_v2=True),
                allowed_mentions=AllowedMentions.none(),
            )
            flipper.bind_message(message=sent)
            logfire.info(
                "Delivered guild annual recap to channel",
                guild_id=guild_id,
                channel_id=channel_id,
                year=year,
                message_id=sent.id,
            )
            return True
        except Exception as exc:
            # Broad on purpose: channel delivery callback boundary; missing permissions or gone
            # channels must never crash the background orchestrator task.
            report_discord_failure(
                error=exc,
                not_found_message="Could not find channel to post finished guild recap",
                forbidden_message=(
                    "Missing permission to post finished guild recap in channel; "
                    "recap remains available via /recap"
                ),
                other_message="Failed to post finished guild annual recap",
                guild_id=guild_id,
                channel_id=channel_id,
                year=year,
            )
            return False

    async def _open_ready_recap(
        self,
        interaction: Interaction[commands.Bot],
        user_id: int,
        year: int,
        ephemeral: bool,
        already_deferred: bool = False,
    ) -> None:
        """Marks `year` viewed, loads card PNGs, and edits the interaction message to `RecapFlipperView`."""
        if not already_deferred:
            await interaction.response.defer()
        storage = self.storage
        try:
            card_paths = await asyncio.to_thread(storage.load_card_paths, "user", user_id, year)
            if not card_paths:
                await interaction.edit_original_message(
                    components=[
                        build_recap_notice_container(
                            title=_RECAP_TITLE,
                            description=f"找不到 {year} 年度回顧的卡片檔案，請稍後再試。",
                            accent_color=DISCORD_YELLOW,
                        )
                    ]
                )
                return
            await self.database.mark_viewed(scope_type="user", scope_id=user_id, year=year)
            meta = await asyncio.to_thread(storage.load_meta, "user", user_id, year)
            share_card_path = await asyncio.to_thread(
                storage.load_share_card_path, "user", user_id, year
            )
            title = meta.title if meta is not None else None
            if title is None:
                record = await self.database.get_record(
                    scope_type="user", scope_id=user_id, year=year
                )
                title = record.title if record is not None else None
            flipper = RecapFlipperView(
                user_id=user_id,
                year=year,
                title=title,
                card_paths=card_paths,
                share_card_path=share_card_path,
                ephemeral=ephemeral,
            )
            first_file = await asyncio.to_thread(build_card_file, card_paths[0])
            await interaction.edit_original_message(
                attachments=[], files=[first_file], view=flipper
            )
            flipper.bind_origin(interaction=interaction)
        except Exception as exc:
            # Broad on purpose: post-defer button callback boundary; surface error card cleanly.
            logfire.error(
                "Failed to open ready personal recap",
                user_id=user_id,
                year=year,
                error_type=type(exc).__name__,
                _exc_info=exc,
            )
            with contextlib.suppress(HTTPException):
                await interaction.edit_original_message(
                    components=[
                        build_recap_notice_container(
                            title=_RECAP_TITLE,
                            description="開啟年度回顧時發生錯誤，請稍後再試。",
                            accent_color=DISCORD_RED,
                        )
                    ]
                )

    async def _queue_user_recap(
        self, interaction: Interaction[commands.Bot], user_id: int, year: int, ephemeral: bool
    ) -> None:
        """Defers first, checks AI restrictions/quota, queues generation with DM notice, and updates card."""
        await interaction.response.defer()
        config = self.recap_config
        try:
            denial = await check_ai_access_denial(user_id=user_id, config=self.llm_config)
            if denial is None:
                denial = await check_ai_quota_denial(user_id=user_id)
            if denial is not None:
                await interaction.edit_original_message(
                    components=[
                        build_recap_notice_container(
                            title=_RECAP_TITLE,
                            description=denial.notice,
                            accent_color=DISCORD_YELLOW,
                        )
                    ]
                )
                return

            outcome = await self.recap_orchestrator.ensure_user_recap(
                user_id=user_id, year=year, notify_on_ready=True
            )
        except Exception as exc:
            # Broad on purpose: post-defer button callback boundary; report error cleanly.
            logfire.error(
                "Failed to queue personal recap generation",
                user_id=user_id,
                year=year,
                error_type=type(exc).__name__,
                _exc_info=exc,
            )
            with contextlib.suppress(HTTPException):
                await interaction.edit_original_message(
                    components=[
                        build_recap_notice_container(
                            title=_RECAP_TITLE,
                            description="排程生成年度回顧時發生錯誤，請稍後再試。",
                            accent_color=DISCORD_RED,
                        )
                    ]
                )
            return

        if outcome == "ready":
            await self._open_ready_recap(
                interaction=interaction,
                user_id=user_id,
                year=year,
                ephemeral=ephemeral,
                already_deferred=True,
            )
            return

        if outcome == "queued":
            container = build_recap_notice_container(
                title=f"🎁 {year} 個人年度回顧",
                description=f"破貓正在整理你的 {year} 年度回顧，完成後會直接私訊你!",
                accent_color=DISCORD_GREEN,
                footer_text="如果私訊未開啟，完成後也可以再使用 /recap 查看",
            )
        elif outcome == "ineligible":
            container = build_recap_notice_container(
                title=f"🎁 {year} 個人年度回顧",
                description=(
                    f"你在 {year} 年的發言紀錄還不夠多（至少需要 {config.manual_min_messages} 則），"
                    "今年暫時沒辦法整理成個人年度回顧，明年多來聊聊天吧!"
                ),
                accent_color=DISCORD_YELLOW,
            )
        else:
            container = build_recap_notice_container(
                title=f"🎁 {year} 個人年度回顧",
                description=(
                    f"{year} 年度回顧目前不在開放生成期間（僅於每年 {config.generation_month} 月開放）。"
                ),
                accent_color=DISCORD_YELLOW,
            )
        await interaction.edit_original_message(components=[container])

    async def _resolve_interaction_channel(
        self, interaction: Interaction[commands.Bot], guild_id: int, year: int
    ) -> object | None:
        """Resolves a sendable channel from `interaction`, falling back to cache and REST fetch."""
        if interaction.channel is not None:
            return interaction.channel
        if interaction.channel_id is None:
            return None
        channel = self.bot.get_channel(interaction.channel_id)
        if channel is not None:
            return channel
        try:
            return await self.bot.fetch_channel(interaction.channel_id)
        except HTTPException as exc:
            report_discord_failure(
                error=exc,
                not_found_message="Channel unavailable when fetching guild recap target",
                forbidden_message=(
                    "Missing permission to fetch channel for guild recap; "
                    "falling back to ephemeral viewer"
                ),
                other_message="Failed to fetch channel for guild recap; falling back to ephemeral",
                guild_id=guild_id,
                channel_id=interaction.channel_id,
                year=year,
            )
            return None

    async def _open_ready_guild_recap(  # noqa: PLR0913 -- carries interaction, caller/guild identity, year, and defer state
        self,
        interaction: Interaction[commands.Bot],
        user_id: int,
        guild_id: int,
        guild_name: str | None,
        year: int,
        already_deferred: bool = False,
    ) -> None:
        """Posts a ready guild recap publicly to the channel, falling back to an ephemeral flipper on 403."""
        if not already_deferred:
            await interaction.response.defer()
        storage = self.storage
        try:
            card_paths = await asyncio.to_thread(storage.load_card_paths, "guild", guild_id, year)
            if not card_paths:
                await interaction.edit_original_message(
                    components=[
                        build_recap_notice_container(
                            title=_GUILD_RECAP_TITLE,
                            description=f"找不到本群 {year} 年度回顧的卡片檔案，請稍後再試。",
                            accent_color=DISCORD_YELLOW,
                        )
                    ]
                )
                return

            meta = await asyncio.to_thread(storage.load_meta, "guild", guild_id, year)
            share_card_path = await asyncio.to_thread(
                storage.load_share_card_path, "guild", guild_id, year
            )
            title = meta.title if meta is not None else None
            if title is None:
                record = await self.database.get_record(
                    scope_type="guild", scope_id=guild_id, year=year
                )
                title = record.title if record is not None else None

            channel = await self._resolve_interaction_channel(
                interaction=interaction, guild_id=guild_id, year=year
            )
            send = getattr(channel, "send", None) if channel is not None else None

            if send is not None:
                public_flipper = RecapFlipperView(
                    user_id=user_id,
                    year=year,
                    title=title,
                    card_paths=card_paths,
                    share_card_path=share_card_path,
                    ephemeral=False,
                    scope_type="guild",
                    guild_name=guild_name,
                    guild_id=guild_id,
                )
                first_file = await asyncio.to_thread(build_card_file, card_paths[0])
                try:
                    sent = await send(
                        view=public_flipper,
                        file=first_file,
                        flags=MessageFlags(is_components_v2=True),
                        allowed_mentions=AllowedMentions.none(),
                    )
                except HTTPException as exc:
                    public_flipper.stop()
                    report_discord_failure(
                        error=exc,
                        not_found_message="Channel unavailable when posting guild recap",
                        forbidden_message=(
                            "Missing channel send permission for guild recap; "
                            "falling back to ephemeral viewer"
                        ),
                        other_message="Failed to post public guild recap; falling back to ephemeral",
                        guild_id=guild_id,
                        channel_id=interaction.channel_id,
                        year=year,
                    )
                else:
                    public_flipper.bind_message(message=sent)
                    await self.database.mark_viewed(
                        scope_type="guild", scope_id=guild_id, year=year
                    )
                    await interaction.edit_original_message(
                        components=[
                            build_recap_notice_container(
                                title=f"🏠 {year} 群組年度大回顧",
                                description=f"已將本群 {year} 年度回顧張貼到頻道!",
                                accent_color=DISCORD_GREEN,
                            )
                        ]
                    )
                    return

            # Fallback when channel send is unavailable or refused (e.g. 403 Missing Access):
            # rebuild a fresh File and display the guild flipper ephemerally on the entry message.
            await self.database.mark_viewed(scope_type="guild", scope_id=guild_id, year=year)
            fallback_flipper = RecapFlipperView(
                user_id=user_id,
                year=year,
                title=title,
                card_paths=card_paths,
                share_card_path=share_card_path,
                ephemeral=True,
                scope_type="guild",
                guild_name=guild_name,
                guild_id=guild_id,
            )
            fallback_file = await asyncio.to_thread(build_card_file, card_paths[0])
            await interaction.edit_original_message(
                attachments=[], files=[fallback_file], view=fallback_flipper
            )
            fallback_flipper.bind_origin(interaction=interaction)
        except Exception as exc:
            # Broad on purpose: post-defer button callback boundary; surface error card cleanly.
            logfire.error(
                "Failed to open ready guild recap",
                guild_id=guild_id,
                user_id=user_id,
                year=year,
                error_type=type(exc).__name__,
                _exc_info=exc,
            )
            with contextlib.suppress(HTTPException):
                await interaction.edit_original_message(
                    components=[
                        build_recap_notice_container(
                            title=_GUILD_RECAP_TITLE,
                            description="開啟群組年度回顧時發生錯誤，請稍後再試。",
                            accent_color=DISCORD_RED,
                        )
                    ]
                )

    def _build_guild_queue_notice(
        self, outcome: str, year: int, generation_month: int
    ) -> nextcord.components.Container:
        """Builds the Components V2 status notice for a non-ready guild queue outcome."""
        if outcome == "queued":
            return build_recap_notice_container(
                title=f"🏠 {year} 群組年度大回顧",
                description=f"破貓正在整理本群的 {year} 年度大回顧，完成後會直接張貼到這個頻道!",
                accent_color=DISCORD_GREEN,
                footer_text="如果頻道權限不足，完成後也可以再使用 /recap 查看",
            )
        if outcome == "ineligible":
            return build_recap_notice_container(
                title=f"🏠 {year} 群組年度大回顧",
                description=(
                    f"本群在 {year} 年的公開發言紀錄或活躍人數還不夠多，"
                    "今年暫時沒辦法整理成群組年度大回顧!"
                ),
                accent_color=DISCORD_YELLOW,
            )
        return build_recap_notice_container(
            title=f"🏠 {year} 群組年度大回顧",
            description=(
                f"{year} 群組年度大回顧目前不在開放生成期間（僅於每年 {generation_month} 月開放）。"
            ),
            accent_color=DISCORD_YELLOW,
        )

    async def _queue_guild_recap(
        self,
        interaction: Interaction[commands.Bot],
        user_id: int,
        guild_id: int,
        guild_name: str | None,
        year: int,
    ) -> None:
        """Defers first, checks AI restrictions/quota, queues guild generation, and updates card."""
        await interaction.response.defer()
        config = self.recap_config
        channel_id = interaction.channel_id
        had_tracked_channel = False
        try:
            denial = await check_ai_access_denial(user_id=user_id, config=self.llm_config)
            if denial is None:
                denial = await check_ai_quota_denial(user_id=user_id)
            if denial is not None:
                await interaction.edit_original_message(
                    components=[
                        build_recap_notice_container(
                            title=_GUILD_RECAP_TITLE,
                            description=denial.notice,
                            accent_color=DISCORD_YELLOW,
                        )
                    ]
                )
                return

            had_tracked_channel = self._guild_notify_channels.get(key=(guild_id, year)) is not None
            if channel_id is not None:
                self._guild_notify_channels.setdefault(key=(guild_id, year), default=channel_id)
            outcome = await self.recap_orchestrator.ensure_guild_recap(
                guild_id=guild_id, year=year, notify_on_ready=True
            )
        except Exception as exc:
            # Broad on purpose: post-defer button callback boundary; clean up registry and report.
            if not had_tracked_channel:
                self._guild_notify_channels.pop(key=(guild_id, year))
            logfire.error(
                "Failed to queue guild recap generation",
                guild_id=guild_id,
                user_id=user_id,
                year=year,
                error_type=type(exc).__name__,
                _exc_info=exc,
            )
            with contextlib.suppress(HTTPException):
                await interaction.edit_original_message(
                    components=[
                        build_recap_notice_container(
                            title=_GUILD_RECAP_TITLE,
                            description="排程生成群組年度回顧時發生錯誤，請稍後再試。",
                            accent_color=DISCORD_RED,
                        )
                    ]
                )
            return

        if outcome == "ready":
            self._guild_notify_channels.pop(key=(guild_id, year))
            await self._open_ready_guild_recap(
                interaction=interaction,
                user_id=user_id,
                guild_id=guild_id,
                guild_name=guild_name,
                year=year,
                already_deferred=True,
            )
            return

        if outcome != "queued" and not had_tracked_channel:
            self._guild_notify_channels.pop(key=(guild_id, year))
        container = self._build_guild_queue_notice(
            outcome=outcome, year=year, generation_month=config.generation_month
        )
        await interaction.edit_original_message(components=[container])

    async def _load_scope_year_state(
        self,
        scope_type: RecapScopeType,
        scope_id: int,
        current_year: int,
        in_generation_window: bool,
    ) -> tuple[dict[int, str], dict[int, str | None]]:
        """Loads `(year_statuses, year_titles)` for one user or guild scope."""
        storage = self.storage
        saved_years = await asyncio.to_thread(storage.list_saved_years, scope_type, scope_id)
        ready_db_years = await self.database.list_ready_years(
            scope_type=scope_type, scope_id=scope_id
        )
        current_record = await self.database.get_record(
            scope_type=scope_type, scope_id=scope_id, year=current_year
        )
        # A year is ready only when both DB status is `ready` and rendered PNGs exist on disk
        # (so an active `--force` regeneration shows `generating` instead of stale cards).
        ready_years = sorted(set(ready_db_years) & set(saved_years), reverse=True)
        year_statuses: dict[int, str] = {}
        year_titles: dict[int, str | None] = {}
        for year in ready_years:
            year_statuses[year] = "ready"
            meta = await asyncio.to_thread(storage.load_meta, scope_type, scope_id, year)
            year_titles[year] = meta.title if meta is not None else None

        if current_year not in year_statuses:
            if current_record is not None and current_record.status in {"pending", "generating"}:
                year_statuses[current_year] = current_record.status
                year_titles[current_year] = current_record.title
            elif in_generation_window:
                year_statuses[current_year] = (
                    current_record.status if current_record is not None else "none"
                )
                year_titles[current_year] = None
        return year_statuses, year_titles

    def _resolve_member_guild(
        self, interaction: Interaction[commands.Bot]
    ) -> tuple[int | None, str | None]:
        """Returns `(guild_id, guild_name)` only for member servers, else `(None, None)`."""
        member_guild = interaction.guild
        if member_guild is None and interaction.guild_id is not None:
            member_guild = self.bot.get_guild(interaction.guild_id)
        if member_guild is None:
            return None, None
        return member_guild.id, member_guild.name

    def _build_entry_view(  # noqa: PLR0913 -- wires personal and optional guild state/callbacks
        self,
        user_id: int,
        display_name: str,
        current_year: int,
        in_generation_window: bool,
        selectable_years: list[int],
        year_statuses: dict[int, str],
        year_titles: dict[int, str | None],
        ephemeral: bool,
        guild_id: int | None,
        guild_name: str | None,
        guild_year_statuses: dict[int, str],
        guild_year_titles: dict[int, str | None],
    ) -> RecapEntryView:
        """Builds a `RecapEntryView` wired to this cog's personal and optional guild handlers."""

        async def handle_open(btn_interaction: Interaction[commands.Bot], year: int) -> None:
            await self._open_ready_recap(
                interaction=btn_interaction, user_id=user_id, year=year, ephemeral=ephemeral
            )

        async def handle_generate(btn_interaction: Interaction[commands.Bot], year: int) -> None:
            await self._queue_user_recap(
                interaction=btn_interaction, user_id=user_id, year=year, ephemeral=ephemeral
            )

        async def handle_open_guild(btn_interaction: Interaction[commands.Bot], year: int) -> None:
            if guild_id is None:
                await btn_interaction.response.defer()
                return
            await self._open_ready_guild_recap(
                interaction=btn_interaction,
                user_id=user_id,
                guild_id=guild_id,
                guild_name=guild_name,
                year=year,
            )

        async def handle_generate_guild(
            btn_interaction: Interaction[commands.Bot], year: int
        ) -> None:
            if guild_id is None:
                await btn_interaction.response.defer()
                return
            await self._queue_guild_recap(
                interaction=btn_interaction,
                user_id=user_id,
                guild_id=guild_id,
                guild_name=guild_name,
                year=year,
            )

        return RecapEntryView(
            user_id=user_id,
            display_name=display_name,
            current_year=current_year,
            in_generation_window=in_generation_window,
            selectable_years=selectable_years,
            year_statuses=year_statuses,
            year_titles=year_titles,
            ephemeral=ephemeral,
            on_open_recap=handle_open,
            on_generate_recap=handle_generate,
            guild_id=guild_id,
            guild_name=guild_name,
            guild_year_statuses=guild_year_statuses if guild_id is not None else None,
            guild_year_titles=guild_year_titles if guild_id is not None else None,
            on_open_guild_recap=handle_open_guild if guild_id is not None else None,
            on_generate_guild_recap=handle_generate_guild if guild_id is not None else None,
        )

    @nextcord.slash_command(
        name="recap",
        description="View or generate your personal or server annual recap.",
        name_localizations={Locale.zh_TW: "年度回顧", Locale.ja: "年間振り返り"},
        description_localizations={
            Locale.zh_TW: "查看或生成個人或本群的破貓年度回顧",
            Locale.ja: "個人またはサーバーの年間振り返りを表示・生成します",
        },
        nsfw=False,
        integration_types=INSTALL_CONTEXTS,
        contexts=INTERACTION_CONTEXTS,
    )
    async def recap(self, interaction: Interaction[commands.Bot]) -> None:
        """Opens the personal (and member-server guild) annual recap entry panel.

        Always responds ephemerally outside 1:1 bot DMs (`InteractionContextType.bot_dm`) so
        personal DM memories can never leak into a guild channel or group DM. Guild controls are
        included only inside member servers where the bot belongs to the guild.

        Args:
            interaction (Interaction[commands.Bot]): Slash command interaction.
        """
        user = interaction.user
        if user is None:
            return
        ephemeral = interaction.context != InteractionContextType.bot_dm
        await interaction.response.defer(ephemeral=ephemeral)

        config = self.recap_config
        flags = MessageFlags(is_components_v2=True)
        if not config.enabled:
            container = build_recap_notice_container(
                title=_RECAP_TITLE,
                description="年度回顧功能目前已暫停開放。",
                accent_color=DISCORD_YELLOW,
            )
            await interaction.followup.send(  # ty: ignore[no-matching-overload] -- nextcord 3.2.0 Webhook.send overloads omit components
                components=[container],
                flags=flags,
                ephemeral=ephemeral,
                allowed_mentions=AllowedMentions.none(),
            )
            return

        now = database_now()
        current_year = now.year
        in_generation_window = now.month == config.generation_month
        year_statuses, year_titles = await self._load_scope_year_state(
            scope_type="user",
            scope_id=user.id,
            current_year=current_year,
            in_generation_window=in_generation_window,
        )

        # Only expose guild recap mode in member servers (never in DMs, group DMs, or guilds the
        # bot has not joined, where `interaction.guild` and `bot.get_guild(guild_id)` are None).
        guild_id, guild_name = self._resolve_member_guild(interaction=interaction)
        guild_year_statuses: dict[int, str] = {}
        guild_year_titles: dict[int, str | None] = {}
        if guild_id is not None:
            guild_year_statuses, guild_year_titles = await self._load_scope_year_state(
                scope_type="guild",
                scope_id=guild_id,
                current_year=current_year,
                in_generation_window=in_generation_window,
            )

        selectable_years = sorted(set(year_statuses) | set(guild_year_statuses), reverse=True)
        if not selectable_years:
            scope_phrase = "個人或本群年度回顧" if guild_id is not None else "個人年度回顧"
            container = build_recap_notice_container(
                title=_RECAP_TITLE,
                description=(
                    f"目前還沒有已儲存的{scope_phrase}。{current_year} 年度回顧將於 "
                    f"{config.generation_month} 月開放生成。"
                ),
                accent_color=RECAP_ACCENT_COLOR,
            )
            await interaction.followup.send(  # ty: ignore[no-matching-overload] -- nextcord 3.2.0 Webhook.send overloads omit components
                components=[container],
                flags=flags,
                ephemeral=ephemeral,
                allowed_mentions=AllowedMentions.none(),
            )
            return

        view = self._build_entry_view(
            user_id=user.id,
            display_name=user.display_name,
            current_year=current_year,
            in_generation_window=in_generation_window,
            selectable_years=selectable_years,
            year_statuses=year_statuses,
            year_titles=year_titles,
            ephemeral=ephemeral,
            guild_id=guild_id,
            guild_name=guild_name,
            guild_year_statuses=guild_year_statuses,
            guild_year_titles=guild_year_titles,
        )
        await interaction.followup.send(
            view=view, flags=flags, ephemeral=ephemeral, allowed_mentions=AllowedMentions.none()
        )
        view.bind_origin(interaction=interaction)


def setup(bot: commands.Bot) -> None:
    """Upgrades `reply.db` and adds `RecapCogs` to the bot.

    Args:
        bot (commands.Bot): The Discord bot instance.
    """
    ensure_database_upgraded(section="reply")
    bot.add_cog(RecapCogs(bot=bot), override=True)
