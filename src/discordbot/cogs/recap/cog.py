"""Slash command `/recap` and background orchestration wiring for personal annual recaps.

Personal recaps are strictly private: in guilds and non-bot private channels they are always sent
ephemerally so DM memories never leak, and only 1:1 `bot_dm` interactions post non-ephemerally.
"""

import asyncio
from pathlib import Path
from functools import cached_property
import contextlib

import logfire
import nextcord
from nextcord import (
    Locale,
    Interaction,
    MessageFlags,
    HTTPException,
    AllowedMentions,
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
from discordbot.utils.asyncio_locks import spawn_tracked
from discordbot.utils.sqlite_config import ensure_database_upgraded
from discordbot.utils.discord_errors import report_discord_failure
from discordbot.services.recap.models import RecapMeta
from discordbot.services.recap.storage import RecapStorage
from discordbot.services.recap.database import RecapDatabase
from discordbot.services.recap.orchestrator import RecapOrchestrator

_RECAP_TITLE = "🎁 破貓個人年度回顧"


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

    async def _fetch_avatars_bytes(self, user_id: int) -> tuple[bytes | None, bytes | None]:
        """Fetches `(user_avatar_bytes, bot_avatar_bytes)` for cover artwork and card rendering.

        Args:
            user_id (int): Discord user id whose custom avatar should be downloaded.
        """
        user_avatar = await self._fetch_single_avatar_bytes(user_id=user_id)
        bot_avatar: bytes | None = None
        bot_user = self.bot.user
        if bot_user is not None and bot_user.avatar is not None:
            try:
                bot_avatar = await bot_user.avatar.with_format("png").with_size(512).read()
            except Exception as exc:
                # Broad on purpose: bot avatar failure degrades cleanly to user-only artwork.
                report_discord_failure(
                    error=exc,
                    not_found_message="Recap bot avatar lookup not found",
                    forbidden_message="Recap bot avatar lookup refused",
                    other_message="Recap bot avatar download failed; continuing without bot avatar",
                    user_id=bot_user.id,
                )
        return user_avatar, bot_avatar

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

    @nextcord.slash_command(
        name="recap",
        description="View or generate your personal annual recap.",
        name_localizations={Locale.zh_TW: "年度回顧", Locale.ja: "年間振り返り"},
        description_localizations={
            Locale.zh_TW: "查看或生成你的破貓個人年度回顧",
            Locale.ja: "あなたの個人年間振り返りを表示または生成します",
        },
        nsfw=False,
        integration_types=INSTALL_CONTEXTS,
        contexts=INTERACTION_CONTEXTS,
    )
    async def recap(self, interaction: Interaction[commands.Bot]) -> None:
        """Opens the personal annual recap year selector and action panel.

        Always responds ephemerally outside 1:1 bot DMs (`InteractionContextType.bot_dm`) so
        personal DM memories can never leak into a guild channel or group DM.

        Args:
            interaction (Interaction[commands.Bot]): Slash command interaction.
        """
        user = interaction.user
        if user is None:
            return
        is_bot_dm = interaction.context == InteractionContextType.bot_dm
        ephemeral = not is_bot_dm
        await interaction.response.defer(ephemeral=ephemeral)

        config = self.recap_config
        flags = MessageFlags(is_components_v2=True)
        if not config.enabled:
            container = build_recap_notice_container(
                title=_RECAP_TITLE,
                description="個人年度回顧功能目前已暫停開放。",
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
        storage = self.storage
        saved_years = await asyncio.to_thread(storage.list_saved_years, "user", user.id)
        ready_db_years = await self.database.list_ready_years(scope_type="user", scope_id=user.id)
        current_record = await self.database.get_record(
            scope_type="user", scope_id=user.id, year=current_year
        )

        # A year is ready only when both DB status is `ready` and rendered PNGs exist on disk
        # (so an active `--force` regeneration shows `generating` instead of stale cards).
        ready_years = sorted(set(ready_db_years) & set(saved_years), reverse=True)
        year_statuses: dict[int, str] = {}
        year_titles: dict[int, str | None] = {}
        for year in ready_years:
            year_statuses[year] = "ready"
            meta = await asyncio.to_thread(storage.load_meta, "user", user.id, year)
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

        selectable_years = sorted(year_statuses, reverse=True)
        if not selectable_years:
            container = build_recap_notice_container(
                title=_RECAP_TITLE,
                description=(
                    f"目前還沒有已儲存的個人年度回顧。{current_year} 年度回顧將於 "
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

        async def handle_open(btn_interaction: Interaction[commands.Bot], year: int) -> None:
            await self._open_ready_recap(
                interaction=btn_interaction, user_id=user.id, year=year, ephemeral=ephemeral
            )

        async def handle_generate(btn_interaction: Interaction[commands.Bot], year: int) -> None:
            await self._queue_user_recap(
                interaction=btn_interaction, user_id=user.id, year=year, ephemeral=ephemeral
            )

        view = RecapEntryView(
            user_id=user.id,
            display_name=user.display_name,
            current_year=current_year,
            in_generation_window=in_generation_window,
            selectable_years=selectable_years,
            year_statuses=year_statuses,
            year_titles=year_titles,
            ephemeral=ephemeral,
            on_open_recap=handle_open,
            on_generate_recap=handle_generate,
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
