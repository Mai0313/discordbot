"""Discord-free concurrency, retry, prewarm, and delivery orchestrator for annual recaps."""

import asyncio
from pathlib import Path
from datetime import datetime
from collections.abc import Callable, Sequence, Awaitable

from openai import AsyncOpenAI
import logfire
from pydantic import Field, BaseModel, ConfigDict, PrivateAttr, SkipValidation

from discordbot.typings.llm import LLMCredentials
from discordbot.typings.config import RecapConfig, load_bot_config
from discordbot.utils.timezone import as_taipei, database_now
from discordbot.utils.asyncio_locks import LoopLocalRegistry, LoopLocalSemaphore
from discordbot.utils.sqlite_config import DATABASE_DIR
from discordbot.services.recap.stats import (
    count_user_messages,
    list_eligible_user_ids,
    collect_user_recap_stats,
)
from discordbot.services.recap.models import (
    RecapMeta,
    RecapScopeType,
    GuildFetchContext,
    BatchPrewarmReport,
    RecapEnsureOutcome,
)
from discordbot.services.recap.writer import RecapCopyWriter
from discordbot.services.recap.artwork import RecapArtworkGenerator
from discordbot.services.recap.storage import RecapStorage
from discordbot.services.recap.database import RecapDatabase
from discordbot.services.recap.renderer import render_user_recap_bundle
from discordbot.services.recap.guild_stats import (
    list_eligible_guild_ids,
    collect_guild_recap_stats,
    count_guild_human_messages,
)
from discordbot.services.recap.guild_renderer import render_guild_recap_bundle

type AvatarFetcher = Callable[[int], Awaitable[tuple[bytes | None, bytes | None]]]
type OnReadyCallback = Callable[[int, int, list[Path], RecapMeta], Awaitable[bool | None]]
type GuildContextFetcher = Callable[[int], Awaitable[GuildFetchContext | None]]
type TalkerAvatarFetcher = Callable[[int, Sequence[int]], Awaitable[dict[int, bytes]]]
type OnGuildReadyCallback = Callable[[int, int, list[Path], RecapMeta], Awaitable[bool | None]]


def _default_recap_config() -> RecapConfig:
    """Reads the live `[global.recap]` settings from `config.toml`."""
    return load_bot_config().global_config.recap


class RecapOrchestrator(BaseModel):
    """Coordinates stats aggregation, copywriting, artwork, rendering, storage, and retries."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    database: RecapDatabase = Field(
        default_factory=RecapDatabase,
        description="Async repository backing `recap_record` in `reply.db`.",
    )
    storage: RecapStorage = Field(
        default_factory=RecapStorage,
        description="Atomic file store saving rendered PNG cards and `meta.json`.",
    )
    config_provider: Callable[[], RecapConfig] = Field(
        default=_default_recap_config,
        description="Callable returning the current `[global.recap]` configuration.",
    )
    messages_db_path: Path = Field(
        default=DATABASE_DIR / "messages.db",
        description="Path to the read-only `messages.db` SQLite store.",
    )
    reply_db_path: Path = Field(
        default=DATABASE_DIR / "reply.db",
        description="Path to the read-only `reply.db` SQLite store.",
    )
    client: SkipValidation[AsyncOpenAI | None] = Field(
        default=None,
        description="Optional shared LiteLLM-proxy `AsyncOpenAI` client; lazily constructed if None.",
    )
    writer: RecapCopyWriter | None = Field(
        default=None,
        description="Optional injected copywriter; lazily constructed on first use when None.",
    )
    artwork_generator: RecapArtworkGenerator | None = Field(
        default=None,
        description="Optional injected artwork generator; lazily constructed on first use when None.",
    )
    avatar_fetcher: SkipValidation[AvatarFetcher | None] = Field(
        default=None,
        description="Optional async `(user_id) -> (user_avatar_bytes, bot_avatar_bytes)` hook.",
    )
    on_ready_callback: SkipValidation[OnReadyCallback | None] = Field(
        default=None,
        description="Optional async hook invoked when a `notify_on_ready` recap finishes.",
    )
    guild_context_fetcher: SkipValidation[GuildContextFetcher | None] = Field(
        default=None,
        description="Optional async `(guild_id) -> GuildFetchContext | None` hook for guild recaps.",
    )
    talker_avatar_fetcher: SkipValidation[TalkerAvatarFetcher | None] = Field(
        default=None,
        description="Optional async `(guild_id, user_ids) -> dict[int, bytes]` hook for Top 5 talker avatars.",
    )
    on_guild_ready_callback: SkipValidation[OnGuildReadyCallback | None] = Field(
        default=None,
        description="Optional async hook invoked when a `notify_on_ready` guild recap finishes.",
    )
    now_provider: Callable[[], datetime] = Field(
        default=database_now,
        description="Clock returning the current Asia/Taipei datetime (injectable in tests).",
    )
    retry_base_delay_seconds: float = Field(
        default=2.0,
        ge=0.0,
        description="Initial exponential backoff delay in seconds between retry attempts.",
    )

    _owned_client: AsyncOpenAI | None = PrivateAttr(default=None)
    _semaphore: LoopLocalSemaphore | None = PrivateAttr(default=None)
    _tasks: LoopLocalRegistry[tuple[RecapScopeType, int, int], asyncio.Task[None]] = PrivateAttr(
        default_factory=LoopLocalRegistry
    )

    def _get_config(self) -> RecapConfig:
        """Returns the current `RecapConfig` snapshot."""
        return self.config_provider()

    def _get_semaphore(self) -> asyncio.Semaphore:
        """Returns the loop-local concurrency semaphore sized by `config.max_concurrency`."""
        if self._semaphore is None:
            self._semaphore = LoopLocalSemaphore(
                capacity_provider=lambda: self._get_config().max_concurrency
            )
        return self._semaphore.get()

    def _get_openai_client(self) -> AsyncOpenAI:
        """Returns the injected `AsyncOpenAI` client or lazily builds an owned proxy client."""
        if self.client is not None:
            return self.client
        if self._owned_client is None:
            credentials = LLMCredentials()
            self._owned_client = AsyncOpenAI(
                api_key=credentials.api_key, base_url=credentials.base_url or None
            )
        return self._owned_client

    def _get_writer(self) -> RecapCopyWriter:
        """Returns the injected or lazily created `RecapCopyWriter`."""
        if self.writer is not None:
            return self.writer
        return RecapCopyWriter(client=self._get_openai_client())

    def _get_artwork_generator(self) -> RecapArtworkGenerator:
        """Returns the injected or lazily created `RecapArtworkGenerator`."""
        if self.artwork_generator is not None:
            return self.artwork_generator
        return RecapArtworkGenerator(client=self._get_openai_client())

    def _now(self) -> datetime:
        """Returns the current Asia/Taipei datetime."""
        return as_taipei(dt=self.now_provider())

    def default_year(self) -> int:
        """Returns the current calendar year in Asia/Taipei."""
        return self._now().year

    def is_generation_open(self, year: int | None = None) -> bool:
        """Returns whether new recap generation is open for `year` under `[global.recap]`."""
        config = self._get_config()
        if not config.enabled:
            return False
        now = self._now()
        target_year = now.year if year is None else year
        return now.year == target_year and now.month == config.generation_month

    def is_prewarm_open(self, year: int | None = None) -> bool:
        """Returns whether automatic background prewarming is active for `year`."""
        config = self._get_config()
        if not config.enabled or not config.prewarm_enabled:
            return False
        now = self._now()
        target_year = now.year if year is None else year
        return (
            now.year == target_year
            and now.month == config.generation_month
            and now.day >= config.prewarm_start_day
        )

    def _has_saved_bundle(
        self, scope_id: int, year: int, scope_type: RecapScopeType = "user"
    ) -> bool:
        """Returns whether both `meta.json` and at least one rendered PNG card exist on disk."""
        return bool(
            self.storage.load_meta(scope_type=scope_type, scope_id=scope_id, year=year) is not None
            and self.storage.load_card_paths(scope_type=scope_type, scope_id=scope_id, year=year)
        )

    def _schedule_background(self, user_id: int, year: int, force: bool = False) -> bool:
        """Schedules a deduplicated background generation task for `(user_id, year)`."""
        key: tuple[RecapScopeType, int, int] = ("user", user_id, year)
        existing = self._tasks.get(key=key)
        if existing is not None and not existing.done():
            return False

        task = asyncio.create_task(
            coro=self._run_background_job(user_id=user_id, year=year, force=force),
            name=f"recap-user-{user_id}-{year}",
        )
        self._tasks.set(key=key, value=task)

        def _cleanup(finished: asyncio.Task[None]) -> None:
            if self._tasks.get(key=key) is finished:
                self._tasks.pop(key=key)
            if finished.cancelled():
                return
            exc = finished.exception()
            if exc is not None:
                logfire.error(
                    "Unhandled exception escaped recap background task",
                    user_id=user_id,
                    year=year,
                    error_type=type(exc).__name__,
                    _exc_info=exc,
                )

        task.add_done_callback(_cleanup)
        return True

    def _schedule_guild_background(self, guild_id: int, year: int, force: bool = False) -> bool:
        """Schedules a deduplicated background generation task for `('guild', guild_id, year)`."""
        key: tuple[RecapScopeType, int, int] = ("guild", guild_id, year)
        existing = self._tasks.get(key=key)
        if existing is not None and not existing.done():
            return False

        task = asyncio.create_task(
            coro=self._run_guild_background_job(guild_id=guild_id, year=year, force=force),
            name=f"recap-guild-{guild_id}-{year}",
        )
        self._tasks.set(key=key, value=task)

        def _cleanup(finished: asyncio.Task[None]) -> None:
            if self._tasks.get(key=key) is finished:
                self._tasks.pop(key=key)
            if finished.cancelled():
                return
            exc = finished.exception()
            if exc is not None:
                logfire.error(
                    "Unhandled exception escaped guild recap background task",
                    guild_id=guild_id,
                    year=year,
                    error_type=type(exc).__name__,
                    _exc_info=exc,
                )

        task.add_done_callback(_cleanup)
        return True

    async def _run_guild_background_job(
        self, guild_id: int, year: int, force: bool = False
    ) -> None:
        """Runs `generate_guild_recap` in the background, logging final failure cleanly."""
        try:
            await self.generate_guild_recap(guild_id=guild_id, year=year, force=force)
        except Exception as exc:
            # Broad on purpose: background fire-and-forget job records final failure in DB and logs.
            logfire.error(
                "Guild recap background generation failed after retries",
                guild_id=guild_id,
                year=year,
                error_type=type(exc).__name__,
                _exc_info=exc,
            )

    async def _run_background_job(self, user_id: int, year: int, force: bool = False) -> None:
        """Runs `generate_user_recap` in the background, logging final failure cleanly."""
        try:
            await self.generate_user_recap(user_id=user_id, year=year, force=force)
        except Exception as exc:
            # Broad on purpose: background fire-and-forget job records final failure in DB and logs.
            logfire.error(
                "Recap background generation failed after retries",
                user_id=user_id,
                year=year,
                error_type=type(exc).__name__,
                _exc_info=exc,
            )

    async def _fetch_avatars_best_effort(self, user_id: int) -> tuple[bytes | None, bytes | None]:
        """Fetches `(user_avatar, bot_avatar)` bytes best-effort, degrading to `(None, None)`."""
        if self.avatar_fetcher is None:
            return None, None
        try:
            return await self.avatar_fetcher(user_id)
        except Exception as exc:
            # Broad on purpose: avatar fetch errors must never block recap rendering.
            logfire.warn(
                "Failed to fetch avatars for recap; continuing with monogram fallback",
                user_id=user_id,
                error_type=type(exc).__name__,
                _exc_info=exc,
            )
            return None, None

    async def _notify_ready_best_effort(
        self, user_id: int, year: int, card_paths: list[Path], meta: RecapMeta
    ) -> None:
        """Invokes `on_ready_callback` once when `notify_on_ready=True` and not yet notified."""
        if self.on_ready_callback is None:
            return
        record = await self.database.get_record(scope_type="user", scope_id=user_id, year=year)
        if record is None or not record.notify_on_ready or record.notified_dm_at is not None:
            return
        try:
            delivered = await self.on_ready_callback(user_id, year, card_paths, meta)
        except Exception as exc:
            # Broad on purpose: DM delivery failures must not fail an already-completed recap.
            logfire.warn(
                "Recap on_ready_callback failed; recap remains available via slash command",
                user_id=user_id,
                year=year,
                error_type=type(exc).__name__,
                _exc_info=exc,
            )
            return
        if delivered is not False:
            await self.database.mark_dm_notified(scope_type="user", scope_id=user_id, year=year)

    async def generate_user_recap(
        self,
        user_id: int,
        year: int,
        force: bool = False,
        semaphore: asyncio.Semaphore | None = None,
    ) -> RecapMeta:
        """Executes the full recap pipeline with semaphore bounding and exponential backoff retries.

        Releases the concurrency semaphore during retry backoff sleeps so upstream hiccups do not
        starve other concurrent users.

        Args:
            user_id (int): Discord user ID.
            year (int): Target calendar year.
            force (bool): Whether to regenerate and atomically overwrite an already-ready bundle.
            semaphore (asyncio.Semaphore | None): Optional concurrency semaphore override used by
                batch prewarm callers; defaults to the loop-local `max_concurrency` semaphore.
        """
        config = self._get_config()
        max_retries = max(1, config.max_retries)
        active_sem = semaphore if semaphore is not None else self._get_semaphore()
        last_error: Exception | None = None

        if not force:
            existing = await self.database.get_record(
                scope_type="user", scope_id=user_id, year=year
            )
            if (
                existing is not None
                and existing.status == "ready"
                and self._has_saved_bundle(scope_id=user_id, year=year, scope_type="user")
            ):
                meta = self.storage.load_meta(scope_type="user", scope_id=user_id, year=year)
                if meta is not None:
                    return meta

        for attempt in range(1, max_retries + 1):
            try:
                async with active_sem:
                    return await self._run_generation_attempt(
                        user_id=user_id, year=year, force=force
                    )
            except Exception as exc:
                last_error = exc
                await self.database.mark_failed(
                    scope_type="user",
                    scope_id=user_id,
                    year=year,
                    error=f"{type(exc).__name__}: {exc}",
                )
                if attempt < max_retries:
                    delay = self.retry_base_delay_seconds * (2 ** (attempt - 1))
                    logfire.warn(
                        "Recap generation attempt failed; retrying with backoff",
                        user_id=user_id,
                        year=year,
                        attempt=attempt,
                        max_retries=max_retries,
                        retry_delay_seconds=delay,
                        error_type=type(exc).__name__,
                        _exc_info=exc,
                    )
                    if delay > 0:
                        await asyncio.sleep(delay=delay)
                else:
                    logfire.error(
                        "Recap generation exhausted retries",
                        user_id=user_id,
                        year=year,
                        attempts=attempt,
                        error_type=type(exc).__name__,
                        _exc_info=exc,
                    )
        if last_error is None:
            raise RuntimeError("Recap generation failed without capturing an exception")
        raise last_error

    async def _run_generation_attempt(self, user_id: int, year: int, force: bool) -> RecapMeta:
        """Executes one end-to-end recap generation attempt while the caller holds the semaphore."""
        await self.database.mark_generating(
            scope_type="user", scope_id=user_id, year=year, force=force
        )
        stats = await collect_user_recap_stats(
            user_id=user_id,
            year=year,
            messages_db_path=self.messages_db_path,
            reply_db_path=self.reply_db_path,
        )
        written = await self._get_writer().write(stats=stats)
        user_avatar, bot_avatar = await self._fetch_avatars_best_effort(user_id=user_id)
        end_user_id = stats.username or str(user_id)
        artwork = await self._get_artwork_generator().generate_all(
            cover_prompt=written.recap_copy.cover_art_prompt,
            highlights_prompt=written.recap_copy.highlights_art_prompt,
            end_user_id=end_user_id,
            user_avatar_bytes=user_avatar,
            bot_avatar_bytes=bot_avatar,
        )
        cards, share_card = await asyncio.to_thread(
            render_user_recap_bundle,
            stats=stats,
            copy=written.recap_copy,
            cover_art=artwork.cover_art,
            highlights_art=artwork.highlights_art,
            user_avatar=user_avatar,
            bot_avatar=bot_avatar,
        )
        costs = [cost for cost in (written.cost_usd, artwork.cost_usd) if cost is not None]
        total_cost = sum(costs) if costs else None
        meta = RecapMeta(
            scope_type="user",
            scope_id=user_id,
            year=year,
            title=written.recap_copy.annual_title,
            card_count=len(cards),
            generated_at=self._now(),
            model_name=written.model_name,
            image_model_name=artwork.image_model_name,
            cost_usd=total_cost,
            total_msgs=stats.total_msgs,
            has_cover_art=artwork.cover_art is not None,
            has_highlights_art=artwork.highlights_art is not None,
            has_share_card=True,
        )
        card_paths = await asyncio.to_thread(
            self.storage.save_recap,
            scope_type="user",
            scope_id=user_id,
            year=year,
            meta=meta,
            cards=cards,
            share_card=share_card,
        )
        await self.database.mark_ready(
            scope_type="user",
            scope_id=user_id,
            year=year,
            title=meta.title,
            card_count=meta.card_count,
            cost_usd=meta.cost_usd,
        )
        await self._notify_ready_best_effort(
            user_id=user_id, year=year, card_paths=card_paths, meta=meta
        )
        return meta

    async def ensure_user_recap(
        self, user_id: int, year: int, notify_on_ready: bool = False, force: bool = False
    ) -> RecapEnsureOutcome:
        """Checks or queues a personal recap for `(user_id, year)` and returns its status.

        Args:
            user_id (int): Discord user ID.
            year (int): Target calendar year.
            notify_on_ready (bool): Whether to DM the user upon completion.
            force (bool): Whether to bypass an already-ready recap and regenerate it cleanly.
        """
        config = self._get_config()
        if not config.enabled:
            return "closed"

        existing = await self.database.get_record(scope_type="user", scope_id=user_id, year=year)
        if (
            not force
            and existing is not None
            and existing.status == "ready"
            and self._has_saved_bundle(scope_id=user_id, year=year, scope_type="user")
        ):
            return "ready"

        if not force and not self.is_generation_open(year=year):
            return "closed"

        msg_count = await count_user_messages(
            user_id=user_id, year=year, messages_db_path=self.messages_db_path
        )
        if msg_count < config.manual_min_messages:
            return "ineligible"

        record = await self.database.upsert_pending(
            scope_type="user",
            scope_id=user_id,
            year=year,
            notify_on_ready=notify_on_ready,
            force=force,
        )
        if (
            not force
            and record.status == "ready"
            and self._has_saved_bundle(scope_id=user_id, year=year, scope_type="user")
        ):
            return "ready"

        self._schedule_background(user_id=user_id, year=year, force=force)
        return "queued"

    async def maybe_prewarm_user(self, user_id: int, year: int | None = None) -> bool:
        """Schedules silent background prewarming for an eligible user during the prewarm window."""
        target_year = self.default_year() if year is None else year
        if not self.is_prewarm_open(year=target_year):
            return False

        config = self._get_config()
        existing = await self.database.get_record(
            scope_type="user", scope_id=user_id, year=target_year
        )
        if existing is not None:
            if existing.status == "ready" and self._has_saved_bundle(
                scope_id=user_id, year=target_year, scope_type="user"
            ):
                return False
            if existing.status in ("pending", "generating"):
                return False
            if existing.status == "failed" and existing.attempts >= config.max_retries:
                return False

        msg_count = await count_user_messages(
            user_id=user_id, year=target_year, messages_db_path=self.messages_db_path
        )
        if msg_count < config.min_messages:
            return False

        await self.database.upsert_pending(
            scope_type="user",
            scope_id=user_id,
            year=target_year,
            notify_on_ready=False,
            force=False,
        )
        return self._schedule_background(user_id=user_id, year=target_year, force=False)

    async def consume_ready_footer(self, user_id: int, year: int | None = None) -> str | None:
        """Atomically claims one QA ready-footer line for an unviewed ready recap, or None."""
        config = self._get_config()
        if not config.enabled or config.max_prompt_shows <= 0:
            return None
        target_year = self.default_year() if year is None else year
        if not self._has_saved_bundle(scope_id=user_id, year=target_year, scope_type="user"):
            return None
        claimed = await self.database.consume_ready_prompt(
            scope_type="user",
            scope_id=user_id,
            year=target_year,
            max_shows=config.max_prompt_shows,
        )
        if not claimed:
            return None
        return f"🎁 你的 {target_year} 年度回顧已準備好，輸入 `/recap` (`/年度回顧`) 即可查看"

    async def prewarm_all_eligible(  # noqa: PLR0913 -- operator batch entrypoint options
        self,
        year: int,
        limit: int | None = None,
        user_ids: Sequence[int] | None = None,
        concurrency: int | None = None,
        dry_run: bool = False,
        force: bool = False,
        exclude_user_ids: Sequence[int] | None = None,
    ) -> BatchPrewarmReport:
        """Batch pre-generates recaps for eligible users (or explicit `user_ids`) off-peak.

        Args:
            year (int): Target calendar year.
            limit (int | None): Optional cap on how many eligible users to process.
            user_ids (Sequence[int] | None): Optional explicit user IDs overriding DB discovery.
            concurrency (int | None): Optional concurrency override (defaults to `max_concurrency`).
            dry_run (bool): When True, reports eligible users without generating anything.
            force (bool): When True, regenerates even users whose recaps are already `ready`.
            exclude_user_ids (Sequence[int] | None): Optional user IDs (e.g. bot ID) to skip.
        """
        config = self._get_config()
        if user_ids is not None:
            candidates = list(dict.fromkeys(user_ids))
        else:
            candidates = await list_eligible_user_ids(
                year=year,
                min_messages=config.min_messages,
                messages_db_path=self.messages_db_path,
                exclude_user_ids=exclude_user_ids,
            )
        if limit is not None and limit >= 0:
            candidates = candidates[:limit]

        to_generate: list[int] = []
        skipped_ready = 0
        for uid in candidates:
            existing = await self.database.get_record(scope_type="user", scope_id=uid, year=year)
            if (
                not force
                and existing is not None
                and existing.status == "ready"
                and self._has_saved_bundle(scope_id=uid, year=year, scope_type="user")
            ):
                skipped_ready += 1
                continue
            to_generate.append(uid)

        if dry_run or not to_generate:
            return BatchPrewarmReport(
                year=year,
                eligible_count=len(candidates),
                skipped_ready=skipped_ready,
                generated=0,
                failed=0,
                dry_run=dry_run,
                user_ids=candidates,
                failed_user_ids=[],
                total_cost_usd=0.0,
            )

        batch_limit = max(1, concurrency or config.max_concurrency)
        batch_sem = asyncio.Semaphore(value=batch_limit)
        generated = 0
        failed_ids: list[int] = []
        total_cost = 0.0

        async def _worker(uid: int) -> None:
            nonlocal generated, total_cost
            await self.database.upsert_pending(
                scope_type="user", scope_id=uid, year=year, notify_on_ready=False, force=force
            )
            try:
                meta = await self.generate_user_recap(
                    user_id=uid, year=year, force=force, semaphore=batch_sem
                )
            except Exception as exc:
                # Broad on purpose: batch prewarm isolates per-user failures and continues.
                logfire.warn(
                    "Batch prewarm failed for user",
                    user_id=uid,
                    year=year,
                    error_type=type(exc).__name__,
                    _exc_info=exc,
                )
                failed_ids.append(uid)
                return
            generated += 1
            if meta.cost_usd is not None:
                total_cost += meta.cost_usd

        tasks: list[asyncio.Task[None]] = []
        for uid in to_generate:
            tasks.append(asyncio.create_task(coro=_worker(uid=uid), name=f"prewarm-{uid}-{year}"))
        await asyncio.gather(*tasks)

        return BatchPrewarmReport(
            year=year,
            eligible_count=len(candidates),
            skipped_ready=skipped_ready,
            generated=generated,
            failed=len(failed_ids),
            dry_run=False,
            user_ids=candidates,
            failed_user_ids=sorted(failed_ids),
            total_cost_usd=round(total_cost, 6),
        )

    async def _fetch_guild_context(self, guild_id: int) -> GuildFetchContext | None:
        """Fetches `GuildFetchContext` via the injected fetcher, returning None on absence/error."""
        if self.guild_context_fetcher is None:
            return None
        try:
            return await self.guild_context_fetcher(guild_id)
        except Exception as exc:
            # Broad on purpose: unavailable or failing guild context lookups degrade cleanly.
            logfire.warn(
                "Failed to fetch guild context for recap",
                guild_id=guild_id,
                error_type=type(exc).__name__,
                _exc_info=exc,
            )
            return None

    async def _fetch_talker_avatars_best_effort(
        self, guild_id: int, user_ids: Sequence[int]
    ) -> dict[int, bytes]:
        """Fetches Top 5 talker avatar bytes best-effort, degrading to `{}` on error."""
        if self.talker_avatar_fetcher is None or not user_ids:
            return {}
        try:
            return dict(await self.talker_avatar_fetcher(guild_id, user_ids))
        except Exception as exc:
            # Broad on purpose: avatar fetch failures must never block guild card rendering.
            logfire.warn(
                "Failed to fetch talker avatars for guild recap; continuing with monograms",
                guild_id=guild_id,
                user_ids=list(user_ids),
                error_type=type(exc).__name__,
                _exc_info=exc,
            )
            return {}

    async def _notify_guild_ready_best_effort(
        self, guild_id: int, year: int, card_paths: list[Path], meta: RecapMeta
    ) -> None:
        """Invokes `on_guild_ready_callback` once when `notify_on_ready=True` and not yet sent."""
        if self.on_guild_ready_callback is None:
            return
        record = await self.database.get_record(scope_type="guild", scope_id=guild_id, year=year)
        if record is None or not record.notify_on_ready or record.notified_dm_at is not None:
            return
        try:
            delivered = await self.on_guild_ready_callback(guild_id, year, card_paths, meta)
        except Exception as exc:
            # Broad on purpose: notification failures must not fail an already-completed recap.
            logfire.warn(
                "Guild recap on_guild_ready_callback failed; recap remains available via command",
                guild_id=guild_id,
                year=year,
                error_type=type(exc).__name__,
                _exc_info=exc,
            )
            return
        if delivered is not False:
            await self.database.mark_dm_notified(scope_type="guild", scope_id=guild_id, year=year)

    async def generate_guild_recap(
        self,
        guild_id: int,
        year: int,
        force: bool = False,
        semaphore: asyncio.Semaphore | None = None,
    ) -> RecapMeta:
        """Executes the full guild recap pipeline with semaphore bounding and retry backoff.

        Args:
            guild_id (int): Discord guild ID.
            year (int): Target calendar year.
            force (bool): Whether to regenerate and atomically overwrite an already-ready bundle.
            semaphore (asyncio.Semaphore | None): Optional concurrency semaphore override.
        """
        config = self._get_config()
        max_retries = max(1, config.max_retries)
        active_sem = semaphore if semaphore is not None else self._get_semaphore()
        last_error: Exception | None = None

        if not force:
            existing = await self.database.get_record(
                scope_type="guild", scope_id=guild_id, year=year
            )
            if (
                existing is not None
                and existing.status == "ready"
                and self._has_saved_bundle(scope_id=guild_id, year=year, scope_type="guild")
            ):
                meta = self.storage.load_meta(scope_type="guild", scope_id=guild_id, year=year)
                if meta is not None:
                    return meta

        for attempt in range(1, max_retries + 1):
            try:
                async with active_sem:
                    return await self._run_guild_generation_attempt(
                        guild_id=guild_id, year=year, force=force
                    )
            except Exception as exc:
                last_error = exc
                await self.database.mark_failed(
                    scope_type="guild",
                    scope_id=guild_id,
                    year=year,
                    error=f"{type(exc).__name__}: {exc}",
                )
                if attempt < max_retries:
                    delay = self.retry_base_delay_seconds * (2 ** (attempt - 1))
                    logfire.warn(
                        "Guild recap generation attempt failed; retrying with backoff",
                        guild_id=guild_id,
                        year=year,
                        attempt=attempt,
                        max_retries=max_retries,
                        retry_delay_seconds=delay,
                        error_type=type(exc).__name__,
                        _exc_info=exc,
                    )
                    if delay > 0:
                        await asyncio.sleep(delay=delay)
                else:
                    logfire.error(
                        "Guild recap generation exhausted retries",
                        guild_id=guild_id,
                        year=year,
                        attempts=attempt,
                        error_type=type(exc).__name__,
                        _exc_info=exc,
                    )
        if last_error is None:
            raise RuntimeError("Guild recap generation failed without capturing an exception")
        raise last_error

    async def _run_guild_generation_attempt(
        self, guild_id: int, year: int, force: bool
    ) -> RecapMeta:
        """Executes one end-to-end guild recap attempt while the caller holds the semaphore."""
        await self.database.mark_generating(
            scope_type="guild", scope_id=guild_id, year=year, force=force
        )
        context = await self._fetch_guild_context(guild_id=guild_id)
        if context is None:
            raise ValueError(f"Guild context unavailable for guild {guild_id}")

        stats = await collect_guild_recap_stats(
            guild_id=guild_id,
            year=year,
            context=context,
            messages_db_path=self.messages_db_path,
            reply_db_path=self.reply_db_path,
        )
        written = await self._get_writer().write_guild(stats=stats)

        talker_avatars = dict(context.talker_avatars)
        missing_talker_ids = [
            talker.user_id
            for talker in stats.top_talkers[:5]
            if talker.user_id not in talker_avatars
        ]
        if missing_talker_ids:
            fetched = await self._fetch_talker_avatars_best_effort(
                guild_id=guild_id, user_ids=missing_talker_ids
            )
            talker_avatars.update(fetched)

        artwork = await self._get_artwork_generator().generate_guild_all(
            cover_prompt=written.recap_copy.cover_art_prompt,
            highlights_prompt=written.recap_copy.highlights_art_prompt,
            guild_id=guild_id,
            guild_icon_bytes=context.guild_icon_bytes,
            bot_avatar_bytes=context.bot_avatar_bytes,
        )
        cards, share_card = await asyncio.to_thread(
            render_guild_recap_bundle,
            stats=stats,
            copy=written.recap_copy,
            cover_art=artwork.cover_art,
            highlights_art=artwork.highlights_art,
            guild_icon=context.guild_icon_bytes,
            bot_avatar=context.bot_avatar_bytes,
            talker_avatars=talker_avatars,
        )
        costs = [cost for cost in (written.cost_usd, artwork.cost_usd) if cost is not None]
        total_cost = sum(costs) if costs else None
        meta = RecapMeta(
            scope_type="guild",
            scope_id=guild_id,
            year=year,
            title=written.recap_copy.annual_title,
            card_count=len(cards),
            generated_at=self._now(),
            model_name=written.model_name,
            image_model_name=artwork.image_model_name,
            cost_usd=total_cost,
            total_msgs=stats.total_human_msgs,
            has_cover_art=artwork.cover_art is not None,
            has_highlights_art=artwork.highlights_art is not None,
            has_share_card=True,
        )
        card_paths = await asyncio.to_thread(
            self.storage.save_recap,
            scope_type="guild",
            scope_id=guild_id,
            year=year,
            meta=meta,
            cards=cards,
            share_card=share_card,
        )
        await self.database.mark_ready(
            scope_type="guild",
            scope_id=guild_id,
            year=year,
            title=meta.title,
            card_count=meta.card_count,
            cost_usd=meta.cost_usd,
        )
        await self._notify_guild_ready_best_effort(
            guild_id=guild_id, year=year, card_paths=card_paths, meta=meta
        )
        return meta

    async def ensure_guild_recap(
        self, guild_id: int, year: int, notify_on_ready: bool = False, force: bool = False
    ) -> RecapEnsureOutcome:
        """Checks or queues a guild recap for `(guild_id, year)` and returns its status.

        Args:
            guild_id (int): Discord guild ID.
            year (int): Target calendar year.
            notify_on_ready (bool): Whether to trigger `on_guild_ready_callback` on completion.
            force (bool): Whether to bypass an already-ready recap and regenerate it cleanly.
        """
        config = self._get_config()
        if not config.enabled:
            return "closed"

        existing = await self.database.get_record(scope_type="guild", scope_id=guild_id, year=year)
        if (
            not force
            and existing is not None
            and existing.status == "ready"
            and self._has_saved_bundle(scope_id=guild_id, year=year, scope_type="guild")
        ):
            return "ready"

        if not force and not self.is_generation_open(year=year):
            return "closed"

        context = await self._fetch_guild_context(guild_id=guild_id)
        msg_count = (
            await count_guild_human_messages(
                channel_ids=context.channel_ids,
                year=year,
                bot_user_ids=context.bot_user_ids,
                messages_db_path=self.messages_db_path,
            )
            if context is not None
            else 0
        )
        if context is None or msg_count < config.manual_min_messages:
            return "ineligible"

        record = await self.database.upsert_pending(
            scope_type="guild",
            scope_id=guild_id,
            year=year,
            notify_on_ready=notify_on_ready,
            force=force,
        )
        if (
            not force
            and record.status == "ready"
            and self._has_saved_bundle(scope_id=guild_id, year=year, scope_type="guild")
        ):
            return "ready"

        self._schedule_guild_background(guild_id=guild_id, year=year, force=force)
        return "queued"

    async def prewarm_eligible_guilds(  # noqa: PLR0913 -- operator batch entrypoint options
        self,
        year: int,
        limit: int | None = None,
        guild_ids: Sequence[int] | None = None,
        min_usage: int = 100,
        min_active_users: int = 3,
        concurrency: int | None = None,
        dry_run: bool = False,
        force: bool = False,
    ) -> BatchPrewarmReport:
        """Batch pre-generates guild recaps for eligible servers (or explicit `guild_ids`).

        Populates `BatchPrewarmReport.user_ids` and `failed_user_ids` with guild IDs so existing
        CLI reporting works seamlessly across both scopes.

        Args:
            year (int): Target calendar year.
            limit (int | None): Optional cap on how many eligible guilds to process.
            guild_ids (Sequence[int] | None): Optional explicit guild IDs overriding DB discovery.
            min_usage (int): Minimum yearly `feature_usage` events required in `reply.db`.
            min_active_users (int): Minimum distinct active users in `feature_usage` (filters solo servers).
            concurrency (int | None): Optional concurrency override (defaults to `max_concurrency`).
            dry_run (bool): When True, reports eligible guilds without generating anything.
            force (bool): When True, regenerates even guilds whose recaps are already `ready`.
        """
        config = self._get_config()
        if guild_ids is not None:
            candidates = list(dict.fromkeys(guild_ids))
        else:
            candidates = await list_eligible_guild_ids(
                year=year,
                min_usage=min_usage,
                min_active_users=min_active_users,
                reply_db_path=self.reply_db_path,
            )
        if limit is not None and limit >= 0:
            candidates = candidates[:limit]

        to_generate: list[int] = []
        skipped_ready = 0
        for gid in candidates:
            existing = await self.database.get_record(scope_type="guild", scope_id=gid, year=year)
            if (
                not force
                and existing is not None
                and existing.status == "ready"
                and self._has_saved_bundle(scope_id=gid, year=year, scope_type="guild")
            ):
                skipped_ready += 1
                continue
            to_generate.append(gid)

        if dry_run or not to_generate:
            return BatchPrewarmReport(
                year=year,
                eligible_count=len(candidates),
                skipped_ready=skipped_ready,
                generated=0,
                failed=0,
                dry_run=dry_run,
                user_ids=candidates,
                failed_user_ids=[],
                total_cost_usd=0.0,
            )

        batch_limit = max(1, concurrency or config.max_concurrency)
        batch_sem = asyncio.Semaphore(value=batch_limit)
        generated = 0
        failed_ids: list[int] = []
        total_cost = 0.0

        async def _worker(gid: int) -> None:
            nonlocal generated, total_cost
            await self.database.upsert_pending(
                scope_type="guild", scope_id=gid, year=year, notify_on_ready=False, force=force
            )
            try:
                meta = await self.generate_guild_recap(
                    guild_id=gid, year=year, force=force, semaphore=batch_sem
                )
            except Exception as exc:
                # Broad on purpose: batch prewarm isolates per-guild failures and continues.
                logfire.warn(
                    "Batch guild prewarm failed for guild",
                    guild_id=gid,
                    year=year,
                    error_type=type(exc).__name__,
                    _exc_info=exc,
                )
                failed_ids.append(gid)
                return
            generated += 1
            if meta.cost_usd is not None:
                total_cost += meta.cost_usd

        tasks: list[asyncio.Task[None]] = []
        for gid in to_generate:
            tasks.append(
                asyncio.create_task(coro=_worker(gid=gid), name=f"prewarm-guild-{gid}-{year}")
            )
        await asyncio.gather(*tasks)

        return BatchPrewarmReport(
            year=year,
            eligible_count=len(candidates),
            skipped_ready=skipped_ready,
            generated=generated,
            failed=len(failed_ids),
            dry_run=False,
            user_ids=candidates,
            failed_user_ids=sorted(failed_ids),
            total_cost_usd=round(total_cost, 6),
        )

    async def wait_for_all(self) -> None:
        """Awaits all currently tracked background recap generation tasks without cancelling them."""
        tasks: list[asyncio.Task[None]] = []
        for entry in self._tasks.items():
            task = entry[1]
            if not task.done():
                tasks.append(task)
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)

    async def shutdown(self) -> None:
        """Cancels and awaits all in-flight background tasks and closes any self-owned client."""
        entries = list(self._tasks.items())
        tasks: list[asyncio.Task[None]] = []
        for key, task in entries:
            self._tasks.pop(key=key)
            if not task.done():
                task.cancel()
                tasks.append(task)
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)
        if self._owned_client is not None:
            owned = self._owned_client
            self._owned_client = None
            await owned.close()
