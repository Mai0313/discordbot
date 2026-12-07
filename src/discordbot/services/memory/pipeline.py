"""Per-turn memory review pipeline and full-scope clear protocol.

Drives both user and server scopes through the same orchestration: `subject` names the review
target and `flavor_of(scope)` selects the writer's prompts.

Every disk write sits immediately after a `cleared_since` check with no `await` in between so
`clear_scope_memory` can abort in-flight updates without waiting on `scope_lock`.
"""

import asyncio
from datetime import datetime
from collections.abc import Callable

import logfire
from pydantic import Field, BaseModel, ConfigDict
from openai.types.responses.response_input_param import EasyInputMessageParam

from discordbot.typings.memory import MemoryWriteSummary, MemoryForgetOutcome
from discordbot.utils.timezone import database_now

# Imported as a module so a test that swaps one database call on it reaches the calls here.
from discordbot.services.memory import database as memory_db
from discordbot.utils.asyncio_locks import LoopLocalRegistry, spawn_tracked
from discordbot.services.memory.facts import render_owner_identity
from discordbot.services.memory.store import (
    flavor_of,
    read_owner,
    scope_lock,
    iter_scopes,
    trim_detail,
    mark_cleared,
    cleared_since,
    append_raw_entry,
    delete_memory_files,
)
from discordbot.services.memory.writer import (
    MemoryWriterAI,
    MemoryObservation,
    parse_turn_payload,
    render_turn_payload,
    parse_subject_source,
    transcript_from_messages,
)
from discordbot.services.memory.inflight import (
    MemoryTurn,
    MemoryWriteReport,
    stage_turn,
    report_writes,
    safe_db_write,
    staging_locks,
    memory_semaphore,
    drop_pending_updates,
    enqueue_memory_update,
)
from discordbot.services.memory.git_history import memory_git
from discordbot.services.memory.raw_entries import (
    render_forget_requests,
    render_memory_observations,
)
from discordbot.services.memory.consolidation import (
    ConsolidationOutcome,
    needs_consolidation,
    consolidate_if_needed,
    consolidate_after_turn,
)

# Loop-local latch so multiple cogs (and gateway reconnects) share one restart resume per loop.
_restart_resumed: LoopLocalRegistry[str, bool] = LoopLocalRegistry()


async def _clear_scope_critical(scope: str) -> tuple[bool, bool]:
    """Completes the non-interruptible durable portion of one memory clear."""
    async with staging_locks.hold(key=scope):
        removed_job = await memory_db.clear_job(
            scope=scope, flavor=flavor_of(scope=scope), token=memory_db.new_token()
        )
        try:
            removed_files = delete_memory_files(scope=scope)
        finally:
            # Stamp even on cancellation so the next lifetime starts after tombstone and erasure.
            mark_cleared(scope=scope)
    return removed_files, removed_job


async def _await_clear_critical(
    task: asyncio.Task[tuple[bool, bool]],
) -> tuple[tuple[bool, bool], bool]:
    """Drains the clear task and reports whether its caller requested cancellation."""
    caller_cancelled = False
    while not task.done():
        try:
            await asyncio.shield(task)
        except asyncio.CancelledError:
            caller_cancelled = True
    return task.result(), caller_cancelled


async def clear_scope_memory(scope: str) -> bool:
    """Erases all pipeline state for `scope` across all four tiers.

    Neutralizes:
    - On-disk files under the scope directory.
    - Deferred in-process replay turns held in `inflight`.
    - The persisted `reply.db` row, replaced with a transcript-free `cleared` tombstone.
    - In-flight updates, aborted via opening and closing `mark_cleared` stamps.

    Does not acquire `scope_lock`; serializes only against `staging_locks`. Only turns captured
    after this coroutine returns belong to the new memory lifetime. On failure, the clear stamp
    and dropped replay are not rolled back.

    Args:
        scope (str): Memory scope key to erase.

    Returns:
        True when either files or a non-cleared DB row were removed.

    Raises:
        Exception: From the `memory_job` tombstone write (runs before file deletion, leaving
            files intact on failure, including when a newer DB token blocks the tombstone).
        OSError: From partial file deletion; retry is idempotent.
        asyncio.CancelledError: Re-raised after the shielded durable clear finishes and logs.
    """
    # Stamp first so in-flight updates abort before their next write without taking scope_lock.
    mark_cleared(scope=scope)
    # Drop deferred turns immediately and settle their replies rather than waiting for replay.
    drop_pending_updates(scope=scope)
    critical_task = asyncio.create_task(_clear_scope_critical(scope=scope))
    (removed_files, removed_job), caller_cancelled = await _await_clear_critical(
        task=critical_task
    )
    # Record both git commit and audit log before re-raising cancellation; neither awaits.
    memory_git.enqueue(scope=scope, reason="clear")
    # Log caller_cancelled too: nextcord ignores CancelledError so cancelled clears stay silent.
    logfire.info(
        "Cleared personal memory on request",
        scope=scope,
        removed_files=removed_files,
        removed_job=removed_job,
        caller_cancelled=caller_cancelled,
    )
    if caller_cancelled:
        raise asyncio.CancelledError
    return removed_files or removed_job


def schedule_memory_update(  # noqa: PLR0913 -- flavor (scope/subject/identity) plus the turn payload
    scope: str,
    subject: str,
    message_list: list[EasyInputMessageParam],
    full_reply: str,
    writer: MemoryWriterAI,
    identity: str,
    remember_notes: tuple[str, ...],
    forget_notes: tuple[str, ...] = (),
    report: MemoryWriteReport | None = None,
) -> None:
    """Starts a background memory update without delaying the reply path.

    No-ops when both `remember_notes` and `forget_notes` are empty; renders the transcript
    eagerly into a plain string.

    Args:
        scope (str): Memory scope key.
        subject (str): Phase-1 directive naming the review target.
        message_list (list[EasyInputMessageParam]): Input messages for the turn.
        full_reply (str): Assistant reply text for the turn.
        writer (MemoryWriterAI): Memory writing service running the review and consolidation.
        identity (str): Single-line owner identity stamped onto written facts.
        remember_notes (tuple[str, ...]): Inline `<write-memory>` or `<write-server-memory>`
            notes from the reply.
        forget_notes (tuple[str, ...]): Inline `<forget-memory>` notes from the reply.
        report (MemoryWriteReport | None): In-memory callback awaited once the turn's writes
            land; not persisted across restarts.
    """
    if not remember_notes and not forget_notes:
        return
    transcript = transcript_from_messages(message_list=message_list, full_reply=full_reply)
    enqueue_memory_update(
        turn=MemoryTurn(
            scope=scope,
            subject=subject,
            transcript=render_turn_payload(
                transcript=transcript, rounds=((remember_notes, forget_notes),)
            ),
            writer=writer,
            identity=identity,
            token=memory_db.new_token(),
            report=report,
        ),
        run=_run_memory_update,
    )


def _resume_memory_update(  # noqa: PLR0913 -- mirrors a persisted row's columns
    scope: str,
    subject: str,
    transcript: str,
    writer: MemoryWriterAI,
    identity: str,
    token: int,
    status: memory_db.MemoryJobStatus,
) -> None:
    """Re-enqueues a persisted phase-1 turn on restart, reusing its stored token."""
    enqueue_memory_update(
        turn=MemoryTurn(
            scope=scope,
            subject=subject,
            transcript=transcript,
            writer=writer,
            identity=identity,
            token=token,
            retry=status == "failed",
        ),
        run=_run_memory_update,
    )


class _StageResult(BaseModel):
    """Outcome of phase-1 note review and staging handed to consolidation and reporting."""

    model_config = ConfigDict(frozen=True)

    consolidate: bool = Field(
        default=False, description="Whether consolidation should run after staging."
    )
    observations: tuple[MemoryObservation, ...] = Field(
        default=(), description="Reviewed observations appended to `raw.md` in this turn."
    )
    forget_notes: tuple[str, ...] = Field(
        default=(), description="Forget notes appended to `raw.md` in this turn."
    )


def _write_summary(
    observations: tuple[MemoryObservation, ...],
    forgotten: tuple[str, ...] = (),
    forget_outcome: MemoryForgetOutcome = "none",
) -> MemoryWriteSummary:
    """Builds the `MemoryWriteSummary` from staged observations and post-consolidation forgets."""
    return MemoryWriteSummary(
        remembered=tuple(
            observation.summary_zh
            for observation in observations
            if observation.sharing != "source_only"
        ),
        private=sum(1 for observation in observations if observation.sharing == "source_only"),
        forgotten=forgotten,
        forget_outcome=forget_outcome,
    )


def _forget_summary(
    observations: tuple[MemoryObservation, ...],
    forget_notes: tuple[str, ...],
    outcome: ConsolidationOutcome,
) -> MemoryWriteSummary:
    """Builds the post-consolidation write summary for a turn carrying forget notes."""
    if outcome.deleted > 0:
        return _write_summary(
            observations=observations, forgotten=forget_notes, forget_outcome="deleted"
        )
    forget_outcome: MemoryForgetOutcome = "not_found" if outcome.forgets_completed else "failed"
    return _write_summary(observations=observations, forget_outcome=forget_outcome)


async def _run_memory_update(turn: MemoryTurn) -> None:
    """Stages `turn`, reviews its notes, consolidates if needed, and settles its report once."""
    settled = False
    fallback_summary = MemoryWriteSummary()

    async def settle(summary: MemoryWriteSummary) -> None:
        """Answers the caller's report once, whichever way this turn ends."""
        nonlocal settled
        if settled or turn.report is None:
            return
        settled = True
        await report_writes(report=turn.report, summary=summary, scope=turn.scope)

    try:
        if cleared_since(scope=turn.scope, started_at=turn.captured_at):
            # Drop pre-clear turns before staging so restart recovery never resurrects erased data.
            return
        await safe_db_write(
            coro=stage_turn(
                scope=turn.scope,
                subject=turn.subject,
                transcript=turn.transcript,
                identity=turn.identity,
                token=turn.token,
                captured_at=turn.captured_at,
            ),
            scope=turn.scope,
        )
        if cleared_since(scope=turn.scope, started_at=turn.captured_at):
            # Clear landed during staging; drop the in-memory turn (tombstone owns DB ordering).
            return
        async with scope_lock(scope=turn.scope), memory_semaphore():
            staged = await _review_and_stage(turn=turn)
            if not staged.forget_notes:
                # Remember-only turns settle immediately after review without waiting on
                # threshold-gated consolidation.
                if staged.observations:
                    await settle(_write_summary(observations=staged.observations))
                if not staged.consolidate:
                    return
                await consolidate_after_turn(
                    scope=turn.scope,
                    forced=False,
                    started_at=turn.captured_at,
                    writer=turn.writer,
                    identity=turn.identity,
                )
                return
            # Preserve staged observations and report failed forget if consolidation raises.
            fallback_summary = _write_summary(
                observations=staged.observations, forget_outcome="failed"
            )
            outcome = await consolidate_after_turn(
                scope=turn.scope,
                forced=True,
                started_at=turn.captured_at,
                writer=turn.writer,
                identity=turn.identity,
            )
            if cleared_since(scope=turn.scope, started_at=turn.captured_at):
                fallback_summary = MemoryWriteSummary()
                return
            await settle(
                _forget_summary(
                    observations=staged.observations,
                    forget_notes=staged.forget_notes,
                    outcome=outcome,
                )
            )
    finally:
        # Settle any exit path that did not report (clear, error, or failed review) so replies
        # do not stay stuck on `正在整理記憶⋯`.
        await settle(
            MemoryWriteSummary()
            if cleared_since(scope=turn.scope, started_at=turn.captured_at)
            else fallback_summary
        )


async def _review_and_stage(turn: MemoryTurn) -> _StageResult:
    """Reviews `turn`'s notes and stages survivors, returning consolidation and report inputs.

    Caller must hold `scope_lock(turn.scope)` and a semaphore permit.
    """
    scope = turn.scope
    transcript, rounds = parse_turn_payload(payload=turn.transcript)
    # Server flavor or legacy subjects without a source line parse to None.
    source = parse_subject_source(subject=turn.subject)
    forget_notes: tuple[str, ...] = ()
    remember_notes: tuple[str, ...] = ()
    kept: list[MemoryObservation] = []
    reviewed = True
    # Process oldest round first so older remembers land in raw.md ahead of newer forgets.
    for remember, forget in rounds:
        # File forgets before the LLM review so a failed review never delays deletion.
        # On a retry, skip already-filed forgets until this attempt re-stages new observations.
        filing = () if turn.retry and not kept else forget
        forget_text = render_forget_requests(notes=filing, source=source)
        if forget_text and not cleared_since(scope=scope, started_at=turn.captured_at):
            append_raw_entry(scope=scope, entry_text=forget_text)
            await trim_detail(scope=scope, started_at=turn.captured_at)
        forget_notes += filing
        remember_notes += remember
        if not remember or not reviewed:
            # Skip remaining reviews after a failure, but keep filing forgets.
            continue
        draft = await turn.writer.evaluate(
            flavor=flavor_of(scope=scope),
            subject=turn.subject,
            transcript=transcript,
            notes=remember,
        )
        if cleared_since(scope=scope, started_at=turn.captured_at):
            # Cleared mid-review; drop results and best-effort mark_done (tombstone owns ordering).
            await safe_db_write(
                coro=memory_db.mark_done(scope=scope, token=turn.token), scope=scope
            )
            return _StageResult()
        if draft is None:
            reviewed = False
            continue
        if draft.observations:
            # Stage even duplicate keys so restatements refresh last_confirmed and avoid aging out.
            append_raw_entry(
                scope=scope,
                entry_text=render_memory_observations(
                    observations=draft.observations, source=source
                ),
            )
            await trim_detail(scope=scope, started_at=turn.captured_at)
            kept.extend(draft.observations)
    if not reviewed and turn.retry:
        # Close the row on second failure so restarts do not loop on a permanent refusal.
        logfire.warn(
            "Memory note review failed again on its restart retry; notes dropped",
            scope=scope,
            flavor=flavor_of(scope=scope),
        )
        await safe_db_write(coro=memory_db.mark_done(scope=scope, token=turn.token), scope=scope)
        return _StageResult(
            consolidate=bool(forget_notes), observations=tuple(kept), forget_notes=forget_notes
        )
    if not reviewed:
        # Park payload intact so the next restart retries once.
        logfire.warn(
            "Memory note review returned no draft; job parked for restart retry",
            scope=scope,
            flavor=flavor_of(scope=scope),
        )
        await safe_db_write(
            coro=memory_db.mark_failed(scope=scope, token=turn.token, error="evaluate failed"),
            scope=scope,
        )
        # Still force consolidation for filed forgets even though the review failed.
        return _StageResult(
            consolidate=bool(forget_notes), observations=tuple(kept), forget_notes=forget_notes
        )
    if not kept and not forget_notes:
        logfire.debug("Memory notes survived nothing", scope=scope, notes=len(remember_notes))
        await safe_db_write(coro=memory_db.mark_done(scope=scope, token=turn.token), scope=scope)
        return _StageResult()
    # Mark done before consolidation so a consolidation crash never re-runs phase-1 review.
    await safe_db_write(coro=memory_db.mark_done(scope=scope, token=turn.token), scope=scope)
    return _StageResult(consolidate=True, observations=tuple(kept), forget_notes=forget_notes)


async def _safe_list_resumable(updated_before: datetime) -> list[memory_db.MemoryJob]:
    """Returns persisted `pending` and `failed` jobs for the restart sweep, or `[]` on DB error."""
    try:
        return await memory_db.list_resumable(updated_before=updated_before)
    except Exception as exc:
        logfire.warn("memory_job resume read failed", error_type=type(exc).__name__, _exc_info=exc)
        return []


def _discover_pending_consolidations() -> list[tuple[str, str]]:
    """Scans the store off the event loop for over-threshold scopes and their owner identities."""
    pending: list[tuple[str, str]] = []
    for scope in iter_scopes():
        if not needs_consolidation(scope=scope):
            continue
        pending.append((scope, render_owner_identity(owner=read_owner(scope=scope))))
    return pending


async def resume_after_restart(
    writer: MemoryWriterAI | Callable[[], MemoryWriterAI],
    tasks: set[asyncio.Task[None]],
    updated_before: datetime | None = None,
) -> None:
    """Re-enqueues persisted review jobs and sweeps over-threshold scopes once per event loop.

    Idempotent across reconnects and across multiple cogs invoking it on startup. Offloads the
    startup filesystem scan (`iter_scopes`, `needs_consolidation`, `read_owner`) to a worker
    thread, and resolves `writer` lazily only when there is work to dispatch so a keyless boot
    with nothing pending never constructs an OpenAI client.

    Args:
        writer (MemoryWriterAI | Callable[[], MemoryWriterAI]): Memory writing service or
            zero-argument factory returning it.
        tasks (set[asyncio.Task[None]]): Caller-owned set holding spawned consolidation tasks.
        updated_before (datetime | None): Process-start timestamp excluding turns staged by this
            process; defaults to `database_now()`.
    """
    latch_key = "resumed"
    if _restart_resumed.get(key=latch_key):
        return
    _restart_resumed.set(key=latch_key, value=True)
    cutoff = updated_before if updated_before is not None else database_now()
    resolved_writer: MemoryWriterAI | None = None

    def get_writer() -> MemoryWriterAI:
        nonlocal resolved_writer
        if resolved_writer is None:
            resolved_writer = writer if isinstance(writer, MemoryWriterAI) else writer()
        return resolved_writer

    jobs = await _safe_list_resumable(updated_before=cutoff)
    for job in jobs:
        if job.transcript is None:
            continue
        _resume_memory_update(
            scope=job.scope,
            subject=job.subject,
            transcript=job.transcript,
            writer=get_writer(),
            identity=job.identity,
            token=job.token,
            status=job.status,
        )
    if jobs:
        logfire.info("resumed persisted memory jobs", count=len(jobs))
    pending_scopes = await asyncio.to_thread(_discover_pending_consolidations)
    for scope, identity in pending_scopes:
        spawn_tracked(
            coro=consolidate_if_needed(scope=scope, writer=get_writer(), identity=identity),
            tasks=tasks,
            name=f"memory-consolidation-{scope}",
        )
    if pending_scopes:
        logfire.info("scheduled memory consolidation sweep", count=len(pending_scopes))
