"""Per-user tone notes (`tone.md` and `dm_tone.md`): general and 1:1 DM-only tiers.

Tone observations run in dedicated consolidation calls whose `deltas` are discarded by code so
tone evidence cannot write into fact compartments:
- `tone.md`: cross-context general tone (guild tone plus DM tone marked `sharing="global"`),
  injected into every reply so ordinary users never train the bot twice.
- `dm_tone.md`: 1:1 DM-only tone overlay (DM tone marked `sharing="source_only"`), never fed into
  `tone.md` and read only when `is_direct_message=True`.
- `update_tone_note`: incremental batch update; empty signal leaves the existing note intact.
- `rebuild_tone_note`: full-corpus rebuild; empty signal clears any stale note on disk.
- `forget_tone`: index-only deletion pass over note lines and pre-forget tone evidence, keeping
  guild-originated forgets off `dm_tone.md`.
"""

from functools import partial
from collections.abc import Callable

import logfire
from pydantic import Field, BaseModel, ConfigDict

from discordbot.typings.memory import TONE_HEADER, TONE_CATEGORIES
from discordbot.services.memory.run import ForgetOutcome, ConsolidationRun
from discordbot.services.memory.store import (
    read_tone,
    clear_tone,
    write_tone,
    cleared_since,
    read_evidence,
    rewrite_evidence,
)
from discordbot.services.memory.writer import ToneForget, ConsolidationRequest
from discordbot.services.memory.raw_entries import (
    fields_of,
    newest_stamp,
    source_guild_id,
    iter_observations,
    render_file_entries,
    observation_category,
)

# Ordered `(dm_flag,)` tiers: general cross-context `tone.md` first, 1:1 DM-only `dm_tone.md` second.
_TONE_TIERS = (False, True)


async def update_tone_note(run: ConsolidationRun, raw_entries: str) -> bool:
    """Rewrites the per-user tone notes from `raw_entries` in isolated per-tier consolidation calls.

    Discards returned `deltas` by code. Runs all needed LLM calls before writing so a second-tier
    failure or mid-flight clear never leaves half-updated tone files on disk.

    Args:
        run (ConsolidationRun): Active consolidation run context.
        raw_entries (str): Raw entries from the batch being consolidated.

    Returns:
        True when every needed call succeeded or had nothing to do; False when any call failed or
        a clear overtook it and the caller must keep the raw batch.
    """
    if run.flavor != "user":
        return True
    pending = [
        (dm, evidence)
        for dm in _TONE_TIERS
        if (evidence := tone_evidence_from_raw(raw_text=raw_entries, dm=dm))
    ]
    if not pending:
        # Incremental batches with no tone signal leave existing notes intact.
        return True
    results: list[tuple[bool, str]] = []
    for dm, tone_evidence in pending:
        result = await run.writer.consolidate(
            flavor=run.flavor,
            request=_tone_request(
                existing_tone=read_tone(scope=run.scope, dm=dm),
                tone_evidence=tone_evidence,
                today=run.today,
                dm=dm,
            ),
        )
        if result is None:
            logfire.warn(
                "Memory tone update call failed; keeping raw batch", scope=run.scope, dm=dm
            )
            return False
        results.append((dm, result.tone_markdown))
    if cleared_since(scope=run.scope, started_at=run.started_at):
        return False
    for dm, tone_markdown in results:
        _write_tone_result(scope=run.scope, tone_markdown=tone_markdown, dm=dm)
    return True


async def rebuild_tone_note(run: ConsolidationRun, evidence: str) -> bool:
    """Rebuilds both per-user tone notes from the full evidence corpus, clearing empty tiers.

    Runs all needed LLM calls before touching disk so a failure or clear leaves both existing
    notes intact.

    Args:
        run (ConsolidationRun): Active rebuild run context.
        evidence (str): Full evidence corpus (`detail.md` tail plus `raw.md`).

    Returns:
        True when the rebuild succeeded or had no tone evidence; False when a call failed or
        a clear overtook it.
    """
    if run.flavor != "user":
        return True
    outcomes: list[tuple[bool, str]] = []
    for dm in _TONE_TIERS:
        tone_evidence = tone_evidence_from_raw(raw_text=evidence, dm=dm)
        if not tone_evidence:
            outcomes.append((dm, ""))
            continue
        result = await run.writer.consolidate(
            flavor=run.flavor,
            # Omit existing_tone so the rebuild derives the note strictly from surviving evidence.
            request=_tone_request(
                existing_tone="", tone_evidence=tone_evidence, today=run.today, dm=dm
            ),
        )
        if result is None:
            logfire.warn(
                "Memory tone rebuild call failed; tone notes left untouched",
                scope=run.scope,
                dm=dm,
            )
            return False
        outcomes.append((dm, result.tone_markdown))
    if cleared_since(scope=run.scope, started_at=run.started_at):
        return False
    for dm, tone_markdown in outcomes:
        if not tone_markdown:
            clear_tone(scope=run.scope, dm=dm)
        else:
            _write_tone_result(scope=run.scope, tone_markdown=tone_markdown, dm=dm)
    return True


class _ToneForgetPlan(BaseModel):
    """Planned forget deletions for one tone tier, applied atomically after all LLM calls succeed."""

    model_config = ConfigDict(frozen=True)

    dm: bool = Field(
        ..., description="Whether this plan targets `dm_tone.md` instead of `tone.md`."
    )
    note_lines: tuple[str, ...] = Field(..., description="Offered note lines for this tier.")
    evidence: tuple[tuple[str, str, str], ...] = Field(
        ..., description="Offered pre-cutoff tone observations as `(timestamp, block, line)`."
    )
    result: ToneForget = Field(..., description="Model-selected line and evidence drop indices.")


def _tone_note_lines(scope: str, dm: bool, evidence_only: bool) -> tuple[str, ...]:
    """Returns the non-empty tone note lines offered to a forget pass for one tier."""
    if evidence_only:
        return ()
    note = read_tone(scope=scope, dm=dm)
    # Preserve text on the same line after TONE_HEADER so it is offered to the forget pass.
    body = note.removeprefix(TONE_HEADER).lstrip(" ：:") if note.startswith(TONE_HEADER) else ""
    return tuple(line for line in body.splitlines() if line.strip())


def _apply_tone_forget_plans(
    scope: str, plans: list[_ToneForgetPlan]
) -> tuple[int, set[tuple[str, str]]]:
    """Applies tone-note deletions synchronously and returns `(dropped_lines, doomed_evidence)`."""
    dropped_lines = 0
    doomed: set[tuple[str, str]] = set()
    for plan in plans:
        kept = [
            line
            for number, line in enumerate(plan.note_lines, start=1)
            if number not in plan.result.drop_lines
        ]
        tier_dropped = len(plan.note_lines) - len(kept)
        dropped_lines += tier_dropped
        if tier_dropped:
            if kept:
                write_tone(scope=scope, content="\n".join([TONE_HEADER, *kept]), dm=plan.dm)
            else:
                clear_tone(scope=scope, dm=plan.dm)
        doomed.update(
            (timestamp, block)
            for number, (timestamp, block, _) in enumerate(plan.evidence, start=1)
            if number in plan.result.drop_evidence
        )
    return dropped_lines, doomed


async def _plan_tone_forgets(
    run: ConsolidationRun, forgets: str, corpus: str, evidence_only: bool
) -> list[_ToneForgetPlan] | None:
    """Runs forget LLM calls for every reachable tier, returning None if any call fails."""
    plans: list[_ToneForgetPlan] = []
    for dm in _TONE_TIERS:
        tier_forgets = _forgets_for_tier(forgets=forgets, dm=dm)
        if not tier_forgets:
            continue
        cutoff = newest_stamp(text=tier_forgets)
        note_lines = _tone_note_lines(scope=run.scope, dm=dm, evidence_only=evidence_only)
        evidence = tuple(
            observation
            for observation in _tone_observations(text=corpus, dm=dm)
            if observation[0] < cutoff
        )
        if not note_lines and not evidence:
            continue
        result = await run.writer.forget_tone(
            forgets=tier_forgets,
            note_lines=note_lines,
            evidence=tuple(line for _, _, line in evidence),
        )
        if result is None:
            logfire.warn(
                "Memory tone forget call failed; keeping raw batch", scope=run.scope, dm=dm
            )
            return None
        plans.append(
            _ToneForgetPlan(dm=dm, note_lines=note_lines, evidence=evidence, result=result)
        )
    return plans


async def forget_tone(
    run: ConsolidationRun,
    forgets: str,
    evidence_only: bool = False,
    pending_edits: list[Callable[[str], str]] | None = None,
) -> ForgetOutcome:
    """Removes lines and evidence named by `forgets` from each reachable per-user tone tier.

    Guild-originated forgets reach `tone.md` only; DM and unsourced forgets reach both `tone.md`
    and `dm_tone.md`. Runs all needed LLM calls before mutating disk, checks `cleared_since` once
    before writing, and unions released evidence across tiers into a single rewrite pass.

    Args:
        run (ConsolidationRun): Active consolidation or rebuild run context.
        forgets (str): Raw forget-request entries for this segment.
        evidence_only (bool): Whether to skip the note itself when a rebuild is about to
            rewrite it from the surviving evidence.
        pending_edits (list[Callable[[str], str]] | None): Optional collector deferring
            `rewrite_evidence` disk writes until the caller's commit point.

    Returns:
        `ForgetOutcome` reporting whether every reachable tier completed and how many tone lines
        and tone evidence entries were actually removed.
    """
    if run.flavor != "user" or not forgets:
        return ForgetOutcome()
    corpus = read_evidence(scope=run.scope)
    for pending_edit in pending_edits or ():
        corpus = pending_edit(corpus)
    plans = await _plan_tone_forgets(
        run=run, forgets=forgets, corpus=corpus, evidence_only=evidence_only
    )
    if plans is None:
        return ForgetOutcome(completed=False)
    if not plans:
        return ForgetOutcome()
    if cleared_since(scope=run.scope, started_at=run.started_at):
        return ForgetOutcome(completed=False)
    dropped_lines, doomed = _apply_tone_forget_plans(scope=run.scope, plans=plans)
    if doomed:
        edit = partial(_drop_observations, doomed=doomed)
        if pending_edits is not None:
            pending_edits.append(edit)
        else:
            await rewrite_evidence(scope=run.scope, edit=edit, started_at=run.started_at)
    return ForgetOutcome(completed=True, deleted=dropped_lines + len(doomed))


def tone_evidence_from_raw(raw_text: str, dm: bool = False) -> str:
    """Returns `raw_text`'s tone-bearing observations for one tier as `[evidence_kind] summary` bullets.

    Preserves oldest-first order and prefixes `evidence_kind` so consolidation can distinguish
    stated preferences from inferred behavior across batches.

    Args:
        raw_text (str): Raw or evidence text to extract tone observations from.
        dm (bool): When True, selects only DM-private (`source: dm` + `sharing: source_only`) tone
            observations; when False, selects all remaining cross-context tone observations.
    """
    return "\n".join(f"* {line}" for _, _, line in _tone_observations(text=raw_text, dm=dm))


def _is_dm_only_tone(fields: dict[str, str]) -> bool:
    """Returns whether an observation belongs exclusively to the 1:1 DM tone overlay."""
    return fields.get("source") == "dm" and fields.get("sharing") == "source_only"


def _forgets_for_tier(forgets: str, dm: bool) -> str:
    """Returns the subset of `forgets` permitted to act on the requested tone tier."""
    if not dm:
        return forgets
    # Mirror `deltas.py::_forget_targets`: DM and unsourced forgets reach DM; guild forgets never do.
    dm_pairs = [
        (timestamp, block)
        for timestamp, block in iter_observations(text=forgets)
        if source_guild_id(source=fields_of(block=block).get("source", "")) is None
    ]
    return render_file_entries(pairs=dm_pairs) if dm_pairs else ""


def _tone_observations(text: str, dm: bool = False) -> list[tuple[str, str, str]]:
    """Returns tone-bearing observations for one tier as `(timestamp, block, "[kind] summary")`."""
    observations: list[tuple[str, str, str]] = []
    for timestamp, block in iter_observations(text=text):
        if observation_category(block=block) not in TONE_CATEGORIES:
            continue
        fields = fields_of(block=block)
        if _is_dm_only_tone(fields=fields) != dm:
            continue
        summary = fields.get("summary_zh", "")
        if summary:
            line = f"[{fields.get('evidence_kind', 'unknown')}] {summary}"
            observations.append((timestamp, block, line))
    return observations


def _drop_observations(text: str, doomed: set[tuple[str, str]]) -> str:
    """Removes `doomed` `(timestamp, block)` pairs from `text`, or returns `text` unchanged."""
    pairs = iter_observations(text=text)
    kept = [pair for pair in pairs if pair not in doomed]
    if len(kept) == len(pairs):
        return text
    return render_file_entries(pairs=kept)


def _tone_request(
    existing_tone: str, tone_evidence: str, today: str, dm: bool = False
) -> ConsolidationRequest:
    """Builds the tone-only `ConsolidationRequest` shared by incremental updates and rebuilds."""
    compartment_note = (
        "the user's 1:1 DM-only persona-independent tone overlay, read ONLY in direct messages "
        "with this user (never in servers or group DMs)"
        if dm
        else "the user's cross-server persona-independent tone note, read in every public server "
        "and DM (community-safe delivery preferences only; never intimate roleplay or DM-only pet "
        "names)"
    )
    return ConsolidationRequest(
        compartment_note=compartment_note,
        allowed_sections=(),
        raw_entries="",
        existing_tone=existing_tone,
        tone_evidence=tone_evidence,
        today=today,
        compact=False,
        emit_tone=True,
    )


def _write_tone_result(scope: str, tone_markdown: str, dm: bool = False) -> None:
    """Writes `tone_markdown` to disk only when it starts with `TONE_HEADER`."""
    if tone_markdown.startswith(TONE_HEADER):
        write_tone(scope=scope, content=tone_markdown, dm=dm)
