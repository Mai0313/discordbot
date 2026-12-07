"""Per-user tone note (`tone.md`): the single unpartitioned memory tier.

Tone observations run in dedicated consolidation calls whose `deltas` are discarded by code so
unpartitioned input cannot write into compartments:
- `update_tone_note`: incremental batch update; empty signal leaves the existing note intact.
- `rebuild_tone_note`: full-corpus rebuild; empty signal clears any stale note on disk.
- `forget_tone`: index-only deletion pass over note lines and pre-forget tone evidence.
"""

from functools import partial
from collections.abc import Callable

import logfire

from discordbot.typings.memory import TONE_HEADER
from discordbot.services.memory.run import ForgetOutcome, ConsolidationRun
from discordbot.services.memory.store import (
    read_tone,
    clear_tone,
    write_tone,
    cleared_since,
    read_evidence,
    rewrite_evidence,
)
from discordbot.services.memory.writer import ConsolidationRequest
from discordbot.services.memory.raw_entries import (
    fields_of,
    newest_stamp,
    iter_observations,
    render_file_entries,
    observation_category,
)

# Observation categories carrying tone preferences for tone.md.
_TONE_CATEGORIES = frozenset({"interaction_style", "stable_preference"})


async def update_tone_note(run: ConsolidationRun, raw_entries: str) -> bool:
    """Rewrites the per-user tone note from the whole batch in its own consolidation call.

    Discards returned `deltas` by code. Leaves the existing note intact on empty or headerless
    output.

    Args:
        run (ConsolidationRun): Active consolidation run context.
        raw_entries (str): Raw entries from the batch being consolidated.

    Returns:
        True when the call succeeded or had nothing to do; False when the call failed or a
        clear overtook it and the caller must keep the raw batch.
    """
    if run.flavor != "user":
        return True
    tone_evidence = tone_evidence_from_raw(raw_text=raw_entries)
    if not tone_evidence:
        # Incremental batches with no tone signal leave the existing note intact.
        return True
    result = await run.writer.consolidate(
        flavor=run.flavor,
        request=_tone_request(
            existing_tone=read_tone(scope=run.scope), tone_evidence=tone_evidence, today=run.today
        ),
    )
    if result is None:
        logfire.warn("Memory tone update call failed; keeping raw batch", scope=run.scope)
        return False
    if cleared_since(scope=run.scope, started_at=run.started_at):
        return False
    _write_tone_result(scope=run.scope, tone_markdown=result.tone_markdown)
    return True


async def rebuild_tone_note(run: ConsolidationRun, evidence: str) -> bool:
    """Rebuilds the per-user tone note from the full evidence corpus, clearing it when empty.

    Clears any stale note on disk when the full corpus carries no tone signal.

    Args:
        run (ConsolidationRun): Active rebuild run context.
        evidence (str): Full evidence corpus (`detail.md` tail plus `raw.md`).

    Returns:
        True when the rebuild succeeded or had no tone evidence; False when the call failed or
        a clear overtook it.
    """
    if run.flavor != "user":
        return True
    tone_evidence = tone_evidence_from_raw(raw_text=evidence)
    result = (
        None
        if not tone_evidence
        else await run.writer.consolidate(
            flavor=run.flavor,
            # Omit existing_tone so the rebuild derives the note strictly from surviving evidence.
            request=_tone_request(existing_tone="", tone_evidence=tone_evidence, today=run.today),
        )
    )
    if tone_evidence and result is None:
        logfire.warn("Memory tone rebuild call failed; tone note left untouched", scope=run.scope)
        return False
    if cleared_since(scope=run.scope, started_at=run.started_at):
        return False
    if result is None or not result.tone_markdown:
        clear_tone(scope=run.scope)
        return True
    _write_tone_result(scope=run.scope, tone_markdown=result.tone_markdown)
    return True


async def forget_tone(
    run: ConsolidationRun,
    forgets: str,
    evidence_only: bool = False,
    pending_edits: list[Callable[[str], str]] | None = None,
) -> ForgetOutcome:
    """Removes lines and evidence named by `forgets` from the per-user tone tier.

    Offers only evidence stamped before the newest forget request; the model replies with line
    and entry indices only. When `pending_edits` is supplied, evidence-file rewrites are appended
    to it instead of written to disk immediately, and prior entries in `pending_edits` are applied
    in memory when scanning surviving tone evidence.

    Args:
        run (ConsolidationRun): Active consolidation or rebuild run context.
        forgets (str): Raw forget-request entries for this segment.
        evidence_only (bool): Whether to skip the note itself when a rebuild is about to
            rewrite it from the surviving evidence.
        pending_edits (list[Callable[[str], str]] | None): Optional collector deferring
            `rewrite_evidence` disk writes until the caller's commit point.

    Returns:
        `ForgetOutcome` reporting whether the pass completed and how many tone lines and tone
        evidence entries were actually removed.
    """
    if run.flavor != "user" or not forgets:
        return ForgetOutcome()
    cutoff = newest_stamp(text=forgets)
    note = "" if evidence_only else read_tone(scope=run.scope)
    # Preserve text on the same line after TONE_HEADER so it is offered to the forget pass.
    body = note.removeprefix(TONE_HEADER).lstrip(" ：:") if note.startswith(TONE_HEADER) else ""
    note_lines = tuple(line for line in body.splitlines() if line.strip())
    corpus = read_evidence(scope=run.scope)
    for pending_edit in pending_edits or ():
        corpus = pending_edit(corpus)
    evidence = [
        observation for observation in _tone_observations(text=corpus) if observation[0] < cutoff
    ]
    if not note_lines and not evidence:
        return ForgetOutcome()
    result = await run.writer.forget_tone(
        forgets=forgets, note_lines=note_lines, evidence=tuple(line for _, _, line in evidence)
    )
    if result is None:
        logfire.warn("Memory tone forget call failed; keeping raw batch", scope=run.scope)
        return ForgetOutcome(completed=False)
    if cleared_since(scope=run.scope, started_at=run.started_at):
        return ForgetOutcome(completed=False)
    kept = [
        line for number, line in enumerate(note_lines, start=1) if number not in result.drop_lines
    ]
    dropped_lines = len(note_lines) - len(kept)
    if dropped_lines:
        if kept:
            write_tone(scope=run.scope, content="\n".join([TONE_HEADER, *kept]))
        else:
            clear_tone(scope=run.scope)
    doomed = {
        (timestamp, block)
        for number, (timestamp, block, _) in enumerate(evidence, start=1)
        if number in result.drop_evidence
    }
    if doomed:
        edit = partial(_drop_observations, doomed=doomed)
        if pending_edits is not None:
            pending_edits.append(edit)
        else:
            await rewrite_evidence(scope=run.scope, edit=edit, started_at=run.started_at)
    return ForgetOutcome(completed=True, deleted=dropped_lines + len(doomed))


def tone_evidence_from_raw(raw_text: str) -> str:
    """Returns `raw_text`'s tone-bearing observations as `[evidence_kind] summary` bullets.

    Preserves oldest-first order and prefixes `evidence_kind` so consolidation can distinguish
    stated preferences from inferred behavior across batches.

    Args:
        raw_text (str): Raw or evidence text to extract tone observations from.
    """
    return "\n".join(f"* {line}" for _, _, line in _tone_observations(text=raw_text))


def _tone_observations(text: str) -> list[tuple[str, str, str]]:
    """Returns tone-bearing observations in `text` as `(timestamp, block, "[kind] summary")`."""
    observations: list[tuple[str, str, str]] = []
    for timestamp, block in iter_observations(text=text):
        if observation_category(block=block) not in _TONE_CATEGORIES:
            continue
        fields = fields_of(block=block)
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


def _tone_request(existing_tone: str, tone_evidence: str, today: str) -> ConsolidationRequest:
    """Builds the tone-only `ConsolidationRequest` shared by incremental updates and rebuilds."""
    return ConsolidationRequest(
        compartment_note="the user's persona-independent tone note, read in every conversation",
        allowed_sections=(),
        raw_entries="",
        existing_tone=existing_tone,
        tone_evidence=tone_evidence,
        today=today,
        compact=False,
        emit_tone=True,
    )


def _write_tone_result(scope: str, tone_markdown: str) -> None:
    """Writes `tone_markdown` to disk only when it starts with `TONE_HEADER`."""
    if tone_markdown.startswith(TONE_HEADER):
        write_tone(scope=scope, content=tone_markdown)
