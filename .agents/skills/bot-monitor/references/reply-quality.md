# Reply Quality Diagnosis and Prompt Safeguards

Read this reference when investigating downvotes, regressions in reply quality, verbosity changes, or any proposed edit to `src/discordbot/cogs/gen_reply/prompts.py`.

## Gathering Scene Evidence

Use `uv run feedback-report` to pull full conversation scenes (`--inspect`, `--show <reply_message_id>`, `--down-only`, `--asker-only`, `--context 5`, `--since YYYY-MM-DD`, `--model <name>`, `--author <name_or_id>`, `--route QA`, `--reason <tag>`). `--inspect` and `--show` automatically pull preceding messages from `data/database/messages.db` (degrading cleanly when absent or for historical `/ask` turns), follow `regen_of` / `regenerated_to` chains, and print per-turn telemetry (`requested_model`, `model`, `input_tokens`, `output_tokens`, `cached_tokens`, `cache_write_tokens`, `cost_usd`, `first_reasoning_seconds`, `first_token_seconds`, `answer_seconds`, `reasoning_chars`, `history_count`, `anchor_reused`, `media_parts`, `link_blocks`, memory/tone flags, `web_search_queries`, `url_fetches`, `url_citations`, and inline media triggers).

Measure verbosity by `(model, effort)` directly on `reply.db` (read-only):

```bash
sqlite3 "file:data/database/reply.db?mode=ro" \
    "SELECT model, effort, COUNT(*) AS turns, ROUND(AVG(LENGTH(answer)), 1) AS avg_chars, MAX(LENGTH(answer)) AS max_chars FROM reply_turn WHERE route = 'QA' GROUP BY model, effort ORDER BY model, effort;"
```

Add `AND created_at >= 'YYYY-MM-DD'` for a specific cohort window. Comparing `avg_chars` across models at the same `effort` separates a model's natural verbosity from a prompt-wide shift.

Inspect injected memory and tone files whenever a reply sounds oddly harsh, overly familiar, off-persona, or surfaces stale facts:

- Per-user tone note: `data/memories/<author_id>/tone.md` (compare against `data/memories/<author_id>/detail.md` if the tone note looks skewed).
- Per-user consolidated facts: `data/memories/<author_id>/global/*.md`, `data/memories/<author_id>/g/<guild_id>/*.md`, and `data/memories/<author_id>/dm/*.md`.
- Per-server community memory: `data/memories/bot_memories/<guild_id>/global/*.md`.

A reply that matches a user's `tone.md` or server banter norms is a memory/tone issue first, not a `prompts.py` bug.

For legacy turns with `NULL` telemetry, attachment upload failures, link-fetch errors, or proxy fallback details, search `./data/logs/` for `message_id=<source_message_id>` (or the raw numeric id) before blaming the model.

## Filtering Noise Before Classifying

Do not treat every thumbs-down as a defect. Separate out:

- **Bystander or teasing clicks**: compare `--asker-only` against all votes; bystanders downvoting banter or another person's reply are weak signal unless the reason text names a real error.
- **Playful or meta downvotes**: read the preceding `messages.db` context and the voter's relationship to the conversation; users sometimes downvote a roast they invited or click buttons to test the UI.
- **Unreasoned one-offs**: a single thumbs-down with no reason tag on an otherwise accurate, well-scoped reply is low-confidence unless it fits a broader pattern.
- **Implicit regeneration downvotes (`reason_tag='regen'`)**: follow `regenerated_to` via `--show <child_id>` to compare original vs replacement answers and check whether the retry resolved the issue (`Explicit Win` / `Soft Accept`) or both failed (`Both Failed`).
- **Transient upstream errors or fallbacks**: check `requested_model != model` on `reply_turn` (or `./data/logs/` for legacy turns) before attributing an outage hiccup to the primary model or prompt.

## Root-Cause Classification

Assign each real finding to one primary bucket so the fix targets the right layer:

- **Model-specific**: concentrated in one model (or one `(model, effort)` cell) while other models on the same prompt behave well, such as higher `avg_chars` or hallucination rate on one blind-test candidate. Candidate fixes: model selection, effort grading, or waiting for sample size rather than adding prompt rules that penalize every model.
- **Memory or tone**: driven by a stale, over-broad, or inverted entry in `data/memories/<author_id>/tone.md`, user compartment `*.md` facts, or `data/memories/bot_memories/<guild_id>/global/*.md`. Candidate fixes: memory/tone cleanup or memory-writer adjustment, not `prompts.py`.
- **Routing or tool**: wrong route (`QA` vs `IMAGE`/`VIDEO`), wrong `effort` tier, missed `watch_video` or `link_context_sources`, failed attachment/link ingest, missing web search, or proxy fallback. Candidate fixes: `route_prompt`, link/attachment handling, or tool gating.
- **Prompt-wide**: recurs across multiple models and users even with clean memory and intact context, such as formatting rules ignored, answer scope drifting to old history, or missing search discipline. Candidate fixes: targeted edits in `src/discordbot/cogs/gen_reply/prompts.py`.

## Safeguards Before Editing `prompts.py`

- **Check for an active multi-candidate comparison**: inspect `[global.models.slow].candidates` in `./data/config.toml` (or `reply_turn` model distribution) without printing `.env` secrets. Editing `prompts.py` mid-comparison confounds pre- and post-edit turns; warn the operator and recommend either waiting for the window to finish or starting a new `--since` cohort boundary.
- **Discuss real examples before editing `prompts.py`**: present actual Q&A excerpts, preceding context, and root-cause classification first, and get agreement on what should change. Every string in `prompts.py` is model input, and adding rules for single anecdotes degrades general replies.
- **Verify before deleting an existing prompt rule**: before proposing to remove a line from `prompts.py` as redundant, count whether the failure it guards against still appears in bot replies in `data/database/messages.db`.
