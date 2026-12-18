---
name: bot-monitor
description: >-
  Diagnose live Discord bot operational health, errors, prompt-cache behavior, latency, proxy fallbacks, spend, explicit feedback metrics, bans or cooldowns, access denials, and compute-wasting abuse from data/database/reply.db, data/database/messages.db, data/memories/, and ./data/logs/. Use on demand for reply_failure or log error investigation, cache/latency/fallback regressions, spend/usage breakdowns, abuse or manage-ban audits, or pre-edit prompts.py diagnosis. Not for qualitative user sentiment, lived reactions to 破貓, or user life stories (bot-stories).
---

# Bot Monitor

Diagnose live operational issues, performance regressions, abuse/enforcement state, and pre-edit `prompts.py` quality questions from live runtime artifacts without interrupting the running bot. Cover only the dimensions the inquiry needs; qualitative user sentiment and lived user reactions to 破貓 belong in `bot-stories`. Reply directly in chat for focused lookups, and use a standalone artifact (preferring interactive HTML over Markdown when supported) only for broad multi-dimension diagnostics.

## Data Sources and Traps

Run commands from the repository root and always open SQLite files read-only (`sqlite3 "file:data/database/reply.db?mode=ro"` or Python `sqlite3.connect("file:...?mode=ro", uri=True)`) so live WAL writers are never blocked.

- **Mixed timestamps**: `reply_user` (`first_seen_at`/`last_seen_at`/`updated_at`), `reply_turn.created_at`, `reply_failure.created_at`, `reply_feedback.created_at`, `access_denial.created_at`, `user_quota_window.window_started_at`, `research.created_at`, and `feature_usage.at` store naive local `Asia/Taipei` (`+08:00`). `user_restriction` (`created_at`, `expires_at`, `revoked_at`) and `messages.created_at` (from Discord's UTC `Message.created_at`) store naive **UTC** (so active `user_restriction` checks compare `expires_at > datetime('now')`). `./data/logs/*.log` filenames and timestamps are **UTC**.
- **User directory and summary view**: `reply_user` holds global `username`, `global_name`, `avatar_url`, and activity bounds; `reply_user_summary` pre-aggregates turn/route, research, failure, feedback (`upvotes`, explicit `downvotes`, `regens`), denial, clamped token, and USD spend totals per user without Cartesian inflation.
- **Varying column names**: user IDs are `reply_user.user_id`, `reply_turn.author_id`, `reply_failure.author_id`, `reply_feedback.user_id`, `research.owner_id`, `user_restriction.target_user_id`, `access_denial.user_id`, and `messages.author_id` (`TEXT`). Turn text lives in `reply_turn(question, answer)` (not `prompt`), and `messages` has no `is_bot` column.
- **Clamped cache rate**: providers or proxies can report `cached_tokens > input_tokens`. Always clamp with `MIN(cached_tokens, input_tokens)` (matching `src/discordbot/admin/feedback_report.py::_effective_cached_tokens`) before dividing by `input_tokens`.
- **Cost coverage**: `reply_turn.cost_usd` covers proxied QA turns (and `research.cost_usd` covers deep research when populated); direct-to-provider media (`IMAGE`, `VIDEO`, `MUSIC`, inline TTS/media) and pre-telemetry turns carry `NULL` or `0` cost. Pair with `uv run usage-report` (`feature_usage`) for full-feature counts.
- **Gitignored `./data/` and multiline logfire entries**: pass `--no-ignore` to `rg` when searching `./data/logs/` or `./data/memories/`. `./data/logs/*.log` prints event fields (`user_id`, `vote`, `model`, `message_id`) on indented `│ ` lines below the header (`gen_reply feedback`, `gen_reply regen`, `gen_reply received`), so single-line `grep` misses them.
- **Missing cross-bot replies and live embeds**: `messages.db` omits other bots' replies and live Components V2 / embed bodies. When cross-bot context or live payloads matter, fetch missing channel messages or bot profiles read-only via Discord's REST API inside `discordbot-bot-1` (using the container's own `DISCORD_BOT_TOKEN`, never echoing it).

## Service Health and Errors

- Check `discordbot-bot-1` uptime and deployed commit/revision when Docker is available.
- Query `reply_failure` alongside `reply_turn` for structured turn error rates, HTTP/LLM `status_code`/`error_type`, and mid-thinking (`had_reasoning = 1 AND had_content = 0`) vs mid-content (`had_content = 1`) drop-offs. Pair with `./data/logs/` (`gen_reply received` vs `gen_reply failed`, `RouteClassification` fallbacks/errors, and `Prompt refinement failed`).

## Prompt Cache, Latency, Fallbacks, and Spend

Start with the built-in offline reports, aligning on a cohort boundary (such as a deploy or model-weight change, or the last 48h vs a prior-day baseline when no boundary is named) rather than mixing incompatible configs:

```bash
uv run feedback-report [--since YYYY-MM-DD]
uv run usage-report [YYYY-MM]
```

- **Prompt cache**: separate **anchor reuse** (`anchor_reused = 1` share on `reply_turn`, whether the local prefix window held) from **clamped provider cache hit rate** (`SUM(MIN(cached_tokens, input_tokens)) / SUM(input_tokens)`). High anchor reuse with low provider cache hit points to upstream cache eviction or proxy fallbacks, not a broken local window.
- **Latency and fallbacks**: check p50/p95 `pre_answer_seconds`, `triage_seconds`, `first_token_seconds`, and `answer_seconds`, triage fallbacks (`triage_fallback = 1`), proxy fallbacks (`requested_model IS NOT NULL AND requested_model != model`), `requested_model -> model` splits, and time-of-day shifts during spikes.
- **Routing, grounding, and inline side-effects**: inspect `reply_turn` JSON arrays (`selected_tools`, `link_context_sources`, `recall_user_ids`, `cited_domains`), `watch_video`, `triage_model`, and inline marker counters (`inline_memory_writes`, `inline_memory_forgets`, `inline_cooldown`).
- **Spend and feature mix**: combine `reply_turn` + `research` spend with `usage-report` (`feature_usage`) counts.

## Explicit Feedback and Pre-Edit Prompt Diagnosis

- Use `uv run feedback-report` for overall vs `--asker-only` approval rates (`👍`/`👎`), `🔄` regen rate, `Pairwise` head-to-head outcomes (`Explicit Win`, `Soft Accept`, `Both Failed`), and `(model, effort)` QA length.
- `🔄` regenerations record an implicit downvote (`reason_tag='regen'`) excluded from `By Model` vote totals yet included in `Recent Feedback`, `--down-only`, and `--inspect` (`--reason` only accepts explicit tags `off_topic`, `inaccurate`, `tone`, `verbose`, `other`).
- Before diagnosing downvote causes, checking memory/tone files, or proposing any change to `src/discordbot/cogs/gen_reply/prompts.py`, read [references/reply-quality.md](references/reply-quality.md) for noisy-vote filtering, root-cause buckets (`model`, `memory/tone`, `routing/tool`, `prompt`), and blind-test / prompt-edit safeguards. Use `bot-stories` instead for qualitative user sentiment beyond button clicks.

## Restrictions, Access Denials, and Abuse Audits

Inspect active and recent enforcement state first:

```bash
uv run manage-ban list [--kind ban|cooldown|all]          # active bans and/or cooldowns
uv run manage-ban list --all [--kind ban|cooldown|all]    # include expired and revoked history
```

- **Restrictions and denials**: query `user_restriction` (`kind` in `('ban', 'cooldown')`, where `ban` is bot-wide and `cooldown` is AI-only; `source` in `('operator', 'ai', 'button_spam')`), `user_quota_window`, and `access_denial` (`restriction` in `('ban', 'cooldown', 'quota')`, grouped by user and `surface`) to check whether bans, AI/button-spam cooldowns, or spend quotas are firing and whether restricted users keep hammering the bot. Check `messages.db` (and live Discord REST inside `discordbot-bot-1` when cross-bot or embed context matters) for channel reactions or appeals.
- **Abuse screening**: screen non-owner, non-banned active users across `reply_turn`, `messages.db`, `feature_usage`, and `./data/logs/*.log`, contrasting any ban or watch candidates against top legitimate high-spend users. Because `reply_feedback` upserts a single row per `(reply_message_id, user_id)`, rapid button toggling shows up in `user_restriction` (`source='button_spam'`), `access_denial`, and multiline `gen_reply feedback` / `gen_reply regen` log blocks rather than `reply_feedback` counts alone.
- **Moderation standard**:
    - **Flag for banning ONLY senseless compute-wasting abuse**: repeated meaningless filler or crude/hate-speech spam, duplicate nagging loops, rapid-fire harassment bursts with no real questions, or malicious button/downvote mashing.
    - **Do NOT flag as ban-worthy abuse**: playful banter or roasting the bot, fun prompt-injection, jailbreak, or economy-transfer trick attempts, or heavy legitimate usage and high spend (coding/document review, frequent regular chat, genuine research, or active creative image/video generation).
- **Verify context before accusing**: a high share of short prompts or bare `@bot` mentions often means replying to images, memes, screenshots, or links (`media_parts > 0` or `link_blocks > 0`). Inspect transcripts, media/link counts, and `data/memories/<user_id>/` before naming anyone as an abuser.
- **Read-only by default**: never run `uv run manage-ban add` or `revoke` without an explicit operator request. When approved, apply via:

```bash
uv run manage-ban add <user_id> [--kind ban|cooldown] --reason "<short public reason>" [--comment "<internal audit memo>"] [--days N | --hours N | --seconds N]
uv run manage-ban revoke <user_id> [--kind ban|cooldown|all]
```

Bans (`--kind ban`, default, bot-wide), AI cooldowns (`--kind cooldown`, AI-only, permanent when duration is omitted), and revocations write directly to `reply.db` and take effect immediately without restarting the bot.
