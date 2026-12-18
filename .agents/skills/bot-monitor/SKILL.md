---
name: bot-monitor
description: >-
  Monitor live Discord bot health, prompt-cache behavior, latency, proxy fallbacks, spend, reply satisfaction and feedback, active bans or cooldowns, access denials, and compute-wasting abuse from data/database/reply.db, data/database/messages.db, data/memories/, and ./data/logs/. Use when checking recent bot status, evaluating downvotes or blind-test cohorts, auditing abusers or restriction history, or diagnosing quality before changing prompts.py.
---

# Bot Monitor

Produce an evidence-backed operational report from live runtime artifacts without interrupting the running bot. A routine status check covers the 5 blocks below; cover only the requested dimensions for targeted inquiries.

- **Deliverable**: for a full or multi-dimension status check, deliver the report as a standalone artifact using whatever rich rendering the current runtime supports (prefer interactive HTML over Markdown when supported), and keep the chat reply to the headline verdict, open decisions or action items, and a link to the artifact; answer narrow single-metric lookups directly in chat.

## Data Sources and Traps

Run commands from the repository root and always open SQLite files read-only (`sqlite3 "file:data/database/reply.db?mode=ro"` or Python `sqlite3.connect("file:...?mode=ro", uri=True)`) so live WAL writers are never blocked.

- **Mixed timestamps**: `reply_user.first_seen_at`/`last_seen_at`/`updated_at`, `reply_turn.created_at`, `reply_failure.created_at`, `reply_feedback.created_at`, `access_denial.created_at`, `user_quota_window.window_started_at`, `research.created_at`, and `feature_usage.at` store naive local `Asia/Taipei` (`+08:00`) timestamps. `user_restriction.created_at`, `expires_at`, `revoked_at`, and `messages.created_at` (from Discord's UTC `Message.created_at`) store naive **UTC** timestamps (so SQLite active checks on `user_restriction` compare `expires_at > datetime('now')`). `./data/logs/*.log` filenames and timestamps are **UTC**.
- **User profile and summary view**: `reply_user` stores each interacting user's global `username`, `global_name`, `avatar_url`, and activity bounds, and the `reply_user_summary` SQLite view joins pre-aggregated turn/route, research, failure, feedback (`upvotes`, explicit `downvotes`, `regens`), denial, clamped token, and USD spend totals per user without Cartesian inflation.
- **Table column names vary**: user IDs are `reply_user.user_id`, `reply_turn.author_id`, `reply_failure.author_id`, `reply_feedback.user_id`, `research.owner_id`, `user_restriction.target_user_id`, `access_denial.user_id`, and `messages.author_id` (`TEXT`). Prompt/reply text lives in `reply_turn(question, answer)` (not `prompt`), and `messages` stores `(author, author_id, content, created_at, channel_id, discord_message_id)` with no `is_bot` column.
- **Clamped cache rate**: provider or proxy responses can report `cached_tokens > input_tokens`. Always clamp with `MIN(cached_tokens, input_tokens)` (matching `src/discordbot/admin/feedback_report.py::_effective_cached_tokens`) before dividing by `input_tokens`.
- **Cost coverage**: `reply_turn.cost_usd` covers proxied QA turns (and `research.cost_usd` covers deep research when populated); direct-to-provider media (`IMAGE`, `VIDEO`, `MUSIC`, inline TTS/media) and pre-telemetry turns carry `NULL` or `0` cost. Pair `reply.db` spend with `uv run usage-report` (`reply.db` `feature_usage`) for full-feature counts.
- **Gitignored `./data/` and multiline logfire entries**: `./data/` is gitignored, so pass `--no-ignore` to `rg` when searching `./data/logs/` or `./data/memories/`. `./data/logs/*.log` prints event fields (`user_id`, `vote`, `model`, `message_id`) on indented `│ ` lines below the header (`gen_reply feedback`, `gen_reply regen`, `gen_reply received`), so single-line `grep` misses them.

## 1. Service Health and Error Rates

- **Container state**: check `discordbot-bot-1` uptime and deployed commit/revision (degrading gracefully if Docker is unavailable).
- **Error rates (`reply_failure` + logs)**: query `reply_failure` (`route`, `model`, `effort`, `backend`, `streaming`, `selected_tools`, `error_type`, `status_code`, `error_message`, `elapsed_seconds`, `had_reasoning`, `had_content`, naive `Asia/Taipei` `created_at`) alongside `reply_turn` for structured turn error rates, HTTP/LLM status codes, and mid-thinking (`had_reasoning = 1 AND had_content = 0`) vs mid-content (`had_content = 1`) drop-offs. Pair with `./data/logs/` (`gen_reply received` vs `gen_reply failed`, `RouteClassification` fallbacks/errors, and `Prompt refinement failed`).

## 2. Prompt Cache, Latency, Fallback, and Spend

Start with the built-in offline reports, using a default window from the last deploy or last 48h with a prior-day baseline (preferring a cohort boundary such as a deploy or model-weight change rather than mixing incompatible configs):

```bash
uv run feedback-report [--since YYYY-MM-DD]
uv run usage-report [YYYY-MM]
```

- **Prompt cache**: report daily **anchor reuse** (`anchor_reused = 1` share on `reply_turn`, which measures whether the local prefix window held) separately from **clamped provider cache hit rate** (`SUM(MIN(cached_tokens, input_tokens)) / SUM(input_tokens)`). High anchor reuse with low provider cache hit indicates upstream cache eviction or proxy fallbacks, not a broken local window.
- **Latency and proxy fallbacks**: report p50 and p95 `pre_answer_seconds`, `triage_seconds`, `first_token_seconds`, and `answer_seconds`, triage fallback rate (`triage_fallback = 1`), proxy fallback rate (`requested_model IS NOT NULL AND requested_model != model`), per-served-model split (`requested_model -> model`), and time-of-day shift when fallback spikes.
- **Tools, grounding, and inline side-effects**: inspect `reply_turn` JSON array columns (`selected_tools`, `link_context_sources`, `recall_user_ids`, `cited_domains`), `watch_video`, `triage_model`, and inline marker counters (`inline_memory_writes`, `inline_memory_forgets`, `inline_cooldown`) when diagnosing routing, grounding, or memory/cooldown behavior.
- **Spend and feature mix**: report total and per-turn spend from `reply_turn` + `research`, and `usage-report` feature mix (`IMAGE`, `VIDEO`, `MUSIC`, `download_video`, `deep_research`, `memory`, plus social link expansions) from `reply.db` (`feature_usage`).

## 3. Reply Satisfaction and Quality

- Report overall vs `--asker-only` approval rates (`👍`/`👎`), `🔄` regen rate and `Pairwise` head-to-head outcomes (`From -> To`, `Explicit Win`, `Soft Accept`, `Both Failed`), and average QA length by `(model, effort)` on `reply_turn`.
- Summarize every explicit `👎` with its original Q&A/reason and root-cause bucket (`model`, `memory/tone`, `routing/tool`, or `prompt`).
- Remember that `🔄` regenerations record an implicit downvote (`reason_tag='regen'`) excluded from `By Model` vote totals yet included in `Recent Feedback`, `--down-only`, and `--inspect` (`--reason` only accepts explicit tags `off_topic`, `inaccurate`, `tone`, `verbose`, `other`).
- Before diagnosing downvote causes, checking memory/tone files, or proposing any change to `src/discordbot/cogs/gen_reply/prompts.py`, read [references/reply-quality.md](references/reply-quality.md) for noisy-vote filtering, root-cause buckets, and blind-test / prompt-edit safeguards.

## 4. Restrictions, Access Denials, and Channel Reactions

Inspect active and recent enforcement state first:

```bash
uv run manage-ban list [--kind ban|cooldown|all]          # active bans and/or cooldowns
uv run manage-ban list --all [--kind ban|cooldown|all]    # include expired and revoked history
```

- **Restrictions and denials**: query `user_restriction` (`kind` in `('ban', 'cooldown')`, where `ban` is bot-wide and `cooldown` is AI-only, `source` in `('operator', 'ai', 'button_spam')`, `reason`, `comment`, `expires_at`), `user_quota_window` (`user_id`, `window_started_at` in naive `Asia/Taipei`), and `access_denial` (`restriction` in `('ban', 'cooldown', 'quota')`) hit ranking by user and `surface` (`gateway`, `slash_command`, `ui_component`, `modal_submit`, `link_expand`, `deep_research`, `memory_regenerate`, `memory_catchup`, `feedback_button`, `regen_button`, `scheduled`, `content`, `notice_sent`) to see whether bans, AI/button-spam cooldowns, or per-user AI spend quotas are firing and whether restricted users keep hammering the bot.
- **Channel reactions**: check `messages.db` for notable channel reactions or appeals from restricted users and their peers. Because `messages.db` does not store other bots' replies or live Components V2 / embed content, proactively fetch missing channel messages or bot profiles read-only via Discord's REST API inside `discordbot-bot-1` (using the container's own `DISCORD_BOT_TOKEN`, never echoing it) whenever cross-bot context or live message payloads matter.

## 5. Abuse Screening and Watch List

- **Abuse screening**: screen non-owner, non-banned active users against the compute-wasting abuse standard across `reply_turn` (short-prompt ratio, duplicate loops, rapid-fire bursts, hostile/NSFW spam), `messages.db` (bot-mention share and pre-window history), `reply.db` (`feature_usage`), and `./data/logs/*.log`. Because `reply_feedback` upserts a single row per `(reply_message_id, user_id)`, rapid button toggling shows up in `user_restriction` (`source='button_spam'`), `access_denial`, and multiline `gen_reply feedback` / `gen_reply regen` log blocks rather than `reply_feedback` counts alone.
- **Candidates vs contrast**: present any ban or watch candidates with spend and transcript context alongside top legitimate high-spend users as contrast.
- **Moderation standard**:
    - **Flag for banning ONLY senseless compute-wasting abuse**: repeated meaningless filler or crude/hate-speech spam, duplicate nagging loops, rapid-fire harassment bursts with no real questions, or malicious button/downvote mashing.
    - **Do NOT flag as ban-worthy abuse**: playful banter or roasting the bot, fun prompt-injection, jailbreak, or economy-transfer trick attempts, or heavy legitimate usage and high spend (coding/document review, frequent regular chat, genuine research, or active creative image/video generation).
- **Verify context before accusing**: a high share of short prompts or bare `@bot` mentions often means the user is replying to images, memes, screenshots, or links (`media_parts > 0` or `link_blocks > 0`). Inspect actual transcripts, media/link counts, and `data/memories/<user_id>/` before naming anyone as an abuser.
- **Stay read-only during monitoring**: never run `uv run manage-ban add` or `revoke` without an explicit request from the operator. When the operator approves an action, apply it via:

```bash
uv run manage-ban add <user_id> [--kind ban|cooldown] --reason "<short public reason>" [--comment "<internal audit memo>"] [--days N | --hours N | --seconds N]
uv run manage-ban revoke <user_id> [--kind ban|cooldown|all]
```

Bans (`--kind ban`, default, bot-wide), AI cooldowns (`--kind cooldown`, AI-only, permanent when duration is omitted), and revocations write directly to `reply.db` and take effect immediately without restarting the bot.
