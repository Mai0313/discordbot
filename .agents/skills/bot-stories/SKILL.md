---
name: bot-stories
description: >-
  Explore real user life stories, DM confidant arcs, friend-group dynamics, server gossip, and developer mentions from data/memories/, data/database/reply.db, and data/database/messages.db. Use when surfacing notable users or real-life slices across the bot, deep-diving into a specific person or server circle, checking what users say about the operator or bot behavior, or assembling a narrative or interactive HTML showcase of interesting conversations. Not for operational health, cache/latency metrics, downvotes, bans, or abuse audits (bot-monitor).
---

# Bot Stories

Surface grounded, narrative portraits of real users, social circles, and notable conversations from live bot history and long-term memories without touching the running bot or its users.

## Data Sources and Traps

Run commands from the repository root, open SQLite files strictly read-only (`sqlite3 "file:...?mode=ro"` or Python `sqlite3.connect("file:...?mode=ro", uri=True)`) so live WAL writers are never blocked, and never read `.env`. Because `./data/` is gitignored, pass `--no-ignore` when searching `./data/memories/` with `rg`.

- **Known accounts**: the bot is `1134904996178182225` (`破貓`), and the operator/owner is `1010833712956592200` (`mai9999`).
- **`data/memories/` layout**: skip `data/memories/.git`. Each user's folder `data/memories/<user_id>/` contains:
    - `tone.md`: explicit voice/persona preferences, often the fastest signal of public-vs-DM contrast.
    - `global/*.md`, `dm/*.md`, and `g/<guild_id>/*.md`: consolidated memory cards (`dm/*.md` carries the highest signal for private confidant stories).
    - `raw.md`: recent observations not yet consolidated into cards.
    - `detail.md`: append-only extraction log (often 50-300 KB; grep or slice by date rather than dumping whole). Watch for `### forget_request` entries so user-deleted or denied claims are not repeated as fact.
    - Server culture and `## 成員稱呼` nickname tables live in `data/memories/bot_memories/<guild_id>/`.
- **`data/database/reply.db` (`reply_user`, `reply_user_summary`, `reply_turn`)**: `reply_user` is the primary global user directory (`user_id` PK, `username`, `global_name`, `avatar_url`, `Asia/Taipei` `first_seen_at`/`last_seen_at`/`updated_at`), and `reply_user_summary` joins pre-aggregated `reply_turn`, `research`, `reply_failure`, `reply_feedback`, and `access_denial` counts plus lifetime clamped tokens and USD spend per user. `reply_turn` holds turn-level Q&A logs from late Nov 2026 onward (`reply_message_id` PK, no `id` column; `created_at` naive **`Asia/Taipei` `+08:00`**, `guild_id` `NULL` for DM, `channel_id`, `author_id` `INTEGER`, `author_name`, `author_display_name`, `route`, `model`, `question`, `answer`, `media_parts`, `link_blocks`, `cost_usd`).
- **`data/database/messages.db` (`messages`)**: multi-GB archive (`13M+` rows; guild logs since Dec 2024, DM logs since Apr 2026). **Never run unindexed full-table scans** (no bare `GROUP BY source_type` or unfiltered `content LIKE`). Anchor every query on an indexed leading column: `(author_id, created_at)`, `(channel_id, created_at)`, or a narrow `created_at` window.
- **`messages` traps**:
    - `author_id` and `channel_id` are **`TEXT`** (bind string IDs; use `CAST(author_id AS INTEGER)` for numeric Snowflake bounds).
    - `created_at` is naive **UTC** (`+00:00`), whereas `reply_turn.created_at` is naive **`Asia/Taipei` (`+08:00`)**; subtract 8 hours when jumping from a `reply_turn` timestamp into `messages.db` to inspect surrounding channel chatter.
    - `messages` has no `guild_id` or `is_bot` column: map `guild_id -> channel_id` through `reply_turn`, and identify bot lines with `author_id = '1134904996178182225'`.
    - `attachments` stores multiple URLs joined with `;` (not a JSON array).
    - For `source_type = 'dm'`, user messages store the user's own `author_id` as `channel_id` (not the Discord DM channel Snowflake in `reply_turn`), while older bot DM replies were logged under `channel_id = '1134904996178182225'` (`DM_破貓_1134904996178182225`) and newer ones under the recipient's `user_id` or the DM channel Snowflake. Prefer `reply.db` for post-Nov-21 DM Q&A pairs, and query `messages.db` by `(author_id, created_at)` for earlier DM history.
- **Optional companion sources**: when a user's habits touch virtual beans, casino games, or media/slash commands, check `data/database/economy.db` (`user_account` as a secondary fallback for historical or guild `avatar_url`, plus `user_wallet` and `casino_account`), `data/database/games.db` (`blackjack_round_result`), and `data/usage/YYYY-MM.jsonl` (feature mix and slash command counts; `at` carries an explicit `+08:00` offset) read-only.

## Inquiry Modes

Match the scope of the request rather than running every angle unconditionally:

- **Bot-interaction-first scope**: `messages.db` logs all guild chatter via `log_msg`, so unfiltered scans surface bystanders who barely or never talk to 破貓. Anchor story discovery and candidate selection on users who actually converse with the bot (`reply_user`, `reply_turn`, `data/memories/`, DMs, solo bot channels, and `@破貓` / `1134904996178182225` mentions in `messages.db`), and treat surrounding non-bot guild chatter as context or follow-through for those bot users rather than standalone stories, unless the user explicitly asks for general server eavesdropping.
- **Broad slice-of-life sweep**: discover distinct stories by combining `dm/*.md` card counts, memory folder density, and active DM/guild bot-conversation accounts in `reply_user_summary` / `reply_turn` and `data/usage/` (excluding the operator `1010833712956592200` and obvious spam noise unless asked). Favor variety across life stages, occupations, and interaction styles.
- **Single-user deep dive**: combine `tone.md`, all memory compartments (`global`, `dm`, `g`, `raw.md`), `reply_turn`, and indexed `messages.db` lookups across career, finances, relationships, hobbies, and quirks. Check which servers and regulars the person overlaps with, and clearly separate verified quotes from inference.
- **Friend-group dynamics and gossip**: inspect `bot_memories/<guild_id>/`, co-occurring speakers across servers (one real-life circle often spans a main server plus smaller private/couple servers), and surrounding `channel_id` time windows in `messages.db` so multi-person banter and reactions around bot turns stay intact.
- **Operator or bot-behavior mentions**: search indexed messages of target users or channels for operator/bot references (`1010833712956592200`, `mai`, creator/developer mentions, or model/tone reactions) and pull the full surrounding window rather than isolated snippets.

## Storytelling and Evidence Standards

- **Narrative over telemetry**: tell coherent human stories (who the person is, what they actually discuss with 破貓, what tension or contrast stands out, especially public-group persona vs private-DM self, and how events played out) rather than raw metrics or bare memory paraphrases.
- **Verify the arc and follow-through**: treat memory cards as leads, not final truth, because a user's memory files can lag behind recent activity. Ground every key beat in verbatim quotes and dates from `reply.db` or `messages.db`, check messages *after* the latest memory date for new developments, and check later dates for outcomes whenever a memory mentions an upcoming exam, job move, conflict, or milestone.
- **Identity, recency, and time ordering**: pair every surfaced user with their verified Discord avatar, display name, `@username`, Discord ID, DM vs server context, and **last bot-interaction timestamp plus relative recency** (exact `Asia/Taipei` date/time and how long ago, e.g. today vs last month, from `reply_user.last_seen_at` / `reply_turn.created_at` or `messages.db` for pre-`reply.db` history) so active users stand apart from stale history and follow-ups need no re-lookup. Order multi-user roundups by most recent bot interaction first and narrative beats chronologically unless the user asks for another grouping.
- **Deliverable**: default to concise, vivid storytelling directly in chat in the user's language, embedding compact 64px Markdown avatars (`![Name](https://cdn.discordapp.com/...png?size=64)`) beside each user. Only build a standalone dark/light interactive HTML artifact (following `create-artifacts` when available) when the user asks for a browsable showcase or curated dialogue archive; there, pair character profiles with verbatim bot-dialogue excerpts, copyable User IDs, and direct verified `cdn.discordapp.com` URLs with an SVG-initial `onerror` fallback rather than base64-inlining.
- **Resolving avatars and expired attachments**: resolve global `username`, `global_name`, `avatar_url`, and lifetime AI spend/tokens first from `data/database/reply.db` (`reply_user` and `reply_user_summary`), with `reply_turn.author_display_name` for per-server nicknames and `data/database/economy.db` (`user_account.avatar_url`, including `破貓` `1134904996178182225`) as secondary fallback for historical rows or guild avatars. Verify avatar URLs return HTTP 200 before embedding; fall back to a read-only Discord REST lookup via `docker exec -i discordbot-bot-1` (`GET https://discord.com/api/v10/users/<user_id>` or `/guilds/<guild_id>/members/<user_id>` with the container's own `DISCORD_BOT_TOKEN`; never echo the token or call mutating endpoints) when a user is missing or a cached CDN URL returns 404 after an avatar change. When displaying expired (>24h) attachment URLs logged in `messages.db` (in chat or HTML), re-sign them via `POST https://discord.com/api/v10/attachments/refresh-urls` inside `discordbot-bot-1` (read-only URL refresh).

## Boundaries

- **Strictly read-only**: never modify databases, never inject operator messages or hidden notes into `data/memories/`, never call mutating Discord API endpoints, and never contact users.
- **Sensitive disclosures**: report self-harm crises, trauma, and minors' private confessions factually and without sensationalism; never propose cold-messaging users or revealing operator log reads to them.
