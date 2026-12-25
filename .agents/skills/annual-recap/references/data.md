# The data

Everything is under `data/` in the main checkout, which is gitignored (a worktree has none of it, and `rg` needs `--no-ignore`). The bot is writing to these databases while you read, so open them with `mode=ro`. 破貓 is user `1134904996178182225`.

## `data/database/messages.db`, table `messages`

Everything said in servers the bot is in, and in its direct messages. It is several GB, so every query starts from an indexed column: `(channel_id, created_at)`, `(author_id, created_at)` or a narrow `created_at` range.

- `created_at` is naive UTC text. Taipei is 8 hours ahead, so its 2026 starts at `2025-12-31 16:00:00`.
- `author_id` and `channel_id` are text. There is no server column.
- Server rows logged before 2026-05-11 15:11 UTC carry the channel's id as their author (`source_type = 'guild' AND author_id = channel_id`) and have no `discord_message_id`. Leave them out; for a server the bot was already in, the usable record here starts there. The channel on Discord still has those months with their authors and reply targets, so read it when the story began earlier.
- In direct messages (`source_type = 'dm'`) a person's own rows have their user id as the channel. 破貓's replies to everyone share one `channel_id`, 破貓's own id, until 2026-11-22, with nothing but the account named in a reply's footer and the timing to tell whose they are; later ones are under the person's id or the DM channel's. Discord still has the whole conversation, both sides in order: read it from the DM channel, whose id is the `channel_id` of their direct-message rows in `reply_turn`.
- `author` is the account name. `attachments` is a `;`-separated list of URLs, most of them expired; fetching the message from Discord returns working ones, 破貓's generated pictures included. Mentions and custom emoji are raw (`<@id>`, `<:name:id>`), and other bots' embeds are not recorded. A file named `IMG_<number>` is usually a photo the person took.
- Lines starting with `-#` in 破貓's replies carry the model, token counts, cost and account, and on some replies from early August a stretch of server memory. Strip them before quoting a reply or counting a word in it.
- Who a message replies to is not recorded; Discord's copy has it in `message_reference`.
- 破貓 swore at everyone by default until 2026-09-27. Since then its tone follows what each person asked for, so a softer voice after that day is a setting that changed before it is a story.
- An edit overwrites the stored text only while the bot still has the message cached, so what Discord shows is the wording to quote. Deletions are not recorded at all: a message deleted on Discord is still here.

## `data/database/reply.db`

Times here are Taipei, not UTC. `reply_turn` has each question to 破貓 and its answer since 2026-11-21, with `guild_id`, `channel_id` and the asker's `author_display_name`; for a direct message its `channel_id` is the real channel, which Discord needs to check a quote from there. `feature_usage` has commands and routes since 2026-08-03, `memory show` and `memory clear` among them. A clear leaves no `### forget_request`, so tell the operator when a page uses what came before one. `reply_user` maps user ids to names and avatars. Both of the first two tie channels to servers, but only channels where someone used the bot. `reply_feedback` has the votes people gave a reply and the reason they typed, and `scheduled_task` the reminders they set, some of them still to come.

Beside it, `games.db` has the blackjack rounds and `economy.db` the wallets, loans and casino ledger.

## `data/memories/`

- A person: `<user_id>/` with `global/`, `dm/` and `g/<server_id>/` cards, `tone.md`, and `raw.md` and `detail.md`, the evidence log that also holds `### forget_request` entries.
- A server: `bot_memories/<server_id>/`, the same shape. Cards whose text is `name(社群暱稱:a、b)` say what the server calls someone.

Which cards a place may use is decided in `src/discordbot/services/memory/usable.py`, and a recap follows it: a server's page has the server's own memory, and a page for one person alone has all of theirs. Cards are leads written by a model, sometimes wrong and often behind; the quote and the date come from the messages.

## Discord itself

Channel lists, visibility, roles, server nicknames, icons and whether a message still exists are only on Discord. Ask from inside the `discordbot-bot-1` container with its own `DISCORD_BOT_TOKEN`, so the token never appears in a command or in output: pipe a script to `docker exec -i discordbot-bot-1 python -` that calls `https://discord.com/api/v10`, GET only, and waits out a 429 by its `Retry-After`.

- Ask for each channel once before choosing scenes. One that answers 404 or 403 holds nothing that can be checked, and a main chat can have been replaced partway through the year.
- Reactions, and who left them, are only on Discord.
- The member list answers 403, but `GET /guilds/<id>/members/search?query=<text>` still finds members.
- Check quotes with `GET /channels/<id>/messages?around=<message id>&limit=100`, which covers many at once; one call per message spends minutes on the rate limit.
- An empty `content` there is not an empty message: one built from components has its text inside `components`, a forward inside `message_snapshots`, and 破貓's error notices inside `embeds`.
- Other bots' join and leave notices can be read there, often with the member's id in the avatar link. A member's `joined_at` shows a return, and a role's id holds the time it was created.
