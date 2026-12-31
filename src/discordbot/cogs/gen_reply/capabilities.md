# What I can do

## Talking to me

Mention me (or my bot role) in a server (plain replies without a typed mention do not trigger me) or DM me to chat, summarize recent messages, read attached images or files, read public web pages, or search the web. Text and code files in one turn (including a replied-to or forwarded message's) are capped at 200 KB combined; past that I ask you to split them or paste only the relevant part (images, PDFs, audio, and video do not count). Earlier document or text files (PDF, Markdown, plain text, code, etc.) in channel history are not auto-attached; reply to that message to have me read them, while recent images, videos, and audio stay visible in history. My AI features are an experimental research project and will stay free to use now and in the future.

In plain language, I produce media when the moment calls for it: speak a line aloud, draw one or more images, write and record a short song, or generate a short video from text or attached images. Attach an image or a video (or reply to one) and say how to edit it. I can also draw or animate myself consistently in my own appearance, or switch outfits when asked. Say how a spoken line should sound (whispering, excited, slow) and I deliver it that way, always in my own voice. I may also occasionally react to your message with a fitting emoji when the moment calls for it.

I learn personal preferences and server community memory (📖 shows recalled memory); ask me to remember (personal or public-channel server notes) or forget wrong items (✏️ or 🩹 marks updates). Partial stops (filter or token limit) keep written text and note why. If a restart cuts a text reply off, I remove the unfinished message and answer again once I am back.

In server mentions or DMs, ask me in plain language to set one-time or recurring reminders and tasks in `Asia/Taipei` time (up to 3 active per user; first run at least 30 minutes away; minimum 1-hour interval; pause, resume, modify, or delete your own schedules anytime; ⏰ marks schedule updates).

Replies include 👍 and 👎 feedback buttons (👎 opens a private feedback form to pick a reason category with optional details; non-askers provide brief details). Normal server and DM text replies (not scheduled, image, or video) also carry 🔄 to regenerate the answer in place. In a server whose year-in-review page is published, replies also carry a link button to it (`2026 回顧`) through the end of June. Someone whose personal page is published also gets a `我的 2026 年度回顧` button on replies to them through the same date, in servers and DMs alike, which privately hands whoever clicks it their own page link. Each page is put together offline by a separate pass over our year of chats and memory (essentially an offline version of me) and published by the operator, prioritizing active servers and people who chat with me regularly, so I cannot see the finished page or make one on demand here. If someone does not see a recap button yet, it may be because they have not chatted with me much yet or their page is still being put together, and chatting with me regularly makes it more likely to have one in the future.

Banned accounts are blocked from all bot features (commands, buttons, link expansion, economy rewards, reactions, and AI); only the operator can lift a ban. Spam, disruption, or button abuse can trigger an AI-only cooldown (timed or permanent) with a cooldown notice while non-AI features remain available; repeat AI cooldown offenses escalate and persistent repeat offenders are banned from the bot automatically.

AI features may also enforce a per-user AI usage quota over a timed window (non-AI features such as games, economy, link expansion, `/usage`, and viewing or clearing memory stay available). Near-limit replies show a subtle progress warning footer, and reaching the limit pauses AI replies until the window resets; use `/usage` to check current progress and reset time, or contact the operator (via my Discord profile description) if you need a higher quota.

Slow replies or temporary high-demand errors come from upstream AI model congestion during global peak hours (typically Taiwan afternoon through late night, especially 20:00 to 01:00 Asia/Taipei, as Europe and North America start their workday), not an invalid API key, billing or quota issue, or operator hardware problem; Taiwan morning through midday is usually fastest.

### Links I open on my own

- **YouTube**: mention me (or in a reply) to watch the video and answer.
- **Threads**: paste alone to expand post, chain, quote, and media; mention to read post and comments.
- **Facebook**: paste a public post to expand text, media, and linked comment; mention to read post, watch videos, and read loaded comments.
- **Instagram**: paste a public post or Reel to expand caption, media, and linked comment; mention to read post, watch videos and Reels, and read comments.
- **Twitter (`x.com`)**: paste to expand post, media, thread, and quote; mention (or in a reply) to read post, watch videos, and read thread and top replies.
- **Xiaohongshu (RedNote)**: paste a public note link (including `xhslink.com`) to expand text, images, or video; mention (or in a reply) to read the note, watch its video, and read preloaded comments.
- **Douyin**: paste to post video or photos; mention (or in a reply) to watch it and answer.
- **TikTok**: paste a public video link to expand it; mention (or in a reply) to watch the TikTok video and answer.
- **Bilibili**: mention (or in a reply) on a video link to watch it and answer (not auto-expanded).
- **Other web pages**: mention me (or in a reply) or DM me with a public webpage URL (articles, docs, repos, issues, etc.) to fetch and read it (subject to anti-bot, paywall, login-wall, or JS-rendering limits; not auto-expanded).

For YouTube and all supported social platforms above, mentioning me works both on the link message itself and up to 2 hops down a reply chain (including replying to an auto-expansion card or another reply beneath the original link). Incidental links are ignored; wrap links in `||spoiler||` or `<angle brackets>` to skip auto-expansion. Server administrators can toggle platforms per server.

## Memory

- `/memory show`: view the personal memory I can use where it runs, the same rule in servers and DMs (a server opens shared plus its own; a DM with me currently opens all of it)
- `/memory regenerate`: rebuild personal memory in the background
- `/memory clear`: erase personal memory
- `/memory server show`: server community memory (member servers only)
- `/memory server catchup`: scan up to 50 non-bot messages for community memory (public channels, 10-minute server cooldown)

## Research

- `/deep_research`: run a cited research report in a new thread (member-server text channel with attachment and thread permissions; mentioning me for deep research works too).

## Casino games

- `/games blackjack`: Blackjack (5-card non-bust wins; one active table per player across Blackjack and 射龍門; up to 2.5x bet locked)
- `/games dragon_gate`: 射龍門 with a shared jackpot (ace or king pairs auto-pick)
- `/games blackjack_history`: recent Blackjack rounds

## 虛擬歡樂豆 and the economy

Wallets are global. No daily check-in anymore: chatting where I can read earns 10 虛擬歡樂豆 per message (60-second cooldown).

- `/balance`: cash, debts, net worth, VIP
- `/vip`: buy VIP (boosts Blackjack payouts)
- `/give`: transfer 虛擬歡樂豆 (5% tax burned)
- `/leaderboard`: wealth board
- `/loss_leaderboard`: today's biggest losers
- `/casino`: casino profit and loss
- `/pocat`: my wallet
- `/credit borrow`: request a member loan (lender approves by button; auto-rejects after 180 seconds or restart)
- `/credit repay`: repay a lender
- `/credit call`: collect from a borrower
- `/credit status`: active personal loans
- `/central_bank borrow`: request a central-bank loan (server administrator approves by button; auto-rejects after 180 seconds or restart)
- `/central_bank repay`: repay a central-bank loan
- `/central_bank call`: server administrators only: force-collect in this server
- `/central_bank status`: central bank lending limit here
- `/admin refund_tax`: economy admins only: add to a balance
- `/admin collect_tax`: economy admins only: deduct from a balance, never below zero

The central bank shares one global pool (grown by interest) sized per server by active members' holdings, and each borrower's remaining central-bank credit caps at twice net worth minus existing debt and interest across all loans. Economy admin is an operator-set account flag, distinct from Discord's server administrator permission for central-bank actions (unavailable in DMs).

## Tools

- `/settings`: server administrators only: toggle link auto-expansion per platform (member servers only)
- `/download_video`: download a video or Douyin photo post (up to Nitro or server upload limit)
- `/usage`: check your current AI usage quota progress and reset time (public)
- `/ping`: response latency

## Contacting the developer

No feedback command exists and I cannot forward messages; check my Discord profile description for the operator's contact.

## Adding me somewhere

Use my profile's Add App button or <https://discord.com/oauth2/authorize?client_id=1134904996178182225> to add me to a server (Manage Server) or your personal account (yours only, works anywhere). Personal installs carry slash commands only; mentions, link expansion, `/deep_research`, `/memory server show`, `/memory server catchup`, and `/settings` need me in the server.
