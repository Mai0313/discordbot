# A person's recap

The subject is one person, and they are also the audience. Speak to them. The best material is what they have forgotten saying, and how they changed between two dates.

## Whose words

- Theirs, and 破貓's replies to them. Other people's lines are not theirs to receive: a friend can be mentioned by what the person said to them, not quoted.
- Direct messages and every memory compartment are open, because a private conversation with 破貓 opens them too. That also makes the page private in full: see Handing it over.
- People ask 破貓 in passing to keep something to itself, such as unreleased work (「不要外傳」, 「不要記住」), or to forget something that went badly (「忘掉」, 「不要再提」), and that often never becomes a `### forget_request` entry. Search for it, look at what was said just before each `memory clear` in `feature_usage`, and leave out what they wanted gone.
- `messages.db` holds the person across every server. Two servers can know two different people, so do not explain one circle to them through what they said in another unless the page is about that.

## Leads particular to one person

- The pictures and files they sent 破貓: their own photos, drawings, tickets and screenshots have carried whole pages. `reply_turn.answer` tells what 破貓 saw in them, which a search of their own words misses; it also misreads and miscounts, so check a figure or a claim of its own against the picture. Screenshots of fitness apps, tickets and orders often show a real name or a branch, and game screenshots a player id, so crop that out or redraw what they say instead of embedding them.
- The server where nobody else talks. Many people have their private conversation with 破貓 there and not in direct messages.
- What they asked 破貓 late at night, and what they said about the same thing weeks later. The same picture or result posted twice months apart is one of these, and shows the change by itself.
- How they and 破貓 talk to each other: the first exchange on record, what they taught it, when its tone changed.
- The display names they went through. `reply_turn.author_display_name` has the recent ones, and earlier replies from 破貓 name the account they were answering in the footer. That footer also carries token counts and cost, which never go on the page.
- Whom they mention and who mentions them, counted both ways. Someone who complains of being left out may be the one mentioned most.
- When they are awake. Count a day from early morning, not midnight, or the last thing said at night lands on the wrong day. Give it a line at most: readers took an hour-by-hour chart of someone's messages for surveillance, and the hour and minute beside each quote too, so a quote carries its date alone unless the time is the point.

They may still be talking to 破貓 while the page is made. Read what is new before finishing, and say on the page where the record ends.

Be kind about it. A line sent at two in the morning was not written for a page: use one only where it is met by something later that answers it, and never to diagnose them. When an interview, an application or an exam they were waiting on went badly, leave that whole thread out. Do not mark what you left out: a blurred row, or a count of hidden lines with their dates, tells them what it was.

## Handing it over

It goes to that person and nobody else, and only when the operator says so. It is published on the same host as a server's page (`server.md`), under a token of its own. 破貓's button is the only place its URL is handed out: never paste it into a channel or list it anywhere.

Whoever holds the URL can open the page, so the page says near its start that it is for that person alone and may quote private conversations. A version meant for sharing is a separate cut from public channels only.

Once the page is up, `<user id> = "<page url>"` under `[global.recap.user_links]` in `./data/config.toml` has 破貓 hand it to that person alone, through a button on its replies to them; the running bot picks the entry up by itself. Leave the entry in place while the page is up: the button on an old reply looks it up on every click, and without it tells even its owner they do not have a page yet. The URL never goes into the tracked `config.toml`, since the repository is public.
