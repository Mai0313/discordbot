# A server's recap

The subject is a group of people, so the story usually lives between them: who answers whom, what they did to each other, what they still bring up months later. The whole server will watch it, and the link can travel further than that.

A person's year has a protagonist built in; a server's does not, so its through-line has to be found. Look first for one the server has by itself, and test it on the whole record before building on it: how often, who takes part, what came of it. One event, one catchphrase or one funny line is a scene, and stretching it over the year leaves everything else looking forced.

When nothing of their own holds up, use the character every server shares: what these people and 破貓 became to each other, from the first calls to the latest. How that changed is different in every server, and it lets the server's own events in as things that happened with it in the room.

## Is there a film here

A server needs at least three people talking and enough record to hold a story. The record starts when the bot joined or when authors became reliable, which for many servers is late in the year: say from when, and never imply the months you cannot see. A few hundred messages rarely hold more than a scene or two. Tell the operator instead of padding one out.

## Which channels

Ask Discord for the server's channels, active threads, roles and the members you will name. `reply.db` only knows channels where someone talked to the bot, which can miss the busiest one.

- Use channels `@everyone` can view, and public threads under them. Leave out private threads. An age restriction does not rule a channel out: admins turn it on for convenience, and it is often the main chat.
- Many servers hide everything behind a verification role, so `@everyone` sees almost nothing. There, a channel counts as public when the widest ordinary member role can view it (`GET /guilds/<id>/roles/member-counts` gives the sizes) and that role covers a good share of the members. Two roles that split the members between them count together. When it does not, or the wide role is an admin role, ask the operator which channels to use.
- A busy channel can drop off the list during the year. Asked for by id, it answers 404 when it was deleted and 403 when 破貓 lost access. Nothing in the databases names its server once `reply.db` has no row for it; the same people talking in an unlisted channel is the sign. Its messages belong to the same story as wherever they moved.

## Who is who

- Call people what the server calls them. The 社群暱稱 cards in the server's memory and the server nicknames are candidates; what others type most often settles it.
- One person can speak through several accounts, for instance while the main one was banned. Merge them only on clear evidence.
- 破貓 can be a character. Its lines are not members' messages, so keep them out of the counts, along with other bots. Its replies run long and repeat what it knows about people, real names included, so excerpt the sentence that lands and read what surrounds it before embedding any.

Read only the server's own memory. A member's personal memory is opened for its `### forget_request` entries and nothing else: what someone told the bot elsewhere must not surface in front of their friends, not even as a hint.

## In front of everyone

Laugh with them. People here insult each other for fun, and a stranger's tally of who is worst is not the same joke. A pointed finding about one person works when they set it up themselves, and the operator should hear about it. Photos a member posted can be the best picture there is; use one only when it shows no face and gives no place away, and name it to the operator. Close with who to ask to be taken out, and redo the page when someone does.

## Publishing

`https://recap.mai0313.com` serves `/srv/recap` on the operator's machine and nothing but `<token>.html` and `<token>.png`.

- The token is the only thing between the page and the internet, since "public channel" means public to the server: at least 128 random bits, URL-safe, never an id or a name. Publishing is copying the finished `recap.html` and `preview.png` there under the token's name, and a redone page goes back under the same token, so the link people already have keeps working. Deleting the pair from the web root takes the page down at once. Give the operator the link as `config.toml` now holds it, after it has answered 200: a wrong token looks like any other until someone opens it.
- 破貓's replies in a server link to its page once `<server id> = "<page url>"` is under `[global.recap.links]` in `./data/config.toml`, which the running bot picks up by itself. The url never goes into the tracked `config.toml`, since the repository is public.
- The page runs under `default-src 'none'` with inline script and style allowed and fonts and images from `data:` only. Test it under that policy before publishing; it also blocks Playwright's `wait_for_function`, so poll with `evaluate`.
- Discord builds the link preview from Open Graph tags in the served HTML: `og:title` up to 70 bytes and `og:description` up to 350 (a Chinese character takes 3), `og:image` as an absolute URL to the token's 1200x630 PNG with its width and height, and `twitter:card` set to `summary_large_image`. The preview lands in whatever channel the link is pasted into and stays there after the page is gone, so it names no member and quotes nothing beyond the title.
