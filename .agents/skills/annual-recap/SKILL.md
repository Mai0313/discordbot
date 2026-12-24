---
name: annual-recap
description: >-
  Make a year-in-review web page for one Discord server or one user of this bot: a single self-contained HTML file that plays like a short film, directed from their real messages and stored memory. Use when the operator wants a recap made, redone, checked or put online for a server, a person or a batch of either, including a request that only names a server or a user and asks for its year. Not for usage statistics or operational health.
---

# Annual recap

You are the director, and before that the reporter. A recap is a short documentary about one server or one person, told with things they actually said. What it is about, how it is told, how many scenes it has and what they look like are your decisions, made for this subject. This file holds only the bar it is judged by and the facts you could not work out alone.

When the operator asks who should get one, rank servers or people by how often they called 破貓 in the last month or two, and cut where the counts drop. How long the record is, how channels are set up and how promising someone looks are not the test.

Before touching data, read [references/data.md](references/data.md), then the reference for your subject:

- a server: [references/server.md](references/server.md)
- a person: [references/personal.md](references/personal.md)

## The bar

- **It is about something.** One question, turn or running joke opens it, drives it and is settled by the end. Every scene moves it along: when a scene could be taken out and the ending would mean the same, take it out, however good it is alone. A string of good moments leaves the viewer asking what the point was. A number appears where it answers that question. A tour of statistics is not a recap.
- **It could only be theirs.** If another server's names could be swapped in and the page still worked, it is not finished. This holds for the pictures as much as the words: show what happened, not a chart that would suit anyone.
- **It needs no homework.** Members have forgotten most of the year, and some viewers were never there. The title and every heading make sense by themselves and cannot be taken for bigger news than they are, and an in-joke gets one line of explanation where it appears.
- **The words are theirs.** Every quote is pulled from the database by message id when the page is built, never retyped, and shows who said it and when. A gap in a shortened quote is marked with ⋯. Read what surrounds it first: a game term or a typo can turn a line into its opposite, and a text someone pasted is not their own words. Narration is short, never looks like a quote, and claims nothing the data does not show, motives included.
- **It plays like a film.** The viewer follows a story from the first scene to the last, and moving on is all it asks of them. No options to pick, questions to answer or small games to pass: they stop the story and change nothing in it. A touch belongs only where it shows something watching cannot, and the story goes on just the same without it. On a phone and on a desktop it should feel made for this story by someone with taste.

## Where weak ones come from

They fail in the reading, before any design. Counts tell you where to look, not what happened, so spend your effort in the conversations until you can say in one sentence what this year was about. The sentence comes from what happened, never from a label: a server's or channel's name, a role or a nickname is where people happened to talk, and a theme taken from one bends the rest of the year to fit it. Leads that have paid off: minutes when several people laughed at once (custom emoji and GIFs count), what they pinned, the day the crowd or the volume changed, a promise and what became of it, someone contradicting themselves months later, a word only these people use, one line posted by several of them, the names they gave themselves.

They also stop at the first cut. Render every scene at phone and desktop size, with motion on as well as reduced, since a cut-off title or a picture that moves by itself shows only then. Look at it as a viewer, and cut or reshoot whatever is dull, generic or already seen in another recap. Then give the finished page, and nothing else, to a reader who saw none of your research, and ask what it was about, where they were bored, where they were lost, and what they would not want said about them. A reader who cannot open the page gets every scene as a screenshot, in order. When their answer to the first is not your sentence, the page is not finished. After real changes, find a new reader; the last one already knows the story.

Finished recaps are in `data/recaps/<year>/`. Open a couple before starting: they set the level, and each page carries its own code to learn technique from. Several from 2026 stop to offer choices or small games; that part is not to be repeated. Making this one resemble them is the failure, not the goal.

## What always holds

- Databases are read-only, Discord is only read, and no model or media API is called.
- All the work happens in a temporary directory: scripts, message dumps, fonts, drafts and screenshots stay there and go with it. Only the finished page comes back, as `data/recaps/<year>/<server|user>-<id>/recap.html`, plus `preview.png` once it is published. It holds everything it needs, so a later change, such as taking someone out, is made to the page itself. Nothing under `data/` is ever committed.
- The page is one HTML file that works from disk: fonts, images and data inside it, no outside requests, sound only after a click, usable with reduced motion.
- Whoever has the file can read all of it, shown or not. Embed as text only the lines you have read and chosen; any other mark carries at most a time and a speaker.
- Check everyone you quote or describe against the `### forget_request` entries in their own memory folder, in every compartment, and silently leave out what matches. Many entries are only the bot replacing a fact that moved on or that it had wrong, which the messages around the entry show; those rule out the stale fact, not a topic the person kept raising in the open afterwards. A personal forget never reaches server memory, so a server's memory can still state what a member asked to be forgotten.
- `messages.db` keeps what people deleted later. Ask Discord whether a message still exists and still says the same when you choose it, before a scene is built on it, and again before finishing; drop the ones that do not. Lines from a channel that was deleted or closed to 破貓 cannot be checked, so name them to the operator.
- A private fact about a named person (health, family, money, work, sex, contact details, where someone will be and when) or a slur stays out, and so does a real name the server does not use. When a strong moment rests on one, keep the moment and leave the fact out.
- When someone wrote about hurting themselves, the page does not touch on it and uses nothing from those days, and you tell the operator plainly, with what was said and how they have been since. It must not stay buried in the making of a recap.
- Nothing on the page shows that someone is a child: no age, school, bedtime or parent, even when they said it in the open.
- No fortune-telling of any kind: no luck, horoscopes or almanac.
- Making a recap and publishing it are separate. Publish only when the operator says so.

When it is done, tell the operator where it is, what it turned out to be about, and which lines or people to look at before anyone else sees it.
