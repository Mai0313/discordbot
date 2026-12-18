"""Tests for the cog that auto-expands Threads links pasted into a channel.

The downloader is stubbed at `downloader_factory`, so nothing here touches the network or the
parser: what these cover is the cog's own decisions — when it fires, what it renders, and what
a reader sees when the post cannot be read.
"""

from __future__ import annotations

import re
from typing import TYPE_CHECKING, cast
import asyncio
from pathlib import Path
from datetime import UTC, datetime

from discordbot.cogs.parse_threads import cog as parse_threads
from discordbot.utils.expansion_cog import VIDEO_HINT, omitted_images_note
from discordbot.utils.discord_embeds import embed_text_length
from discordbot.cogs.parse_threads.cog import ThreadsCogs
from discordbot.services.platforms.threads import ThreadsOutput
from discordbot.utils.expansion_placeholder import (
    EXPANSION_DONE_EMOJI,
    EXPANSION_FAILED_EMOJI,
    EXPANSION_UNREADABLE_EMOJI,
    EXPANSION_RETRY_LATER_EMOJI,
)

from tests.helpers.casting import as_message
from tests.helpers.link_sources import (
    THREADS_STUB_COMMENT_TEXT,
    ThreadsDownloaderStub,
    guild_message,
    hosting_planner,
    serve_card_images,
)
from tests.helpers.discord_mocks import (
    FakeDiscordMessage,
    stub_bot,
    expansion_payload,
    placeholder_withdrawn,
)
from tests.helpers.logfire_capture import capture_logs

if TYPE_CHECKING:
    import pytest
    from nextcord import Embed

_URL = "https://www.threads.net/@alice/post/abc"


def _cog() -> ThreadsCogs:
    """Builds the cog on a stub bot."""
    return ThreadsCogs(bot=stub_bot())


def _wire_threads(cog: ThreadsCogs, downloader: ThreadsDownloaderStub) -> ThreadsDownloaderStub:
    """Points the cog's per-invocation factory at one stub, which every invocation then reads."""
    cog.__dict__["downloader_factory"] = downloader.factory
    return downloader


def _thread_output(  # noqa: PLR0913 -- one knob per ThreadsOutput field the embeds render
    text: str = "hello",
    image_urls: list[str] | None = None,
    video_paths: list[Path] | None = None,
    video_urls: list[str] | None = None,
    author_name: str = "alice",
    quoted: ThreadsOutput | None = None,
    quoted_unavailable: bool = False,
) -> ThreadsOutput:
    """Builds a parsed Threads output fixture."""
    return ThreadsOutput(
        text=text,
        url=f"https://www.threads.net/@{author_name}/post/abc",
        image_urls=image_urls or [],
        video_urls=video_urls or [],
        video_paths=video_paths or [],
        author_name=author_name,
        author_icon_url="https://example.test/avatar.png",
        like_count=1,
        comment_count=2,
        repost_count=3,
        quote_count=4,
        share_count=5,
        taken_at=datetime(2026, 1, 1, tzinfo=UTC),
        quoted=quoted,
        quoted_unavailable=quoted_unavailable,
    )


def _long_threads_chain() -> list[ThreadsOutput]:
    """Builds the measured worst-case chain that crosses the message-wide embed limit."""
    chain: list[ThreadsOutput] = []
    for index in range(10):
        prefix = f"post-{index}-"
        post = _thread_output(
            text=prefix + "x" * (500 - len(prefix)),
            author_name=(f"user-{index}-" + "a" * 30)[:30],
            video_urls=([] if index == 9 else [f"https://example.test/video-{index}.mp4"]),
        )
        post.like_count = 9_999_999
        post.comment_count = 9_999_999
        post.repost_count = 9_999_999
        post.quote_count = 9_999_999
        post.share_count = 9_999_999
        chain.append(post)
    return chain


async def test_threads_cog_builds_embeds_and_handles_messages(tmp_path: Path) -> None:
    """Verifies Threads embed building, and that a delivered expansion carries its files."""
    cog = _cog()
    video_file = tmp_path / "clip.mp4"
    video_file.write_bytes(data=b"123")

    parent = _thread_output(text="parent", video_urls=["https://example.test/video.mp4"])
    target = _thread_output(
        image_urls=["https://example.test/1.png", "https://example.test/2.png"]
    )
    embeds = cog._build_embeds(results=[parent, target])
    assert len(embeds) == 3
    first_description = embeds[0].description
    assert first_description is not None
    assert VIDEO_HINT.format(url=parent.url) in first_description

    no_match = FakeDiscordMessage(content="hello")
    await cog.on_message(message=as_message(fake=no_match))
    assert no_match.reactions == []

    success_message = guild_message(content=_URL)
    _wire_threads(
        cog=cog,
        downloader=ThreadsDownloaderStub(
            results=[_thread_output(video_paths=[video_file], image_urls=[])]
        ),
    )
    await cog.on_message(message=as_message(fake=success_message))
    assert success_message.suppressed
    delivered = expansion_payload(message=success_message)
    # By name: the embed spacer rides as a file too, so a bare non-empty check would pass a card
    # that lost its clip.
    assert "clip.mp4" in [file.filename for file in delivered["files"]]
    assert success_message.reactions[-1] == EXPANSION_DONE_EMOJI
    # The parse carries the comments too, but the expansion shows the chain only: the 10-embed
    # cap belongs to the linked post, and a comment would push its own images out.
    assert all(
        THREADS_STUB_COMMENT_TEXT not in (embed.description or "") for embed in delivered["embeds"]
    )


async def test_threads_cog_takes_the_scratch_dir_of_a_walk_it_gave_up_on(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A timed-out expansion leaves nothing behind, without waiting for the walk.

    The `requests` calls under `parse` are per-read only, so a slow-drip CDN can hold one paste
    open indefinitely; the bound is what stops it. `asyncio.to_thread` cannot cancel the walk,
    so it is the scratch directory going away that both deletes what it wrote and fails its next
    write.

    The mark is the retryable one rather than the cross, which is the shared vocabulary every
    expansion cog answers with: the post is fine and the same link works later.
    """
    monkeypatch.setattr(target=parse_threads, name="THREADS_EXPAND_TIMEOUT_SECONDS", value=0.05)
    cog = _cog()
    downloader = _wire_threads(
        cog=cog, downloader=ThreadsDownloaderStub(results=[], parse_delay_seconds=0.3)
    )

    message = guild_message(content=_URL)
    await cog.on_message(message=as_message(fake=message))

    assert message.reactions[-1] == EXPANSION_RETRY_LATER_EMOJI
    scratch = Path(downloader.output_folders[0])
    assert not await asyncio.to_thread(scratch.exists)
    # The abandoned walk runs on past the give-up and writes where it was told to; what it
    # produces has to be gone with the directory rather than stranded in the system temp dir.
    assert await asyncio.to_thread(downloader.finished.wait, 5.0)
    wrote = downloader.wrote
    assert wrote is not None
    assert not await asyncio.to_thread(wrote.exists)
    assert not await asyncio.to_thread(scratch.exists)


async def test_threads_cog_trims_long_chain_to_the_message_wide_embed_limit() -> None:
    """Far ancestors are removed before a total over 6000 can make Discord reject the reply."""
    cog = _cog()

    embeds = cog._build_embeds(results=_long_threads_chain())

    assert sum(embed_text_length(embed=embed) for embed in embeds) <= 6000
    authors = [cast("str", embed.author.name) for embed in embeds if embed.author]
    assert authors[-1].startswith("user-9-")
    assert any(author.startswith("user-8-") for author in authors)
    assert not any(author.startswith("user-0-") for author in authors)
    # What was left behind is stated on the target's own card rather than in a follow-up reply.
    target_embed = next(embed for embed in embeds if authors[-1] == (embed.author.name or ""))
    omitted = len(_long_threads_chain()) - len(authors)
    (note,) = parse_threads._remainder_notes(omitted_posts=omitted, omitted_images=0)
    assert note in cast("str", target_embed.footer.text)


async def test_threads_cog_keeps_the_target_quote_and_nearest_ancestor() -> None:
    """The quote shares the target's card, so it costs the farthest ancestor, not the nearest."""
    cog = _cog()
    root = _thread_output(text="root-" + "r" * 1095, author_name="root")
    parent = _thread_output(text="parent-" + "p" * 1093, author_name="parent")
    target = _thread_output(text="target-" + "t" * 2193, author_name="target")
    target.quoted = _thread_output(
        text="quoted-" + "q" * 2193,
        author_name="quoted",
        image_urls=["https://example.test/quoted-1.png", "https://example.test/quoted-2.png"],
    )

    embeds = cog._build_embeds(results=[root, parent, target])

    assert sum(embed_text_length(embed=embed) for embed in embeds) <= 6000
    assert [embed.author.name for embed in embeds if embed.author] == ["parent", "target"]
    assert "quoted-" in cast("str", embeds[1].description)
    assert [embed.image.url for embed in embeds[2:]] == target.quoted.image_urls


async def test_threads_cog_drops_an_over_budget_post_with_its_gallery() -> None:
    """An ancestor that cannot fit does not leave its image-only embeds detached from their text."""
    cog = _cog()
    root = _thread_output(
        text="r" * 3000,
        author_name="root",
        image_urls=[f"https://example.test/root-{index}.png" for index in range(4)],
    )
    target = _thread_output(text="t" * 3500, author_name="target")

    embeds = cog._build_embeds(results=[root, target])

    assert sum(embed_text_length(embed=embed) for embed in embeds) <= 6000
    assert [embed.author.name for embed in embeds if embed.author] == ["target"]
    assert all(not embed.image for embed in embeds)
    (note,) = parse_threads._remainder_notes(omitted_posts=1, omitted_images=0)
    assert note in cast("str", embeds[-1].footer.text)


async def test_threads_cog_counts_astral_emoji_as_utf16_units() -> None:
    """Emoji-heavy posts stay safe even if Discord interprets characters as UTF-16 units."""
    cog = _cog()
    chain = [_thread_output(text="😀" * 500, author_name=f"user-{index}") for index in range(10)]

    embeds = cog._build_embeds(results=chain)

    assert len(embeds) < len(chain)
    assert sum(embed_text_length(embed=embed) for embed in embeds) <= 6000
    assert [embed.author.name for embed in embeds if embed.author] == [
        "user-5",
        "user-6",
        "user-7",
        "user-8",
        "user-9",
    ]


async def test_threads_cog_delivers_a_trimmed_chain_in_one_message() -> None:
    """An overflow is one card that says what it left out, never a second reply.

    A follow-up reply lands wherever the channel has got to, several messages below the
    embeds it describes, which is exactly what the placeholder exists to prevent.
    """
    cog = _cog()
    _wire_threads(cog=cog, downloader=ThreadsDownloaderStub(results=_long_threads_chain()))
    message = guild_message(content=_URL)

    await cog.on_message(message=as_message(fake=message))

    assert len(message.replies) == 1  # the placeholder the card was edited onto, and nothing else
    embeds = expansion_payload(message=message)["embeds"]
    assert sum(embed_text_length(embed=embed) for embed in embeds) <= 6000
    shown = sum(1 for embed in embeds if embed.author)
    (note,) = parse_threads._remainder_notes(
        omitted_posts=len(_long_threads_chain()) - shown, omitted_images=0
    )
    assert note in cast("str", embeds[-1].footer.text)
    assert message.reactions[-1] == EXPANSION_DONE_EMOJI


async def test_threads_cog_states_the_images_the_embed_cap_left_behind() -> None:
    """Ten slots is the whole budget, so a bigger carousel is trimmed and counted."""
    cog = _cog()
    target = _thread_output(
        image_urls=[f"https://example.test/image-{index}.png" for index in range(15)]
    )

    embeds = cog._build_embeds(results=[target])

    assert len(embeds) == 10
    assert omitted_images_note(count=5) in cast("str", embeds[0].footer.text)


async def test_threads_cog_logs_a_failed_step_with_its_own_cause(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A step failing after the read withdraws the placeholder and is logged as what it was."""
    cog = _cog()
    _wire_threads(
        cog=cog, downloader=ThreadsDownloaderStub(results=[_thread_output(text="貼文內容")])
    )
    message = guild_message(content=_URL)
    errors = capture_logs(monkeypatch, level="error")

    def exploding_plan(results: list[ThreadsOutput]) -> list[Embed]:
        del results
        raise RuntimeError("the embed plan blew up")

    cog._build_embeds = exploding_plan
    await cog.on_message(message=as_message(fake=message))

    assert placeholder_withdrawn(message=message)
    assert message.reactions[-1] == EXPANSION_FAILED_EMOJI
    assert any(
        fields.get("error_type") == "RuntimeError" and fields.get("message_id") == message.id
        for _text, fields in errors
    )


async def test_threads_cog_shows_the_post_a_quote_post_quotes() -> None:
    """The quoted post is a blockquote above the quote post's own words, as Threads shows them.

    Each line is quoted on its own: `>>>` would swallow the quoting post's text as well.
    """
    cog = _cog()
    quoted = _thread_output(
        text="the original\nargument",
        author_name="bob",
        video_urls=["https://example.test/quoted.mp4"],
    )
    target = _thread_output(text="這根本是胡說", image_urls=["https://example.test/1.png"])
    target.quoted = quoted

    embeds = cog._build_embeds(results=[target])

    assert len(embeds) == 1
    assert embeds[0].description == (
        f"> [@bob]({quoted.url})\n"
        "> the original\n"
        "> argument\n"
        # Its clip is never downloaded, so it is linked from inside the quote.
        f"> {VIDEO_HINT.strip().format(url=quoted.url)}\n\n"
        "這根本是胡說"
    )


async def test_threads_cog_keeps_the_commentary_beside_a_quoted_gallery() -> None:
    """The shape that motivated this: one line over someone else's ten-image carousel.

    Letting the gallery compete freely for the 10-embed cap drops the commentary that owns the
    message, which would leave the reader the same fragment showing the quoted post exists to fix.
    """
    cog = _cog()
    quoted = _thread_output(
        text="the subject",
        author_name="bob",
        image_urls=[f"https://example.test/{index}.png" for index in range(10)],
    )
    target = _thread_output(text="一句話評論")
    target.quoted = quoted

    embeds = cog._build_embeds(results=[target])

    assert len(embeds) == 10
    assert embeds[0].description == f"> [@bob]({quoted.url})\n> the subject\n\n一句話評論"
    # The quoted images follow under the quoted post's URL, off the chain's greyscale.
    assert embeds[1].colour == parse_threads._QUOTED_POST_COLOR
    assert [embed.url for embed in embeds[1:]] == [quoted.url] * 9
    # Nine of the quoted post's ten images fit; the tenth loses to the commentary, not the reverse.
    assert [embed.image.url for embed in embeds[1:]] == quoted.image_urls[:9]


async def test_threads_cog_links_the_quoted_images_the_target_left_no_room_for() -> None:
    """A target whose own carousel fills the card still says its quote had images, and where."""
    cog = _cog()
    quoted = _thread_output(
        text="the subject", author_name="bob", image_urls=["https://example.test/q.png"]
    )
    target = _thread_output(
        text="ten of mine", image_urls=[f"https://example.test/{index}.png" for index in range(10)]
    )
    target.quoted = quoted

    embeds = cog._build_embeds(results=[target])

    assert len(embeds) == 10
    assert all(embed.url == target.url for embed in embeds)
    assert f"> 🖼️ [1 張圖片]({quoted.url})" in cast("str", embeds[0].description)


async def test_threads_cog_notes_a_quoted_post_that_is_gone() -> None:
    """A gone quoted post has nothing to show, so a quote line says so where it would have been."""
    cog = _cog()
    target = _thread_output(text="回應一下")
    target.quoted_unavailable = True

    embeds = cog._build_embeds(results=[target])

    assert len(embeds) == 1
    assert embeds[0].description == f"{parse_threads._QUOTED_UNAVAILABLE_LINE}\n\n回應一下"


async def test_threads_cog_gives_the_targets_quoted_images_before_an_ancestors() -> None:
    """The quoted gallery is about the linked post, so an ancestor's carousel yields to it."""
    cog = _cog()
    ancestor = _thread_output(
        text="ancestor",
        author_name="root",
        image_urls=[f"https://example.test/{index}.png" for index in range(10)],
    )
    target = _thread_output(text="commentary")
    target.quoted = _thread_output(
        text="the post being argued with",
        author_name="bob",
        image_urls=[f"https://example.test/bob-{index}.png" for index in range(3)],
    )

    embeds = cog._build_embeds(results=[ancestor, target])

    assert len(embeds) == 10
    assert sum(1 for embed in embeds if embed.url == ancestor.url and embed.image) == 6
    assert sum(1 for embed in embeds if embed.url == target.quoted.url) == 3


async def test_threads_cog_quotes_inside_an_ancestor_too() -> None:
    """An ancestor's quote is a blockquote in its own card, its images one link rather than embeds.

    Without it, an ancestor that is a quote post reads as an answer to nothing.
    """
    cog = _cog()
    quoted = _thread_output(
        text="Hatred is a core value of fandom.",
        author_name="bob",
        image_urls=[f"https://example.test/{index}.png" for index in range(3)],
        video_urls=["https://example.test/quoted.mp4"],
    )
    root = _thread_output(text="Bro go start a family", author_name="root", quoted=quoted)
    parent = _thread_output(text="parent commentary", author_name="parent")
    parent.quoted_unavailable = True

    embeds = cog._build_embeds(results=[root, parent, _thread_output(text="target")])

    assert len(embeds) == 3
    assert embeds[0].description == (
        f"> [@bob]({quoted.url})\n"
        "> Hatred is a core value of fandom.\n"
        f"> 🖼️ [3 張圖片]({quoted.url})\n"
        f"> {VIDEO_HINT.strip().format(url=quoted.url)}\n\n"
        "Bro go start a family"
    )
    assert all(not embed.image for embed in embeds)
    assert embeds[1].description == (
        f"{parse_threads._QUOTED_UNAVAILABLE_LINE}\n\nparent commentary"
    )


async def test_threads_cog_refuses_a_quote_post_over_the_description_limit() -> None:
    """The quote and the quoting post share one description, so the 4096 limit counts both.

    The user-visible outcome of that overflow is the ⚠️ skip, never the ❌ a 400 would give.
    """
    cog = _cog()
    target = _thread_output(text="t" * 2100)
    target.quoted = _thread_output(text="q" * 2100, author_name="bob")
    _wire_threads(cog=cog, downloader=ThreadsDownloaderStub(results=[target]))

    message = guild_message(content=_URL)
    await cog.on_message(message=as_message(fake=message))

    assert message.reactions[-1] == EXPANSION_UNREADABLE_EMOJI
    assert placeholder_withdrawn(message=message)


async def test_threads_cog_hosts_oversized_video(tmp_path: Path) -> None:
    """A Threads video too big to attach is hosted as a URL instead of a ⚠️ refusal."""
    cog = _cog()
    (tmp_path / "serve").mkdir()  # pre-existing host mount; the bot never creates the serve dir
    cog.media_delivery = hosting_planner(serve_dir=tmp_path / "serve")
    video_file = tmp_path / "clip.mp4"
    video_file.write_bytes(data=b"123")

    # The 1 MiB envelope margin alone overshoots this ceiling, so no combined body ever fits
    # and even a 3-byte video is peeled out to a hosted URL.
    message = guild_message(content=_URL, filesize_limit=4)
    _wire_threads(
        cog=cog,
        downloader=ThreadsDownloaderStub(
            results=[_thread_output(video_paths=[video_file], image_urls=[])]
        ),
    )

    await cog.on_message(message=as_message(fake=message))

    # The video was hosted (its URL rides the reply content) and moved out of the temp dir.
    content = expansion_payload(message=message).get("content") or ""
    assert any(line.startswith("https://media.test/") for line in content.splitlines())
    assert not video_file.exists()
    assert message.reactions[-1] == EXPANSION_DONE_EMOJI


async def test_threads_cog_mixes_native_and_hosted_videos(tmp_path: Path) -> None:
    """A post with one small and one oversize video attaches the small and links only the big one."""
    cog = _cog()
    (tmp_path / "serve").mkdir()  # pre-existing host mount; the bot never creates the serve dir
    cog.media_delivery = hosting_planner(serve_dir=tmp_path / "serve")
    small = tmp_path / "small.mp4"
    small.write_bytes(data=b"0" * 100)
    big = tmp_path / "big.mp4"
    big.write_bytes(data=b"0" * (2 * 1024 * 1024))

    # The ceiling clears the small clip plus the 1 MiB envelope margin but not the 2 MiB clip,
    # so only the big one is peeled to a hosted URL while the small one attaches natively.
    message = guild_message(content=_URL, filesize_limit=1024 * 1024 + 200)
    _wire_threads(
        cog=cog,
        downloader=ThreadsDownloaderStub(
            results=[_thread_output(video_paths=[small, big], image_urls=[])]
        ),
    )

    await cog.on_message(message=as_message(fake=message))

    delivered = expansion_payload(message=message)
    content = delivered.get("content") or ""
    hosted = [line for line in content.splitlines() if line.startswith("https://media.test/")]
    assert len(hosted) == 1  # only the oversize clip was linked
    assert big.exists() is False  # the big clip was moved into the serve dir
    assert small.exists() is True  # the small clip stayed on disk to attach natively
    assert "small.mp4" in [file.filename for file in delivered["files"]]
    assert message.reactions[-1] == EXPANSION_DONE_EMOJI


async def test_threads_cog_refuses_oversized_video_when_hosting_off(tmp_path: Path) -> None:
    """With hosting off, an oversize Threads video refuses the whole post with a ⚠️."""
    cog = _cog()
    video_file = tmp_path / "clip.mp4"
    video_file.write_bytes(data=b"123")

    message = guild_message(content=_URL, filesize_limit=4)  # tiny ceiling -> video oversize
    _wire_threads(
        cog=cog,
        downloader=ThreadsDownloaderStub(
            results=[_thread_output(video_paths=[video_file], image_urls=[])]
        ),
    )

    await cog.on_message(message=as_message(fake=message))

    # No host available + oversize -> whole-post ⚠️ refusal, no reply, and the file is left in place.
    assert message.reactions[-1] == EXPANSION_UNREADABLE_EMOJI
    assert placeholder_withdrawn(message=message)
    assert video_file.exists() is True


async def test_threads_cog_delivers_the_clips_one_message_can_attach(tmp_path: Path) -> None:
    """A post with more clips than one message attaches shows the first ten and counts the rest.

    The clip past the cap was never offered to the host, so it is not a hosting failure: not a
    ⚠️ refusal, and not a hosted link.
    """
    cog = _cog()
    serve = tmp_path / "serve"
    serve.mkdir()  # pre-existing host mount; the bot never creates the serve dir
    cog.media_delivery = hosting_planner(serve_dir=serve)
    clips = [tmp_path / f"clip{index}.mp4" for index in range(11)]
    for clip in clips:
        clip.write_bytes(data=b"0" * 10)
    _wire_threads(
        cog=cog, downloader=ThreadsDownloaderStub(results=[_thread_output(video_paths=clips)])
    )
    message = guild_message(content=_URL)

    await cog.on_message(message=as_message(fake=message))

    assert message.reactions[-1] == EXPANSION_DONE_EMOJI
    delivered = expansion_payload(message=message)
    assert [file.filename for file in delivered["files"]] == [clip.name for clip in clips[:10]]
    content = delivered["content"]
    assert content is not None
    assert "1" in re.findall(r"\d+", content)
    assert "https://" not in content
    assert list(serve.iterdir()) == []


async def test_threads_cog_sends_no_author_icon_for_an_author_without_a_picture() -> None:
    """An author Threads serves without a picture gets no icon, rather than an empty icon URL."""
    cog = _cog()
    parent = _thread_output(text="parent", author_name="parent")
    target = _thread_output(text="target", author_name="target")
    target.author_icon_url = ""
    _wire_threads(cog=cog, downloader=ThreadsDownloaderStub(results=[parent, target]))
    message = guild_message(content=_URL)

    await cog.on_message(message=as_message(fake=message))

    authors = [embed.to_dict()["author"] for embed in expansion_payload(message=message)["embeds"]]
    assert [author.get("icon_url") for author in authors] == [
        "https://example.test/avatar.png",
        None,
    ]


async def test_threads_card_images_take_only_the_room_the_video_leaves(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The images are fitted after the target's clip, so they never cost the card its video.

    Fitted against the whole ceiling instead, both would ride beside the clip and the combined
    body would overshoot what Discord accepts.
    """
    serve_card_images(monkeypatch=monkeypatch, size=40)
    cog = _cog()
    video_file = tmp_path / "clip.mp4"
    video_file.write_bytes(data=b"0" * 100)
    images = ["https://example.test/1.png", "https://example.test/2.png"]
    # Room for the clip, the 1 MiB envelope margin and one 40-byte image, but not two.
    message = guild_message(content=_URL, filesize_limit=1024 * 1024 + 100 + 60)
    _wire_threads(
        cog=cog,
        downloader=ThreadsDownloaderStub(
            results=[_thread_output(video_paths=[video_file], image_urls=images)]
        ),
    )

    await cog.on_message(message=as_message(fake=message))

    delivered = expansion_payload(message=message)
    assert "clip.mp4" in [file.filename for file in delivered["files"]]
    shown = [embed.image.url for embed in delivered["embeds"] if embed.image.url]
    assert sorted(url.startswith("attachment://") for url in shown) == [False, True]


async def test_threads_card_past_the_attachment_cap_leaves_the_root_linked(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """With the clip taking one of Discord's ten attachments, the image left linked is the root's.

    The card lists the chain root first, so fitting images in that order would leave the linked
    post's own image as the one Discord may fail to fetch.
    """
    serve_card_images(monkeypatch=monkeypatch)
    cog = _cog()
    video_file = tmp_path / "clip.mp4"
    video_file.write_bytes(data=b"0" * 100)
    chain = [
        _thread_output(text=f"post {index}", image_urls=[f"https://example.test/{index}.png"])
        for index in range(9)
    ]
    chain.append(
        _thread_output(
            text="the linked post",
            image_urls=["https://example.test/target.png"],
            video_paths=[video_file],
        )
    )
    message = guild_message(content=_URL)
    _wire_threads(cog=cog, downloader=ThreadsDownloaderStub(results=chain))

    await cog.on_message(message=as_message(fake=message))

    embeds = expansion_payload(message=message)["embeds"]
    assert len(embeds) == 10
    assert embeds[0].image.url == "https://example.test/0.png"
    assert all((embed.image.url or "").startswith("attachment://") for embed in embeds[1:])


async def test_threads_cog_honors_attach_files_permission_for_videos(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """When `Attach Files` is denied, videos host if enabled or refuse cleanly without uploading."""
    monkeypatch.setattr(
        "discordbot.cogs.parse_threads.cog.target_allows_file_uploads", lambda target: False
    )
    clip_off = tmp_path / "clip_off.mp4"
    clip_off.write_bytes(data=b"123")
    cog_off = _cog()
    _wire_threads(
        cog=cog_off,
        downloader=ThreadsDownloaderStub(results=[_thread_output(video_paths=[clip_off])]),
    )
    denied_off = guild_message(content=_URL)
    await cog_off.on_message(message=as_message(fake=denied_off))
    assert denied_off.reactions[-1] == EXPANSION_UNREADABLE_EMOJI
    assert placeholder_withdrawn(message=denied_off)

    clip_on = tmp_path / "clip_on.mp4"
    clip_on.write_bytes(data=b"123")
    cog_on = _cog()
    serve = tmp_path / "serve"
    serve.mkdir()
    cog_on.media_delivery = hosting_planner(serve_dir=serve)
    _wire_threads(
        cog=cog_on,
        downloader=ThreadsDownloaderStub(results=[_thread_output(video_paths=[clip_on])]),
    )
    denied_on = guild_message(content=_URL)
    await cog_on.on_message(message=as_message(fake=denied_on))
    delivered = expansion_payload(message=denied_on)
    content = delivered.get("content") or ""
    assert any(line.startswith("https://media.test/") for line in content.splitlines())
    assert "clip_on.mp4" not in [file.filename for file in delivered.get("files", [])]
    assert denied_on.reactions[-1] == EXPANSION_DONE_EMOJI
