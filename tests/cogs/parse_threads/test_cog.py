"""Tests for the cog that auto-expands Threads links pasted into a channel.

The downloader is stubbed at `downloader_factory`, so nothing here touches the network or the
parser: what these cover is the cog's own decisions — when it fires, what it renders, and what
a reader sees when the post cannot be read.
"""

from __future__ import annotations

import re
from typing import TYPE_CHECKING
import asyncio
from pathlib import Path
from datetime import UTC, datetime

from nextcord.components import Component, Container

from discordbot.cogs.parse_threads import cog as parse_threads
from discordbot.utils.expansion_cog import (
    VIDEO_HINT,
    DISCORD_V2_TEXT_LIMIT,
    DISCORD_V2_COMPONENT_LIMIT,
    v2_text_length,
    v2_component_count,
    omitted_images_note,
)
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
    component_texts,
    hosting_planner,
    nested_containers,
    serve_card_images,
    component_media_urls,
    component_thumbnails,
    expansion_components,
    component_link_buttons,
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

_URL = "https://www.threads.net/@alice/post/abc"


def _cog() -> ThreadsCogs:
    """Builds the cog on a stub bot."""
    return ThreadsCogs(bot=stub_bot())


def _wire_threads(cog: ThreadsCogs, downloader: ThreadsDownloaderStub) -> ThreadsDownloaderStub:
    """Points the cog's per-invocation factory at one stub, which every invocation then reads."""
    cog.__dict__["downloader_factory"] = downloader.factory
    return downloader


def _thread_output(  # noqa: PLR0913 -- one knob per ThreadsOutput field the V2 card renders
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
    """Builds a worst-case chain that crosses the 4,000-char message-wide V2 limit."""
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


async def test_threads_cog_builds_components_and_handles_messages(tmp_path: Path) -> None:
    """Verifies Threads V2 card building, and that a delivered expansion carries its files."""
    cog = _cog()
    video_file = tmp_path / "clip.mp4"
    video_file.write_bytes(data=b"123")

    parent = _thread_output(text="parent", video_urls=["https://example.test/video.mp4"])
    target = _thread_output(
        image_urls=["https://example.test/1.png", "https://example.test/2.png"]
    )
    components = cog._build_components(results=[parent, target])
    assert components is not None
    assert not isinstance(components[0], Container)
    texts = component_texts(components=components)
    assert VIDEO_HINT.format(url=parent.url) in texts[0]
    assert component_media_urls(components=components) == [
        "https://example.test/1.png",
        "https://example.test/2.png",
    ]
    assert ("在 Threads 開啟 ↗", target.url) in component_link_buttons(components=components)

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
    delivered_components = expansion_components(message=success_message)
    assert [file.filename for file in delivered["files"]] == ["clip.mp4"]
    assert component_media_urls(components=delivered_components) == ["attachment://clip.mp4"]
    assert success_message.reactions[-1] == EXPANSION_DONE_EMOJI
    # The parse carries the comments too, but the expansion shows the chain only.
    assert all(
        THREADS_STUB_COMMENT_TEXT not in text
        for text in component_texts(components=delivered_components)
    )


async def test_threads_cog_takes_the_scratch_dir_of_a_walk_it_gave_up_on(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A timed-out expansion leaves nothing behind, without waiting for the walk."""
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
    assert await asyncio.to_thread(downloader.finished.wait, 5.0)
    wrote = downloader.wrote
    assert wrote is not None
    assert not await asyncio.to_thread(wrote.exists)
    assert not await asyncio.to_thread(scratch.exists)


async def test_threads_cog_trims_long_chain_to_the_message_wide_v2_limit() -> None:
    """Far ancestors are removed before a total over 4,000 can make Discord reject the reply."""
    cog = _cog()
    chain = _long_threads_chain()

    components = cog._build_components(results=chain)
    assert components is not None
    full_text = "\n".join(component_texts(components=components))

    assert v2_text_length(components=components) <= DISCORD_V2_TEXT_LIMIT
    assert v2_component_count(components=components) <= DISCORD_V2_COMPONENT_LIMIT
    assert "user-9-" in full_text
    assert "user-8-" in full_text
    assert "user-0-" not in full_text
    shown = sum(1 for post in chain if post.author_name in full_text)
    omitted = len(chain) - shown
    (note,) = parse_threads._remainder_notes(omitted_posts=omitted, omitted_images=0)
    assert note in component_texts(components=components)[-1]


async def test_threads_cog_keeps_the_target_quote_and_nearest_ancestor() -> None:
    """Target + quoted post take priority, so the farthest ancestor yields while parent stays."""
    cog = _cog()
    root = _thread_output(text="root-" + "r" * 1095, author_name="root")
    parent = _thread_output(text="parent-" + "p" * 1093, author_name="parent")
    target = _thread_output(text="target-" + "t" * 1193, author_name="target")
    target.quoted = _thread_output(
        text="quoted-" + "q" * 1193,
        author_name="quoted",
        image_urls=["https://example.test/quoted-1.png", "https://example.test/quoted-2.png"],
    )

    components = cog._build_components(results=[root, parent, target])
    assert components is not None
    full_text = "\n".join(component_texts(components=components))

    assert v2_text_length(components=components) <= DISCORD_V2_TEXT_LIMIT
    assert "@parent" in full_text
    assert "@target" in full_text
    assert "@root" not in full_text
    containers = nested_containers(components=components)
    assert len(containers) == 1
    assert containers[0].accent_color is None
    assert "quoted-" in "\n".join(component_texts(components=containers))
    assert component_media_urls(components=containers) == target.quoted.image_urls


async def test_threads_cog_drops_an_over_budget_post_with_its_gallery() -> None:
    """An ancestor that cannot fit does not leave its gallery detached from its text."""
    cog = _cog()
    root = _thread_output(
        text="r" * 2000,
        author_name="root",
        image_urls=[f"https://example.test/root-{index}.png" for index in range(4)],
    )
    target = _thread_output(text="t" * 2500, author_name="target")

    components = cog._build_components(results=[root, target])
    assert components is not None
    full_text = "\n".join(component_texts(components=components))

    assert v2_text_length(components=components) <= DISCORD_V2_TEXT_LIMIT
    assert "@target" in full_text
    assert "@root" not in full_text
    assert component_media_urls(components=components) == []
    (note,) = parse_threads._remainder_notes(omitted_posts=1, omitted_images=0)
    assert note in component_texts(components=components)[-1]


async def test_threads_cog_counts_astral_emoji_as_utf16_units() -> None:
    """Emoji-heavy posts stay safe even if Discord interprets characters as UTF-16 units."""
    cog = _cog()
    chain = [_thread_output(text="😀" * 500, author_name=f"user-{index}") for index in range(10)]

    components = cog._build_components(results=chain)
    assert components is not None
    full_text = "\n".join(component_texts(components=components))

    assert v2_text_length(components=components) <= DISCORD_V2_TEXT_LIMIT
    kept = [f"user-{index}" for index in range(10) if f"@user-{index}" in full_text]
    assert kept == ["user-7", "user-8", "user-9"]


async def test_threads_cog_delivers_a_trimmed_chain_in_one_message() -> None:
    """An overflow is one card that says what it left out, never a second reply."""
    cog = _cog()
    chain = _long_threads_chain()
    _wire_threads(cog=cog, downloader=ThreadsDownloaderStub(results=chain))
    message = guild_message(content=_URL)

    await cog.on_message(message=as_message(fake=message))

    assert len(message.replies) == 1
    components = expansion_components(message=message)
    full_text = "\n".join(component_texts(components=components))
    assert v2_text_length(components=components) <= DISCORD_V2_TEXT_LIMIT
    shown = sum(1 for post in chain if post.author_name in full_text)
    (note,) = parse_threads._remainder_notes(omitted_posts=len(chain) - shown, omitted_images=0)
    assert note in component_texts(components=components)[-1]
    assert message.reactions[-1] == EXPANSION_DONE_EMOJI


async def test_threads_cog_states_the_images_the_gallery_cap_left_behind() -> None:
    """Ten gallery items is the target budget, so a bigger carousel is trimmed and counted."""
    cog = _cog()
    target = _thread_output(
        image_urls=[f"https://example.test/image-{index}.png" for index in range(15)]
    )

    components = cog._build_components(results=[target])
    assert components is not None

    assert len(component_media_urls(components=components)) == 10
    assert omitted_images_note(count=5) in component_texts(components=components)[-1]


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

    def exploding_plan(
        results: list[ThreadsOutput],
        native_media: object = (),
        hosted_urls: object = (),
        notices: object = (),
    ) -> list[Component] | None:
        del results, native_media, hosted_urls, notices
        raise RuntimeError("the component plan blew up")

    monkeypatch.setattr(target=cog, name="_build_components", value=exploding_plan)
    await cog.on_message(message=as_message(fake=message))

    assert placeholder_withdrawn(message=message)
    assert message.reactions[-1] == EXPANSION_FAILED_EMOJI
    assert any(
        fields.get("error_type") == "RuntimeError" and fields.get("message_id") == message.id
        for _text, fields in errors
    )


async def test_threads_cog_shows_the_post_a_quote_post_quotes() -> None:
    """The target's quoted post renders in a borderless Container below the main post and media."""
    cog = _cog()
    quoted = _thread_output(
        text="the original\nargument",
        author_name="bob",
        video_urls=["https://example.test/quoted.mp4"],
    )
    target = _thread_output(text="這根本是胡說", image_urls=["https://example.test/1.png"])
    target.quoted = quoted

    components = cog._build_components(results=[target])
    assert components is not None
    texts = component_texts(components=components)
    assert "這根本是胡說" in texts[0]

    containers = nested_containers(components=components)
    assert len(containers) == 1
    assert containers[0].accent_color is None
    quoted_text = "\n".join(component_texts(components=containers))
    assert f"💬 **@bob** · [原文]({quoted.url})" in quoted_text
    assert "the original\nargument" in quoted_text
    assert VIDEO_HINT.strip().format(url=quoted.url) in quoted_text


async def test_threads_cog_keeps_the_commentary_beside_a_quoted_gallery() -> None:
    """A ten-image quoted carousel fits cleanly inside its borderless Container alongside commentary."""
    cog = _cog()
    quoted = _thread_output(
        text="the subject",
        author_name="bob",
        image_urls=[f"https://example.test/{index}.png" for index in range(10)],
    )
    target = _thread_output(text="一句話評論")
    target.quoted = quoted

    components = cog._build_components(results=[target])
    assert components is not None
    assert "一句話評論" in component_texts(components=components)[0]

    containers = nested_containers(components=components)
    assert len(containers) == 1
    assert containers[0].accent_color is None
    assert component_media_urls(components=containers) == quoted.image_urls


async def test_threads_cog_renders_both_target_and_quoted_galleries() -> None:
    """With MediaGallery, a target with ten images still shows the quoted post's images too."""
    cog = _cog()
    quoted = _thread_output(
        text="the subject", author_name="bob", image_urls=["https://example.test/q.png"]
    )
    target = _thread_output(
        text="ten of mine", image_urls=[f"https://example.test/{index}.png" for index in range(10)]
    )
    target.quoted = quoted

    components = cog._build_components(results=[target])
    assert components is not None
    assert v2_component_count(components=components) <= DISCORD_V2_COMPONENT_LIMIT
    assert component_media_urls(components=components) == [
        *target.image_urls,
        "https://example.test/q.png",
    ]


async def test_threads_cog_notes_a_quoted_post_that_is_gone() -> None:
    """A gone quoted post renders its tombstone notice inside a borderless Container."""
    cog = _cog()
    target = _thread_output(text="回應一下")
    target.quoted_unavailable = True

    components = cog._build_components(results=[target])
    assert components is not None
    assert "回應一下" in component_texts(components=components)[0]
    containers = nested_containers(components=components)
    assert len(containers) == 1
    assert containers[0].accent_color is None
    assert component_texts(components=containers) == [parse_threads._QUOTED_UNAVAILABLE_LINE]


async def test_threads_cog_quotes_inside_an_ancestor_too() -> None:
    """An ancestor's quote stays a compact blockquote in its own block, with its images linked."""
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

    components = cog._build_components(results=[root, parent, _thread_output(text="target")])
    assert components is not None
    texts = component_texts(components=components)

    assert f"> [@bob]({quoted.url})" in texts[0]
    assert "> Hatred is a core value of fandom." in texts[0]
    assert f"> 🖼️ [3 張圖片]({quoted.url})" in texts[0]
    assert f"> {VIDEO_HINT.strip().format(url=quoted.url)}" in texts[0]
    assert "Bro go start a family" in texts[0]
    assert component_media_urls(components=components) == []
    assert parse_threads._QUOTED_UNAVAILABLE_LINE in texts[1]
    assert "parent commentary" in texts[1]


async def test_threads_cog_refuses_a_quote_post_over_the_v2_text_limit() -> None:
    """Target + quoted post share one 4,000-char V2 ceiling; overflow earns the ⚠️ skip."""
    cog = _cog()
    target = _thread_output(text="t" * 2100)
    target.quoted = _thread_output(text="q" * 2100, author_name="bob")
    _wire_threads(cog=cog, downloader=ThreadsDownloaderStub(results=[target]))

    message = guild_message(content=_URL)
    await cog.on_message(message=as_message(fake=message))

    assert message.reactions[-1] == EXPANSION_UNREADABLE_EMOJI
    assert placeholder_withdrawn(message=message)


async def test_threads_cog_hosts_oversized_video(tmp_path: Path) -> None:
    """A Threads video too big to attach is hosted as a watch Link Button instead of a ⚠️ refusal."""
    cog = _cog()
    (tmp_path / "serve").mkdir()  # pre-existing host mount; the bot never creates the serve dir
    cog.media_delivery = hosting_planner(serve_dir=tmp_path / "serve")
    video_file = tmp_path / "clip.mp4"
    video_file.write_bytes(data=b"123")

    message = guild_message(content=_URL, filesize_limit=4)
    _wire_threads(
        cog=cog,
        downloader=ThreadsDownloaderStub(
            results=[_thread_output(video_paths=[video_file], image_urls=[])]
        ),
    )

    await cog.on_message(message=as_message(fake=message))

    buttons = component_link_buttons(components=expansion_components(message=message))
    assert any(
        label == "🎬 觀看影片 ↗" and url.startswith("https://media.test/")
        for label, url in buttons
    )
    assert not video_file.exists()
    assert message.reactions[-1] == EXPANSION_DONE_EMOJI


async def test_threads_cog_mixes_native_and_hosted_videos(tmp_path: Path) -> None:
    """A post with one small and one oversize video attaches the small and links only the big one."""
    cog = _cog()
    (tmp_path / "serve").mkdir()
    cog.media_delivery = hosting_planner(serve_dir=tmp_path / "serve")
    small = tmp_path / "small.mp4"
    small.write_bytes(data=b"0" * 100)
    big = tmp_path / "big.mp4"
    big.write_bytes(data=b"0" * (2 * 1024 * 1024))

    message = guild_message(content=_URL, filesize_limit=1024 * 1024 + 200)
    _wire_threads(
        cog=cog,
        downloader=ThreadsDownloaderStub(
            results=[_thread_output(video_paths=[small, big], image_urls=[])]
        ),
    )

    await cog.on_message(message=as_message(fake=message))

    delivered = expansion_payload(message=message)
    components = expansion_components(message=message)
    hosted = [
        url
        for _label, url in component_link_buttons(components=components)
        if url.startswith("https://media.test/")
    ]
    assert len(hosted) == 1
    assert big.exists() is False
    assert small.exists() is True
    assert "small.mp4" in [file.filename for file in delivered["files"]]
    assert "attachment://small.mp4" in component_media_urls(components=components)
    assert message.reactions[-1] == EXPANSION_DONE_EMOJI


async def test_threads_cog_refuses_oversized_video_when_hosting_off(tmp_path: Path) -> None:
    """With hosting off, an oversize Threads video refuses the whole post with a ⚠️."""
    cog = _cog()
    video_file = tmp_path / "clip.mp4"
    video_file.write_bytes(data=b"123")

    message = guild_message(content=_URL, filesize_limit=4)
    _wire_threads(
        cog=cog,
        downloader=ThreadsDownloaderStub(
            results=[_thread_output(video_paths=[video_file], image_urls=[])]
        ),
    )

    await cog.on_message(message=as_message(fake=message))

    assert message.reactions[-1] == EXPANSION_UNREADABLE_EMOJI
    assert placeholder_withdrawn(message=message)
    assert video_file.exists() is True


async def test_threads_cog_delivers_the_clips_one_message_can_attach(tmp_path: Path) -> None:
    """A post with more clips than one message attaches shows the first ten and counts the rest."""
    cog = _cog()
    serve = tmp_path / "serve"
    serve.mkdir()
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
    components = expansion_components(message=message)
    assert [file.filename for file in delivered["files"]] == [clip.name for clip in clips[:10]]
    notice_texts = [text for text in component_texts(components=components) if "已省略" in text]
    assert len(notice_texts) == 1
    assert "1" in re.findall(r"\d+", notice_texts[0])
    assert all(
        not url.startswith("https://media.test/")
        for _label, url in component_link_buttons(components=components)
    )
    assert list(serve.iterdir()) == []


async def test_threads_cog_sends_no_author_thumbnail_when_picture_is_missing() -> None:
    """3B rule: a target author without a picture gets plain TextDisplay with no Thumbnail."""
    cog = _cog()
    with_icon = guild_message(content=_URL)
    _wire_threads(
        cog=cog, downloader=ThreadsDownloaderStub(results=[_thread_output(text="has icon")])
    )
    await cog.on_message(message=as_message(fake=with_icon))
    assert component_thumbnails(components=expansion_components(message=with_icon)) == [
        "https://example.test/avatar.png"
    ]

    without_icon_target = _thread_output(text="no icon")
    without_icon_target.author_icon_url = ""
    without_icon = guild_message(content=_URL)
    _wire_threads(cog=cog, downloader=ThreadsDownloaderStub(results=[without_icon_target]))
    await cog.on_message(message=as_message(fake=without_icon))
    assert component_thumbnails(components=expansion_components(message=without_icon)) == []


async def test_threads_card_images_take_only_the_room_the_video_leaves(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The images are fitted after the target's clip, so they never cost the card its video."""
    serve_card_images(monkeypatch=monkeypatch, size=40)
    cog = _cog()
    video_file = tmp_path / "clip.mp4"
    video_file.write_bytes(data=b"0" * 100)
    images = ["https://example.test/1.png", "https://example.test/2.png"]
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
    shown = [
        url
        for url in component_media_urls(components=expansion_components(message=message))
        if url != "attachment://clip.mp4"
    ]
    assert sorted(url.startswith("attachment://") for url in shown) == [False, True]


async def test_threads_card_past_the_attachment_cap_leaves_the_root_linked(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """With the clip taking one of Discord's ten attachments, the image left linked is the root's."""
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

    media_urls = [
        url
        for url in component_media_urls(components=expansion_components(message=message))
        if url != "attachment://clip.mp4"
    ]
    assert len(media_urls) == 10
    assert media_urls[0] == "https://example.test/0.png"
    assert all(url.startswith("attachment://") for url in media_urls[1:])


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
    buttons = component_link_buttons(components=expansion_components(message=denied_on))
    assert any(url.startswith("https://media.test/") for _label, url in buttons)
    assert "clip_on.mp4" not in [file.filename for file in delivered.get("files", [])]
    assert denied_on.reactions[-1] == EXPANSION_DONE_EMOJI
