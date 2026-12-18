"""Tests for the cog that auto-expands Douyin links pasted into a channel."""

import re
from types import SimpleNamespace
from typing import Unpack, NoReturn
import asyncio
from pathlib import Path
import threading

import pytest
from nextcord.components import Container, TextDisplay

from discordbot.cogs.parse_douyin import cog as parse_douyin
from discordbot.utils.expansion_cog import (
    TRUNCATION_NOTICE,
    DISCORD_V2_TEXT_LIMIT,
    DISCORD_V2_COMPONENT_LIMIT,
    v2_text_length,
    v2_component_count,
)
from discordbot.cogs.parse_douyin.cog import DouyinCogs
from discordbot.services.platforms.douyin import DouyinDownload, DouyinMetadata
from discordbot.utils.expansion_placeholder import (
    EXPANSION_DONE_EMOJI,
    EXPANSION_UNREADABLE_EMOJI,
    EXPANSION_RETRY_LATER_EMOJI,
)

from tests.helpers.casting import as_message
from tests.helpers.link_sources import (
    StubDouyinOptions,
    StubDouyinDownloader,
    guild_message,
    component_texts,
    hosting_planner,
    component_media_urls,
    component_thumbnails,
    expansion_components,
    stub_douyin_downloads,
    component_link_buttons,
    race_every_scratch_teardown,
)
from tests.helpers.discord_mocks import stub_bot, expansion_payload, placeholder_withdrawn

_URL = "https://v.douyin.com/abc123"


def _cog(**canned: Unpack[StubDouyinOptions]) -> tuple[DouyinCogs, list[StubDouyinDownloader]]:
    """Builds a cog wired to stub downloaders."""
    cog = DouyinCogs(bot=stub_bot())
    made: list[StubDouyinDownloader] = []
    cog.__dict__["downloader_factory"] = stub_douyin_downloads(made=made, **canned)
    return cog, made


async def test_a_pasted_link_is_expanded_with_its_caption() -> None:
    """A plain paste attaches the clip in a `MediaGallery`, renders frameless 3B V2 without avatar, and suppresses preview."""
    cog, made = _cog()
    message = guild_message(content=_URL)

    await cog.on_message(message=as_message(fake=message))

    assert message.suppressed
    delivered = expansion_payload(message=message)
    components = expansion_components(message=message)
    assert not isinstance(components[0], Container)
    assert isinstance(components[0], TextDisplay)
    assert component_thumbnails(components=components) == []
    assert [file.filename for file in delivered["files"]] == ["1.mp4"]
    assert component_media_urls(components=components) == ["attachment://1.mp4"]
    texts = component_texts(components=components)
    assert "**somebody**" in texts[0]
    assert "caption" in texts[0]
    assert ("在抖音開啟 ↗", _URL) in component_link_buttons(components=components)
    assert v2_text_length(components=components) <= DISCORD_V2_TEXT_LIMIT
    assert v2_component_count(components=components) <= DISCORD_V2_COMPONENT_LIMIT
    assert message.reactions[-1] == EXPANSION_DONE_EMOJI
    # The scratch dir is per invocation and removed with its files once delivery finishes.
    assert not await asyncio.to_thread(Path(made[0].output_folder).exists)


async def test_a_message_without_a_link_is_ignored() -> None:
    """The listener sees every message, so a non-Douyin one must cost nothing."""
    cog, made = _cog()
    message = guild_message(content="just chatting")

    await cog.on_message(message=as_message(fake=message))

    assert message.reactions == []
    assert made == []


async def test_an_oversize_clip_is_hosted_as_a_url(tmp_path: Path) -> None:
    """Too big to attach means a hosted link button, exactly as `/download_video` behaves."""
    cog, _ = _cog()
    (tmp_path / "serve").mkdir()
    cog.media_delivery = hosting_planner(serve_dir=tmp_path / "serve")
    message = guild_message(
        content=_URL, filesize_limit=4
    )  # tiny ceiling -> the clip counts as oversize

    await cog.on_message(message=as_message(fake=message))

    components = expansion_components(message=message)
    buttons = component_link_buttons(components=components)
    assert any(url.startswith("https://media.test/") for _label, url in buttons)
    assert message.reactions[-1] == EXPANSION_DONE_EMOJI


async def test_a_capped_gallery_reports_what_it_left_out() -> None:
    """A gallery trimmed by Discord's attachment cap says so rather than silently dropping."""
    cog, _ = _cog(
        post=DouyinMetadata(aweme_id="1", title="gallery", author_name="a", is_photo=True),
        files=[(f"1_{index}.jpg", b"x" * (index + 1)) for index in range(3)],
        total_images=12,
    )
    message = guild_message(content=_URL)

    await cog.on_message(message=as_message(fake=message))

    components = expansion_components(message=message)
    all_text = "\n".join(component_texts(components=components))
    # Twelve in the gallery, three attached -> 9 omitted.
    assert "9" in re.findall(r"\d+", all_text)
    assert component_media_urls(components=components) == [
        "attachment://1_0.jpg",
        "attachment://1_1.jpg",
        "attachment://1_2.jpg",
    ]
    assert message.reactions[-1] == EXPANSION_DONE_EMOJI


async def test_the_parsed_post_is_handed_to_the_download() -> None:
    """The parsed post rides into the download, so the post is never resolved a second time.

    Asserting the download ran once would not catch dropping `post=`; the stub records what it
    was actually given.
    """
    cog, made = _cog()
    message = guild_message(content=_URL)

    await cog.on_message(message=as_message(fake=message))

    (stub,) = made
    assert len(stub.download_calls) == 1
    assert stub.download_calls[0]["post"] is stub.post


def _stall_every_read(cog: DouyinCogs, release: threading.Event) -> None:
    """Points the cog at a downloader whose every call holds its worker thread until `release`.

    That is how a stalling CDN read holds a thread `asyncio.to_thread` cannot cancel. The wait is
    bounded so a bound that never fires fails the test on the reaction rather than hanging it.
    """

    def stall(**kwargs: object) -> NoReturn:
        """Blocks until released, then fails the read it never finished."""
        del kwargs
        release.wait(timeout=5.0)
        raise AssertionError("should have been abandoned")

    cog.__dict__["downloader_factory"] = lambda output_folder: SimpleNamespace(
        parse_metadata=stall, download=stall
    )


async def test_a_stalled_expansion_gives_up_and_frees_the_slot(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A stalling download must not hold the shared Douyin slot indefinitely.

    The slot is shared with the reply path, so an unbounded gallery would stall every AI reply
    about a Douyin link behind it. A timeout is reported as a retryable failure, never as a
    missing post.
    """
    monkeypatch.setattr(parse_douyin, "DOUYIN_EXPAND_TIMEOUT_SECONDS", 0.05)
    cog, _ = _cog()

    release = threading.Event()
    _stall_every_read(cog=cog, release=release)
    message = guild_message(content=_URL)

    await cog.on_message(message=as_message(fake=message))
    release.set()

    assert message.reactions[-1] == EXPANSION_RETRY_LATER_EMOJI
    assert placeholder_withdrawn(message=message)


async def test_a_raced_scratch_teardown_keeps_the_failure_the_expansion_reported(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A cleanup losing a race with its own abandoned worker cannot relabel the failure.

    The timeout leaves the download thread running (`asyncio.to_thread` cannot cancel it), so the
    scratch removal walks a directory something is still writing into and can raise. Raised, that
    lands in `on_message`'s outer handler, which paints the generic ❌ over the ⏱️ the timeout
    just explained and logs a defect that never happened.
    """
    monkeypatch.setattr(parse_douyin, "DOUYIN_EXPAND_TIMEOUT_SECONDS", 0.05)
    removed = race_every_scratch_teardown(monkeypatch)
    cog, _ = _cog()

    release = threading.Event()
    _stall_every_read(cog=cog, release=release)
    message = guild_message(content=_URL)

    await cog.on_message(message=as_message(fake=message))
    release.set()

    assert removed  # the teardown really ran and really failed
    assert message.reactions[-1] == EXPANSION_RETRY_LATER_EMOJI
    assert placeholder_withdrawn(message=message)


async def test_douyin_hosts_or_refuses_when_channel_denies_file_uploads(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """When `Attach Files` is denied, media is hosted if available or refused without attaching."""
    monkeypatch.setattr(
        "discordbot.cogs.parse_douyin.cog.target_allows_file_uploads", lambda target: False
    )
    cog_off, _ = _cog()
    denied_off = guild_message(content=_URL)
    await cog_off.on_message(message=as_message(fake=denied_off))
    assert denied_off.reactions[-1] == EXPANSION_UNREADABLE_EMOJI
    assert placeholder_withdrawn(message=denied_off)

    cog_on, _ = _cog()
    serve = tmp_path / "serve"
    serve.mkdir()
    cog_on.media_delivery = hosting_planner(serve_dir=serve)
    denied_on = guild_message(content=_URL)
    await cog_on.on_message(message=as_message(fake=denied_on))
    delivered = expansion_payload(message=denied_on)
    buttons = component_link_buttons(components=expansion_components(message=denied_on))
    assert any(url.startswith("https://media.test/") for _label, url in buttons)
    assert "1.mp4" not in [file.filename for file in delivered.get("files", [])]
    assert denied_on.reactions[-1] == EXPANSION_DONE_EMOJI


def test_douyin_components_clip_oversize_caption() -> None:
    """Captions over Discord's 4,000 UTF-16 Components V2 limit clip with `TRUNCATION_NOTICE`."""
    post = DouyinMetadata(aweme_id="1", title="字" * 5000, author_name="author")
    download = DouyinDownload(filenames=[Path("1.mp4")], is_photo=False)

    components = DouyinCogs._build_components(
        post=post, download=download, url=_URL, total_mb=1.2, native=[], hosted_urls=[], notices=[]
    )

    assert v2_text_length(components=components) <= DISCORD_V2_TEXT_LIMIT
    assert component_texts(components=components)[0].endswith(TRUNCATION_NOTICE)
