"""Shared doubles for the link-expansion cogs and the link-source builders.

Both read the same posts through the same downloaders, so the canned posts, the stub readers
and the block accessors live here once rather than in each platform's two test files.
"""

import json
import time
from types import SimpleNamespace
from typing import Any, Unpack, TypedDict
import asyncio
from pathlib import Path
from datetime import UTC, datetime
import tempfile
import threading
import contextlib
from collections.abc import Callable, Sequence, Awaitable

import pytest
import requests
from nextcord.ext import commands
from nextcord.components import Button as V2Button
from nextcord.components import (
    Section,
    ActionRow,
    Component,
    Container,
    Thumbnail,
    TextDisplay,
    MediaGallery,
)

from discordbot.utils import scratch_dir
from discordbot.typings.media import LoadedMedia
from discordbot.typings.timeouts import (
    LINK_MEDIA_TIMEOUT_SECONDS,
    LINK_MEDIA_DEGRADE_MARGIN_SECONDS,
)
from discordbot.utils.expansion_cog import ConversationExpansionCog
from discordbot.utils.file_downloads import DownloadTooLargeError
from discordbot.utils.media_delivery import MediaHostingService, MediaDeliveryPlanner
from discordbot.services.platforms.base import PlatformDownloader, PlatformConversation
from discordbot.services.platforms.ytdlp import VideoMetadata, DownloadResult
from discordbot.cogs.gen_reply.attachment import base as attachment_base
from discordbot.cogs.gen_reply.attachment import inline as attachment_inline
from discordbot.cogs.gen_reply.attachment import gemini_file_api as attachment_gemini
from discordbot.services.platforms.douyin import DouyinDownload, DouyinMetadata
from discordbot.services.platforms.threads import ThreadsOutput, ThreadsConversation
from discordbot.services.platforms.twitter import TwitterOutput, TwitterConversation
from discordbot.services.platforms.facebook import FacebookOutput, FacebookConversation
from discordbot.utils.expansion_placeholder import StaticV2View
from discordbot.services.platforms.instagram import InstagramOutput, InstagramConversation
from discordbot.services.platforms.page_json import FetchedPage
from discordbot.services.platforms.xiaohongshu import XiaohongshuOutput, XiaohongshuConversation

from tests.helpers.casting import as_message, make_media_hosting_config
from tests.helpers.discord_mocks import FakeGuild, FakeDiscordMessage, stub_bot, expansion_payload

TWITTER_URL = "https://x.com/Dbacks/status/1628549742539194368"
FACEBOOK_URL = "https://www.facebook.com/groups/1176671326743489/posts/1730774811333135/"
INSTAGRAM_URL = "https://www.instagram.com/p/Dc5eNjYkoZE/"
XIAOHONGSHU_NOTE_ID = "6b06d1f0000000001803ba6f"
XIAOHONGSHU_URL = f"https://www.rednote.com/discovery/item/{XIAOHONGSHU_NOTE_ID}"
TIKTOK_URL = "https://www.tiktok.com/@alice/video/7123456789012345678"

# One post URL per registered link source, keyed by registry name, each accepted by its source's
# URL pattern and post filter.
SAMPLE_POST_URLS: dict[str, str] = {
    "threads": "https://www.threads.com/@user/post/ABC123",
    "facebook": FACEBOOK_URL,
    "instagram": INSTAGRAM_URL,
    "twitter": TWITTER_URL,
    "xiaohongshu": XIAOHONGSHU_URL,
    "douyin": "https://v.douyin.com/tLgj3lCAnds",
    "tiktok": TIKTOK_URL,
    # A real BV id: a short one matches no pattern, so an assertion about it would hold for the
    # wrong reason.
    "bilibili": "https://www.bilibili.com/video/BV1jpK86hEc8",
}


def link_build_deadline(media_seconds: float = LINK_MEDIA_TIMEOUT_SECONDS) -> float:
    """The deadline a link-source build started now carries, leaving its media step that long.

    The default is the whole production grace, for a build whose timing the test is not about.
    """
    return asyncio.get_running_loop().time() + LINK_MEDIA_DEGRADE_MARGIN_SECONDS + media_seconds


def twitter_output(**overrides: object) -> TwitterOutput:
    """One Twitter post, with any field overridden per test."""
    fields: dict[str, object] = {
        "url": TWITTER_URL,
        "text": "post body",
        "author_name": "Dbacks",
        "author_icon_url": "https://pbs.twimg.com/profile_images/1/a.jpg",
        "image_urls": ["https://pbs.twimg.com/media/a.jpg?name=orig"],
        "like_count": 125,
        "comment_count": 540,
        "taken_at": datetime(2026, 9, 5, 8, 47, tzinfo=UTC),
    }
    fields.update(overrides)
    return TwitterOutput(**fields)  # ty: ignore[invalid-argument-type]


def twitter_post(**overrides: object) -> TwitterConversation:
    """A readable Twitter conversation carrying one post."""
    return TwitterConversation(chain=[twitter_output(**overrides)])


def facebook_post(**overrides: object) -> FacebookConversation:
    """A readable Facebook conversation, with any post or conversation field overridden."""
    raw_comments = overrides.pop("comments", [])
    comments = raw_comments if isinstance(raw_comments, list) else []
    selected = overrides.pop("selected_comment_id", "")
    fields: dict[str, object] = {
        "url": FACEBOOK_URL,
        "text": "post body",
        "author_name": "Somebody",
        "author_icon_url": "https://scontent.example/avatar.jpg",
        "group_name": "Some Group",
        "image_urls": ["https://scontent.example/a.jpg", "https://scontent.example/b.jpg"],
        "like_count": 1017,
        "comment_count": 40,
        "share_count": 37,
        "taken_at": datetime(2026, 9, 5, 8, 47, tzinfo=UTC),
    }
    fields.update(overrides)
    return FacebookConversation(
        chain=[FacebookOutput(**fields)],  # ty: ignore[invalid-argument-type]
        reply_branches=[[comment] for comment in comments],
        selected_comment_id=selected,  # ty: ignore[invalid-argument-type]
    )


def instagram_post(**overrides: object) -> InstagramConversation:
    """A readable Instagram conversation, with any post or conversation field overridden."""
    raw_comments = overrides.pop("comments", [])
    comments = raw_comments if isinstance(raw_comments, list) else []
    selected = overrides.pop("selected_comment_id", "")
    fields: dict[str, object] = {
        "url": INSTAGRAM_URL,
        "text": "post body",
        "author_name": "c_cylynn",
        "author_full_name": "晏凌",
        "author_icon_url": "https://instagram.example/avatar.jpg",
        "image_urls": ["https://instagram.example/a.jpg", "https://instagram.example/b.jpg"],
        "like_count": 8855,
        "comment_count": 11,
        "taken_at": datetime(2026, 9, 5, 8, 47, tzinfo=UTC),
    }
    fields.update(overrides)
    return InstagramConversation(
        chain=[InstagramOutput(**fields)],  # ty: ignore[invalid-argument-type]
        reply_branches=[[comment] for comment in comments],
        selected_comment_id=selected,  # ty: ignore[invalid-argument-type]
    )


def xiaohongshu_post(**overrides: object) -> XiaohongshuConversation:
    """A readable Xiaohongshu conversation, with any post or conversation field overridden."""
    raw_branches = overrides.pop("reply_branches", None)
    raw_comments = overrides.pop("comments", [])
    if isinstance(raw_branches, list):
        branches = raw_branches
    else:
        comments = raw_comments if isinstance(raw_comments, list) else []
        branches = [[comment] for comment in comments]
    fields: dict[str, object] = {
        "note_id": XIAOHONGSHU_NOTE_ID,
        "title": "筆記標題",
        "note_type": "normal",
        "url": XIAOHONGSHU_URL,
        "text": "筆記標題\n\npost body",
        "author_name": "舔舔舔",
        "author_icon_url": "https://sns-avatar-qc.xhscdn.com/avatar.jpg",
        "image_urls": [
            "https://sns-webpic-qc.xhscdn.com/a.jpg",
            "https://sns-webpic-qc.xhscdn.com/b.jpg",
        ],
        "like_count": 8923,
        "collected_count": 773,
        "comment_count": 190,
        "share_count": 2303,
        "tags": ["老虎"],
        "taken_at": datetime(2026, 9, 5, 8, 47, tzinfo=UTC),
    }
    fields.update(overrides)
    return XiaohongshuConversation(
        chain=[XiaohongshuOutput(**fields)],  # ty: ignore[invalid-argument-type]
        reply_branches=branches,
    )


class StubConversationDownloader:
    """Stands in for the Facebook, Instagram or Twitter downloader, serving one canned outcome."""

    def __init__(self, outcome: PlatformConversation[Any] | Exception) -> None:
        """Holds the conversation to answer with, or the error to raise."""
        self.outcome = outcome
        self.seen: list[str] = []

    def parse_metadata(self, url: str) -> PlatformConversation[Any]:
        """Records the URL asked for, then answers with the canned outcome."""
        self.seen.append(url)
        if isinstance(self.outcome, Exception):
            raise self.outcome
        return self.outcome


def stub_conversation_cog[CogT: commands.Cog](
    cog_type: type[CogT], outcome: PlatformConversation[Any] | Exception
) -> tuple[CogT, StubConversationDownloader]:
    """Builds a Facebook, Instagram or Twitter expansion cog reading from a stub downloader."""
    cog = cog_type(bot=stub_bot())
    stub = StubConversationDownloader(outcome=outcome)
    cog.__dict__["downloader_factory"] = lambda: stub
    return cog, stub


def expansion_components(message: FakeDiscordMessage) -> list[Component]:
    """Returns the top-level Components V2 items an expansion cog delivered onto its placeholder."""
    reply = message.replies[0]
    flags = reply.get("flags")
    assert flags is not None
    assert flags.is_components_v2 is True
    payload = expansion_payload(message=message)
    assert "embeds" not in payload
    assert "content" not in payload
    view = payload["view"]
    assert isinstance(view, StaticV2View)
    return list(view.v2_components)


def component_texts(components: Sequence[Component]) -> list[str]:
    """Returns every `TextDisplay.content` in reading order across `components`."""
    texts: list[str] = []
    for component in components:
        if isinstance(component, TextDisplay):
            texts.append(component.content)
        elif isinstance(component, (Section, Container)):
            texts.extend(component_texts(components=component.components))
    return texts


def component_media_urls(components: Sequence[Component]) -> list[str]:
    """Returns every `MediaGalleryItem.media.url` in reading order across `components`."""
    urls: list[str] = []
    for component in components:
        if isinstance(component, MediaGallery):
            urls.extend(item.media.url for item in component.items)
        elif isinstance(component, Container):
            urls.extend(component_media_urls(components=component.components))
    return urls


def component_thumbnails(components: Sequence[Component]) -> list[str]:
    """Returns every `Section` `Thumbnail.media.url` in reading order across `components`."""
    urls: list[str] = []
    for component in components:
        if isinstance(component, Section) and isinstance(component.accessory, Thumbnail):
            urls.append(component.accessory.media.url)
        elif isinstance(component, Container):
            urls.extend(component_thumbnails(components=component.components))
    return urls


def component_link_buttons(components: Sequence[Component]) -> list[tuple[str, str]]:
    """Returns `(label, url)` pairs for every link `Button` in `Section` accessories and `ActionRow`s."""
    buttons: list[tuple[str, str]] = []
    for component in components:
        if isinstance(component, Section) and isinstance(component.accessory, V2Button):
            if component.accessory.url:
                buttons.append((component.accessory.label or "", component.accessory.url))
        elif isinstance(component, ActionRow):
            for child in component.components:
                if isinstance(child, V2Button) and child.url:
                    buttons.append((child.label or "", child.url))
        elif isinstance(component, Container):
            buttons.extend(component_link_buttons(components=component.components))
    return buttons


def nested_containers(components: Sequence[Component]) -> list[Container]:
    """Returns every top-level nested `Container` (quoted posts or highlighted comments)."""
    return [component for component in components if isinstance(component, Container)]


def guild_message(content: str, filesize_limit: int = 25 * 1024 * 1024) -> FakeDiscordMessage:
    """A guild message carrying `content`, posted where uploads are capped at `filesize_limit`."""
    return FakeDiscordMessage(content=content, guild=FakeGuild(filesize_limit=filesize_limit))


async def expand(
    cog_type: type[ConversationExpansionCog[Any, Any]],
    outcome: PlatformConversation[Any] | Exception,
    content: str | None = None,
) -> tuple[FakeDiscordMessage, StubConversationDownloader]:
    """Runs a conversation expansion cog over one guild message, reading from a stub.

    The message carries the platform's sample post link unless `content` is given.

    Returns:
        The message, holding whatever the expansion did to it, and the stub that served the read.
    """
    cog, stub = stub_conversation_cog(cog_type=cog_type, outcome=outcome)
    message = guild_message(content=content or SAMPLE_POST_URLS[cog_type.SOURCE])
    await cog.on_message(message=as_message(fake=message))
    return message, stub


# Body of the comment every readable `ThreadsDownloaderStub` conversation carries, so a test can
# assert the expansion never renders it.
THREADS_STUB_COMMENT_TEXT = "a stranger's comment the expansion must ignore"


class ThreadsDownloaderStub:
    """Stands in for ThreadsDownloader, answering every walk with the configured parse."""

    def __init__(
        self, results: list[ThreadsOutput] | BaseException, parse_delay_seconds: float = 0.0
    ) -> None:
        """Stores parsed results or the parsing error, and how long each parse blocks."""
        self.results = results
        self.parse_delay_seconds = parse_delay_seconds
        self.output_folders: list[str] = []
        self.wrote: Path | None = None
        self.finished = threading.Event()

    def factory(self, output_folder: str) -> "ThreadsDownloaderStub":
        """Stands in for the ThreadsDownloader class, recording the scratch dir it was handed.

        The expansion builds its downloader inside a scratch directory of its own, so the factory
        is the seam a test takes over; this one stub answers every invocation so a test can
        still read back what it was asked to do.
        """
        self.output_folders.append(output_folder)
        return self

    def parse(self, url: str) -> ThreadsConversation:
        """Returns the parsed conversation or raises the configured parsing error.

        A readable post always comes back carrying a comment, because that is what production
        yields: the expansion is supposed to ignore them, and a stub with no comments in it
        cannot tell "ignores them" apart from "never saw any".

        `parse_delay_seconds` blocks the worker thread the way a slow-drip CDN does, so a test
        can reach the caller's give-up path with the walk still running. What happens after that
        delay is `download_media`'s shape: the media write is attempted against the folder the
        caller handed over, and never against one this rebuilds.
        """
        del url
        time.sleep(self.parse_delay_seconds)
        if self.output_folders:
            # Named before the write, so an abandoned walk still says where it aimed once the
            # removal turned that write into a FileNotFoundError. Suppressed for the same
            # reason production discards it: nothing is awaiting this thread any more.
            self.wrote = Path(self.output_folders[-1]) / "clip.mp4"
            with contextlib.suppress(OSError):
                self.wrote.write_bytes(b"clip")
        self.finished.set()
        if isinstance(self.results, BaseException):
            raise self.results
        comment = ThreadsOutput(
            text=THREADS_STUB_COMMENT_TEXT, image_urls=["https://x.test/c.png"]
        )
        return ThreadsConversation(
            chain=self.results, reply_branches=[[comment]] if self.results else []
        )


def serve_card_images(
    monkeypatch: pytest.MonkeyPatch, refused: frozenset[str] = frozenset(), size: int = 40
) -> list[str]:
    """Serves every expansion card image as `size` bytes of PNG but the `refused` URLs.

    The bytes are the URL itself, padded or cut to `size`, so a test can tell which upload an
    embed ended up naming.

    Returns:
        Every URL the expansion asked for, in order.
    """
    asked: list[str] = []

    def fetch(url: str) -> LoadedMedia:
        """Answers one download the way a CDN serving `url` would, or refuses it."""
        asked.append(url)
        if url in refused:
            raise requests.ConnectionError(f"refused: {url}")
        return LoadedMedia(data=url.encode().ljust(size, b"\0")[:size], mime_type="image/png")

    monkeypatch.setattr("discordbot.utils.expansion_cog.fetch_card_image", fetch)
    return asked


def serve_card_videos(
    monkeypatch: pytest.MonkeyPatch,
    refused: frozenset[str] = frozenset(),
    oversize: frozenset[str] = frozenset(),
    size: int = 40,
    sizes: dict[str, int] | None = None,
) -> list[dict[str, Any]]:
    """Serves every expansion target video as `size` bytes of MP4 unless refused or oversize.

    The bytes begin with the URL itself, padded or cut to the target size, so a test can tell
    which upload came from which video URL. Also enforces `max_bytes` so tests see the real
    oversize fallback when `size > max_bytes`.

    Returns:
        Every download call recorded as `{url, headers, timeout, max_bytes, filepath}`.
    """
    calls: list[dict[str, Any]] = []

    def fetch(  # noqa: PLR0913 -- mirrors stream_to_file signature
        url: str,
        filepath: Path,
        headers: dict[str, str],
        timeout: float,
        max_bytes: int | None = None,
        allow_empty: bool = True,
    ) -> Path:
        """Writes a stub MP4 into `filepath`, or raises on refused/oversize."""
        calls.append({
            "url": url,
            "headers": dict(headers),
            "timeout": timeout,
            "max_bytes": max_bytes,
            "filepath": filepath,
            "allow_empty": allow_empty,
        })
        if url in refused:
            raise requests.ConnectionError(f"refused: {url}")
        target_size = (sizes or {}).get(url, size)
        if url in oversize or (max_bytes is not None and target_size > max_bytes):
            raise DownloadTooLargeError(f"{url} exceeds {max_bytes} bytes")
        payload = url.encode().ljust(target_size, b"\0")[:target_size]
        filepath.write_bytes(payload)
        return filepath

    monkeypatch.setattr("discordbot.utils.expansion_cog.stream_to_file", fetch)
    return calls


def hosting_off_planner() -> MediaDeliveryPlanner:
    """A delivery planner with hosting off, for code under test that is handed a planner.

    A cog built inside a test needs none: the suite clears the environment, so the planner it
    builds from it has no base URL or serve dir and hosting is unavailable.
    """
    return MediaDeliveryPlanner(
        media_hosting=MediaHostingService(config=make_media_hosting_config(enabled=False))
    )


def hosting_service(
    serve_dir: Path, max_bytes: int | None = None, retention_hours: float | None = None
) -> MediaHostingService:
    """A host writer publishing into `serve_dir`, which it serves as `https://media.test/`.

    A cap left as None keeps the config's own default.
    """
    return MediaHostingService(
        config=make_media_hosting_config(
            enabled=True,
            base_url="https://media.test",
            serve_dir=str(serve_dir),
            max_bytes=max_bytes,
            retention_hours=retention_hours,
        )
    )


def hosting_planner(serve_dir: Path) -> MediaDeliveryPlanner:
    """A delivery planner hosting into `serve_dir`, which it serves as `https://media.test/`.

    The serve dir must already exist: the bot never creates one, so a missing one is a planner
    that cannot host.
    """
    return MediaDeliveryPlanner(media_hosting=hosting_service(serve_dir=serve_dir))


class StubDouyinDownloader:
    """Stands in for DouyinDownloader, serving canned metadata and files."""

    def __init__(  # noqa: PLR0913 -- one canned outcome per stage the cog can hit
        self,
        output_folder: str,
        post: DouyinMetadata | None = None,
        files: list[tuple[str, bytes]] | None = None,
        parse_error: Exception | None = None,
        download_error: Exception | None = None,
        total_images: int = 0,
    ) -> None:
        """Records the scratch dir and the canned outcome for each stage."""
        self.output_folder = output_folder
        self.post = post or DouyinMetadata(aweme_id="1", title="caption", author_name="somebody")
        self.files = files if files is not None else [("1.mp4", b"video-bytes")]
        self.parse_error = parse_error
        self.download_error = download_error
        self.total_images = total_images
        self.download_calls: list[dict[str, Any]] = []

    def parse_metadata(self, url: str) -> DouyinMetadata:
        """Returns the canned post, or raises the canned parse failure."""
        del url
        if self.parse_error is not None:
            raise self.parse_error
        return self.post

    def download(
        self,
        url: str,
        quality: str = "best",
        max_images: int | None = None,
        max_bytes: int | None = None,
        post: DouyinMetadata | None = None,
    ) -> DouyinDownload:
        """Records the request, then writes the canned files into the scratch dir or raises.

        At most `max_images` files are written, as the real gallery download caps itself.
        """
        self.download_calls.append({
            "url": url,
            "quality": quality,
            "max_images": max_images,
            "max_bytes": max_bytes,
            "post": post,
        })
        if self.download_error is not None:
            raise self.download_error
        written: list[Path] = []
        for name, payload in self.files[:max_images]:
            path = Path(self.output_folder) / name
            path.write_bytes(payload)
            written.append(path)
        source = post or self.post
        return DouyinDownload(
            is_photo=source.is_photo, filenames=written, total_images=self.total_images
        )


class StubDouyinOptions(TypedDict, total=False):
    """Canned per-stage outcomes for every `StubDouyinDownloader` a test stages."""

    post: DouyinMetadata | None
    files: list[tuple[str, bytes]] | None
    parse_error: Exception | None
    download_error: Exception | None
    total_images: int


def stub_douyin_downloads(
    made: list[StubDouyinDownloader], **canned: Unpack[StubDouyinOptions]
) -> Callable[..., StubDouyinDownloader]:
    """Stands in for the DouyinDownloader class, keeping every stub it builds in `made`.

    The Douyin link-source builder builds one to read the post and another to download it, so
    `made` keeps every stub; each serves the same canned outcomes.
    """

    def factory(output_folder: str) -> StubDouyinDownloader:
        """Builds the stub one read gets."""
        stub = StubDouyinDownloader(output_folder=output_folder, **canned)
        made.append(stub)
        return stub

    return factory


class StubVideoDownloader:
    """Stands in for yt-dlp `VideoDownloader`, serving canned metadata and video files."""

    def __init__(
        self,
        output_folder: str,
        metadata: VideoMetadata | None = None,
        files: list[tuple[str, bytes]] | None = None,
        parse_error: Exception | None = None,
        download_error: Exception | None = None,
    ) -> None:
        """Records the scratch dir and the canned outcome for each stage."""
        self.output_folder = output_folder
        self.metadata = metadata or VideoMetadata(
            title="video caption",
            uploader="alice",
            description="video caption",
            duration_seconds=15.0,
            webpage_url=TIKTOK_URL,
        )
        self.files = files if files is not None else [("7123456789012345678.mp4", b"video-bytes")]
        self.parse_error = parse_error
        self.download_error = download_error
        self.parse_calls: list[str] = []
        self.download_calls: list[dict[str, Any]] = []

    def parse_metadata(self, url: str) -> VideoMetadata:
        """Records `url` and returns the canned metadata, or raises the canned parse failure."""
        self.parse_calls.append(url)
        if self.parse_error is not None:
            raise self.parse_error
        return self.metadata

    def download(
        self,
        url: str,
        quality: str = "best",
        stop_signal: threading.Event | None = None,
        max_items: int = 1,
        max_bytes: int | None = None,
    ) -> DownloadResult:
        """Records the request, then writes the canned files into the scratch dir or raises."""
        self.download_calls.append({
            "url": url,
            "quality": quality,
            "stop_signal": stop_signal,
            "max_items": max_items,
            "max_bytes": max_bytes,
        })
        if self.download_error is not None:
            raise self.download_error
        written: list[Path] = []
        for name, payload in self.files[:max_items]:
            path = Path(self.output_folder) / name
            path.write_bytes(payload)
            written.append(path)
        return DownloadResult(filenames=written)


class StubVideoOptions(TypedDict, total=False):
    """Canned per-stage outcomes for every `StubVideoDownloader` a test stages."""

    metadata: VideoMetadata | None
    files: list[tuple[str, bytes]] | None
    parse_error: Exception | None
    download_error: Exception | None


def stub_video_downloads(
    made: list[StubVideoDownloader], **canned: Unpack[StubVideoOptions]
) -> Callable[..., StubVideoDownloader]:
    """Stands in for `VideoDownloader`, keeping every stub it builds in `made`."""

    def factory(output_folder: str) -> StubVideoDownloader:
        """Builds the stub one read gets."""
        stub = StubVideoDownloader(output_folder=output_folder, **canned)
        made.append(stub)
        return stub

    return factory


def serve_conversation(
    monkeypatch: pytest.MonkeyPatch,
    downloader: type[PlatformDownloader],
    post: PlatformConversation[Any] | None = None,
    error: Exception | None = None,
) -> None:
    """Points a link-source builder's reader at a canned outcome instead of the network."""
    outcome = error if error is not None else post
    assert outcome is not None, "stage a post or an error"

    def parse_metadata(self: PlatformDownloader, url: str) -> PlatformConversation[Any]:
        """Answers with the canned post, or raises the canned error."""
        del self, url
        if isinstance(outcome, Exception):
            raise outcome
        return outcome

    monkeypatch.setattr(target=downloader, name="parse_metadata", value=parse_metadata)


def sjs_script(payload: object) -> str:
    """Wraps one JSON payload in the `data-sjs` script block a post page serialises it in."""
    return f'<script type="application/json" data-sjs>{json.dumps(obj=payload)}</script>'


def sjs_page(blocks: Sequence[object]) -> str:
    """A post page carrying `blocks` as script blocks, after one that does not parse.

    The unparsable block is what a reader must skip rather than fail on, as it does among the
    dozens a real page carries.
    """
    scripts = "".join(sjs_script(payload=block) for block in blocks)
    return f'<html><script type="application/json">{{"broken"</script>{scripts}</html>'


def serve_page(
    monkeypatch: pytest.MonkeyPatch,
    downloader: type[PlatformDownloader],
    html: str,
    final_url: str | None = None,
) -> list[str]:
    """Points a page reader's one network call at canned HTML.

    The fetch lands on `final_url` when one is given, the way a redirect leaves it, and otherwise
    where it was asked to go.

    Returns:
        Every URL the reader fetched, in order, so a test can tell which form of a link it asked
        for.
    """
    fetched: list[str] = []

    def fetch_page(self: PlatformDownloader, url: str) -> FetchedPage:
        """Records the URL asked for, then answers with the canned page."""
        del self
        fetched.append(url)
        return FetchedPage(html=html, final_url=final_url or url)

    monkeypatch.setattr(target=downloader, name="_fetch_page", value=fetch_page)
    return fetched


def block_separator(blocks: list[Any]) -> str:
    """The separator text a builder led with."""
    return blocks[0]["content"][0]["text"]


def block_body(blocks: list[Any]) -> str:
    """The rendered post text a builder injected."""
    return blocks[1]["content"][0]["text"]


def block_parts(blocks: list[Any]) -> list[Any]:
    """Every content part of the injected user block, text and uploads alike."""
    return list(blocks[1]["content"])


class FakeUploads:
    """Records every media upload a builder performs and hands back canned uris."""

    def __init__(self, fail: bool = False) -> None:
        """Initializes the upload record and whether every upload should fail."""
        self.calls: list[tuple[object, str, str]] = []
        self.media_keys: list[str] = []
        self.fail = fail

    async def __call__(
        self,
        client: object,
        media_key: str,
        fetch: Callable[[], Awaitable[Path | None]],
        mime_type: str,
        timeout_seconds: float,
    ) -> dict[str, str] | None:
        """Stands in for `upload_reusable_input_file`, reusing nothing: every call fetches."""
        self.media_keys.append(media_key)
        source = await fetch()
        if source is None:
            return None
        return await self.upload(
            client=client,
            source=source,
            mime_type=mime_type,
            filename=source.name,
            timeout_seconds=timeout_seconds,
        )

    async def upload(
        self, client: object, source: object, mime_type: str, filename: str, timeout_seconds: float
    ) -> dict[str, str] | None:
        """Records the upload of a fetched clip, returning a Files-API-shaped part."""
        del client, timeout_seconds
        self.calls.append((source, mime_type, filename))
        if self.fail:
            return None
        return {
            "type": "input_file",
            "file_id": f"https://files.test/{filename}",
            "filename": filename,
        }


class FirstUploadHeld(FakeUploads):
    """Holds the first upload until `release` is set; every later upload goes straight through.

    For a test that keeps one build sitting in its upload while another link runs.
    """

    def __init__(self) -> None:
        """Starts with nothing uploaded and the first upload not yet released."""
        super().__init__()
        self.started = asyncio.Event()
        self.release = asyncio.Event()

    async def upload(
        self, client: object, source: object, mime_type: str, filename: str, timeout_seconds: float
    ) -> dict[str, str] | None:
        """Blocks inside the first upload until the test releases it."""
        first = not self.started.is_set()
        self.started.set()
        if first:
            await self.release.wait()
        return await super().upload(
            client=client,
            source=source,
            mime_type=mime_type,
            filename=filename,
            timeout_seconds=timeout_seconds,
        )


def accept_image_uploads(
    monkeypatch: pytest.MonkeyPatch, refused: Callable[[str], bool] | None = None
) -> list[str]:
    """Makes the shared image loader answer for every attachment renderer without touching the network.

    A source `refused` accepts fails its fetch the way an expired CDN URL does.

    Returns:
        Every source fetched, refused ones included, in order.
    """
    fetched: list[str] = []

    async def load_image_bytes(source: object, archive_meta: object = None) -> LoadedMedia:
        """Pretends the CDN answered, unless this source is one it refuses."""
        del archive_meta
        source_key = str(source)
        fetched.append(source_key)
        if refused is not None and refused(source_key):
            raise RuntimeError(f"cdn url expired: {source_key}")
        return LoadedMedia(data=b"image-bytes", mime_type="image/jpeg")

    for module in (attachment_base, attachment_inline, attachment_gemini):
        monkeypatch.setattr(target=module, name="load_image_bytes", value=load_image_bytes)
    return fetched


def race_every_scratch_teardown(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """Makes every scratch removal fail the way one racing a live writer does.

    Returns the list each attempt records itself in, so a test can tell a teardown that ran
    and failed from one that was never reached.
    """
    removed: list[str] = []

    class _RacedTemporaryDirectory(tempfile.TemporaryDirectory[str]):
        """Loses the race the way a file arriving after the scan makes the closing rmdir lose it."""

        def cleanup(self) -> None:
            """Removes the tree, then raises what an ENOTEMPTY on the last step raises."""
            removed.append(self.name)
            super().cleanup()
            raise OSError("directory not empty")

    monkeypatch.setattr(
        scratch_dir, "tempfile", SimpleNamespace(TemporaryDirectory=_RacedTemporaryDirectory)
    )
    return removed
