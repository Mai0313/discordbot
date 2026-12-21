"""Tests for the Bilibili-context builder that feeds linked videos to the answer model."""

import asyncio
from pathlib import Path
import threading

import pytest
from openai.types.responses import EasyInputMessageParam

from discordbot.typings.context_budgets import MAX_BILIBILI_DESCRIPTION_CHARS
from discordbot.cogs.gen_reply.files_api import upload_reusable_input_file
from discordbot.services.platforms.ytdlp import VideoMetadata, DownloadResult, VideoDownloader
from discordbot.cogs.gen_reply.speculation import run_until_deadline
from discordbot.cogs.gen_reply.link_sources import bilibili as bilibili_builder
from discordbot.cogs.gen_reply.link_sources.bilibili import (
    BILIBILI_CONTEXT_SEPARATOR,
    BILIBILI_UNREADABLE_NOTICE,
    BILIBILI_TOO_LONG_SEPARATOR,
    BILIBILI_TEXT_ONLY_SEPARATOR,
    MAX_BILIBILI_INGEST_DURATION_SECONDS,
    build_bilibili_context_messages,
)

from tests.helpers.casting import as_client, make_stub_gemini_client
from tests.helpers.gen_reply import FakeGeminiFiles, FakeGeminiClient, forget_reusable_uploads
from tests.helpers.link_sources import (
    FakeUploads,
    FirstUploadHeld,
    block_body,
    block_parts,
    block_separator,
    link_build_deadline,
)

_URL = "https://www.bilibili.com/video/BV1jpK86hEc8"


def _metadata(
    duration: float = 63.0,
    is_live: bool = False,
    description: str = "影片簡介",
    webpage_url: str = "",
    from_playlist: bool = False,
) -> VideoMetadata:
    """Builds the parsed metadata the builder renders into its text block."""
    return VideoMetadata(
        title="一支B站影片",
        uploader="某個UP主",
        description=description,
        duration_seconds=duration,
        webpage_url=webpage_url,
        is_live=is_live,
        from_playlist=from_playlist,
    )


def _stub_bilibili(  # noqa: PLR0913 -- one canned outcome per stage the builder can hit
    monkeypatch: pytest.MonkeyPatch,
    metadata: VideoMetadata | None = None,
    parse_error: Exception | None = None,
    download_error: Exception | None = None,
    file_size: int = 11,
    uploads: FakeUploads | None = None,
) -> tuple[FakeUploads, dict[str, list[str]]]:
    """Stubs the downloader and the Files API upload so no network or SDK is touched."""
    resolved = metadata or _metadata()
    recorded: dict[str, list[str]] = {"downloads": []}

    def fake_parse_metadata(self: VideoDownloader, url: str) -> VideoMetadata:
        """Returns the canned metadata, or raises the canned parse failure."""
        del url
        if parse_error is not None:
            raise parse_error
        return resolved

    def fake_download(
        self: VideoDownloader,
        url: str,
        quality: str = "best",
        stop_signal: object = None,
        **_kwargs: object,
    ) -> DownloadResult:
        """Writes a canned clip into the builder's scratch dir, or raises."""
        del url, stop_signal
        recorded["downloads"].append(quality)
        if download_error is not None:
            raise download_error
        path = Path(self.output_folder) / "BV1jpK86hEc8.mp4"
        path.write_bytes(b"x" * file_size)
        return DownloadResult(filenames=[path])

    monkeypatch.setattr(target=VideoDownloader, name="parse_metadata", value=fake_parse_metadata)
    monkeypatch.setattr(target=VideoDownloader, name="download", value=fake_download)
    resolved_uploads = uploads or FakeUploads()
    monkeypatch.setattr(bilibili_builder, "upload_reusable_input_file", resolved_uploads)
    return resolved_uploads, recorded


async def _build(media: bool = True) -> list[EasyInputMessageParam]:
    """Runs the builder with the defaults most tests share."""
    return await build_bilibili_context_messages(
        url=_URL,
        video_client=make_stub_gemini_client() if media else None,
        deadline=link_build_deadline(),
    )


async def test_the_clip_is_uploaded_and_referenced_by_files_uri(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The video rides as an input_file holding a Files API uri, never a Bilibili URL."""
    uploads, recorded = _stub_bilibili(monkeypatch)

    blocks = await _build()

    assert block_separator(blocks=blocks) == BILIBILI_CONTEXT_SEPARATOR
    parts = block_parts(blocks=blocks)
    assert parts[0]["type"] == "input_text"
    assert "一支B站影片" in parts[0]["text"]
    assert "某個UP主" in parts[0]["text"]
    assert "1:03" in parts[0]["text"]
    assert _URL in parts[0]["text"]

    media = [part for part in parts if part["type"] == "input_file"]
    assert [part["file_id"] for part in media] == ["https://files.test/BV1jpK86hEc8.mp4"]
    assert all("file_url" not in part for part in media)
    # The clip is streamed from disk and its mime is real; the extension is load-bearing on the
    # native Interactions path, which classifies a part by it.
    source, mime_type, filename = uploads.calls[0]
    assert isinstance(source, Path)
    assert mime_type == "video/mp4"
    assert filename.endswith(".mp4")
    # The ingest preset, not the expansion-grade one: the model samples frames anyway.
    assert recorded["downloads"] == [bilibili_builder.AI_INGEST_QUALITY]


async def test_a_clip_asked_about_again_is_not_downloaded_again(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A second ask about the same link reuses the first upload instead of downloading again."""
    forget_reusable_uploads(monkeypatch=monkeypatch)
    _, recorded = _stub_bilibili(monkeypatch)
    monkeypatch.setattr(bilibili_builder, "upload_reusable_input_file", upload_reusable_input_file)
    files = FakeGeminiFiles()

    for _ in range(2):
        blocks = await build_bilibili_context_messages(
            url=_URL,
            video_client=as_client(fake=FakeGeminiClient(files=files)),
            deadline=link_build_deadline(),
        )
        media = [part for part in block_parts(blocks=blocks) if part["type"] == "input_file"]
        assert [part["file_id"] for part in media] == ["https://files.test/BV1jpK86hEc8.mp4"]

    assert len(recorded["downloads"]) == 1
    assert len(files.upload_calls) == 1


async def test_another_link_is_never_answered_with_the_first_links_clip(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Reuse is per link: a different video link gets its own download."""
    forget_reusable_uploads(monkeypatch=monkeypatch)
    _, recorded = _stub_bilibili(monkeypatch)
    monkeypatch.setattr(bilibili_builder, "upload_reusable_input_file", upload_reusable_input_file)

    for url in (_URL, "https://www.bilibili.com/video/BV1xx411c7mD"):
        await build_bilibili_context_messages(
            url=url,
            video_client=as_client(fake=FakeGeminiClient(files=FakeGeminiFiles())),
            deadline=link_build_deadline(),
        )

    assert len(recorded["downloads"]) == 2


async def test_metadata_failure_never_claims_the_video_is_deleted(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """yt-dlp failures are opaque extractor wording, so no failure may be reported as deleted.

    Region locks, member-only videos, live rooms behind a short link and transport errors all
    surface the same way; asserting a working link is dead would send the user off to re-check
    a link that is very likely fine.
    """
    _stub_bilibili(monkeypatch, parse_error=RuntimeError("ERROR: [BiliBili] something opaque"))

    blocks = await _build()

    assert len(blocks) == 1
    assert block_separator(blocks=blocks) == BILIBILI_UNREADABLE_NOTICE


async def test_a_too_long_video_skips_the_download(monkeypatch: pytest.MonkeyPatch) -> None:
    """A video over the duration cap is never downloaded and gets the deterministic wording."""
    uploads, recorded = _stub_bilibili(
        monkeypatch, metadata=_metadata(duration=MAX_BILIBILI_INGEST_DURATION_SECONDS + 1)
    )

    blocks = await _build()

    assert block_separator(blocks=blocks) == BILIBILI_TOO_LONG_SEPARATOR
    assert "一支B站影片" in block_body(blocks=blocks)
    assert recorded["downloads"] == []
    assert uploads.calls == []


async def test_a_live_stream_skips_the_download(monkeypatch: pytest.MonkeyPatch) -> None:
    """A live stream has no finished file to watch, so it takes the too-long path."""
    _, recorded = _stub_bilibili(monkeypatch, metadata=_metadata(is_live=True))

    blocks = await _build()

    assert block_separator(blocks=blocks) == BILIBILI_TOO_LONG_SEPARATOR
    assert recorded["downloads"] == []


async def test_a_failed_download_still_supplies_the_text(monkeypatch: pytest.MonkeyPatch) -> None:
    """The metadata is injected unconditionally, so the model never claims it cannot open a link.

    The separator must not claim the clip was watched, or the model will describe footage it
    never received.
    """
    _stub_bilibili(monkeypatch, download_error=RuntimeError("network down"))

    blocks = await _build()

    assert block_separator(blocks=blocks) == BILIBILI_TEXT_ONLY_SEPARATOR
    parts = block_parts(blocks=blocks)
    assert [part["type"] for part in parts] == ["input_text"]
    assert "一支B站影片" in parts[0]["text"]


async def test_an_oversize_file_is_not_uploaded(monkeypatch: pytest.MonkeyPatch) -> None:
    """A finished file past the Files API ceiling degrades to text with no upload attempt.

    yt-dlp offers no byte cap, so unlike Douyin the ceiling is enforced on the finished file.
    """
    monkeypatch.setattr(bilibili_builder, "FILES_API_MAX_BYTES", 4)
    uploads, _ = _stub_bilibili(monkeypatch, file_size=11)

    blocks = await _build()

    assert block_separator(blocks=blocks) == BILIBILI_TEXT_ONLY_SEPARATOR
    assert uploads.calls == []


async def test_a_failed_upload_degrades_to_the_text(monkeypatch: pytest.MonkeyPatch) -> None:
    """A download that works but an upload that fails must not claim the clip was watched."""
    _stub_bilibili(monkeypatch, uploads=FakeUploads(fail=True))

    blocks = await _build()

    assert block_separator(blocks=blocks) == BILIBILI_TEXT_ONLY_SEPARATOR


async def test_without_media_client_skips_the_media_and_keeps_the_text(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """With no media client the metadata still rides, and no clip is downloaded or uploaded."""
    uploads, recorded = _stub_bilibili(monkeypatch)

    blocks = await _build(media=False)

    assert block_separator(blocks=blocks) == BILIBILI_TEXT_ONLY_SEPARATOR
    assert recorded["downloads"] == []
    assert uploads.calls == []


async def test_the_scratch_directory_is_removed(monkeypatch: pytest.MonkeyPatch) -> None:
    """The downloaded clip lives in a per-build temp dir that never outlives the build."""
    uploads, _ = _stub_bilibili(monkeypatch)

    await _build()

    source, _mime, _name = uploads.calls[0]
    assert isinstance(source, Path)
    assert not source.exists()
    assert not source.parent.exists()


async def test_the_description_is_trimmed_to_its_budget(monkeypatch: pytest.MonkeyPatch) -> None:
    """A tag-stuffed multi-thousand-character description keeps only its head."""
    _stub_bilibili(
        monkeypatch, metadata=_metadata(description="宣" * (MAX_BILIBILI_DESCRIPTION_CHARS + 500))
    )

    blocks = await _build()

    text = block_body(blocks=blocks)
    assert "宣" * MAX_BILIBILI_DESCRIPTION_CHARS in text
    assert "宣" * (MAX_BILIBILI_DESCRIPTION_CHARS + 1) not in text


async def test_a_resolved_short_link_lists_both_urls(monkeypatch: pytest.MonkeyPatch) -> None:
    """A b23.tv paste keeps the pasted URL and adds the canonical page it resolved to."""
    _stub_bilibili(monkeypatch, metadata=_metadata(webpage_url=_URL))
    short_url = "https://b23.tv/abc123X"

    blocks = await build_bilibili_context_messages(
        url=short_url, video_client=make_stub_gemini_client(), deadline=link_build_deadline()
    )

    text = block_body(blocks=blocks)
    assert short_url in text
    assert _URL in text


async def test_a_link_resolving_to_a_non_video_page_gets_the_neutral_notice(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A b23.tv short link resolving to a space or collection must not impersonate a video.

    yt-dlp reads those pages SUCCESSFULLY as playlists, so without the canonical-URL check
    the builder would present the space's first video as "the linked video" — confident
    misinformation, the exact over-claim the notices exist to prevent.
    """
    uploads, recorded = _stub_bilibili(
        monkeypatch,
        metadata=_metadata(webpage_url="https://space.bilibili.com/672328094", from_playlist=True),
    )

    blocks = await _build()

    assert len(blocks) == 1
    assert block_separator(blocks=blocks) == BILIBILI_UNREADABLE_NOTICE
    assert recorded["downloads"] == []
    assert uploads.calls == []


async def test_a_bangumi_redirected_single_video_is_still_ingested(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A /video/ link Bilibili redirects to a bangumi page is still the linked video.

    yt-dlp resolves some `/video/BV…` links to a `/bangumi/play/ep…` canonical URL
    server-side; the result is a single video, not a playlist, so the non-video-page guard
    must not reject it — that would tell the user a perfectly watchable video is unreadable.
    """
    uploads, recorded = _stub_bilibili(
        monkeypatch,
        metadata=_metadata(webpage_url="https://www.bilibili.com/bangumi/play/ep288525"),
    )

    blocks = await _build()

    assert block_separator(blocks=blocks) == BILIBILI_CONTEXT_SEPARATOR
    assert recorded["downloads"] == [bilibili_builder.AI_INGEST_QUALITY]
    assert len(uploads.calls) == 1


async def test_the_media_step_timeout_degrades_to_the_text(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A download slower than the internal media bound still yields the honest text block.

    This is the branch upholding the contract that the media step is bounded inside the
    builder, so a slow fetch degrades to text instead of being cancelled with nothing.
    """
    uploads, _ = _stub_bilibili(monkeypatch)

    def slow_download(
        self: VideoDownloader,
        url: str,
        quality: str = "best",
        stop_signal: threading.Event | None = None,
        **_kwargs: object,
    ) -> DownloadResult:
        """Outlasts the media bound so the internal timeout fires, until it is told to stop."""
        del url, quality
        if stop_signal is not None:
            stop_signal.wait(timeout=5.0)
        path = Path(self.output_folder) / "late.mp4"
        path.write_bytes(b"late")
        return DownloadResult(filenames=[path])

    monkeypatch.setattr(target=VideoDownloader, name="download", value=slow_download)

    blocks = await build_bilibili_context_messages(
        url=_URL,
        video_client=make_stub_gemini_client(),
        deadline=link_build_deadline(media_seconds=0.05),
    )

    assert block_separator(blocks=blocks) == BILIBILI_TEXT_ONLY_SEPARATOR
    assert uploads.calls == []


async def test_a_read_that_spent_the_media_budget_starts_no_download(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A read that ended inside the margin returns its text without ever starting the clip.

    An abandoned download waits for its worker to notice the stop, and a worker still extracting
    does not notice it at all. Started this late, that wait would run past the deadline the build
    is cancelled at, turning the text already read into the timeout notice.
    """
    _stub_bilibili(monkeypatch)
    started = threading.Event()
    release = threading.Event()

    def deaf_download(
        self: VideoDownloader,
        url: str,
        quality: str = "best",
        stop_signal: object = None,
        **_kwargs: object,
    ) -> DownloadResult:
        """Ignores the stop signal until the test releases it."""
        del self, url, quality, stop_signal
        started.set()
        release.wait(timeout=5.0)  # a backstop, so a bug here cannot hang the suite
        raise AssertionError("should never have started")

    monkeypatch.setattr(target=VideoDownloader, name="download", value=deaf_download)
    # Already inside the margin the media step keeps before the deadline.
    deadline = asyncio.get_running_loop().time() + 0.5

    try:
        blocks = await run_until_deadline(
            awaitable=build_bilibili_context_messages(
                url=_URL, video_client=make_stub_gemini_client(), deadline=deadline
            ),
            deadline=deadline,
        )
    finally:
        release.set()

    assert block_separator(blocks=blocks) == BILIBILI_TEXT_ONLY_SEPARATOR
    assert not started.is_set()


async def test_a_raising_upload_degrades_to_the_text(monkeypatch: pytest.MonkeyPatch) -> None:
    """An upload that raises (the realistic SDK failure) must not claim the clip was watched."""

    class _RaisingUploads(FakeUploads):
        async def upload(self, *args: object, **kwargs: object) -> dict[str, str] | None:
            """Raises the way a genai SDK failure would."""
            del args, kwargs
            raise RuntimeError("upload exploded")

    _stub_bilibili(monkeypatch, uploads=_RaisingUploads())

    blocks = await _build()

    assert block_separator(blocks=blocks) == BILIBILI_TEXT_ONLY_SEPARATOR


async def test_a_cancelled_build_signals_the_download_to_stop(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Cancelling the build makes the blocked yt-dlp worker abort instead of running on.

    `asyncio.to_thread` cannot cancel its worker, so without the stop signal a discarded
    build would leave a zombie download holding a thread-pool slot and writing into (or
    re-creating) a scratch dir that was already removed.
    """
    started = threading.Event()
    observed: list[bool] = []
    _stub_bilibili(monkeypatch)

    def blocking_download(
        self: VideoDownloader,
        url: str,
        quality: str = "best",
        stop_signal: threading.Event | None = None,
        **_kwargs: object,
    ) -> DownloadResult:
        """Runs until the stop signal arrives, recording whether it ever did."""
        del url, quality
        started.set()
        observed.append(stop_signal is not None and stop_signal.wait(timeout=5.0))
        raise RuntimeError("download stopped")

    monkeypatch.setattr(target=VideoDownloader, name="download", value=blocking_download)

    build_task = asyncio.create_task(_build())
    await asyncio.to_thread(started.wait, 5.0)
    build_task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await build_task

    assert observed == [True]


async def test_the_bilibili_bound_is_never_held_twice_on_one_path(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """One build must never acquire the shared Bilibili bound twice; that self-deadlocks.

    `asyncio.Semaphore` is not reentrant: the metadata probe deliberately stays off the
    bound, and only the download takes it, so re-wrapping the whole build in it would hang
    the moment the bound is saturated. Driven at capacity 1 so the failure is deterministic
    rather than a timing race, and bounded by wait_for so it surfaces as a red test instead
    of a hung suite.
    """
    monkeypatch.setattr(bilibili_builder, "BILIBILI_FETCH_CONCURRENCY", 1)
    _stub_bilibili(monkeypatch)

    blocks = await asyncio.wait_for(_build(), timeout=5.0)

    assert block_separator(blocks=blocks) == BILIBILI_CONTEXT_SEPARATOR


async def test_the_fetch_bound_is_released_before_the_upload(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A slow upload must not keep another link waiting on the Bilibili bound.

    The bound exists for the host's disk and bandwidth; the upload talks to Google, so holding
    it across the upload would throttle unrelated links for no protective reason. Capacity 1
    and a second link that ingests its own media are what make that visible: only the first
    upload stalls, so a bound held across it would leave the second link waiting on the
    semaphore until the test released the first, and the wait_for below would fail.
    """
    monkeypatch.setattr(bilibili_builder, "BILIBILI_FETCH_CONCURRENCY", 1)
    _stub_bilibili(monkeypatch)
    uploads = FirstUploadHeld()
    monkeypatch.setattr(bilibili_builder, "upload_reusable_input_file", uploads)
    slow = asyncio.create_task(_build())
    try:
        await asyncio.wait_for(uploads.started.wait(), timeout=5.0)

        # A different link, ingesting media of its own, must take the bound and get all the
        # way through while the first build sits in its upload.
        other = await asyncio.wait_for(
            build_bilibili_context_messages(
                url="https://www.bilibili.com/video/av170001",
                video_client=make_stub_gemini_client(),
                deadline=link_build_deadline(),
            ),
            timeout=5.0,
        )
        assert block_separator(blocks=other) == BILIBILI_CONTEXT_SEPARATOR
    finally:
        uploads.release.set()
        await asyncio.wait_for(slow, timeout=5.0)


async def test_rendered_video_never_claims_which_message_carried_the_link(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Rendered Bilibili text stays neutral whether the URL came from hop 0, 1, or 2."""
    _stub_bilibili(monkeypatch)
    body = block_body(blocks=await _build())
    for claim in ("in the user's message", "the user linked", "the user's link"):
        assert claim not in body
