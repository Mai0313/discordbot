"""Tests for how the Facebook-context builder renders a linked post for the answer model."""

import asyncio
from pathlib import Path
import threading

import pytest

from discordbot.utils.file_downloads import DownloadTooLargeError
from discordbot.cogs.gen_reply.files_api import FILES_API_MAX_BYTES, upload_reusable_input_file
from discordbot.services.platforms.ytdlp import DownloadResult, VideoDownloader
from discordbot.cogs.gen_reply.link_sources import AI_INGEST_QUALITY, video_ingest
from discordbot.cogs.gen_reply.link_sources import facebook as facebook_builder
from discordbot.services.platforms.facebook import FacebookOutput, FacebookDownloader
from discordbot.cogs.gen_reply.link_sources.facebook import (
    FACEBOOK_CONTEXT_SEPARATOR,
    FACEBOOK_TEXT_ONLY_SEPARATOR,
    build_facebook_context_messages,
)
from discordbot.cogs.gen_reply.link_sources.image_ingest import image_count_line
from discordbot.cogs.gen_reply.link_sources.video_ingest import video_count_line

from tests.helpers.casting import as_client, make_stub_gemini_client
from tests.helpers.gen_reply import FakeGeminiFiles, FakeGeminiClient, forget_reusable_uploads
from tests.helpers.reply_fakes import _fake_uploader
from tests.helpers.link_sources import (
    FACEBOOK_URL,
    FakeUploads,
    FirstUploadHeld,
    block_body,
    block_parts,
    facebook_post,
    block_separator,
    serve_conversation,
    link_build_deadline,
    accept_image_uploads,
)

_VIDEO_URL = "https://www.facebook.com/reel/1234567890"


async def test_the_post_names_its_author_and_its_group(monkeypatch: pytest.MonkeyPatch) -> None:
    """The group is where a post lives, and a reader cannot get it from the post itself."""
    serve_conversation(monkeypatch, downloader=FacebookDownloader, post=facebook_post())

    blocks = await build_facebook_context_messages(
        url=FACEBOOK_URL, image_renderer=None, video_client=None, deadline=link_build_deadline()
    )

    body = block_body(blocks=blocks)
    assert "Somebody" in body
    assert "Some Group" in body


async def test_the_block_says_the_comments_are_partial(monkeypatch: pytest.MonkeyPatch) -> None:
    """The page preloads a handful of a much longer thread, and the model must be told."""
    comments = [FacebookOutput(comment_id="111", text="only one shown", author_name="A")]
    serve_conversation(
        monkeypatch, downloader=FacebookDownloader, post=facebook_post(comments=comments)
    )

    blocks = await build_facebook_context_messages(
        url=FACEBOOK_URL, image_renderer=None, video_client=None, deadline=link_build_deadline()
    )

    assert "not the whole discussion" in block_body(blocks=blocks)
    assert "never the whole discussion" in block_separator(blocks=blocks)


def _stub_facebook_ytdlp(
    monkeypatch: pytest.MonkeyPatch,
    download_error: Exception | None = None,
    uploads: FakeUploads | None = None,
) -> tuple[list[dict[str, object]], FakeUploads]:
    """Stubs `VideoDownloader.download` and `upload_reusable_input_file` for Facebook clips."""
    calls: list[dict[str, object]] = []

    def fake_download(  # noqa: PLR0913 -- mirrors VideoDownloader.download signature
        self: VideoDownloader,
        url: str,
        quality: str = "best",
        stop_signal: object = None,
        max_items: int = 1,
        max_bytes: int | None = None,
    ) -> DownloadResult:
        del stop_signal
        calls.append({
            "url": url,
            "quality": quality,
            "max_items": max_items,
            "max_bytes": max_bytes,
            "output_folder": self.output_folder,
        })
        if download_error is not None:
            raise download_error
        path = Path(self.output_folder) / "fb_clip.mp4"
        path.write_bytes(b"fake-fb-mp4")
        return DownloadResult(filenames=[path])

    resolved_uploads = uploads or FakeUploads()
    monkeypatch.setattr(target=VideoDownloader, name="download", value=fake_download)
    monkeypatch.setattr(video_ingest, "upload_reusable_input_file", resolved_uploads)
    return calls, resolved_uploads


async def test_facebook_video_downloads_via_ytdlp_with_ai_ingest_preset_and_reuse_key(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Facebook video permalinks download via yt-dlp (`AI_INGEST_QUALITY`, `max_items=1`, Files API cap)."""
    serve_conversation(
        monkeypatch,
        downloader=FacebookDownloader,
        post=facebook_post(image_urls=[], video_urls=[_VIDEO_URL]),
    )
    calls, uploads = _stub_facebook_ytdlp(monkeypatch=monkeypatch)

    blocks = await build_facebook_context_messages(
        url=FACEBOOK_URL,
        image_renderer=None,
        video_client=make_stub_gemini_client(),
        deadline=link_build_deadline(),
    )

    assert block_separator(blocks=blocks) == FACEBOOK_CONTEXT_SEPARATOR
    body = block_body(blocks=blocks)
    assert video_count_line(carried=1, attached=1) in body
    assert "could not be watched" not in body
    assert [part for part in block_parts(blocks=blocks) if part["type"] == "input_file"] == [
        {
            "type": "input_file",
            "file_id": "https://files.test/fb_clip.mp4",
            "filename": "fb_clip.mp4",
        }
    ]
    assert uploads.media_keys == [f"facebook:{_VIDEO_URL}"]
    assert len(calls) == 1
    assert calls[0]["url"] == _VIDEO_URL
    assert calls[0]["quality"] == AI_INGEST_QUALITY
    assert calls[0]["max_items"] == 1
    assert calls[0]["max_bytes"] == FILES_API_MAX_BYTES
    assert not await asyncio.to_thread(Path(str(calls[0]["output_folder"])).exists)


async def test_facebook_video_reuses_upload_on_second_ask(monkeypatch: pytest.MonkeyPatch) -> None:
    """A repeated ask about the same Facebook video permalink skips yt-dlp download."""
    forget_reusable_uploads(monkeypatch=monkeypatch)
    serve_conversation(
        monkeypatch,
        downloader=FacebookDownloader,
        post=facebook_post(image_urls=[], video_urls=[_VIDEO_URL]),
    )
    calls, _ = _stub_facebook_ytdlp(monkeypatch=monkeypatch)
    monkeypatch.setattr(video_ingest, "upload_reusable_input_file", upload_reusable_input_file)
    files = FakeGeminiFiles()
    client = as_client(fake=FakeGeminiClient(files=files))

    for _ in range(2):
        blocks = await build_facebook_context_messages(
            url=FACEBOOK_URL,
            image_renderer=None,
            video_client=client,
            deadline=link_build_deadline(),
        )
        assert block_separator(blocks=blocks) == FACEBOOK_CONTEXT_SEPARATOR

    assert len(calls) == 1
    assert len(files.upload_calls) == 1


async def test_facebook_video_without_client_or_on_failure_degrades_preserving_comments_and_images(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """With `video_client=None` or yt-dlp failure/oversize, text, comments, and images survive."""
    comments = [FacebookOutput(comment_id="1", text="preloaded comment", author_name="B")]
    serve_conversation(
        monkeypatch,
        downloader=FacebookDownloader,
        post=facebook_post(
            image_urls=["https://scontent.example/a.jpg"],
            video_urls=[_VIDEO_URL],
            comments=comments,
        ),
    )
    accept_image_uploads(monkeypatch=monkeypatch)
    calls, _ = _stub_facebook_ytdlp(
        monkeypatch=monkeypatch, download_error=DownloadTooLargeError("too big")
    )

    no_client = await build_facebook_context_messages(
        url=FACEBOOK_URL, image_renderer=None, video_client=None, deadline=link_build_deadline()
    )
    assert calls == []
    assert block_separator(blocks=no_client) == FACEBOOK_TEXT_ONLY_SEPARATOR
    assert video_count_line(carried=1, attached=0, urls=[_VIDEO_URL]) in block_body(
        blocks=no_client
    )

    oversize = await build_facebook_context_messages(
        url=FACEBOOK_URL,
        image_renderer=_fake_uploader(),
        video_client=make_stub_gemini_client(),
        deadline=link_build_deadline(),
    )
    assert len(calls) == 1
    assert block_separator(blocks=oversize) == FACEBOOK_CONTEXT_SEPARATOR
    assert "preloaded comment" in block_body(blocks=oversize)
    assert image_count_line(carried=1, attached=1) in block_body(blocks=oversize)
    assert video_count_line(carried=1, attached=0, urls=[_VIDEO_URL]) in block_body(
        blocks=oversize
    )


async def test_facebook_fetch_bound_is_released_before_upload(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A slow Google upload must not hold `facebook_fetch_semaphore` against other Facebook downloads."""
    monkeypatch.setattr(facebook_builder, "FACEBOOK_FETCH_CONCURRENCY", 1)
    serve_conversation(
        monkeypatch,
        downloader=FacebookDownloader,
        post=facebook_post(image_urls=[], video_urls=[_VIDEO_URL]),
    )
    uploads = FirstUploadHeld()
    _stub_facebook_ytdlp(monkeypatch=monkeypatch, uploads=uploads)

    slow = asyncio.create_task(
        build_facebook_context_messages(
            url=FACEBOOK_URL,
            image_renderer=None,
            video_client=make_stub_gemini_client(),
            deadline=link_build_deadline(),
        )
    )
    try:
        await asyncio.wait_for(uploads.started.wait(), timeout=5.0)
        other = await asyncio.wait_for(
            build_facebook_context_messages(
                url="https://www.facebook.com/groups/1/posts/999/",
                image_renderer=None,
                video_client=make_stub_gemini_client(),
                deadline=link_build_deadline(),
            ),
            timeout=5.0,
        )
        assert block_separator(blocks=other) == FACEBOOK_CONTEXT_SEPARATOR
    finally:
        uploads.release.set()
        await asyncio.wait_for(slow, timeout=5.0)


async def test_facebook_timeout_signals_ytdlp_worker_to_stop_and_degrades_to_text(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """When the media step times out, `download_with_stop_signal` sets stop_signal and text survives."""
    serve_conversation(
        monkeypatch,
        downloader=FacebookDownloader,
        post=facebook_post(image_urls=[], video_urls=[_VIDEO_URL]),
    )
    observed_stop: list[bool] = []
    uploads = FakeUploads()
    monkeypatch.setattr(video_ingest, "upload_reusable_input_file", uploads)

    def slow_download(
        self: VideoDownloader,
        url: str,
        quality: str = "best",
        stop_signal: threading.Event | None = None,
        **_kwargs: object,
    ) -> DownloadResult:
        del self, url, quality
        observed_stop.append(stop_signal is not None and stop_signal.wait(timeout=5.0))
        raise RuntimeError("stopped")

    monkeypatch.setattr(target=VideoDownloader, name="download", value=slow_download)

    blocks = await build_facebook_context_messages(
        url=FACEBOOK_URL,
        image_renderer=None,
        video_client=make_stub_gemini_client(),
        deadline=link_build_deadline(media_seconds=0.05),
    )

    assert observed_stop == [True]
    assert block_separator(blocks=blocks) == FACEBOOK_TEXT_ONLY_SEPARATOR
    assert video_count_line(carried=1, attached=0, urls=[_VIDEO_URL]) in block_body(blocks=blocks)
    assert uploads.calls == []


async def test_facebook_cancelled_build_signals_ytdlp_worker_to_stop(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Cancelling the build stops the blocked yt-dlp worker cleanly before returning."""
    serve_conversation(
        monkeypatch,
        downloader=FacebookDownloader,
        post=facebook_post(image_urls=[], video_urls=[_VIDEO_URL]),
    )
    started = threading.Event()
    observed_stop: list[bool] = []
    monkeypatch.setattr(video_ingest, "upload_reusable_input_file", FakeUploads())

    def blocking_download(
        self: VideoDownloader,
        url: str,
        quality: str = "best",
        stop_signal: threading.Event | None = None,
        **_kwargs: object,
    ) -> DownloadResult:
        del self, url, quality
        started.set()
        observed_stop.append(stop_signal is not None and stop_signal.wait(timeout=5.0))
        raise RuntimeError("stopped")

    monkeypatch.setattr(target=VideoDownloader, name="download", value=blocking_download)

    build_task = asyncio.create_task(
        build_facebook_context_messages(
            url=FACEBOOK_URL,
            image_renderer=None,
            video_client=make_stub_gemini_client(),
            deadline=link_build_deadline(),
        )
    )
    await asyncio.to_thread(started.wait, 5.0)
    build_task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await build_task

    assert observed_stop == [True]


async def test_facebook_mixed_image_and_video_cancellation_drains_worker_and_scratch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Cancelling a mixed image+video build waits for yt-dlp stop join and scratch cleanup."""
    serve_conversation(
        monkeypatch,
        downloader=FacebookDownloader,
        post=facebook_post(image_urls=["https://scontent.example/a.jpg"], video_urls=[_VIDEO_URL]),
    )
    accept_image_uploads(monkeypatch=monkeypatch)
    monkeypatch.setattr(video_ingest, "upload_reusable_input_file", FakeUploads())
    started = threading.Event()
    worker_exited = threading.Event()
    observed_stop: list[bool] = []
    scratch_dirs: list[Path] = []

    def blocking_download(
        self: VideoDownloader,
        url: str,
        quality: str = "best",
        stop_signal: threading.Event | None = None,
        **_kwargs: object,
    ) -> DownloadResult:
        del url, quality
        scratch_dirs.append(Path(self.output_folder))
        started.set()
        try:
            observed_stop.append(stop_signal is not None and stop_signal.wait(timeout=5.0))
            # Brief delay after stop_signal so an un-drained gather would return before exit.
            threading.Event().wait(timeout=0.05)
            raise RuntimeError("stopped")
        finally:
            worker_exited.set()

    monkeypatch.setattr(target=VideoDownloader, name="download", value=blocking_download)

    build_task = asyncio.create_task(
        build_facebook_context_messages(
            url=FACEBOOK_URL,
            image_renderer=_fake_uploader(),
            video_client=make_stub_gemini_client(),
            deadline=link_build_deadline(),
        )
    )
    await asyncio.to_thread(started.wait, 5.0)
    build_task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await build_task

    assert observed_stop == [True]
    assert worker_exited.is_set()
    assert len(scratch_dirs) == 1
    assert not await asyncio.to_thread(scratch_dirs[0].exists)
    assert not await asyncio.to_thread(scratch_dirs[0].parent.exists)
