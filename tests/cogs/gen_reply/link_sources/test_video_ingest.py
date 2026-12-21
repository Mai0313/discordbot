"""Tests for shared linked-video ingestion helpers in `link_sources/video_ingest.py`."""

import asyncio
from pathlib import Path

import pytest
import requests

from discordbot.utils.asyncio_locks import LoopLocalSemaphore
from discordbot.cogs.gen_reply.link_sources import video_ingest
from discordbot.cogs.gen_reply.link_sources.video_ingest import (
    video_count_line,
    ingest_post_videos,
    ingest_ytdlp_videos,
)

from tests.helpers.casting import make_stub_gemini_client
from tests.helpers.link_sources import FakeUploads, link_build_deadline
from tests.helpers.logfire_capture import capture_levels


def test_video_count_line_reports_attached_vs_unattached_counts() -> None:
    """Separates carried vs attached counts and formats optional fallback URLs cleanly."""
    assert video_count_line(carried=2, attached=1) == (
        "The post carries 2 video(s), 1 of them attached below."
    )
    assert video_count_line(carried=1, attached=0) == (
        "The post carries 1 video(s), none of them attached (could not be watched)."
    )
    assert video_count_line(carried=1, attached=0, urls=["https://example.test/v.mp4"]) == (
        "The post carries 1 video(s), none of them attached (could not be watched) — "
        "URLs only: https://example.test/v.mp4"
    )


async def test_one_refused_direct_clip_does_not_cost_the_other(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Per-clip independence: one failing download leaves the other clip attached."""
    first = "https://cdn.test/clip_0.mp4"
    second = "https://cdn.test/clip_1.mp4"

    def fake_stream(  # noqa: PLR0913 -- mirrors stream_to_file signature
        url: str,
        filepath: Path,
        headers: dict[str, str],
        timeout: float,
        max_bytes: int | None = None,
        allow_empty: bool = True,
    ) -> Path:
        del headers, timeout, max_bytes, allow_empty
        if url == first:
            raise requests.ConnectionError("boom")
        filepath.write_bytes(b"ok-mp4")
        return filepath

    uploads = FakeUploads()
    monkeypatch.setattr(video_ingest, "stream_to_file", fake_stream)
    monkeypatch.setattr(video_ingest, "upload_reusable_input_file", uploads)

    parts = await ingest_post_videos(
        platform="Twitter",
        post_url="https://x.com/u/status/1",
        video_urls=[first, second],
        cap=4,
        video_client=make_stub_gemini_client(),
        deadline=link_build_deadline(),
    )

    assert parts == [
        {
            "type": "input_file",
            "file_id": "https://files.test/twitter_video_1.mp4",
            "filename": "twitter_video_1.mp4",
        }
    ]
    assert set(uploads.media_keys) == {
        "twitter:https://x.com/u/status/1:0",
        "twitter:https://x.com/u/status/1:1",
    }


@pytest.mark.parametrize(
    argnames=("status_code", "expected_retryable"),
    argvalues=[(503, True), (403, False)],
    ids=["retryable-503", "non-retryable-403"],
)
async def test_direct_clip_request_exception_is_classified_without_leaking_video_url(
    monkeypatch: pytest.MonkeyPatch, status_code: int, expected_retryable: bool
) -> None:
    """Direct MP4 HTTP failures log retryability and keep expiring signed CDN URLs out of logs."""
    signed_url = "https://cdn.test/clip.mp4?oh=secret_token"
    post_url = "https://www.instagram.com/reel/ABC/"

    def failing_stream(  # noqa: PLR0913 -- mirrors stream_to_file signature
        url: str,
        filepath: Path,
        headers: dict[str, str],
        timeout: float,
        max_bytes: int | None = None,
        allow_empty: bool = True,
    ) -> Path:
        del url, filepath, headers, timeout, max_bytes, allow_empty
        response = requests.Response()
        response.status_code = status_code
        raise requests.HTTPError(f"{status_code} error", response=response)

    monkeypatch.setattr(video_ingest, "stream_to_file", failing_stream)
    monkeypatch.setattr(video_ingest, "upload_reusable_input_file", FakeUploads())
    logs = capture_levels(monkeypatch=monkeypatch, levels=("warn",))

    parts = await ingest_post_videos(
        platform="Instagram",
        post_url=post_url,
        video_urls=[signed_url],
        cap=4,
        video_client=make_stub_gemini_client(),
        deadline=link_build_deadline(),
    )

    assert parts == []
    assert len(logs) == 1
    _level, _message, fields = logs[0]
    assert fields["url"] == post_url
    assert fields["index"] == 0
    assert fields["retryable"] is expected_retryable
    assert fields["error_type"] == "HTTPError"
    assert "_exc_info" in fields
    assert "secret_token" not in str(fields)


async def test_empty_urls_or_zero_cap_returns_empty_without_touching_network() -> None:
    """Empty input or zero cap returns `[]` immediately."""
    client = make_stub_gemini_client()
    semaphore = LoopLocalSemaphore(capacity_provider=lambda: 1)

    assert (
        await ingest_post_videos(
            platform="Twitter",
            post_url="https://x.com/u/status/1",
            video_urls=[],
            cap=4,
            video_client=client,
            deadline=link_build_deadline(),
        )
        == []
    )
    assert (
        await ingest_post_videos(
            platform="Twitter",
            post_url="https://x.com/u/status/1",
            video_urls=["https://cdn.test/a.mp4"],
            cap=0,
            video_client=client,
            deadline=link_build_deadline(),
        )
        == []
    )
    assert (
        await ingest_ytdlp_videos(
            platform="Facebook",
            post_url="https://www.facebook.com/p/1",
            video_urls=[],
            cap=4,
            quality="low",
            fetch_semaphore=semaphore,
            video_client=client,
            deadline=link_build_deadline(),
        )
        == []
    )


async def test_gather_video_tasks_propagates_cancellation() -> None:
    """`CancelledError` inside a clip task propagates instead of being swallowed as a warning."""

    async def cancelled() -> None:
        raise asyncio.CancelledError

    task = asyncio.create_task(coro=cancelled())
    with pytest.raises(asyncio.CancelledError):
        await video_ingest._gather_video_tasks(
            tasks=[task], warning="failed", url="https://example.test/p"
        )
