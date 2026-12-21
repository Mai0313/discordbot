"""Fetching a linked post's videos and uploading them to the Gemini Files API.

Direct-MP4 sources (Twitter, Instagram, etc.) stream clips into a per-invocation scratch directory
through `stream_to_file` and upload via `upload_reusable_input_file`. Sources whose video URLs are
page permalinks rather than direct MP4 streams (Facebook) download via `VideoDownloader` and
`download_with_stop_signal` under a caller-owned concurrency bound. Both paths run under
`bounded_media_step` so a slow or failing clip degrades to text/images instead of cancelling the
context build.
"""

import shutil
from typing import Any
import asyncio
from pathlib import Path
from collections.abc import Callable, Sequence

from google import genai
import logfire
import requests
from openai.types.responses.response_input_file_param import ResponseInputFileParam

from discordbot.typings.video import VideoQuality
from discordbot.typings.timeouts import LINK_MEDIA_TIMEOUT_SECONDS, LINK_VIDEO_READ_TIMEOUT_SECONDS
from discordbot.utils.link_errors import is_retryable_fetch_failure
from discordbot.utils.scratch_dir import scratch_directory
from discordbot.utils.asyncio_locks import LoopLocalSemaphore
from discordbot.utils.file_downloads import DownloadTooLargeError, stream_to_file
from discordbot.cogs.gen_reply.files_api import FILES_API_MAX_BYTES, upload_reusable_input_file
from discordbot.services.platforms.ytdlp import VideoDownloader, download_with_stop_signal
from discordbot.cogs.gen_reply.link_sources.image_ingest import bounded_media_step

_DEFAULT_VIDEO_HEADERS: dict[str, str] = {"User-Agent": "Mozilla/5.0"}


def video_count_line(carried: int, attached: int, urls: Sequence[str] = ()) -> str:
    """Returns the rendered line stating how many of a post's `carried` videos are `attached`.

    Separates `carried` from `attached` so a capped post, disabled video ingest, or failed
    download/upload never leaves the block claiming unseen videos are attached below.

    Args:
        carried (int): Total videos the post carries.
        attached (int): Number of videos actually attached to the input block.
        urls (Sequence[str]): Video URLs to list when `attached` is zero.
    """
    if attached:
        return f"The post carries {carried} video(s), {attached} of them attached below."
    if urls:
        return (
            f"The post carries {carried} video(s), none of them attached (could not be watched) — "
            "URLs only: " + ", ".join(urls)
        )
    return f"The post carries {carried} video(s), none of them attached (could not be watched)."


async def _gather_video_tasks(
    tasks: Sequence[asyncio.Task[ResponseInputFileParam | None]], warning: str, url: str
) -> list[ResponseInputFileParam]:
    """Awaits `tasks`, draining cancelled siblings before propagating, and logs per-clip failures.

    Waiting for siblings on cancellation ensures every `download_with_stop_signal` finishes its
    bounded join before the enclosing `scratch_directory` removes the temp tree.
    """
    try:
        results = await asyncio.gather(*tasks, return_exceptions=True)
    except BaseException:
        for task in tasks:
            if not task.done() and not task.cancelling():
                task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        raise

    for result in results:
        if isinstance(result, BaseException) and not isinstance(result, Exception):
            raise result
    parts: list[ResponseInputFileParam] = []
    for result in results:
        if isinstance(result, BaseException):
            logfire.warn(warning, url=url, error_type=type(result).__name__, _exc_info=result)
            continue
        if result is not None:
            parts.append(result)
    return parts


async def _ingest_direct_clips(  # noqa: PLR0913 -- platform, post identity, clips, headers, client and optional key hook
    platform: str,
    post_url: str,
    video_urls: Sequence[str],
    video_client: genai.Client,
    headers: dict[str, str],
    media_key_for: Callable[[str, int], str],
) -> list[ResponseInputFileParam]:
    """Streams direct-MP4 clips into a scratch dir and uploads each via `upload_reusable_input_file`."""
    slug = platform.lower()
    with scratch_directory(prefix=f"{slug}-ai-") as download_dir:

        async def _upload_one(index: int, video_url: str) -> ResponseInputFileParam | None:
            filename = f"{slug}_video_{index}.mp4"
            filepath = Path(download_dir) / filename

            async def fetch_clip() -> Path | None:
                try:
                    return await asyncio.to_thread(
                        stream_to_file,
                        url=video_url,
                        filepath=filepath,
                        headers=headers,
                        timeout=LINK_VIDEO_READ_TIMEOUT_SECONDS,
                        max_bytes=FILES_API_MAX_BYTES,
                        allow_empty=False,
                    )
                except DownloadTooLargeError:
                    logfire.warn(
                        f"{platform} clip exceeds the Files API ceiling; skipping clip",
                        url=post_url,
                        index=index,
                        max_bytes=FILES_API_MAX_BYTES,
                        _exc_info=True,
                    )
                    return None
                except requests.RequestException as error:
                    logfire.warn(
                        f"{platform} clip download failed; skipping clip",
                        url=post_url,
                        index=index,
                        retryable=is_retryable_fetch_failure(error=error),
                        error_type=type(error).__name__,
                        _exc_info=error,
                    )
                    return None

            try:
                part = await upload_reusable_input_file(
                    client=video_client,
                    media_key=media_key_for(video_url, index),
                    fetch=fetch_clip,
                    mime_type="video/mp4",
                    timeout_seconds=LINK_MEDIA_TIMEOUT_SECONDS,
                )
            finally:
                await asyncio.to_thread(filepath.unlink, missing_ok=True)
            if part is not None:
                part["filename"] = filename
            return part

        tasks: list[asyncio.Task[ResponseInputFileParam | None]] = []
        for index, video_url in enumerate(video_urls):
            tasks.append(asyncio.create_task(coro=_upload_one(index=index, video_url=video_url)))
        return await _gather_video_tasks(
            tasks=tasks, warning=f"{platform} video ingestion failed for one item", url=post_url
        )


async def ingest_post_videos(  # noqa: PLR0913 -- post identity, clips, cap, client, deadline, and optional HTTP/key hooks
    platform: str,
    post_url: str,
    video_urls: Sequence[str],
    cap: int,
    video_client: genai.Client,
    deadline: float,
    headers: dict[str, str] | None = None,
    media_key_for: Callable[[str, int], str] | None = None,
) -> list[ResponseInputFileParam]:
    """Returns up to `cap` uploaded video parts for direct-MP4 URLs, degrading to `[]` on failure.

    Runs inside `bounded_media_step` with a per-invocation scratch directory and enforces
    `FILES_API_MAX_BYTES`. By default reuse keys use `f"{platform.lower()}:{post_url}:{index}"` so
    expiring signed CDN URLs never act as cache keys.

    Args:
        platform (str): Display name of the platform for logs, scratch prefixes, and filenames.
        post_url (str): Canonical post URL the clips belong to.
        video_urls (Sequence[str]): Direct MP4 URLs carried by the post, in page order.
        cap (int): Maximum number of clips to download and upload.
        video_client (genai.Client): Direct-to-Google client for Files API uploads.
        deadline (float): Event-loop timestamp at which the pipeline cancels the build.
        headers (dict[str, str] | None): Optional extra HTTP headers merged over the default UA.
        media_key_for (Callable[[str, int], str] | None): Optional `(video_url, index) -> key`
            override for upload reuse identity.
    """
    selected = list(video_urls[: max(cap, 0)])
    if not selected:
        return []
    slug = platform.lower()
    request_headers = {**_DEFAULT_VIDEO_HEADERS, **(headers or {})}
    key_builder = media_key_for or (
        lambda video_url, index: f"{slug}:{post_url or video_url}:{index}"
    )
    return await bounded_media_step(
        step=_ingest_direct_clips(
            platform=platform,
            post_url=post_url,
            video_urls=selected,
            video_client=video_client,
            headers=request_headers,
            media_key_for=key_builder,
        ),
        subject=f"{platform} video",
        fallback="the text",
        degraded=[],
        url=post_url,
        deadline=deadline,
    )


async def _ingest_ytdlp_clips(  # noqa: PLR0913 -- platform, post identity, clips, quality, concurrency bound, client, and key hook
    platform: str,
    post_url: str,
    video_urls: Sequence[str],
    quality: VideoQuality,
    fetch_semaphore: LoopLocalSemaphore,
    video_client: genai.Client,
    media_key_for: Callable[[str, int], str],
    downloader_factory: Callable[..., Any],
) -> list[ResponseInputFileParam]:
    """Downloads clips via yt-dlp under `fetch_semaphore` and uploads each via `upload_reusable_input_file`."""
    slug = platform.lower()
    with scratch_directory(prefix=f"{slug}-ai-") as download_dir:
        base_dir = Path(download_dir)

        async def _upload_one(index: int, video_url: str) -> ResponseInputFileParam | None:
            clip_dir = base_dir / f"clip_{index}"

            async def fetch_clip() -> Path | None:
                clip_dir.mkdir(exist_ok=True)
                downloader = downloader_factory(output_folder=str(clip_dir))
                try:
                    # Release semaphore before upload so Google round-trips do not block other downloads.
                    async with fetch_semaphore.get():
                        download = await download_with_stop_signal(
                            downloader=downloader,
                            url=video_url,
                            quality=quality,
                            max_items=1,
                            max_bytes=FILES_API_MAX_BYTES,
                        )
                except DownloadTooLargeError:
                    logfire.warn(
                        f"{platform} clip exceeds the Files API ceiling; skipping clip",
                        url=post_url,
                        video_url=video_url,
                        max_bytes=FILES_API_MAX_BYTES,
                        _exc_info=True,
                    )
                    return None
                return download.filenames[0]

            try:
                return await upload_reusable_input_file(
                    client=video_client,
                    media_key=media_key_for(video_url, index),
                    fetch=fetch_clip,
                    mime_type="video/mp4",
                    timeout_seconds=LINK_MEDIA_TIMEOUT_SECONDS,
                )
            finally:
                await asyncio.to_thread(shutil.rmtree, path=clip_dir, ignore_errors=True)

        tasks: list[asyncio.Task[ResponseInputFileParam | None]] = []
        for index, video_url in enumerate(video_urls):
            tasks.append(asyncio.create_task(coro=_upload_one(index=index, video_url=video_url)))
        return await _gather_video_tasks(
            tasks=tasks, warning=f"{platform} video ingestion failed for one item", url=post_url
        )


async def ingest_ytdlp_videos(  # noqa: PLR0913 -- post identity, clips, cap, quality, semaphore, client, deadline, and key hook
    platform: str,
    post_url: str,
    video_urls: Sequence[str],
    cap: int,
    quality: VideoQuality,
    fetch_semaphore: LoopLocalSemaphore,
    video_client: genai.Client,
    deadline: float,
    media_key_for: Callable[[str, int], str] | None = None,
    downloader_factory: Callable[..., Any] = VideoDownloader,
) -> list[ResponseInputFileParam]:
    """Returns up to `cap` uploaded video parts via yt-dlp, degrading to `[]` on failure.

    Each clip downloads into its own subdirectory inside a per-invocation scratch directory with
    `max_items=1` and `max_bytes=FILES_API_MAX_BYTES`, releasing `fetch_semaphore` before upload.

    Args:
        platform (str): Display name of the platform for logs and scratch prefixes.
        post_url (str): Canonical post URL the clips belong to.
        video_urls (Sequence[str]): Video/Reel permalink URLs carried by the post, in page order.
        cap (int): Maximum number of clips to download and upload.
        quality (VideoQuality): yt-dlp quality preset (typically `AI_INGEST_QUALITY`).
        fetch_semaphore (LoopLocalSemaphore): Concurrency bound shared across yt-dlp downloads.
        video_client (genai.Client): Direct-to-Google client for Files API uploads.
        deadline (float): Event-loop timestamp at which the pipeline cancels the build.
        media_key_for (Callable[[str, int], str] | None): Optional `(video_url, index) -> key`
            override; defaults to `f"{platform.lower()}:{video_url}"`.
        downloader_factory (Callable[..., Any]): Factory returning a `VideoDownloader`.
    """
    selected = list(video_urls[: max(cap, 0)])
    if not selected:
        return []
    slug = platform.lower()
    key_builder = media_key_for or (lambda video_url, _index: f"{slug}:{video_url}")
    return await bounded_media_step(
        step=_ingest_ytdlp_clips(
            platform=platform,
            post_url=post_url,
            video_urls=selected,
            quality=quality,
            fetch_semaphore=fetch_semaphore,
            video_client=video_client,
            media_key_for=key_builder,
            downloader_factory=downloader_factory,
        ),
        subject=f"{platform} video",
        fallback="the text",
        degraded=[],
        url=post_url,
        deadline=deadline,
    )
