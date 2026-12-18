"""Direct-to-Google Gemini Files API uploads for bot-fetched media.

Uploads go directly to Google and are polled to `FileState.ACTIVE` before returning a full URI
for `input_file` `file_id` parts. `upload_file` and `poll_while_processing` are unguarded
primitives; `upload_until_active` requires `ACTIVE` or raises; `upload_as_input_file` is
best-effort and gated on `file_api_enabled`; `upload_reusable_input_file` is best-effort too and
reuses an earlier upload of the same media.

Linked-post media is the only upload here with a stable identity to reuse it by (a Douyin post
id, a Bilibili link, a Threads post and clip index), so only that path keeps uploads, in process
memory until shortly before the provider expires them. Discord attachments are cached apart, by
`input.py` and the attachment renderers.
"""

import io
import time
import asyncio
from pathlib import Path
from datetime import UTC, datetime, timedelta
from collections.abc import Callable, Awaitable

from google import genai
import logfire
from google.genai.types import File, FileState
from openai.types.responses.response_input_file_param import ResponseInputFileParam

from discordbot.utils.lru import BoundedLRU
from discordbot.typings.media import UploadedFile
from discordbot.utils.asyncio_locks import KeyedLockManager, LoopLocalSemaphore

# Provider ceiling (2 GiB); callers with a Content-Length abort before downloading.
FILES_API_MAX_BYTES = 2 * 1024**3

# Separate from attachment renderers' media_semaphore so slow video uploads do not starve
# ordinary per-message attachment renders.
INPUT_FILE_UPLOAD_CONCURRENCY = 2

input_file_upload_semaphore = LoopLocalSemaphore(
    capacity_provider=lambda: INPUT_FILE_UPLOAD_CONCURRENCY
)

# An upload this close to its expiry is not reused: a URI that lapses mid-answer fails the whole
# reply.
REUSE_EXPIRY_MARGIN = timedelta(hours=2)

# Keyed by media alone, without the client: the deployment has one direct Gemini client.
_reusable_input_files: BoundedLRU[str, tuple[datetime, ResponseInputFileParam]] = BoundedLRU()
_reuse_locks: KeyedLockManager[str] = KeyedLockManager()


def expiry_of(uploaded: File) -> datetime:
    """Returns `uploaded.expiration_time`, or 47 hours from now when omitted.

    Args:
        uploaded (File): File resource as the Files API reported it.
    """
    return uploaded.expiration_time or (datetime.now(tz=UTC) + timedelta(hours=47))


async def upload_file(
    client: genai.Client, source: Path | bytes, mime_type: str, display_name: str
) -> File:
    """Returns the `File` resource reported by starting one Files API upload.

    The returned file may still be in `FileState.PROCESSING`, and `name` / `uri` are optional.
    A `Path` streams from disk; `bytes` are wrapped in `io.BytesIO`.

    Args:
        client (genai.Client): Direct-to-Google Gemini client.
        source (Path | bytes): File path or in-memory bytes to upload.
        mime_type (str): MIME type sent in the upload config.
        display_name (str): Display name sent in the upload config.

    Raises:
        Exception: Whatever the SDK or its transport raised, unchanged.
    """
    upload_source = io.BytesIO(source) if isinstance(source, bytes) else source
    return await client.aio.files.upload(
        file=upload_source, config={"mime_type": mime_type, "display_name": display_name}
    )


async def poll_while_processing(  # noqa: PLR0913 -- each bound is its caller's own decision
    client: genai.Client,
    uploaded: File,
    name: str,
    poll_interval_seconds: float,
    timeout_seconds: float | None,
    read_timeout_seconds: float | None,
) -> File:
    """Returns `uploaded` once it leaves `FileState.PROCESSING` or `timeout_seconds` elapses.

    `timeout_seconds` is checked only between reads, so a caller without an outer timeout must
    also bound each read via `read_timeout_seconds`.

    Args:
        client (genai.Client): Client the file was uploaded with.
        uploaded (File): File resource as returned by `upload_file`.
        name (str): Resource name (`files/<id>`) used to re-read the file.
        poll_interval_seconds (float): Seconds to sleep between polls.
        timeout_seconds (float | None): Total polling budget in seconds, or None for no bound.
        read_timeout_seconds (float | None): Per-read timeout in seconds, or None for no bound.

    Raises:
        TimeoutError: One read did not return within `read_timeout_seconds`.
        Exception: Whatever the SDK or its transport raised, unchanged.
    """
    deadline = None if timeout_seconds is None else time.monotonic() + timeout_seconds
    while uploaded.state == FileState.PROCESSING:
        if deadline is not None and time.monotonic() >= deadline:
            return uploaded
        await asyncio.sleep(poll_interval_seconds)
        async with asyncio.timeout(delay=read_timeout_seconds):
            uploaded = await client.aio.files.get(name=name)
    return uploaded


async def upload_until_active(
    client: genai.Client, source: Path | bytes, mime_type: str, display_name: str
) -> UploadedFile:
    """Returns the `FileState.ACTIVE` upload of `source`, polled out of `PROCESSING`.

    Applies no timeout of its own; the caller wraps the call in a timeout covering both the
    upload and the poll.

    Args:
        client (genai.Client): Direct-to-Google Gemini client.
        source (Path | bytes): File path or in-memory bytes to upload.
        mime_type (str): MIME type of the media.
        display_name (str): Display name for the uploaded resource.

    Raises:
        RuntimeError: The upload reported no resource name, or ended outside `FileState.ACTIVE`
            or without a URI.
        Exception: Whatever the SDK or its transport raised, unchanged.
    """
    uploaded = await upload_file(
        client=client, source=source, mime_type=mime_type, display_name=display_name
    )
    file_name = uploaded.name
    if file_name is None:
        raise RuntimeError(f"Files API upload of {display_name} returned no resource name")
    uploaded = await poll_while_processing(
        client=client,
        uploaded=uploaded,
        name=file_name,
        poll_interval_seconds=1.0,
        timeout_seconds=None,
        read_timeout_seconds=None,
    )
    if uploaded.state != FileState.ACTIVE or uploaded.uri is None:
        raise RuntimeError(f"Files API upload of {display_name} failed: state={uploaded.state}")
    return UploadedFile(uri=uploaded.uri, expires_at=expiry_of(uploaded=uploaded))


async def _upload_best_effort(
    client: genai.Client,
    source: Path | bytes,
    mime_type: str,
    filename: str,
    timeout_seconds: float,
) -> UploadedFile | None:
    """Returns the `FileState.ACTIVE` upload of `source`, or None when it timed out or failed."""
    started = time.monotonic()
    try:
        # Bound sits inside the slot and covers upload + poll: google-genai sets no default
        # transport timeout, so an unbounded upload on a wedged connection holds a slot forever.
        async with input_file_upload_semaphore.get(), asyncio.timeout(delay=timeout_seconds):
            uploaded = await upload_until_active(
                client=client, source=source, mime_type=mime_type, display_name=filename
            )
    except TimeoutError as exc:
        logfire.warn(
            "files api upload did not finish in time",
            name=filename,
            timeout_seconds=timeout_seconds,
            _exc_info=exc,
        )
        return None
    except Exception as exc:
        logfire.warn(
            "files api upload failed", name=filename, error_type=type(exc).__name__, _exc_info=exc
        )
        return None
    logfire.debug(
        "files api upload done",
        name=filename,
        elapsed_seconds=time.monotonic() - started,
        file_uri=uploaded.uri,
    )
    return uploaded


async def upload_as_input_file(  # noqa: PLR0913 -- client, source, metadata, timeout, and kill-switch
    client: genai.Client,
    source: Path | bytes,
    mime_type: str,
    filename: str,
    timeout_seconds: float,
    file_api_enabled: bool = True,
) -> ResponseInputFileParam | None:
    """Returns an `input_file` part referencing the uploaded `FileState.ACTIVE` URI, or None on failure.

    Best-effort and gated on `file_api_enabled`; returns None when disabled, timed out, or failed
    so callers degrade without raising into the reply pipeline.

    Args:
        client (genai.Client): Direct-to-Google Gemini client.
        source (Path | bytes): Media bytes or path on disk.
        mime_type (str): Media MIME type passed to the upload.
        filename (str): Filename with its real extension (used by the Interactions path to
            classify the media kind).
        timeout_seconds (float): Timeout in seconds covering both the upload and activation poll.
        file_api_enabled (bool): Whether Gemini Files API uploads are enabled.
    """
    if not file_api_enabled:
        logfire.info("files api upload skipped by kill-switch", name=filename)
        return None
    uploaded = await _upload_best_effort(
        client=client,
        source=source,
        mime_type=mime_type,
        filename=filename,
        timeout_seconds=timeout_seconds,
    )
    if uploaded is None:
        return None
    return ResponseInputFileParam(type="input_file", file_id=uploaded.uri, filename=filename)


async def upload_reusable_input_file(
    client: genai.Client,
    media_key: str,
    fetch: Callable[[], Awaitable[Path | None]],
    mime_type: str,
    timeout_seconds: float,
) -> ResponseInputFileParam | None:
    """Returns an `input_file` part for the media `media_key` names, or None on failure.

    Reuses an earlier upload of the same media until `REUSE_EXPIRY_MARGIN` before it expires,
    without calling `fetch`. Calls for one key run one at a time, so a call that arrives while
    another is fetching waits and reuses its upload instead of fetching again. A failed fetch or
    upload is not remembered, so the next call tries again.

    Args:
        client (genai.Client): Direct-to-Google Gemini client.
        media_key (str): Stable identity of the media, prefixed with its platform.
        fetch (Callable[[], Awaitable[Path | None]]): Downloads the media and returns its path,
            whose name (with its real extension) labels the part, or None to skip it. Runs only
            when no upload is reused, and what it raises propagates.
        mime_type (str): Media MIME type passed to the upload.
        timeout_seconds (float): Timeout in seconds covering both the upload and activation poll.
    """
    async with _reuse_locks.hold(key=media_key):
        reusable = _reusable_input_files.peek(key=media_key)
        if reusable is not None and datetime.now(tz=UTC) < reusable[0] - REUSE_EXPIRY_MARGIN:
            _reusable_input_files.touch(key=media_key)
            part = reusable[1].copy()
            logfire.debug(
                "files api upload reused",
                name=part["filename"],
                media_key=media_key,
                file_uri=part["file_id"],
            )
            return part
        source = await fetch()
        if source is None:
            return None
        uploaded = await _upload_best_effort(
            client=client,
            source=source,
            mime_type=mime_type,
            filename=source.name,
            timeout_seconds=timeout_seconds,
        )
        if uploaded is None:
            return None
        part = ResponseInputFileParam(
            type="input_file", file_id=uploaded.uri, filename=source.name
        )
        _reusable_input_files.set(key=media_key, value=(uploaded.expires_at, part.copy()))
        return part
