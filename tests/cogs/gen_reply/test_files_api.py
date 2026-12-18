"""Tests for the shared Gemini Files API upload of media the bot fetched or generated itself."""

import io
from types import SimpleNamespace
import asyncio
from pathlib import Path
from datetime import UTC, datetime, timedelta

from google import genai
import pytest
from google.genai.types import FileState

from discordbot.cogs.gen_reply.files_api import (
    INPUT_FILE_UPLOAD_CONCURRENCY,
    upload_as_input_file,
    upload_reusable_input_file,
)

from tests.helpers.casting import as_client
from tests.helpers.gen_reply import (
    FakeGeminiFiles,
    FakeGeminiClient,
    forget_reusable_uploads,
    skip_files_api_poll_waits,
)


def _client(files: FakeGeminiFiles) -> genai.Client:
    """Wraps a fake Files resource in the client shape the helper reaches through."""
    return as_client(fake=FakeGeminiClient(files=files))


async def _uploaded_uri(
    files: FakeGeminiFiles,
    filename: str = "clip.mp4",
    source: Path | bytes = b"data",
    timeout_seconds: float = 5.0,
    file_api_enabled: bool = True,
) -> str | None:
    """Uploads through the helper and returns the uri its part references, or None."""
    part = await upload_as_input_file(
        client=_client(files=files),
        source=source,
        mime_type="video/mp4",
        filename=filename,
        timeout_seconds=timeout_seconds,
        file_api_enabled=file_api_enabled,
    )
    return None if part is None else part.get("file_id")


async def test_upload_returns_the_active_uri() -> None:
    """A file that is ACTIVE straight away yields its full uri."""
    files = FakeGeminiFiles()
    uri = await _uploaded_uri(files=files)
    assert uri == "https://files.test/clip.mp4"
    assert files.upload_calls == [("clip.mp4", "video/mp4")]
    # Bytes are wrapped in a stream because the SDK's `file` parameter takes no raw bytes.
    (uploaded_source,) = files.uploaded_sources
    assert isinstance(uploaded_source, io.BytesIO)
    assert uploaded_source.getvalue() == b"data"


async def test_upload_streams_from_a_path_without_reading_it(tmp_path: Path) -> None:
    """A path source is handed to the SDK as-is, so a large clip is never read into memory."""
    files = FakeGeminiFiles()
    path = tmp_path / "clip.mp4"
    await _uploaded_uri(files=files, source=path)
    assert files.uploaded_sources[0] is path


async def test_upload_polls_until_active(monkeypatch: pytest.MonkeyPatch) -> None:
    """A file still PROCESSING is polled until it flips to ACTIVE."""
    skip_files_api_poll_waits(monkeypatch=monkeypatch)
    files = FakeGeminiFiles(processing_rounds=2)
    uri = await _uploaded_uri(files=files, timeout_seconds=30.0)
    assert uri == "https://files.test/clip.mp4"
    assert files.get_calls == 2


async def test_upload_gives_up_when_activation_exceeds_the_bound() -> None:
    """A file that never leaves PROCESSING degrades to None rather than hanging or raising."""
    files = FakeGeminiFiles(processing_rounds=10_000)
    uri = await _uploaded_uri(files=files, timeout_seconds=0.0)
    assert uri is None


async def test_a_hung_upload_frees_its_slot_for_the_next_caller() -> None:
    """The slot is shared, so a hung upload must not starve everything behind it.

    google-genai disables the transport timeout by default, so an upload into a black-holed
    connection never returns on its own; only a bound covering the transfer, not just the
    PROCESSING poll, gives its slot back.
    """

    class _Hangs(FakeGeminiFiles):
        async def upload(self, file: object, config: dict[str, str]) -> SimpleNamespace:
            """Never returns, the way a black-holed connection behaves."""
            await asyncio.sleep(30)
            raise AssertionError("should have been abandoned")

    hung = [
        _uploaded_uri(files=_Hangs(), filename=f"hung{index}.mp4", timeout_seconds=0.05)
        for index in range(INPUT_FILE_UPLOAD_CONCURRENCY)
    ]
    healthy = _uploaded_uri(files=FakeGeminiFiles())
    results = await asyncio.wait_for(asyncio.gather(*hung, healthy), timeout=10.0)

    assert results[:-1] == [None] * INPUT_FILE_UPLOAD_CONCURRENCY
    assert results[-1] == "https://files.test/clip.mp4"


async def test_a_queued_upload_is_timed_from_its_slot_not_from_its_call(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Waiting for a slot spends none of an upload's own bound.

    The bound is on the transfer. A queue behind long but healthy uploads says nothing about this
    one's connection, so timing it from the call would give up on an upload that works.
    """
    loop = asyncio.get_running_loop()
    now = [loop.time()]
    monkeypatch.setattr(loop, "time", lambda: now[0])
    release = asyncio.Event()

    class _Slow(FakeGeminiFiles):
        async def upload(self, file: object, config: dict[str, str]) -> SimpleNamespace:
            """Holds its slot until released, then succeeds."""
            await release.wait()
            return await super().upload(file=file, config=config)

    holders = [
        asyncio.create_task(_uploaded_uri(files=_Slow(), filename=f"slow{index}.mp4"))
        for index in range(INPUT_FILE_UPLOAD_CONCURRENCY)
    ]
    queued = asyncio.create_task(
        _uploaded_uri(files=FakeGeminiFiles(), filename="queued.mp4", timeout_seconds=0.05)
    )
    await asyncio.sleep(0)
    # Longer than the queued upload's own bound, all of it spent waiting for a slot.
    now[0] += 1.0
    await asyncio.sleep(0)
    release.set()
    results = await asyncio.wait_for(asyncio.gather(*holders, queued), timeout=5.0)

    assert results == [
        *(f"https://files.test/slow{index}.mp4" for index in range(INPUT_FILE_UPLOAD_CONCURRENCY)),
        "https://files.test/queued.mp4",
    ]


async def test_upload_degrades_on_a_failed_file() -> None:
    """A terminal non-ACTIVE state degrades to None."""
    files = FakeGeminiFiles(final_state=FileState.FAILED)
    uri = await _uploaded_uri(files=files)
    assert uri is None


async def test_upload_degrades_when_the_sdk_raises() -> None:
    """The helper is best-effort: an SDK failure returns None instead of raising."""

    class _Boom(FakeGeminiFiles):
        async def upload(self, file: object, config: dict[str, str]) -> SimpleNamespace:
            """Fails the upload the way a transport error would."""
            raise RuntimeError("network down")

    uri = await _uploaded_uri(files=_Boom())
    assert uri is None


async def test_input_file_part_carries_the_uri_and_a_real_extension() -> None:
    """The part references the Files uri via file_id and keeps the extension-bearing filename.

    Never `file_url`: the proxy rewrites an http-bearing url into base64 inline data, and the
    native Interactions path classifies the part by the filename's extension.
    """
    part = await upload_as_input_file(
        client=_client(FakeGeminiFiles()),
        source=b"data",
        mime_type="video/mp4",
        filename="douyin_123.mp4",
        timeout_seconds=5.0,
    )
    assert part == {
        "type": "input_file",
        "file_id": "https://files.test/douyin_123.mp4",
        "filename": "douyin_123.mp4",
    }


async def test_the_kill_switch_skips_the_upload_entirely() -> None:
    """Switched off, the transfer never starts, so an outage costs no upload either."""
    files = FakeGeminiFiles()
    uri = await _uploaded_uri(files=files, file_api_enabled=False)
    assert uri is None
    assert files.upload_calls == []


class _ClipFetcher:
    """Writes a stand-in clip on each fetch and counts the fetches, the download a reuse skips."""

    def __init__(self, directory: Path, skip: bool = False) -> None:
        """Initializes the fetch count, where clips land, and whether a fetch skips its clip."""
        self.directory = directory
        self.skip = skip
        self.fetches = 0
        self.release = asyncio.Event()
        self.release.set()

    async def __call__(self) -> Path | None:
        """Waits until released, then writes the clip, or skips it."""
        self.fetches += 1
        await self.release.wait()
        if self.skip:
            return None
        path = self.directory / "clip.mp4"
        path.write_bytes(b"clip")
        return path


async def _reusable_uri(files: FakeGeminiFiles, fetch: _ClipFetcher) -> str | None:
    """Asks for the one clip these tests share and returns the uri its part references, or None."""
    part = await upload_reusable_input_file(
        client=_client(files=files),
        media_key="douyin:777",
        fetch=fetch,
        mime_type="video/mp4",
        timeout_seconds=5.0,
    )
    return None if part is None else part.get("file_id")


async def test_a_clip_asked_about_again_is_neither_fetched_nor_uploaded_again(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """The second ask reuses the first upload, so the source site and Google see one transfer."""
    forget_reusable_uploads(monkeypatch=monkeypatch)
    files = FakeGeminiFiles()
    fetch = _ClipFetcher(directory=tmp_path)

    first = await _reusable_uri(files=files, fetch=fetch)
    second = await _reusable_uri(files=files, fetch=fetch)

    assert first == second == "https://files.test/clip.mp4"
    assert fetch.fetches == 1
    assert len(files.upload_calls) == 1


async def test_an_upload_close_to_its_expiry_is_fetched_again(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """A uri that lapses mid-answer fails the whole reply, so a nearly expired upload is redone."""
    forget_reusable_uploads(monkeypatch=monkeypatch)
    files = FakeGeminiFiles(expiration_time=datetime.now(tz=UTC) + timedelta(hours=1))
    fetch = _ClipFetcher(directory=tmp_path)

    await _reusable_uri(files=files, fetch=fetch)
    await _reusable_uri(files=files, fetch=fetch)

    assert fetch.fetches == 2
    assert len(files.upload_calls) == 2


async def test_a_failed_upload_is_tried_again_on_the_next_ask(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """A failure is not remembered: the next ask gets the clip rather than the failure."""
    forget_reusable_uploads(monkeypatch=monkeypatch)
    fetch = _ClipFetcher(directory=tmp_path)

    failed = await _reusable_uri(files=FakeGeminiFiles(final_state=FileState.FAILED), fetch=fetch)
    retried = await _reusable_uri(files=FakeGeminiFiles(), fetch=fetch)

    assert failed is None
    assert retried == "https://files.test/clip.mp4"
    assert fetch.fetches == 2


async def test_a_skipped_clip_is_fetched_again_on_the_next_ask(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """A fetch that hands back nothing (a clip over the ceiling) uploads and keeps nothing."""
    forget_reusable_uploads(monkeypatch=monkeypatch)
    files = FakeGeminiFiles()
    fetch = _ClipFetcher(directory=tmp_path, skip=True)

    assert await _reusable_uri(files=files, fetch=fetch) is None
    assert await _reusable_uri(files=files, fetch=fetch) is None

    assert fetch.fetches == 2
    assert files.upload_calls == []


async def test_two_concurrent_asks_for_one_clip_fetch_it_once(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """A link passed around a channel is asked about at once; the later ask waits for the first."""
    forget_reusable_uploads(monkeypatch=monkeypatch)
    files = FakeGeminiFiles()
    fetch = _ClipFetcher(directory=tmp_path)
    fetch.release.clear()

    asks = [asyncio.create_task(_reusable_uri(files=files, fetch=fetch)) for _ in range(2)]
    await asyncio.sleep(0)
    fetch.release.set()
    uris = await asyncio.wait_for(asyncio.gather(*asks), timeout=5.0)

    assert uris == ["https://files.test/clip.mp4"] * 2
    assert fetch.fetches == 1
    assert len(files.upload_calls) == 1


async def test_relabelling_a_reused_part_leaves_the_kept_one_alone(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """A caller renames the part it gets (Threads does), which must not rename the next ask's."""
    forget_reusable_uploads(monkeypatch=monkeypatch)
    files = FakeGeminiFiles()
    fetch = _ClipFetcher(directory=tmp_path)

    # Three asks: the first relabels the part it uploaded, the second the part it reused.
    for _ in range(3):
        part = await upload_reusable_input_file(
            client=_client(files=files),
            media_key="douyin:777",
            fetch=fetch,
            mime_type="video/mp4",
            timeout_seconds=5.0,
        )
        assert part is not None
        assert part["filename"] == "clip.mp4"
        part["filename"] = "renamed.mp4"
