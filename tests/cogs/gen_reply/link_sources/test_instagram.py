"""Tests for how the Instagram-context builder renders a linked post for the answer model."""

import asyncio
from pathlib import Path

import pytest
import requests

from discordbot.utils.file_downloads import DownloadTooLargeError
from discordbot.typings.context_budgets import MAX_INSTAGRAM_COMMENTS
from discordbot.cogs.gen_reply.files_api import upload_reusable_input_file
from discordbot.cogs.gen_reply.link_sources import video_ingest
from discordbot.services.platforms.instagram import InstagramOutput, InstagramDownloader
from discordbot.cogs.gen_reply.link_sources.instagram import (
    INSTAGRAM_CONTEXT_SEPARATOR,
    INSTAGRAM_TEXT_ONLY_SEPARATOR,
    build_instagram_context_messages,
)
from discordbot.cogs.gen_reply.link_sources.image_ingest import image_count_line
from discordbot.cogs.gen_reply.link_sources.video_ingest import video_count_line

from tests.helpers.casting import as_client, make_stub_gemini_client
from tests.helpers.gen_reply import FakeGeminiFiles, FakeGeminiClient, forget_reusable_uploads
from tests.helpers.reply_fakes import _fake_uploader
from tests.helpers.link_sources import (
    INSTAGRAM_URL,
    FakeUploads,
    block_body,
    block_parts,
    instagram_post,
    block_separator,
    serve_conversation,
    link_build_deadline,
    accept_image_uploads,
)


async def test_the_post_names_both_the_handle_and_the_display_name(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Instagram identifies people by handle, but the display name is what a reader knows."""
    serve_conversation(monkeypatch, downloader=InstagramDownloader, post=instagram_post())

    blocks = await build_instagram_context_messages(
        url=INSTAGRAM_URL, image_renderer=None, video_client=None, deadline=link_build_deadline()
    )

    body = block_body(blocks=blocks)
    assert "@c_cylynn" in body
    assert "晏凌" in body


async def test_the_comment_cap_bounds_what_rides_and_the_header_says_how_many(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Instagram serves the whole list; `MAX_INSTAGRAM_COMMENTS` is what the bot chooses to send.

    The header prints what actually rode, which is the only place a model can see 20 against a
    comment count of 60 and know the rest was left behind.
    """
    comments = [
        InstagramOutput(comment_id=str(index), text=f"comment {index}", author_name="a")
        for index in range(MAX_INSTAGRAM_COMMENTS + 5)
    ]
    serve_conversation(
        monkeypatch,
        downloader=InstagramDownloader,
        post=instagram_post(comments=comments, comment_count=len(comments)),
    )

    blocks = await build_instagram_context_messages(
        url=INSTAGRAM_URL, image_renderer=None, video_client=None, deadline=link_build_deadline()
    )

    body = block_body(blocks=blocks)
    assert f"[{MAX_INSTAGRAM_COMMENTS} of the post's comments" in body
    assert f"comment {MAX_INSTAGRAM_COMMENTS - 1}" in body
    assert f"comment {MAX_INSTAGRAM_COMMENTS}" not in body


async def test_both_separators_stop_short_of_promising_the_whole_comment_section(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Instagram serves the real list, not Facebook's preload — but not on a viral post.

    Pinned on BOTH because the text-only one is the path every non-Gemini model, every disabled
    media ingest and every failed image fetch lands on, and it carried no caveat at all.
    """
    serve_conversation(monkeypatch, downloader=InstagramDownloader, post=instagram_post())
    accept_image_uploads(monkeypatch=monkeypatch)

    with_media = await build_instagram_context_messages(
        url=INSTAGRAM_URL,
        image_renderer=_fake_uploader(),
        video_client=None,
        deadline=link_build_deadline(),
    )
    text_only = await build_instagram_context_messages(
        url=INSTAGRAM_URL, image_renderer=None, video_client=None, deadline=link_build_deadline()
    )

    caveat = "the first page rather than every reply"
    assert block_separator(blocks=with_media) == INSTAGRAM_CONTEXT_SEPARATOR
    assert caveat in block_separator(blocks=with_media)
    assert block_separator(blocks=text_only) == INSTAGRAM_TEXT_ONLY_SEPARATOR
    assert caveat in block_separator(blocks=text_only)


def _stub_instagram_videos(
    monkeypatch: pytest.MonkeyPatch,
    refused: frozenset[str] = frozenset(),
    oversize: frozenset[str] = frozenset(),
    uploads: FakeUploads | None = None,
) -> tuple[list[dict[str, object]], FakeUploads]:
    """Stubs `stream_to_file` and `upload_reusable_input_file` for Instagram video tests."""
    calls: list[dict[str, object]] = []

    def fake_stream(  # noqa: PLR0913 -- mirrors stream_to_file signature
        url: str,
        filepath: Path,
        headers: dict[str, str],
        timeout: float,
        max_bytes: int | None = None,
        allow_empty: bool = True,
    ) -> Path:
        calls.append({"url": url, "headers": dict(headers), "filepath": filepath})
        if url in refused:
            raise requests.ConnectionError(f"refused: {url}")
        if url in oversize:
            raise DownloadTooLargeError(f"oversize: {url}")
        filepath.write_bytes(b"fake-ig-mp4")
        return filepath

    resolved_uploads = uploads or FakeUploads()
    monkeypatch.setattr(video_ingest, "stream_to_file", fake_stream)
    monkeypatch.setattr(video_ingest, "upload_reusable_input_file", resolved_uploads)
    return calls, resolved_uploads


async def test_instagram_reel_downloads_with_referer_and_canonical_reuse_key(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Instagram clips send Instagram's Referer and key reuse on canonical post URL, not signed CDN URL."""
    signed_url = "https://scontent.cdninstagram.com/v/t50/clip.mp4?oe=6700ABCD&oh=secret"
    serve_conversation(
        monkeypatch,
        downloader=InstagramDownloader,
        post=instagram_post(image_urls=[], video_urls=[signed_url]),
    )
    calls, uploads = _stub_instagram_videos(monkeypatch=monkeypatch)

    blocks = await build_instagram_context_messages(
        url=INSTAGRAM_URL,
        image_renderer=None,
        video_client=make_stub_gemini_client(),
        deadline=link_build_deadline(),
    )

    assert block_separator(blocks=blocks) == INSTAGRAM_CONTEXT_SEPARATOR
    body = block_body(blocks=blocks)
    assert video_count_line(carried=1, attached=1) in body
    assert "could not be watched" not in body
    assert [part for part in block_parts(blocks=blocks) if part["type"] == "input_file"] == [
        {
            "type": "input_file",
            "file_id": "https://files.test/instagram_video_0.mp4",
            "filename": "instagram_video_0.mp4",
        }
    ]
    assert uploads.media_keys == [f"instagram:{INSTAGRAM_URL}:0"]
    assert len(calls) == 1
    assert calls[0]["url"] == signed_url
    headers = calls[0]["headers"]
    assert isinstance(headers, dict)
    assert headers["Referer"] == "https://www.instagram.com/"


async def test_instagram_reuse_survives_rotating_signed_cdn_url(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A second ask for the same Reel reuses the upload even when Instagram rotates the signed URL."""
    forget_reusable_uploads(monkeypatch=monkeypatch)
    calls, _ = _stub_instagram_videos(monkeypatch=monkeypatch)
    monkeypatch.setattr(video_ingest, "upload_reusable_input_file", upload_reusable_input_file)
    files = FakeGeminiFiles()
    client = as_client(fake=FakeGeminiClient(files=files))

    for token in ("token_a", "token_b"):
        serve_conversation(
            monkeypatch,
            downloader=InstagramDownloader,
            post=instagram_post(
                image_urls=[],
                video_urls=[f"https://scontent.cdninstagram.com/clip.mp4?oh={token}"],
            ),
        )
        blocks = await build_instagram_context_messages(
            url=INSTAGRAM_URL,
            image_renderer=None,
            video_client=client,
            deadline=link_build_deadline(),
        )
        assert block_separator(blocks=blocks) == INSTAGRAM_CONTEXT_SEPARATOR

    assert len(calls) == 1
    assert len(files.upload_calls) == 1


async def test_instagram_unattached_video_omits_expiring_signed_url(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """When `video_client=None` or download fails, expiring signed CDN URLs are never printed."""
    signed_url = "https://scontent.cdninstagram.com/v/t50/clip.mp4?oe=6700ABCD&oh=secret"
    serve_conversation(
        monkeypatch,
        downloader=InstagramDownloader,
        post=instagram_post(image_urls=[], video_urls=[signed_url]),
    )
    calls, _ = _stub_instagram_videos(monkeypatch=monkeypatch, refused=frozenset({signed_url}))

    no_client = await build_instagram_context_messages(
        url=INSTAGRAM_URL, image_renderer=None, video_client=None, deadline=link_build_deadline()
    )
    assert calls == []
    assert block_separator(blocks=no_client) == INSTAGRAM_TEXT_ONLY_SEPARATOR
    assert video_count_line(carried=1, attached=0) in block_body(blocks=no_client)
    assert signed_url not in block_body(blocks=no_client)

    failed = await build_instagram_context_messages(
        url=INSTAGRAM_URL,
        image_renderer=None,
        video_client=make_stub_gemini_client(),
        deadline=link_build_deadline(),
    )
    assert len(calls) == 1
    assert block_separator(blocks=failed) == INSTAGRAM_TEXT_ONLY_SEPARATOR
    assert video_count_line(carried=1, attached=0) in block_body(blocks=failed)
    assert signed_url not in block_body(blocks=failed)


async def test_instagram_mixed_carousel_attaches_images_and_video_or_degrades_cleanly(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A carousel with images + video attaches both, and video timeout still keeps images and comments."""
    comments = [InstagramOutput(comment_id="1", text="great reel", author_name="fan")]
    serve_conversation(
        monkeypatch,
        downloader=InstagramDownloader,
        post=instagram_post(
            image_urls=["https://instagram.example/a.jpg"],
            video_urls=["https://scontent.cdninstagram.com/clip.mp4"],
            comments=comments,
        ),
    )
    accept_image_uploads(monkeypatch=monkeypatch)
    _stub_instagram_videos(monkeypatch=monkeypatch)

    blocks = await build_instagram_context_messages(
        url=INSTAGRAM_URL,
        image_renderer=_fake_uploader(),
        video_client=make_stub_gemini_client(),
        deadline=link_build_deadline(),
    )
    assert block_separator(blocks=blocks) == INSTAGRAM_CONTEXT_SEPARATOR
    assert image_count_line(carried=1, attached=1) in block_body(blocks=blocks)
    assert video_count_line(carried=1, attached=1) in block_body(blocks=blocks)
    assert "great reel" in block_body(blocks=blocks)
    assert [
        part["filename"] for part in block_parts(blocks=blocks) if part["type"] == "input_file"
    ] == ["instagram_image_0.jpg", "instagram_video_0.mp4"]

    # Expired media deadline still returns caption + comments cleanly.
    expired = asyncio.get_running_loop().time() + 0.5
    degraded = await build_instagram_context_messages(
        url=INSTAGRAM_URL,
        image_renderer=_fake_uploader(),
        video_client=make_stub_gemini_client(),
        deadline=expired,
    )
    assert block_separator(blocks=degraded) == INSTAGRAM_TEXT_ONLY_SEPARATOR
    assert "great reel" in block_body(blocks=degraded)
