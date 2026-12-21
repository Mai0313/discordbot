"""Tests for TikTok URL matching, query sanitization, photo-redirect detection, and locks."""

import asyncio

import pytest

from discordbot.services.platforms.tiktok import (
    TIKTOK_URL_RE,
    TIKTOK_POST_LINK,
    TIKTOK_FETCH_CONCURRENCY,
    tiktok_url_locks,
    is_tiktok_photo_url,
    strip_tiktok_url_query,
    tiktok_fetch_semaphore,
)


@pytest.mark.parametrize(
    argnames=("text", "expected"),
    argvalues=[
        (
            "check https://www.tiktok.com/@alice/video/7123456789012345678 out",
            "https://www.tiktok.com/@alice/video/7123456789012345678",
        ),
        (
            "https://m.tiktok.com/@bob.1_2-3/video/7123456789012345678/?_r=1&_t=abc",
            "https://m.tiktok.com/@bob.1_2-3/video/7123456789012345678/?_r=1&_t=abc",
        ),
        (
            "http://tiktok.com/@carol/video/7123456789012345678",
            "http://tiktok.com/@carol/video/7123456789012345678",
        ),
        ("https://www.tiktok.com/t/ZT8abc123/", "https://www.tiktok.com/t/ZT8abc123/"),
        ("https://m.tiktok.com/t/ZT8abc123", "https://m.tiktok.com/t/ZT8abc123"),
        ("https://tiktok.com/t/ZT8abc123?_r=1", "https://tiktok.com/t/ZT8abc123?_r=1"),
        (
            "https://m.tiktok.com/v/7123456789012345678.html",
            "https://m.tiktok.com/v/7123456789012345678.html",
        ),
        (
            "https://m.tiktok.com/v/7123456789012345678/",
            "https://m.tiktok.com/v/7123456789012345678/",
        ),
        ("https://vt.tiktok.com/ZSj12345/", "https://vt.tiktok.com/ZSj12345/"),
        ("https://vm.tiktok.com/ZM12345?_r=1", "https://vm.tiktok.com/ZM12345?_r=1"),
        (
            "看這個 https://www.tiktok.com/@alice/video/7123456789012345678?foo=bar。很好笑",
            "https://www.tiktok.com/@alice/video/7123456789012345678?foo=bar",
        ),
        (
            "看這個https://www.tiktok.com/@alice/video/7123456789012345678",
            "https://www.tiktok.com/@alice/video/7123456789012345678",
        ),
    ],
)
def test_tiktok_url_pattern_matches_supported_video_links(text: str, expected: str) -> None:
    """Every supported public TikTok video permalink and short-link form matches cleanly."""
    assert TIKTOK_POST_LINK.first_in(texts=(text,)) == expected


@pytest.mark.parametrize(
    argnames="text",
    argvalues=[
        "https://www.tiktok.com/@alice/photo/7123456789012345678",
        "https://m.tiktok.com/@alice/photo/7123456789012345678?_r=1",
        "https://www.tiktok.com/@alice",
        "https://www.tiktok.com/live",
        "https://www.tiktok.com/v/7123456789012345678.html",
        "https://not-tiktok.com/@alice/video/7123456789012345678",
        "https://evil.example/?u=www.tiktok.com/@alice/video/7123456789012345678",
        "xhttps://www.tiktok.com/@alice/video/7123456789012345678",
        "https://tiktok.com.evil.example/@alice/video/7123456789012345678",
    ],
)
def test_tiktok_url_pattern_rejects_photo_profile_and_lookalike_links(text: str) -> None:
    """`/photo/` slideshows, profiles, live hubs, and lookalike hosts are rejected."""
    assert TIKTOK_URL_RE.search(string=text) is None
    assert TIKTOK_POST_LINK.first_in(texts=(text,)) is None


@pytest.mark.parametrize(
    argnames=("raw", "expected"),
    argvalues=[
        (
            "https://www.tiktok.com/@alice/video/7123456789012345678?_r=1&_t=ZS-8abc#section",
            "https://www.tiktok.com/@alice/video/7123456789012345678",
        ),
        ("https://vt.tiktok.com/ZSj12345/?is_from_webapp=1", "https://vt.tiktok.com/ZSj12345/"),
        (
            "https://www.tiktok.com/@alice/video/7123456789012345678",
            "https://www.tiktok.com/@alice/video/7123456789012345678",
        ),
        (
            "www.tiktok.com/@alice/video/7123456789012345678?_r=1",
            "https://www.tiktok.com/@alice/video/7123456789012345678",
        ),
        ("", ""),
        ("   ", ""),
    ],
)
def test_strip_tiktok_url_query_removes_tracking_and_fragments(raw: str, expected: str) -> None:
    """Query strings and fragments are removed cleanly without mangling the path."""
    assert strip_tiktok_url_query(url=raw) == expected


@pytest.mark.parametrize(
    argnames=("url", "expected"),
    argvalues=[
        ("https://www.tiktok.com/@alice/photo/7123456789012345678", True),
        ("https://m.tiktok.com/@alice/photo/7123456789012345678?_r=1", True),
        ("https://tiktok.com/@alice/photo/7123456789012345678/", True),
        ("https://www.tiktok.com/photo/7123456789012345678", True),
        ("https://www.tiktok.com/@alice/video/7123456789012345678", False),
        ("https://www.tiktok.com/@photo_lover/video/7123456789012345678", False),
        ("https://example.com/@alice/photo/7123456789012345678", False),
        ("", False),
    ],
)
def test_is_tiktok_photo_url_detects_photo_slideshows_only(url: str, expected: bool) -> None:
    """Detects TikTok `/photo/<id>` redirect targets without false-positiving on handles or other hosts."""
    assert is_tiktok_photo_url(url=url) is expected


async def test_tiktok_concurrency_primitives_work_on_active_loop() -> None:
    """Loop-local semaphore and keyed lock acquire cleanly without cross-loop leakage."""
    assert TIKTOK_FETCH_CONCURRENCY == 2
    async with (
        tiktok_url_locks.hold(key="https://www.tiktok.com/@alice/video/1"),
        tiktok_fetch_semaphore.get(),
    ):
        await asyncio.sleep(0)
