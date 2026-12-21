"""TikTok video URL pattern, query sanitizer, photo-redirect check, and concurrency bounds.

Matches public TikTok video permalinks (`/@<user>/video/<id>`, `m.tiktok.com/v/<id>`) and short
links (`/t/<code>`, `vt.tiktok.com/<code>`, `vm.tiktok.com/<code>`); intentionally excludes
`/photo/` slideshow URLs. Short links can still redirect to a `/photo/` post, so callers check
`is_tiktok_photo_url` on the resolved `webpage_url`.
"""

import re
from typing import Final
from urllib.parse import urlparse

from discordbot.utils.urls import (
    URL_START_ANCHOR,
    PostLink,
    normalized_url,
    normalized_host,
    host_matches_domain,
)
from discordbot.utils.asyncio_locks import KeyedLockManager, LoopLocalSemaphore

# Host-anchored to reject lookalike domains and query-embedded URLs; intentionally excludes
# `/photo/` slideshow paths; trailing class stops before CJK and sentence punctuation.
TIKTOK_URL_RE: Final[re.Pattern[str]] = re.compile(
    pattern=rf"{URL_START_ANCHOR}https?://"
    r"(?:"
    r"(?:www\.|m\.)?tiktok\.com/(?:@[A-Za-z0-9._-]+/video/\d+|t/[A-Za-z0-9]+)/?"
    r"|m\.tiktok\.com/v/\d+(?:\.html)?/?"
    r"|(?:vt|vm)\.tiktok\.com/[A-Za-z0-9]+/?"
    r")"
    r"(?:\?[A-Za-z0-9=&%_.-]*[A-Za-z0-9_-])?",
    flags=re.IGNORECASE,
)
TIKTOK_POST_LINK: Final[PostLink] = PostLink(pattern=TIKTOK_URL_RE)

# Matches `/@<user>/photo/<id>` or `/photo/<id>` paths after short-link resolution.
_PHOTO_PATH_RE: Final[re.Pattern[str]] = re.compile(
    pattern=r"/(?:@[^/]+/)?photo/\d+(?:/|$)", flags=re.IGNORECASE
)

# Bounds concurrent background TikTok yt-dlp fetches across auto-expansion and AI ingestion.
TIKTOK_FETCH_CONCURRENCY = 2

tiktok_fetch_semaphore = LoopLocalSemaphore(capacity_provider=lambda: TIKTOK_FETCH_CONCURRENCY)

# Collapses simultaneous requests for the same TikTok URL across auto-expansion turns.
tiktok_url_locks: KeyedLockManager[str] = KeyedLockManager()


def strip_tiktok_url_query(url: str) -> str:
    """Drops query and fragment components so tracking params stay out of logs, links, and cache keys.

    Args:
        url (str): Raw or resolved TikTok URL.
    """
    stripped = url.strip()
    if not stripped:
        return ""
    try:
        parsed = urlparse(url=normalized_url(url=stripped))
    except ValueError:
        return ""
    if parsed.scheme and parsed.netloc:
        return f"{parsed.scheme}://{parsed.netloc}{parsed.path}"
    if parsed.netloc:
        return f"https://{parsed.netloc}{parsed.path}"
    return parsed.path


def is_tiktok_photo_url(url: str) -> bool:
    """Returns whether `url` points at a TikTok `/photo/` slideshow post rather than a video.

    Args:
        url (str): Resolved canonical URL (e.g. `VideoMetadata.webpage_url`).
    """
    stripped = url.strip()
    if not stripped:
        return False
    try:
        parsed = urlparse(url=normalized_url(url=stripped))
    except ValueError:
        return False
    host = normalized_host(url=stripped)
    if not host_matches_domain(host=host, domain="tiktok.com"):
        return False
    return _PHOTO_PATH_RE.search(string=parsed.path) is not None
