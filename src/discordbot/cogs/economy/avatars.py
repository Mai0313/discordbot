"""Bounded TTL avatar fetcher for Pillow leaderboard podium rendering."""

from time import monotonic
from typing import Final
import asyncio
from collections.abc import Callable, Sequence, Awaitable

import aiohttp
import logfire

from discordbot.utils.lru import BoundedLRU
from discordbot.typings.timeouts import ECONOMY_AVATAR_FETCH_TIMEOUT_SECONDS

type AvatarFetcher = Callable[[str, float], Awaitable[bytes | None]]

_AVATAR_MAX_BYTES: Final[int] = 2 * 1024 * 1024
_AVATAR_CACHE_MAX_ENTRIES: Final[int] = 128
_AVATAR_HIT_TTL_SECONDS: Final[float] = 300.0
_AVATAR_MISS_TTL_SECONDS: Final[float] = 60.0

_avatar_cache: BoundedLRU[str, tuple[float, bytes | None]] = BoundedLRU(
    max_entries=_AVATAR_CACHE_MAX_ENTRIES
)


def clear_avatar_cache() -> None:
    """Clears the process-local avatar byte cache."""
    _avatar_cache.clear()


async def _http_fetch_avatar(url: str, timeout_seconds: float) -> bytes | None:
    """Downloads up to `_AVATAR_MAX_BYTES` from `url` within `timeout_seconds`, else returns None."""
    timeout = aiohttp.ClientTimeout(total=timeout_seconds)
    try:
        async with aiohttp.ClientSession(timeout=timeout) as session, session.get(url=url) as resp:
            if resp.status != 200:
                return None
            chunks: list[bytes] = []
            total = 0
            async for chunk in resp.content.iter_chunked(32_768):
                total += len(chunk)
                if total > _AVATAR_MAX_BYTES:
                    return None
                chunks.append(chunk)
            return b"".join(chunks) or None
    # Broad on purpose: avatar fetching is best-effort for decorative podium portraits, and
    # offline test sandboxes or transient CDN errors must degrade cleanly to monograms.
    except Exception as exc:
        logfire.debug(
            "Leaderboard avatar fetch failed; falling back to monogram",
            url=url,
            error_type=type(exc).__name__,
        )
        return None


async def _fetch_one_cached(
    url: str, timeout_seconds: float, fetcher: AvatarFetcher
) -> bytes | None:
    """Returns cached or freshly fetched avatar bytes for `url`, or None on empty/failed fetch."""
    cleaned = url.strip()
    if not cleaned:
        return None
    now = monotonic()
    cached = _avatar_cache.get(key=cleaned)
    if cached is not None:
        cached_at, payload = cached
        ttl = _AVATAR_HIT_TTL_SECONDS if payload is not None else _AVATAR_MISS_TTL_SECONDS
        if now - cached_at <= ttl:
            return payload
        _avatar_cache.pop(key=cleaned)

    try:
        payload = await asyncio.wait_for(
            fetcher(cleaned, timeout_seconds), timeout=timeout_seconds
        )
    # Broad on purpose: custom or HTTP fetchers degrade to monogram fallback on any error/timeout.
    except Exception as exc:
        logfire.debug(
            "Leaderboard avatar fetch timed out or errored; falling back to monogram",
            url=cleaned,
            error_type=type(exc).__name__,
        )
        payload = None
    _avatar_cache.set(key=cleaned, value=(monotonic(), payload))
    return payload


async def fetch_avatars(
    urls: Sequence[str],
    timeout_seconds: float = ECONOMY_AVATAR_FETCH_TIMEOUT_SECONDS,
    fetcher: AvatarFetcher | None = None,
) -> dict[str, bytes]:
    """Concurrently fetches avatar bytes for non-empty `urls`, omitting failed entries.

    Args:
        urls (Sequence[str]): Candidate avatar URLs to download concurrently.
        timeout_seconds (float): Per-avatar timeout budget in seconds.
        fetcher (AvatarFetcher | None): Optional injectable async `(url, timeout) -> bytes | None`
            used by tests instead of live HTTP.
    """
    unique_urls: list[str] = []
    seen: set[str] = set()
    for raw_url in urls:
        cleaned = raw_url.strip()
        if cleaned and cleaned not in seen:
            seen.add(cleaned)
            unique_urls.append(cleaned)
    if not unique_urls:
        return {}

    resolved_fetcher = _http_fetch_avatar if fetcher is None else fetcher
    tasks: list[Awaitable[bytes | None]] = []
    for url in unique_urls:
        tasks.append(
            _fetch_one_cached(url=url, timeout_seconds=timeout_seconds, fetcher=resolved_fetcher)
        )
    results = await asyncio.gather(*tasks)
    return {url: data for url, data in zip(unique_urls, results, strict=True) if data is not None}
