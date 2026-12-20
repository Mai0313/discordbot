"""Xiaohongshu / RedNote URL parsing and server-rendered page extraction.

Reads logged-out public notes and their preloaded comment threads from `window.__INITIAL_STATE__`
using a mobile Safari user-agent (`_MOBILE_HEADERS`), which serves a smaller payload (~150 KB vs
~435 KB desktop), full-resolution JPEG images (`H5_DTL`), direct MP4 video streams, and preloaded
nested comments (`noteData.data.commentData.comments`, empty on desktop SSR). Also parses desktop
`note.noteDetailMap` payloads as a fallback.

Logged-out note reads require the note-scoped `xsec_token` query parameter; missing tokens redirect
to `/404/sec_*`. `XiaohongshuURL.clean_url` rewrites every accepted note path (including
`/explore/<id>` and `/user/profile/<uid>/<id>`, which otherwise fails logged out) onto
`https://www.rednote.com/discovery/item/<id>` while preserving `xsec_token` and stripping
sharer-tracking parameters (`shareRedId`, `share_id`, `author_share`, `apptime`, `xhsshare`,
`source`). Short links (`xhslink.com`) resolve hop-by-hop via `Location` headers so off-domain
redirects are rejected and tracking parameters are never forwarded to the note fetch.

Downloads nothing — still image, video, and Live Photo clip URLs are upgraded to HTTPS and returned
directly on `XiaohongshuOutput`, matching `InstagramDownloader` and `FacebookDownloader`.
"""

import re
import json
from typing import Any, Final
from datetime import datetime
from functools import cached_property
from urllib.parse import ParseResult, urljoin, parse_qs, urlparse, urlencode, urlunparse

import logfire
from pydantic import Field, BaseModel, computed_field
import requests
from requests.exceptions import RequestException

from discordbot.utils.urls import (
    URL_START_ANCHOR,
    PostLink,
    normalized_url,
    normalized_host,
    host_matches_domain,
)
from discordbot.typings.timeouts import (
    XIAOHONGSHU_PAGE_TIMEOUT_SECONDS,
    XIAOHONGSHU_SHORT_LINK_TIMEOUT_SECONDS,
)
from discordbot.utils.link_errors import LinkRetryableError, link_fetch_error
from discordbot.services.platforms.base import (
    PlatformOutput,
    PlatformDownloader,
    PlatformConversation,
    thread_branches,
)
from discordbot.services.platforms.page_json import (
    JsonValue,
    FetchedPage,
    str_of,
    time_of,
    deep_get,
    fetch_page,
)

_NOTE_DOMAINS: Final[frozenset[str]] = frozenset({"xiaohongshu.com", "rednote.com"})
_SHORT_LINK_DOMAINS: Final[frozenset[str]] = frozenset({"xhslink.com"})
_ALLOWED_DOMAINS: Final[frozenset[str]] = _NOTE_DOMAINS | _SHORT_LINK_DOMAINS

_CANONICAL_XIAOHONGSHU_HOST: Final[str] = "www.rednote.com"
_ORIGIN_VIDEO_CDN_BASE: Final[str] = "https://sns-video-bd.xhscdn.com"
_XSEC_TOKEN_PARAM: Final[str] = "xsec_token"  # noqa: S105 -- query parameter name, not a secret
_MAX_REDIRECTS: Final[int] = 5

# Timestamps >= 10^11 are Unix epoch milliseconds (post-1973); smaller values are epoch seconds.
_EPOCH_MS_THRESHOLD: Final[int] = 10**11

# Mobile Safari headers unlock the H5 SSR layout with preloaded comments and JPEG `H5_DTL` images.
_MOBILE_HEADERS: Final[dict[str, str]] = {
    "User-Agent": (
        "Mozilla/5.0 (iPhone; CPU iPhone OS 17_5 like Mac OS X) "
        "AppleWebKit/605.1.15 (KHTML, like Gecko) Version/17.5 Mobile/15E148 Safari/604.1"
    ),
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
    "Accept-Language": "zh-TW,zh;q=0.9,en;q=0.8",
}

# Whole-label host anchor (`is_xiaohongshu_post_url` filters non-posts); ASCII tail allows
# trailing `=` so base64 `xsec_token` padding survives while stopping before CJK punctuation.
XIAOHONGSHU_URL_RE: Final[re.Pattern[str]] = re.compile(
    pattern=rf"{URL_START_ANCHOR}https?://(?:[A-Za-z0-9-]+\.)*"
    r"(?:xiaohongshu|rednote|xhslink)\.com/"
    r"[A-Za-z0-9_.?=&%/~:+-]*[A-Za-z0-9_=-]/?",
    flags=re.IGNORECASE,
)

# 24-hex ObjectId note paths across discovery, explore, and profile-opened note links.
_NOTE_PATH_RE: Final[re.Pattern[str]] = re.compile(
    pattern=r"^/(?:discovery/item|explore|user/profile/[^/]+)/(?P<id>[0-9a-fA-F]{24})(?:/|$)"
)

# `xhslink.com` short links carry one or two path segments (e.g. `/o/19JtMClTMSA`, `/a/<code>`, `/<code>`).
_SHORT_LINK_PATH_RE: Final[re.Pattern[str]] = re.compile(
    pattern=r"^/(?:[A-Za-z0-9]+/)?[A-Za-z0-9_-]+/?$"
)

# Non-greedy up to `</script>` so nested braces inside `__INITIAL_STATE__` do not truncate.
_INITIAL_STATE_RE: Final[re.Pattern[str]] = re.compile(
    pattern=r"window\.__INITIAL_STATE__\s*=\s*(\{.*?\})\s*;?\s*</script>", flags=re.DOTALL
)

# Matches JSON strings verbatim first so JS-only literals inside quoted text stay untouched.
_JS_TOKEN_RE: Final[re.Pattern[str]] = re.compile(
    pattern=r'"(?:\\.|[^"\\])*"|\b(?:undefined|NaN)\b|-?\bInfinity\b|\bnew\s+(?:Set|Map)\s*\('
)

# Inline topic suffix Xiaohongshu appends to hashtags (`#老虎[话题]#`, `#A[话题]##B[话题]#`).
_TOPIC_TAG_SUFFIX_RE: Final[re.Pattern[str]] = re.compile(pattern=r"\[话题\]#")

# Localized or abbreviated engagement count strings (e.g. `8757`, `1.2万`, `10万+`, `1.5k`).
_COUNT_RE: Final[re.Pattern[str]] = re.compile(
    pattern=r"^(?P<num>\d+(?:\.\d+)?)\s*(?P<unit>[kKmMwW万萬亿億]?)\+?$"
)
_COUNT_MULTIPLIERS: Final[dict[str, int]] = {
    "": 1,
    "k": 1_000,
    "w": 10_000,
    "万": 10_000,
    "萬": 10_000,
    "m": 1_000_000,
    "亿": 100_000_000,
    "億": 100_000_000,
}

# Preferred video codec order: H.264 first for universal Discord and browser playback.
_VIDEO_CODEC_ORDER: Final[tuple[str, ...]] = ("h264", "h265", "av1", "h266")

# Preferred image scene order: mobile full-res JPEG first, then desktop full-res default.
_IMAGE_SCENE_ORDER: Final[tuple[str, ...]] = ("H5_DTL", "WB_DFT")

# `/website-login/error` codes indicating an invalid/expired link or unavailable note (not a rate limit).
_UNAVAILABLE_ERROR_CODES: Final[frozenset[str]] = frozenset({"300017", "300031"})

# HTML markers indicating an anti-bot verification wall when no `__INITIAL_STATE__` is present.
_CHALLENGE_MARKERS: Final[tuple[str, ...]] = (
    "website-login/captcha",
    "redcaptcha",
    "xhs-captcha",
    "verifyType",
)


def is_xiaohongshu_url(url: str) -> bool:
    """Returns whether `url` points at `xiaohongshu.com`, `rednote.com`, or `xhslink.com`.

    Matches whole host labels only and accepts scheme-less pastes (`xhslink.com/o/...`).

    Args:
        url (str): The URL to test.
    """
    host = normalized_host(url=url)
    return any(host_matches_domain(host=host, domain=domain) for domain in _ALLOWED_DOMAINS)


def is_xiaohongshu_post_url(url: str) -> bool:
    """Returns whether `url` names a single Xiaohongshu/RedNote note or `xhslink.com` short link.

    Rejects unrelated hosts as well as profiles (`/user/profile/<uid>`), explore home (`/explore`),
    search (`/search_result`), notifications, and bare `xhslink.com/` links before any fetch.

    Args:
        url (str): Candidate URL to check.
    """
    if not is_xiaohongshu_url(url=url):
        return False
    parsed = XiaohongshuURL(raw_url=url)
    return bool(parsed.note_id or parsed.is_short_link)


XIAOHONGSHU_POST_LINK: Final[PostLink] = PostLink(
    pattern=XIAOHONGSHU_URL_RE, accept=is_xiaohongshu_post_url
)


class XiaohongshuURL(BaseModel):
    """Parses and normalises a Xiaohongshu, RedNote, or `xhslink.com` URL.

    `note_id` is empty for `xhslink.com` short links (resolved via redirect) and non-post pages.
    """

    raw_url: str = Field(..., description="Original Xiaohongshu or RedNote URL provided by caller")

    @cached_property
    def _parsed(self) -> ParseResult | None:
        """Parsed form of `raw_url`, or `None` when malformed."""
        try:
            return urlparse(url=normalized_url(url=self.raw_url))
        except ValueError:
            return None

    @cached_property
    def _host(self) -> str:
        """Lower-cased hostname of `raw_url`, or an empty string when absent or malformed."""
        parsed = self._parsed
        return (parsed.hostname or "").lower() if parsed is not None else ""

    @computed_field
    @cached_property
    def note_id(self) -> str:
        """Returns the 24-character hex note id, or an empty string for short links or non-posts."""
        parsed = self._parsed
        if parsed is None or not any(
            host_matches_domain(host=self._host, domain=domain) for domain in _NOTE_DOMAINS
        ):
            return ""
        match = _NOTE_PATH_RE.match(string=parsed.path)
        return match.group("id").lower() if match else ""

    @computed_field
    @cached_property
    def xsec_token(self) -> str:
        """Returns the note-scoped `xsec_token` query parameter, or an empty string when absent."""
        parsed = self._parsed
        if parsed is None:
            return ""
        values = parse_qs(qs=parsed.query).get(_XSEC_TOKEN_PARAM)
        return values[0].strip() if values and values[0].strip() else ""

    @computed_field
    @cached_property
    def is_short_link(self) -> bool:
        """Returns whether the URL is a `xhslink.com` short link requiring redirect resolution."""
        parsed = self._parsed
        if parsed is None:
            return False
        if not any(
            host_matches_domain(host=self._host, domain=domain) for domain in _SHORT_LINK_DOMAINS
        ):
            return False
        return bool(_SHORT_LINK_PATH_RE.match(string=parsed.path))

    @computed_field
    @cached_property
    def clean_url(self) -> str:
        """Returns the canonical `https://www.rednote.com/discovery/item/<note_id>` URL.

        Preserves `xsec_token` when present so logged-out reads and links remain accessible, while
        stripping sharer-identifying and app-tracking parameters (`shareRedId`, `share_id`,
        `author_share`, `apptime`, `xhsshare`, `source`). Returns `raw_url` when `note_id` is empty.
        """
        if not self.note_id:
            return self.raw_url
        query = (
            urlencode(query=[(_XSEC_TOKEN_PARAM, self.xsec_token)], safe="=")
            if self.xsec_token
            else ""
        )
        return urlunparse((
            "https",
            _CANONICAL_XIAOHONGSHU_HOST,
            f"/discovery/item/{self.note_id}",
            "",
            query,
            "",
        ))


class XiaohongshuOutput(PlatformOutput):
    """One Xiaohongshu / RedNote note or comment.

    `text` combines `title` and the cleaned body (`[话题]#` topic markers stripped) for the post so
    generic `PlatformOutput` renderers see the complete note, while `title` keeps the headline
    separately. `url` holds the canonical sanitized note URL even on comments. For video notes, the
    cover image goes into `video_poster_urls` rather than `image_urls`; for Live Photo slides, the
    still frames stay in `image_urls` and their companion motion clips go in `live_photo_video_urls`.
    """

    note_id: str = Field(
        default="", description="Xiaohongshu's 24-character hex note id; empty on comments"
    )
    title: str = Field(
        default="", description="The note's headline; empty on title-less notes and comments"
    )
    note_type: str = Field(
        default="",
        description="Note kind reported by Xiaohongshu (`normal` or `video`); empty on comments",
    )
    collected_count: int = Field(
        default=0, description="Bookmarks / favorites reported by the note; 0 on comments"
    )
    share_count: int = Field(default=0, description="Shares reported by the note; 0 on comments")
    tags: list[str] = Field(
        default_factory=list, description="Topic tag names carried by the note; empty on comments"
    )
    video_poster_urls: list[str] = Field(
        default_factory=list,
        description="Cover / poster image URLs for a video note; empty on photo notes and comments",
    )
    live_photo_video_urls: list[str] = Field(
        default_factory=list,
        description="Companion motion clip URLs for Live Photo slides, kept apart from `video_urls`",
    )


class XiaohongshuConversation(PlatformConversation[XiaohongshuOutput]):
    """One Xiaohongshu / RedNote note and the preloaded comment threads under it.

    `chain` has one element (no ancestors), `reply_branches` holds the comments preloaded in the
    mobile H5 payload grouped via `thread_branches`, and `selected_comment_id` is always empty.
    """


def _upgrade_https(url: str) -> str:
    """Upgrades an `http://` CDN URL to `https://`, leaving other URLs untouched."""
    if url.startswith("http://"):
        return f"https://{url[len('http://') :]}"
    return url


def _strip_url_query(url: str) -> str:
    """Drops query and fragment components so tokens and sharer params stay out of logs and errors."""
    try:
        parsed = urlparse(url=normalized_url(url=url.strip()))
    except ValueError:
        return ""
    if parsed.scheme and parsed.netloc:
        return f"{parsed.scheme}://{parsed.netloc}{parsed.path}"
    if parsed.netloc:
        return f"https://{parsed.netloc}{parsed.path}"
    return parsed.path


def _clean_desc(text: str) -> str:
    """Strips Xiaohongshu's inline `[话题]#` hashtag suffix while keeping following words apart."""
    # Insert a space when a topic tag immediately butts into another `#tag` or word character.
    cleaned = _TOPIC_TAG_SUFFIX_RE.sub(
        repl=lambda match: (
            " "
            if match.end() < len(text)
            and (text[match.end()] == "#" or text[match.end()].isalnum())
            else ""
        ),
        string=text,
    )
    return cleaned.strip()


def _parse_count(value: JsonValue) -> int:
    """Parses a Xiaohongshu integer or localized/abbreviated count string (e.g. `1.2万`, `10万+`)."""
    if isinstance(value, bool):
        return 0
    if isinstance(value, int):
        return max(value, 0)
    if not isinstance(value, str):
        return 0
    cleaned = value.replace(",", "").strip()
    if not cleaned:
        return 0
    match = _COUNT_RE.match(string=cleaned)
    if match is None:
        return 0
    number = float(match.group("num"))
    unit = match.group("unit")
    multiplier = _COUNT_MULTIPLIERS.get(unit.lower(), _COUNT_MULTIPLIERS.get(unit, 1))
    return round(number * multiplier)


def _time_ms_of(value: JsonValue) -> datetime | None:
    """Converts a positive Unix timestamp in milliseconds (or seconds) to a UTC `datetime`."""
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        return None
    seconds = value // 1000 if value >= _EPOCH_MS_THRESHOLD else value
    return time_of(value=seconds)


def _find_matching_paren(text: str, start: int) -> int:
    """Returns the index of the `)` matching the `(` before `start`, ignoring quoted strings."""
    depth = 1
    in_string = False
    escaped = False
    for index in range(start, len(text)):
        char = text[index]
        if in_string:
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == '"':
                in_string = False
            continue
        if char == '"':
            in_string = True
        elif char == "(":
            depth += 1
        elif char == ")":
            depth -= 1
            if depth == 0:
                return index
    return -1


def _sanitize_js_object(raw: str) -> str:
    """Converts JS-only tokens (`undefined`, `NaN`, `Infinity`, `new Set(...)`, `new Map(...)`) to JSON.

    Quoted JSON strings are copied verbatim so literals inside user text stay untouched.
    """
    parts: list[str] = []
    pos = 0
    while True:
        match = _JS_TOKEN_RE.search(string=raw, pos=pos)
        if match is None:
            parts.append(raw[pos:])
            return "".join(parts)
        parts.append(raw[pos : match.start()])
        token = match.group(0)
        if token.startswith('"'):
            parts.append(token)
            pos = match.end()
        elif token.startswith("new"):
            close = _find_matching_paren(text=raw, start=match.end())
            if close == -1:
                parts.append(token)
                pos = match.end()
            else:
                inner = _sanitize_js_object(raw=raw[match.end() : close]).strip()
                parts.append(inner if inner else "[]")
                pos = close + 1
        else:
            parts.append("null")
            pos = match.end()


def _extract_initial_state(html: str) -> dict[str, Any] | None:
    """Extracts and parses `window.__INITIAL_STATE__` from page HTML, or `None` if absent/invalid."""
    match = _INITIAL_STATE_RE.search(string=html)
    if match is None:
        return None
    sanitized = _sanitize_js_object(raw=match.group(1))
    try:
        parsed = json.loads(s=sanitized)
    except ValueError:
        logfire.debug("Skipped an unparsable Xiaohongshu __INITIAL_STATE__ block", _exc_info=True)
        return None
    return parsed if isinstance(parsed, dict) else None


def _best_image_url(item: dict[str, Any]) -> str:
    """Returns the highest-resolution HTTPS image URL for one `imageList` or `cover` entry."""
    info_list = item.get("infoList")
    scenes: dict[str, str] = {}
    first_info_url = ""
    if isinstance(info_list, list):
        for entry in info_list:
            if not isinstance(entry, dict):
                continue
            entry_url = str_of(value=entry.get("url"))
            if not entry_url:
                continue
            if not first_info_url:
                first_info_url = entry_url
            scene = str_of(value=entry.get("imageScene"))
            if scene and scene not in scenes:
                scenes[scene] = entry_url

    candidates = (
        scenes.get(_IMAGE_SCENE_ORDER[0], ""),
        str_of(value=item.get("url")),
        scenes.get(_IMAGE_SCENE_ORDER[1], ""),
        str_of(value=item.get("urlDefault")),
        str_of(value=item.get("urlPre")),
        first_info_url,
    )
    for candidate in candidates:
        if candidate:
            return _upgrade_https(url=candidate)
    return ""


def _stream_url(entry: dict[str, Any]) -> str:
    """Returns a stream entry's HTTPS URL from `masterUrl` or its first `backupUrls` fallback."""
    master = str_of(value=entry.get("masterUrl"))
    if master:
        return _upgrade_https(url=master)
    backups = entry.get("backupUrls")
    if isinstance(backups, list):
        for candidate in backups:
            if isinstance(candidate, str) and candidate:
                return _upgrade_https(url=candidate)
    return ""


def _stream_rank(entry: dict[str, Any]) -> tuple[int, int, int]:
    """Ranks video stream renditions by pixel area, average bitrate, and byte size."""
    width = entry.get("width")
    height = entry.get("height")
    bitrate = entry.get("avgBitrate")
    size = entry.get("size")
    pixels = (
        width * height
        if isinstance(width, int)
        and isinstance(height, int)
        and not isinstance(width, bool)
        and not isinstance(height, bool)
        else 0
    )
    avg_bitrate = bitrate if isinstance(bitrate, int) and not isinstance(bitrate, bool) else 0
    byte_size = size if isinstance(size, int) and not isinstance(size, bool) else 0
    return (pixels, avg_bitrate, byte_size)


def _best_stream_url(stream_map: JsonValue) -> str:
    """Selects the highest-quality direct video URL in `_VIDEO_CODEC_ORDER`."""
    if not isinstance(stream_map, dict):
        return ""
    for codec in _VIDEO_CODEC_ORDER:
        entries = stream_map.get(codec)
        if not isinstance(entries, list):
            continue
        valid = [
            (entry, url)
            for entry in entries
            if isinstance(entry, dict) and (url := _stream_url(entry=entry))
        ]
        if valid:
            _, best_url = max(valid, key=lambda pair: _stream_rank(entry=pair[0]))
            return best_url
    return ""


def _is_readable_note_dict(note: JsonValue) -> bool:
    """Returns whether `note` carries content or media rather than an empty error stub."""
    if not isinstance(note, dict):
        return False
    return bool(
        note.get("title") or note.get("desc") or note.get("imageList") or note.get("video")
    )


def _note_matches_id(note: dict[str, Any], note_id: str) -> bool:
    """Returns whether `note`'s `noteId`, when present, matches the requested `note_id`."""
    actual = str_of(value=note.get("noteId")).lower()
    return not actual or actual == note_id


def _check_error_landing(url: str) -> bool:
    """Classifies Xiaohongshu error or anti-bot landing URLs.

    Returns `True` when `url` is a terminal unavailable page (`/404*` or an unavailable
    `/website-login/error` code) and `False` when `url` is a normal page.

    Raises:
        LinkRetryableError: When `url` is a captcha or retryable security/rate-limit wall.
    """
    parsed = urlparse(url=url)
    path = parsed.path.lower()
    if path == "/404" or path.startswith("/404/"):
        return True
    if path.startswith("/website-login/captcha"):
        raise LinkRetryableError(
            f"Xiaohongshu served a captcha challenge at {_strip_url_query(url=url)}"
        )
    if path.startswith("/website-login/error"):
        error_codes = parse_qs(qs=parsed.query).get("error_code")
        code = error_codes[0] if error_codes else ""
        if code in _UNAVAILABLE_ERROR_CODES:
            return True
        raise LinkRetryableError(
            f"Xiaohongshu served a security or rate-limit page (error_code={code or 'unknown'})"
        )
    return False


class XiaohongshuDownloader(PlatformDownloader):
    """Reads a public Xiaohongshu / RedNote note and its preloaded comments from page HTML."""

    def _redirect_target(self, url: str) -> str:
        """Returns the absolute `Location` header for one short-link hop without reading the body."""
        try:
            with requests.Session() as session:
                response = session.get(
                    url=url,
                    headers=_MOBILE_HEADERS,
                    allow_redirects=False,
                    timeout=XIAOHONGSHU_SHORT_LINK_TIMEOUT_SECONDS,
                    stream=True,
                )
                location = response.headers.get("Location", "")
                response.close()
                response.raise_for_status()
        except RequestException as error:
            raise link_fetch_error(error=error, url=_strip_url_query(url=url)) from error

        if not location:
            return ""
        return urljoin(base=url, url=location)

    def _resolve_short_link(self, url: str) -> XiaohongshuURL | None:
        """Follows `xhslink.com` redirect hops until a note id is found, or returns `None`.

        Stops immediately on off-domain targets, error landings, or non-note Xiaohongshu/RedNote
        URLs (such as profile or homepage redirects) so sharer-tracking parameters are never
        forwarded to another fetch, and caps resolution at `_MAX_REDIRECTS` HTTP hops.
        """
        stripped = url.strip()
        current = stripped if "://" in stripped else f"https://{stripped}"
        for hop in range(_MAX_REDIRECTS + 1):
            if not is_xiaohongshu_url(url=current):
                logfire.info(
                    "Xiaohongshu short link redirected off-domain; treating it as unreadable",
                    url=_strip_url_query(url=url),
                    redirect_target=_strip_url_query(url=current),
                )
                return None
            if _check_error_landing(url=current):
                logfire.info(
                    "Xiaohongshu short link landed on an unavailable page",
                    url=_strip_url_query(url=url),
                    redirect_target=_strip_url_query(url=current),
                )
                return None
            candidate = XiaohongshuURL(raw_url=current)
            if candidate.note_id:
                return candidate
            if not candidate.is_short_link:
                logfire.info(
                    "Xiaohongshu short link resolved to a non-note page; treating it as unreadable",
                    url=_strip_url_query(url=url),
                    redirect_target=_strip_url_query(url=current),
                )
                return None
            if hop == _MAX_REDIRECTS:
                break
            location = self._redirect_target(url=current)
            if not location:
                return None
            current = location

        logfire.info(
            "Xiaohongshu short link exceeded redirect limit without naming a note",
            url=_strip_url_query(url=url),
        )
        return None

    def _resolve_note_url(self, url: str) -> XiaohongshuURL | None:
        """Validates `url`, resolves any short link, and returns a note-bearing `XiaohongshuURL`."""
        if not is_xiaohongshu_url(url=url):
            logfire.info(
                "Not a Xiaohongshu URL; treating it as unreadable", url=_strip_url_query(url=url)
            )
            return None

        parsed = XiaohongshuURL(raw_url=url)
        if parsed.is_short_link:
            resolved = self._resolve_short_link(url=url)
            if resolved is None:
                return None
            parsed = resolved

        if not parsed.note_id:
            logfire.info(
                "A Xiaohongshu URL names no note; treating it as unreadable",
                url=_strip_url_query(url=url),
            )
            return None
        return parsed

    def _fetch_page(self, url: str) -> FetchedPage:
        """Fetches the mobile H5 note page and classifies HTTP/network failures."""
        return fetch_page(
            url=url, headers=_MOBILE_HEADERS, timeout=XIAOHONGSHU_PAGE_TIMEOUT_SECONDS
        )

    @staticmethod
    def _locate_payload(
        state: dict[str, Any], note_id: str
    ) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
        """Returns `(note_dict, comment_data_dict)` scoped to `note_id` from mobile or desktop SSR."""
        target_id = note_id.lower()
        if deep_get(state, "noteData", "hasError") is True:
            return None, None

        mobile_data = deep_get(state, "noteData", "data")
        if isinstance(mobile_data, dict):
            mobile_note = mobile_data.get("noteData")
            if (
                isinstance(mobile_note, dict)
                and _is_readable_note_dict(note=mobile_note)
                and _note_matches_id(note=mobile_note, note_id=target_id)
            ):
                comment_data = mobile_data.get("commentData")
                return (mobile_note, comment_data if isinstance(comment_data, dict) else None)

        detail_map = deep_get(state, "note", "noteDetailMap")
        if isinstance(detail_map, dict):
            entry = detail_map.get(target_id)
            if not isinstance(entry, dict):
                entry = next(
                    (
                        value
                        for key, value in detail_map.items()
                        if isinstance(key, str)
                        and key.lower() == target_id
                        and isinstance(value, dict)
                    ),
                    None,
                )
            if isinstance(entry, dict):
                desktop_note = entry.get("note")
                if (
                    isinstance(desktop_note, dict)
                    and _is_readable_note_dict(note=desktop_note)
                    and _note_matches_id(note=desktop_note, note_id=target_id)
                ):
                    comment_data = entry.get("comments")
                    return (desktop_note, comment_data if isinstance(comment_data, dict) else None)

        return None, None

    @staticmethod
    def _video_posters_of(note: dict[str, Any], items: list[dict[str, Any]]) -> list[str]:
        """Returns deduplicated cover image URLs for a video note."""
        posters = list(dict.fromkeys(url for item in items if (url := _best_image_url(item=item))))
        if posters:
            return posters
        raw_cover = note.get("cover")
        if isinstance(raw_cover, dict):
            cover = _best_image_url(item=raw_cover)
            if cover:
                return [cover]
        return []

    @classmethod
    def _extract_media(
        cls, note: dict[str, Any]
    ) -> tuple[list[str], list[str], list[str], list[str]]:
        """Returns `(image_urls, video_urls, video_poster_urls, live_photo_video_urls)`."""
        video_stream_url = _best_stream_url(stream_map=deep_get(note, "video", "media", "stream"))
        if not video_stream_url:
            origin_key = str_of(
                value=deep_get(note, "video", "consumer", "originVideoKey")
            ).lstrip("/")
            if origin_key:
                video_stream_url = f"{_ORIGIN_VIDEO_CDN_BASE}/{origin_key}"
        video_urls = [video_stream_url] if video_stream_url else []

        raw_images = note.get("imageList")
        items = (
            [item for item in raw_images if isinstance(item, dict)]
            if isinstance(raw_images, list)
            else []
        )
        if str_of(value=note.get("type")) == "video" or video_urls:
            return [], video_urls, cls._video_posters_of(note=note, items=items), []

        image_urls = list(
            dict.fromkeys(url for item in items if (url := _best_image_url(item=item)))
        )
        live_photo_video_urls = list(
            dict.fromkeys(
                clip_url
                for item in items
                if item.get("livePhoto")
                and (clip_url := _best_stream_url(stream_map=item.get("stream")))
            )
        )
        return image_urls, [], [], live_photo_video_urls

    @staticmethod
    def _parse_comment(
        item: dict[str, Any], post_url: str
    ) -> tuple[str, XiaohongshuOutput | None]:
        """Parses one comment or sub-comment dict into `(comment_id, XiaohongshuOutput | None)`."""
        comment_id = str_of(value=item.get("id"))
        if not comment_id:
            return "", None

        text = str_of(value=item.get("content")).strip()
        picture_urls: list[str] = []
        pictures = item.get("pictures")
        if isinstance(pictures, list):
            for picture in pictures:
                if not isinstance(picture, dict):
                    continue
                # Signed `url` serves `image/webp` reliably; `originUrl` can return `octet-stream`/424.
                pic_url = str_of(value=picture.get("url")) or str_of(
                    value=picture.get("originUrl")
                )
                if pic_url:
                    upgraded = _upgrade_https(url=pic_url)
                    if upgraded not in picture_urls:
                        picture_urls.append(upgraded)

        if not text and not picture_urls:
            return comment_id, None

        raw_user = item.get("user")
        user: dict[str, Any] = raw_user if isinstance(raw_user, dict) else {}
        author_name = str_of(value=user.get("nickname")) or str_of(value=user.get("nickName"))
        author_icon_url = _upgrade_https(
            url=str_of(value=user.get("image")) or str_of(value=user.get("avatar"))
        )
        like_count = _parse_count(value=item.get("likeCount")) or _parse_count(
            value=item.get("likeViewCount")
        )
        output = XiaohongshuOutput(
            text=text,
            url=post_url,
            author_name=author_name,
            author_icon_url=author_icon_url,
            image_urls=picture_urls,
            like_count=like_count,
            comment_count=_parse_count(value=item.get("subCommentCount")),
            taken_at=_time_ms_of(value=item.get("time") or item.get("createTime")),
        )
        return comment_id, output

    @classmethod
    def _collect_sub_comments(
        cls,
        sub_comments: JsonValue,
        top_id: str,
        post_url: str,
        found: dict[str, XiaohongshuOutput],
        parents: dict[str, str],
    ) -> None:
        """Appends parsed sub-comments into `found` and links each to its reply parent."""
        if not isinstance(sub_comments, list):
            return
        for sub in sub_comments:
            if not isinstance(sub, dict):
                continue
            sub_id, sub_output = cls._parse_comment(item=sub, post_url=post_url)
            if sub_output is None or sub_id in found:
                continue
            target_id = str_of(value=deep_get(sub, "targetComment", "id"))
            if target_id and target_id in found:
                parents[sub_id] = target_id
            elif top_id and top_id in found:
                parents[sub_id] = top_id
            found[sub_id] = sub_output

    @classmethod
    def _comment_branches(
        cls, comment_data: dict[str, Any] | None, post_url: str
    ) -> list[list[XiaohongshuOutput]]:
        """Returns preloaded comments grouped into reply branches by `thread_branches`."""
        if comment_data is None:
            return []
        raw_comments = comment_data.get("comments")
        if not isinstance(raw_comments, list):
            raw_comments = comment_data.get("list")
        if not isinstance(raw_comments, list):
            return []

        found: dict[str, XiaohongshuOutput] = {}
        parents: dict[str, str] = {}
        for item in raw_comments:
            if not isinstance(item, dict):
                continue
            top_id, top_output = cls._parse_comment(item=item, post_url=post_url)
            if top_output is not None and top_id not in found:
                found[top_id] = top_output
            cls._collect_sub_comments(
                sub_comments=item.get("subComments"),
                top_id=top_id,
                post_url=post_url,
                found=found,
                parents=parents,
            )

        return thread_branches(comments=found, parents=parents)

    def _fetch_note_payload(
        self, parsed: XiaohongshuURL
    ) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
        """Fetches `parsed.clean_url`, validates the landing URL, and locates the note SSR dicts."""
        fetched = self._fetch_page(url=parsed.clean_url)
        logged_url = _strip_url_query(url=parsed.clean_url)
        if _check_error_landing(url=fetched.final_url):
            logfire.info(
                "A Xiaohongshu note is unavailable; treating it as unreadable",
                url=logged_url,
                final_url=_strip_url_query(url=fetched.final_url),
            )
            return None, None

        if (
            fetched.final_url
            and XiaohongshuURL(raw_url=fetched.final_url).note_id != parsed.note_id
        ):
            logfire.info(
                "A Xiaohongshu note redirected away from the requested note; treating it as unreadable",
                url=logged_url,
                final_url=_strip_url_query(url=fetched.final_url),
            )
            return None, None

        state = _extract_initial_state(html=fetched.html)
        if state is None:
            if any(marker in fetched.html for marker in _CHALLENGE_MARKERS):
                raise LinkRetryableError(
                    f"Xiaohongshu served a verification challenge for {parsed.note_id}"
                )
            logfire.info(
                "A Xiaohongshu page carried no __INITIAL_STATE__; treating it as unreadable",
                url=logged_url,
                html_length=len(fetched.html),
            )
            return None, None

        note, comment_data = self._locate_payload(state=state, note_id=parsed.note_id)
        if note is None:
            logfire.info(
                "A Xiaohongshu page carried no note payload; treating it as unreadable",
                url=logged_url,
                html_length=len(fetched.html),
            )
        return note, comment_data

    def parse_metadata(self, url: str) -> XiaohongshuConversation:
        """Returns the parsed conversation for a public Xiaohongshu / RedNote note.

        Resolves `xhslink.com` short links safely, fetches the mobile H5 page without writing to
        disk, and returns an empty `XiaohongshuConversation` for non-post URLs, off-domain
        redirects, `/404` unavailable responses, missing `xsec_token` gates, or empty payloads.

        Args:
            url (str): The Xiaohongshu, RedNote, or `xhslink.com` URL in any accepted form.

        Raises:
            LinkRetryableError: If the request hits a captcha, rate limit, security wall, 429, 5xx,
                or transient transport failure.
            LinkUnavailableError: If the server returns HTTP 404 or 410.
            RuntimeError: If the fetch fails with an unclassified HTTP error.
        """
        parsed = self._resolve_note_url(url=url)
        if parsed is None:
            return XiaohongshuConversation()

        note, comment_data = self._fetch_note_payload(parsed=parsed)
        if note is None:
            return XiaohongshuConversation()

        title = str_of(value=note.get("title")).strip()
        desc = _clean_desc(text=str_of(value=note.get("desc")))
        text = f"{title}\n\n{desc}" if title and desc else (title or desc)

        raw_user = note.get("user")
        user: dict[str, Any] = raw_user if isinstance(raw_user, dict) else {}
        author_name = str_of(value=user.get("nickName")) or str_of(value=user.get("nickname"))
        author_icon_url = _upgrade_https(
            url=str_of(value=user.get("avatar")) or str_of(value=user.get("image"))
        )

        raw_interact = note.get("interactInfo")
        interact: dict[str, Any] = raw_interact if isinstance(raw_interact, dict) else {}
        comment_count = _parse_count(value=interact.get("commentCount")) or _parse_count(
            value=deep_get(comment_data, "commentCount")
        )

        raw_tags = note.get("tagList")
        tags = list(
            dict.fromkeys(
                name
                for tag in (raw_tags if isinstance(raw_tags, list) else ())
                if isinstance(tag, dict) and (name := str_of(value=tag.get("name")).strip())
            )
        )

        image_urls, video_urls, video_poster_urls, live_photo_video_urls = self._extract_media(
            note=note
        )
        post_url = parsed.clean_url
        post = XiaohongshuOutput(
            note_id=str_of(value=note.get("noteId")).lower() or parsed.note_id,
            title=title,
            note_type=str_of(value=note.get("type")),
            text=text,
            url=post_url,
            author_name=author_name,
            author_icon_url=author_icon_url,
            image_urls=image_urls,
            video_urls=video_urls,
            video_poster_urls=video_poster_urls,
            live_photo_video_urls=live_photo_video_urls,
            like_count=_parse_count(value=interact.get("likedCount")),
            comment_count=comment_count,
            collected_count=_parse_count(value=interact.get("collectedCount")),
            share_count=_parse_count(value=interact.get("shareCount")),
            tags=tags,
            taken_at=_time_ms_of(value=note.get("time")),
        )
        if not post.is_readable:
            logfire.info(
                "A Xiaohongshu note payload carried no readable text or media; treating it as unreadable",
                url=_strip_url_query(url=post_url),
            )
            return XiaohongshuConversation()
        return XiaohongshuConversation(
            chain=[post],
            reply_branches=self._comment_branches(comment_data=comment_data, post_url=post_url),
        )


if __name__ == "__main__":
    # Kept for local manual smoke-testing; do not remove.
    from rich.console import Console

    console = Console()
    downloader = XiaohongshuDownloader()
    metadata = downloader.parse_metadata(url="http://xhslink.com/o/19JtMClTMSA")
    console.print(metadata)
