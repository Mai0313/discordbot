"""Twitter (x.com) URL parsing and reading via FxTwitter.

`x.com` serves an empty SPA shell logged out, and its embed endpoint
(`cdn.syndication.twimg.com/tweet-result`) has answered 403 to anything but X's own embed page
since 2026-12-18, so everything comes from FxTwitter's `/2/conversation/<id>`: the post, every
ancestor up to the root, the post it quotes, and the first page of replies, bodies uncut.
"""

import re
from typing import Any
from functools import cached_property
from urllib.parse import urlparse

import logfire
from pydantic import Field, BaseModel, ValidationError, computed_field
import requests

from discordbot.utils.urls import URL_START_ANCHOR, PostLink
from discordbot.typings.timeouts import TWITTER_PAGE_TIMEOUT_SECONDS
from discordbot.utils.link_errors import LinkReadError, LinkUnavailableError, link_fetch_error
from discordbot.services.platforms.base import (
    PlatformOutput,
    PlatformDownloader,
    PlatformConversation,
    thread_branches,
)
from discordbot.services.platforms.page_json import BROWSER_HEADERS, time_of

# Path-anchored to `/status/<digits>` (no post filter needed); handle is untrusted and rebuilt
# from the payload, and the ASCII query tail stops before CJK punctuation.
TWITTER_URL_RE = re.compile(
    pattern=rf"{URL_START_ANCHOR}https?://(?:www\.|mobile\.|m\.)?(?:x|twitter)\.com/"
    r"(?:i/web/status|[A-Za-z0-9_]{1,20}/status(?:es)?)/\d+"
    r"(?:/(?:photo|video)/\d+)?/?"
    r"(?:\?[A-Za-z0-9=&%_.-]*[A-Za-z0-9_-])?"
)
TWITTER_POST_LINK = PostLink(pattern=TWITTER_URL_RE)

_STATUS_PATH_RE = re.compile(pattern=r"/status(?:es)?/(?P<id>\d+)")

# Signed 64-bit snowflake max; larger ids return HTTP 400 (unclassified) instead of 404.
_MAX_STATUS_ID = 2**63 - 1

_FXTWITTER_CONVERSATION_URL = "https://api.fxtwitter.com/2/conversation/{status_id}"
_CANONICAL_TWITTER_ORIGIN = "https://x.com"

_REQUEST_HEADERS = {"User-Agent": BROWSER_HEADERS["User-Agent"], "Accept": "application/json"}

# FxTwitter mirrors its own code here, with a full page as the body.
_ANSWERED_STATUS = frozenset({401, 404})

# Twitter's per-post media limit.
_MAX_MEDIA_ITEMS = 4


class TwitterURL(BaseModel):
    """Parses and normalises a Twitter post URL."""

    raw_url: str = Field(..., description="Original Twitter URL provided by the caller")

    @computed_field
    @cached_property
    def status_id(self) -> str:
        """Returns the numeric status id from the path, or an empty string when absent."""
        match = _STATUS_PATH_RE.search(string=urlparse(self.raw_url).path)
        return match.group("id") if match else ""


def post_url(handle: str, status_id: str) -> str:
    """Returns the canonical URL for a post, built from the author the payload named.

    Args:
        handle (str): The author's screen name, without the leading `@`.
        status_id (str): The post's numeric id.
    """
    return f"{_CANONICAL_TWITTER_ORIGIN}/{handle or 'i'}/status/{status_id}"


class TwitterOutput(PlatformOutput):
    """One Twitter post or reply."""

    video_poster_urls: list[str] = Field(
        default_factory=list,
        description="Still frames for any video, in media order; what the card shows, since nothing here downloads the clip",
    )
    # Bounded to one level of nesting.
    quoted: "TwitterOutput | None" = Field(
        default=None,
        description="The post this one quotes, absent when it quotes nothing readable",
    )


class TwitterConversation(PlatformConversation[TwitterOutput]):
    """A parsed Twitter post, its ancestor chain, and the first page of replies.

    `chain` holds readable ancestors oldest-first, ending with the target. `selected_comment_id`
    is always empty.
    """

    @property
    def parent(self) -> TwitterOutput | None:
        """Returns the post the target replies to (`chain[-2]`), or `None` when it replies to nothing readable."""
        return self.chain[-2] if len(self.chain) > 1 else None


class _FxPayload(BaseModel):
    """Base model for FxTwitter payload mirrors."""


class _FxAuthor(_FxPayload):
    """The author block."""

    screen_name: str = Field(default="", description="Handle, without the leading @")
    avatar_url: str | None = Field(default=None, description="Avatar URL; nullable in the spec")


class _FxMedia(_FxPayload):
    """One attachment."""

    type: str = Field(default="", description="`photo`, `video` or `gif`")
    url: str = Field(default="", description="A still at original size, or a clip's best mp4")
    thumbnail_url: str | None = Field(
        default=None, description="A clip's poster frame; nullable in the spec"
    )


class _FxMediaBlock(_FxPayload):
    """The media block; `{}` on a post with none."""

    all: list[_FxMedia] = Field(
        default_factory=list, description="Every attachment, in post order"
    )


class _FxRawText(_FxPayload):
    """The body before FxTwitter's own rendering, which is where the display range lives."""

    display_text_range: list[int] = Field(
        default_factory=list, description="Body span in codepoints, past the leading mentions"
    )


class _FxReplyingTo(_FxPayload):
    """The post this one replies to; the whole block is null on a post that replies to nothing."""

    status: str = Field(default="", description="That post's id")


class _FxArticle(_FxPayload):
    """The X Article a post links to, which is all the body such a post has."""

    title: str = Field(default="", description="Headline")
    preview_text: str = Field(default="", description="The opening, cut with no mark")


class _FxStatus(_FxPayload):
    """One post, in `thread` or `replies`."""

    type: str = Field(
        default="", description="`status`; the spec also allows `tombstone` and `substatus`"
    )
    id: str = Field(default="", description="The post's numeric id")
    text: str = Field(
        default="", description="Body, links expanded; leading mentions kept unless it is long"
    )
    raw_text: _FxRawText | None = Field(default=None, description="Carries the display range")
    author: _FxAuthor | None = Field(default=None, description="Author")
    likes: int = Field(default=0, description="Likes")
    replies: int = Field(default=0, description="Direct replies")
    created_timestamp: int | None = Field(
        default=None, description="Publication time, Unix seconds"
    )
    media: _FxMediaBlock | None = Field(default=None, description="Attachments")
    replying_to: _FxReplyingTo | None = Field(default=None, description="The post replied to")
    article: _FxArticle | None = Field(default=None, description="The X Article it links to")
    quote: dict[str, Any] | None = Field(
        default=None, description="The post this one quotes, raw so a malformed one costs itself"
    )


class _FxThreadPage(_FxPayload):
    """FxTwitter `/2/conversation` envelope; posts stay raw for per-item validation."""

    status: dict[str, Any] | None = Field(
        default=None, description="The post asked for or its tombstone, null when it was not read"
    )
    thread: list[dict[str, Any]] | None = Field(
        default=None, description="Every ancestor plus the post itself, in no reliable order"
    )
    replies: list[dict[str, Any]] | None = Field(
        default=None, description="The first page of direct replies, most-liked first"
    )


def _fx_statuses(items: list[dict[str, Any]] | None) -> list[_FxStatus]:
    """Returns live `"status"` items that validate, dropping malformed items and tombstones."""
    statuses: list[_FxStatus] = []
    for item in items or []:
        try:
            status = _FxStatus.model_validate(item)
        except ValidationError as error:
            logfire.warn(
                "Skipping an FxTwitter post that does not validate",
                status_id=item.get("id"),
                _exc_info=error,
            )
            continue
        if status.type == "status":
            statuses.append(status)
    return statuses


def _fx_text(status: _FxStatus) -> str:
    """Returns one FxTwitter post's body past its leading reply mentions, or its article's opening."""
    # Only use range start (codepoints): the end indexes `raw_text` with unexpanded `t.co` URLs.
    start = (
        status.raw_text.display_text_range[0]
        if status.raw_text and status.raw_text.display_text_range
        else 0
    )
    text = status.text[start:].strip()
    if text or status.article is None:
        return text
    return f"{status.article.title}\n\n{status.article.preview_text.strip()}⋯"


def _fx_output(status: _FxStatus, quoted: TwitterOutput | None = None) -> TwitterOutput:
    """Turns one FxTwitter post into the shared output shape."""
    author = status.author or _FxAuthor()
    images: list[str] = []
    videos: list[str] = []
    posters: list[str] = []
    for media in (status.media.all if status.media else [])[:_MAX_MEDIA_ITEMS]:
        if not media.url:
            continue
        if media.type == "photo":
            images.append(media.url)
            continue
        videos.append(media.url)
        posters.append(media.thumbnail_url or "")
    return TwitterOutput(
        text=_fx_text(status=status),
        url=post_url(handle=author.screen_name, status_id=status.id),
        author_name=author.screen_name,
        author_icon_url=author.avatar_url or "",
        image_urls=images,
        video_urls=videos,
        video_poster_urls=posters,
        like_count=status.likes,
        comment_count=status.replies,
        taken_at=time_of(value=status.created_timestamp),
        quoted=quoted,
    )


def _fx_ancestors(thread: list[_FxStatus], target: _FxStatus) -> list[TwitterOutput]:
    """Returns the posts above `target` in `thread`, oldest first, up to the first one missing."""
    by_id = {status.id: status for status in thread}
    ancestors: list[TwitterOutput] = []
    seen = {target.id}
    current: _FxStatus | None = target
    while current is not None and current.replying_to and current.replying_to.status not in seen:
        seen.add(current.replying_to.status)
        current = by_id.get(current.replying_to.status)
        if current is not None:
            ancestors.append(_fx_output(status=current))
    return ancestors[::-1]


class TwitterDownloader(PlatformDownloader):
    """Reads a Twitter post via FxTwitter, writing nothing to disk."""

    def _fetch_conversation(self, status_id: str) -> _FxThreadPage:
        """Returns FxTwitter's `/2/conversation` page for `status_id`."""
        url = _FXTWITTER_CONVERSATION_URL.format(status_id=status_id)
        try:
            response = requests.get(
                url=url, headers=_REQUEST_HEADERS, timeout=TWITTER_PAGE_TIMEOUT_SECONDS
            )
            # The body of a 401 or 404 says whether X refused the post, so those are read below.
            if response.status_code not in _ANSWERED_STATUS:
                response.raise_for_status()
        except requests.RequestException as error:
            raise link_fetch_error(error=error, url=url) from error
        # Decode outside `RequestException`: `requests.JSONDecodeError` subclasses it.
        try:
            payload = response.json()
        except ValueError as error:
            raise RuntimeError(f"FxTwitter served a non-JSON body for post {status_id}") from error
        return _FxThreadPage.model_validate(payload)

    def parse_metadata(self, url: str) -> TwitterConversation:
        """Returns the parsed conversation for a Twitter post URL, writing nothing to disk.

        Returns an empty `TwitterConversation` for invalid ids or out-of-range snowflakes.

        Args:
            url (str): The post URL, in any of the forms `TWITTER_URL_RE` matches.

        Raises:
            LinkUnavailableError: If X refuses the post (suspended, private, deleted).
            LinkReadError: If the request fails, or FxTwitter could not read the post.
            RuntimeError: If FxTwitter serves a non-JSON body.
            ValidationError: If the page or the post asked for does not match its schema.
        """
        status_id = TwitterURL(raw_url=url).status_id
        if not status_id or int(status_id) > _MAX_STATUS_ID:
            return TwitterConversation()

        page = self._fetch_conversation(status_id=status_id)
        if page.status is None:
            # FxTwitter answers this both for a missing post and when its own read of X fails.
            raise LinkReadError(f"FxTwitter could not read post {status_id}")
        if page.status.get("type") == "tombstone":
            raise LinkUnavailableError(
                f"Twitter refused post {status_id}: {page.status.get('reason')}"
            )

        target = _FxStatus.model_validate(page.status)
        quotes = _fx_statuses(items=[target.quote]) if target.quote else []
        post = _fx_output(status=target, quoted=_fx_output(status=quotes[0]) if quotes else None)
        replies = {status.id: status for status in _fx_statuses(items=page.replies)}
        return TwitterConversation(
            chain=[*_fx_ancestors(thread=_fx_statuses(items=page.thread), target=target), post],
            reply_branches=thread_branches(
                comments={
                    reply_id: _fx_output(status=reply) for reply_id, reply in replies.items()
                },
                parents={
                    reply_id: reply.replying_to.status
                    for reply_id, reply in replies.items()
                    if reply.replying_to
                },
            ),
        )


if __name__ == "__main__":
    # Kept for local manual smoke-testing; do not remove.
    from rich.console import Console

    console = Console()
    downloader = TwitterDownloader()
    conversation = downloader.parse_metadata(
        url="https://x.com/thsottiaux/status/2090887457915232269"
    )
    console.print(conversation)
