"""Covers the Twitter reader against canned FxTwitter conversation pages.

The fixtures mirror the shape `/2/conversation` really serves: every key here was read off a live
response, and the ones that carry a trap have a test of their own. Nothing in this file reaches the
network: `requests.get` is replaced under the reader, so the request, the decoding and the error
classification are exercised rather than stubbed past.
"""

from typing import Any
from datetime import UTC, datetime

import pytest
from pydantic import ValidationError

from discordbot.typings.timeouts import TWITTER_PAGE_TIMEOUT_SECONDS
from discordbot.utils.link_errors import LinkReadError, LinkRetryableError, LinkUnavailableError
from discordbot.services.platforms import twitter as twitter_module
from discordbot.services.platforms.twitter import (
    TWITTER_URL_RE,
    TwitterURL,
    TwitterDownloader,
    TwitterConversation,
)

from tests.helpers.http import install_get, make_response

_STATUS_ID = "1628549742539194368"
_URL = f"https://x.com/Dbacks/status/{_STATUS_ID}"


def _status(
    status_id: str = _STATUS_ID,
    text: str = "Play good.",
    screen_name: str = "Dbacks",
    replying_to: str | None = None,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """One live post, under the payload's own key names, which `extra` also takes."""
    payload: dict[str, Any] = {
        "type": "status",
        "id": status_id,
        "text": text,
        "raw_text": {"text": text, "display_text_range": [0, len(text)]},
        "author": {"screen_name": screen_name, "avatar_url": "https://pbs.twimg.com/a.jpg"},
        "likes": 125,
        "replies": 2,
        "created_timestamp": 1677111490,
        "media": {},
        "replying_to": {"screen_name": "x", "status": replying_to} if replying_to else None,
    }
    payload.update(extra or {})
    return payload


def _page(
    status: dict[str, Any] | None = None,
    above: list[dict[str, Any]] | None = None,
    replies: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """A `/2/conversation` page; `thread` repeats the post among the ones above it."""
    post = status if status is not None else _status()
    return {"code": 200, "status": post, "thread": [*(above or []), post], "replies": replies}


def _parse(
    monkeypatch: pytest.MonkeyPatch, page: dict[str, Any], url: str = _URL
) -> TwitterConversation:
    """Parses one served page into a conversation."""
    install_get(
        monkeypatch=monkeypatch,
        target=twitter_module.requests,
        response=make_response(json_body=page),
    )
    return TwitterDownloader().parse_metadata(url=url)


@pytest.mark.parametrize(
    "url",
    [
        f"https://x.com/Dbacks/status/{_STATUS_ID}",
        f"https://twitter.com/Dbacks/status/{_STATUS_ID}",
        f"https://mobile.twitter.com/Dbacks/statuses/{_STATUS_ID}",
        f"https://m.x.com/Dbacks/status/{_STATUS_ID}",
        f"https://www.x.com/Dbacks/status/{_STATUS_ID}",
        f"https://x.com/Dbacks/status/{_STATUS_ID}?s=46&t=f4h6W3bSqlanXhWACchAYQ",
        f"https://x.com/Dbacks/status/{_STATUS_ID}/photo/1",
        f"https://x.com/Dbacks/status/{_STATUS_ID}/video/1",
        f"https://x.com/i/web/status/{_STATUS_ID}",
        f"https://x.com/Dbacks/status/{_STATUS_ID}/",
        # x.com serves the same post under any handle. Measured: a handle that does not exist
        # answers 307 to the real author's, so the parse must not reject it.
        f"https://x.com/nobody_at_all_here/status/{_STATUS_ID}",
    ],
)
def test_every_form_of_a_post_url_names_the_same_post(url: str) -> None:
    """One post is spelled many ways, and only the id in the middle of it means anything."""
    assert TWITTER_URL_RE.search(string=url)
    assert TwitterURL(raw_url=url).status_id == _STATUS_ID


@pytest.mark.parametrize(
    "url",
    [
        "https://x.com/Dbacks",
        "https://x.com/",
        "https://x.com/i/lists/12345",
        "https://x.com/home",
        "https://x.com.attacker.com/a/status/123",
        "https://notx.com/a/status/123",
        "https://example.com/x.com/a/status/123",
    ],
)
def test_a_url_that_names_no_post_is_refused(url: str) -> None:
    """The pattern is path-anchored, so `TWITTER_POST_LINK` needs no accept filter on top of it.

    The last two are the host-confusion pair every pattern in this package is anchored against:
    a lookalike domain and the real one buried in another site's path.
    """
    assert not TWITTER_URL_RE.search(string=url)


def test_a_text_post_carries_its_author_counters_and_time(monkeypatch: pytest.MonkeyPatch) -> None:
    """The floor: everything a card shows for a post with no media."""
    target = _parse(monkeypatch, page=_page()).target

    assert target is not None
    assert target.text == "Play good."
    assert target.author_name == "Dbacks"
    assert target.author_icon_url == "https://pbs.twimg.com/a.jpg"
    assert target.like_count == 125
    assert target.comment_count == 2
    assert target.taken_at == datetime(2023, 2, 23, 0, 18, 10, tzinfo=UTC)
    assert target.url == _URL
    assert target.quoted is None
    assert target.is_readable


def test_the_post_url_names_the_real_author_not_the_pasted_handle(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Republishing the pasted handle would carry a stranger's name into the channel."""
    target = _parse(
        monkeypatch,
        page=_page(status=_status(screen_name="RealAuthor")),
        url=f"https://x.com/someone_else/status/{_STATUS_ID}",
    ).target

    assert target is not None
    assert target.url == f"https://x.com/RealAuthor/status/{_STATUS_ID}"


def test_mixed_media_is_split_by_kind_with_posters_aligned_to_their_clips(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A GIF is an mp4 here, and a clip without a poster keeps its place with `""`."""
    media = {
        "all": [
            {"type": "photo", "url": "https://pbs.twimg.com/media/A.jpg?name=orig"},
            {"type": "video", "url": "https://video.twimg.com/v.mp4", "thumbnail_url": None},
            {
                "type": "gif",
                "url": "https://video.twimg.com/g.mp4",
                "thumbnail_url": "https://pbs.twimg.com/g.jpg",
            },
        ]
    }
    target = _parse(monkeypatch, page=_page(status=_status(extra={"media": media}))).target

    assert target is not None
    assert target.image_urls == ["https://pbs.twimg.com/media/A.jpg?name=orig"]
    assert target.video_urls == ["https://video.twimg.com/v.mp4", "https://video.twimg.com/g.mp4"]
    assert target.video_poster_urls == ["", "https://pbs.twimg.com/g.jpg"]


def test_leading_mentions_are_cut_by_codepoint(monkeypatch: pytest.MonkeyPatch) -> None:
    """The range counts codepoints: `😬` is `[25, 26]`, where UTF-16 would say `[25, 27]`."""
    text = "@HuaweiMate6 @cz_binance 😬"
    status = _status(text=text, extra={"raw_text": {"text": text, "display_text_range": [25, 26]}})

    target = _parse(monkeypatch, page=_page(status=status)).target

    assert target is not None
    assert target.text == "😬"


def test_the_thread_is_walked_by_reply_ids_not_page_order(monkeypatch: pytest.MonkeyPatch) -> None:
    """One real thread was served as parent, root, post; the chain must read root first."""
    above = [
        _status(status_id="2", text="parent", replying_to="1"),
        _status(status_id="1", text="root"),
        _status(status_id="9", text="a stranger's post in no chain"),
    ]

    parsed = _parse(monkeypatch, page=_page(status=_status(replying_to="2"), above=above))

    assert [post.text for post in parsed.chain] == ["root", "parent", "Play good."]
    assert parsed.parent is not None
    assert parsed.parent.text == "parent"


def test_the_walk_stops_at_a_post_the_thread_does_not_serve_as_live(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A deleted ancestor is a tombstone in the spec; it ends the chain rather than blanking a card."""
    above = [
        _status(status_id="3", text="grandparent"),
        {"type": "tombstone", "id": "2", "reason": "deleted"},
    ]

    parsed = _parse(monkeypatch, page=_page(status=_status(replying_to="2"), above=above))

    assert [post.text for post in parsed.chain] == ["Play good."]


def test_replies_sit_behind_the_reply_they_answer(monkeypatch: pytest.MonkeyPatch) -> None:
    """`replies` mixes in replies to replies, each right after the one it answers."""
    replies = [
        _status(status_id="11", text="first", replying_to=_STATUS_ID),
        _status(status_id="12", text="answer to first", replying_to="11"),
        _status(status_id="13", text="second", replying_to=_STATUS_ID),
    ]

    parsed = _parse(monkeypatch, page=_page(replies=replies))

    assert [[reply.text for reply in branch] for branch in parsed.reply_branches] == [
        ["first", "answer to first"],
        ["second"],
    ]


def test_a_malformed_reply_costs_only_itself(monkeypatch: pytest.MonkeyPatch) -> None:
    """The payload is not ours: one bad item must not take the thread and every reply with it."""
    replies = [
        _status(status_id="11", text="fine", replying_to=_STATUS_ID),
        _status(status_id="12", replying_to=_STATUS_ID, extra={"likes": "lots"}),
        _status(
            status_id="13",
            text="no avatar",
            replying_to=_STATUS_ID,
            extra={"author": {"avatar_url": None}},
        ),
    ]

    parsed = _parse(monkeypatch, page=_page(replies=replies))

    assert [branch[0].text for branch in parsed.reply_branches] == ["fine", "no avatar"]


@pytest.mark.parametrize(
    ("quote", "expected"),
    [
        (
            _status(status_id="77", text="quoted", extra={"quote": _status(status_id="78")}),
            "quoted",
        ),
        ({"type": "tombstone", "id": "77"}, None),
        (_status(status_id="77", extra={"likes": "lots"}), None),
    ],
    ids=["live", "tombstone", "malformed"],
)
def test_a_quoted_post_is_carried_one_level_and_costs_only_itself(
    monkeypatch: pytest.MonkeyPatch, quote: dict[str, Any], expected: str | None
) -> None:
    """A quote that cannot be read never takes the post carrying it or the thread above."""
    status = _status(replying_to="1", extra={"quote": quote})
    parsed = _parse(
        monkeypatch, page=_page(status=status, above=[_status(status_id="1", text="above")])
    )
    target = parsed.target

    assert [post.text for post in parsed.chain] == ["above", "Play good."]
    assert target is not None
    assert (target.quoted.text if target.quoted else None) == expected
    assert target.quoted is None or target.quoted.quoted is None


def test_a_post_with_no_author_block_still_parses(monkeypatch: pytest.MonkeyPatch) -> None:
    """The payload is not ours, and a missing author must cost the byline rather than the post."""
    status = _status()
    del status["author"]

    target = _parse(monkeypatch, page=_page(status=status)).target

    assert target is not None
    assert target.author_name == ""
    assert target.is_readable


def test_an_article_post_reads_as_its_title_and_opening(monkeypatch: pytest.MonkeyPatch) -> None:
    """Such a post carries no text or media of its own, which would read as a deleted post."""
    article = {"title": "A headline", "preview_text": "The opening, cut", "content": {}}

    target = _parse(
        monkeypatch, page=_page(status=_status(text="", extra={"article": article}))
    ).target

    assert target is not None
    assert target.text == "A headline\n\nThe opening, cut⋯"
    assert target.is_readable


@pytest.mark.parametrize(
    ("status", "is_gone"),
    [({"type": "tombstone", "id": _STATUS_ID, "reason": "suspended"}, True), (None, False)],
    ids=["refused by X", "not read"],
)
def test_only_a_refusal_from_x_reports_the_post_as_gone(
    monkeypatch: pytest.MonkeyPatch, status: dict[str, Any] | None, is_gone: bool
) -> None:
    """Both answer 404, but a null post is also what FxTwitter serves when its own read fails.

    One live post was answered that way and read fine later, so calling it deleted would be false.
    """
    install_get(
        monkeypatch=monkeypatch,
        target=twitter_module.requests,
        response=make_response(status_code=404, json_body={"code": 404, "status": status}),
    )

    with pytest.raises(LinkReadError) as excinfo:
        TwitterDownloader().parse_metadata(url=_URL)

    assert isinstance(excinfo.value, LinkUnavailableError) is is_gone


def test_a_post_that_does_not_validate_is_not_reported_as_gone(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A changed schema must raise: an empty conversation tells people a live post was deleted."""
    with pytest.raises(ValidationError):
        _parse(monkeypatch, page=_page(status=_status(extra={"likes": "lots"})))


@pytest.mark.parametrize(
    "url",
    ["https://x.com/Dbacks", "https://x.com/Dbacks/status/9999999999999999999999"],
    ids=["no post", "past the snowflake range"],
)
def test_a_url_that_cannot_name_a_post_costs_no_request(
    monkeypatch: pytest.MonkeyPatch, url: str
) -> None:
    """An out-of-range id would answer 400, which classifies as the bot breaking."""
    calls = install_get(
        monkeypatch=monkeypatch,
        target=twitter_module.requests,
        response=make_response(json_body=_page()),
    )

    assert TwitterDownloader().parse_metadata(url=url).target is None
    assert calls == []


def test_the_one_request_names_the_post_and_nothing_else(monkeypatch: pytest.MonkeyPatch) -> None:
    """The pasted link's tracking query stays out of a request to a third party."""
    calls = install_get(
        monkeypatch=monkeypatch,
        target=twitter_module.requests,
        response=make_response(json_body=_page()),
    )

    TwitterDownloader().parse_metadata(url=f"{_URL}?s=46&t=f4h6W3bSqlanXhWACchAYQ")

    [call] = calls
    assert call["url"] == f"https://api.fxtwitter.com/2/conversation/{_STATUS_ID}"
    assert "params" not in call
    assert call["headers"]["User-Agent"]
    assert call["timeout"] == TWITTER_PAGE_TIMEOUT_SECONDS


@pytest.mark.parametrize("status_code", [429, 503])
def test_a_throttled_request_is_retryable_rather_than_a_dead_link(
    monkeypatch: pytest.MonkeyPatch, status_code: int
) -> None:
    """The expansion's mark is read off this class, so a bare RuntimeError would paint ❌.

    Telling a reader a working link is dead is the worst outcome the feature has, and a 429 is
    exactly when it would: the post is fine and the same link works in a minute.
    """
    install_get(
        monkeypatch=monkeypatch,
        target=twitter_module.requests,
        response=make_response(status_code=status_code),
    )

    with pytest.raises(LinkRetryableError):
        TwitterDownloader().parse_metadata(url=_URL)


def test_a_body_that_is_not_json_is_not_reported_as_a_failed_fetch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`requests.JSONDecodeError` is a `RequestException`, so the decode sits outside that clause.

    Inside it, an interstitial served behind a 200 would be classified as a failed FETCH of a
    request that landed fine, and the operator would go looking at the network.
    """
    install_get(
        monkeypatch=monkeypatch,
        target=twitter_module.requests,
        response=make_response(text="<html>"),
    )

    with pytest.raises(RuntimeError) as excinfo:
        TwitterDownloader().parse_metadata(url=_URL)

    assert not isinstance(excinfo.value, LinkReadError)
    assert "non-JSON" in str(excinfo.value)
