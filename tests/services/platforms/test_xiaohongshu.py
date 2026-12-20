"""Tests for Xiaohongshu / RedNote URL parsing, short-link resolution, and note extraction.

All tests stay offline by monkeypatching `XiaohongshuDownloader._fetch_page`,
`XiaohongshuDownloader._redirect_target`, or `requests.get` / `requests.Session.get`.
"""

import json
from typing import Any
from datetime import UTC, datetime

import pytest
import logfire
import requests

from discordbot.utils.link_errors import LinkRetryableError, LinkUnavailableError
from discordbot.services.platforms.page_json import JsonValue, FetchedPage
from discordbot.services.platforms.xiaohongshu import (
    XIAOHONGSHU_URL_RE,
    XIAOHONGSHU_POST_LINK,
    XiaohongshuURL,
    XiaohongshuDownloader,
    _clean_desc,
    _time_ms_of,
    _parse_count,
    is_xiaohongshu_url,
    _sanitize_js_object,
    is_xiaohongshu_post_url,
)

from tests.helpers.link_sources import serve_page

_NOTE_ID = "6b06d1f0000000001803ba6f"
_USER_ID = "60f18d1c000000002002fc21"
_XSEC_VALUE = "test_xsec_value_12345="
_CLEAN_URL = f"https://www.rednote.com/discovery/item/{_NOTE_ID}?xsec_token={_XSEC_VALUE}"
_SHORT_URL = "http://xhslink.com/o/19JtMClTMSA"


def _mobile_html(state: dict[str, Any], raw_override: str = "") -> str:
    """Wraps a serialized `__INITIAL_STATE__` object inside an HTML script block."""
    body = raw_override or json.dumps(obj=state, ensure_ascii=False)
    return (
        f"<html><head></head><body><script>window.__INITIAL_STATE__={body}</script></body></html>"
    )


def _mobile_state(
    note: dict[str, Any] | None = None,
    comments: list[dict[str, Any]] | None = None,
    comment_count: str | int = "188",
) -> dict[str, Any]:
    """Builds a mobile H5 `__INITIAL_STATE__` matching Xiaohongshu's SSR payload."""
    default_note: dict[str, Any] = {
        "noteId": _NOTE_ID,
        "type": "normal",
        "title": "Sample Headline",
        "desc": "Line one\n#老虎[话题]##可爱[话题]#",
        "time": 1795609072000,
        "user": {
            "userId": _USER_ID,
            "nickName": "舔舔舔",
            "avatar": "http://sns-avatar-qc.rednotecdn.com/avatar/a.jpg",
        },
        "interactInfo": {
            "likedCount": "8761",
            "collectedCount": "756",
            "commentCount": "188",
            "shareCount": "2262",
        },
        "tagList": [
            {"id": "1", "name": "老虎", "type": "topic"},
            {"id": "2", "name": "可爱", "type": "topic"},
            {"id": "3", "name": "老虎", "type": "topic"},
        ],
        "imageList": [
            {
                "url": "http://sns-web-i10.rednotecdn.com/img0!rnh5jpg",
                "livePhoto": False,
                "infoList": [
                    {"imageScene": "H5_PRV", "url": "http://sns-web-i10.rednotecdn.com/img0_prv"},
                    {"imageScene": "H5_DTL", "url": "http://sns-web-i10.rednotecdn.com/img0_dtl"},
                ],
            }
        ],
    }
    return {
        "noteData": {
            "hasError": False,
            "data": {
                "noteData": default_note if note is None else note,
                "commentData": {
                    "commentCount": comment_count,
                    "comments": [] if comments is None else comments,
                },
            },
        }
    }


def _http_error(status_code: int, url: str = _CLEAN_URL) -> requests.HTTPError:
    """Builds a `requests.HTTPError` carrying a real `requests.Response`."""
    response = requests.Response()
    response.status_code = status_code
    response.url = url
    return requests.HTTPError(f"{status_code} Error for url: {url}", response=response)


# --------------------------------------------------------------------------------------
# URL matching & normalization
# --------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "url",
    [
        f"https://www.xiaohongshu.com/discovery/item/{_NOTE_ID}",
        f"https://xiaohongshu.com/explore/{_NOTE_ID}",
        f"https://m.xiaohongshu.com/discovery/item/{_NOTE_ID}",
        f"https://www.rednote.com/discovery/item/{_NOTE_ID}?xsec_token={_XSEC_VALUE}",
        f"https://rednote.com/explore/{_NOTE_ID}",
        _SHORT_URL,
        "https://xhslink.com/o/19JtMClTMSA",
        "xhslink.com/o/19JtMClTMSA",
        f"www.rednote.com/discovery/item/{_NOTE_ID}",
        f"HTTPS://WWW.REDNOTE.COM/discovery/item/{_NOTE_ID}",
    ],
)
def test_is_xiaohongshu_url_accepts_known_domains(url: str) -> None:
    """Known Xiaohongshu, RedNote, and xhslink domains match with or without scheme."""
    assert is_xiaohongshu_url(url=url)


@pytest.mark.parametrize(
    "url",
    [
        "https://notxiaohongshu.com/explore/123",
        "https://rednote.com.evil.example/discovery/item/6b06d1f0000000001803ba6f",
        "https://fakexhslink.com/o/19JtMClTMSA",
        "https://example.com/xiaohongshu.com",
        "https://[unbalanced/path",
        "",
    ],
)
def test_is_xiaohongshu_url_rejects_lookalikes_and_malformed(url: str) -> None:
    """Whole-label host matching excludes spoofed domains and invalid URLs without raising."""
    assert not is_xiaohongshu_url(url=url)


@pytest.mark.parametrize(
    "url",
    [
        f"https://www.rednote.com/discovery/item/{_NOTE_ID}?xsec_token={_XSEC_VALUE}",
        f"https://www.xiaohongshu.com/explore/{_NOTE_ID}",
        f"https://www.xiaohongshu.com/user/profile/{_USER_ID}/{_NOTE_ID}?xsec_token={_XSEC_VALUE}",
        _SHORT_URL,
        "https://xhslink.com/a/abc123XYZ",
        "https://xhslink.com/19JtMClTMSA",
        "xhslink.com/o/19JtMClTMSA",
    ],
)
def test_is_xiaohongshu_post_url_accepts_note_and_short_links(url: str) -> None:
    """Discovery, explore, profile-opened notes, and short links pass the post filter."""
    assert is_xiaohongshu_post_url(url=url)


@pytest.mark.parametrize(
    "url",
    [
        "https://www.xiaohongshu.com/",
        "https://www.rednote.com/explore",
        "https://www.rednote.com/explore?channel_id=homefeed_recommend",
        f"https://www.rednote.com/user/profile/{_USER_ID}",
        f"https://www.rednote.com/user/profile/{_USER_ID}/followers",
        "https://www.xiaohongshu.com/search_result?keyword=cats",
        "https://www.xiaohongshu.com/notification",
        "https://www.rednote.com/discovery/item/tooshort",
        "https://xhslink.com/",
        "https://xhslink.com/a/b/c",
        f"https://evil.example/discovery/item/{_NOTE_ID}",
    ],
)
def test_is_xiaohongshu_post_url_rejects_non_post_pages(url: str) -> None:
    """Profiles, explore home, search, malformed ids, and off-domain URLs are rejected."""
    assert not is_xiaohongshu_post_url(url=url)


def test_url_regex_preserves_trailing_token_padding_and_stops_at_punctuation() -> None:
    """Base64 `=` padding on `xsec_token` survives extraction while trailing punctuation drops."""
    padded = f"https://www.rednote.com/discovery/item/{_NOTE_ID}?xsec_token=abc123=="
    assert XIAOHONGSHU_URL_RE.search(string=f"看這篇{padded}，超可愛！") is not None  # noqa: RUF001 -- CJK punctuation is the test case
    assert XIAOHONGSHU_POST_LINK.first_in(texts=(f"看這篇{padded}，超可愛！",)) == padded  # noqa: RUF001 -- CJK punctuation is the test case
    assert XIAOHONGSHU_POST_LINK.first_in(texts=(f"({padded}).",)) == padded


def test_post_link_extracts_mobile_share_blob_and_skips_profiles() -> None:
    """`XIAOHONGSHU_POST_LINK` extracts a real note or short link past profile lookalikes."""
    share_blob = (
        f"57 舔舔舔发布了一篇小红书笔记，快来看吧！ 😆 {_SHORT_URL} "  # noqa: RUF001 -- real CJK share text
        "复制本条信息，打开【小红书】App查看精彩内容！"  # noqa: RUF001 -- real CJK share text
    )
    assert XIAOHONGSHU_POST_LINK.first_in(texts=(share_blob,)) == _SHORT_URL

    mixed = f"作者主頁 https://www.rednote.com/user/profile/{_USER_ID} 筆記 {_CLEAN_URL} 讚"
    assert XIAOHONGSHU_POST_LINK.first_in(texts=(mixed,)) == _CLEAN_URL


def test_xiaohongshu_url_sanitizes_sharer_params_and_normalizes_paths() -> None:
    """`clean_url` canonicalizes host/path, keeps `xsec_token`, and strips sharer tracking."""
    mobile_redirect = (
        f"https://www.xiaohongshu.com/user/profile/{_USER_ID}/{_NOTE_ID}"
        f"?app_platform=ios&xsec_source=app_share&xsec_token={_XSEC_VALUE}"
        "&author_share=1&xhsshare=CopyLink&shareRedId=SECRET_SHARER"
        "&apptime=1797749175&share_id=SECRET_SHARE_ID"
    )
    parsed = XiaohongshuURL(raw_url=mobile_redirect)

    assert parsed.note_id == _NOTE_ID
    assert parsed.xsec_token == _XSEC_VALUE
    assert not parsed.is_short_link
    assert parsed.clean_url == _CLEAN_URL
    assert "shareRedId" not in parsed.clean_url
    assert "share_id" not in parsed.clean_url
    assert "apptime" not in parsed.clean_url
    assert "xsec_source" not in parsed.clean_url

    upper = XiaohongshuURL(
        raw_url=f"https://www.xiaohongshu.com/discovery/item/{_NOTE_ID.upper()}?xsec_token={_XSEC_VALUE}"
    )
    assert upper.note_id == _NOTE_ID
    assert upper.clean_url == _CLEAN_URL

    no_token = XiaohongshuURL(raw_url=f"https://www.xiaohongshu.com/explore/{_NOTE_ID}/?foo=bar")
    assert no_token.clean_url == f"https://www.rednote.com/discovery/item/{_NOTE_ID}"

    short = XiaohongshuURL(raw_url=_SHORT_URL)
    assert short.is_short_link
    assert short.note_id == ""
    assert short.clean_url == _SHORT_URL

    malformed = XiaohongshuURL(raw_url="https://[broken")
    assert malformed.note_id == ""
    assert not malformed.is_short_link


# --------------------------------------------------------------------------------------
# Helpers: JS sanitization, topic cleanup, count & timestamp parsing
# --------------------------------------------------------------------------------------


def test_sanitize_js_object_converts_js_literals_without_touching_strings() -> None:
    """Bare JS tokens become JSON while matching text inside quoted strings stays intact."""
    raw = (
        '{"undef":undefined,"nan":NaN,"inf":Infinity,"ninf":-Infinity,'
        '"emptySet":new Set(),"set":new Set(["keep)paren",undefined]),'
        '"map":new Map([["k",NaN]]),'
        '"text":"keep \\"undefined\\" NaN Infinity new Set([]) untouched"}'
    )
    parsed = json.loads(s=_sanitize_js_object(raw=raw))

    assert parsed == {
        "undef": None,
        "nan": None,
        "inf": None,
        "ninf": None,
        "emptySet": [],
        "set": ["keep)paren", None],
        "map": [["k", None]],
        "text": 'keep "undefined" NaN Infinity new Set([]) untouched',
    }


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("#老虎[话题]#", "#老虎"),
        ("#乐山[话题]##乐山旅游攻略[话题]#", "#乐山 #乐山旅游攻略"),
        ("#芸游四海[话题]# #爱在落日黄昏时[话题]#", "#芸游四海 #爱在落日黄昏时"),
        ("普通文字[微笑R] #猫[话题]#", "普通文字[微笑R] #猫"),
        ("#探店[话题]#这家真的绝了", "#探店 这家真的绝了"),
        ("#ootd[话题]#today", "#ootd today"),
        ("#猫[话题]#，可爱", "#猫，可爱"),
        ("#猫[话题]#. Great!", "#猫. Great!"),
        ("#猫[话题]#\n下一行", "#猫\n下一行"),
    ],
)
def test_clean_desc_strips_topic_suffix_and_separates_adjacent_tags(
    raw: str, expected: str
) -> None:
    """`[话题]#` markers are removed while adjacent hashtags and words stay space-separated."""
    assert _clean_desc(text=raw) == expected


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        (42, 42),
        (-5, 0),
        (True, 0),
        (None, 0),
        ("", 0),
        ("抢沙发", 0),
        ("8757", 8757),
        ("1,234", 1234),
        ("100+", 100),
        ("1.2万", 12_000),
        ("2.5萬", 25_000),
        ("10万+", 100_000),
        ("1.5k", 1_500),
        ("2.3M", 2_300_000),
        ("1.5亿", 150_000_000),
    ],
)
def test_parse_count_handles_localized_and_abbreviated_values(
    value: JsonValue, expected: int
) -> None:
    """Integer, formatted, and localized Xiaohongshu counters parse cleanly."""
    assert _parse_count(value=value) == expected


def test_time_ms_of_converts_milliseconds_and_seconds() -> None:
    """Epoch milliseconds divide by 1000 while epoch seconds pass through directly."""
    assert _time_ms_of(value=1795609072000) == datetime(2026, 11, 25, 12, 17, 52, tzinfo=UTC)
    assert _time_ms_of(value=1700000000) == datetime(2023, 11, 14, 22, 13, 20, tzinfo=UTC)
    assert _time_ms_of(value=0) is None
    assert _time_ms_of(value=-10) is None
    assert _time_ms_of(value=True) is None


# --------------------------------------------------------------------------------------
# Short-link resolution
# --------------------------------------------------------------------------------------


def test_short_link_resolves_and_strips_sharer_params_before_page_fetch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`xhslink.com` redirects stop at the note id and never forward `shareRedId` to the fetch."""
    redirect_target = (
        f"https://www.xiaohongshu.com/discovery/item/{_NOTE_ID}"
        f"?xsec_token={_XSEC_VALUE}&shareRedId=SECRET&share_id=TRACK123"
    )
    fetched_urls: list[str] = []

    monkeypatch.setattr(
        XiaohongshuDownloader,
        "_redirect_target",
        lambda _self, url: redirect_target if url == _SHORT_URL else "",
    )

    def fake_fetch(_self: XiaohongshuDownloader, url: str) -> FetchedPage:
        fetched_urls.append(url)
        return FetchedPage(html=_mobile_html(state=_mobile_state()), final_url=url)

    monkeypatch.setattr(XiaohongshuDownloader, "_fetch_page", fake_fetch)

    conversation = XiaohongshuDownloader().parse_metadata(url=_SHORT_URL)

    assert fetched_urls == [_CLEAN_URL]
    assert conversation.is_readable
    assert conversation.target is not None
    assert conversation.target.note_id == _NOTE_ID
    assert conversation.target.url == _CLEAN_URL


def test_short_link_rejects_off_domain_redirect(monkeypatch: pytest.MonkeyPatch) -> None:
    """An off-domain short-link redirect stops immediately without probing or fetching the target."""
    probed: list[str] = []

    def fake_redirect(_self: XiaohongshuDownloader, url: str) -> str:
        probed.append(url)
        return f"https://evil.example/discovery/item/{_NOTE_ID}"

    monkeypatch.setattr(XiaohongshuDownloader, "_redirect_target", fake_redirect)
    monkeypatch.setattr(
        XiaohongshuDownloader,
        "_fetch_page",
        lambda _self, url: pytest.fail(f"Must not fetch off-domain redirect: {url}"),
    )

    conversation = XiaohongshuDownloader().parse_metadata(url=_SHORT_URL)

    assert not conversation.is_readable
    assert conversation.target is None
    assert probed == [_SHORT_URL]


def test_short_link_to_non_note_xhs_page_stops_without_second_fetch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Profile or homepage short-link targets stop immediately without fetching `xiaohongshu.com`."""
    for target, expected_logged in (
        (
            f"https://www.xiaohongshu.com/user/profile/{_USER_ID}"
            f"?xsec_token={_XSEC_VALUE}&appuid=SECRET_UID&shareRedId=SECRET_SHARER&share_id=SECRET_ID",
            f"https://www.xiaohongshu.com/user/profile/{_USER_ID}",
        ),
        ("https://www.xiaohongshu.com?shareRedId=SECRET_SHARER", "https://www.xiaohongshu.com"),
    ):
        probed: list[str] = []
        logged: list[dict[str, object]] = []

        def fake_redirect(
            _self: XiaohongshuDownloader, url: str, dest: str = target, seen: list[str] = probed
        ) -> str:
            seen.append(url)
            return dest

        monkeypatch.setattr(XiaohongshuDownloader, "_redirect_target", fake_redirect)
        monkeypatch.setattr(
            XiaohongshuDownloader,
            "_fetch_page",
            lambda _self, url: pytest.fail(f"Must not fetch non-note redirect: {url}"),
        )
        monkeypatch.setattr(
            logfire, "info", lambda _msg, *_args, records=logged, **kwargs: records.append(kwargs)
        )

        conversation = XiaohongshuDownloader().parse_metadata(url=_SHORT_URL)

        assert not conversation.is_readable
        assert conversation.target is None
        assert probed == [_SHORT_URL]
        assert logged
        assert logged[-1]["redirect_target"] == expected_logged
        assert "SECRET_SHARER" not in str(logged[-1])
        assert "SECRET_UID" not in str(logged[-1])
        assert "SECRET_ID" not in str(logged[-1])


def test_short_link_to_404_returns_empty_conversation(monkeypatch: pytest.MonkeyPatch) -> None:
    """Expired short links landing on `/404/sec_*` degrade to an empty conversation."""
    probed: list[str] = []

    def fake_redirect(_self: XiaohongshuDownloader, url: str) -> str:
        probed.append(url)
        return "https://www.rednote.com/404/sec_abc?source=xhs_sec_server"

    monkeypatch.setattr(XiaohongshuDownloader, "_redirect_target", fake_redirect)
    conversation = XiaohongshuDownloader().parse_metadata(url=_SHORT_URL)

    assert not conversation.is_readable
    assert conversation.target is None
    assert probed == [_SHORT_URL]


def test_short_link_redirect_loop_returns_empty_conversation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A redirect loop that never yields a note id makes at most `_MAX_REDIRECTS` (5) hops."""
    hops = 0

    def fake_redirect(_self: XiaohongshuDownloader, url: str) -> str:
        nonlocal hops
        hops += 1
        return f"https://xhslink.com/o/hop{hops}"

    monkeypatch.setattr(XiaohongshuDownloader, "_redirect_target", fake_redirect)

    conversation = XiaohongshuDownloader().parse_metadata(url=_SHORT_URL)

    assert not conversation.is_readable
    assert hops == 5


def test_short_link_to_captcha_raises_retryable_error(monkeypatch: pytest.MonkeyPatch) -> None:
    """A short link redirecting into `/website-login/captcha` raises `LinkRetryableError`."""
    monkeypatch.setattr(
        XiaohongshuDownloader,
        "_redirect_target",
        lambda _self, url: "https://www.rednote.com/website-login/captcha?verifyUuid=abc",
    )

    with pytest.raises(LinkRetryableError):
        XiaohongshuDownloader().parse_metadata(url=_SHORT_URL)


@pytest.mark.parametrize(
    ("status_code", "expected"),
    [
        (404, LinkUnavailableError),
        (429, LinkRetryableError),
        (503, LinkRetryableError),
        (403, RuntimeError),
    ],
)
def test_redirect_target_classifies_http_errors(
    monkeypatch: pytest.MonkeyPatch, status_code: int, expected: type[Exception]
) -> None:
    """HTTP failures during short-link resolution map onto `utils/link_errors.py`."""

    class _FakeResponse:
        def __init__(self) -> None:
            self.headers: dict[str, str] = {}

        def close(self) -> None:
            pass

        def raise_for_status(self) -> None:
            raise _http_error(status_code=status_code, url=_SHORT_URL)

    monkeypatch.setattr(requests.Session, "get", lambda _self, *_args, **_kwargs: _FakeResponse())

    with pytest.raises(expected):
        XiaohongshuDownloader().parse_metadata(url=_SHORT_URL)


def test_redirect_target_resolves_location_header_without_auto_redirects(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`_redirect_target` disables auto-redirects, resolves relative targets, and handles empty ones."""
    seen_kwargs: list[dict[str, object]] = []
    locations = iter(["/o/step2", ""])

    class _FakeResponse:
        def __init__(self, location: str) -> None:
            self.headers = {"Location": location} if location else {}

        def close(self) -> None:
            pass

        def raise_for_status(self) -> None:
            pass

    def fake_get(_self: object, *_args: object, **kwargs: object) -> _FakeResponse:
        seen_kwargs.append(kwargs)
        return _FakeResponse(location=next(locations))

    monkeypatch.setattr(requests.Session, "get", fake_get)

    downloader = XiaohongshuDownloader()
    assert downloader._redirect_target(url=_SHORT_URL) == "http://xhslink.com/o/step2"
    assert downloader._redirect_target(url=_SHORT_URL) == ""
    assert all(call["allow_redirects"] is False for call in seen_kwargs)
    assert all(call["stream"] is True for call in seen_kwargs)


# --------------------------------------------------------------------------------------
# Full extraction: photo, Live Photo, video, desktop fallback, and threaded comments
# --------------------------------------------------------------------------------------


def test_parse_mobile_photo_note_with_threaded_comments(monkeypatch: pytest.MonkeyPatch) -> None:
    """Mobile H5 photo notes populate text, media, counts, tags, and nested comment threads."""
    comments = [
        {
            "id": "c1",
            "content": "找不同",
            "time": 1795856116000,
            "likeCount": 0,
            "likeViewCount": "220",
            "subCommentCount": 13,
            "user": {"nickname": "酷酷小星星", "image": "http://cdn.example/c1.jpg"},
            "pictures": [
                {
                    "url": "http://sns-i27.rednotecdn.com/comment/c1.webp",
                    "originUrl": "http://sns-img-qc.xhscdn.com/comment/c1.jpg",
                }
            ],
            "subComments": [
                {
                    "id": "c1_1",
                    "content": "一胜",
                    "time": 1795857566000,
                    "likeCount": 0,
                    "likeViewCount": "452",
                    "subCommentCount": 0,
                    "targetComment": {"id": "c1"},
                    "user": {"nickname": "PinkVioletta", "image": "https://cdn.example/c1_1.jpg"},
                },
                {
                    "id": "c1_2",
                    "content": "二胜",
                    "time": 1795861906000,
                    "likeCount": 48,
                    "likeViewCount": "",
                    "subCommentCount": 0,
                    "targetComment": {"id": "c1_1"},
                    "user": {"nickname": "Boat-Down.", "image": "https://cdn.example/c1_2.jpg"},
                },
                {
                    "id": "c1_3",
                    "content": "orphan target falls back to top",
                    "time": 1795862000000,
                    "likeCount": 1,
                    "targetComment": {"id": "not_preloaded"},
                    "user": {"nickname": "LateReply"},
                },
            ],
        },
        {
            "id": "c2",
            "content": "",
            "time": 1795859000000,
            "likeCount": 0,
            "likeViewCount": "36",
            "user": {"nickname": "🌟傻猫", "image": "https://cdn.example/c2.jpg"},
            "pictures": [{"originUrl": "http://sns-img-qc.xhscdn.com/comment/c2.jpg"}],
            "subComments": [],
        },
        {
            "id": "c3_empty",
            "content": "   ",
            "user": {"nickname": "ghost"},
            "pictures": [],
            "subComments": [],
        },
    ]
    serve_page(
        monkeypatch,
        downloader=XiaohongshuDownloader,
        html=_mobile_html(state=_mobile_state(comments=comments)),
        final_url=_CLEAN_URL,
    )

    conversation = XiaohongshuDownloader().parse_metadata(url=_CLEAN_URL)

    assert conversation.is_readable
    post = conversation.target
    assert post is not None
    assert post.note_id == _NOTE_ID
    assert post.note_type == "normal"
    assert post.title == "Sample Headline"
    assert post.text == "Sample Headline\n\nLine one\n#老虎 #可爱"
    assert post.url == _CLEAN_URL
    assert post.author_name == "舔舔舔"
    assert post.author_icon_url == "https://sns-avatar-qc.rednotecdn.com/avatar/a.jpg"
    assert post.image_urls == ["https://sns-web-i10.rednotecdn.com/img0_dtl"]
    assert post.video_urls == []
    assert post.video_poster_urls == []
    assert post.live_photo_video_urls == []
    assert post.like_count == 8761
    assert post.collected_count == 756
    assert post.comment_count == 188
    assert post.share_count == 2262
    assert post.tags == ["老虎", "可爱"]
    assert post.taken_at == datetime(2026, 11, 25, 12, 17, 52, tzinfo=UTC)

    assert len(conversation.reply_branches) == 2
    branch0 = conversation.reply_branches[0]
    assert [comment.author_name for comment in branch0] == [
        "酷酷小星星",
        "PinkVioletta",
        "Boat-Down.",
        "LateReply",
    ]
    assert branch0[0].like_count == 220
    assert branch0[0].comment_count == 13
    assert branch0[0].image_urls == ["https://sns-i27.rednotecdn.com/comment/c1.webp"]
    assert branch0[2].like_count == 48

    # Image-only comment survives using `originUrl` fallback; empty comment `c3_empty` is skipped.
    branch1 = conversation.reply_branches[1]
    assert len(branch1) == 1
    assert branch1[0].text == ""
    assert branch1[0].image_urls == ["https://sns-img-qc.xhscdn.com/comment/c2.jpg"]
    assert branch1[0].is_readable


def test_parse_live_photo_note_keeps_stills_and_motion_clips_separate(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Live Photo carousels keep still frames in `image_urls` and clips in `live_photo_video_urls`."""
    note = {
        "noteId": _NOTE_ID,
        "type": "normal",
        "title": "",
        "desc": "#美甲[话题]#",
        "time": 1795609072000,
        "user": {"nickName": "Author"},
        "interactInfo": {"likedCount": "1.2万"},
        "imageList": [
            {
                "url": "http://cdn.example/slide0.jpg",
                "livePhoto": True,
                "stream": {
                    "h264": [
                        {
                            "masterUrl": "http://cdn.example/live0.mp4",
                            "width": 1080,
                            "height": 1320,
                        }
                    ],
                    "h265": [{"masterUrl": "http://cdn.example/live0_h265.mp4"}],
                },
            },
            {"url": "http://cdn.example/slide1.jpg", "livePhoto": False},
        ],
    }
    serve_page(
        monkeypatch,
        downloader=XiaohongshuDownloader,
        html=_mobile_html(state=_mobile_state(note=note)),
        final_url=_CLEAN_URL,
    )

    post = XiaohongshuDownloader().parse_metadata(url=_CLEAN_URL).target

    assert post is not None
    assert post.text == "#美甲"
    assert post.like_count == 12_000
    assert post.image_urls == ["https://cdn.example/slide0.jpg", "https://cdn.example/slide1.jpg"]
    assert post.video_urls == []
    assert post.live_photo_video_urls == ["https://cdn.example/live0.mp4"]


def test_parse_video_note_picks_best_h264_and_keeps_cover_out_of_image_urls(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Video notes pick the highest-quality H.264 stream and place the cover in `video_poster_urls`."""
    note = {
        "noteId": _NOTE_ID,
        "type": "video",
        "title": "Video Title",
        "desc": "Caption body",
        "time": 1773921147000,
        "user": {"nickName": "Creator"},
        "interactInfo": {"likedCount": "1356", "commentCount": "28"},
        "imageList": [{"url": "http://cdn.example/cover.jpg"}],
        "video": {
            "consumer": {"originVideoKey": "pre_post/fallback_key"},
            "media": {
                "stream": {
                    "h265": [
                        {
                            "masterUrl": "http://cdn.example/video_h265.mp4",
                            "width": 1920,
                            "height": 1080,
                            "avgBitrate": 900_000,
                        }
                    ],
                    "h264": [
                        {
                            "masterUrl": "http://cdn.example/video_low.mp4",
                            "width": 540,
                            "height": 960,
                            "avgBitrate": 400_000,
                        },
                        {
                            "masterUrl": "http://cdn.example/video_hd.mp4",
                            "width": 720,
                            "height": 1280,
                            "avgBitrate": 800_000,
                        },
                    ],
                }
            },
        },
    }
    serve_page(
        monkeypatch,
        downloader=XiaohongshuDownloader,
        html=_mobile_html(state=_mobile_state(note=note)),
        final_url=_CLEAN_URL,
    )

    post = XiaohongshuDownloader().parse_metadata(url=_CLEAN_URL).target

    assert post is not None
    assert post.note_type == "video"
    assert post.image_urls == []
    assert post.video_urls == ["https://cdn.example/video_hd.mp4"]
    assert post.video_poster_urls == ["https://cdn.example/cover.jpg"]


def test_parse_video_note_fallbacks_to_backup_h265_and_origin_video_key(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Video selection falls back across `backupUrls`, non-H.264 codecs, and `originVideoKey`."""
    # Case 1: empty `h264`, `h265` with only `backupUrls`.
    note_h265 = {
        "noteId": _NOTE_ID,
        "type": "video",
        "title": "H265 Backup",
        "video": {
            "media": {
                "stream": {
                    "h264": [],
                    "h265": [{"masterUrl": "", "backupUrls": ["http://cdn.example/backup.mp4"]}],
                }
            }
        },
        "cover": {"urlDefault": "http://cdn.example/cover_fallback.jpg"},
    }
    serve_page(
        monkeypatch,
        downloader=XiaohongshuDownloader,
        html=_mobile_html(state=_mobile_state(note=note_h265)),
        final_url=_CLEAN_URL,
    )
    post1 = XiaohongshuDownloader().parse_metadata(url=_CLEAN_URL).target
    assert post1 is not None
    assert post1.video_urls == ["https://cdn.example/backup.mp4"]
    assert post1.video_poster_urls == ["https://cdn.example/cover_fallback.jpg"]

    # Case 2: no streams at all -> falls back to `originVideoKey`.
    note_origin = {
        "noteId": _NOTE_ID,
        "type": "video",
        "title": "Origin Key",
        "video": {"consumer": {"originVideoKey": "/pre_post/origin_clip"}},
    }
    serve_page(
        monkeypatch,
        downloader=XiaohongshuDownloader,
        html=_mobile_html(state=_mobile_state(note=note_origin)),
        final_url=_CLEAN_URL,
    )
    post2 = XiaohongshuDownloader().parse_metadata(url=_CLEAN_URL).target
    assert post2 is not None
    assert post2.video_urls == ["https://sns-video-bd.xhscdn.com/pre_post/origin_clip"]


def test_parse_desktop_ssr_fallback_with_js_literals(monkeypatch: pytest.MonkeyPatch) -> None:
    """Desktop `note.noteDetailMap` payloads containing `undefined` and `new Set([])` parse cleanly."""
    raw_desktop_state = (
        '{"note":{"noteDetailMap":{"' + _NOTE_ID + '":{'
        '"note":{"noteId":"' + _NOTE_ID + '","type":"normal","title":"Desktop Title",'
        '"desc":"#桌面[话题]#","time":1795609072000,"extra":undefined,'
        '"user":{"nickname":"DesktopUser","avatar":"https://cdn.example/d.jpg"},'
        '"interactInfo":{"likedCount":"50","collectedCount":"10","commentCount":"1","shareCount":"2"},'
        '"imageList":[{"url":"","urlPre":"http://cdn.example/prv.webp",'
        '"urlDefault":"http://cdn.example/dft.webp",'
        '"infoList":[{"imageScene":"WB_PRV","url":"http://cdn.example/prv.webp"},'
        '{"imageScene":"WB_DFT","url":"http://cdn.example/dft.webp"}]}]},'
        '"comments":{"originalCommentIds":new Set([]),'
        '"list":[{"id":"dc1","content":"desktop comment","likeCount":3,'
        '"user":{"nickname":"Commenter"}}]}}}}} '
    )
    serve_page(
        monkeypatch,
        downloader=XiaohongshuDownloader,
        html=_mobile_html(state={}, raw_override=raw_desktop_state.strip()),
        final_url=_CLEAN_URL,
    )

    conversation = XiaohongshuDownloader().parse_metadata(url=_CLEAN_URL)

    assert conversation.is_readable
    post = conversation.target
    assert post is not None
    assert post.author_name == "DesktopUser"
    assert post.text == "Desktop Title\n\n#桌面"
    assert post.image_urls == ["https://cdn.example/dft.webp"]
    assert len(conversation.comments) == 1
    assert conversation.comments[0].text == "desktop comment"
    assert conversation.comments[0].like_count == 3


# --------------------------------------------------------------------------------------
# Unavailable, captcha, and HTTP failure classification
# --------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "url",
    [
        "https://example.com/not-xiaohongshu",
        f"https://www.rednote.com/user/profile/{_USER_ID}",
        "https://www.rednote.com/explore",
    ],
)
def test_non_note_urls_return_empty_without_fetching(
    monkeypatch: pytest.MonkeyPatch, url: str
) -> None:
    """Non-note and non-Xiaohongshu URLs short-circuit without making any network call."""
    monkeypatch.setattr(
        XiaohongshuDownloader,
        "_fetch_page",
        lambda _self, url: pytest.fail(f"Must not fetch non-note URL: {url}"),
    )

    conversation = XiaohongshuDownloader().parse_metadata(url=url)

    assert not conversation.is_readable
    assert conversation.target is None


@pytest.mark.parametrize(
    "final_url",
    [
        "https://www.rednote.com/404",
        "https://www.rednote.com/404/sec_QHkbEBil?source=xhs_sec_server",
        "https://www.rednote.com/website-login/error?error_code=300017",
        "https://www.rednote.com/website-login/error?error_code=300031",
    ],
)
def test_unavailable_redirect_landings_return_empty_conversation(
    monkeypatch: pytest.MonkeyPatch, final_url: str
) -> None:
    """`/404` and unavailable error codes (`300017`, `300031`) degrade to an empty conversation."""
    serve_page(
        monkeypatch,
        downloader=XiaohongshuDownloader,
        html="<html><body>unavailable</body></html>",
        final_url=final_url,
    )

    conversation = XiaohongshuDownloader().parse_metadata(url=_CLEAN_URL)

    assert not conversation.is_readable
    assert conversation.target is None


@pytest.mark.parametrize(
    ("final_url", "html"),
    [
        ("https://www.rednote.com/website-login/captcha?verifyUuid=123", "<html></html>"),
        ("https://www.rednote.com/website-login/error?error_code=300011", "<html></html>"),
        (_CLEAN_URL, "<html><body><div id='redcaptcha'>verify</div></body></html>"),
    ],
)
def test_captcha_and_rate_limit_walls_raise_retryable_error(
    monkeypatch: pytest.MonkeyPatch, final_url: str, html: str
) -> None:
    """Anti-bot challenges and retryable security walls raise `LinkRetryableError`."""
    serve_page(monkeypatch, downloader=XiaohongshuDownloader, html=html, final_url=final_url)

    with pytest.raises(LinkRetryableError):
        XiaohongshuDownloader().parse_metadata(url=_CLEAN_URL)


@pytest.mark.parametrize(
    "html",
    [
        "<html><body>no script state here</body></html>",
        _mobile_html(state={}, raw_override="{not valid json"),
        _mobile_html(state={"noteData": {"hasError": True, "data": {"noteData": {}}}}),
        _mobile_html(
            state={
                "noteData": {
                    "hasError": True,
                    "data": {
                        "noteData": {
                            "noteId": _NOTE_ID,
                            "title": "Error page stub",
                            "desc": "Should be discarded when hasError is True",
                        }
                    },
                }
            }
        ),
        _mobile_html(
            state={
                "noteData": {
                    "hasError": False,
                    "data": {
                        "noteData": {"noteId": _NOTE_ID, "title": "", "desc": "", "imageList": []}
                    },
                }
            }
        ),
        _mobile_html(
            state={
                "noteData": {
                    "hasError": False,
                    "data": {
                        "noteData": {
                            "noteId": _NOTE_ID,
                            "title": "   ",
                            "desc": "  ",
                            "imageList": [{"url": ""}],
                        }
                    },
                }
            }
        ),
    ],
)
def test_missing_or_empty_state_returns_empty_conversation(
    monkeypatch: pytest.MonkeyPatch, html: str
) -> None:
    """Missing, `hasError`, or unreadable `noteId`-only stubs return an empty conversation."""
    serve_page(monkeypatch, downloader=XiaohongshuDownloader, html=html, final_url=_CLEAN_URL)

    conversation = XiaohongshuDownloader().parse_metadata(url=_CLEAN_URL)

    assert not conversation.is_readable
    assert conversation.target is None
    assert conversation.posts == []


def test_mismatched_note_id_or_non_note_final_url_returns_empty_conversation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Payloads for an unrelated `noteId` or redirects onto `/explore` never masquerade as the note."""
    other_id = "aaaaaaaaaaaaaaaaaaaaaaaa"

    # 1. Desktop `noteDetailMap` carries only an unrelated note -> do not fall back to `.values()`.
    unrelated_desktop = _mobile_html(
        state={
            "note": {
                "noteDetailMap": {
                    other_id: {"note": {"noteId": other_id, "title": "Unrelated", "desc": "Feed"}}
                }
            }
        }
    )
    serve_page(
        monkeypatch, downloader=XiaohongshuDownloader, html=unrelated_desktop, final_url=_CLEAN_URL
    )
    conv1 = XiaohongshuDownloader().parse_metadata(url=_CLEAN_URL)
    assert not conv1.is_readable
    assert conv1.target is None

    # 2. Desktop `noteDetailMap` keyed by `_NOTE_ID` whose nested `note.noteId` disagrees.
    mismatched_desktop = _mobile_html(
        state={
            "note": {
                "noteDetailMap": {
                    _NOTE_ID: {"note": {"noteId": other_id, "title": "Wrong", "desc": "Body"}}
                }
            }
        }
    )
    serve_page(
        monkeypatch,
        downloader=XiaohongshuDownloader,
        html=mismatched_desktop,
        final_url=_CLEAN_URL,
    )
    conv2 = XiaohongshuDownloader().parse_metadata(url=_CLEAN_URL)
    assert not conv2.is_readable
    assert conv2.target is None

    # 3. Mobile `noteData` carries a different `noteId`.
    mismatched_mobile = _mobile_html(
        state=_mobile_state(note={"noteId": other_id, "title": "Wrong Mobile", "desc": "Body"})
    )
    serve_page(
        monkeypatch, downloader=XiaohongshuDownloader, html=mismatched_mobile, final_url=_CLEAN_URL
    )
    conv3 = XiaohongshuDownloader().parse_metadata(url=_CLEAN_URL)
    assert not conv3.is_readable
    assert conv3.target is None

    # 4. Page redirected onto `/explore` or another note's URL despite carrying readable HTML.
    for redirected_url in (
        "https://www.rednote.com/explore",
        f"https://www.rednote.com/discovery/item/{other_id}",
    ):
        serve_page(
            monkeypatch,
            downloader=XiaohongshuDownloader,
            html=_mobile_html(state=_mobile_state()),
            final_url=redirected_url,
        )
        conv4 = XiaohongshuDownloader().parse_metadata(url=_CLEAN_URL)
        assert not conv4.is_readable
        assert conv4.target is None


def test_uppercase_hex_note_id_matches_case_insensitively(monkeypatch: pytest.MonkeyPatch) -> None:
    """Uppercase hex note IDs normalize to lowercase and match desktop `noteDetailMap` entries."""
    upper_url = (
        f"https://www.rednote.com/discovery/item/{_NOTE_ID.upper()}?xsec_token={_XSEC_VALUE}"
    )
    desktop_upper = _mobile_html(
        state={
            "note": {
                "noteDetailMap": {
                    _NOTE_ID.upper(): {
                        "note": {
                            "noteId": _NOTE_ID.upper(),
                            "type": "normal",
                            "title": "Upper Hex",
                            "desc": "Works",
                        }
                    }
                }
            }
        }
    )
    serve_page(
        monkeypatch, downloader=XiaohongshuDownloader, html=desktop_upper, final_url=upper_url
    )

    conversation = XiaohongshuDownloader().parse_metadata(url=upper_url)

    assert conversation.is_readable
    assert conversation.target is not None
    assert conversation.target.note_id == _NOTE_ID
    assert conversation.target.url == _CLEAN_URL


def test_error_and_log_urls_strip_query_and_fragment_parameters(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Exceptions and `logfire.info` records strip query tokens and fragments from landing URLs."""
    captcha_url = (
        "https://www.rednote.com/website-login/captcha"
        "?redirectPath=https://www.xiaohongshu.com/discovery/item/x"
        "&shareRedId=SECRET_SHARER&xsec_token=SECRET_TOK#frag"
    )
    monkeypatch.setattr(XiaohongshuDownloader, "_redirect_target", lambda _self, url: captcha_url)
    with pytest.raises(LinkRetryableError) as exc_info:
        XiaohongshuDownloader().parse_metadata(url=_SHORT_URL)
    message = str(exc_info.value)
    assert "https://www.rednote.com/website-login/captcha" in message
    assert "SECRET_SHARER" not in message
    assert "SECRET_TOK" not in message
    assert "redirectPath" not in message
    assert "#frag" not in message

    logged: list[dict[str, object]] = []
    monkeypatch.setattr(logfire, "info", lambda _msg, *_args, **kwargs: logged.append(kwargs))

    off_domain = "https://evil.example/landing?shareRedId=SECRET_SHARER&appuid=SECRET_UID#hash"
    monkeypatch.setattr(XiaohongshuDownloader, "_redirect_target", lambda _self, url: off_domain)
    assert not XiaohongshuDownloader().parse_metadata(url=_SHORT_URL).is_readable
    assert logged[-1]["redirect_target"] == "https://evil.example/landing"
    assert "SECRET_SHARER" not in str(logged[-1])
    assert "SECRET_UID" not in str(logged[-1])

    serve_page(
        monkeypatch,
        downloader=XiaohongshuDownloader,
        html="<html></html>",
        final_url="https://www.rednote.com/404/sec_abc?xsec_token=SECRET_TOK&shareRedId=SECRET_SHARER",
    )
    assert not XiaohongshuDownloader().parse_metadata(url=_CLEAN_URL).is_readable
    assert logged[-1]["url"] == f"https://www.rednote.com/discovery/item/{_NOTE_ID}"
    assert logged[-1]["final_url"] == "https://www.rednote.com/404/sec_abc"
    assert "SECRET_TOK" not in str(logged[-1])
    assert _XSEC_VALUE not in str(logged[-1])


@pytest.mark.parametrize(
    ("error", "expected"),
    [
        (_http_error(status_code=404), LinkUnavailableError),
        (_http_error(status_code=410), LinkUnavailableError),
        (_http_error(status_code=429), LinkRetryableError),
        (_http_error(status_code=503), LinkRetryableError),
        (requests.ReadTimeout("timed out"), LinkRetryableError),
        (requests.ConnectionError("reset"), LinkRetryableError),
        (_http_error(status_code=403), RuntimeError),
    ],
)
def test_page_fetch_classifies_http_and_transport_errors(
    monkeypatch: pytest.MonkeyPatch, error: requests.RequestException, expected: type[Exception]
) -> None:
    """HTTP and transport failures from `fetch_page` propagate with `link_fetch_error` classes."""

    def fake_get(*_args: object, **_kwargs: object) -> None:
        raise error

    monkeypatch.setattr(requests, "get", fake_get)

    with pytest.raises(expected):
        XiaohongshuDownloader().parse_metadata(url=_CLEAN_URL)
