"""What every conversation expansion cog's Components V2 card owes, checked against each cog.

The shared V2 builders and `ConversationExpansionCog`'s default 3B frameless card are tested here
once per cog; each cog's own file keeps its hooks: the footer, the author line, and platform-specific
layouts.
"""

from typing import Any, Self, Unpack
from pathlib import Path
import sqlite3
from datetime import UTC, datetime
from collections.abc import Callable

import pytest
import requests
from sqlalchemy import select
from nextcord.components import (
    Section,
    Component,
    Container,
    TextDisplay,
    MediaGallery,
    UnfurledMedia,
    MediaGalleryItem,
)

from discordbot.utils.ai_ban import AccessDenialRow, record_user_restriction
from discordbot.typings.emojis import LINK_SOURCE_EMOJIS
from discordbot.utils.link_errors import LinkRetryableError
from discordbot.utils.expansion_cog import (
    TRUNCATION_NOTICE,
    POST_CARD_MAX_IMAGES,
    DISCORD_V2_TEXT_LIMIT,
    AUTO_EXPAND_DISABLE_HINT,
    DISCORD_V2_COMPONENT_LIMIT,
    ExpansionDelivery,
    ConversationExpansionCog,
    v2_text_length,
    build_bottom_bar,
    fetch_card_image,
    v2_component_count,
    omitted_images_note,
    omitted_videos_note,
    build_post_top_block,
    build_link_button_rows,
)
from discordbot.utils.sqlite_config import open_reply_session
from discordbot.utils.discord_embeds import (
    DISCORD_V2_BYTE_LIMIT,
    DISCORD_ATTACHMENT_LIMIT,
    utf16_length,
)
from discordbot.utils.media_delivery import MEDIA_ENVELOPE_MARGIN, MediaItem
from discordbot.cogs.parse_douyin.cog import DouyinCogs
from discordbot.cogs.parse_threads.cog import ThreadsCogs
from discordbot.cogs.parse_twitter.cog import TwitterCogs
from discordbot.cogs.parse_facebook.cog import FacebookCogs
from discordbot.services.platforms.base import PlatformOutput, PlatformConversation
from discordbot.cogs.parse_instagram.cog import InstagramCogs
from discordbot.utils.discord_components import v2_tree_utf8_bytes
from discordbot.cogs.parse_xiaohongshu.cog import XiaohongshuCogs
from discordbot.services.platforms.threads import ThreadsOutput
from discordbot.services.platforms.facebook import FacebookOutput, FacebookConversation
from discordbot.services.platforms.instagram import InstagramOutput

from tests.helpers.casting import as_message, make_not_found, make_server_error
from tests.helpers.usage_log import usage_records
from tests.helpers.source_tree import REPO_ROOT
from tests.helpers.link_sources import (
    SAMPLE_POST_URLS,
    StubDouyinDownloader,
    ThreadsDownloaderStub,
    expand,
    twitter_post,
    facebook_post,
    guild_message,
    instagram_post,
    component_texts,
    hosting_planner,
    xiaohongshu_post,
    nested_containers,
    serve_card_images,
    serve_card_videos,
    component_media_urls,
    component_thumbnails,
    expansion_components,
    stub_conversation_cog,
    component_link_buttons,
)
from tests.helpers.discord_mocks import (
    FakeUser,
    DiscordPayload,
    FakeDiscordMessage,
    stub_bot,
    expansion_payload,
)
from tests.helpers.logfire_capture import capture_logs

type _CogType = type[ConversationExpansionCog[Any, Any]]
type _PostFactory = Callable[..., PlatformConversation[Any]]

every_card = pytest.mark.parametrize(
    argnames=("cog_type", "post"),
    argvalues=[
        (FacebookCogs, facebook_post),
        (InstagramCogs, instagram_post),
        (TwitterCogs, twitter_post),
        (XiaohongshuCogs, xiaohongshu_post),
    ],
    ids=["facebook", "instagram", "twitter", "xiaohongshu"],
)
# The cogs taking the default card whole.
default_cards = pytest.mark.parametrize(
    argnames=("cog_type", "post"),
    argvalues=[
        (FacebookCogs, facebook_post),
        (InstagramCogs, instagram_post),
        (XiaohongshuCogs, xiaohongshu_post),
    ],
    ids=["facebook", "instagram", "xiaohongshu"],
)
# The same cogs, with the comment model each one's posts carry.
commented_cards = pytest.mark.parametrize(
    argnames=("cog_type", "post", "comment"),
    argvalues=[
        (FacebookCogs, facebook_post, FacebookOutput),
        (InstagramCogs, instagram_post, InstagramOutput),
    ],
    ids=["facebook", "instagram"],
)
# The cogs downloading direct MP4 target videos via the base hook.
video_cards = pytest.mark.parametrize(
    argnames=("cog_type", "post"),
    argvalues=[
        (InstagramCogs, instagram_post),
        (TwitterCogs, twitter_post),
        (XiaohongshuCogs, xiaohongshu_post),
    ],
    ids=["instagram", "twitter", "xiaohongshu"],
)


async def _expand(cog_type: _CogType, outcome: PlatformConversation[Any]) -> list[Component]:
    """Expands a guild message carrying the platform's post link, returning its V2 components."""
    message, _ = await expand(cog_type=cog_type, outcome=outcome)
    return expansion_components(message=message)


def test_v2_builders_follow_3b_contracts() -> None:
    """3B helpers: avatar Section vs plain TextDisplay, bottom bar fallback, and Link Button packing."""
    with_avatar = build_post_top_block(
        header="🐦 **@alice**", body="hello", author_icon_url="https://cdn.test/avatar.png"
    )
    assert isinstance(with_avatar, Section)
    assert component_thumbnails(components=[with_avatar]) == ["https://cdn.test/avatar.png"]

    without_avatar = build_post_top_block(header="🐦 **@alice**", body="hello", author_icon_url="")
    assert isinstance(without_avatar, TextDisplay)

    invalid_avatar = build_post_top_block(
        header="🐦 **@alice**", body="hello", author_icon_url="not-a-url"
    )
    assert isinstance(invalid_avatar, TextDisplay)

    bottom_with_url = build_bottom_bar(
        stats="", open_label="在 X 開啟 ↗", post_url="https://x.com/a/status/1", fallback_label="X"
    )
    assert isinstance(bottom_with_url, Section)
    assert component_texts(components=[bottom_with_url]) == [
        f"-# X\n-# {AUTO_EXPAND_DISABLE_HINT}"
    ]
    assert component_link_buttons(components=[bottom_with_url]) == [
        ("在 X 開啟 ↗", "https://x.com/a/status/1")
    ]

    bottom_with_url_and_stats = build_bottom_bar(
        stats="♥ 10",
        open_label="在 X 開啟 ↗",
        post_url="https://x.com/a/status/1",
        fallback_label="X",
    )
    assert isinstance(bottom_with_url_and_stats, Section)
    assert component_texts(components=[bottom_with_url_and_stats]) == [
        f"-# ♥ 10\n-# {AUTO_EXPAND_DISABLE_HINT}"
    ]

    bottom_without_url = build_bottom_bar(
        stats="♥ 10", open_label="在 X 開啟 ↗", post_url="", fallback_label="X"
    )
    assert isinstance(bottom_without_url, TextDisplay)
    assert component_texts(components=[bottom_without_url]) == [
        f"-# ♥ 10\n-# {AUTO_EXPAND_DISABLE_HINT}"
    ]

    bottom_without_url_fallback = build_bottom_bar(
        stats="   ", open_label="在 X 開啟 ↗", post_url="", fallback_label="X"
    )
    assert isinstance(bottom_without_url_fallback, TextDisplay)
    assert component_texts(components=[bottom_without_url_fallback]) == [
        f"-# X\n-# {AUTO_EXPAND_DISABLE_HINT}"
    ]

    short_urls = [f"https://cdn.test/{index}.mp4" for index in range(6)]
    long_url = "https://cdn.test/" + "a" * 520 + ".mp4"
    rows, overflow = build_link_button_rows(
        urls=[*short_urls, long_url], single_label="🎬 觀看影片 ↗", numbered_prefix="🎬 觀看影片"
    )
    assert len(rows) == 2
    assert len(component_link_buttons(components=rows)) == 6
    assert len(overflow) == 1
    assert long_url in overflow[0]


@every_card
async def test_extra_images_render_in_a_media_gallery(
    cog_type: _CogType, post: _PostFactory
) -> None:
    """Multiple still images render in a top-level `MediaGallery` with no outer `Container`."""
    images = [f"https://cdn.test/{n}.jpg" for n in range(3)]
    outcome = post(image_urls=images)
    assert outcome.target is not None

    components = await _expand(cog_type=cog_type, outcome=outcome)

    assert not isinstance(components[0], Container)
    assert component_media_urls(components=components) == images
    assert any(
        url == outcome.target.url for _label, url in component_link_buttons(components=components)
    )


@every_card
async def test_a_post_full_of_emoji_is_clipped_by_the_units_discord_counts(
    cog_type: _CogType, post: _PostFactory
) -> None:
    """Discord prices an emoji at two UTF-16 units; the whole V2 message stays within 4,000."""
    components = await _expand(cog_type=cog_type, outcome=post(text="🐈" * 4200))

    assert v2_text_length(components=components) <= DISCORD_V2_TEXT_LIMIT
    assert v2_component_count(components=components) <= DISCORD_V2_COMPONENT_LIMIT


@default_cards
async def test_images_past_the_cap_are_counted_in_the_footer(
    cog_type: _CogType, post: _PostFactory
) -> None:
    """A gallery post caps at `POST_CARD_MAX_IMAGES` and counts what it left behind."""
    images = [f"https://cdn.test/{n}.jpg" for n in range(POST_CARD_MAX_IMAGES + 3)]

    components = await _expand(cog_type=cog_type, outcome=post(image_urls=images))

    assert len(component_media_urls(components=components)) == POST_CARD_MAX_IMAGES
    footer = component_texts(components=components)[-1]
    assert omitted_images_note(count=3) in footer


@commented_cards
async def test_a_named_comment_renders_in_a_borderless_container(
    cog_type: _CogType, post: _PostFactory, comment: Callable[..., PlatformOutput]
) -> None:
    """A selected comment sits in a borderless `Container(accent_color=None)` below the post."""
    named = comment(
        comment_id="222",
        text="the one linked",
        author_name="Commenter",
        taken_at=datetime(2026, 9, 5, 9, 25, tzinfo=UTC),
    )
    outcome = post(comments=[named], selected_comment_id="222")

    components = await _expand(cog_type=cog_type, outcome=outcome)

    containers = nested_containers(components=components)
    assert len(containers) == 1
    assert containers[0].accent_color is None
    comment_text = "\n".join(component_texts(components=containers))
    assert "the one linked" in comment_text
    assert "Commenter" in comment_text
    assert "[查看留言](" in comment_text


@commented_cards
async def test_no_comment_container_without_one_named(
    cog_type: _CogType, post: _PostFactory, comment: Callable[..., PlatformOutput]
) -> None:
    """A plain link shows the post alone without a comment container."""
    unnamed = comment(comment_id="999", text="some comment", author_name="a")

    components = await _expand(cog_type=cog_type, outcome=post(comments=[unnamed]))

    assert nested_containers(components=components) == []


@default_cards
async def test_a_video_post_shows_a_watch_button_instead_of_an_empty_card(
    cog_type: _CogType, post: _PostFactory
) -> None:
    """When the video is not attached, a watch Link Button gives the reader direct access."""
    components = await _expand(
        cog_type=cog_type, outcome=post(image_urls=[], video_urls=["https://cdn.test/clip.mp4"])
    )

    assert any(
        label == "🎬 觀看影片 ↗" for label, _url in component_link_buttons(components=components)
    )


@default_cards
async def test_a_long_post_is_cut_with_a_notice(cog_type: _CogType, post: _PostFactory) -> None:
    """A truncated post stays within 4,000 UTF-16 units and ends with `TRUNCATION_NOTICE`."""
    components = await _expand(cog_type=cog_type, outcome=post(text="x" * 5000))

    assert v2_text_length(components=components) <= DISCORD_V2_TEXT_LIMIT
    assert v2_tree_utf8_bytes(components=components) <= DISCORD_V2_BYTE_LIMIT
    assert component_texts(components=components)[0].endswith(TRUNCATION_NOTICE)


@default_cards
async def test_a_long_cjk_post_is_cut_within_the_v2_byte_limit(
    cog_type: _CogType, post: _PostFactory
) -> None:
    """A 3,650-char CJK post (< 4,000 UTF-16, > 10.9 KiB UTF-8) clips below the V2 byte cap."""
    components = await _expand(cog_type=cog_type, outcome=post(text="字" * 3_650))

    assert v2_text_length(components=components) <= DISCORD_V2_TEXT_LIMIT
    assert v2_tree_utf8_bytes(components=components) <= DISCORD_V2_BYTE_LIMIT
    assert component_texts(components=components)[0].endswith(TRUNCATION_NOTICE)


@default_cards
async def test_a_long_post_with_a_video_stays_inside_the_v2_limit(
    cog_type: _CogType, post: _PostFactory
) -> None:
    """A long video post stays within the V2 text ceiling and keeps both truncation notice and button."""
    components = await _expand(
        cog_type=cog_type, outcome=post(text="x" * 5000, video_urls=["https://cdn.test/clip.mp4"])
    )

    assert v2_text_length(components=components) <= DISCORD_V2_TEXT_LIMIT
    assert TRUNCATION_NOTICE in component_texts(components=components)[0]
    assert any(
        label == "🎬 觀看影片 ↗" for label, _url in component_link_buttons(components=components)
    )


@commented_cards
async def test_a_long_post_and_a_long_comment_fit_one_message(
    cog_type: _CogType, post: _PostFactory, comment: Callable[..., PlatformOutput]
) -> None:
    """Discord counts every TextDisplay in a message together against the 4,000-char V2 ceiling."""
    named = comment(comment_id="222", text="y" * 4000, author_name="Commenter")
    outcome = post(text="x" * 5000, comments=[named], selected_comment_id="222")

    components = await _expand(cog_type=cog_type, outcome=outcome)

    assert v2_text_length(components=components) <= DISCORD_V2_TEXT_LIMIT


@commented_cards
async def test_a_long_comment_under_a_short_post_stays_inside_the_v2_limit(
    cog_type: _CogType, post: _PostFactory, comment: Callable[..., PlatformOutput]
) -> None:
    """A long comment under a short post is clipped cleanly with `TRUNCATION_NOTICE`."""
    named = comment(comment_id="222", text="y" * 5000, author_name="Commenter")
    outcome = post(text="hi", comments=[named], selected_comment_id="222")

    components = await _expand(cog_type=cog_type, outcome=outcome)

    assert v2_text_length(components=components) <= DISCORD_V2_TEXT_LIMIT
    containers = nested_containers(components=components)
    assert component_texts(components=containers)[0].endswith(TRUNCATION_NOTICE)


@commented_cards
async def test_a_named_comment_takes_its_room_from_the_post(
    cog_type: _CogType, post: _PostFactory, comment: Callable[..., PlatformOutput]
) -> None:
    """A long post gives up room before a named comment is budgeted beside it."""
    named = comment(comment_id="222", text="y" * 4000, author_name="Commenter")

    alone = await _expand(cog_type=cog_type, outcome=post(text="x" * 5000))
    beside_comment = await _expand(
        cog_type=cog_type,
        outcome=post(text="x" * 5000, comments=[named], selected_comment_id="222"),
    )

    assert utf16_length(value=component_texts(components=beside_comment)[0]) < utf16_length(
        value=component_texts(components=alone)[0]
    )


def _uploads(payload: DiscordPayload) -> dict[str, bytes]:
    """The media files a delivered card attached, by name."""
    return {str(file.filename): file.fp.read() for file in payload.get("files", [])}


@every_card
async def test_card_images_are_uploaded_rather_than_linked(
    cog_type: _CogType, post: _PostFactory, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`MediaGallery` images are downloaded and rewritten to `attachment://` uploads while avatars stay linked."""
    serve_card_images(monkeypatch=monkeypatch)
    images = [f"https://cdn.test/{n}.jpg" for n in range(3)]
    outcome = post(image_urls=images)
    assert outcome.target is not None

    message, _ = await expand(cog_type=cog_type, outcome=outcome)

    payload = expansion_payload(message=message)
    uploads = _uploads(payload=payload)
    components = expansion_components(message=message)
    shown = component_media_urls(components=components)
    assert all(url.startswith("attachment://") for url in shown)
    assert [uploads[url.removeprefix("attachment://")].rstrip(b"\0") for url in shown] == [
        image.encode() for image in images
    ]


@every_card
async def test_an_image_that_fails_to_download_keeps_its_link(
    cog_type: _CogType, post: _PostFactory, monkeypatch: pytest.MonkeyPatch
) -> None:
    """One image the CDN refuses costs the card that upload only, never the card."""
    images = [f"https://cdn.test/{n}.jpg" for n in range(3)]
    serve_card_images(monkeypatch=monkeypatch, refused=frozenset({images[1]}))

    components = await _expand(cog_type=cog_type, outcome=post(image_urls=images))

    shown = component_media_urls(components=components)
    assert shown[1] == images[1]
    assert all(url.startswith("attachment://") for url in (shown[0], shown[2]))


@every_card
async def test_a_channel_refusing_attachments_keeps_every_link(
    cog_type: _CogType, post: _PostFactory, monkeypatch: pytest.MonkeyPatch
) -> None:
    """There a card carrying files is refused whole, so nothing is downloaded for it."""
    asked = serve_card_images(monkeypatch=monkeypatch)
    monkeypatch.setattr(
        "discordbot.utils.expansion_cog.target_allows_file_uploads", lambda target: False
    )
    images = [f"https://cdn.test/{n}.jpg" for n in range(3)]

    components = await _expand(cog_type=cog_type, outcome=post(image_urls=images))

    assert component_media_urls(components=components) == images
    assert asked == []


@pytest.mark.parametrize(
    argnames=("status", "content_type"),
    argvalues=[(200, "text/html; charset=utf-8"), (403, "image/jpeg")],
    ids=["not-an-image", "refused"],
)
def test_a_card_image_download_refuses_what_is_not_a_served_image(
    monkeypatch: pytest.MonkeyPatch, status: int, content_type: str
) -> None:
    """An error page is never uploaded under an image's name; the card keeps the link instead."""

    class _FakeResponse:
        status_code = status

        def __init__(self) -> None:
            self.headers = {"Content-Type": content_type}

        def raise_for_status(self) -> None:
            if status >= 400:
                raise requests.HTTPError(f"{status}")

        def iter_content(self, chunk_size: int) -> list[bytes]:
            del chunk_size
            return [b"<html></html>"]

        def __enter__(self) -> Self:
            return self

        def __exit__(self, *args: object) -> None:
            return None

    monkeypatch.setattr(requests, "get", lambda url, timeout, stream: _FakeResponse())

    with pytest.raises((requests.HTTPError, ValueError)):
        fetch_card_image(url="https://cdn.test/0.jpg")


@pytest.mark.parametrize(
    argnames=("headers", "chunks"),
    argvalues=[
        pytest.param(
            {"Content-Type": "image/jpeg", "Content-Length": "100"},
            [b"x" * 100],
            id="declared-content-length",
        ),
        pytest.param({"Content-Type": "image/jpeg"}, [b"x" * 6, b"y" * 6], id="streamed-body"),
    ],
)
def test_fetch_card_image_rejects_oversize_payloads(
    monkeypatch: pytest.MonkeyPatch, headers: dict[str, str], chunks: list[bytes]
) -> None:
    """Both declared `Content-Length` and chunked bodies past `max_bytes` raise `ValueError`."""
    streamed = False

    class _FakeResponse:
        status_code = 200

        def __init__(self) -> None:
            self.headers = headers

        def raise_for_status(self) -> None:
            return None

        def iter_content(self, chunk_size: int) -> list[bytes]:
            nonlocal streamed
            del chunk_size
            streamed = True
            return chunks

        def __enter__(self) -> Self:
            return self

        def __exit__(self, *args: object) -> None:
            return None

    monkeypatch.setattr(requests, "get", lambda url, timeout, stream: _FakeResponse())

    with pytest.raises(ValueError, match="10"):
        fetch_card_image(url="https://cdn.test/huge.jpg", max_bytes=10)

    if "Content-Length" in headers:
        assert streamed is False


async def test_attach_card_images_short_circuits_without_slots_or_headroom_and_skips_thumbnails(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Card image upload skips `Thumbnail` avatars and short-circuits when slots or bytes are full."""
    asked = serve_card_images(monkeypatch=monkeypatch)
    cog = TwitterCogs(bot=stub_bot())
    top = build_post_top_block(
        header="🐦 **@alice**", body="hi", author_icon_url="https://cdn.test/avatar.png"
    )
    gallery = MediaGallery(
        items=[MediaGalleryItem(media=UnfurledMedia(url="https://cdn.test/img.jpg"))]
    )

    full_slots = ExpansionDelivery(
        components=[top, gallery],
        media=[
            MediaItem(source=b"x", filename=f"clip_{index}.mp4")
            for index in range(DISCORD_ATTACHMENT_LIMIT)
        ],
    )
    message = guild_message(content="https://x.com/a/status/1")
    await cog._attach_card_images(
        message=as_message(fake=message), url="https://x.com/a/status/1", delivery=full_slots
    )
    assert asked == []
    assert gallery.items[0].media.url == "https://cdn.test/img.jpg"

    no_headroom = ExpansionDelivery(
        components=[top, gallery], media=[MediaItem(source=b"x" * 100, filename="clip.mp4")]
    )
    tight_message = guild_message(
        content="https://x.com/a/status/1", filesize_limit=MEDIA_ENVELOPE_MARGIN + 100
    )
    await cog._attach_card_images(
        message=as_message(fake=tight_message),
        url="https://x.com/a/status/1",
        delivery=no_headroom,
    )
    assert asked == []
    assert gallery.items[0].media.url == "https://cdn.test/img.jpg"

    # With room available, only the gallery item is fetched; the Thumbnail avatar stays linked.
    delivery = ExpansionDelivery(components=[top, gallery], media=[])
    await cog._attach_card_images(
        message=as_message(fake=message), url="https://x.com/a/status/1", delivery=delivery
    )
    assert asked == ["https://cdn.test/img.jpg"]
    assert gallery.items[0].media.url.startswith("attachment://card_image_")
    assert component_thumbnails(components=[top]) == ["https://cdn.test/avatar.png"]


async def _expand_with_cog(
    cog_type: _CogType,
    outcome: PlatformConversation[Any],
    filesize_limit: int = 25 * 1024 * 1024,
    serve_dir: Path | None = None,
) -> FakeDiscordMessage:
    """Runs `cog_type` with configurable upload ceiling and optional media hosting."""
    cog, _ = stub_conversation_cog(cog_type=cog_type, outcome=outcome)
    if serve_dir is not None:
        cog.media_delivery = hosting_planner(serve_dir=serve_dir)
    message = guild_message(
        content=SAMPLE_POST_URLS[cog_type.SOURCE], filesize_limit=filesize_limit
    )
    await cog.on_message(message=as_message(fake=message))
    return message


@video_cards
async def test_target_video_is_attached_omitting_video_button_and_cleaned_up(
    cog_type: _CogType, post: _PostFactory, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A downloaded target video attaches in MediaGallery, drops the watch button, and cleans up."""
    clip = "https://cdn.test/clip.mp4"
    calls = serve_card_videos(monkeypatch=monkeypatch)

    message, _ = await expand(cog_type=cog_type, outcome=post(image_urls=[], video_urls=[clip]))

    payload = expansion_payload(message=message)
    uploads = _uploads(payload=payload)
    components = expansion_components(message=message)
    assert list(uploads.keys()) == ["video_0.mp4"]
    assert uploads["video_0.mp4"].rstrip(b"\0") == clip.encode()
    assert component_media_urls(components=components) == ["attachment://video_0.mp4"]
    assert all(
        label != "🎬 觀看影片 ↗" for label, _url in component_link_buttons(components=components)
    )
    assert "另有" not in "\n".join(component_texts(components=components))
    assert not calls[0]["filepath"].exists()
    assert message.reactions == [LINK_SOURCE_EMOJIS[cog_type.SOURCE]]


@video_cards
async def test_multi_video_post_attaches_all_clips_and_omits_footer_video_count(
    cog_type: _CogType, post: _PostFactory, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Every delivered video attaches in post order with no redundant video count in the footer."""
    clips = [f"https://cdn.test/{index}.mp4" for index in range(3)]
    serve_card_videos(monkeypatch=monkeypatch)

    message, _ = await expand(cog_type=cog_type, outcome=post(image_urls=[], video_urls=clips))

    payload = expansion_payload(message=message)
    uploads = _uploads(payload=payload)
    components = expansion_components(message=message)
    assert [uploads[f"video_{index}.mp4"].rstrip(b"\0") for index in range(3)] == [
        clip.encode() for clip in clips
    ]
    assert component_media_urls(components=components) == [
        f"attachment://video_{index}.mp4" for index in range(3)
    ]
    assert all(
        label != "🎬 觀看影片 ↗" for label, _url in component_link_buttons(components=components)
    )
    assert "部影片" not in "\n".join(component_texts(components=components))


@video_cards
async def test_oversize_video_falls_back_to_link_and_logs_info(
    cog_type: _CogType, post: _PostFactory, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An oversize clip degrades to a watch Link Button at `info` with no traceback."""
    clip = "https://cdn.test/huge.mp4"
    serve_card_videos(monkeypatch=monkeypatch, oversize=frozenset({clip}))
    infos = capture_logs(monkeypatch=monkeypatch, level="info")

    message, _ = await expand(cog_type=cog_type, outcome=post(image_urls=[], video_urls=[clip]))

    payload = expansion_payload(message=message)
    components = expansion_components(message=message)
    assert _uploads(payload=payload) == {}
    assert any(
        label == "🎬 觀看影片 ↗" for label, _url in component_link_buttons(components=components)
    )
    assert message.reactions == [LINK_SOURCE_EMOJIS[cog_type.SOURCE]]
    assert any("byte cap" in msg and "_exc_info" not in fields for msg, fields in infos)


@video_cards
async def test_partial_video_failure_delivers_succeeded_clip_and_counts_remaining(
    cog_type: _CogType, post: _PostFactory, monkeypatch: pytest.MonkeyPatch
) -> None:
    """One working clip attaches while two failed clips yield a watch button plus `另有 1 部影片`."""
    clips = [f"https://cdn.test/{index}.mp4" for index in range(3)]
    serve_card_videos(
        monkeypatch=monkeypatch, refused=frozenset({clips[1]}), oversize=frozenset({clips[2]})
    )

    message, _ = await expand(cog_type=cog_type, outcome=post(image_urls=[], video_urls=clips))

    payload = expansion_payload(message=message)
    uploads = _uploads(payload=payload)
    components = expansion_components(message=message)
    buttons = component_link_buttons(components=components)
    assert list(uploads.keys()) == ["video_0.mp4"]
    expected_link = clips[1] if cog_type is TwitterCogs else SAMPLE_POST_URLS[cog_type.SOURCE]
    assert ("🎬 觀看影片 ↗", expected_link) in buttons
    assert all(url != clips[0] for _label, url in buttons)
    assert omitted_videos_note(count=1) in "\n".join(component_texts(components=components))


@video_cards
async def test_oversize_video_is_hosted_when_media_hosting_is_available(
    cog_type: _CogType, post: _PostFactory, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """With media hosting active, download cap rises to 100 MiB and oversize clips publish Link Buttons."""
    clip = "https://cdn.test/big.mp4"
    guild_limit = 2 * 1024 * 1024
    calls = serve_card_videos(monkeypatch=monkeypatch, size=guild_limit + 512)

    message = await _expand_with_cog(
        cog_type=cog_type,
        outcome=post(image_urls=[], video_urls=[clip]),
        filesize_limit=guild_limit,
        serve_dir=tmp_path,
    )

    payload = expansion_payload(message=message)
    components = expansion_components(message=message)
    assert calls[0]["max_bytes"] == cog_type.VIDEO_DOWNLOAD_MAX_BYTES
    assert _uploads(payload=payload) == {}
    hosted = [
        url
        for label, url in component_link_buttons(components=components)
        if label == "🎬 觀看影片 ↗"
    ]
    assert len(hosted) == 1
    assert hosted[0].startswith("https://media.test/")
    assert hosted[0].endswith(".mp4")


@video_cards
async def test_without_media_hosting_download_cap_matches_native_upload_room(
    cog_type: _CogType, post: _PostFactory, monkeypatch: pytest.MonkeyPatch
) -> None:
    """When hosting is off, never download more than the guild's native attachment room."""
    clip = "https://cdn.test/fit.mp4"
    guild_limit = 8 * 1024 * 1024
    calls = serve_card_videos(monkeypatch=monkeypatch)

    await _expand_with_cog(
        cog_type=cog_type,
        outcome=post(image_urls=[], video_urls=[clip]),
        filesize_limit=guild_limit,
    )

    assert calls[0]["max_bytes"] == guild_limit - MEDIA_ENVELOPE_MARGIN


@video_cards
async def test_channel_refusing_uploads_without_hosting_skips_video_download(
    cog_type: _CogType, post: _PostFactory, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Without upload permission or hosting, nothing is downloaded and a watch button remains."""
    calls = serve_card_videos(monkeypatch=monkeypatch)
    monkeypatch.setattr(
        "discordbot.utils.expansion_cog.target_allows_file_uploads", lambda target: False
    )
    monkeypatch.setattr(
        "discordbot.utils.discord_embeds.target_allows_file_uploads", lambda target: False
    )

    message, _ = await expand(
        cog_type=cog_type, outcome=post(image_urls=[], video_urls=["https://cdn.test/clip.mp4"])
    )

    payload = expansion_payload(message=message)
    components = expansion_components(message=message)
    assert calls == []
    assert payload.get("files", []) == []
    assert any(
        label == "🎬 觀看影片 ↗" for label, _url in component_link_buttons(components=components)
    )


@video_cards
async def test_channel_refusing_uploads_with_hosting_hosts_video_without_attaching(
    cog_type: _CogType, post: _PostFactory, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Without Attach Files permission, an enabled media host still delivers the clip by Link Button."""
    serve_card_videos(monkeypatch=monkeypatch)
    monkeypatch.setattr(
        "discordbot.utils.expansion_cog.target_allows_file_uploads", lambda target: False
    )
    monkeypatch.setattr(
        "discordbot.utils.discord_embeds.target_allows_file_uploads", lambda target: False
    )

    message = await _expand_with_cog(
        cog_type=cog_type,
        outcome=post(image_urls=[], video_urls=["https://cdn.test/clip.mp4"]),
        serve_dir=tmp_path,
    )

    payload = expansion_payload(message=message)
    components = expansion_components(message=message)
    assert payload.get("files", []) == []
    hosted = [
        url
        for label, url in component_link_buttons(components=components)
        if label == "🎬 觀看影片 ↗"
    ]
    assert len(hosted) == 1
    assert hosted[0].startswith("https://media.test/")


@video_cards
async def test_more_than_ten_videos_caps_downloads_and_shows_clamped_notice(
    cog_type: _CogType, post: _PostFactory, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Past Discord's ten-attachment ceiling, trailing videos are skipped with a clamped notice."""
    clips = [f"https://cdn.test/{index}.mp4" for index in range(DISCORD_ATTACHMENT_LIMIT + 2)]
    calls = serve_card_videos(monkeypatch=monkeypatch)

    message, _ = await expand(cog_type=cog_type, outcome=post(image_urls=[], video_urls=clips))

    payload = expansion_payload(message=message)
    components = expansion_components(message=message)
    full_text = "\n".join(component_texts(components=components))
    assert len(calls) == DISCORD_ATTACHMENT_LIMIT
    assert len(payload.get("files", [])) == DISCORD_ATTACHMENT_LIMIT
    assert "已省略 2 部影片" in full_text
    assert all(
        label != "🎬 觀看影片 ↗" for label, _url in component_link_buttons(components=components)
    )


@video_cards
async def test_mixed_photo_and_video_post_uploads_both_within_shared_budget(
    cog_type: _CogType, post: _PostFactory, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Card image upload shares attachment slots and byte room cleanly with target videos."""
    images = [f"https://cdn.test/{index}.jpg" for index in range(2)]
    clips = [f"https://cdn.test/{index}.mp4" for index in range(2)]
    serve_card_images(monkeypatch=monkeypatch)
    serve_card_videos(monkeypatch=monkeypatch)

    message, _ = await expand(cog_type=cog_type, outcome=post(image_urls=images, video_urls=clips))

    payload = expansion_payload(message=message)
    uploads = _uploads(payload=payload)
    components = expansion_components(message=message)
    assert {"video_0.mp4", "video_1.mp4"} < set(uploads)
    assert len(uploads) == 4
    assert all(
        url.startswith("attachment://") for url in component_media_urls(components=components)
    )
    assert all(
        label != "🎬 觀看影片 ↗" for label, _url in component_link_buttons(components=components)
    )


@video_cards
async def test_card_images_stay_linked_when_videos_consume_remaining_upload_room(
    cog_type: _CogType, post: _PostFactory, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`_attach_card_images` subtracts delivered video bytes so images never bust the message cap."""
    image = "https://cdn.test/0.jpg"
    clip = "https://cdn.test/0.mp4"
    serve_card_images(monkeypatch=monkeypatch, size=100)
    serve_card_videos(monkeypatch=monkeypatch, size=150)

    message = await _expand_with_cog(
        cog_type=cog_type,
        outcome=post(image_urls=[image], video_urls=[clip]),
        filesize_limit=MEDIA_ENVELOPE_MARGIN + 200,
    )

    payload = expansion_payload(message=message)
    components = expansion_components(message=message)
    assert list(_uploads(payload=payload).keys()) == ["video_0.mp4"]
    assert image in component_media_urls(components=components)


@video_cards
async def test_combined_video_overflow_drops_excess_and_falls_back_to_link(
    cog_type: _CogType, post: _PostFactory, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Two clips that fit alone but overflow combined with hosting off keep one clip and link the dropped one."""
    clips = ["https://cdn.test/0.mp4", "https://cdn.test/1.mp4"]
    serve_card_videos(monkeypatch=monkeypatch, sizes={clips[0]: 100, clips[1]: 150})

    message = await _expand_with_cog(
        cog_type=cog_type,
        outcome=post(image_urls=[], video_urls=clips),
        filesize_limit=MEDIA_ENVELOPE_MARGIN + 200,
    )

    payload = expansion_payload(message=message)
    uploads = _uploads(payload=payload)
    components = expansion_components(message=message)
    assert list(uploads.keys()) == ["video_0.mp4"]
    expected_link = clips[1] if cog_type is TwitterCogs else SAMPLE_POST_URLS[cog_type.SOURCE]
    assert ("🎬 觀看影片 ↗", expected_link) in component_link_buttons(components=components)
    assert "部影片" not in "\n".join(component_texts(components=components))


async def test_video_download_timeout_degrades_to_link_without_failing_post(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A stalled video download times out into the link fallback rather than failing the card."""
    cog, _ = stub_conversation_cog(
        cog_type=InstagramCogs,
        outcome=instagram_post(image_urls=[], video_urls=["https://cdn.test/slow.mp4"]),
    )

    async def stall(**kwargs: object) -> list[Path]:
        """Simulates a download exceeding `VIDEO_DOWNLOAD_TIMEOUT_SECONDS`."""
        del kwargs
        raise TimeoutError

    cog.__dict__["_download_videos"] = stall
    warns = capture_logs(monkeypatch=monkeypatch, level="warn")
    message = guild_message(content=SAMPLE_POST_URLS["instagram"])

    await cog.on_message(message=as_message(fake=message))

    payload = expansion_payload(message=message)
    components = expansion_components(message=message)
    assert _uploads(payload=payload) == {}
    assert any(
        label == "🎬 觀看影片 ↗" for label, _url in component_link_buttons(components=components)
    )
    assert message.reactions == [LINK_SOURCE_EMOJIS[cog.SOURCE]]
    assert any("timed out" in msg for msg, _ in warns)


async def test_download_videos_defaults_to_off_on_base_conversation_cog(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`DOWNLOAD_VIDEOS` stays opt-in so a subclass that leaves it unset keeps link-only cards."""

    class _OptOutConversationCog(ConversationExpansionCog[FacebookOutput, FacebookConversation]):
        SOURCE = FacebookCogs.SOURCE
        PLATFORM = FacebookCogs.PLATFORM
        POST_LINK = FacebookCogs.POST_LINK
        PLACEHOLDER_TEXT = FacebookCogs.PLACEHOLDER_TEXT
        READ_TIMEOUT_SECONDS = FacebookCogs.READ_TIMEOUT_SECONDS
        OPEN_LABEL = FacebookCogs.OPEN_LABEL
        FALLBACK_FOOTER = FacebookCogs.FALLBACK_FOOTER
        downloader_factory = FacebookCogs.downloader_factory

        def _footer_text(self, post: FacebookOutput, shown_images: int) -> str:
            del post, shown_images
            return ""

    calls = serve_card_videos(monkeypatch=monkeypatch)

    message, _ = await expand(
        cog_type=_OptOutConversationCog,
        outcome=facebook_post(image_urls=[], video_urls=["https://cdn.test/clip.mp4"]),
    )

    assert calls == []
    assert any(
        label == "🎬 觀看影片 ↗"
        for label, _url in component_link_buttons(components=expansion_components(message=message))
    )


def test_expansion_cog_init_upgrades_reply_db_for_pending_expansions(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Initializing any `ExpansionCog` migrates `reply.db` so `pending_expansion` exists."""
    (tmp_path / "alembic.ini").symlink_to(target=REPO_ROOT / "alembic.ini")
    (tmp_path / "migrations").symlink_to(target=REPO_ROOT / "migrations")
    monkeypatch.chdir(path=tmp_path)

    TwitterCogs(bot=stub_bot())

    db_path = tmp_path / "data" / "database" / "reply.db"
    assert db_path.is_file()
    with sqlite3.connect(database=db_path) as conn:
        tables = {row[0] for row in conn.execute("SELECT name FROM sqlite_master")}
    assert "pending_expansion" in tables


@every_card
async def test_delivered_expansion_records_usage_with_platform_source(
    cog_type: _CogType, post: _PostFactory
) -> None:
    """A delivered expansion records one `kind='expand'` row named after `self.SOURCE`."""
    message, _ = await expand(cog_type=cog_type, outcome=post())

    (record,) = await usage_records()
    assert (record.kind, record.name) == ("expand", cog_type.SOURCE)
    assert (record.user_id, record.user_name) == (message.author.id, message.author.name)
    assert message.guild is not None
    assert (record.guild_id, record.channel_id) == (message.guild.id, message.channel.id)


async def test_delivered_threads_and_douyin_expansions_record_usage() -> None:
    """Threads and Douyin expansions record `kind='expand'` with their own `SOURCE` names."""
    threads_cog = ThreadsCogs(bot=stub_bot())
    threads_url = SAMPLE_POST_URLS["threads"]
    threads_cog.__dict__["downloader_factory"] = ThreadsDownloaderStub(
        results=[ThreadsOutput(text="post body", url=threads_url)]
    ).factory
    threads_msg = guild_message(content=threads_url)
    await threads_cog.on_message(message=as_message(fake=threads_msg))

    douyin_cog = DouyinCogs(bot=stub_bot())
    douyin_cog.__dict__["downloader_factory"] = lambda output_folder: StubDouyinDownloader(
        output_folder=output_folder
    )
    douyin_msg = guild_message(content=SAMPLE_POST_URLS["douyin"])
    await douyin_cog.on_message(message=as_message(fake=douyin_msg))

    records = await usage_records()
    assert [(record.kind, record.name) for record in records] == [
        ("expand", "threads"),
        ("expand", "douyin"),
    ]


async def test_failed_unreadable_deleted_or_undelivered_expansion_records_no_usage() -> None:
    """Read errors, unreadable posts (`delivery is None`), deleted targets, and send failures record nothing."""
    # 1. Read failure
    cog, _ = stub_conversation_cog(cog_type=TwitterCogs, outcome=LinkRetryableError("503"))
    await cog.on_message(
        message=as_message(fake=guild_message(content=SAMPLE_POST_URLS["twitter"]))
    )

    # 2. Unreadable post (`build_delivery` returns None)
    cog, _ = stub_conversation_cog(
        cog_type=TwitterCogs, outcome=twitter_post(text="", image_urls=[])
    )
    await cog.on_message(
        message=as_message(fake=guild_message(content=SAMPLE_POST_URLS["twitter"]))
    )

    # 3. Source message deleted before delivery (NotFound on suppress)
    cog, _ = stub_conversation_cog(cog_type=TwitterCogs, outcome=twitter_post())
    deleted_message = guild_message(content=SAMPLE_POST_URLS["twitter"])

    async def vanish(**kwargs: object) -> None:
        del kwargs
        raise make_not_found()

    deleted_message.edit = vanish
    await cog.on_message(message=as_message(fake=deleted_message))

    # 4. Delivery failure (`placeholder.deliver` raises)
    cog, _ = stub_conversation_cog(cog_type=TwitterCogs, outcome=twitter_post())
    failed_delivery_message = guild_message(content=SAMPLE_POST_URLS["twitter"])
    original_reply = failed_delivery_message.reply

    async def reply_with_broken_edit(**kwargs: Unpack[DiscordPayload]) -> FakeDiscordMessage:
        placeholder = await original_reply(**kwargs)

        async def broken_edit(**edit_kwargs: object) -> None:
            del edit_kwargs
            raise make_server_error()

        placeholder.edit = broken_edit
        return placeholder

    failed_delivery_message.reply = reply_with_broken_edit
    await cog.on_message(message=as_message(fake=failed_delivery_message))

    assert await usage_records() == []


async def test_banned_user_link_expansion_is_silently_skipped_while_cooldown_still_expands() -> (
    None
):
    """Bot-banned users get silent link-expansion skips + audit rows; AI cooldown does not block."""
    await record_user_restriction(
        target_user_id=7101, kind="ban", source="operator", reason="全站封鎖", expires_at=None
    )
    await record_user_restriction(
        target_user_id=7102, kind="cooldown", source="operator", reason="只停 AI", expires_at=None
    )

    url = SAMPLE_POST_URLS["twitter"]
    cog, reader = stub_conversation_cog(cog_type=TwitterCogs, outcome=twitter_post())

    banned_msg = guild_message(content=url)
    banned_msg.author = FakeUser(user_id=7101, name="banned", display_name="Banned")
    await cog.on_message(message=as_message(fake=banned_msg))
    assert banned_msg.replies == []
    assert banned_msg.reactions == []
    assert reader.seen == []

    async with open_reply_session() as session:
        denials = list((await session.execute(select(AccessDenialRow))).scalars())
    assert len(denials) == 1
    assert (
        denials[0].user_id,
        denials[0].restriction,
        denials[0].surface,
        denials[0].notice_sent,
        denials[0].content,
    ) == (7101, "ban", "link_expand", "suppressed", url)

    cooled_msg = guild_message(content=url)
    cooled_msg.author = FakeUser(user_id=7102, name="cooled", display_name="Cooled")
    await cog.on_message(message=as_message(fake=cooled_msg))
    assert reader.seen == [url]
    assert len(cooled_msg.replies) == 1
    assert cooled_msg.reactions == [LINK_SOURCE_EMOJIS[cog.SOURCE]]
