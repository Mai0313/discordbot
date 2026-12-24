"""Tests for the cog that auto-expands Xiaohongshu / RedNote links pasted into a channel.

The downloader is stubbed at `downloader_factory`, so nothing here touches the network or the
parser: what these cover is the cog's own decisions — card layout, counters, short links, video
download and permanent-URL fallback.
"""

from types import SimpleNamespace

import pytest
from nextcord.components import Container

from discordbot.utils import expansion_cog as expansion_cog_module
from discordbot.typings.emojis import XIAOHONGSHU_EMOJI
from discordbot.utils.link_errors import LinkRetryableError
from discordbot.utils.expansion_cog import (
    POST_CARD_MAX_IMAGES,
    DISCORD_V2_TEXT_LIMIT,
    AUTO_EXPAND_DISABLE_HINT,
    DISCORD_V2_COMPONENT_LIMIT,
    v2_text_length,
    v2_component_count,
    omitted_images_note,
)
from discordbot.cogs.parse_xiaohongshu.cog import XiaohongshuCogs
from discordbot.services.platforms.xiaohongshu import XiaohongshuConversation

from tests.helpers.link_sources import (
    XIAOHONGSHU_URL,
    expand,
    component_texts,
    xiaohongshu_post,
    serve_card_videos,
    component_media_urls,
    component_thumbnails,
    expansion_components,
    component_link_buttons,
)
from tests.helpers.discord_mocks import expansion_payload
from tests.helpers.logfire_capture import capture_levels


async def test_a_pasted_link_is_expanded_into_a_card() -> None:
    """The ordinary case: frameless 3B Components V2 note carrying text, author, avatar, and link button."""
    message, stub = await expand(cog_type=XiaohongshuCogs, outcome=xiaohongshu_post())

    assert stub.seen == [XIAOHONGSHU_URL]
    assert message.suppressed
    components = expansion_components(message=message)
    assert not isinstance(components[0], Container)
    texts = component_texts(components=components)
    assert "舔舔舔" in texts[0]
    assert "post body" in texts[0]
    assert component_thumbnails(components=components) == [
        "https://sns-avatar-qc.xhscdn.com/avatar.jpg"
    ]
    assert ("在小紅書開啟 ↗", XIAOHONGSHU_URL) in component_link_buttons(components=components)
    assert v2_text_length(components=components) <= DISCORD_V2_TEXT_LIMIT
    assert v2_component_count(components=components) <= DISCORD_V2_COMPONENT_LIMIT
    assert message.reactions == [XIAOHONGSHU_EMOJI]


async def test_a_short_link_triggers_expansion() -> None:
    """`xhslink.com` short links are accepted and forwarded to the downloader."""
    short_url = "http://xhslink.com/o/19JtMClTMSA"
    message, stub = await expand(
        cog_type=XiaohongshuCogs, outcome=xiaohongshu_post(), content=f"看這篇 {short_url}"
    )

    assert stub.seen == [short_url]
    assert message.reactions == [XIAOHONGSHU_EMOJI]


async def test_the_footer_carries_positive_counters_and_omitted_images() -> None:
    """Likes, bookmarks, comments, and omitted image counts render in the footer."""
    message, _ = await expand(
        cog_type=XiaohongshuCogs,
        outcome=xiaohongshu_post(
            image_urls=[
                f"https://sns-webpic-qc.xhscdn.com/{n}.jpg"
                for n in range(POST_CARD_MAX_IMAGES + 2)
            ]
        ),
    )

    footer = component_texts(components=expansion_components(message=message))[-1]
    assert "❤️ 8,923" in footer
    assert "⭐ 773" in footer
    assert "💬 190" in footer
    assert omitted_images_note(count=2) in footer


async def test_zero_counters_fall_back_to_platform_footer() -> None:
    """A note with zero engagement counts falls back to the concise platform label."""
    message, _ = await expand(
        cog_type=XiaohongshuCogs,
        outcome=xiaohongshu_post(like_count=0, collected_count=0, comment_count=0),
    )

    footer = component_texts(components=expansion_components(message=message))[-1]
    assert footer == f"-# 小紅書\n-# {AUTO_EXPAND_DISABLE_HINT}"


async def test_a_video_note_downloads_mp4_into_media_gallery_and_omits_video_button(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Direct MP4 streams attach natively in `MediaGallery` with no redundant fallback video button."""
    clip = "https://sns-video-bd.xhscdn.com/stream/clip.mp4?sign=EXPIRING"
    serve_card_videos(monkeypatch=monkeypatch)

    message, _ = await expand(
        cog_type=XiaohongshuCogs,
        outcome=xiaohongshu_post(note_type="video", image_urls=[], video_urls=[clip]),
    )

    payload = expansion_payload(message=message)
    components = expansion_components(message=message)
    assert [file.filename for file in payload.get("files", [])] == ["video_0.mp4"]
    assert component_media_urls(components=components) == ["attachment://video_0.mp4"]
    assert all(
        "觀看影片" not in label for label, _url in component_link_buttons(components=components)
    )


async def test_an_oversize_video_falls_back_to_canonical_note_url_never_cdn(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """When video download is skipped or oversize, the fallback button points at canonical `post.url`."""
    clip = "https://sns-video-bd.xhscdn.com/stream/huge.mp4?sign=EXPIRING"
    serve_card_videos(monkeypatch=monkeypatch, oversize=frozenset({clip}))

    message, _ = await expand(
        cog_type=XiaohongshuCogs,
        outcome=xiaohongshu_post(note_type="video", image_urls=[], video_urls=[clip]),
    )

    payload = expansion_payload(message=message)
    components = expansion_components(message=message)
    buttons = component_link_buttons(components=components)
    all_text = "\n".join(component_texts(components=components))
    assert payload.get("files", []) == []
    assert clip not in all_text
    assert all(url != clip for _label, url in buttons)
    assert ("🎬 觀看影片 ↗", XIAOHONGSHU_URL) in buttons


async def test_expansion_logs_and_denial_audits_strip_xsec_token_and_sharer_params(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`XiaohongshuCogs` keeps raw `xsec_token` for reading while redacting query params from logs."""
    secret_url = f"{XIAOHONGSHU_URL}?xsec_token=SECRET_XSEC=&shareRedId=SHARER_999&source=webshare"

    # 1. Read failure: raw URL reaches `read`, redacted URL lands in logs.
    logs = capture_levels(monkeypatch=monkeypatch, levels=("info", "warn", "error"))
    _, stub = await expand(
        cog_type=XiaohongshuCogs, outcome=LinkRetryableError("captcha"), content=secret_url
    )
    assert stub.seen == [secret_url]
    assert logs
    assert all(
        fields.get("url") == XIAOHONGSHU_URL for _lvl, _msg, fields in logs if "url" in fields
    )
    assert "SECRET_XSEC" not in str(logs)
    assert "SHARER_999" not in str(logs)

    # 2. Unreadable note + oversize video fallback: redacted URL in logs.
    logs = capture_levels(monkeypatch=monkeypatch, levels=("info", "warn", "error"))
    await expand(cog_type=XiaohongshuCogs, outcome=XiaohongshuConversation(), content=secret_url)
    assert logs
    assert "SECRET_XSEC" not in str(logs)
    assert "SHARER_999" not in str(logs)

    clip = "https://sns-video-bd.xhscdn.com/stream/huge.mp4?sign=EXPIRING"
    serve_card_videos(monkeypatch=monkeypatch, oversize=frozenset({clip}))
    logs = capture_levels(monkeypatch=monkeypatch, levels=("info", "warn", "error"))
    await expand(
        cog_type=XiaohongshuCogs,
        outcome=xiaohongshu_post(note_type="video", image_urls=[], video_urls=[clip]),
        content=secret_url,
    )
    assert logs
    assert "SECRET_XSEC" not in str(logs)
    assert "SHARER_999" not in str(logs)

    # 3. Banned user audit: neither logfire nor `record_access_denial.content` leaks tokens.
    recorded: list[dict[str, object]] = []

    async def fake_ban_denial(user_id: int) -> object:
        del user_id
        return SimpleNamespace(kind="ban", remaining_seconds=None)

    async def fake_record_denial(**kwargs: object) -> None:
        recorded.append(dict(kwargs))

    monkeypatch.setattr(
        target=expansion_cog_module, name="check_bot_ban_denial", value=fake_ban_denial
    )
    monkeypatch.setattr(
        target=expansion_cog_module, name="record_access_denial", value=fake_record_denial
    )
    logs = capture_levels(monkeypatch=monkeypatch, levels=("info", "warn", "error"))
    await expand(cog_type=XiaohongshuCogs, outcome=xiaohongshu_post(), content=secret_url)
    assert len(recorded) == 1
    assert recorded[0]["content"] == XIAOHONGSHU_URL
    assert "SECRET_XSEC" not in str(logs)
    assert "SHARER_999" not in str(logs)
