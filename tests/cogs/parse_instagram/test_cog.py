"""Tests for the cog that auto-expands Instagram links pasted into a channel.

The downloader is stubbed at `downloader_factory`, so nothing here touches the network or the
parser: what these cover is the cog's own decisions — when it fires, what it renders, and what
a reader sees when the post cannot be read.
"""

import re

import pytest
from nextcord.components import Container

from discordbot.utils.expansion_cog import (
    POST_CARD_MAX_IMAGES,
    DISCORD_V2_TEXT_LIMIT,
    DISCORD_V2_COMPONENT_LIMIT,
    v2_text_length,
    v2_component_count,
    omitted_images_note,
)
from discordbot.cogs.parse_instagram.cog import InstagramCogs
from discordbot.utils.expansion_placeholder import EXPANSION_DONE_EMOJI
from discordbot.services.platforms.instagram import InstagramOutput

from tests.helpers.link_sources import (
    INSTAGRAM_URL,
    expand,
    instagram_post,
    component_texts,
    nested_containers,
    serve_card_videos,
    component_media_urls,
    component_thumbnails,
    expansion_components,
    component_link_buttons,
)
from tests.helpers.discord_mocks import expansion_payload


async def test_a_pasted_link_is_expanded_into_a_card() -> None:
    """The ordinary case: frameless 3B Components V2 post carrying caption, author, avatar, and link button."""
    message, stub = await expand(cog_type=InstagramCogs, outcome=instagram_post())

    assert stub.seen == [INSTAGRAM_URL]
    assert message.suppressed
    components = expansion_components(message=message)
    assert not isinstance(components[0], Container)
    texts = component_texts(components=components)
    assert "post body" in texts[0]
    assert component_thumbnails(components=components) == ["https://instagram.example/avatar.jpg"]
    assert ("在 Instagram 開啟 ↗", INSTAGRAM_URL) in component_link_buttons(components=components)
    assert v2_text_length(components=components) <= DISCORD_V2_TEXT_LIMIT
    assert v2_component_count(components=components) <= DISCORD_V2_COMPONENT_LIMIT
    assert message.reactions[-1] == EXPANSION_DONE_EMOJI


async def test_the_author_line_carries_both_names() -> None:
    """Instagram identifies people by handle, but the display name is what a reader knows."""
    message, _ = await expand(cog_type=InstagramCogs, outcome=instagram_post())

    top = component_texts(components=expansion_components(message=message))[0]
    assert "晏凌" in top
    assert "c_cylynn" in top


async def test_a_post_without_a_display_name_falls_back_to_the_handle() -> None:
    """Not every account sets one, and a bare `@handle` is still a complete label."""
    message, _ = await expand(cog_type=InstagramCogs, outcome=instagram_post(author_full_name=""))

    top = component_texts(components=expansion_components(message=message))[0]
    assert "@c_cylynn" in top


async def test_the_footer_carries_the_counters() -> None:
    """Likes and comments are what Instagram reports; there is no share figure."""
    message, _ = await expand(cog_type=InstagramCogs, outcome=instagram_post())

    footer = component_texts(components=expansion_components(message=message))[-1]
    assert "8,855" in footer
    assert "11" in footer


async def test_a_named_comment_links_to_its_own_permalink_under_its_handle() -> None:
    """A comment renders in a borderless `Container(accent_color=None)` with handle and `/c/` URL."""
    comment = InstagramOutput(
        comment_id="17946527169275440", text="the one linked", author_name="xiao_pang0704"
    )
    message, _ = await expand(
        cog_type=InstagramCogs,
        outcome=instagram_post(comments=[comment], selected_comment_id="17946527169275440"),
    )

    containers = nested_containers(components=expansion_components(message=message))
    assert len(containers) == 1
    assert containers[0].accent_color is None
    comment_text = "\n".join(component_texts(components=containers))
    assert "@xiao_pang0704" in comment_text
    assert f"{INSTAGRAM_URL}c/17946527169275440/" in comment_text
    assert "the one linked" in comment_text


async def test_a_comment_permalink_is_expanded_too() -> None:
    """The URL the user pastes is the comment's, and the cog reads the post behind it."""
    url = f"{INSTAGRAM_URL}c/17946527169275440/?img_index=1"
    message, stub = await expand(
        cog_type=InstagramCogs, outcome=instagram_post(), content=f"看這個 {url}"
    )

    assert stub.seen == [url]
    assert message.reactions[-1] == EXPANSION_DONE_EMOJI


async def test_the_video_link_points_at_the_post_not_the_expiring_cdn_url() -> None:
    """`video_versions[0].url` is signed and dies within days; the video button points at `post.url`."""
    clip = "https://instagram.example/clip.mp4?oe=DEADBEEF"
    message, _ = await expand(
        cog_type=InstagramCogs, outcome=instagram_post(image_urls=[], video_urls=[clip])
    )

    components = expansion_components(message=message)
    buttons = component_link_buttons(components=components)
    all_text = "\n".join(component_texts(components=components))
    assert clip not in all_text
    assert all(url != clip for _label, url in buttons)
    assert ("🎬 觀看影片 ↗", INSTAGRAM_URL) in buttons


async def test_a_mixed_carousel_counts_the_videos_nothing_linked() -> None:
    """Counting images alone reported four clips as nothing at all."""
    message, _ = await expand(
        cog_type=InstagramCogs,
        outcome=instagram_post(
            image_urls=[
                f"https://instagram.example/{n}.jpg" for n in range(POST_CARD_MAX_IMAGES + 1)
            ],
            video_urls=[f"https://instagram.example/{n}.mp4" for n in range(5)],
        ),
    )

    footer = component_texts(components=expansion_components(message=message))[-1]
    assert omitted_images_note(count=1) in footer
    # Four clips go unlinked; the image note is taken out first, since it counts one.
    assert "4" in re.findall(r"\d[\d,]*", footer.replace(omitted_images_note(count=1), ""))


async def test_a_post_whose_author_hid_its_likes_shows_no_like_count() -> None:
    """Instagram serves `-1` there rather than omitting the field."""
    message, _ = await expand(cog_type=InstagramCogs, outcome=instagram_post(like_count=-1))

    footer = component_texts(components=expansion_components(message=message))[-1]
    assert "-1" not in footer
    assert "11" in footer


async def test_an_author_with_only_a_display_name_still_gets_a_line() -> None:
    """Dropping the line entirely would read as an anonymous post."""
    message, _ = await expand(
        cog_type=InstagramCogs, outcome=instagram_post(author_name="", author_full_name="晏凌")
    )

    top = component_texts(components=expansion_components(message=message))[0]
    assert "**晏凌**" in top


async def test_a_reel_downloads_with_instagram_referer_and_omits_video_button(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Instagram CDN fetches carry `Referer: https://www.instagram.com/` and render in `MediaGallery`."""
    clip = "https://instagram.example/reel.mp4?oe=DEADBEEF"
    calls = serve_card_videos(monkeypatch=monkeypatch)

    message, _ = await expand(
        cog_type=InstagramCogs, outcome=instagram_post(image_urls=[], video_urls=[clip])
    )

    payload = expansion_payload(message=message)
    components = expansion_components(message=message)
    assert calls[0]["headers"]["Referer"] == "https://www.instagram.com/"
    assert "User-Agent" in calls[0]["headers"]
    assert [file.filename for file in payload.get("files", [])] == ["video_0.mp4"]
    assert component_media_urls(components=components) == ["attachment://video_0.mp4"]
    assert all(
        "觀看影片" not in label for label, _url in component_link_buttons(components=components)
    )


async def test_an_oversize_instagram_reel_falls_back_to_permanent_post_url(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An oversize fallback still points at the permanent post URL, never an expiring CDN link."""
    clip = "https://instagram.example/huge.mp4?oe=DEADBEEF"
    serve_card_videos(monkeypatch=monkeypatch, oversize=frozenset({clip}))

    message, _ = await expand(
        cog_type=InstagramCogs, outcome=instagram_post(image_urls=[], video_urls=[clip])
    )

    payload = expansion_payload(message=message)
    components = expansion_components(message=message)
    buttons = component_link_buttons(components=components)
    assert payload.get("files", []) == []
    assert all(url != clip for _label, url in buttons)
    assert ("🎬 觀看影片 ↗", INSTAGRAM_URL) in buttons
