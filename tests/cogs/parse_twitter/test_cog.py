"""Tests for the cog that auto-expands Twitter links pasted into a channel.

The downloader is stubbed at `downloader_factory`, so nothing here touches the network or the
parser: what these cover is the cog's own decisions — when it fires, what it renders, and what a
reader sees when the post cannot be read.
"""

import re

import pytest
from nextcord.components import Container, Separator

from discordbot.utils.expansion_cog import (
    TRUNCATION_NOTICE,
    DISCORD_V2_TEXT_LIMIT,
    DISCORD_V2_COMPONENT_LIMIT,
    v2_text_length,
    omitted_posts_note,
    v2_component_count,
)
from discordbot.cogs.parse_twitter.cog import _PARENT_PREFIX, _TRUNCATED_NOTICE, TwitterCogs
from discordbot.services.platforms.twitter import (
    TwitterOutput,
    TwitterDownloader,
    TwitterConversation,
)
from discordbot.utils.expansion_placeholder import EXPANSION_DONE_EMOJI

from tests.helpers.link_sources import (
    TWITTER_URL,
    expand,
    twitter_post,
    twitter_output,
    component_texts,
    nested_containers,
    serve_card_images,
    serve_card_videos,
    component_media_urls,
    component_thumbnails,
    expansion_components,
    component_link_buttons,
)
from tests.helpers.discord_mocks import stub_bot, expansion_payload


async def test_a_pasted_link_is_expanded_into_a_card() -> None:
    """The floor: a link becomes a frameless 3B V2 card, and the source message is marked done."""
    message, _ = await expand(cog_type=TwitterCogs, outcome=twitter_post())
    components = expansion_components(message=message)

    assert not isinstance(components[0], Container)
    texts = component_texts(components=components)
    assert "post body" in texts[0]
    assert "@Dbacks" in texts[0]
    assert ("在 X 開啟 ↗", TWITTER_URL) in component_link_buttons(components=components)
    assert v2_text_length(components=components) <= DISCORD_V2_TEXT_LIMIT
    assert v2_component_count(components=components) <= DISCORD_V2_COMPONENT_LIMIT
    assert EXPANSION_DONE_EMOJI in message.reactions


async def test_author_avatar_renders_top_right_thumbnail_only_when_present() -> None:
    """3B rule: valid avatar URL renders a top-right Thumbnail; missing avatar renders plain TextDisplay."""
    with_avatar, _ = await expand(
        cog_type=TwitterCogs,
        outcome=twitter_post(image_urls=[], author_icon_url="https://pbs.twimg.com/avatar.jpg"),
    )
    without_avatar, _ = await expand(
        cog_type=TwitterCogs, outcome=twitter_post(image_urls=[], author_icon_url="")
    )

    assert component_thumbnails(components=expansion_components(message=with_avatar)) == [
        "https://pbs.twimg.com/avatar.jpg"
    ]
    assert component_thumbnails(components=expansion_components(message=without_avatar)) == []


def test_the_cards_reader_skips_the_replies() -> None:
    """The card shows none, and without them a short first post never waits on FxTwitter."""
    reader = TwitterCogs(bot=stub_bot()).downloader_factory()

    assert isinstance(reader, TwitterDownloader)
    assert reader.read_replies is False


async def test_the_footer_carries_the_counters_and_nothing_about_the_replies() -> None:
    """The card shows no replies on Threads either, so the count stands alone as it does there."""
    message, _ = await expand(cog_type=TwitterCogs, outcome=twitter_post(image_urls=[]))
    footer = component_texts(components=expansion_components(message=message))[-1]
    quiet, _ = await expand(
        cog_type=TwitterCogs, outcome=twitter_post(image_urls=[], comment_count=0)
    )
    quiet_footer = component_texts(components=expansion_components(message=quiet))[-1]

    assert "125" in footer
    assert "540" in footer
    assert footer.replace("540", "0") == quiet_footer


async def test_a_video_post_shows_its_poster_and_a_link() -> None:
    """Nothing is downloaded here, so the frame stands in for the clip and the clip is a Link Button."""
    message, _ = await expand(
        cog_type=TwitterCogs,
        outcome=twitter_post(
            image_urls=[],
            video_urls=["https://video.twimg.com/a/1280.mp4"],
            video_poster_urls=["https://pbs.twimg.com/amplify_video_thumb/p.jpg"],
        ),
    )
    components = expansion_components(message=message)

    assert component_media_urls(components=components) == [
        "https://pbs.twimg.com/amplify_video_thumb/p.jpg"
    ]
    assert ("🎬 觀看影片 ↗", "https://video.twimg.com/a/1280.mp4") in component_link_buttons(
        components=components
    )


async def test_a_still_wins_the_preview_over_a_video_poster() -> None:
    """A post carrying both is showing the picture it chose, not the frame we fell back to."""
    message, _ = await expand(
        cog_type=TwitterCogs,
        outcome=twitter_post(
            image_urls=["https://pbs.twimg.com/media/a.jpg"],
            video_urls=["https://video.twimg.com/a/1280.mp4"],
            video_poster_urls=["https://pbs.twimg.com/amplify_video_thumb/p.jpg"],
        ),
    )

    assert component_media_urls(components=expansion_components(message=message)) == [
        "https://pbs.twimg.com/media/a.jpg"
    ]


async def test_a_post_counts_the_videos_nothing_linked() -> None:
    """Only the first undelivered video gets a Link Button, so the rest are counted in the footer."""
    message, _ = await expand(
        cog_type=TwitterCogs,
        outcome=twitter_post(
            image_urls=[],
            video_urls=["https://video.twimg.com/a/1.mp4", "https://video.twimg.com/a/2.mp4"],
        ),
    )

    components = expansion_components(message=message)
    assert ("🎬 觀看影片 ↗", "https://video.twimg.com/a/1.mp4") in component_link_buttons(
        components=components
    )
    footer = component_texts(components=components)[-1]
    assert "1" in re.findall(r"\d[\d,]*", footer)


async def test_a_truncated_post_says_so_on_the_card() -> None:
    """Twitter marks the cut in no way at all, so a quiet card passes a fragment off as the post."""
    message, _ = await expand(
        cog_type=TwitterCogs, outcome=twitter_post(image_urls=[], is_truncated=True)
    )
    body_text = component_texts(components=expansion_components(message=message))[0]

    assert _TRUNCATED_NOTICE in body_text


async def test_an_ordinary_post_does_not_claim_to_be_cut() -> None:
    """The notice rides on a flag, so its absence has to be silent."""
    message, _ = await expand(cog_type=TwitterCogs, outcome=twitter_post(image_urls=[]))
    body_text = component_texts(components=expansion_components(message=message))[0]

    assert _TRUNCATED_NOTICE not in body_text


async def test_the_post_it_replies_to_gets_its_own_block_before_it() -> None:
    """Reading order: parent preface separated cleanly above the frameless target post."""
    parent = twitter_output(text="Feel good.", url="https://x.com/Dbacks/status/1", image_urls=[])
    message, _ = await expand(
        cog_type=TwitterCogs,
        outcome=TwitterConversation(chain=[parent, twitter_output(image_urls=[])]),
    )
    components = expansion_components(message=message)
    texts = component_texts(components=components)

    assert _PARENT_PREFIX in texts[0]
    assert "Feel good." in texts[0]
    assert "https://x.com/Dbacks/status/1" in texts[0]
    assert any(isinstance(component, Separator) for component in components)
    assert "post body" in texts[1]


def _ancestor(index: int, **overrides: object) -> TwitterOutput:
    """A post above the linked one, with its own URL."""
    fields: dict[str, object] = {
        "text": f"ancestor {index}",
        "url": f"https://x.com/a/status/{index}",
        "image_urls": [],
    }
    fields.update(overrides)
    return twitter_output(**fields)


async def test_the_whole_thread_reads_oldest_first_and_only_the_parent_is_headed() -> None:
    """The card shows the thread oldest-first, marking only the immediate parent as a reply."""
    chain = [_ancestor(index=index) for index in range(3)]
    message, _ = await expand(
        cog_type=TwitterCogs,
        outcome=TwitterConversation(chain=[*chain, twitter_output(image_urls=[])]),
    )
    texts = component_texts(components=expansion_components(message=message))

    assert [f"https://x.com/a/status/{index}" in texts[index] for index in range(3)] == [
        True,
        True,
        True,
    ]
    assert [_PARENT_PREFIX in text for text in texts[:4]] == [False, False, True, False]


async def test_a_post_above_carries_its_first_picture_or_its_clip() -> None:
    """A reply on Twitter is often a picture and little else, so an ancestor carries its preview."""
    still = _ancestor(index=1, image_urls=["https://pbs.twimg.com/media/a.jpg", "https://b"])
    clip = _ancestor(
        index=2,
        video_urls=["https://video.twimg.com/c.mp4"],
        video_poster_urls=["https://pbs.twimg.com/thumb.jpg"],
    )
    message, _ = await expand(
        cog_type=TwitterCogs,
        outcome=TwitterConversation(chain=[still, clip, twitter_output(image_urls=[])]),
    )
    components = expansion_components(message=message)
    texts = component_texts(components=components)

    assert component_media_urls(components=components) == [
        "https://pbs.twimg.com/media/a.jpg",
        "https://pbs.twimg.com/thumb.jpg",
    ]
    assert "https://video.twimg.com/c.mp4" in texts[1]


async def test_a_thread_past_component_limit_keeps_its_nearest_posts() -> None:
    """Target media and quote come first; ancestors past Discord's 40-component cap are counted."""
    chain = [_ancestor(index=index) for index in range(20)]
    quoted = twitter_output(text="quoted", url="https://x.com/q/status/9", image_urls=[])
    images = [f"https://pbs.twimg.com/media/{index}.jpg" for index in range(4)]
    message, _ = await expand(
        cog_type=TwitterCogs,
        outcome=TwitterConversation(
            chain=[*chain, twitter_output(image_urls=images, quoted=quoted)]
        ),
    )
    components = expansion_components(message=message)
    full_text = "\n".join(component_texts(components=components))

    assert v2_component_count(components=components) <= DISCORD_V2_COMPONENT_LIMIT
    assert v2_text_length(components=components) <= DISCORD_V2_TEXT_LIMIT
    assert "[原文](https://x.com/a/status/19)" in full_text
    assert "[原文](https://x.com/a/status/0)" not in full_text
    kept = sum(1 for post in chain if f"[原文]({post.url})" in full_text)
    assert kept < len(chain)
    assert omitted_posts_note(count=len(chain) - kept) in full_text


async def test_a_deep_thread_of_long_posts_fits_one_message() -> None:
    """Nine long ancestors with clips beside a long post stay strictly inside the 4,000-char V2 cap."""
    chain = [
        _ancestor(
            index=index,
            text="p" * 3000,
            video_urls=[f"https://video.twimg.com/{index}/" + "v" * 60 + ".mp4"],
        )
        for index in range(9)
    ]
    message, _ = await expand(
        cog_type=TwitterCogs,
        outcome=TwitterConversation(
            chain=[*chain, twitter_output(text="t" * 5000, image_urls=[])]
        ),
    )
    components = expansion_components(message=message)
    texts = component_texts(components=components)

    assert v2_text_length(components=components) <= DISCORD_V2_TEXT_LIMIT
    assert v2_component_count(components=components) <= DISCORD_V2_COMPONENT_LIMIT
    # Nine cards' reserve would exceed the whole message; the linked post must keep its words.
    assert any("t" * 1000 in text for text in texts)


@pytest.mark.parametrize(
    argnames="ancestor_count", argvalues=[14, 15], ids=["14-ancestors", "15-ancestors"]
)
async def test_a_deep_thread_with_video_hints_and_quote_stays_under_v2_limits(
    ancestor_count: int,
) -> None:
    """Many video-carrying ancestors plus a long target and quote drop far ancestors before 4,000."""
    chain = [
        _ancestor(
            index=index,
            text="p" * 1000,
            video_urls=[f"https://video.twimg.com/{index}/" + "v" * 80 + ".mp4"],
        )
        for index in range(ancestor_count)
    ]
    quoted = twitter_output(text="q" * 3000, url="https://x.com/OpenAI/status/99", image_urls=[])
    message, _ = await expand(
        cog_type=TwitterCogs,
        outcome=TwitterConversation(
            chain=[*chain, twitter_output(text="t" * 3000, image_urls=[], quoted=quoted)]
        ),
    )
    components = expansion_components(message=message)
    full_text = "\n".join(component_texts(components=components))

    assert v2_text_length(components=components) <= DISCORD_V2_TEXT_LIMIT
    assert v2_component_count(components=components) <= DISCORD_V2_COMPONENT_LIMIT
    assert f"[原文](https://x.com/a/status/{ancestor_count - 1})" in full_text
    assert "[原文](https://x.com/a/status/0)" not in full_text
    kept = sum(1 for post in chain if f"[原文]({post.url})" in full_text)
    assert kept < ancestor_count
    assert omitted_posts_note(count=ancestor_count - kept) in full_text
    containers = nested_containers(components=components)
    assert len(containers) == 1
    assert "https://x.com/OpenAI/status/99" in "\n".join(component_texts(components=containers))


async def test_a_quoted_post_renders_in_a_borderless_container() -> None:
    """Quoted tweets render inside a borderless Container distinct from the frameless target post."""
    quoted = twitter_output(text="quoted body", url="https://x.com/OpenAI/status/2", image_urls=[])
    message, _ = await expand(cog_type=TwitterCogs, outcome=twitter_post(quoted=quoted))
    components = expansion_components(message=message)
    containers = nested_containers(components=components)

    assert len(containers) == 1
    assert containers[0].accent_color is None
    quoted_text = "\n".join(component_texts(components=containers))
    assert "https://x.com/OpenAI/status/2" in quoted_text
    assert "quoted body" in quoted_text


async def test_a_long_post_and_its_two_context_cards_fit_one_message() -> None:
    """Discord counts every TextDisplay against ONE 4,000-char ceiling and rejects sends past it.

    A long post beside a parent and a quote trims its own body more than when shown alone so the
    whole thread still delivers cleanly in one V2 message.
    """
    parent = twitter_output(text="p" * 3000, url="https://x.com/Dbacks/status/1", image_urls=[])
    quoted = twitter_output(text="q" * 3000, url="https://x.com/OpenAI/status/2", image_urls=[])
    message, _ = await expand(
        cog_type=TwitterCogs,
        outcome=TwitterConversation(
            chain=[parent, twitter_output(text="t" * 5000, image_urls=[], quoted=quoted)]
        ),
    )
    components = expansion_components(message=message)
    alone = TwitterCogs(bot=stub_bot())._build_components(
        conversation=twitter_post(text="t" * 5000, image_urls=[])
    )

    assert v2_text_length(components=components) <= DISCORD_V2_TEXT_LIMIT
    assert v2_text_length(components=alone) <= DISCORD_V2_TEXT_LIMIT
    # Parent goes first, target sits second, quote sits third.
    target_text = component_texts(components=components)[1]
    alone_text = component_texts(components=alone)[0]
    assert len(target_text) < len(alone_text)


async def test_a_long_parent_under_a_short_post_stays_inside_the_v2_limit() -> None:
    """A lone parent past the V2 ceiling is clipped cleanly with `TRUNCATION_NOTICE`."""
    parent = twitter_output(text="p" * 5000, url="https://x.com/Dbacks/status/1", image_urls=[])
    message, _ = await expand(
        cog_type=TwitterCogs,
        outcome=TwitterConversation(chain=[parent, twitter_output(text="hi", image_urls=[])]),
    )
    components = expansion_components(message=message)
    parent_text = component_texts(components=components)[0]

    assert v2_text_length(components=components) <= DISCORD_V2_TEXT_LIMIT
    assert parent_text.endswith(TRUNCATION_NOTICE)


async def test_the_link_is_read_at_the_url_the_message_carried() -> None:
    """The tracking tail rides along rather than being stripped here: the parser owns that."""
    _message, stub = await expand(
        cog_type=TwitterCogs, outcome=twitter_post(), content=f"看這個 {TWITTER_URL}?s=46&t=abc"
    )

    assert stub.seen == [f"{TWITTER_URL}?s=46&t=abc"]


async def test_a_delivered_video_omits_its_redundant_poster_and_link(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """When the video attaches directly in MediaGallery, the poster frame would duplicate the player."""
    serve_card_videos(monkeypatch=monkeypatch)
    clip = "https://video.twimg.com/a/1280.mp4"
    poster = "https://pbs.twimg.com/amplify_video_thumb/p.jpg"
    message, _ = await expand(
        cog_type=TwitterCogs,
        outcome=twitter_post(image_urls=[], video_urls=[clip], video_poster_urls=[poster]),
    )

    payload = expansion_payload(message=message)
    components = expansion_components(message=message)
    assert [file.filename for file in payload.get("files", [])] == ["video_0.mp4"]
    assert component_media_urls(components=components) == ["attachment://video_0.mp4"]
    assert all(url != clip for _label, url in component_link_buttons(components=components))


async def test_a_mixed_photo_and_delivered_video_keeps_the_photo_and_attaches_the_video(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Omitting the video poster on delivery must never drop actual still photos."""
    serve_card_images(monkeypatch=monkeypatch)
    serve_card_videos(monkeypatch=monkeypatch)
    clip = "https://video.twimg.com/a/1280.mp4"
    message, _ = await expand(
        cog_type=TwitterCogs,
        outcome=twitter_post(
            image_urls=["https://pbs.twimg.com/media/a.jpg"],
            video_urls=[clip],
            video_poster_urls=["https://pbs.twimg.com/amplify_video_thumb/p.jpg"],
        ),
    )

    payload = expansion_payload(message=message)
    components = expansion_components(message=message)
    filenames = {file.filename for file in payload.get("files", [])}
    media_urls = component_media_urls(components=components)
    assert "video_0.mp4" in filenames
    assert "attachment://video_0.mp4" in media_urls
    assert any(url.startswith("attachment://card_image_") for url in media_urls)
    assert all(url != clip for _label, url in component_link_buttons(components=components))


async def test_an_oversize_twitter_video_keeps_its_poster_and_link(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """When the video exceeds the cap, the card falls back to poster frame plus watch Link Button."""
    clip = "https://video.twimg.com/a/huge.mp4"
    poster = "https://pbs.twimg.com/amplify_video_thumb/p.jpg"
    serve_card_videos(monkeypatch=monkeypatch, oversize=frozenset({clip}))
    message, _ = await expand(
        cog_type=TwitterCogs,
        outcome=twitter_post(image_urls=[], video_urls=[clip], video_poster_urls=[poster]),
    )

    payload = expansion_payload(message=message)
    components = expansion_components(message=message)
    assert payload.get("files", []) == []
    assert component_media_urls(components=components) == [poster]
    assert ("🎬 觀看影片 ↗", clip) in component_link_buttons(components=components)


async def test_a_partial_multi_video_fallback_links_and_shows_poster_for_the_undelivered_clip(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """When clip 0 attaches and clip 1 fails, the watch button and poster target clip 1, not clip 0."""
    clips = ["https://video.twimg.com/a/0.mp4", "https://video.twimg.com/a/1.mp4"]
    posters = [
        "https://pbs.twimg.com/amplify_video_thumb/p0.jpg",
        "https://pbs.twimg.com/amplify_video_thumb/p1.jpg",
    ]
    serve_card_videos(monkeypatch=monkeypatch, oversize=frozenset({clips[1]}))
    message, _ = await expand(
        cog_type=TwitterCogs,
        outcome=twitter_post(image_urls=[], video_urls=clips, video_poster_urls=posters),
    )

    payload = expansion_payload(message=message)
    components = expansion_components(message=message)
    buttons = component_link_buttons(components=components)
    assert [file.filename for file in payload.get("files", [])] == ["video_0.mp4"]
    assert component_media_urls(components=components) == [posters[1], "attachment://video_0.mp4"]
    assert ("🎬 觀看影片 ↗", clips[1]) in buttons
    assert all(url != clips[0] for _label, url in buttons)


async def test_an_ancestor_video_stays_link_and_poster_only_while_target_downloads(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Only target videos are downloaded; ancestor videos keep their poster and link."""
    ancestor_clip = "https://video.twimg.com/ancestor.mp4"
    target_clip = "https://video.twimg.com/target.mp4"
    calls = serve_card_videos(monkeypatch=monkeypatch)
    ancestor = _ancestor(
        index=1,
        video_urls=[ancestor_clip],
        video_poster_urls=["https://pbs.twimg.com/ancestor_thumb.jpg"],
    )
    target = twitter_output(
        image_urls=[],
        video_urls=[target_clip],
        video_poster_urls=["https://pbs.twimg.com/target_thumb.jpg"],
    )
    message, _ = await expand(
        cog_type=TwitterCogs, outcome=TwitterConversation(chain=[ancestor, target])
    )

    payload = expansion_payload(message=message)
    components = expansion_components(message=message)
    texts = component_texts(components=components)
    assert [call["url"] for call in calls] == [target_clip]
    assert component_media_urls(components=components) == [
        "https://pbs.twimg.com/ancestor_thumb.jpg",
        "attachment://video_0.mp4",
    ]
    assert ancestor_clip in texts[0]
    assert all(url != target_clip for _label, url in component_link_buttons(components=components))
    assert [file.filename for file in payload.get("files", [])] == ["video_0.mp4"]


async def test_context_block_skips_empty_video_poster_placeholders() -> None:
    """An empty leading poster placeholder never hides a later clip's poster on an ancestor block."""
    ancestor = _ancestor(
        index=1,
        video_urls=["https://video.twimg.com/clip0.mp4", "https://video.twimg.com/clip1.mp4"],
        video_poster_urls=["", "https://pbs.twimg.com/clip1_thumb.jpg"],
    )
    target = twitter_output(image_urls=[], video_urls=[], video_poster_urls=[])

    message, _ = await expand(
        cog_type=TwitterCogs, outcome=TwitterConversation(chain=[ancestor, target])
    )

    assert component_media_urls(components=expansion_components(message=message)) == [
        "https://pbs.twimg.com/clip1_thumb.jpg"
    ]
