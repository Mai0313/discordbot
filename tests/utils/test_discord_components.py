"""Tests for Discord Components V2 text and media extraction helpers."""

import json
from types import SimpleNamespace
from typing import Any, cast

from nextcord import Message, ButtonStyle, MessageSnapshot
from nextcord.components import (
    Button,
    Section,
    ActionRow,
    Component,
    Container,
    Separator,
    Thumbnail,
    FileDisplay,
    TextDisplay,
    MediaGallery,
    UnfurledMedia,
    MediaGalleryItem,
    resolve_component,
)

from discordbot.utils.discord_embeds import DEFAULT_EMBED_SPACER_FILENAME, embed_spacer_url
from discordbot.utils.discord_components import (
    ComponentMedia,
    v2_tree_utf8_bytes,
    extract_component_text,
    extract_component_media,
    v2_components_utf8_bytes,
)


def _dummy_state() -> Any:  # noqa: ANN401 -- minimal nextcord ConnectionState double for payload parsing
    """Returns a minimal state stub that satisfies `Message` and `MessageSnapshot` constructors."""
    return SimpleNamespace(
        user=None,
        _get_guild=lambda gid: None,
        _get_user=lambda uid: None,
        store_user=lambda data: SimpleNamespace(
            id=int(data["id"]),
            name=data["username"],
            display_name=data["username"],
            bot=data.get("bot", False),
        ),
        get_channel=lambda cid: None,
    )


def _v2_gateway_components_payload() -> list[dict[str, Any]]:
    """Returns a raw Discord gateway V2 components payload exercising every supported node type."""
    return [
        {"type": 10, "content": "Top intro"},
        {
            "type": 17,
            "accent_color": 0x5865F2,
            "components": [
                {
                    "type": 9,
                    "components": [
                        {"type": 10, "content": "## Card Heading"},
                        {"type": 10, "content": "   "},
                        {"type": 10, "content": "Card subtitle"},
                    ],
                    "accessory": {
                        "type": 11,
                        "media": {
                            "url": "https://cdn.discordapp.com/attachments/1/2/thumb.png",
                            "proxy_url": "https://media.discordapp.net/attachments/1/2/thumb.png",
                            "content_type": "Image/PNG; charset=utf-8",
                        },
                        "description": "Avatar preview",
                    },
                },
                {"type": 14, "divider": True, "spacing": 1},
                {
                    "type": 12,
                    "items": [
                        {
                            "media": {
                                "url": "https://cdn.discordapp.com/attachments/1/2/photo.jpg?ex=1",
                                "proxy_url": "https://media.discordapp.net/attachments/1/2/photo.jpg?ex=1",
                                "content_type": "image/jpeg",
                                "attachment_id": "1001",
                            },
                            "description": "First photo",
                        },
                        {
                            "media": {
                                "url": "https://cdn.discordapp.com/attachments/1/2/clip.mp4?ex=1",
                                "content_type": "video/mp4",
                                "attachment_id": "1002",
                            }
                        },
                    ],
                },
                {
                    "type": 13,
                    "file": {
                        "url": "https://cdn.discordapp.com/attachments/1/2/report.pdf?ex=1",
                        "proxy_url": "https://media.discordapp.net/attachments/1/2/report.pdf?ex=1",
                        "content_type": "application/pdf",
                        "attachment_id": "1003",
                    },
                },
                {
                    "type": 1,
                    "components": [
                        {"type": 2, "style": 1, "label": "Refresh", "custom_id": "refresh_btn"}
                    ],
                },
                {"type": 10, "content": "-# Footer note"},
            ],
        },
        {"type": 99},
    ]


def test_extract_component_text_walks_constructed_tree_in_reading_order() -> None:
    """Extracts non-empty `TextDisplay` contents across containers and sections, ignoring controls."""
    components: list[Component] = [
        TextDisplay(content="  Opening line  "),
        Container(
            components=[
                Section(
                    accessory=Button(style=ButtonStyle.primary, label="Open", custom_id="open"),
                    components=[
                        TextDisplay(content="### Header"),
                        TextDisplay(content="   "),
                        TextDisplay(content="Body paragraph"),
                    ],
                ),
                Separator(divider=True),
                MediaGallery(
                    items=[MediaGalleryItem.from_url(url="https://example.test/photo.png")]
                ),
                FileDisplay.from_url(url="attachment://notes.txt"),
                ActionRow(
                    components=[Button(style=ButtonStyle.secondary, label="Click", custom_id="c1")]
                ),
                TextDisplay(content="Closing line"),
            ]
        ),
    ]

    assert extract_component_text(components=components) == (
        "Opening line\n### Header\nBody paragraph\nClosing line"
    )


def test_extract_component_text_returns_empty_for_controls_and_media_only() -> None:
    """ActionRows, buttons, separators, media, and empty lists yield an empty string."""
    assert extract_component_text(components=[]) == ""
    assert (
        extract_component_text(
            components=[
                ActionRow(
                    components=[Button(style=ButtonStyle.primary, label="Press", custom_id="p1")]
                ),
                Separator(divider=True),
                MediaGallery(items=[MediaGalleryItem.from_url(url="https://example.test/a.png")]),
                FileDisplay.from_url(url="https://example.test/doc.pdf"),
            ]
        )
        == ""
    )


def test_extract_component_media_collects_gallery_thumbnail_and_file_in_order() -> None:
    """Collects `Thumbnail`, `MediaGallery`, and `FileDisplay` media, normalizing `MISSING` to None."""
    components: list[Component] = [
        Container(
            components=[
                Section(
                    accessory=Thumbnail(
                        media=UnfurledMedia(
                            url="https://example.test/thumb.png",
                            proxy_url="https://media.example.test/thumb.png",
                            content_type="Image/PNG; charset=utf-8",
                        ),
                        description="Card icon",
                    ),
                    components=[TextDisplay(content="Title")],
                ),
                Section(
                    accessory=Button(style=ButtonStyle.secondary, label="Btn", custom_id="b1"),
                    components=[TextDisplay(content="With button")],
                ),
                MediaGallery(
                    items=[
                        MediaGalleryItem(
                            media=UnfurledMedia(
                                url="https://example.test/img.jpg", attachment_id=42
                            ),
                            description="Alt text",
                        ),
                        MediaGalleryItem(media=UnfurledMedia(url="   ")),
                    ]
                ),
                FileDisplay(
                    file=UnfurledMedia(
                        url="https://example.test/doc.pdf",
                        content_type="application/pdf",
                        attachment_id=99,
                    )
                ),
            ]
        )
    ]

    assert extract_component_media(components=components) == [
        ComponentMedia(
            url="https://example.test/thumb.png",
            proxy_url="https://media.example.test/thumb.png",
            content_type="image/png",
            attachment_id=None,
            source="thumbnail",
            description="Card icon",
        ),
        ComponentMedia(
            url="https://example.test/img.jpg",
            proxy_url=None,
            content_type=None,
            attachment_id=42,
            source="media_gallery",
            description="Alt text",
        ),
        ComponentMedia(
            url="https://example.test/doc.pdf",
            proxy_url=None,
            content_type="application/pdf",
            attachment_id=99,
            source="file",
            description=None,
        ),
    ]


def test_extract_component_media_optionally_filters_embed_spacer() -> None:
    """`exclude_embed_spacer=True` drops both attachment:// and CDN spacer URLs while keeping real media."""
    components: list[Component] = [
        MediaGallery(
            items=[
                MediaGalleryItem.from_url(url=embed_spacer_url()),
                MediaGalleryItem(
                    media=UnfurledMedia(
                        url=f"https://cdn.discordapp.com/attachments/1/2/{DEFAULT_EMBED_SPACER_FILENAME}?ex=abc",
                        proxy_url=f"https://media.discordapp.net/attachments/1/2/{DEFAULT_EMBED_SPACER_FILENAME}?ex=abc",
                    )
                ),
                MediaGalleryItem.from_url(
                    url="https://cdn.discordapp.com/attachments/1/2/real.png"
                ),
            ]
        )
    ]

    kept_all = extract_component_media(components=components, exclude_embed_spacer=False)
    filtered = extract_component_media(components=components, exclude_embed_spacer=True)

    assert len(kept_all) == 3
    assert [item.url for item in filtered] == [
        "https://cdn.discordapp.com/attachments/1/2/real.png"
    ]


def test_extract_helpers_parse_real_nextcord_gateway_payloads() -> None:
    """Works end-to-end on components deserialized by `resolve_component`, `Message`, and `MessageSnapshot`."""
    raw_components = _v2_gateway_components_payload()
    resolved = [resolve_component(cast("Any", item)) for item in raw_components]

    message = Message(
        state=_dummy_state(),
        channel=cast("Any", SimpleNamespace(id=200, guild=None)),
        data=cast(
            "Any",
            {
                "id": "100",
                "channel_id": "200",
                "author": {
                    "id": "300",
                    "username": "bot",
                    "discriminator": "0",
                    "avatar": None,
                    "bot": True,
                },
                "content": "",
                "timestamp": "2026-01-01T00:00:00+00:00",
                "edited_timestamp": None,
                "tts": False,
                "mention_everyone": False,
                "mentions": [],
                "mention_roles": [],
                "attachments": [],
                "embeds": [],
                "pinned": False,
                "type": 0,
                "flags": 32768,
                "components": raw_components,
            },
        ),
    )
    snapshot = MessageSnapshot(
        data=cast(
            "Any",
            {
                "message": {
                    "type": 0,
                    "content": "",
                    "embeds": [],
                    "attachments": [],
                    "timestamp": "2026-01-01T00:00:00+00:00",
                    "flags": 32768,
                    "mentions": [],
                    "mention_roles": [],
                    "sticker_items": [],
                    "components": raw_components,
                }
            },
        ),
        state=_dummy_state(),
    )

    expected_text = "Top intro\n## Card Heading\nCard subtitle\n-# Footer note"
    assert extract_component_text(components=resolved) == expected_text
    assert extract_component_text(components=message.components) == expected_text
    assert extract_component_text(components=snapshot.components) == expected_text

    media = extract_component_media(components=message.components)
    assert media == [
        ComponentMedia(
            url="https://cdn.discordapp.com/attachments/1/2/thumb.png",
            proxy_url="https://media.discordapp.net/attachments/1/2/thumb.png",
            content_type="image/png",
            attachment_id=None,
            source="thumbnail",
            description="Avatar preview",
        ),
        ComponentMedia(
            url="https://cdn.discordapp.com/attachments/1/2/photo.jpg?ex=1",
            proxy_url="https://media.discordapp.net/attachments/1/2/photo.jpg?ex=1",
            content_type="image/jpeg",
            attachment_id=1001,
            source="media_gallery",
            description="First photo",
        ),
        ComponentMedia(
            url="https://cdn.discordapp.com/attachments/1/2/clip.mp4?ex=1",
            proxy_url=None,
            content_type="video/mp4",
            attachment_id=1002,
            source="media_gallery",
            description=None,
        ),
        ComponentMedia(
            url="https://cdn.discordapp.com/attachments/1/2/report.pdf?ex=1",
            proxy_url="https://media.discordapp.net/attachments/1/2/report.pdf?ex=1",
            content_type="application/pdf",
            attachment_id=1003,
            source="file",
            description=None,
        ),
    ]
    assert extract_component_media(components=snapshot.components) == media


def test_v2_tree_and_components_utf8_bytes_match_compact_utf8_json() -> None:
    """Payload byte helpers count compact UTF-8 JSON bytes across nested V2 containers."""
    container = Container(components=[TextDisplay(content="繁體中文測試\n第二行")])
    raw = [container.to_dict()]
    expected = len(json.dumps(obj=raw, ensure_ascii=False, separators=(",", ":")).encode("utf-8"))

    assert v2_components_utf8_bytes(components=raw) == expected
    assert v2_tree_utf8_bytes(components=[container]) == expected
