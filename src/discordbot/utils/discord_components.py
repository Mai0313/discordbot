"""Read-only helpers for inspecting text, media, and serialized size of Discord Components V2 trees."""

import json
from typing import TYPE_CHECKING, Any, Literal

from pydantic import Field, BaseModel, ConfigDict
from nextcord.components import (
    Section,
    Component,
    Container,
    Thumbnail,
    FileDisplay,
    TextDisplay,
    MediaGallery,
    UnfurledMedia,
)

from discordbot.utils.discord_embeds import is_embed_spacer_url

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence


class ComponentMedia(BaseModel):
    """One media reference extracted from a Components V2 `MediaGallery`, `Thumbnail`, or `FileDisplay`."""

    model_config = ConfigDict(frozen=True)

    url: str = Field(
        ..., description="Origin media URL reported on the component's `UnfurledMedia`."
    )
    proxy_url: str | None = Field(
        default=None, description="Discord proxy URL for the media when present, else None."
    )
    content_type: str | None = Field(
        default=None,
        description="Normalized bare lowercase MIME type reported by Discord when present, else None.",
    )
    attachment_id: int | None = Field(
        default=None,
        description="Referenced Discord attachment snowflake ID when present, else None.",
    )
    source: Literal["media_gallery", "thumbnail", "file"] = Field(
        ..., description="Which Components V2 element carried this media reference."
    )
    description: str | None = Field(
        default=None,
        description="Optional alt-text description on a `MediaGalleryItem` or `Thumbnail`.",
    )


def _optional_str(value: object) -> str | None:
    """Returns `value` stripped when it is a non-blank `str` (not `MISSING`), else `None`."""
    if isinstance(value, str):
        stripped = value.strip()
        return stripped or None
    return None


def _optional_int(value: object) -> int | None:
    """Returns `value` when it is a plain `int` (not `bool` or `MISSING`), else `None`."""
    if isinstance(value, int) and not isinstance(value, bool):
        return value
    return None


def _normalize_mime(value: object) -> str | None:
    """Returns the bare lowercase MIME type from `value`, or `None` when absent or blank."""
    raw = _optional_str(value=value)
    if raw is None:
        return None
    bare = raw.split(";", 1)[0].strip().lower()
    return bare or None


def _media_from_unfurled(
    media: UnfurledMedia,
    source: Literal["media_gallery", "thumbnail", "file"],
    description: object = None,
    exclude_embed_spacer: bool = False,
) -> ComponentMedia | None:
    """Converts one `UnfurledMedia` into `ComponentMedia`, returning `None` when empty or filtered."""
    url = _optional_str(value=media.url)
    if url is None:
        return None
    proxy_url = _optional_str(value=media.proxy_url)
    if exclude_embed_spacer and any(
        is_embed_spacer_url(url=candidate) for candidate in (proxy_url, url) if candidate
    ):
        return None
    return ComponentMedia(
        url=url,
        proxy_url=proxy_url,
        content_type=_normalize_mime(value=media.content_type),
        attachment_id=_optional_int(value=media.attachment_id),
        source=source,
        description=_optional_str(value=description),
    )


def _collect_text(components: "Sequence[Component]", parts: list[str]) -> None:
    """Appends non-empty `TextDisplay.content` strings in reading order across `components`."""
    for component in components:
        if isinstance(component, TextDisplay):
            text = _optional_str(value=component.content)
            if text is not None:
                parts.append(text)
        elif isinstance(component, (Container, Section)):
            _collect_text(components=component.components, parts=parts)


def extract_component_text(components: "Sequence[Component]") -> str:
    """Returns non-empty `TextDisplay` contents joined in reading order across a V2 component tree.

    Walks top-level `TextDisplay`, `Container`, and `Section` components while ignoring interactive
    controls (`ActionRow`, buttons, selects), `Separator`, and media-only components.

    Args:
        components (Sequence[Component]): Message or snapshot components to inspect.
    """
    parts: list[str] = []
    _collect_text(components=components, parts=parts)
    return "\n".join(parts)


def _append_leaf_media(
    component: Component, items: list[ComponentMedia], exclude_embed_spacer: bool
) -> None:
    """Appends media from a leaf `Thumbnail`, `MediaGallery`, or `FileDisplay` component."""
    if isinstance(component, Thumbnail):
        entry = _media_from_unfurled(
            media=component.media,
            source="thumbnail",
            description=component.description,
            exclude_embed_spacer=exclude_embed_spacer,
        )
        if entry is not None:
            items.append(entry)
    elif isinstance(component, MediaGallery):
        for gallery_item in component.items:
            entry = _media_from_unfurled(
                media=gallery_item.media,
                source="media_gallery",
                description=gallery_item.description,
                exclude_embed_spacer=exclude_embed_spacer,
            )
            if entry is not None:
                items.append(entry)
    elif isinstance(component, FileDisplay):
        entry = _media_from_unfurled(
            media=component.file, source="file", exclude_embed_spacer=exclude_embed_spacer
        )
        if entry is not None:
            items.append(entry)


def _collect_media(
    components: "Sequence[Component]", items: list[ComponentMedia], exclude_embed_spacer: bool
) -> None:
    """Appends `ComponentMedia` entries in reading order across `components`."""
    for component in components:
        if isinstance(component, Container):
            _collect_media(
                components=component.components,
                items=items,
                exclude_embed_spacer=exclude_embed_spacer,
            )
        elif isinstance(component, Section):
            _collect_media(
                components=component.components,
                items=items,
                exclude_embed_spacer=exclude_embed_spacer,
            )
            if component.accessory is not None:
                _append_leaf_media(
                    component=component.accessory,
                    items=items,
                    exclude_embed_spacer=exclude_embed_spacer,
                )
        else:
            _append_leaf_media(
                component=component, items=items, exclude_embed_spacer=exclude_embed_spacer
            )


def extract_component_media(
    components: "Sequence[Component]", exclude_embed_spacer: bool = False
) -> list[ComponentMedia]:
    """Returns all media references from `MediaGallery`, `Thumbnail`, and `FileDisplay` components.

    Walks top-level components, `Container` children, and `Section` children/accessories in
    reading order.

    Args:
        components (Sequence[Component]): Message or snapshot components to inspect.
        exclude_embed_spacer (bool): Whether to drop URLs matching the bot's transparent embed
            width spacer.
    """
    items: list[ComponentMedia] = []
    _collect_media(components=components, items=items, exclude_embed_spacer=exclude_embed_spacer)
    return items


def v2_components_utf8_bytes(components: "Sequence[Mapping[str, Any]]") -> int:
    """Returns compact UTF-8 JSON byte length of serialized Components V2 payload dicts.

    Args:
        components (Sequence[Mapping[str, Any]]): Serialized top-level component dicts.
    """
    return len(
        json.dumps(obj=components, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    )


def v2_tree_utf8_bytes(components: "Sequence[Component]") -> int:
    """Returns compact UTF-8 JSON byte length of `components` when serialized for Discord.

    Args:
        components (Sequence[Component]): Top-level Components V2 objects to measure.
    """
    return v2_components_utf8_bytes(components=[component.to_dict() for component in components])
