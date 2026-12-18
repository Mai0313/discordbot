"""Discord per-message ceilings, UTF-16 clipping, upload checks, and legacy spacer detection."""

from typing import Final
from urllib.parse import urlsplit

# Discord per-message ceilings; exceeding any rejects the whole send rather than trimming.
DISCORD_MESSAGE_LIMIT: Final[int] = 2000
DISCORD_ATTACHMENT_LIMIT: Final[int] = 10

DEFAULT_EMBED_SPACER_FILENAME: Final[str] = "embed_spacer.png"


def utf16_length(value: str) -> int:
    """Returns the UTF-16 code-unit length of `value`, counting non-BMP characters as two units.

    Args:
        value (str): Text to measure.
    """
    return sum(2 if ord(character) > 0xFFFF else 1 for character in value)


def clip_to_utf16_limit(text: str, limit: int, notice: str) -> str:
    """Returns `text` within `limit` UTF-16 code units, appending `notice` when clipped.

    When `limit` leaves no room for `notice`, returns `notice` alone.

    Args:
        text (str): Text to clip.
        limit (int): Maximum UTF-16 code-unit length.
        notice (str): Suffix appended when `text` exceeds `limit`.
    """
    if utf16_length(value=text) <= limit:
        return text
    room = max(limit - utf16_length(value=notice), 0)
    kept: list[str] = []
    spent = 0
    for character in text:
        cost = 2 if ord(character) > 0xFFFF else 1
        if spent + cost > room:
            break
        kept.append(character)
        spent += cost
    return f"{''.join(kept)}{notice}"


def embed_spacer_url() -> str:
    """Returns the attachment URL used by historical transparent embed width spacers."""
    return f"attachment://{DEFAULT_EMBED_SPACER_FILENAME}"


def is_embed_spacer_url(url: str) -> bool:
    """Returns True when `url` points to a historical transparent embed width spacer.

    Args:
        url (str): Attachment or CDN URL to check.
    """
    return (
        url == embed_spacer_url()
        or urlsplit(url=url).path.rsplit("/", 1)[-1] == DEFAULT_EMBED_SPACER_FILENAME
    )


def target_allows_file_uploads(target: object | None) -> bool:
    """Returns False only when `target`'s channel explicitly denies `attach_files`.

    Args:
        target (object | None): Discord message, interaction, or channel to inspect.
    """
    if target is None:
        return True
    channel = getattr(target, "channel", None)
    if channel is None and hasattr(target, "permissions_for"):
        channel = target
    guild = getattr(target, "guild", None) or getattr(channel, "guild", None)
    if guild is None:
        return True
    member = getattr(target, "me", None) or getattr(guild, "me", None)
    permissions_for = getattr(channel, "permissions_for", None)
    if member is None or not callable(permissions_for):
        return True
    permissions = permissions_for(member)
    return bool(getattr(permissions, "attach_files", True))
