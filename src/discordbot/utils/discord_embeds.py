"""Discord per-message ceilings, UTF-16/UTF-8 clipping, upload checks, and legacy spacer detection."""

import json
from typing import Final
from urllib.parse import urlsplit

# Discord per-message ceilings; exceeding any rejects the whole send rather than trimming.
DISCORD_MESSAGE_LIMIT: Final[int] = 2000
DISCORD_ATTACHMENT_LIMIT: Final[int] = 10
# Safe ceiling below Discord's undocumented ~10 KiB `message.components` internal cap (HTTP 413 /
# 40005; empirical webhook cliff is 10,170 bytes per discord/discord-api-docs#8554).
DISCORD_V2_BYTE_LIMIT: Final[int] = 9_500

DEFAULT_EMBED_SPACER_FILENAME: Final[str] = "embed_spacer.png"


def utf16_length(value: str) -> int:
    """Returns the UTF-16 code-unit length of `value`, counting non-BMP characters as two units.

    Args:
        value (str): Text to measure.
    """
    return sum(2 if ord(character) > 0xFFFF else 1 for character in value)


def json_utf8_byte_length(value: str) -> int:
    """Returns the UTF-8 byte length of `value` inside a compact JSON string (without quotes).

    Args:
        value (str): Text to measure.
    """
    return len(json.dumps(obj=value, ensure_ascii=False).encode("utf-8")) - 2


def prefix_length_for_v2_limits(text: str, max_utf16: int, max_bytes: int) -> int:
    """Returns the largest index `i <= len(text)` fitting both `max_utf16` and `max_bytes`.

    Args:
        text (str): Text to measure.
        max_utf16 (int): Maximum UTF-16 code-unit length.
        max_bytes (int): Maximum compact JSON UTF-8 byte length.
    """
    if max_utf16 <= 0 or max_bytes <= 0 or not text:
        return 0
    if utf16_length(value=text) <= max_utf16 and json_utf8_byte_length(value=text) <= max_bytes:
        return len(text)
    low, high = 0, min(len(text), max_utf16, max_bytes)
    while low < high:
        mid = (low + high + 1) // 2
        prefix = text[:mid]
        if (
            utf16_length(value=prefix) <= max_utf16
            and json_utf8_byte_length(value=prefix) <= max_bytes
        ):
            low = mid
        else:
            high = mid - 1
    return low


def clip_to_v2_limits(text: str, max_utf16: int, max_bytes: int, notice: str) -> str:
    """Returns `text` within both `max_utf16` and `max_bytes`, appending `notice` when clipped.

    Returns an empty string when either budget cannot fit `notice` alone.

    Args:
        text (str): Text to clip.
        max_utf16 (int): Maximum UTF-16 code-unit length.
        max_bytes (int): Maximum compact JSON UTF-8 byte length.
        notice (str): Suffix appended when `text` exceeds either limit.
    """
    if utf16_length(value=text) <= max_utf16 and json_utf8_byte_length(value=text) <= max_bytes:
        return text
    notice_utf16 = utf16_length(value=notice)
    notice_bytes = json_utf8_byte_length(value=notice)
    if max_utf16 < notice_utf16 or max_bytes < notice_bytes:
        return ""
    cut = prefix_length_for_v2_limits(
        text=text, max_utf16=max_utf16 - notice_utf16, max_bytes=max_bytes - notice_bytes
    )
    return f"{text[:cut]}{notice}"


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
