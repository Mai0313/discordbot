"""Tests for shared Discord message-limit, UTF-16 clipping, and legacy spacer helpers."""

from nextcord import Permissions

from discordbot.utils.discord_embeds import (
    DEFAULT_EMBED_SPACER_FILENAME,
    utf16_length,
    embed_spacer_url,
    clip_to_v2_limits,
    clip_to_utf16_limit,
    is_embed_spacer_url,
    json_utf8_byte_length,
    target_allows_file_uploads,
    prefix_length_for_v2_limits,
)

from tests.helpers.discord_mocks import text_channel_granting


def test_an_emoji_costs_the_two_units_discord_charges_for_it() -> None:
    """`len` sees one code point where the wire carries two."""
    assert utf16_length(value="ab") == 2
    assert utf16_length(value="🐈") == 2
    assert utf16_length(value="貓") == 1


def test_text_within_the_limit_is_returned_untouched() -> None:
    """Nothing is marked when nothing was cut."""
    assert clip_to_utf16_limit(text="short", limit=100, notice="…cut") == "short"


def test_a_clip_lands_inside_the_limit_when_every_character_costs_two() -> None:
    """Slicing by `len` would leave twice the units the caller asked for.

    The cut still keeps every character that fits beside the notice: 96 units is 48 cats.
    """
    clipped = clip_to_utf16_limit(text="🐈" * 500, limit=100, notice="…cut")

    assert clipped == "🐈" * 48 + "…cut"


def test_a_limit_too_small_for_the_notice_yields_the_notice_alone() -> None:
    """The negative slice this replaces returned the WHOLE string for a limit of zero."""
    assert clip_to_utf16_limit(text="x" * 3000, limit=0, notice="…cut") == "…cut"


def test_is_embed_spacer_url_recognizes_attachment_and_cdn_paths() -> None:
    """Historical spacer PNGs are still filtered whether referenced locally or on Discord CDN."""
    assert is_embed_spacer_url(url=embed_spacer_url()) is True
    assert (
        is_embed_spacer_url(
            url=f"https://cdn.discordapp.com/attachments/1/2/{DEFAULT_EMBED_SPACER_FILENAME}?ex=abc"
        )
        is True
    )
    assert is_embed_spacer_url(url="https://cdn.discordapp.com/attachments/1/2/photo.png") is False


def test_target_allows_file_uploads_accepts_a_channel_directly() -> None:
    """Passing a TextChannel directly checks its permissions rather than defaulting to True."""
    denied = text_channel_granting(permissions=Permissions(attach_files=False))
    allowed = text_channel_granting(permissions=Permissions(attach_files=True))

    assert target_allows_file_uploads(target=denied) is False
    assert target_allows_file_uploads(target=allowed) is True


def test_v2_byte_limits_account_for_cjk_emoji_and_json_escapes() -> None:
    """`clip_to_v2_limits` enforces both UTF-16 units and compact JSON UTF-8 bytes."""
    assert json_utf8_byte_length(value="貓") == 3
    assert json_utf8_byte_length(value="🐈") == 4
    assert json_utf8_byte_length(value='a\n"b') == 6

    # 10 CJK chars = 10 UTF-16 units but 30 UTF-8 bytes; byte cap binds before UTF-16.
    assert prefix_length_for_v2_limits(text="貓" * 10, max_utf16=10, max_bytes=12) == 4
    clipped = clip_to_v2_limits(text="貓" * 10, max_utf16=10, max_bytes=15, notice="…")
    assert clipped == "貓貓貓貓…"
    assert json_utf8_byte_length(value=clipped) <= 15

    # Returns empty when the byte budget cannot even fit the notice.
    assert clip_to_v2_limits(text="貓" * 10, max_utf16=10, max_bytes=2, notice="…") == ""
