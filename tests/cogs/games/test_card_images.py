"""Tests for procedural C2 playing-card PNG generation."""

from io import BytesIO

from PIL import Image
import pytest

from discordbot.typings.games import Card
from discordbot.cogs.games.blackjack import CARD_RANKS, CARD_SUITS
from discordbot.cogs.games.card_images import (
    CARD_IMAGE_SIZE,
    render_card_png,
    render_card_back_png,
)

DISCORD_APPLICATION_EMOJI_MAX_BYTES = 256 * 1024


def _decode_png(data: bytes) -> Image.Image:
    """Decodes PNG bytes and verifies the PNG magic header."""
    assert data.startswith(b"\x89PNG\r\n\x1a\n")
    image = Image.open(fp=BytesIO(data))
    image.load()
    return image


def test_all_52_cards_and_card_back_render_valid_128px_rgba_pngs() -> None:
    """Every card in the deck plus the card back produces a crisp RGBA PNG under Discord's cap."""
    back_bytes = render_card_back_png()
    assert len(back_bytes) < DISCORD_APPLICATION_EMOJI_MAX_BYTES
    back_img = _decode_png(data=back_bytes)
    assert back_img.size == (CARD_IMAGE_SIZE, CARD_IMAGE_SIZE)
    assert back_img.mode == "RGBA"

    for suit in CARD_SUITS:
        for rank in CARD_RANKS:
            png_bytes = render_card_png(card=Card(rank=rank, suit=suit))
            assert len(png_bytes) < DISCORD_APPLICATION_EMOJI_MAX_BYTES
            img = _decode_png(data=png_bytes)
            assert img.size == (CARD_IMAGE_SIZE, CARD_IMAGE_SIZE)
            assert img.mode == "RGBA"


def _rgba_pixels(image: Image.Image) -> list[tuple[int, int, int, int]]:
    """Returns `(r, g, b, a)` pixel tuples decoded from an RGBA Pillow image."""
    raw = image.tobytes()
    return [
        (raw[offset], raw[offset + 1], raw[offset + 2], raw[offset + 3])
        for offset in range(0, len(raw), 4)
    ]


def test_red_and_black_suits_render_distinct_ink_colors_on_transparent_corners() -> None:
    """Hearts/diamonds use red ink, spades/clubs use dark ink, and outer corners stay transparent."""
    heart_pixels = _rgba_pixels(
        image=_decode_png(data=render_card_png(card=Card(rank="A", suit="♥")))
    )
    spade_pixels = _rgba_pixels(
        image=_decode_png(data=render_card_png(card=Card(rank="A", suit="♠")))
    )
    back_pixels = _rgba_pixels(image=_decode_png(data=render_card_back_png()))

    # Corner pixel (0, 0) outside the rounded card silhouette stays transparent.
    assert heart_pixels[0][3] == 0
    assert spade_pixels[0][3] == 0
    assert back_pixels[0][3] == 0

    red_ink_pixels = sum(
        1 for r, g, b, a in heart_pixels if a > 200 and r > 180 and g < 80 and b < 80
    )
    dark_ink_pixels = sum(
        1 for r, g, b, a in spade_pixels if a > 200 and r < 60 and g < 60 and b < 60
    )
    assert red_ink_pixels > 200
    assert dark_ink_pixels > 200

    # Card back contains Discord blurple interior pixels.
    blurple_pixels = sum(
        1 for r, g, b, a in back_pixels if a > 200 and b > 180 and r < 120 and g < 130
    )
    assert blurple_pixels > 1000


def test_render_card_png_rejects_unknown_suit() -> None:
    """Unsupported suits raise ValueError instead of silently rendering blank shapes."""
    with pytest.raises(ValueError, match="Unsupported card suit"):
        render_card_png(card=Card(rank="A", suit="★"))
