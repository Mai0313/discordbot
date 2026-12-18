"""Procedural Pillow renderer for minimal flat playing-card Application Emojis.

Renders 2x-supersampled 128x128 transparent RGBA PNGs for all 52 cards plus the card back.
Suits are drawn as vector shapes rather than font glyphs so rendering stays identical across
headless Linux containers regardless of installed symbol fonts.
"""

from io import BytesIO
from typing import Final
from functools import cache

from PIL import Image, ImageDraw, ImageFont

from discordbot.typings.games import Card

type _Font = ImageFont.ImageFont | ImageFont.FreeTypeFont

CARD_IMAGE_SIZE: Final[int] = 128

_SUPERSAMPLE: Final[int] = 2
_CANVAS_SIZE: Final[int] = CARD_IMAGE_SIZE * _SUPERSAMPLE
_CARD_BOUNDS: Final[tuple[int, int, int, int]] = (22, 2, 234, 254)
_CARD_RADIUS: Final[int] = 28
_CARD_BORDER_WIDTH: Final[int] = 6
_BACK_INNER_BOUNDS: Final[tuple[int, int, int, int]] = (36, 16, 220, 240)
_BACK_INNER_RADIUS: Final[int] = 18

_CARD_FILL: Final[tuple[int, int, int, int]] = (255, 255, 255, 255)
_CARD_BORDER: Final[tuple[int, int, int, int]] = (196, 201, 212, 255)
_RED_INK: Final[tuple[int, int, int, int]] = (220, 38, 38, 255)
_BLACK_INK: Final[tuple[int, int, int, int]] = (24, 26, 32, 255)
_BLURPLE_BASE: Final[tuple[int, int, int, int]] = (88, 101, 242, 255)
_BLURPLE_STRIPE: Final[tuple[int, int, int, int]] = (71, 82, 196, 255)

_RED_SUITS: Final[frozenset[str]] = frozenset({"♥", "♦"})
_RANK_CENTER_X: Final[float] = _CANVAS_SIZE / 2
_RANK_CENTER_Y: Final[float] = 74.0
_SUIT_CENTER_X: Final[float] = _CANVAS_SIZE / 2
_SUIT_CENTER_Y: Final[float] = 178.0
_SINGLE_RANK_FONT_SIZE: Final[int] = 112
_WIDE_RANK_FONT_SIZE: Final[int] = 94

_FONT_CANDIDATES: Final[tuple[str, ...]] = (
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
    "/usr/share/fonts/truetype/noto/NotoSans-Bold.ttf",
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc",
    "/usr/share/fonts/truetype/noto/NotoSansCJK-Bold.ttc",
    "DejaVuSans-Bold.ttf",
    "NotoSansCJK-Bold.ttc",
)


@cache
def _load_rank_font(size: int) -> _Font:
    """Loads a bold sans font for card ranks with a sized Pillow default fallback."""
    for candidate in _FONT_CANDIDATES:
        try:
            return ImageFont.truetype(font=candidate, size=size)
        except OSError:
            continue
    return ImageFont.load_default(size=size)


def _cubic_bezier(
    p0: tuple[float, float],
    p1: tuple[float, float],
    p2: tuple[float, float],
    p3: tuple[float, float],
    steps: int = 20,
) -> list[tuple[float, float]]:
    """Samples a cubic Bezier curve into `steps + 1` points."""
    points: list[tuple[float, float]] = []
    for index in range(steps + 1):
        t = index / steps
        inv = 1.0 - t
        x = inv**3 * p0[0] + 3.0 * inv**2 * t * p1[0] + 3.0 * inv * t**2 * p2[0] + t**3 * p3[0]
        y = inv**3 * p0[1] + 3.0 * inv**2 * t * p1[1] + 3.0 * inv * t**2 * p2[1] + t**3 * p3[1]
        points.append((x, y))
    return points


def _draw_diamond(
    draw: ImageDraw.ImageDraw, cx: float, cy: float, fill: tuple[int, int, int, int]
) -> None:
    """Draws a crisp vertical diamond centered at `(cx, cy)`."""
    draw.polygon(xy=[(cx, cy - 46), (cx + 36, cy), (cx, cy + 46), (cx - 36, cy)], fill=fill)


def _draw_heart(
    draw: ImageDraw.ImageDraw, cx: float, cy: float, fill: tuple[int, int, int, int]
) -> None:
    """Draws a smooth symmetrical heart centered at `(cx, cy)`."""
    top_notch = (cx, cy - 22)
    bottom_tip = (cx, cy + 46)
    right_top = _cubic_bezier(
        p0=top_notch, p1=(cx + 8, cy - 46), p2=(cx + 46, cy - 44), p3=(cx + 44, cy - 8)
    )
    right_bottom = _cubic_bezier(
        p0=(cx + 44, cy - 8), p1=(cx + 42, cy + 16), p2=(cx + 16, cy + 32), p3=bottom_tip
    )
    left_bottom = _cubic_bezier(
        p0=bottom_tip, p1=(cx - 16, cy + 32), p2=(cx - 42, cy + 16), p3=(cx - 44, cy - 8)
    )
    left_top = _cubic_bezier(
        p0=(cx - 44, cy - 8), p1=(cx - 46, cy - 44), p2=(cx - 8, cy - 46), p3=top_notch
    )
    draw.polygon(xy=right_top + right_bottom[1:] + left_bottom[1:] + left_top[1:], fill=fill)


def _draw_stem(
    draw: ImageDraw.ImageDraw,
    cx: float,
    top_y: float,
    bottom_y: float,
    fill: tuple[int, int, int, int],
) -> None:
    """Draws a flared playing-card stem for spades and clubs."""
    right_edge = _cubic_bezier(
        p0=(cx + 5, top_y),
        p1=(cx + 5, top_y + 18),
        p2=(cx + 10, bottom_y - 4),
        p3=(cx + 19, bottom_y),
        steps=12,
    )
    left_edge = _cubic_bezier(
        p0=(cx - 19, bottom_y),
        p1=(cx - 10, bottom_y - 4),
        p2=(cx - 5, top_y + 18),
        p3=(cx - 5, top_y),
        steps=12,
    )
    draw.polygon(xy=right_edge + left_edge, fill=fill)


def _draw_spade(
    draw: ImageDraw.ImageDraw, cx: float, cy: float, fill: tuple[int, int, int, int]
) -> None:
    """Draws a smooth symmetrical spade centered at `(cx, cy)`."""
    top_tip = (cx, cy - 46)
    bottom_notch = (cx, cy + 18)
    right_top = _cubic_bezier(
        p0=top_tip, p1=(cx + 14, cy - 30), p2=(cx + 42, cy - 12), p3=(cx + 42, cy + 8)
    )
    right_lobe = _cubic_bezier(
        p0=(cx + 42, cy + 8), p1=(cx + 42, cy + 34), p2=(cx + 12, cy + 36), p3=bottom_notch
    )
    left_lobe = _cubic_bezier(
        p0=bottom_notch, p1=(cx - 12, cy + 36), p2=(cx - 42, cy + 34), p3=(cx - 42, cy + 8)
    )
    left_top = _cubic_bezier(
        p0=(cx - 42, cy + 8), p1=(cx - 42, cy - 12), p2=(cx - 14, cy - 30), p3=top_tip
    )
    draw.polygon(xy=right_top + right_lobe[1:] + left_lobe[1:] + left_top[1:], fill=fill)
    _draw_stem(draw=draw, cx=cx, top_y=cy + 10, bottom_y=cy + 45, fill=fill)


def _draw_club(
    draw: ImageDraw.ImageDraw, cx: float, cy: float, fill: tuple[int, int, int, int]
) -> None:
    """Draws a crisp three-lobe club centered at `(cx, cy)`."""
    lobe_radius = 20.5
    centers = ((cx, cy - 23), (cx - 21.5, cy + 9), (cx + 21.5, cy + 9))
    for lx, ly in centers:
        draw.ellipse(
            xy=(lx - lobe_radius, ly - lobe_radius, lx + lobe_radius, ly + lobe_radius), fill=fill
        )
    draw.ellipse(xy=(cx - 14, cy - 12, cx + 14, cy + 16), fill=fill)
    _draw_stem(draw=draw, cx=cx, top_y=cy + 8, bottom_y=cy + 45, fill=fill)


def _draw_suit(draw: ImageDraw.ImageDraw, suit: str, fill: tuple[int, int, int, int]) -> None:
    """Dispatches vector suit drawing for one of the four playing-card suits."""
    if suit == "♦":
        _draw_diamond(draw=draw, cx=_SUIT_CENTER_X, cy=_SUIT_CENTER_Y, fill=fill)
    elif suit == "♥":
        _draw_heart(draw=draw, cx=_SUIT_CENTER_X, cy=_SUIT_CENTER_Y, fill=fill)
    elif suit == "♠":
        _draw_spade(draw=draw, cx=_SUIT_CENTER_X, cy=_SUIT_CENTER_Y, fill=fill)
    elif suit == "♣":
        _draw_club(draw=draw, cx=_SUIT_CENTER_X, cy=_SUIT_CENTER_Y, fill=fill)
    else:
        raise ValueError(f"Unsupported card suit: {suit!r}")


def _encode_supersampled_png(canvas: Image.Image) -> bytes:
    """Downsamples a 2x RGBA canvas to `CARD_IMAGE_SIZE` and encodes it as PNG bytes."""
    with (
        canvas.resize(
            size=(CARD_IMAGE_SIZE, CARD_IMAGE_SIZE), resample=Image.Resampling.LANCZOS
        ) as rendered,
        BytesIO() as output,
    ):
        rendered.save(fp=output, format="PNG", optimize=True)
        return output.getvalue()


def _new_card_frame() -> tuple[Image.Image, ImageDraw.ImageDraw]:
    """Creates a transparent 2x canvas with the rounded white card base and border drawn."""
    canvas = Image.new(mode="RGBA", size=(_CANVAS_SIZE, _CANVAS_SIZE), color=(0, 0, 0, 0))
    draw = ImageDraw.Draw(im=canvas)
    draw.rounded_rectangle(
        xy=_CARD_BOUNDS,
        radius=_CARD_RADIUS,
        fill=_CARD_FILL,
        outline=_CARD_BORDER,
        width=_CARD_BORDER_WIDTH,
    )
    return canvas, draw


def render_card_png(card: Card) -> bytes:
    """Renders a 128x128 transparent RGBA PNG for `card`.

    Args:
        card (Card): Playing card whose rank and suit to draw.
    """
    ink = _RED_INK if card.suit in _RED_SUITS else _BLACK_INK
    font_size = _WIDE_RANK_FONT_SIZE if len(card.rank) > 1 else _SINGLE_RANK_FONT_SIZE
    font = _load_rank_font(size=font_size)

    canvas, draw = _new_card_frame()
    try:
        left, top, right, bottom = draw.textbbox(xy=(0, 0), text=card.rank, font=font)
        text_x = _RANK_CENTER_X - (left + right) / 2
        text_y = _RANK_CENTER_Y - (top + bottom) / 2
        draw.text(xy=(text_x, text_y), text=card.rank, font=font, fill=ink)
        _draw_suit(draw=draw, suit=card.suit, fill=ink)
        return _encode_supersampled_png(canvas=canvas)
    finally:
        canvas.close()


def render_card_back_png() -> bytes:
    """Renders the 128x128 Discord-blurple diagonal-stripe playing-card back PNG."""
    canvas, _ = _new_card_frame()
    try:
        with (
            Image.new(
                mode="RGBA", size=(_CANVAS_SIZE, _CANVAS_SIZE), color=_BLURPLE_BASE
            ) as stripes,
            Image.new(mode="L", size=(_CANVAS_SIZE, _CANVAS_SIZE), color=0) as mask,
        ):
            stripe_draw = ImageDraw.Draw(im=stripes)
            for offset in range(-_CANVAS_SIZE, _CANVAS_SIZE * 2, 36):
                stripe_draw.line(
                    xy=[(offset, _CANVAS_SIZE), (offset + _CANVAS_SIZE, 0)],
                    fill=_BLURPLE_STRIPE,
                    width=16,
                )
            mask_draw = ImageDraw.Draw(im=mask)
            mask_draw.rounded_rectangle(xy=_BACK_INNER_BOUNDS, radius=_BACK_INNER_RADIUS, fill=255)
            canvas.paste(im=stripes, box=(0, 0), mask=mask)
        return _encode_supersampled_png(canvas=canvas)
    finally:
        canvas.close()
