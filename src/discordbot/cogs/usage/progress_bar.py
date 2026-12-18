"""Self-contained Pillow renderer for the `/usage` slim rounded progress bar PNG."""

from io import BytesIO
from typing import Final
from functools import cache

from PIL import Image, ImageDraw, ImageFont

type _Font = ImageFont.ImageFont | ImageFont.FreeTypeFont

USAGE_BAR_FILENAME: Final[str] = "usage_bar.png"
PROGRESS_BAR_WIDTH: Final[int] = 600
PROGRESS_BAR_HEIGHT: Final[int] = 60

_SUPERSAMPLE: Final[int] = 2
_CANVAS_WIDTH: Final[int] = PROGRESS_BAR_WIDTH * _SUPERSAMPLE
_CANVAS_HEIGHT: Final[int] = PROGRESS_BAR_HEIGHT * _SUPERSAMPLE
_CARD_INSET: Final[int] = 2
_CARD_RADIUS: Final[int] = 24
_CARD_BORDER_WIDTH: Final[int] = 2
_CARD_PAD_X: Final[int] = 36
_LABEL_RESERVE_X: Final[int] = 160
_TRACK_HEIGHT: Final[int] = 28
_TRACK_RADIUS: Final[int] = _TRACK_HEIGHT // 2
_FONT_SIZE: Final[int] = 42

_CARD_BG: Final[tuple[int, int, int, int]] = (30, 31, 34, 255)
_CARD_BORDER: Final[tuple[int, int, int, int]] = (56, 58, 64, 255)
_TRACK_BG: Final[tuple[int, int, int, int]] = (53, 55, 60, 255)
_LABEL_COLOR: Final[tuple[int, int, int, int]] = (242, 243, 245, 255)

_FONT_CANDIDATES: Final[tuple[str, ...]] = (
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc",
    "/usr/share/fonts/truetype/noto/NotoSansCJK-Bold.ttc",
    "DejaVuSans-Bold.ttf",
    "NotoSansCJK-Bold.ttc",
)


def used_percent(used_ratio: float, exceeded: bool = False) -> int:
    """Returns the display percentage in `[0, 100]` without rounding non-exceeded to 100.

    Args:
        used_ratio (float): Fraction of the quota window currently used.
        exceeded (bool): Whether the user has reached or exceeded 100% of their quota.
    """
    if exceeded:
        return 100
    clamped = min(max(used_ratio, 0.0), 1.0)
    pct = round(clamped * 100)
    if pct >= 100:
        return 99
    return max(0, pct)


@cache
def _load_bold_font(size: int) -> _Font:
    """Loads a crisp bold sans font for numeric percentages with a Pillow default fallback."""
    for candidate in _FONT_CANDIDATES:
        try:
            return ImageFont.truetype(font=candidate, size=size)
        except OSError:
            continue
    return ImageFont.load_default(size=size)


def _rgb_int_to_rgba(color: int) -> tuple[int, int, int, int]:
    """Converts a 24-bit RGB hex integer (e.g. `0x23A55A`) to an opaque RGBA tuple."""
    return ((color >> 16) & 0xFF, (color >> 8) & 0xFF, color & 0xFF, 255)


def render_usage_progress_bar(used_ratio: float, fill_color: int, exceeded: bool = False) -> bytes:
    """Renders a 2x-supersampled slim rounded pill progress bar as PNG bytes.

    Args:
        used_ratio (float): Fraction of the quota window currently used (`0.0`..`1.0+`).
        fill_color (int): 24-bit RGB accent hex color for the filled bar segment.
        exceeded (bool): Whether the user has reached or exceeded 100% of their quota.
    """
    pct = used_percent(used_ratio=used_ratio, exceeded=exceeded)
    track_left = _CARD_PAD_X
    track_right = _CANVAS_WIDTH - _CARD_PAD_X - _LABEL_RESERVE_X
    track_width = track_right - track_left
    track_top = (_CANVAS_HEIGHT - _TRACK_HEIGHT) // 2
    track_bottom = track_top + _TRACK_HEIGHT

    with Image.new(
        mode="RGBA", size=(_CANVAS_WIDTH, _CANVAS_HEIGHT), color=(0, 0, 0, 0)
    ) as canvas:
        draw = ImageDraw.Draw(im=canvas)
        draw.rounded_rectangle(
            xy=(
                _CARD_INSET,
                _CARD_INSET,
                _CANVAS_WIDTH - 1 - _CARD_INSET,
                _CANVAS_HEIGHT - 1 - _CARD_INSET,
            ),
            radius=_CARD_RADIUS,
            fill=_CARD_BG,
            outline=_CARD_BORDER,
            width=_CARD_BORDER_WIDTH,
        )
        draw.rounded_rectangle(
            xy=(track_left, track_top, track_right, track_bottom),
            radius=_TRACK_RADIUS,
            fill=_TRACK_BG,
        )

        if exceeded:
            fill_width = track_width
        elif pct > 0:
            clamped = min(max(used_ratio, 0.0), 0.99)
            fill_width = min(track_width, max(_TRACK_HEIGHT, round(track_width * clamped)))
        else:
            fill_width = 0

        if fill_width > 0:
            draw.rounded_rectangle(
                xy=(track_left, track_top, track_left + fill_width, track_bottom),
                radius=_TRACK_RADIUS,
                fill=_rgb_int_to_rgba(color=fill_color),
            )

        label = f"{pct}%"
        font = _load_bold_font(size=_FONT_SIZE)
        left, top, right, bottom = draw.textbbox(xy=(0, 0), text=label, font=font)
        text_x = _CANVAS_WIDTH - _CARD_PAD_X - (right - left) - left
        text_y = (_CANVAS_HEIGHT - (bottom - top)) / 2 - top
        draw.text(xy=(text_x, text_y), text=label, font=font, fill=_LABEL_COLOR)

        with (
            canvas.resize(
                size=(PROGRESS_BAR_WIDTH, PROGRESS_BAR_HEIGHT), resample=Image.Resampling.LANCZOS
            ) as rendered,
            BytesIO() as output,
        ):
            rendered.save(fp=output, format="PNG", optimize=True)
            return output.getvalue()
