"""Pillow font loading, text drawing, and 2x supersampled card primitives."""

from io import BytesIO
from typing import Final, Literal
from functools import cache
from collections.abc import Sequence

from PIL import Image, ImageOps, ImageDraw, ImageFont
import logfire

type Font = ImageFont.ImageFont | ImageFont.FreeTypeFont
type RGB = tuple[int, int, int]
type RGBA = tuple[int, int, int, int]

SUPERSAMPLE: Final[int] = 2

# Weights that have already warned. One warn per weight: every render calls load_font several
# times, and a deployment can be missing only the bold face.
_WARNED_FALLBACK_WEIGHTS: set[str] = set()

_SANS_BOLD_CANDIDATES: Final[tuple[str, ...]] = (
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc",
    "/usr/share/fonts/truetype/noto/NotoSansCJK-Bold.ttc",
    "NotoSansCJK-Bold.ttc",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    "DejaVuSans-Bold.ttf",
)
_SANS_REGULAR_CANDIDATES: Final[tuple[str, ...]] = (
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
    "/usr/share/fonts/truetype/noto/NotoSansCJK-Regular.ttc",
    "NotoSansCJK-Regular.ttc",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    "DejaVuSans.ttf",
)
_MONO_BOLD_CANDIDATES: Final[tuple[str, ...]] = (
    "/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf",
    "DejaVuSansMono-Bold.ttf",
    *_SANS_BOLD_CANDIDATES,
)
_MONO_REGULAR_CANDIDATES: Final[tuple[str, ...]] = (
    "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
    "DejaVuSansMono.ttf",
    *_SANS_REGULAR_CANDIDATES,
)


@cache
def load_font(size: int, bold: bool) -> Font:
    """Returns a CJK-capable sans font when available, else the Pillow default.

    Args:
        size (int): Font size in pixels.
        bold (bool): Whether to load the bold weight.
    """
    candidates = _SANS_BOLD_CANDIDATES if bold else _SANS_REGULAR_CANDIDATES
    for candidate in candidates:
        try:
            return ImageFont.truetype(font=candidate, size=size)
        except OSError:
            continue
    weight = "bold" if bold else "regular"
    if weight not in _WARNED_FALLBACK_WEIGHTS:
        _WARNED_FALLBACK_WEIGHTS.add(weight)
        logfire.warn(
            "No CJK font found; PNG renders fall back to the Pillow default",
            bold=bold,
            candidates=list(candidates),
        )
    return ImageFont.load_default()


@cache
def load_mono_font(size: int, bold: bool) -> Font:
    """Returns a monospace font for ASCII figures and stamps, falling back to CJK sans.

    Args:
        size (int): Font size in pixels.
        bold (bool): Whether to load the bold weight.
    """
    candidates = _MONO_BOLD_CANDIDATES if bold else _MONO_REGULAR_CANDIDATES
    for candidate in candidates:
        try:
            return ImageFont.truetype(font=candidate, size=size)
        except OSError:
            continue
    return load_font(size=size, bold=bold)


def text_width(draw: ImageDraw.ImageDraw, text: str, font: Font) -> int:
    """Returns the rendered pixel width of `text`.

    Args:
        draw (ImageDraw.ImageDraw): Drawing context used to measure `text`.
        text (str): Text to measure.
        font (Font): Font used to measure `text`.
    """
    bbox = draw.textbbox(xy=(0, 0), text=text, font=font)
    return int(bbox[2] - bbox[0])


def text_height(draw: ImageDraw.ImageDraw, text: str, font: Font) -> int:
    """Returns the rendered pixel height of `text`.

    Args:
        draw (ImageDraw.ImageDraw): Drawing context used to measure `text`.
        text (str): Text to measure.
        font (Font): Font used to measure `text`.
    """
    bbox = draw.textbbox(xy=(0, 0), text=text, font=font)
    return int(bbox[3] - bbox[1])


def fit_text(draw: ImageDraw.ImageDraw, text: str, font: Font, max_width: int) -> str:
    """Returns `text` truncated with an ellipsis to fit within `max_width` pixels.

    Args:
        draw (ImageDraw.ImageDraw): Drawing context used to measure `text`.
        text (str): Text to fit.
        font (Font): Font used to measure `text`.
        max_width (int): Maximum allowed width in pixels.
    """
    if text_width(draw=draw, text=text, font=font) <= max_width:
        return text
    suffix = "..."
    low = 0
    high = len(text)
    while low < high:
        midpoint = (low + high + 1) // 2
        candidate = f"{text[:midpoint]}{suffix}"
        if text_width(draw=draw, text=candidate, font=font) <= max_width:
            low = midpoint
        else:
            high = midpoint - 1
    if low == 0:
        return suffix
    return f"{text[:low]}{suffix}"


def draw_text_right(
    draw: ImageDraw.ImageDraw, text: str, xy: tuple[int, int], font: Font, fill: RGB | RGBA
) -> None:
    """Draws `text` with its right edge anchored at `xy`.

    Args:
        draw (ImageDraw.ImageDraw): Drawing context to draw on.
        text (str): Text to draw.
        xy (tuple[int, int]): Right-edge x and top y coordinates.
        font (Font): Font to render with.
        fill (RGB | RGBA): Fill color.
    """
    right, y = xy
    draw.text(
        xy=(right - text_width(draw=draw, text=text, font=font), y),
        text=text,
        font=font,
        fill=fill,
    )


def draw_text_center(
    draw: ImageDraw.ImageDraw, text: str, center: tuple[int, int], font: Font, fill: RGB | RGBA
) -> None:
    """Draws `text` centered horizontally around `center`.

    Args:
        draw (ImageDraw.ImageDraw): Drawing context to draw on.
        text (str): Text to draw.
        center (tuple[int, int]): Center x and top y coordinates.
        font (Font): Font to render with.
        fill (RGB | RGBA): Fill color.
    """
    x, y = center
    width = text_width(draw=draw, text=text, font=font)
    draw.text(xy=(x - width // 2, y), text=text, font=font, fill=fill)


def draw_text_centered_box(
    draw: ImageDraw.ImageDraw,
    text: str,
    box: tuple[int, int, int, int],
    font: Font,
    fill: RGB | RGBA,
) -> None:
    """Draws `text` centered horizontally and vertically inside `box`.

    Args:
        draw (ImageDraw.ImageDraw): Drawing context to draw on.
        text (str): Text to draw.
        box (tuple[int, int, int, int]): Bounding rectangle `(x0, y0, x1, y1)`.
        font (Font): Font to render with.
        fill (RGB | RGBA): Fill color.
    """
    x0, y0, x1, y1 = box
    left, top, right, bottom = draw.textbbox(xy=(0, 0), text=text, font=font)
    text_x = x0 + ((x1 - x0) - (right - left)) / 2 - left
    text_y = y0 + ((y1 - y0) - (bottom - top)) / 2 - top
    draw.text(xy=(text_x, text_y), text=text, font=font, fill=fill)


def _interpolate_stops(stops: Sequence[tuple[float, RGB]], t: float) -> RGB:
    """Linearly interpolates RGB color at normalized position `t` across ordered `(pos, RGB)` stops."""
    if t <= stops[0][0]:
        return stops[0][1]
    if t >= stops[-1][0]:
        return stops[-1][1]
    for index in range(len(stops) - 1):
        p0, c0 = stops[index]
        p1, c1 = stops[index + 1]
        if p0 <= t <= p1:
            span = max(p1 - p0, 1e-6)
            frac = (t - p0) / span
            return (
                round(c0[0] + (c1[0] - c0[0]) * frac),
                round(c0[1] + (c1[1] - c0[1]) * frac),
                round(c0[2] + (c1[2] - c0[2]) * frac),
            )
    return stops[-1][1]


def linear_gradient(
    size: tuple[int, int],
    stops: Sequence[tuple[float, RGB]],
    direction: Literal["diagonal", "vertical", "horizontal"] = "diagonal",
) -> Image.Image:
    """Returns an RGBA linear gradient image smoothly interpolated across `stops`.

    Renders a compact ramp and upscales with bilinear resampling so gradient generation stays
    sub-millisecond even at 2x supersampled dimensions.

    Args:
        size (tuple[int, int]): Output `(width, height)` in pixels.
        stops (Sequence[tuple[float, RGB]]): Ordered `(position_0_to_1, RGB)` color stops.
        direction (Literal["diagonal", "vertical", "horizontal"]): Gradient axis.
    """
    width, height = size
    if direction == "vertical":
        ramp_h = min(height, 128)
        ramp = Image.new(mode="RGBA", size=(1, ramp_h))
        pixels = [
            (*_interpolate_stops(stops=stops, t=y / max(ramp_h - 1, 1)), 255)
            for y in range(ramp_h)
        ]
        ramp.putdata(pixels)
        return ramp.resize(size=(width, height), resample=Image.Resampling.BILINEAR)
    if direction == "horizontal":
        ramp_w = min(width, 128)
        ramp = Image.new(mode="RGBA", size=(ramp_w, 1))
        pixels = [
            (*_interpolate_stops(stops=stops, t=x / max(ramp_w - 1, 1)), 255)
            for x in range(ramp_w)
        ]
        ramp.putdata(pixels)
        return ramp.resize(size=(width, height), resample=Image.Resampling.BILINEAR)

    grid_w = 64
    grid_h = max(32, round(64 * height / max(width, 1)))
    grid = Image.new(mode="RGBA", size=(grid_w, grid_h))
    denom = max((grid_w - 1) + (grid_h - 1), 1)
    pixels = [
        (*_interpolate_stops(stops=stops, t=(x + y) / denom), 255)
        for y in range(grid_h)
        for x in range(grid_w)
    ]
    grid.putdata(pixels)
    return grid.resize(size=(width, height), resample=Image.Resampling.BILINEAR)


def round_corners(image: Image.Image, radius: int) -> Image.Image:
    """Returns a copy of `image` clipped to a rounded rectangle with transparent corners.

    Args:
        image (Image.Image): Source image to clip.
        radius (int): Corner radius in pixels.
    """
    rgba = image.convert("RGBA")
    mask = Image.new(mode="L", size=rgba.size, color=0)
    mask_draw = ImageDraw.Draw(im=mask)
    mask_draw.rounded_rectangle(
        xy=(0, 0, rgba.size[0] - 1, rgba.size[1] - 1), radius=radius, fill=255
    )
    output = Image.new(mode="RGBA", size=rgba.size, color=(0, 0, 0, 0))
    output.paste(rgba, (0, 0), mask)
    return output


def finalize_png(canvas: Image.Image, target_size: tuple[int, int]) -> bytes:
    """Downscales a supersampled RGBA `canvas` to `target_size` and encodes compact PNG bytes.

    Args:
        canvas (Image.Image): High-resolution rendered canvas.
        target_size (tuple[int, int]): Final logical `(width, height)` in pixels.
    """
    with (
        canvas.resize(size=target_size, resample=Image.Resampling.LANCZOS) as rendered,
        BytesIO() as output,
    ):
        rendered.save(fp=output, format="PNG", optimize=True)
        return output.getvalue()


def make_circular_avatar(  # noqa: PLR0913 -- avatar renderer takes raw bytes, fallback styling, and optional ring
    avatar_bytes: bytes | None,
    diameter: int,
    fallback_initial: str,
    fallback_bg: RGB,
    ring_color: RGBA | None = None,
    ring_width: int = 0,
) -> Image.Image:
    """Returns a circular RGBA avatar image, falling back to a monogram badge on missing/bad bytes.

    Args:
        avatar_bytes (bytes | None): Raw downloaded image bytes, or None to use monogram fallback.
        diameter (int): Output square diameter in pixels.
        fallback_initial (str): Single character drawn on the monogram fallback.
        fallback_bg (RGB): Background RGB color for the monogram fallback circle.
        ring_color (RGBA | None): Optional border ring color drawn around the circle edge.
        ring_width (int): Border ring width in pixels when `ring_color` is set.
    """
    inner = Image.new(mode="RGBA", size=(diameter, diameter), color=(*fallback_bg, 255))
    decoded = False
    if avatar_bytes:
        try:
            with Image.open(BytesIO(avatar_bytes)) as opened:
                fitted = ImageOps.fit(
                    image=opened.convert("RGBA"),
                    size=(diameter, diameter),
                    method=Image.Resampling.LANCZOS,
                )
                inner.paste(fitted, (0, 0))
                decoded = True
        except Exception:
            # Broad on purpose: remote avatar bytes can be truncated, unsupported, or corrupt;
            # fall back to the deterministic monogram circle instead of breaking the board.
            decoded = False

    if not decoded:
        monogram_draw = ImageDraw.Draw(im=inner)
        initial = (fallback_initial.strip()[:1] or "?").upper()
        monogram_font = load_font(size=max(14, round(diameter * 0.44)), bold=True)
        draw_text_centered_box(
            draw=monogram_draw,
            text=initial,
            box=(0, 0, diameter, diameter),
            font=monogram_font,
            fill=(255, 255, 255, 255),
        )

    mask = Image.new(mode="L", size=(diameter, diameter), color=0)
    mask_draw = ImageDraw.Draw(im=mask)
    mask_draw.ellipse(xy=(0, 0, diameter - 1, diameter - 1), fill=255)
    avatar = Image.new(mode="RGBA", size=(diameter, diameter), color=(0, 0, 0, 0))
    avatar.paste(inner, (0, 0), mask)

    if ring_color is not None and ring_width > 0:
        ring_draw = ImageDraw.Draw(im=avatar)
        inset = ring_width // 2
        ring_draw.ellipse(
            xy=(inset, inset, diameter - 1 - inset, diameter - 1 - inset),
            outline=ring_color,
            width=ring_width,
        )
    return avatar
