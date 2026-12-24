"""Pure Pillow 2x-supersampled renderer for the 5 vertical (1080x1620) annual recap PNG cards.

Stays 100% Discord-free and avoids emoji glyphs (which render as tofu boxes under Linux Noto
Sans CJK) by drawing crisp geometric vector icons and badges directly onto the supersampled
RGBA canvas. Also renders the consolidated 5-in-1 `share_card.png`.
"""

from io import BytesIO
import math
from typing import Final, Literal
from functools import cache
from collections.abc import Sequence

from PIL import Image, ImageOps, ImageDraw, ImageFont
import logfire

from discordbot.services.recap.models import (
    RecapAward,
    UserRecapCopy,
    UserRecapStats,
    RecapAwardTheme,
)

type Font = ImageFont.ImageFont | ImageFont.FreeTypeFont
type RGB = tuple[int, int, int]
type RGBA = tuple[int, int, int, int]
type IconKind = Literal[
    "paw", "clock", "spark", "trophy", "id", "gold", "coral", "emerald", "cyan"
]

TARGET_WIDTH: Final[int] = 1080
TARGET_HEIGHT: Final[int] = 1620
TARGET_SIZE: Final[tuple[int, int]] = (TARGET_WIDTH, TARGET_HEIGHT)

# Design coordinates are authored in a 540x810 logical grid; multiplying by 4 yields a 2160x3240
# canvas (2x supersampled over the final 1080x1620 PNG).
_SCALE: Final[int] = 4
_CANVAS_SIZE: Final[tuple[int, int]] = (540 * _SCALE, 810 * _SCALE)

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

_PHRASE_COLORS: Final[tuple[RGB, ...]] = (
    (251, 113, 133),
    (249, 115, 22),
    (251, 191, 36),
    (232, 121, 249),
    (56, 189, 248),
)
_RADAR_COLORS: Final[tuple[RGB, ...]] = (
    (251, 113, 133),
    (245, 158, 11),
    (167, 139, 250),
    (56, 189, 248),
)
_AWARD_PALETTE: Final[dict[RecapAwardTheme, tuple[RGB, RGB, RGB, RGBA]]] = {
    "gold": ((58, 42, 16), (17, 22, 32), (253, 230, 138), (251, 191, 36, 110)),
    "coral": ((62, 20, 34), (21, 16, 30), (253, 164, 175), (251, 113, 133, 110)),
    "emerald": ((14, 52, 42), (12, 24, 24), (110, 231, 183), (52, 211, 153, 110)),
    "cyan": ((14, 46, 66), (13, 22, 36), (125, 211, 252), (56, 189, 248, 110)),
}


def _s(value: float) -> int:
    """Scales a 540x810 logical coordinate or dimension to canvas pixels."""
    return round(value * _SCALE)


@cache
def _load_font(size: int, bold: bool) -> Font:
    """Loads Noto Sans CJK (or DejaVu / Pillow default fallback) at pixel `size`."""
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
            "No CJK font found; recap PNG renders fall back to Pillow default",
            bold=bold,
            candidates=list(candidates),
        )
    return ImageFont.load_default()


@cache
def _load_mono(size: int) -> Font:
    """Loads a bold monospace font for ASCII figures and stamps."""
    for candidate in _MONO_BOLD_CANDIDATES:
        try:
            return ImageFont.truetype(font=candidate, size=size)
        except OSError:
            continue
    return _load_font(size=size, bold=True)


def _font(pt: float, bold: bool = False) -> Font:
    """Returns a scaled sans font matching a logical point size on the 540x810 grid."""
    return _load_font(size=max(12, _s(pt)), bold=bold)


def _mono(pt: float) -> Font:
    """Returns a scaled bold monospace font matching a logical point size."""
    return _load_mono(size=max(12, _s(pt)))


def _text_width(draw: ImageDraw.ImageDraw, text: str, font: Font) -> int:
    """Returns rendered pixel width of `text`."""
    if not text:
        return 0
    left, _, right, _ = draw.textbbox(xy=(0, 0), text=text, font=font)
    return int(right - left)


def _text_height(draw: ImageDraw.ImageDraw, text: str, font: Font) -> int:
    """Returns rendered pixel height of `text`."""
    if not text:
        return 0
    _, top, _, bottom = draw.textbbox(xy=(0, 0), text=text, font=font)
    return int(bottom - top)


def _fit_text(draw: ImageDraw.ImageDraw, text: str, font: Font, max_width: int) -> str:
    """Truncates `text` with `...` so it fits within `max_width` canvas pixels."""
    if _text_width(draw=draw, text=text, font=font) <= max_width:
        return text
    suffix = "..."
    low = 0
    high = len(text)
    while low < high:
        mid = (low + high + 1) // 2
        candidate = f"{text[:mid]}{suffix}"
        if _text_width(draw=draw, text=candidate, font=font) <= max_width:
            low = mid
        else:
            high = mid - 1
    return suffix if low == 0 else f"{text[:low]}{suffix}"


def _wrap_cjk(
    draw: ImageDraw.ImageDraw, text: str, font: Font, max_width: int, max_lines: int
) -> list[str]:
    """Wraps CJK or mixed text cleanly to at most `max_lines` lines within `max_width` pixels."""
    lines: list[str] = []
    for raw_para in text.replace("\r\n", "\n").split("\n"):
        para = raw_para.strip()
        if not para:
            continue
        current = ""
        for ch in para:
            candidate = f"{current}{ch}"
            if current and _text_width(draw=draw, text=candidate, font=font) > max_width:
                lines.append(current)
                current = ch.lstrip() if ch == " " else ch
                if len(lines) == max_lines:
                    break
            else:
                current = candidate
        if len(lines) < max_lines and current:
            lines.append(current)
        if len(lines) >= max_lines:
            break

    if not lines:
        return [""]
    lines = lines[:max_lines]
    rebuilt_len = sum(len(line) for line in lines)
    original_len = len(text.replace("\n", "").replace("\r", "").strip())
    if rebuilt_len < original_len:
        lines[-1] = _fit_text(draw=draw, text=f"{lines[-1]}...", font=font, max_width=max_width)
    else:
        lines[-1] = _fit_text(draw=draw, text=lines[-1], font=font, max_width=max_width)
    return lines


def _draw_text_centered_box(
    draw: ImageDraw.ImageDraw, text: str, box: tuple[int, int, int, int], font: Font, fill: RGBA
) -> None:
    """Draws `text` horizontally and vertically centered inside `box`."""
    x0, y0, x1, y1 = box
    left, top, right, bottom = draw.textbbox(xy=(0, 0), text=text, font=font)
    tx = x0 + ((x1 - x0) - (right - left)) / 2 - left
    ty = y0 + ((y1 - y0) - (bottom - top)) / 2 - top
    draw.text(xy=(tx, ty), text=text, font=font, fill=fill)


def _draw_text_right(  # noqa: PLR0913 -- drawing primitive requiring canvas, text, position, font, and fill
    draw: ImageDraw.ImageDraw, text: str, right_x: int, y: int, font: Font, fill: RGBA
) -> None:
    """Draws `text` with its right edge aligned to `right_x`."""
    width = _text_width(draw=draw, text=text, font=font)
    draw.text(xy=(right_x - width, y), text=text, font=font, fill=fill)


def _interpolate_stops(stops: Sequence[tuple[float, RGB]], t: float) -> RGB:
    """Linearly interpolates RGB color at normalized position `t` across ordered stops."""
    if t <= stops[0][0]:
        return stops[0][1]
    if t >= stops[-1][0]:
        return stops[-1][1]
    for index in range(len(stops) - 1):
        p0, c0 = stops[index]
        p1, c1 = stops[index + 1]
        if p0 <= t <= p1:
            frac = (t - p0) / max(p1 - p0, 1e-6)
            return (
                round(c0[0] + (c1[0] - c0[0]) * frac),
                round(c0[1] + (c1[1] - c0[1]) * frac),
                round(c0[2] + (c1[2] - c0[2]) * frac),
            )
    return stops[-1][1]


def _linear_gradient(
    size: tuple[int, int],
    stops: Sequence[tuple[float, RGB]],
    direction: Literal["vertical", "horizontal", "diagonal"] = "vertical",
) -> Image.Image:
    """Builds a smooth RGBA linear gradient image via compact ramp upscaling."""
    width, height = size
    if direction == "vertical":
        ramp_h = min(height, 128)
        ramp = Image.new(mode="RGBA", size=(1, ramp_h))
        ramp.putdata([
            (*_interpolate_stops(stops=stops, t=y / max(ramp_h - 1, 1)), 255)
            for y in range(ramp_h)
        ])
        return ramp.resize(size=(width, height), resample=Image.Resampling.BILINEAR)
    if direction == "horizontal":
        ramp_w = min(width, 128)
        ramp = Image.new(mode="RGBA", size=(ramp_w, 1))
        ramp.putdata([
            (*_interpolate_stops(stops=stops, t=x / max(ramp_w - 1, 1)), 255)
            for x in range(ramp_w)
        ])
        return ramp.resize(size=(width, height), resample=Image.Resampling.BILINEAR)
    grid_w = 48
    grid_h = max(32, round(48 * height / max(width, 1)))
    grid = Image.new(mode="RGBA", size=(grid_w, grid_h))
    denom = max((grid_w - 1) + (grid_h - 1), 1)
    grid.putdata([
        (*_interpolate_stops(stops=stops, t=(x + y) / denom), 255)
        for y in range(grid_h)
        for x in range(grid_w)
    ])
    return grid.resize(size=(width, height), resample=Image.Resampling.BILINEAR)


def _alpha_vertical_scrim(
    size: tuple[int, int], color: RGB, alpha_stops: Sequence[tuple[float, int]]
) -> Image.Image:
    """Builds a vertical gradient overlay with varying alpha channel."""
    width, height = size
    ramp_h = 160
    ramp = Image.new(mode="RGBA", size=(1, ramp_h))
    pixels: list[RGBA] = []
    for y in range(ramp_h):
        t = y / max(ramp_h - 1, 1)
        alpha = alpha_stops[-1][1]
        if t <= alpha_stops[0][0]:
            alpha = alpha_stops[0][1]
        else:
            for index in range(len(alpha_stops) - 1):
                p0, a0 = alpha_stops[index]
                p1, a1 = alpha_stops[index + 1]
                if p0 <= t <= p1:
                    frac = (t - p0) / max(p1 - p0, 1e-6)
                    alpha = round(a0 + (a1 - a0) * frac)
                    break
        pixels.append((*color, alpha))
    ramp.putdata(pixels)
    return ramp.resize(size=(width, height), resample=Image.Resampling.BILINEAR)


def _paste_radial_glow(
    canvas: Image.Image,
    center_logical: tuple[float, float],
    radius_logical: float,
    color: RGB,
    max_alpha: int,
) -> None:
    """Composites a soft radial ambient glow onto `canvas`."""
    grid = 64
    glow = Image.new(mode="RGBA", size=(grid, grid), color=(0, 0, 0, 0))
    half = (grid - 1) / 2.0
    pixels: list[RGBA] = []
    for y in range(grid):
        dy = (y - half) / half
        for x in range(grid):
            dx = (x - half) / half
            dist = math.hypot(dx, dy)
            if dist >= 1.0:
                pixels.append((0, 0, 0, 0))
            else:
                pixels.append((*color, round(max_alpha * ((1.0 - dist) ** 2.2))))
    glow.putdata(pixels)
    diameter = _s(radius_logical * 2)
    resized = glow.resize(size=(diameter, diameter), resample=Image.Resampling.BILINEAR)
    canvas.alpha_composite(
        im=resized,
        dest=(_s(center_logical[0] - radius_logical), _s(center_logical[1] - radius_logical)),
    )


def _draw_glass_panel(  # noqa: PLR0913 -- visual primitive taking rect, fill, border, and radius
    canvas: Image.Image,
    box_logical: tuple[float, float, float, float],
    fill: RGBA = (15, 20, 34, 178),
    outline: RGBA = (255, 255, 255, 34),
    radius_logical: float = 16.0,
    outline_width: float = 1.2,
) -> None:
    """Draws an alpha-composited rounded glass panel onto `canvas`."""
    x0, y0, x1, y1 = (_s(v) for v in box_logical)
    w = max(1, x1 - x0)
    h = max(1, y1 - y0)
    overlay = Image.new(mode="RGBA", size=(w, h), color=(0, 0, 0, 0))
    ImageDraw.Draw(im=overlay).rounded_rectangle(
        xy=(0, 0, w - 1, h - 1),
        radius=_s(radius_logical),
        fill=fill,
        outline=outline,
        width=max(1, _s(outline_width)),
    )
    canvas.alpha_composite(im=overlay, dest=(x0, y0))


def _draw_gradient_panel(  # noqa: PLR0913 -- visual primitive taking rect, gradient colors, border, and alpha
    canvas: Image.Image,
    box_logical: tuple[float, float, float, float],
    top_color: RGB,
    bottom_color: RGB,
    outline: RGBA,
    radius_logical: float = 16.0,
    alpha: int = 232,
) -> None:
    """Draws a rounded gradient card with a colored border onto `canvas`."""
    x0, y0, x1, y1 = (_s(v) for v in box_logical)
    w = max(1, x1 - x0)
    h = max(1, y1 - y0)
    grad = _linear_gradient(
        size=(w, h), stops=((0.0, top_color), (1.0, bottom_color)), direction="diagonal"
    )
    if alpha < 255:
        r, g, b, _ = grad.split()
        grad = Image.merge(
            mode="RGBA", bands=(r, g, b, Image.new(mode="L", size=(w, h), color=alpha))
        )
    mask = Image.new(mode="L", size=(w, h), color=0)
    ImageDraw.Draw(im=mask).rounded_rectangle(
        xy=(0, 0, w - 1, h - 1), radius=_s(radius_logical), fill=255
    )
    clipped = Image.new(mode="RGBA", size=(w, h), color=(0, 0, 0, 0))
    clipped.paste(grad, (0, 0), mask)
    ImageDraw.Draw(im=clipped).rounded_rectangle(
        xy=(0, 0, w - 1, h - 1), radius=_s(radius_logical), outline=outline, width=max(1, _s(1.25))
    )
    canvas.alpha_composite(im=clipped, dest=(x0, y0))


def _make_circular_avatar(  # noqa: PLR0913 -- avatar styling parameters
    avatar_bytes: bytes | None,
    diameter: int,
    fallback_initial: str,
    fallback_bg: RGB,
    ring_color: RGBA | None = None,
    ring_width: int = 0,
) -> Image.Image:
    """Returns a circular RGBA avatar image, falling back cleanly to a monogram circle."""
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
            # Broad on purpose: corrupt or unsupported avatar bytes degrade to monogram fallback.
            decoded = False
    if not decoded:
        mdraw = ImageDraw.Draw(im=inner)
        initial = (fallback_initial.strip()[:1] or "M").upper()
        mfont = _load_font(size=max(14, round(diameter * 0.44)), bold=True)
        _draw_text_centered_box(
            draw=mdraw,
            text=initial,
            box=(0, 0, diameter, diameter),
            font=mfont,
            fill=(255, 255, 255, 255),
        )
    mask = Image.new(mode="L", size=(diameter, diameter), color=0)
    ImageDraw.Draw(im=mask).ellipse(xy=(0, 0, diameter - 1, diameter - 1), fill=255)
    avatar = Image.new(mode="RGBA", size=(diameter, diameter), color=(0, 0, 0, 0))
    avatar.paste(inner, (0, 0), mask)
    if ring_color is not None and ring_width > 0:
        inset = ring_width // 2
        ImageDraw.Draw(im=avatar).ellipse(
            xy=(inset, inset, diameter - 1 - inset, diameter - 1 - inset),
            outline=ring_color,
            width=ring_width,
        )
    return avatar


def _draw_vector_icon(  # noqa: PLR0913 -- icon primitive taking draw context, center, size, kind, and color
    draw: ImageDraw.ImageDraw, cx: int, cy: int, size: int, kind: IconKind, color: RGBA
) -> None:
    """Draws a crisp geometric vector icon without relying on emoji font glyphs."""
    r = size // 2
    if kind == "paw":
        draw.ellipse(xy=(cx - r * 0.55, cy - r * 0.15, cx + r * 0.55, cy + r * 0.72), fill=color)
        for ox, oy in ((-0.52, -0.45), (0.0, -0.68), (0.52, -0.45)):
            tr = max(2, round(r * 0.24))
            draw.ellipse(
                xy=(cx + r * ox - tr, cy + r * oy - tr, cx + r * ox + tr, cy + r * oy + tr),
                fill=color,
            )
    elif kind == "clock":
        lw = max(2, size // 8)
        draw.ellipse(xy=(cx - r, cy - r, cx + r, cy + r), outline=color, width=lw)
        draw.line(xy=[(cx, cy), (cx, cy - round(r * 0.58))], fill=color, width=lw)
        draw.line(xy=[(cx, cy), (cx + round(r * 0.45), cy + round(r * 0.2))], fill=color, width=lw)
    elif kind in ("spark", "gold"):
        pts = [
            (cx, cy - r),
            (cx + round(r * 0.34), cy - round(r * 0.34)),
            (cx + r, cy),
            (cx + round(r * 0.34), cy + round(r * 0.34)),
            (cx, cy + r),
            (cx - round(r * 0.34), cy + round(r * 0.34)),
            (cx - r, cy),
            (cx - round(r * 0.34), cy - round(r * 0.34)),
        ]
        draw.polygon(xy=pts, fill=color)
    elif kind in ("trophy", "emerald"):
        pts = [
            (cx - r, cy - round(r * 0.75)),
            (cx + r, cy - round(r * 0.75)),
            (cx + round(r * 0.55), cy + round(r * 0.15)),
            (cx - round(r * 0.55), cy + round(r * 0.15)),
        ]
        draw.polygon(xy=pts, fill=color)
        lw = max(2, size // 6)
        draw.line(xy=[(cx, cy + round(r * 0.1)), (cx, cy + round(r * 0.75))], fill=color, width=lw)
        draw.line(
            xy=[
                (cx - round(r * 0.55), cy + round(r * 0.78)),
                (cx + round(r * 0.55), cy + round(r * 0.78)),
            ],
            fill=color,
            width=lw,
        )
    elif kind == "coral":
        pts = [(cx, cy - r), (cx + round(r * 0.78), cy), (cx, cy + r), (cx - round(r * 0.78), cy)]
        draw.polygon(xy=pts, fill=color)
    elif kind == "cyan":
        pts = [
            (cx + round(r * math.cos(math.radians(a))), cy + round(r * math.sin(math.radians(a))))
            for a in range(-90, 270, 60)
        ]
        draw.polygon(xy=pts, fill=color)
    else:
        lw = max(2, size // 8)
        draw.rounded_rectangle(
            xy=(cx - r, cy - round(r * 0.72), cx + r, cy + round(r * 0.72)),
            radius=max(2, size // 5),
            outline=color,
            width=lw,
        )
        draw.ellipse(
            xy=(
                cx - round(r * 0.65),
                cy - round(r * 0.25),
                cx - round(r * 0.15),
                cy + round(r * 0.25),
            ),
            fill=color,
        )
        draw.line(
            xy=[
                (cx + round(r * 0.05), cy - round(r * 0.15)),
                (cx + round(r * 0.65), cy - round(r * 0.15)),
            ],
            fill=color,
            width=lw,
        )
        draw.line(
            xy=[
                (cx + round(r * 0.05), cy + round(r * 0.22)),
                (cx + round(r * 0.5), cy + round(r * 0.22)),
            ],
            fill=color,
            width=lw,
        )


def _draw_chrome(  # noqa: PLR0913 -- shared topbar/footer chrome parameters
    canvas: Image.Image,
    pill_text: str,
    icon_kind: Literal["paw", "clock", "spark", "trophy", "id"],
    icon_color: RGBA,
    page_index: int,
    footer_left: str,
    year: int,
) -> None:
    """Draws the consistent top pill bar and bottom footer hairline on every story card."""
    draw = ImageDraw.Draw(im=canvas)
    pill_font = _font(pt=10.8, bold=True)
    text_w = _text_width(draw=draw, text=pill_text, font=pill_font)
    pill_w_logical = 34 + (text_w / _SCALE) + 14
    _draw_glass_panel(
        canvas=canvas,
        box_logical=(30, 26, 30 + pill_w_logical, 54),
        fill=(255, 255, 255, 26),
        outline=(255, 255, 255, 48),
        radius_logical=14.0,
        outline_width=1.0,
    )
    draw = ImageDraw.Draw(im=canvas)
    _draw_vector_icon(
        draw=draw, cx=_s(45), cy=_s(40), size=_s(11), kind=icon_kind, color=icon_color
    )
    _draw_text_centered_box(
        draw=draw,
        text=pill_text,
        box=(_s(55), _s(26), _s(30 + pill_w_logical - 10), _s(54)),
        font=pill_font,
        fill=(248, 250, 252, 245),
    )
    _draw_text_right(
        draw=draw,
        text=f"{page_index:02d} / 05",
        right_x=_s(510),
        y=_s(33),
        font=_mono(pt=11.0),
        fill=(255, 255, 255, 160),
    )

    draw.line(
        xy=[(_s(30), _s(754)), (_s(510), _s(754))], fill=(255, 255, 255, 32), width=max(1, _s(1))
    )
    footer_font = _mono(pt=9.2)
    draw.text(
        xy=(_s(30), _s(766)),
        text=_fit_text(draw=draw, text=footer_left, font=footer_font, max_width=_s(380)),
        font=footer_font,
        fill=(255, 255, 255, 128),
    )
    _draw_text_right(
        draw=draw,
        text=f"破貓 {year}",
        right_x=_s(510),
        y=_s(764),
        font=_font(pt=10.0, bold=True),
        fill=(255, 255, 255, 140),
    )


def _draw_dashed_line(  # noqa: PLR0913 -- geometric line parameters
    draw: ImageDraw.ImageDraw, x0: int, x1: int, y: int, color: RGBA, dash: int = 18, gap: int = 14
) -> None:
    """Draws a crisp horizontal dashed divider line."""
    cur = x0
    width = max(1, _s(1))
    while cur < x1:
        draw.line(xy=[(cur, y), (min(x1, cur + dash), y)], fill=color, width=width)
        cur += dash + gap


def _finalize_png(canvas: Image.Image) -> bytes:
    """Downscales the 2x supersampled RGBA canvas to 1080x1620 PNG bytes."""
    with (
        canvas.resize(size=TARGET_SIZE, resample=Image.Resampling.LANCZOS) as rendered,
        BytesIO() as output,
    ):
        rendered.save(fp=output, format="PNG", optimize=True)
        return output.getvalue()


def _format_short_date_range(stats: UserRecapStats) -> str:
    """Formats the active date span compactly for Card 1, Card 2, and Share Card headers."""
    if stats.first_message_date and stats.last_message_date:
        start = stats.first_message_date.replace("-", "/")
        end = stats.last_message_date[5:].replace("-", "/")
        return f"{start} - {end}"
    return f"{stats.year}/01/01 - 12/31"


def _draw_card_1_background(cover_art: bytes | None) -> Image.Image:
    """Builds the Card 1 background canvas with full-bleed cover art or geometric gradient."""
    canvas = _linear_gradient(
        size=_CANVAS_SIZE,
        stops=((0.0, (9, 12, 24)), (0.5, (18, 16, 38)), (1.0, (8, 10, 18))),
        direction="diagonal",
    )
    art_loaded = False
    if cover_art:
        try:
            with Image.open(BytesIO(cover_art)) as opened:
                fitted = ImageOps.fit(
                    image=opened.convert("RGBA"),
                    size=_CANVAS_SIZE,
                    method=Image.Resampling.LANCZOS,
                    centering=(0.5, 0.44),
                )
                canvas.paste(fitted, (0, 0))
                art_loaded = True
        except Exception:
            # Broad on purpose: corrupt artwork bytes degrade to geometric gradient cover.
            art_loaded = False

    if not art_loaded:
        _paste_radial_glow(
            canvas=canvas,
            center_logical=(420, 140),
            radius_logical=240,
            color=(245, 158, 11),
            max_alpha=95,
        )
        _paste_radial_glow(
            canvas=canvas,
            center_logical=(120, 440),
            radius_logical=260,
            color=(139, 92, 246),
            max_alpha=88,
        )
        _paste_radial_glow(
            canvas=canvas,
            center_logical=(360, 620),
            radius_logical=220,
            color=(56, 189, 248),
            max_alpha=68,
        )
        arc_layer = Image.new(mode="RGBA", size=_CANVAS_SIZE, color=(0, 0, 0, 0))
        adraw = ImageDraw.Draw(im=arc_layer)
        for radius, alpha in ((130, 52), (185, 34), (245, 22)):
            adraw.ellipse(
                xy=(_s(270 - radius), _s(330 - radius), _s(270 + radius), _s(330 + radius)),
                outline=(251, 191, 36, alpha),
                width=max(2, _s(1.2)),
            )
        canvas.alpha_composite(im=arc_layer)

    scrim = _alpha_vertical_scrim(
        size=_CANVAS_SIZE,
        color=(8, 10, 20),
        alpha_stops=((0.0, 224), (0.24, 92), (0.46, 22), (0.64, 150), (0.84, 242), (1.0, 253)),
    )
    canvas.alpha_composite(im=scrim)
    return canvas


def _draw_card_1_bottom_block(
    canvas: Image.Image, stats: UserRecapStats, copy: UserRecapCopy
) -> None:
    """Draws Card 1's eyebrow badge, auto-scaled annual title, 2-line subtitle, and 3 chips."""
    draw = ImageDraw.Draw(im=canvas)
    eyebrow_text = f"{stats.year} 年度專屬稱號"
    eyebrow_font = _font(pt=10.8, bold=True)
    ew = _text_width(draw=draw, text=eyebrow_text, font=eyebrow_font) / _SCALE + 24
    _draw_glass_panel(
        canvas=canvas,
        box_logical=(30, 482, 30 + ew, 508),
        fill=(245, 158, 11, 56),
        outline=(251, 191, 36, 130),
        radius_logical=13.0,
        outline_width=1.1,
    )
    draw = ImageDraw.Draw(im=canvas)
    _draw_text_centered_box(
        draw=draw,
        text=eyebrow_text,
        box=(_s(30), _s(482), _s(30 + ew), _s(508)),
        font=eyebrow_font,
        fill=(253, 230, 138, 255),
    )

    title_text = copy.annual_title.strip() or f"{stats.year} 年度主角"
    title_pt = 44.0
    while title_pt > 26.0 and _text_width(
        draw=draw, text=title_text, font=_font(pt=title_pt, bold=True)
    ) > _s(480):
        title_pt -= 2.0
    title_font = _font(pt=title_pt, bold=True)
    fitted_title = _fit_text(draw=draw, text=title_text, font=title_font, max_width=_s(480))
    draw.text(xy=(_s(32), _s(522)), text=fitted_title, font=title_font, fill=(0, 0, 0, 150))
    draw.text(xy=(_s(30), _s(520)), text=fitted_title, font=title_font, fill=(254, 243, 199, 255))

    sub_font = _font(pt=13.5, bold=False)
    for idx, line in enumerate(
        _wrap_cjk(
            draw=draw, text=copy.cover_subtitle, font=sub_font, max_width=_s(476), max_lines=2
        )
    ):
        draw.text(
            xy=(_s(30), _s(584 + idx * 23)), text=line, font=sub_font, fill=(241, 245, 249, 224)
        )

    bot_stat_val = stats.bot_reply_count if stats.bot_reply_count > 0 else stats.bot_feature_count
    chips = (
        (f"{stats.total_msgs:,}", "則", "今年總發言"),
        (f"{stats.longest_streak}", "天", "最長連續出沒"),
        (f"{bot_stat_val:,}", "次", "與破貓互動"),
    )
    for idx, (val, unit, label) in enumerate(chips):
        cx0 = 30.0 + idx * 164.0
        _draw_glass_panel(
            canvas=canvas,
            box_logical=(cx0, 650, cx0 + 152.0, 728),
            fill=(15, 20, 34, 205),
            outline=(255, 255, 255, 44),
            radius_logical=14.0,
            outline_width=1.1,
        )
        draw = ImageDraw.Draw(im=canvas)
        vfont = _font(pt=20.0, bold=True)
        fitted_val = _fit_text(draw=draw, text=val, font=vfont, max_width=_s(110))
        draw.text(
            xy=(_s(cx0 + 13), _s(662)), text=fitted_val, font=vfont, fill=(255, 255, 255, 255)
        )
        vw = _text_width(draw=draw, text=fitted_val, font=vfont)
        draw.text(
            xy=(_s(cx0 + 13) + vw + _s(3), _s(671)),
            text=unit,
            font=_font(pt=11.0, bold=True),
            fill=(251, 191, 36, 255),
        )
        draw.text(
            xy=(_s(cx0 + 13), _s(698)), text=label, font=_font(pt=10.5), fill=(203, 213, 225, 180)
        )


def _render_card_1(
    stats: UserRecapStats,
    copy: UserRecapCopy,
    cover_art: bytes | None,
    user_avatar: bytes | None,
    bot_avatar: bytes | None,
) -> bytes:
    """Renders Card 1: Full-bleed cover art, scrim, avatars, annual title, subtitle, and 3 chips."""
    canvas = _draw_card_1_background(cover_art=cover_art)
    _draw_chrome(
        canvas=canvas,
        pill_text=f"破貓 \u00d7 {stats.year} 年度回顧",
        icon_kind="paw",
        icon_color=(251, 191, 36, 255),
        page_index=1,
        footer_left="PERSONAL WRAPPED · PRIVATE EDITION",
        year=stats.year,
    )

    display = stats.display_name or stats.username or f"User {stats.user_id}"
    canvas.alpha_composite(
        im=_make_circular_avatar(
            avatar_bytes=user_avatar,
            diameter=_s(58),
            fallback_initial=display,
            fallback_bg=(99, 102, 241),
            ring_color=(251, 191, 36, 255),
            ring_width=_s(2.5),
        ),
        dest=(_s(30), _s(72)),
    )
    canvas.alpha_composite(
        im=_make_circular_avatar(
            avatar_bytes=bot_avatar,
            diameter=_s(24),
            fallback_initial="貓",
            fallback_bg=(245, 158, 11),
            ring_color=(9, 11, 20, 255),
            ring_width=_s(2.0),
        ),
        dest=(_s(68), _s(110)),
    )

    draw = ImageDraw.Draw(im=canvas)
    uname_font = _font(pt=21.0, bold=True)
    draw.text(
        xy=(_s(104), _s(74)),
        text=_fit_text(draw=draw, text=display, font=uname_font, max_width=_s(404)),
        font=uname_font,
        fill=(255, 255, 255, 255),
    )
    handle_prefix = f"@{stats.username} · " if stats.username else ""
    sub_meta = (
        f"{handle_prefix}{_format_short_date_range(stats=stats)} · {stats.active_days} 個活躍日"
    )
    draw.text(
        xy=(_s(104), _s(106)),
        text=_fit_text(draw=draw, text=sub_meta, font=_font(pt=11.0), max_width=_s(404)),
        font=_font(pt=11.0),
        fill=(226, 232, 240, 200),
    )

    _draw_card_1_bottom_block(canvas=canvas, stats=stats, copy=copy)
    return _finalize_png(canvas=canvas)


def _draw_card_2_kpis(canvas: Image.Image, stats: UserRecapStats) -> None:
    """Draws the 3 KPI glass cards on Card 2."""
    streak_note = (
        f"一路連登到 {stats.streak_end_date[5:].replace('-', '/')}"
        if stats.streak_end_date
        else "持續累積紀錄"
    )
    peak_val = f"{stats.peak_day.count:,} 則" if stats.peak_day else "0 則"
    peak_note = (
        f"{stats.peak_day.date[5:].replace('-', '/')} 單日最高潮"
        if stats.peak_day
        else "尚無高峰日"
    )
    kpis = (
        (f"{stats.longest_streak} 天", "最長連續出沒", streak_note, (190, 242, 100, 255)),
        (peak_val, "年度最狂單日", peak_note, (253, 230, 138, 255)),
        (
            f"{stats.night_owl_pct:.1f}%",
            "凌晨夜貓佔比",
            f"00-05 點共 {stats.night_owl_count:,} 則",
            (103, 232, 249, 255),
        ),
    )
    for idx, (val, lbl, note, val_col) in enumerate(kpis):
        kx0 = 30.0 + idx * 164.0
        _draw_glass_panel(
            canvas=canvas,
            box_logical=(kx0, 188, kx0 + 152.0, 276),
            fill=(15, 23, 38, 175),
            outline=(255, 255, 255, 36),
            radius_logical=15.0,
        )
        draw = ImageDraw.Draw(im=canvas)
        vfont = _font(pt=20.0, bold=True)
        draw.text(
            xy=(_s(kx0 + 13), _s(200)),
            text=_fit_text(draw=draw, text=val, font=vfont, max_width=_s(128)),
            font=vfont,
            fill=val_col,
        )
        draw.text(
            xy=(_s(kx0 + 13), _s(232)),
            text=lbl,
            font=_font(pt=10.8, bold=True),
            fill=(241, 245, 249, 200),
        )
        nfont = _font(pt=9.6)
        draw.text(
            xy=(_s(kx0 + 13), _s(251)),
            text=_fit_text(draw=draw, text=note, font=nfont, max_width=_s(128)),
            font=nfont,
            fill=(148, 163, 184, 190),
        )


def _hourly_bar_color(hour: int, val: int, h_max: int, top_hours: set[int]) -> RGBA:
    """Selects the fill color for one bar in the 24-hour activity chart."""
    if val > 0 and hour in top_hours:
        return (251, 191, 36, 255)
    if val > 0 and hour in (0, 1, 2, 20, 21, 22, 23):
        return (34, 211, 238, 235)
    if val == 0 or val < h_max * 0.04:
        return (148, 163, 184, 82)
    return (56, 189, 248, 155)


def _draw_card_2_hourly_chart(canvas: Image.Image, stats: UserRecapStats) -> None:
    """Draws Card 2's 24-hour Asia/Taipei activity bar chart."""
    _draw_glass_panel(
        canvas=canvas,
        box_logical=(30, 292, 510, 524),
        fill=(15, 23, 38, 175),
        outline=(255, 255, 255, 36),
        radius_logical=16.0,
    )
    draw = ImageDraw.Draw(im=canvas)
    hourly = list(stats.hourly_counts)
    h_max = max(hourly) if any(hourly) else 1
    peak_hour = max(range(24), key=lambda h: hourly[h])
    top_hours = set(sorted(range(24), key=lambda h: hourly[h], reverse=True)[:2])

    draw.text(
        xy=(_s(46), _s(306)),
        text="24 小時作息熱度 (台灣時間)",
        font=_font(pt=13.2, bold=True),
        fill=(248, 250, 252, 255),
    )
    _draw_text_right(
        draw=draw,
        text=f"巔峰 {peak_hour:02d}:00 ({hourly[peak_hour]:,})",
        right_x=_s(494),
        y=_s(308),
        font=_font(pt=10.5, bold=True),
        fill=(253, 230, 138, 255),
    )

    tick_font = _mono(pt=9.0)
    for hour, val in enumerate(hourly):
        bx0 = 48.0 + hour * 18.7
        bh = max(3.0, (val / h_max) * 116.0) if val > 0 else 3.0
        draw.rounded_rectangle(
            xy=(_s(bx0), _s(456.0 - bh), _s(bx0 + 13.5), _s(456.0)),
            radius=_s(3.5),
            fill=_hourly_bar_color(hour=hour, val=val, h_max=h_max, top_hours=top_hours),
        )
        if hour in (0, 6, 12, 18, 21, 23):
            lbl = f"{hour:02d}"
            lw = _text_width(draw=draw, text=lbl, font=tick_font)
            lbl_col = (253, 230, 138, 255) if hour in top_hours else (203, 213, 225, 165)
            draw.text(
                xy=(_s(bx0 + 6.75) - lw // 2, _s(462)), text=lbl, font=tick_font, fill=lbl_col
            )

    _draw_dashed_line(draw=draw, x0=_s(46), x1=_s(494), y=_s(484), color=(255, 255, 255, 36))
    q0, q1 = stats.quietest_hours[0], stats.quietest_hours[1]
    quiet_text = (
        f"最安靜區間 {q0:02d}:00-{q1:02d}:59 全年僅 {stats.quietest_hours_count:,} 則，"
        f"巔峰出沒在 {peak_hour:02d}:00 時段。"
    )
    draw.text(
        xy=(_s(46), _s(494)),
        text=_fit_text(draw=draw, text=quiet_text, font=_font(pt=10.8), max_width=_s(448)),
        font=_font(pt=10.8),
        fill=(186, 230, 253, 225),
    )


def _draw_card_2_monthly_chart(canvas: Image.Image, stats: UserRecapStats) -> None:
    """Draws Card 2's 12-month activity bar chart."""
    _draw_glass_panel(
        canvas=canvas,
        box_logical=(30, 540, 510, 736),
        fill=(15, 23, 38, 175),
        outline=(255, 255, 255, 36),
        radius_logical=16.0,
    )
    draw = ImageDraw.Draw(im=canvas)
    monthly = list(stats.monthly_counts)
    m_max = max(monthly) if any(monthly) else 1
    peak_m_idx = max(range(12), key=lambda idx: monthly[idx])
    top_months = set(sorted(range(12), key=lambda idx: monthly[idx], reverse=True)[:3])

    draw.text(
        xy=(_s(46), _s(554)),
        text="每月活躍曲線",
        font=_font(pt=13.2, bold=True),
        fill=(248, 250, 252, 255),
    )
    _draw_text_right(
        draw=draw,
        text=f"{peak_m_idx + 1} 月巔峰 {monthly[peak_m_idx]:,} 則",
        right_x=_s(494),
        y=_s(556),
        font=_font(pt=10.5, bold=True),
        fill=(190, 242, 100, 255),
    )

    val_font = _mono(pt=8.2)
    lbl_font = _font(pt=9.2, bold=True)
    for idx, val in enumerate(monthly):
        mx0 = 48.0 + idx * 36.7
        bh = max(4.0, (val / m_max) * 84.0) if val > 0 else 3.0
        my0 = 696.0 - bh
        if val > 0 and idx == peak_m_idx:
            mfill: RGBA = (163, 230, 53, 255)
        elif val > 0 and idx in top_months:
            mfill = (34, 211, 238, 225)
        elif val > 0:
            mfill = (148, 163, 184, 125)
        else:
            mfill = (148, 163, 184, 52)
        draw.rounded_rectangle(
            xy=(_s(mx0), _s(my0), _s(mx0 + 27.5), _s(696.0)), radius=_s(5.0), fill=mfill
        )
        if val > 0:
            vtxt = f"{val / 1000:.1f}k" if val >= 1000 else str(val)
            vw = _text_width(draw=draw, text=vtxt, font=val_font)
            vcol = (236, 252, 203, 255) if idx == peak_m_idx else (226, 232, 240, 195)
            draw.text(
                xy=(_s(mx0 + 13.75) - vw // 2, _s(my0 - 15)), text=vtxt, font=val_font, fill=vcol
            )
        mlbl = f"{idx + 1}月"
        mlw = _text_width(draw=draw, text=mlbl, font=lbl_font)
        draw.text(
            xy=(_s(mx0 + 13.75) - mlw // 2, _s(703)),
            text=mlbl,
            font=lbl_font,
            fill=(203, 213, 225, 178),
        )


def _render_card_2(stats: UserRecapStats) -> bytes:
    """Renders Card 2: Hero message count, 3 KPI cards, 24h TPE bar chart, and monthly bar chart."""
    canvas = _linear_gradient(
        size=_CANVAS_SIZE,
        stops=((0.0, (7, 19, 33)), (0.52, (9, 24, 41)), (1.0, (6, 13, 25))),
        direction="diagonal",
    )
    _paste_radial_glow(
        canvas=canvas,
        center_logical=(465, 80),
        radius_logical=220,
        color=(34, 211, 238),
        max_alpha=64,
    )
    _paste_radial_glow(
        canvas=canvas,
        center_logical=(70, 680),
        radius_logical=220,
        color=(163, 230, 53),
        max_alpha=48,
    )
    _draw_chrome(
        canvas=canvas,
        pill_text="存在感與作息節律",
        icon_kind="clock",
        icon_color=(34, 211, 238, 255),
        page_index=2,
        footer_left=f"ACTIVITY RHYTHM · {_format_short_date_range(stats=stats)}",
        year=stats.year,
    )

    draw = ImageDraw.Draw(im=canvas)
    draw.text(
        xy=(_s(30), _s(66)),
        text=f"{stats.year} TOTAL MESSAGES",
        font=_mono(pt=10.8),
        fill=(34, 211, 238, 255),
    )
    hero_font = _font(pt=52.0, bold=True)
    draw.text(
        xy=(_s(30), _s(84)),
        text=_fit_text(draw=draw, text=f"{stats.total_msgs:,}", font=hero_font, max_width=_s(480)),
        font=hero_font,
        fill=(224, 242, 254, 255),
    )
    sub_text = f"共敲出 {stats.total_chars:,} 字，平均每則 {stats.avg_chars:.1f} 字 · 活躍 {stats.active_days} 天"
    draw.text(
        xy=(_s(30), _s(158)),
        text=_fit_text(draw=draw, text=sub_text, font=_font(pt=12.8), max_width=_s(480)),
        font=_font(pt=12.8),
        fill=(203, 213, 225, 220),
    )

    _draw_card_2_kpis(canvas=canvas, stats=stats)
    _draw_card_2_hourly_chart(canvas=canvas, stats=stats)
    _draw_card_2_monthly_chart(canvas=canvas, stats=stats)
    return _finalize_png(canvas=canvas)


def _draw_card_3_catchphrases(canvas: Image.Image, stats: UserRecapStats) -> None:
    """Draws Card 3's top-5 catchphrases panel."""
    _draw_glass_panel(
        canvas=canvas,
        box_logical=(30, 136, 510, 372),
        fill=(22, 14, 30, 180),
        outline=(255, 255, 255, 36),
        radius_logical=16.0,
    )
    draw = ImageDraw.Draw(im=canvas)
    draw.text(
        xy=(_s(46), _s(150)),
        text=f"{stats.year} 口頭禪排行榜",
        font=_font(pt=13.0, bold=True),
        fill=(248, 250, 252, 255),
    )
    _draw_text_right(
        draw=draw,
        text="含該字詞之全年訊息數",
        right_x=_s(494),
        y=_s(153),
        font=_font(pt=10.0),
        fill=(203, 213, 225, 160),
    )
    if not stats.catchphrases:
        _draw_text_centered_box(
            draw=draw,
            text="今年發言多變簡潔，尚無高頻固定口頭禪",
            box=(_s(46), _s(190), _s(494), _s(350)),
            font=_font(pt=13.0),
            fill=(203, 213, 225, 165),
        )
        return

    top_count = max(stats.catchphrases[0].count, 1)
    row_y = 182.0
    for idx, item in enumerate(stats.catchphrases[:5]):
        color = _PHRASE_COLORS[idx % len(_PHRASE_COLORS)]
        draw.text(
            xy=(_s(46), _s(row_y + 2)),
            text=f"#{idx + 1}",
            font=_mono(pt=11.0),
            fill=(255, 255, 255, 130),
        )
        word_font = _font(pt=13.5, bold=True)
        draw.text(
            xy=(_s(76), _s(row_y)),
            text=_fit_text(
                draw=draw, text=f"「{item.phrase}」", font=word_font, max_width=_s(240)
            ),
            font=word_font,
            fill=(255, 255, 255, 255),
        )
        _draw_text_right(
            draw=draw,
            text=f"{item.count:,} 則",
            right_x=_s(494),
            y=_s(row_y + 1),
            font=_font(pt=12.5, bold=True),
            fill=(*color, 255),
        )
        track_y = row_y + 23.0
        draw.rounded_rectangle(
            xy=(_s(76), _s(track_y), _s(494), _s(track_y + 6.5)),
            radius=_s(3.2),
            fill=(255, 255, 255, 24),
        )
        fill_w = max(10.0, (item.count / top_count) * 418.0)
        draw.rounded_rectangle(
            xy=(_s(76), _s(track_y), _s(76.0 + fill_w), _s(track_y + 6.5)),
            radius=_s(3.2),
            fill=(*color, 255),
        )
        row_y += 36.5


def _draw_card_3_links(canvas: Image.Image, stats: UserRecapStats) -> None:
    """Draws Card 3's stacked horizontal link-platform breakdown."""
    _draw_glass_panel(
        canvas=canvas,
        box_logical=(30, 388, 510, 542),
        fill=(22, 14, 30, 180),
        outline=(255, 255, 255, 36),
        radius_logical=16.0,
    )
    draw = ImageDraw.Draw(im=canvas)
    links = stats.links
    draw.text(
        xy=(_s(46), _s(402)),
        text=f"社群連結分享王 · 共 {links.total_links:,} 則",
        font=_font(pt=13.0, bold=True),
        fill=(248, 250, 252, 255),
    )
    segments: list[tuple[str, int, RGB]] = [
        ("Threads", links.threads, (244, 63, 94)),
        ("YouTube", links.youtube, (249, 115, 22)),
        ("抖音 / TikTok", links.douyin_tiktok, (168, 85, 247)),
        ("其他 / 社群", links.other, (148, 163, 184)),
    ]
    dominant = max(segments, key=lambda s: s[1])[0] if links.total_links > 0 else "今年少貼連結"
    _draw_text_right(
        draw=draw,
        text=f"主力平台: {dominant}" if links.total_links > 0 else dominant,
        right_x=_s(494),
        y=_s(405),
        font=_font(pt=10.2),
        fill=(253, 186, 116, 220),
    )

    draw.rounded_rectangle(
        xy=(_s(46), _s(434), _s(494), _s(452)), radius=_s(9.0), fill=(255, 255, 255, 22)
    )
    if links.total_links > 0:
        active_segs = [(n, c, col) for n, c, col in segments if c > 0]
        usable_w = 448.0 - 3.0 * max(0, len(active_segs) - 1)
        cursor_x = 46.0
        for seg_idx, (_, cnt, col) in enumerate(active_segs):
            seg_w = max(8.0, usable_w * (cnt / links.total_links))
            if seg_idx == len(active_segs) - 1:
                seg_w = max(8.0, 494.0 - cursor_x)
            draw.rounded_rectangle(
                xy=(_s(cursor_x), _s(434), _s(cursor_x + seg_w), _s(452)),
                radius=_s(6.0),
                fill=(*col, 255),
            )
            cursor_x += seg_w + 3.0

    for idx, (label, cnt, col) in enumerate(segments):
        lx0 = 46.0 + (idx % 2) * 232.0
        ly0 = 468.0 + (idx // 2) * 30.0
        draw.ellipse(xy=(_s(lx0), _s(ly0 + 4), _s(lx0 + 8.5), _s(ly0 + 12.5)), fill=(*col, 255))
        draw.text(
            xy=(_s(lx0 + 15), _s(ly0)), text=label, font=_font(pt=11.0), fill=(226, 232, 240, 220)
        )
        pct = round((cnt / links.total_links) * 100) if links.total_links > 0 else 0
        _draw_text_right(
            draw=draw,
            text=f"{cnt:,} ({pct}%)",
            right_x=_s(lx0 + 214),
            y=_s(ly0),
            font=_font(pt=11.0, bold=True),
            fill=(255, 255, 255, 255),
        )


def _draw_card_3_channels_and_mentions(canvas: Image.Image, stats: UserRecapStats) -> None:
    """Draws Card 3's bottom 2-column top channels and top mentions panels."""
    _draw_glass_panel(
        canvas=canvas,
        box_logical=(30, 558, 282, 738),
        fill=(22, 14, 30, 180),
        outline=(255, 255, 255, 36),
        radius_logical=16.0,
    )
    _draw_glass_panel(
        canvas=canvas,
        box_logical=(294, 558, 510, 738),
        fill=(22, 14, 30, 180),
        outline=(255, 255, 255, 36),
        radius_logical=16.0,
    )
    draw = ImageDraw.Draw(im=canvas)
    draw.text(
        xy=(_s(46), _s(572)),
        text="主場頻道 TOP 2",
        font=_font(pt=12.5, bold=True),
        fill=(248, 250, 252, 255),
    )
    if stats.top_channels:
        for idx, ch in enumerate(stats.top_channels[:2]):
            cy = 602.0 + idx * 62.0
            ch_font = _font(pt=12.2, bold=True)
            draw.text(
                xy=(_s(46), _s(cy)),
                text=_fit_text(draw=draw, text=ch.channel_name, font=ch_font, max_width=_s(220)),
                font=ch_font,
                fill=(255, 255, 255, 255),
            )
            rank_txt = f" · 頻道第 {ch.rank_in_channel}" if ch.rank_in_channel else ""
            meta_txt = f"{ch.count:,} 則 ({ch.share_pct:.0f}%{rank_txt})"
            draw.text(
                xy=(_s(46), _s(cy + 21)),
                text=_fit_text(
                    draw=draw, text=meta_txt, font=_font(pt=10.5, bold=True), max_width=_s(220)
                ),
                font=_font(pt=10.5, bold=True),
                fill=(251, 113, 133, 240),
            )
    else:
        draw.text(
            xy=(_s(46), _s(616)),
            text="尚無頻道統計紀錄",
            font=_font(pt=11.0),
            fill=(148, 163, 184, 180),
        )

    draw.text(
        xy=(_s(308), _s(572)),
        text="最常 @ 的對象",
        font=_font(pt=12.5, bold=True),
        fill=(248, 250, 252, 255),
    )
    if not stats.top_mentions:
        draw.text(
            xy=(_s(308), _s(616)),
            text="今年鮮少主動 @ 他人",
            font=_font(pt=11.0),
            fill=(148, 163, 184, 180),
        )
        return

    mfont = _font(pt=11.0, bold=True)
    cfont = _mono(pt=10.5)
    top_five = stats.top_mentions[:5]
    for idx, mention in enumerate(top_five):
        my = 600.0 + idx * 26.5
        draw.text(
            xy=(_s(308), _s(my)),
            text=_fit_text(
                draw=draw, text=f"@{mention.display_name}", font=mfont, max_width=_s(132)
            ),
            font=mfont,
            fill=(248, 250, 252, 235),
        )
        _draw_text_right(
            draw=draw,
            text=f"{mention.count:,}",
            right_x=_s(496),
            y=_s(my + 1),
            font=cfont,
            fill=(253, 186, 116, 255),
        )
        if idx < len(top_five) - 1:
            draw.line(
                xy=[(_s(308), _s(my + 22)), (_s(496), _s(my + 22))],
                fill=(255, 255, 255, 18),
                width=max(1, _s(0.8)),
            )


def _render_card_3(stats: UserRecapStats) -> bytes:
    """Renders Card 3: Catchphrases, link platform breakdown, top 2 channels, and top 5 mentions."""
    canvas = _linear_gradient(
        size=_CANVAS_SIZE,
        stops=((0.0, (24, 10, 22)), (0.54, (20, 11, 26)), (1.0, (11, 8, 18))),
        direction="diagonal",
    )
    _paste_radial_glow(
        canvas=canvas,
        center_logical=(470, 95),
        radius_logical=220,
        color=(244, 63, 94),
        max_alpha=68,
    )
    _paste_radial_glow(
        canvas=canvas,
        center_logical=(75, 690),
        radius_logical=220,
        color=(251, 146, 60),
        max_alpha=52,
    )
    _draw_chrome(
        canvas=canvas,
        pill_text="口頭禪 · 主場 · 分享癖",
        icon_kind="spark",
        icon_color=(251, 113, 133, 255),
        page_index=3,
        footer_left="BEHAVIOR & COMMUNITY FINGERPRINT",
        year=stats.year,
    )

    draw = ImageDraw.Draw(im=canvas)
    draw.text(
        xy=(_s(30), _s(66)),
        text="SIGNATURE HABITS",
        font=_mono(pt=10.8),
        fill=(251, 113, 133, 255),
    )
    head_font = _font(pt=27.0, bold=True)
    if stats.catchphrases:
        prefix = "年度靈魂關鍵字: "
        draw.text(xy=(_s(30), _s(86)), text=prefix, font=head_font, fill=(255, 255, 255, 255))
        pw = _text_width(draw=draw, text=prefix, font=head_font)
        draw.text(
            xy=(_s(30) + pw, _s(86)),
            text=_fit_text(
                draw=draw,
                text=f"「{stats.catchphrases[0].phrase}」",
                font=head_font,
                max_width=_s(480) - pw,
            ),
            font=head_font,
            fill=(253, 186, 116, 255),
        )
    else:
        draw.text(
            xy=(_s(30), _s(86)), text="年度專屬社群足跡", font=head_font, fill=(255, 255, 255, 255)
        )

    _draw_card_3_catchphrases(canvas=canvas, stats=stats)
    _draw_card_3_links(canvas=canvas, stats=stats)
    _draw_card_3_channels_and_mentions(canvas=canvas, stats=stats)
    return _finalize_png(canvas=canvas)


def _draw_card_4_banner(canvas: Image.Image, year: int, highlights_art: bytes | None) -> None:
    """Draws Card 4's rounded 16:9 widescreen editorial banner (or geometric fallback)."""
    bx0, by0, bx1, by1 = _s(30), _s(132), _s(510), _s(314)
    bw, bh = bx1 - bx0, by1 - by0
    banner = _linear_gradient(
        size=(bw, bh),
        stops=((0.0, (12, 54, 48)), (0.5, (18, 42, 58)), (1.0, (48, 36, 18))),
        direction="horizontal",
    )
    banner_loaded = False
    if highlights_art:
        try:
            with Image.open(BytesIO(highlights_art)) as opened:
                fitted = ImageOps.fit(
                    image=opened.convert("RGBA"), size=(bw, bh), method=Image.Resampling.LANCZOS
                )
                banner.paste(fitted, (0, 0))
                banner_loaded = True
        except Exception:
            # Broad on purpose: corrupt banner bytes degrade to geometric aurora banner.
            banner_loaded = False
    if not banner_loaded:
        bdraw = ImageDraw.Draw(im=banner)
        for idx, radius in enumerate((65, 110, 165)):
            cx = bw - _s(90 + idx * 40)
            bdraw.ellipse(
                xy=(cx - _s(radius), bh // 2 - _s(radius), cx + _s(radius), bh // 2 + _s(radius)),
                outline=(52, 211, 153, 72 - idx * 18),
                width=max(2, _s(1.4)),
            )
        bdraw.polygon(xy=[(_s(40), bh), (_s(150), _s(52)), (_s(270), bh)], fill=(16, 185, 129, 34))
        bdraw.polygon(
            xy=[(_s(180), bh), (_s(310), _s(36)), (_s(450), bh)], fill=(251, 191, 36, 30)
        )

    banner.alpha_composite(
        im=_alpha_vertical_scrim(
            size=(bw, bh), color=(7, 20, 17), alpha_stops=((0.0, 0), (0.56, 20), (1.0, 218))
        )
    )
    bmask = Image.new(mode="L", size=(bw, bh), color=0)
    ImageDraw.Draw(im=bmask).rounded_rectangle(xy=(0, 0, bw - 1, bh - 1), radius=_s(18), fill=255)
    rounded_banner = Image.new(mode="RGBA", size=(bw, bh), color=(0, 0, 0, 0))
    rounded_banner.paste(banner, (0, 0), bmask)
    ImageDraw.Draw(im=rounded_banner).rounded_rectangle(
        xy=(0, 0, bw - 1, bh - 1),
        radius=_s(18),
        outline=(52, 211, 153, 112),
        width=max(1, _s(1.25)),
    )
    canvas.alpha_composite(im=rounded_banner, dest=(bx0, by0))
    ImageDraw.Draw(im=canvas).text(
        xy=(_s(46), _s(288)),
        text=f"濃縮自你的 {year} 專屬記憶與互動檔案",
        font=_font(pt=10.8, bold=True),
        fill=(167, 243, 208, 245),
    )


def _draw_card_4_awards_grid(
    canvas: Image.Image, stats: UserRecapStats, copy: UserRecapCopy
) -> None:
    """Draws Card 4's bold 2x2 award stamp cards."""
    fallback_themes: tuple[RecapAwardTheme, ...] = ("gold", "coral", "emerald", "cyan")
    awards = list(copy.awards[:4])
    while len(awards) < 4:
        awards.append(
            RecapAward(
                badge="年度精選獎",
                headline=f"{stats.year} 專屬亮點",
                kicker="這一年在 Discord 留下的真實足跡",
                theme=fallback_themes[len(awards)],
            )
        )

    for idx, award in enumerate(awards):
        ax0 = 30.0 + (idx % 2) * 246.0
        ay0 = 332.0 + (idx // 2) * 206.0
        top_c, bot_c, accent_c, border_c = _AWARD_PALETTE[award.theme]
        _draw_gradient_panel(
            canvas=canvas,
            box_logical=(ax0, ay0, ax0 + 234.0, ay0 + 194.0),
            top_color=top_c,
            bottom_color=bot_c,
            outline=border_c,
            radius_logical=17.0,
            alpha=236,
        )
        draw = ImageDraw.Draw(im=canvas)
        badge_font = _font(pt=10.2, bold=True)
        badge_txt = _fit_text(draw=draw, text=award.badge, font=badge_font, max_width=_s(155))
        bw_log = _text_width(draw=draw, text=badge_txt, font=badge_font) / _SCALE + 18
        _draw_glass_panel(
            canvas=canvas,
            box_logical=(ax0 + 14, ay0 + 14, ax0 + 14 + bw_log, ay0 + 36),
            fill=(*accent_c, 48),
            outline=(*accent_c, 92),
            radius_logical=11.0,
            outline_width=0.9,
        )
        draw = ImageDraw.Draw(im=canvas)
        _draw_text_centered_box(
            draw=draw,
            text=badge_txt,
            box=(_s(ax0 + 14), _s(ay0 + 14), _s(ax0 + 14 + bw_log), _s(ay0 + 36)),
            font=badge_font,
            fill=(*accent_c, 255),
        )
        _draw_vector_icon(
            draw=draw,
            cx=_s(ax0 + 210),
            cy=_s(ay0 + 25),
            size=_s(16),
            kind=award.theme,
            color=(*accent_c, 235),
        )
        tfont = _font(pt=20.5, bold=True)
        for line_i, line in enumerate(
            _wrap_cjk(draw=draw, text=award.headline, font=tfont, max_width=_s(206), max_lines=2)
        ):
            draw.text(
                xy=(_s(ax0 + 14), _s(ay0 + 50 + line_i * 27)),
                text=line,
                font=tfont,
                fill=(255, 255, 255, 255),
            )
        _draw_dashed_line(
            draw=draw,
            x0=_s(ax0 + 14),
            x1=_s(ax0 + 220),
            y=_s(ay0 + 124),
            color=(255, 255, 255, 38),
        )
        kfont = _font(pt=11.4)
        for line_i, line in enumerate(
            _wrap_cjk(draw=draw, text=award.kicker, font=kfont, max_width=_s(206), max_lines=2)
        ):
            draw.text(
                xy=(_s(ax0 + 14), _s(ay0 + 135 + line_i * 20)),
                text=line,
                font=kfont,
                fill=(226, 232, 240, 215),
            )


def _render_card_4(
    stats: UserRecapStats, copy: UserRecapCopy, highlights_art: bytes | None
) -> bytes:
    """Renders Card 4: Widescreen highlights banner and 2x2 bold award stamp cards."""
    canvas = _linear_gradient(
        size=_CANVAS_SIZE,
        stops=((0.0, (7, 20, 17)), (0.54, (12, 21, 22)), (1.0, (8, 11, 18))),
        direction="diagonal",
    )
    _paste_radial_glow(
        canvas=canvas,
        center_logical=(65, 80),
        radius_logical=220,
        color=(16, 185, 129),
        max_alpha=68,
    )
    _paste_radial_glow(
        canvas=canvas,
        center_logical=(475, 710),
        radius_logical=220,
        color=(251, 191, 36),
        max_alpha=54,
    )
    _draw_chrome(
        canvas=canvas,
        pill_text=f"{stats.year} 年度個人大獎",
        icon_kind="trophy",
        icon_color=(253, 230, 138, 255),
        page_index=4,
        footer_left="MEMORY & STATS AWARDS",
        year=stats.year,
    )

    draw = ImageDraw.Draw(im=canvas)
    draw.text(
        xy=(_s(30), _s(66)), text="MEMORY AWARDS", font=_mono(pt=10.8), fill=(52, 211, 153, 255)
    )
    hfont = _font(pt=28.0, bold=True)
    p1 = "破貓頒給你的 "
    draw.text(xy=(_s(30), _s(84)), text=p1, font=hfont, fill=(255, 255, 255, 255))
    draw.text(
        xy=(_s(30) + _text_width(draw=draw, text=p1, font=hfont), _s(84)),
        text="四大年度獎項",
        font=hfont,
        fill=(253, 230, 138, 255),
    )

    _draw_card_4_banner(canvas=canvas, year=stats.year, highlights_art=highlights_art)
    _draw_card_4_awards_grid(canvas=canvas, stats=stats, copy=copy)
    return _finalize_png(canvas=canvas)


def _draw_radar_chart(
    canvas: Image.Image,
    axes: Sequence[tuple[str, int, RGB]],
    center_logical: tuple[float, float],
    radius_logical: float,
) -> None:
    """Draws a 4-axis diamond radar polygon with generous unclipped CJK label margins."""
    cx, cy = _s(center_logical[0]), _s(center_logical[1])
    radius = _s(radius_logical)
    angles = (-90.0, 0.0, 90.0, 180.0)

    overlay = Image.new(mode="RGBA", size=_CANVAS_SIZE, color=(0, 0, 0, 0))
    odraw = ImageDraw.Draw(im=overlay)
    for scale in (0.33, 0.66, 1.0):
        ring_pts = [
            (
                cx + round(radius * scale * math.cos(math.radians(ang))),
                cy + round(radius * scale * math.sin(math.radians(ang))),
            )
            for ang in angles
        ]
        stroke = (167, 139, 250, 96) if scale == 1.0 else (255, 255, 255, 36)
        odraw.polygon(xy=ring_pts, outline=stroke, width=max(2, _s(1.1)))

    for ang in angles:
        odraw.line(
            xy=[
                (cx, cy),
                (
                    cx + round(radius * math.cos(math.radians(ang))),
                    cy + round(radius * math.sin(math.radians(ang))),
                ),
            ],
            fill=(255, 255, 255, 40),
            width=max(1, _s(0.9)),
        )

    data_pts = [
        (
            cx + round(radius * (max(10, min(100, score)) / 100.0) * math.cos(math.radians(ang))),
            cy + round(radius * (max(10, min(100, score)) / 100.0) * math.sin(math.radians(ang))),
        )
        for (_, score, _), ang in zip(axes, angles, strict=False)
    ]
    odraw.polygon(
        xy=data_pts, fill=(245, 158, 11, 108), outline=(251, 191, 36, 255), width=_s(2.1)
    )
    dot_r = _s(4.2)
    for (px, py), (_, _, col) in zip(data_pts, axes, strict=False):
        odraw.ellipse(
            xy=(px - dot_r, py - dot_r, px + dot_r, py + dot_r),
            fill=(*col, 255),
            outline=(15, 12, 36, 255),
            width=_s(1.6),
        )
    canvas.alpha_composite(im=overlay)

    draw = ImageDraw.Draw(im=canvas)
    lfont = _font(pt=10.2, bold=True)
    for (label, _, _), ang in zip(axes, angles, strict=False):
        short_lbl = _fit_text(draw=draw, text=label, font=lfont, max_width=_s(56))
        tw = _text_width(draw=draw, text=short_lbl, font=lfont)
        th = _text_height(draw=draw, text=short_lbl, font=lfont)
        if ang == -90.0:
            lx, ly = cx - tw // 2, cy - radius - th - _s(9)
        elif ang == 0.0:
            lx, ly = cx + radius + _s(9), cy - th // 2 - _s(2)
        elif ang == 90.0:
            lx, ly = cx - tw // 2, cy + radius + _s(8)
        else:
            lx, ly = cx - radius - tw - _s(9), cy - th // 2 - _s(2)
        draw.text(xy=(lx, ly), text=short_lbl, font=lfont, fill=(226, 232, 240, 245))


def _draw_card_5_id_header(
    canvas: Image.Image,
    stats: UserRecapStats,
    copy: UserRecapCopy,
    user_avatar: bytes | None,
    bot_avatar: bytes | None,
) -> None:
    """Draws Card 5's top certified profile ID header card."""
    display = stats.display_name or stats.username or f"User {stats.user_id}"
    _draw_gradient_panel(
        canvas=canvas,
        box_logical=(30, 68, 510, 174),
        top_color=(56, 36, 42),
        bottom_color=(36, 24, 66),
        outline=(251, 191, 36, 128),
        radius_logical=18.0,
        alpha=224,
    )
    canvas.alpha_composite(
        im=_make_circular_avatar(
            avatar_bytes=user_avatar,
            diameter=_s(64),
            fallback_initial=display,
            fallback_bg=(139, 92, 246),
            ring_color=(251, 191, 36, 255),
            ring_width=_s(2.5),
        ),
        dest=(_s(46), _s(88)),
    )
    canvas.alpha_composite(
        im=_make_circular_avatar(
            avatar_bytes=bot_avatar,
            diameter=_s(26),
            fallback_initial="貓",
            fallback_bg=(245, 158, 11),
            ring_color=(14, 10, 34, 255),
            ring_width=_s(2.0),
        ),
        dest=(_s(88), _s(128)),
    )

    draw = ImageDraw.Draw(im=canvas)
    draw.text(
        xy=(_s(126), _s(80)),
        text=f"{stats.year} CERTIFIED PROFILE",
        font=_mono(pt=9.6),
        fill=(253, 230, 138, 255),
    )
    id_title_pt = 24.0
    while id_title_pt > 17.0 and _text_width(
        draw=draw, text=copy.annual_title, font=_font(pt=id_title_pt, bold=True)
    ) > _s(284):
        id_title_pt -= 1.5
    id_title_font = _font(pt=id_title_pt, bold=True)
    draw.text(
        xy=(_s(126), _s(97)),
        text=_fit_text(draw=draw, text=copy.annual_title, font=id_title_font, max_width=_s(284)),
        font=id_title_font,
        fill=(255, 255, 255, 255),
    )

    tag_x = 126.0
    tag_font = _font(pt=9.6, bold=True)
    for raw_tag in copy.profile_tags[:3]:
        tag = _fit_text(
            draw=draw,
            text=raw_tag if raw_tag.startswith("#") else f"#{raw_tag}",
            font=tag_font,
            max_width=_s(110),
        )
        tw_log = _text_width(draw=draw, text=tag, font=tag_font) / _SCALE + 14
        if tag_x + tw_log > 414.0:
            break
        _draw_glass_panel(
            canvas=canvas,
            box_logical=(tag_x, 138, tag_x + tw_log, 159),
            fill=(255, 255, 255, 30),
            outline=(255, 255, 255, 42),
            radius_logical=10.5,
            outline_width=0.8,
        )
        draw = ImageDraw.Draw(im=canvas)
        _draw_text_centered_box(
            draw=draw,
            text=tag,
            box=(_s(tag_x), _s(138), _s(tag_x + tw_log), _s(159)),
            font=tag_font,
            fill=(248, 250, 252, 235),
        )
        tag_x += tw_log + 6.0

    _draw_glass_panel(
        canvas=canvas,
        box_logical=(422, 86, 496, 156),
        fill=(15, 10, 30, 200),
        outline=(251, 191, 36, 165),
        radius_logical=14.0,
        outline_width=1.25,
    )
    draw = ImageDraw.Draw(im=canvas)
    _draw_text_centered_box(
        draw=draw,
        text="RANK",
        box=(_s(422), _s(92), _s(496), _s(110)),
        font=_mono(pt=9.0),
        fill=(226, 232, 240, 165),
    )
    _draw_text_centered_box(
        draw=draw,
        text=copy.rank_grade,
        box=(_s(422), _s(110), _s(496), _s(152)),
        font=_mono(pt=24.0),
        fill=(251, 191, 36, 255),
    )


def _draw_card_5_roast_and_radar(canvas: Image.Image, copy: UserRecapCopy) -> None:
    """Draws Card 5's 破貓 roast stamp box and 4-axis radar + score bars panel."""
    _draw_glass_panel(
        canvas=canvas,
        box_logical=(30, 190, 510, 298),
        fill=(18, 15, 38, 220),
        outline=(167, 139, 250, 108),
        radius_logical=17.0,
        outline_width=1.2,
    )
    draw = ImageDraw.Draw(im=canvas)
    _draw_vector_icon(
        draw=draw, cx=_s(52), cy=_s(210), size=_s(11), kind="paw", color=(196, 181, 253, 255)
    )
    draw.text(
        xy=(_s(64), _s(202)),
        text="破貓一句話蓋章",
        font=_font(pt=10.5, bold=True),
        fill=(196, 181, 253, 255),
    )
    roast_font = _font(pt=16.0, bold=True)
    roast_quote = f"「{copy.roast_one_liner.strip().strip('「」')}」"
    for idx, line in enumerate(
        _wrap_cjk(draw=draw, text=roast_quote, font=roast_font, max_width=_s(446), max_lines=2)
    ):
        draw.text(
            xy=(_s(46), _s(226 + idx * 28)),
            text=line,
            font=roast_font,
            fill=(255, 255, 255, 255) if idx == 0 else (253, 230, 138, 255),
        )

    _draw_glass_panel(
        canvas=canvas,
        box_logical=(30, 314, 510, 518),
        fill=(15, 20, 34, 175),
        outline=(255, 255, 255, 36),
        radius_logical=17.0,
    )
    radar_items = [
        (axis.label, axis.score, _RADAR_COLORS[idx % len(_RADAR_COLORS)])
        for idx, axis in enumerate(copy.radar_axes[:4])
    ]
    while len(radar_items) < 4:
        radar_items.append(("社群能量", 50, _RADAR_COLORS[len(radar_items)]))
    _draw_radar_chart(
        canvas=canvas, axes=radar_items, center_logical=(162.0, 416.0), radius_logical=53.0
    )

    draw = ImageDraw.Draw(im=canvas)
    for idx, (label, score, col) in enumerate(radar_items):
        sy = 334.0 + idx * 44.0
        draw.text(
            xy=(_s(296), _s(sy)),
            text=_fit_text(
                draw=draw, text=label, font=_font(pt=11.8, bold=True), max_width=_s(135)
            ),
            font=_font(pt=11.8, bold=True),
            fill=(241, 245, 249, 255),
        )
        _draw_text_right(
            draw=draw,
            text=str(score),
            right_x=_s(494),
            y=_s(sy - 1),
            font=_mono(pt=13.5),
            fill=(*col, 255),
        )
        ty = sy + 23.0
        draw.rounded_rectangle(
            xy=(_s(296), _s(ty), _s(494), _s(ty + 7.5)), radius=_s(3.8), fill=(255, 255, 255, 26)
        )
        fill_w = max(8.0, (max(10, min(100, score)) / 100.0) * 198.0)
        draw.rounded_rectangle(
            xy=(_s(296), _s(ty), _s(296.0 + fill_w), _s(ty + 7.5)),
            radius=_s(3.8),
            fill=(*col, 255),
        )


def _draw_card_5_tiles_and_outlook(
    canvas: Image.Image, stats: UserRecapStats, copy: UserRecapCopy
) -> None:
    """Draws Card 5's 3 mini rank tiles and memory-driven next-year outlook watchpoints."""
    rank_val = (
        f"#{stats.bot_usage_rank} / {stats.bot_total_ranked_users:,}"
        if stats.bot_usage_rank is not None and stats.bot_total_ranked_users > 0
        else f"{stats.bot_reply_count:,} 次"
    )
    tiles = (
        (rank_val, "全站破貓互動榜"),
        (f"{stats.total_msgs:,} 則", f"{stats.year} 總發言量"),
        (f"{stats.longest_streak} 天", "最長連續上線"),
    )
    for idx, (val, lbl) in enumerate(tiles):
        tx0 = 30.0 + idx * 164.0
        _draw_glass_panel(
            canvas=canvas,
            box_logical=(tx0, 534, tx0 + 152.0, 608),
            fill=(15, 20, 34, 178),
            outline=(255, 255, 255, 36),
            radius_logical=15.0,
        )
        draw = ImageDraw.Draw(im=canvas)
        vfont = _font(pt=16.5, bold=True)
        _draw_text_centered_box(
            draw=draw,
            text=_fit_text(draw=draw, text=val, font=vfont, max_width=_s(136)),
            box=(_s(tx0), _s(544), _s(tx0 + 152.0), _s(578)),
            font=vfont,
            fill=(255, 255, 255, 255),
        )
        _draw_text_centered_box(
            draw=draw,
            text=lbl,
            box=(_s(tx0), _s(578), _s(tx0 + 152.0), _s(600)),
            font=_font(pt=10.0),
            fill=(203, 213, 225, 170),
        )

    _draw_gradient_panel(
        canvas=canvas,
        box_logical=(30, 622, 510, 740),
        top_color=(34, 24, 64),
        bottom_color=(16, 22, 42),
        outline=(167, 139, 250, 118),
        radius_logical=16.0,
        alpha=232,
    )
    draw = ImageDraw.Draw(im=canvas)
    draw.text(
        xy=(_s(46), _s(633)),
        text=f"{stats.year + 1} 觀察重點 · 破貓幫你記著的事",
        font=_font(pt=11.0, bold=True),
        fill=(253, 230, 138, 255),
    )
    _draw_text_right(
        draw=draw,
        text="MEMORY OUTLOOK",
        right_x=_s(494),
        y=_s(635),
        font=_mono(pt=8.8),
        fill=(196, 181, 253, 185),
    )

    watchpoints = [item.strip() for item in copy.next_year_watchpoints if item.strip()][:3]
    if not watchpoints:
        watchpoints = [
            f"延續 {stats.year} 年的活躍節奏，看看明年哪個時段最常現身",
            "記得回來找破貓聊聊新計畫與日常進展",
        ]
    bullet_colors: tuple[RGB, ...] = ((251, 191, 36), (52, 211, 153), (56, 189, 248))
    wp_font = _font(pt=11.0)
    step_y = 26.0 if len(watchpoints) >= 3 else 33.0
    for idx, point in enumerate(watchpoints):
        wy = 658.0 + idx * step_y
        _draw_vector_icon(
            draw=draw,
            cx=_s(52),
            cy=_s(wy + 8),
            size=_s(7),
            kind="spark",
            color=(*bullet_colors[idx % len(bullet_colors)], 255),
        )
        draw.text(
            xy=(_s(64), _s(wy)),
            text=_fit_text(draw=draw, text=point, font=wp_font, max_width=_s(430)),
            font=wp_font,
            fill=(241, 245, 249, 232),
        )


def _render_card_5(
    stats: UserRecapStats, copy: UserRecapCopy, user_avatar: bytes | None, bot_avatar: bytes | None
) -> bytes:
    """Renders Card 5: 破貓年終鑑定 with ID header, roast, radar + bars, ranks, and 2027 outlook."""
    canvas = _linear_gradient(
        size=_CANVAS_SIZE,
        stops=((0.0, (14, 10, 34)), (0.54, (20, 15, 43)), (1.0, (9, 8, 20))),
        direction="diagonal",
    )
    _paste_radial_glow(
        canvas=canvas,
        center_logical=(270, 30),
        radius_logical=260,
        color=(139, 92, 246),
        max_alpha=88,
    )
    _paste_radial_glow(
        canvas=canvas,
        center_logical=(470, 725),
        radius_logical=220,
        color=(245, 158, 11),
        max_alpha=68,
    )

    display = stats.display_name or stats.username or f"User {stats.user_id}"
    footer_id = (
        f"{display.upper()} (@{stats.username.upper()})" if stats.username else display.upper()
    )
    _draw_chrome(
        canvas=canvas,
        pill_text=f"{stats.year} 破貓年終鑑定",
        icon_kind="id",
        icon_color=(251, 191, 36, 255),
        page_index=5,
        footer_left=f"{footer_id} · MEMORY & PROFILE VERDICT",
        year=stats.year,
    )
    _draw_card_5_id_header(
        canvas=canvas, stats=stats, copy=copy, user_avatar=user_avatar, bot_avatar=bot_avatar
    )
    _draw_card_5_roast_and_radar(canvas=canvas, copy=copy)
    _draw_card_5_tiles_and_outlook(canvas=canvas, stats=stats, copy=copy)
    return _finalize_png(canvas=canvas)


def _draw_share_hero(  # noqa: PLR0913 -- hero strip requires canvas, stats, copy, art, and avatars
    canvas: Image.Image,
    stats: UserRecapStats,
    copy: UserRecapCopy,
    cover_art: bytes | None,
    user_avatar: bytes | None,
    bot_avatar: bytes | None,
) -> None:
    """Draws the top cover-art hero strip on the 5-in-1 `share_card.png`."""
    hx0, hy0, hx1, hy1 = _s(28), _s(26), _s(512), _s(244)
    hw, hh = hx1 - hx0, hy1 - hy0
    hero = _linear_gradient(
        size=(hw, hh),
        stops=((0.0, (34, 24, 62)), (0.55, (22, 26, 50)), (1.0, (56, 36, 18))),
        direction="horizontal",
    )
    hero_art_ok = False
    if cover_art:
        try:
            with Image.open(BytesIO(cover_art)) as opened:
                fitted = ImageOps.fit(
                    image=opened.convert("RGBA"),
                    size=(hw, hh),
                    method=Image.Resampling.LANCZOS,
                    centering=(0.5, 0.42),
                )
                hero.paste(fitted, (0, 0))
                hero_art_ok = True
        except Exception:
            # Broad on purpose: corrupt artwork degrades to geometric hero strip.
            hero_art_ok = False
    if not hero_art_ok:
        hdraw = ImageDraw.Draw(im=hero)
        for radius, alpha in ((72, 62), (118, 40), (165, 24)):
            hdraw.ellipse(
                xy=(
                    hw - _s(90 + radius),
                    hh // 2 - _s(radius),
                    hw - _s(90 - radius),
                    hh // 2 + _s(radius),
                ),
                outline=(251, 191, 36, alpha),
                width=max(2, _s(1.3)),
            )

    hero.alpha_composite(
        im=_alpha_vertical_scrim(
            size=(hw, hh), color=(9, 11, 22), alpha_stops=((0.0, 155), (0.45, 110), (1.0, 236))
        )
    )
    hmask = Image.new(mode="L", size=(hw, hh), color=0)
    ImageDraw.Draw(im=hmask).rounded_rectangle(xy=(0, 0, hw - 1, hh - 1), radius=_s(20), fill=255)
    rounded_hero = Image.new(mode="RGBA", size=(hw, hh), color=(0, 0, 0, 0))
    rounded_hero.paste(hero, (0, 0), hmask)
    ImageDraw.Draw(im=rounded_hero).rounded_rectangle(
        xy=(0, 0, hw - 1, hh - 1),
        radius=_s(20),
        outline=(251, 191, 36, 130),
        width=max(1, _s(1.3)),
    )
    canvas.alpha_composite(im=rounded_hero, dest=(hx0, hy0))

    _draw_glass_panel(
        canvas=canvas,
        box_logical=(44, 42, 226, 68),
        fill=(15, 20, 34, 185),
        outline=(255, 255, 255, 58),
        radius_logical=13.0,
        outline_width=1.0,
    )
    draw = ImageDraw.Draw(im=canvas)
    _draw_vector_icon(
        draw=draw, cx=_s(58), cy=_s(55), size=_s(10), kind="paw", color=(251, 191, 36, 255)
    )
    _draw_text_centered_box(
        draw=draw,
        text=f"破貓 \u00d7 {stats.year} 五合一分享卡",
        box=(_s(66), _s(42), _s(220), _s(68)),
        font=_font(pt=10.0, bold=True),
        fill=(248, 250, 252, 245),
    )
    _draw_text_right(
        draw=draw,
        text=_format_short_date_range(stats=stats),
        right_x=_s(494),
        y=_s(48),
        font=_mono(pt=9.6),
        fill=(226, 232, 240, 205),
    )

    display = stats.display_name or stats.username or f"User {stats.user_id}"
    canvas.alpha_composite(
        im=_make_circular_avatar(
            avatar_bytes=user_avatar,
            diameter=_s(64),
            fallback_initial=display,
            fallback_bg=(139, 92, 246),
            ring_color=(251, 191, 36, 255),
            ring_width=_s(2.5),
        ),
        dest=(_s(44), _s(154)),
    )
    canvas.alpha_composite(
        im=_make_circular_avatar(
            avatar_bytes=bot_avatar,
            diameter=_s(25),
            fallback_initial="貓",
            fallback_bg=(245, 158, 11),
            ring_color=(11, 10, 26, 255),
            ring_width=_s(2.0),
        ),
        dest=(_s(86), _s(194)),
    )

    draw = ImageDraw.Draw(im=canvas)
    handle_str = f"{display} (@{stats.username})" if stats.username else display
    draw.text(
        xy=(_s(124), _s(154)),
        text=_fit_text(
            draw=draw, text=handle_str, font=_font(pt=12.0, bold=True), max_width=_s(284)
        ),
        font=_font(pt=12.0, bold=True),
        fill=(226, 232, 240, 230),
    )
    st_pt = 28.0
    while st_pt > 18.0 and _text_width(
        draw=draw, text=copy.annual_title, font=_font(pt=st_pt, bold=True)
    ) > _s(284):
        st_pt -= 1.5
    st_font = _font(pt=st_pt, bold=True)
    draw.text(
        xy=(_s(124), _s(176)),
        text=_fit_text(draw=draw, text=copy.annual_title, font=st_font, max_width=_s(284)),
        font=st_font,
        fill=(254, 243, 199, 255),
    )

    _draw_glass_panel(
        canvas=canvas,
        box_logical=(420, 154, 496, 224),
        fill=(15, 10, 30, 215),
        outline=(251, 191, 36, 175),
        radius_logical=14.0,
        outline_width=1.25,
    )
    draw = ImageDraw.Draw(im=canvas)
    _draw_text_centered_box(
        draw=draw,
        text="RANK",
        box=(_s(420), _s(160), _s(496), _s(178)),
        font=_mono(pt=9.0),
        fill=(226, 232, 240, 175),
    )
    _draw_text_centered_box(
        draw=draw,
        text=copy.rank_grade,
        box=(_s(420), _s(178), _s(496), _s(220)),
        font=_mono(pt=24.0),
        fill=(251, 191, 36, 255),
    )


def _draw_share_kpis_and_habits(canvas: Image.Image, stats: UserRecapStats) -> None:
    """Draws the 4 KPI tiles and 3-column habits strip on `share_card.png`."""
    bot_stat_val = stats.bot_reply_count if stats.bot_reply_count > 0 else stats.bot_feature_count
    peak_hour = max(range(24), key=lambda h: stats.hourly_counts[h])
    kpis = (
        (f"{stats.total_msgs:,}", "總發言數", (224, 242, 254, 255)),
        (f"{stats.longest_streak} 天", "最長連登", (190, 242, 100, 255)),
        (f"{stats.night_owl_pct:.1f}%", f"夜貓 · {peak_hour:02d}h峰", (103, 232, 249, 255)),
        (f"{bot_stat_val:,} 次", "與破貓互動", (253, 230, 138, 255)),
    )
    for idx, (val, lbl, col) in enumerate(kpis):
        kx0 = 28.0 + idx * 123.5
        _draw_glass_panel(
            canvas=canvas,
            box_logical=(kx0, 258, kx0 + 113.5, 330),
            fill=(15, 22, 38, 188),
            outline=(255, 255, 255, 38),
            radius_logical=14.0,
        )
        draw = ImageDraw.Draw(im=canvas)
        vfont = _font(pt=16.5, bold=True)
        _draw_text_centered_box(
            draw=draw,
            text=_fit_text(draw=draw, text=val, font=vfont, max_width=_s(101)),
            box=(_s(kx0), _s(268), _s(kx0 + 113.5), _s(298)),
            font=vfont,
            fill=col,
        )
        _draw_text_centered_box(
            draw=draw,
            text=_fit_text(draw=draw, text=lbl, font=_font(pt=9.6), max_width=_s(103)),
            box=(_s(kx0), _s(300), _s(kx0 + 113.5), _s(322)),
            font=_font(pt=9.6),
            fill=(203, 213, 225, 185),
        )

    _draw_glass_panel(
        canvas=canvas,
        box_logical=(28, 344, 512, 420),
        fill=(22, 14, 32, 188),
        outline=(251, 113, 133, 68),
        radius_logical=15.0,
    )
    draw = ImageDraw.Draw(im=canvas)
    top_phrase = (
        f"「{stats.catchphrases[0].phrase}」 {stats.catchphrases[0].count:,}"
        if stats.catchphrases
        else "低調簡潔派"
    )
    links = stats.links
    link_pairs = (
        ("Threads", links.threads),
        ("YouTube", links.youtube),
        ("抖音/TikTok", links.douyin_tiktok),
        ("其他連結", links.other),
    )
    if links.total_links > 0:
        dom_name, dom_cnt = max(link_pairs, key=lambda p: p[1])
        top_link = f"{dom_name} {dom_cnt:,}"
    else:
        top_link = "今年少貼連結"
    top_ch = stats.top_channels[0].channel_name if stats.top_channels else "多元出沒"

    habits = (
        ("#1 口頭禪", top_phrase, (251, 113, 133, 255)),
        ("主力分享平台", top_link, (253, 186, 116, 255)),
        ("年度主場頻道", top_ch, (196, 181, 253, 255)),
    )
    for idx, (hlbl, hval, hcol) in enumerate(habits):
        hx = 42.0 + idx * 160.0
        if idx > 0:
            draw.line(
                xy=[(_s(hx - 6), _s(358)), (_s(hx - 6), _s(406))],
                fill=(255, 255, 255, 26),
                width=max(1, _s(0.9)),
            )
        draw.text(xy=(_s(hx), _s(358)), text=hlbl, font=_font(pt=9.6, bold=True), fill=hcol)
        draw.text(
            xy=(_s(hx), _s(380)),
            text=_fit_text(
                draw=draw, text=hval, font=_font(pt=13.2, bold=True), max_width=_s(144)
            ),
            font=_font(pt=13.2, bold=True),
            fill=(255, 255, 255, 255),
        )


def _draw_share_awards_and_bars(
    canvas: Image.Image, stats: UserRecapStats, copy: UserRecapCopy
) -> None:
    """Draws the compact 2x2 award chips and 4-axis score bars on `share_card.png`."""
    fallback_themes: tuple[RecapAwardTheme, ...] = ("gold", "coral", "emerald", "cyan")
    awards = list(copy.awards[:4])
    while len(awards) < 4:
        awards.append(
            RecapAward(
                badge="年度亮點",
                headline=f"{stats.year} 專屬足跡",
                kicker="",
                theme=fallback_themes[len(awards)],
            )
        )
    for idx, award in enumerate(awards):
        ax0 = 28.0 + (idx % 2) * 248.0
        ay0 = 434.0 + (idx // 2) * 70.0
        top_c, bot_c, accent_c, border_c = _AWARD_PALETTE[award.theme]
        _draw_gradient_panel(
            canvas=canvas,
            box_logical=(ax0, ay0, ax0 + 236.0, ay0 + 60.0),
            top_color=top_c,
            bottom_color=bot_c,
            outline=border_c,
            radius_logical=14.0,
            alpha=232,
        )
        draw = ImageDraw.Draw(im=canvas)
        _draw_vector_icon(
            draw=draw,
            cx=_s(ax0 + 22),
            cy=_s(ay0 + 30),
            size=_s(15),
            kind=award.theme,
            color=(*accent_c, 255),
        )
        draw.text(
            xy=(_s(ax0 + 40), _s(ay0 + 10)),
            text=_fit_text(
                draw=draw, text=award.badge, font=_font(pt=9.6, bold=True), max_width=_s(182)
            ),
            font=_font(pt=9.6, bold=True),
            fill=(*accent_c, 240),
        )
        draw.text(
            xy=(_s(ax0 + 40), _s(ay0 + 28)),
            text=_fit_text(
                draw=draw, text=award.headline, font=_font(pt=14.5, bold=True), max_width=_s(184)
            ),
            font=_font(pt=14.5, bold=True),
            fill=(255, 255, 255, 255),
        )

    _draw_glass_panel(
        canvas=canvas,
        box_logical=(28, 578, 512, 652),
        fill=(15, 20, 34, 185),
        outline=(255, 255, 255, 36),
        radius_logical=15.0,
    )
    draw = ImageDraw.Draw(im=canvas)
    radar_items = [
        (axis.label, axis.score, _RADAR_COLORS[idx % len(_RADAR_COLORS)])
        for idx, axis in enumerate(copy.radar_axes[:4])
    ]
    while len(radar_items) < 4:
        radar_items.append(("社群能量", 50, _RADAR_COLORS[len(radar_items)]))
    for idx, (label, score, col) in enumerate(radar_items):
        rx0 = 44.0 + (idx % 2) * 234.0
        ry0 = 590.0 + (idx // 2) * 30.0
        draw.text(
            xy=(_s(rx0), _s(ry0)),
            text=_fit_text(
                draw=draw, text=label, font=_font(pt=10.5, bold=True), max_width=_s(140)
            ),
            font=_font(pt=10.5, bold=True),
            fill=(241, 245, 249, 245),
        )
        _draw_text_right(
            draw=draw,
            text=str(score),
            right_x=_s(rx0 + 216.0),
            y=_s(ry0 - 1),
            font=_mono(pt=11.5),
            fill=(*col, 255),
        )
        ty = ry0 + 18.0
        draw.rounded_rectangle(
            xy=(_s(rx0), _s(ty), _s(rx0 + 216.0), _s(ty + 5.5)),
            radius=_s(2.8),
            fill=(255, 255, 255, 26),
        )
        fill_w = max(8.0, (max(10, min(100, score)) / 100.0) * 216.0)
        draw.rounded_rectangle(
            xy=(_s(rx0), _s(ty), _s(rx0 + fill_w), _s(ty + 5.5)), radius=_s(2.8), fill=(*col, 255)
        )


def _draw_share_roast_and_footer(
    canvas: Image.Image, stats: UserRecapStats, copy: UserRecapCopy
) -> None:
    """Draws the closing 破貓 1-liner roast box and footer bar on `share_card.png`."""
    _draw_glass_panel(
        canvas=canvas,
        box_logical=(28, 666, 512, 744),
        fill=(18, 15, 38, 224),
        outline=(167, 139, 250, 118),
        radius_logical=15.0,
        outline_width=1.2,
    )
    draw = ImageDraw.Draw(im=canvas)
    _draw_vector_icon(
        draw=draw, cx=_s(48), cy=_s(683), size=_s(10), kind="paw", color=(196, 181, 253, 255)
    )
    draw.text(
        xy=(_s(59), _s(676)),
        text="破貓一句話蓋章",
        font=_font(pt=9.8, bold=True),
        fill=(196, 181, 253, 255),
    )
    roast_font = _font(pt=13.5, bold=True)
    roast_quote = f"「{copy.roast_one_liner.strip().strip('「」')}」"
    for idx, line in enumerate(
        _wrap_cjk(draw=draw, text=roast_quote, font=roast_font, max_width=_s(452), max_lines=2)
    ):
        draw.text(
            xy=(_s(44), _s(696 + idx * 21)),
            text=line,
            font=roast_font,
            fill=(255, 255, 255, 255) if idx == 0 else (253, 230, 138, 255),
        )

    draw.line(
        xy=[(_s(28), _s(756)), (_s(512), _s(756))], fill=(255, 255, 255, 32), width=max(1, _s(1))
    )
    draw.text(
        xy=(_s(28), _s(767)),
        text=f"破貓 \u00d7 {stats.year} 年度回顧 · 五合一分享卡",
        font=_font(pt=9.6, bold=True),
        fill=(226, 232, 240, 160),
    )
    _draw_text_right(
        draw=draw,
        text=f"破貓 {stats.year}",
        right_x=_s(512),
        y=_s(767),
        font=_font(pt=9.8, bold=True),
        fill=(253, 230, 138, 185),
    )


def render_share_card(
    stats: UserRecapStats,
    copy: UserRecapCopy,
    cover_art: bytes | None = None,
    user_avatar: bytes | None = None,
    bot_avatar: bytes | None = None,
) -> bytes:
    """Renders a single self-contained 5-in-1 `1080x1620` shareable poster (`share_card.png`)."""
    canvas = _linear_gradient(
        size=_CANVAS_SIZE,
        stops=((0.0, (11, 10, 26)), (0.52, (16, 14, 34)), (1.0, (8, 9, 20))),
        direction="diagonal",
    )
    _paste_radial_glow(
        canvas=canvas,
        center_logical=(450, 120),
        radius_logical=240,
        color=(245, 158, 11),
        max_alpha=68,
    )
    _paste_radial_glow(
        canvas=canvas,
        center_logical=(80, 660),
        radius_logical=240,
        color=(139, 92, 246),
        max_alpha=72,
    )
    _draw_share_hero(
        canvas=canvas,
        stats=stats,
        copy=copy,
        cover_art=cover_art,
        user_avatar=user_avatar,
        bot_avatar=bot_avatar,
    )
    _draw_share_kpis_and_habits(canvas=canvas, stats=stats)
    _draw_share_awards_and_bars(canvas=canvas, stats=stats, copy=copy)
    _draw_share_roast_and_footer(canvas=canvas, stats=stats, copy=copy)
    return _finalize_png(canvas=canvas)


def render_user_recap_cards(  # noqa: PLR0913 -- all card inputs are explicit per-render arguments
    stats: UserRecapStats,
    copy: UserRecapCopy,
    cover_art: bytes | None = None,
    highlights_art: bytes | None = None,
    user_avatar: bytes | None = None,
    bot_avatar: bytes | None = None,
) -> list[bytes]:
    """Renders all 5 vertical `1080x1620` PNG recap cards and returns them in page order.

    Args:
        stats (UserRecapStats): Aggregated yearly user metrics.
        copy (UserRecapCopy): Structured Traditional Chinese copy for the 5 cards.
        cover_art (bytes | None): Optional AI-generated cover artwork for Card 1.
        highlights_art (bytes | None): Optional AI-generated 16:9 banner for Card 4.
        user_avatar (bytes | None): Optional user avatar image bytes for Cards 1 and 5.
        bot_avatar (bytes | None): Optional bot avatar image bytes for Cards 1 and 5.
    """
    return [
        _render_card_1(
            stats=stats,
            copy=copy,
            cover_art=cover_art,
            user_avatar=user_avatar,
            bot_avatar=bot_avatar,
        ),
        _render_card_2(stats=stats),
        _render_card_3(stats=stats),
        _render_card_4(stats=stats, copy=copy, highlights_art=highlights_art),
        _render_card_5(stats=stats, copy=copy, user_avatar=user_avatar, bot_avatar=bot_avatar),
    ]


def render_user_recap_bundle(  # noqa: PLR0913 -- explicit inputs for 5 story cards + share card
    stats: UserRecapStats,
    copy: UserRecapCopy,
    cover_art: bytes | None = None,
    highlights_art: bytes | None = None,
    user_avatar: bytes | None = None,
    bot_avatar: bytes | None = None,
) -> tuple[list[bytes], bytes]:
    """Renders the 5 story cards plus the consolidated 5-in-1 `share_card.png`."""
    cards = render_user_recap_cards(
        stats=stats,
        copy=copy,
        cover_art=cover_art,
        highlights_art=highlights_art,
        user_avatar=user_avatar,
        bot_avatar=bot_avatar,
    )
    share_card = render_share_card(
        stats=stats, copy=copy, cover_art=cover_art, user_avatar=user_avatar, bot_avatar=bot_avatar
    )
    return cards, share_card
