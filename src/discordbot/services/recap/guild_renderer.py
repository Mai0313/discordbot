"""Pure Pillow 2x-supersampled renderer for the 5 guild recap story cards + 5-in-1 share card.

Reuses shared drawing primitives from `renderer.py`, stays 100% Discord-free, and draws crisp
geometric vector icons instead of emoji glyphs so Linux Noto Sans CJK renders zero tofu boxes.
"""

from io import BytesIO
import math
from typing import Final, Literal
from collections.abc import Mapping

from PIL import Image, ImageOps, ImageDraw

from discordbot.services.recap.models import (
    RecapAward,
    GuildRecapCopy,
    GuildRecapStats,
    RecapAwardTheme,
)
from discordbot.services.recap.renderer import (
    RGB,
    RGBA,
    _SCALE,
    _CANVAS_SIZE,
    _RADAR_COLORS,
    _AWARD_PALETTE,
    _PHRASE_COLORS,
    _s,
    _font,
    _mono,
    _fit_text,
    _wrap_cjk,
    _load_font,
    _text_width,
    _finalize_png,
    _draw_text_right,
    _linear_gradient,
    _draw_dashed_line,
    _draw_glass_panel,
    _draw_radar_chart,
    _draw_vector_icon,
    _paste_radial_glow,
    _draw_gradient_panel,
    _alpha_vertical_scrim,
    _make_circular_avatar,
    _draw_text_centered_box,
)

type GuildIconKind = Literal["house", "bolt", "crown", "trophy", "id", "flame", "pin", "paw"]

_TALKER_COLORS: Final[tuple[RGB, ...]] = (
    (251, 191, 36),
    (251, 113, 133),
    (217, 70, 239),
    (167, 139, 250),
    (56, 189, 248),
)
_LINK_SEGMENT_COLORS: Final[tuple[RGB, ...]] = (
    (244, 63, 94),
    (249, 115, 22),
    (56, 189, 248),
    (168, 85, 247),
)


def _draw_guild_icon(  # noqa: PLR0913 -- icon primitive taking draw context, center, size, kind, and color
    draw: ImageDraw.ImageDraw, cx: int, cy: int, size: int, kind: GuildIconKind, color: RGBA
) -> None:
    """Draws crisp geometric vector icons for guild chrome and headers (zero emoji tofu)."""
    r = max(4, size // 2)
    if kind == "house":
        roof = [(cx, cy - r), (cx + r, cy - round(r * 0.08)), (cx - r, cy - round(r * 0.08))]
        draw.polygon(xy=roof, fill=color)
        draw.rounded_rectangle(
            xy=(cx - round(r * 0.72), cy - round(r * 0.14), cx + round(r * 0.72), cy + r),
            radius=max(1, r // 5),
            fill=color,
        )
        draw.rectangle(
            xy=(cx - round(r * 0.22), cy + round(r * 0.28), cx + round(r * 0.22), cy + r),
            fill=(15, 16, 28, 255),
        )
    elif kind == "bolt":
        pts = [
            (cx + round(r * 0.18), cy - r),
            (cx - round(r * 0.68), cy + round(r * 0.08)),
            (cx - round(r * 0.04), cy + round(r * 0.08)),
            (cx - round(r * 0.22), cy + r),
            (cx + round(r * 0.68), cy - round(r * 0.12)),
            (cx + round(r * 0.06), cy - round(r * 0.12)),
        ]
        draw.polygon(xy=pts, fill=color)
    elif kind == "crown":
        pts = [
            (cx - r, cy + round(r * 0.62)),
            (cx - r, cy - round(r * 0.32)),
            (cx - round(r * 0.42), cy + round(r * 0.12)),
            (cx, cy - round(r * 0.72)),
            (cx + round(r * 0.42), cy + round(r * 0.12)),
            (cx + r, cy - round(r * 0.32)),
            (cx + r, cy + round(r * 0.62)),
        ]
        draw.polygon(xy=pts, fill=color)
    elif kind == "flame":
        pts = [
            (cx, cy - r),
            (cx + round(r * 0.62), cy + round(r * 0.12)),
            (cx + round(r * 0.42), cy + round(r * 0.82)),
            (cx, cy + r),
            (cx - round(r * 0.42), cy + round(r * 0.82)),
            (cx - round(r * 0.62), cy + round(r * 0.12)),
        ]
        draw.polygon(xy=pts, fill=color)
    elif kind == "pin":
        draw.ellipse(
            xy=(cx - round(r * 0.56), cy - r, cx + round(r * 0.56), cy + round(r * 0.12)),
            fill=color,
        )
        draw.polygon(
            xy=[(cx - round(r * 0.28), cy), (cx + round(r * 0.28), cy), (cx, cy + r)], fill=color
        )
    else:
        _draw_vector_icon(draw=draw, cx=cx, cy=cy, size=size, kind=kind, color=color)


def _draw_guild_chrome(  # noqa: PLR0913 -- shared topbar and footer chrome parameters
    canvas: Image.Image,
    pill_text: str,
    icon_kind: GuildIconKind,
    icon_color: RGBA,
    right_badge: str,
    footer_left: str,
    year: int,
) -> None:
    """Draws the consistent top pill bar and bottom footer hairline on every guild card."""
    draw = ImageDraw.Draw(im=canvas)
    pill_font = _font(pt=10.8, bold=True)
    text_w = _text_width(draw=draw, text=pill_text, font=pill_font)
    pill_w_logical = 34 + (text_w / _SCALE) + 14
    _draw_glass_panel(
        canvas=canvas,
        box_logical=(30, 26, 30 + pill_w_logical, 54),
        fill=(255, 255, 255, 24),
        outline=(255, 255, 255, 48),
        radius_logical=14.0,
        outline_width=1.0,
    )
    draw = ImageDraw.Draw(im=canvas)
    _draw_guild_icon(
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
        text=right_badge,
        right_x=_s(510),
        y=_s(33),
        font=_mono(pt=11.0),
        fill=(255, 255, 255, 160),
    )

    draw.line(
        xy=[(_s(30), _s(754)), (_s(510), _s(754))], fill=(255, 255, 255, 32), width=max(1, _s(1))
    )
    footer_font = _mono(pt=9.2) if footer_left.isascii() else _font(pt=9.2, bold=True)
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


def _make_rounded_guild_icon(  # noqa: PLR0913 -- emblem styling parameters
    icon_bytes: bytes | None,
    size: int,
    fallback_initial: str,
    fallback_bg: RGB = (190, 42, 74),
    ring_color: RGBA = (251, 113, 133, 255),
    ring_width: int = 8,
    radius: int | None = None,
) -> Image.Image:
    """Returns a rounded-square guild emblem RGBA image, falling back to a monogram emblem."""
    corner = radius if radius is not None else max(8, round(size * 0.26))
    inner = Image.new(mode="RGBA", size=(size, size), color=(*fallback_bg, 255))
    decoded = False
    if icon_bytes:
        try:
            with Image.open(BytesIO(icon_bytes)) as opened:
                fitted = ImageOps.fit(
                    image=opened.convert("RGBA"),
                    size=(size, size),
                    method=Image.Resampling.LANCZOS,
                )
                inner.paste(fitted, (0, 0))
                decoded = True
        except Exception:
            # Broad on purpose: corrupt guild icon bytes degrade cleanly to monogram fallback.
            decoded = False
    if not decoded:
        mdraw = ImageDraw.Draw(im=inner)
        initial = (fallback_initial.strip()[:1] or "G").upper()
        mfont = _load_font(size=max(14, round(size * 0.44)), bold=True)
        _draw_text_centered_box(
            draw=mdraw, text=initial, box=(0, 0, size, size), font=mfont, fill=(255, 255, 255, 255)
        )
    mask = Image.new(mode="L", size=(size, size), color=0)
    ImageDraw.Draw(im=mask).rounded_rectangle(
        xy=(0, 0, size - 1, size - 1), radius=corner, fill=255
    )
    icon = Image.new(mode="RGBA", size=(size, size), color=(0, 0, 0, 0))
    icon.paste(inner, (0, 0), mask)
    if ring_width > 0:
        inset = ring_width // 2
        ImageDraw.Draw(im=icon).rounded_rectangle(
            xy=(inset, inset, size - 1 - inset, size - 1 - inset),
            radius=max(4, corner - inset),
            outline=ring_color,
            width=ring_width,
        )
    return icon


def _format_guild_date_range(stats: GuildRecapStats) -> str:
    """Formats the guild's active date span compactly for headers."""
    if stats.first_message_date and stats.last_message_date:
        start = stats.first_message_date.replace("-", "/")
        end = stats.last_message_date[5:].replace("-", "/")
        return f"{start} - {end}"
    return f"{stats.year}/01/01 - 12/31"


def _format_compact_count(count: int) -> str:
    """Formats large counts compactly (`44k`, `4.3k`, or plain integer)."""
    if count >= 10_000:
        return f"{count / 1000:.1f}k" if count < 100_000 else f"{round(count / 1000)}k"
    if count >= 1_000:
        return f"{count / 1000:.1f}k"
    return str(count)


def _format_chars_zh(total_chars: int) -> str:
    """Formats total character counts cleanly in Traditional Chinese units."""
    if total_chars >= 100_000:
        return f"{round(total_chars / 10_000):,} 萬"
    if total_chars >= 10_000:
        return f"{total_chars / 10_000:.1f} 萬"
    return f"{total_chars:,}"


def _format_burst_note(stats: GuildRecapStats) -> str:
    """Formats Card 2's peak-day burst caption using the peak hour when available."""
    if stats.peak_day is None:
        return "尚無高峰日"
    mmdd = stats.peak_day.date[5:].replace("-", "/")
    if stats.peak_day.peak_hour is not None and stats.peak_day.peak_hour_count > 0:
        hour = stats.peak_day.peak_hour
        if hour == 0:
            slot = "午夜"
        elif hour <= 5:
            slot = f"凌晨 {hour:02d}點"
        else:
            slot = f"{hour:02d}點"
        return f"{mmdd} {slot}爆刷 {stats.peak_day.peak_hour_count:,} 則"
    return f"{mmdd} 單日最高潮"


def _top_named_guild_link_platform(stats: GuildRecapStats) -> tuple[str, str, int] | None:
    """Returns `(display_name, tag_label, count)` for the top named link platform, or None."""
    links = stats.links
    if links.total_links <= 0:
        return None
    named: list[tuple[str, str, int]] = [
        ("X (Twitter)", "X連結", links.twitter_x),
        ("YouTube", "YT連結", links.youtube),
        ("Bilibili", "B站連結", links.bilibili),
        ("Threads", "脆文", links.threads),
        ("抖音/TikTok", "抖音", links.douyin_tiktok),
    ]
    best = max(named, key=lambda item: item[2])
    if best[2] > 0:
        return best
    return ("外部連結", "連結", links.total_links)


def _top_guild_link_segments(stats: GuildRecapStats) -> list[tuple[str, int, RGB]]:
    """Builds 4 display segments for the guild link battlefield (top 3 platforms + remaining)."""
    links = stats.links
    named: list[tuple[str, int]] = [
        ("X (Twitter)", links.twitter_x),
        ("YouTube", links.youtube),
        ("Bilibili", links.bilibili),
        ("Threads", links.threads),
        ("抖音 / TikTok", links.douyin_tiktok),
    ]
    # Keep deterministic preference order when counts tie at 0.
    ordered = sorted(named, key=lambda item: -item[1])
    top_three = ordered[:3]
    rest_pairs = ordered[3:]
    other_sum = links.other + sum(cnt for _, cnt in rest_pairs)
    has_threads_in_rest = any(name == "Threads" for name, _ in rest_pairs)
    other_label = "Threads · FB · 其他" if has_threads_in_rest else "其他社群 · 網頁"
    combined = [*top_three, (other_label, other_sum)]
    return [
        (label, cnt, _LINK_SEGMENT_COLORS[idx % len(_LINK_SEGMENT_COLORS)])
        for idx, (label, cnt) in enumerate(combined)
    ]


def _draw_guild_cover_fallback_scene(
    canvas: Image.Image, guild_name: str, guild_icon: bytes | None, bot_avatar: bytes | None
) -> None:
    """Draws the geometric + candlestick + glowing dual-emblem fallback scene for Card 1."""
    _paste_radial_glow(
        canvas=canvas,
        center_logical=(180, 290),
        radius_logical=240,
        color=(225, 29, 72),
        max_alpha=72,
    )
    _paste_radial_glow(
        canvas=canvas,
        center_logical=(410, 240),
        radius_logical=220,
        color=(245, 158, 11),
        max_alpha=68,
    )
    _paste_radial_glow(
        canvas=canvas,
        center_logical=(270, 340),
        radius_logical=260,
        color=(124, 58, 237),
        max_alpha=46,
    )

    layer = Image.new(mode="RGBA", size=_CANVAS_SIZE, color=(0, 0, 0, 0))
    ldraw = ImageDraw.Draw(im=layer)
    # Subtle grid and concentric rings.
    for gx in range(45, 540, 60):
        ldraw.line(
            xy=[(_s(gx), _s(120)), (_s(gx), _s(500))], fill=(255, 255, 255, 10), width=_s(0.8)
        )
    for gy in range(150, 500, 60):
        ldraw.line(
            xy=[(_s(20), _s(gy)), (_s(520), _s(gy))], fill=(255, 255, 255, 10), width=_s(0.8)
        )
    for radius, alpha in ((130, 42), (185, 30), (242, 18)):
        ldraw.ellipse(
            xy=(_s(270 - radius), _s(318 - radius), _s(270 + radius), _s(318 + radius)),
            outline=(251, 146, 60, alpha),
            width=max(2, _s(1.1)),
        )

    # Smooth decorative wave lines and stylized candlesticks on left/right edges.
    wave_pts = [(_s(18 + i * 26), _s(390 - i * 8 + math.sin(i * 0.45) * 24)) for i in range(20)]
    ldraw.line(xy=wave_pts, fill=(244, 63, 94, 72), width=_s(2.0))
    wave_pts_2 = [(_s(18 + i * 26), _s(408 - i * 9 + math.cos(i * 0.38) * 22)) for i in range(20)]
    ldraw.line(xy=wave_pts_2, fill=(251, 191, 36, 56), width=_s(1.6))

    candles = (
        (48, 326, 378, 310, 394, (56, 189, 248, 120)),
        (68, 308, 360, 294, 376, (52, 211, 153, 125)),
        (88, 336, 378, 322, 396, (244, 63, 94, 125)),
        (452, 216, 266, 200, 286, (52, 211, 153, 130)),
        (472, 238, 288, 224, 306, (244, 63, 94, 130)),
        (492, 202, 262, 188, 280, (251, 191, 36, 135)),
    )
    for cx, top, bot, wtop, wbot, col in candles:
        ldraw.line(xy=[(_s(cx), _s(wtop)), (_s(cx), _s(wbot))], fill=col, width=_s(1.8))
        ldraw.rounded_rectangle(
            xy=(_s(cx - 5), _s(top), _s(cx + 5), _s(bot)), radius=_s(2.5), fill=col
        )

    # Geometric floating diamonds and subtle chat-pill accents.
    for dx, dy, dr, col in (
        (82, 224, 24, (244, 63, 94, 64)),
        (448, 384, 20, (251, 191, 36, 68)),
        (124, 434, 14, (251, 191, 36, 56)),
    ):
        pts = [
            (_s(dx), _s(dy - dr)),
            (_s(dx + dr * 0.62), _s(dy)),
            (_s(dx), _s(dy + dr)),
            (_s(dx - dr * 0.62), _s(dy)),
        ]
        ldraw.polygon(xy=pts, fill=col, outline=(255, 255, 255, 42))

    ldraw.rounded_rectangle(
        xy=(_s(368), _s(176), _s(442), _s(208)),
        radius=_s(12),
        fill=(244, 63, 94, 34),
        outline=(251, 113, 133, 86),
        width=_s(1.1),
    )
    for dot_i in range(3):
        lx = 392 + dot_i * 13
        ldraw.ellipse(
            xy=(_s(lx - 2.6), _s(189.4), _s(lx + 2.6), _s(194.6)), fill=(253, 164, 175, 165)
        )
    canvas.alpha_composite(im=layer)

    # Glowing centered circular Guild Emblem + overlapping circular 破貓 badge.
    guild_circle = _make_circular_avatar(
        avatar_bytes=guild_icon,
        diameter=_s(174),
        fallback_initial=guild_name,
        fallback_bg=(160, 26, 48),
        ring_color=(251, 113, 133, 255),
        ring_width=_s(4.0),
    )
    canvas.alpha_composite(im=guild_circle, dest=(_s(154), _s(236)))

    bot_circle = _make_circular_avatar(
        avatar_bytes=bot_avatar,
        diameter=_s(118),
        fallback_initial="貓",
        fallback_bg=(245, 158, 11),
        ring_color=(251, 191, 36, 255),
        ring_width=_s(3.5),
    )
    canvas.alpha_composite(im=bot_circle, dest=(_s(298), _s(314)))


def _draw_guild_card_1_background(
    cover_art: bytes | None, guild_name: str, guild_icon: bytes | None, bot_avatar: bytes | None
) -> Image.Image:
    """Builds Card 1's background canvas with full-bleed AI cover art or geometric fallback."""
    canvas = _linear_gradient(
        size=_CANVAS_SIZE,
        stops=((0.0, (22, 9, 18)), (0.48, (30, 14, 24)), (1.0, (10, 9, 18))),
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
            # Broad on purpose: corrupt artwork bytes degrade to geometric fallback cover.
            art_loaded = False

    if not art_loaded:
        _draw_guild_cover_fallback_scene(
            canvas=canvas, guild_name=guild_name, guild_icon=guild_icon, bot_avatar=bot_avatar
        )

    scrim = _alpha_vertical_scrim(
        size=_CANVAS_SIZE,
        color=(8, 9, 18),
        alpha_stops=((0.0, 215), (0.22, 72), (0.48, 18), (0.64, 155), (0.82, 240), (1.0, 253)),
    )
    canvas.alpha_composite(im=scrim)
    return canvas


def _render_guild_card_1(
    stats: GuildRecapStats,
    copy: GuildRecapCopy,
    cover_art: bytes | None,
    guild_icon: bytes | None,
    bot_avatar: bytes | None,
) -> bytes:
    """Renders Guild Card 1: Cover backdrop/artwork, guild badge, annual title, subtitle, and 3 chips."""
    guild_name = stats.guild_name or f"Server {stats.guild_id}"
    canvas = _draw_guild_card_1_background(
        cover_art=cover_art, guild_name=guild_name, guild_icon=guild_icon, bot_avatar=bot_avatar
    )
    _draw_guild_chrome(
        canvas=canvas,
        pill_text=f"破貓 \u00d7 {stats.year} 群組年度大回顧",
        icon_kind="house",
        icon_color=(251, 146, 60, 255),
        right_badge="01 / 05",
        footer_left="SERVER WRAPPED · GUILD EDITION",
        year=stats.year,
    )

    canvas.alpha_composite(
        im=_make_rounded_guild_icon(
            icon_bytes=guild_icon,
            size=_s(56),
            fallback_initial=guild_name,
            ring_color=(251, 113, 133, 255),
            ring_width=_s(2.4),
        ),
        dest=(_s(30), _s(72)),
    )
    canvas.alpha_composite(
        im=_make_circular_avatar(
            avatar_bytes=bot_avatar,
            diameter=_s(23),
            fallback_initial="貓",
            fallback_bg=(245, 158, 11),
            ring_color=(10, 9, 18, 255),
            ring_width=_s(2.0),
        ),
        dest=(_s(68), _s(109)),
    )

    draw = ImageDraw.Draw(im=canvas)
    gfont = _font(pt=20.0, bold=True)
    draw.text(
        xy=(_s(100), _s(75)),
        text=_fit_text(draw=draw, text=guild_name, font=gfont, max_width=_s(408)),
        font=gfont,
        fill=(255, 255, 255, 255),
    )
    member_part = f"{stats.member_count:,} 位成員 · " if stats.member_count > 0 else ""
    meta_line = (
        f"{member_part}{stats.active_human_members:,} 位今年發聲 · "
        f"{_format_guild_date_range(stats=stats)}"
    )
    draw.text(
        xy=(_s(100), _s(106)),
        text=_fit_text(draw=draw, text=meta_line, font=_font(pt=10.8), max_width=_s(408)),
        font=_font(pt=10.8),
        fill=(226, 232, 240, 200),
    )

    eyebrow_text = f"{stats.year} 群組年度稱號"
    eyebrow_font = _font(pt=10.8, bold=True)
    ew = _text_width(draw=draw, text=eyebrow_text, font=eyebrow_font) / _SCALE + 26
    _draw_glass_panel(
        canvas=canvas,
        box_logical=(30, 504, 30 + ew, 530),
        fill=(225, 29, 72, 54),
        outline=(251, 113, 133, 138),
        radius_logical=13.0,
        outline_width=1.1,
    )
    draw = ImageDraw.Draw(im=canvas)
    _draw_text_centered_box(
        draw=draw,
        text=eyebrow_text,
        box=(_s(30), _s(504), _s(30 + ew), _s(530)),
        font=eyebrow_font,
        fill=(254, 205, 211, 255),
    )

    title_text = copy.annual_title.strip() or f"{stats.year} 年度群組"
    title_pt = 42.0
    while title_pt > 24.0 and _text_width(
        draw=draw, text=title_text, font=_font(pt=title_pt, bold=True)
    ) > _s(480):
        title_pt -= 2.0
    title_font = _font(pt=title_pt, bold=True)
    fitted_title = _fit_text(draw=draw, text=title_text, font=title_font, max_width=_s(480))
    draw.text(xy=(_s(32), _s(544)), text=fitted_title, font=title_font, fill=(0, 0, 0, 155))
    draw.text(xy=(_s(30), _s(542)), text=fitted_title, font=title_font, fill=(254, 234, 192, 255))

    sub_font = _font(pt=12.6, bold=False)
    for idx, line in enumerate(
        _wrap_cjk(
            draw=draw, text=copy.cover_subtitle, font=sub_font, max_width=_s(480), max_lines=2
        )
    ):
        draw.text(
            xy=(_s(30), _s(602 + idx * 21)), text=line, font=sub_font, fill=(241, 245, 249, 224)
        )

    bot_calls = stats.bot_feature_count if stats.bot_feature_count > 0 else stats.bot_reply_count
    chips = (
        (f"{stats.total_human_msgs:,}", "則", "今年群友總發言"),
        (f"{stats.active_human_members:,}", "人", "今年活躍發聲"),
        (f"{bot_calls:,}", "次", "召喚破貓開噴"),
    )
    for idx, (val, unit, label) in enumerate(chips):
        cx0 = 30.0 + idx * 164.0
        _draw_glass_panel(
            canvas=canvas,
            box_logical=(cx0, 660, cx0 + 152.0, 734),
            fill=(15, 20, 34, 205),
            outline=(255, 255, 255, 44),
            radius_logical=14.0,
            outline_width=1.1,
        )
        draw = ImageDraw.Draw(im=canvas)
        vfont = _font(pt=19.5, bold=True)
        fitted_val = _fit_text(draw=draw, text=val, font=vfont, max_width=_s(110))
        draw.text(
            xy=(_s(cx0 + 13), _s(671)), text=fitted_val, font=vfont, fill=(255, 255, 255, 255)
        )
        vw = _text_width(draw=draw, text=fitted_val, font=vfont)
        draw.text(
            xy=(_s(cx0 + 13) + vw + _s(3), _s(680)),
            text=unit,
            font=_font(pt=11.0, bold=True),
            fill=(251, 113, 133, 255),
        )
        draw.text(
            xy=(_s(cx0 + 13), _s(706)), text=label, font=_font(pt=10.4), fill=(203, 213, 225, 180)
        )

    return _finalize_png(canvas=canvas)


def _guild_hourly_bar_color(hour: int, val: int, h_max: int, peak_hour: int) -> RGBA:
    """Selects bar fill color for Card 2's 24-hour guild chart."""
    if val > 0 and hour == peak_hour:
        return (251, 191, 36, 255)
    if val > 0 and val >= h_max * 0.72:
        return (34, 211, 238, 240)
    if val == 0 or val < h_max * 0.05:
        return (148, 163, 184, 78)
    return (30, 136, 175, 195)


def _draw_guild_card_2_hourly_chart(canvas: Image.Image, stats: GuildRecapStats) -> None:
    """Draws Card 2's 24-hour Asia/Taipei guild heat bar chart."""
    _draw_glass_panel(
        canvas=canvas,
        box_logical=(30, 298, 510, 526),
        fill=(15, 23, 38, 178),
        outline=(255, 255, 255, 36),
        radius_logical=16.0,
    )
    draw = ImageDraw.Draw(im=canvas)
    hourly = list(stats.hourly_counts)
    h_max = max(hourly) if any(hourly) else 1
    peak_hour = stats.peak_hour
    draw.text(
        xy=(_s(46), _s(311)),
        text="24 小時群組熱度 (台灣時間)",
        font=_font(pt=13.0, bold=True),
        fill=(248, 250, 252, 255),
    )
    _draw_text_right(
        draw=draw,
        text=f"巔峰 {peak_hour:02d}:00 ({hourly[peak_hour]:,}) · 午夜 00:00 ({hourly[0]:,})",
        right_x=_s(494),
        y=_s(313),
        font=_font(pt=9.6, bold=True),
        fill=(253, 230, 138, 255),
    )

    tick_font = _mono(pt=9.0)
    for hour, val in enumerate(hourly):
        bx0 = 48.0 + hour * 18.7
        bh = max(3.0, (val / h_max) * 110.0) if val > 0 else 3.0
        draw.rounded_rectangle(
            xy=(_s(bx0), _s(456.0 - bh), _s(bx0 + 13.5), _s(456.0)),
            radius=_s(3.5),
            fill=_guild_hourly_bar_color(hour=hour, val=val, h_max=h_max, peak_hour=peak_hour),
        )
        if hour in (0, 6, 12, peak_hour, 21, 23):
            lbl = f"{hour:02d}"
            lw = _text_width(draw=draw, text=lbl, font=tick_font)
            lbl_col = (253, 230, 138, 255) if hour == peak_hour else (203, 213, 225, 165)
            draw.text(
                xy=(_s(bx0 + 6.75) - lw // 2, _s(462)), text=lbl, font=tick_font, fill=lbl_col
            )

    _draw_dashed_line(draw=draw, x0=_s(46), x1=_s(494), y=_s(484), color=(255, 255, 255, 36))
    q0, q1 = stats.quietest_hours[0], stats.quietest_hours[1]
    quiet_text = (
        f"最安靜時段 {q0:02d}-{q1:02d} 點整年僅 {stats.quietest_hours_count:,} 則，"
        f"全群唯一休戰區間；{peak_hour:02d} 點衝頂最嗨。"
    )
    draw.text(
        xy=(_s(46), _s(494)),
        text=_fit_text(draw=draw, text=quiet_text, font=_font(pt=10.6), max_width=_s(448)),
        font=_font(pt=10.6),
        fill=(186, 230, 253, 225),
    )


def _draw_guild_card_2_monthly_chart(canvas: Image.Image, stats: GuildRecapStats) -> None:
    """Draws Card 2's 12-month guild activity trend bar chart."""
    _draw_glass_panel(
        canvas=canvas,
        box_logical=(30, 540, 510, 736),
        fill=(15, 23, 38, 178),
        outline=(255, 255, 255, 36),
        radius_logical=16.0,
    )
    draw = ImageDraw.Draw(im=canvas)
    monthly = list(stats.monthly_counts)
    m_max = max(monthly) if any(monthly) else 1
    peak_m_idx = max(range(12), key=lambda idx: monthly[idx])
    top_months = set(sorted(range(12), key=lambda idx: monthly[idx], reverse=True)[:4])

    draw.text(
        xy=(_s(46), _s(554)),
        text=f"{stats.year} 每月活躍走勢",
        font=_font(pt=13.0, bold=True),
        fill=(248, 250, 252, 255),
    )
    peak_m_val = monthly[peak_m_idx]
    _draw_text_right(
        draw=draw,
        text=f"{peak_m_idx + 1} 月登頂 {_format_compact_count(count=peak_m_val)}",
        right_x=_s(494),
        y=_s(556),
        font=_font(pt=10.2, bold=True),
        fill=(190, 242, 100, 255),
    )

    val_font = _mono(pt=8.2)
    lbl_font = _font(pt=9.2, bold=True)
    for idx, val in enumerate(monthly):
        mx0 = 48.0 + idx * 36.7
        bh = max(4.0, (val / m_max) * 82.0) if val > 0 else 3.0
        my0 = 696.0 - bh
        if val > 0 and idx == peak_m_idx:
            mfill: RGBA = (163, 230, 53, 255)
        elif val > 0 and idx in top_months:
            mfill = (34, 211, 238, 228)
        elif val > 0:
            mfill = (56, 189, 248, 125)
        else:
            mfill = (148, 163, 184, 52)
        draw.rounded_rectangle(
            xy=(_s(mx0), _s(my0), _s(mx0 + 27.5), _s(696.0)), radius=_s(5.0), fill=mfill
        )
        if val > 0:
            vtxt = _format_compact_count(count=val)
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


def _render_guild_card_2(stats: GuildRecapStats) -> bytes:
    """Renders Guild Card 2: Total human messages, 3 KPIs, 24h TPE bar chart, and 12-month trend."""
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
        max_alpha=68,
    )
    _paste_radial_glow(
        canvas=canvas,
        center_logical=(70, 680),
        radius_logical=220,
        color=(163, 230, 53),
        max_alpha=48,
    )
    _draw_guild_chrome(
        canvas=canvas,
        pill_text="群組脈搏與暴走節律",
        icon_kind="bolt",
        icon_color=(251, 191, 36, 255),
        right_badge="02 / 05",
        footer_left=f"SOURCE · MESSAGES.DB (HUMANS ONLY · {stats.year})",
        year=stats.year,
    )

    draw = ImageDraw.Draw(im=canvas)
    draw.text(
        xy=(_s(30), _s(66)),
        text=f"{stats.year} SERVER MESSAGES",
        font=_mono(pt=10.8),
        fill=(34, 211, 238, 255),
    )
    hero_font = _font(pt=50.0, bold=True)
    draw.text(
        xy=(_s(30), _s(84)),
        text=_fit_text(
            draw=draw, text=f"{stats.total_human_msgs:,}", font=hero_font, max_width=_s(480)
        ),
        font=hero_font,
        fill=(224, 242, 254, 255),
    )
    line1 = f"全群共敲出 {_format_chars_zh(total_chars=stats.total_chars)} 字，平均 {stats.avg_chars:.1f} 字/則；"
    if stats.top_channels:
        top_ch = stats.top_channels[0]
        line2 = f"{top_ch.channel_name} 獨扛全服 {top_ch.share_pct:.1f}% 聊天火力。"
    else:
        line2 = f"今年共有 {stats.active_human_members:,} 位群友在頻道裡留下足跡。"
    sub_font = _font(pt=12.0)
    draw.text(
        xy=(_s(30), _s(151)),
        text=_fit_text(draw=draw, text=line1, font=sub_font, max_width=_s(480)),
        font=sub_font,
        fill=(226, 232, 240, 225),
    )
    draw.text(
        xy=(_s(30), _s(171)),
        text=_fit_text(draw=draw, text=line2, font=sub_font, max_width=_s(480)),
        font=sub_font,
        fill=(190, 242, 100, 225),
    )

    peak_val = f"{stats.peak_day.count:,} 則" if stats.peak_day else "0 則"
    kpis = (
        (
            f"{stats.active_days} 天",
            "年度活躍天數",
            f"連聊 {stats.longest_streak} 天不斷火",
            (190, 242, 100, 255),
        ),
        (peak_val, "年度最狂單日", _format_burst_note(stats=stats), (253, 230, 138, 255)),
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
            box_logical=(kx0, 198, kx0 + 152.0, 284),
            fill=(15, 23, 38, 178),
            outline=(255, 255, 255, 36),
            radius_logical=15.0,
        )
        draw = ImageDraw.Draw(im=canvas)
        vfont = _font(pt=19.5, bold=True)
        draw.text(
            xy=(_s(kx0 + 13), _s(209)),
            text=_fit_text(draw=draw, text=val, font=vfont, max_width=_s(128)),
            font=vfont,
            fill=val_col,
        )
        draw.text(
            xy=(_s(kx0 + 13), _s(240)),
            text=lbl,
            font=_font(pt=10.6, bold=True),
            fill=(241, 245, 249, 200),
        )
        nfont = _font(pt=9.4)
        draw.text(
            xy=(_s(kx0 + 13), _s(259)),
            text=_fit_text(draw=draw, text=note, font=nfont, max_width=_s(128)),
            font=nfont,
            fill=(148, 163, 184, 195),
        )

    _draw_guild_card_2_hourly_chart(canvas=canvas, stats=stats)
    _draw_guild_card_2_monthly_chart(canvas=canvas, stats=stats)
    return _finalize_png(canvas=canvas)


def _draw_guild_card_3_talkers(
    canvas: Image.Image, stats: GuildRecapStats, talker_avatars: Mapping[int, bytes]
) -> None:
    """Draws Card 3's Top 5 human talkers leaderboard with circular avatars and proportional bars."""
    _draw_glass_panel(
        canvas=canvas,
        box_logical=(30, 130, 510, 418),
        fill=(22, 14, 30, 184),
        outline=(255, 255, 255, 36),
        radius_logical=16.0,
    )
    draw = ImageDraw.Draw(im=canvas)
    draw.text(
        xy=(_s(46), _s(144)),
        text=f"{stats.year} 真人話癆榜 TOP 5",
        font=_font(pt=13.0, bold=True),
        fill=(248, 250, 252, 255),
    )
    bot_note = (
        f"已排除機器人 ({stats.excluded_bot_msgs:,} 則)"
        if stats.excluded_bot_msgs > 0
        else "僅統計真人發言"
    )
    _draw_text_right(
        draw=draw,
        text=bot_note,
        right_x=_s(494),
        y=_s(146),
        font=_font(pt=9.8),
        fill=(203, 213, 225, 165),
    )

    if not stats.top_talkers:
        _draw_text_centered_box(
            draw=draw,
            text="尚無可歸戶之真人成員發言統計",
            box=(_s(46), _s(180), _s(494), _s(370)),
            font=_font(pt=13.0),
            fill=(203, 213, 225, 175),
        )
        return

    top_count = max(stats.top_talkers[0].message_count, 1)
    row_y = 175.0
    for idx, talker in enumerate(stats.top_talkers[:5]):
        col = _TALKER_COLORS[idx % len(_TALKER_COLORS)]
        rank_col: RGBA = (251, 191, 36, 255) if idx == 0 else (203, 213, 225, 165)
        draw = ImageDraw.Draw(im=canvas)
        draw.text(
            xy=(_s(46), _s(row_y + 7)), text=f"#{idx + 1}", font=_mono(pt=11.5), fill=rank_col
        )

        avatar = _make_circular_avatar(
            avatar_bytes=talker_avatars.get(talker.user_id),
            diameter=_s(30),
            fallback_initial=talker.display_name,
            fallback_bg=col,
            ring_color=(*col, 240),
            ring_width=_s(1.6),
        )
        canvas.alpha_composite(im=avatar, dest=(_s(76), _s(row_y + 1)))

        draw = ImageDraw.Draw(im=canvas)
        name_font = _font(pt=12.6, bold=True)
        count_txt = f"{talker.message_count:,} 則"
        count_font = _font(pt=12.2, bold=True)
        count_w = _text_width(draw=draw, text=count_txt, font=count_font)
        max_name_w = max(_s(90), _s(370) - count_w)
        fitted_name = _fit_text(
            draw=draw, text=talker.display_name, font=name_font, max_width=max_name_w
        )
        draw.text(
            xy=(_s(116), _s(row_y)), text=fitted_name, font=name_font, fill=(255, 255, 255, 255)
        )
        name_w = _text_width(draw=draw, text=fitted_name, font=name_font)
        if talker.username and talker.username != talker.display_name:
            handle_max = _s(364) - count_w - name_w
            if handle_max > _s(46):
                hfont = _font(pt=9.8)
                draw.text(
                    xy=(_s(116) + name_w + _s(6), _s(row_y + 3)),
                    text=_fit_text(
                        draw=draw, text=f"@{talker.username}", font=hfont, max_width=handle_max
                    ),
                    font=hfont,
                    fill=(148, 163, 184, 185),
                )

        _draw_text_right(
            draw=draw,
            text=count_txt,
            right_x=_s(494),
            y=_s(row_y + 1),
            font=count_font,
            fill=(*col, 255),
        )
        bar_y = row_y + 22.0
        draw.rounded_rectangle(
            xy=(_s(116), _s(bar_y), _s(494), _s(bar_y + 5.8)),
            radius=_s(2.9),
            fill=(255, 255, 255, 22),
        )
        fill_w = max(10.0, (talker.message_count / top_count) * 378.0)
        draw.rounded_rectangle(
            xy=(_s(116), _s(bar_y), _s(116.0 + fill_w), _s(bar_y + 5.8)),
            radius=_s(2.9),
            fill=(*col, 255),
        )
        row_y += 40.5

    draw = ImageDraw.Draw(im=canvas)
    _draw_dashed_line(draw=draw, x0=_s(46), x1=_s(494), y=_s(384), color=(255, 255, 255, 32))
    draw.text(
        xy=(_s(46), _s(393)),
        text=f"共 {stats.active_human_members:,} 位真人成員發聲",
        font=_font(pt=9.8),
        fill=(148, 163, 184, 195),
    )
    top_sum = sum(t.message_count for t in stats.top_talkers[:5])
    if len(stats.top_talkers) >= 2:
        gap = stats.top_talkers[0].message_count - stats.top_talkers[1].message_count
        leader = stats.top_talkers[0].display_name[:6]
        right_summary = f"前五合計 {top_sum:,} 則 · {leader} 領先 {gap:,} 則"
    else:
        right_summary = f"前五合計 {top_sum:,} 則"
    _draw_text_right(
        draw=draw,
        text=_fit_text(
            draw=draw, text=right_summary, font=_font(pt=9.8, bold=True), max_width=_s(270)
        ),
        right_x=_s(494),
        y=_s(393),
        font=_font(pt=9.8, bold=True),
        fill=(253, 230, 138, 225),
    )


def _draw_guild_card_3_phrases_and_links(canvas: Image.Image, stats: GuildRecapStats) -> None:
    """Draws Card 3's Top 5 server catchphrase tiles and external link battlefield."""
    _draw_glass_panel(
        canvas=canvas,
        box_logical=(30, 432, 510, 568),
        fill=(22, 14, 30, 184),
        outline=(255, 255, 255, 36),
        radius_logical=16.0,
    )
    draw = ImageDraw.Draw(im=canvas)
    draw.text(
        xy=(_s(46), _s(446)),
        text="群組年度高頻熱詞 TOP 5",
        font=_font(pt=12.8, bold=True),
        fill=(248, 250, 252, 255),
    )
    _draw_text_right(
        draw=draw,
        text="含該字詞之真人訊息數",
        right_x=_s(494),
        y=_s(448),
        font=_font(pt=9.6),
        fill=(203, 213, 225, 160),
    )

    if stats.catchphrases:
        phrases = stats.catchphrases[:5]
        tile_w = 83.2
        gap = 8.0
        for idx, item in enumerate(phrases):
            tx0 = 46.0 + idx * (tile_w + gap)
            col = _PHRASE_COLORS[idx % len(_PHRASE_COLORS)]
            _draw_glass_panel(
                canvas=canvas,
                box_logical=(tx0, 474, tx0 + tile_w, 532),
                fill=(255, 255, 255, 16),
                outline=(255, 255, 255, 34),
                radius_logical=12.0,
                outline_width=0.9,
            )
            draw = ImageDraw.Draw(im=canvas)
            pfont = _font(pt=11.4, bold=True)
            _draw_text_centered_box(
                draw=draw,
                text=_fit_text(
                    draw=draw, text=f"「{item.phrase}」", font=pfont, max_width=_s(tile_w - 8)
                ),
                box=(_s(tx0), _s(480), _s(tx0 + tile_w), _s(504)),
                font=pfont,
                fill=(255, 255, 255, 255),
            )
            cfont = _mono(pt=11.8)
            _draw_text_centered_box(
                draw=draw,
                text=_fit_text(
                    draw=draw, text=f"{item.count:,}", font=cfont, max_width=_s(tile_w - 8)
                ),
                box=(_s(tx0), _s(504), _s(tx0 + tile_w), _s(526)),
                font=cfont,
                fill=(*col, 255),
            )
        top_p = phrases[0]
        caption = f"「{top_p.phrase}」以 {top_p.count:,} 則稱霸全群年度洗腦詞，出現率 {top_p.share_ratio * 100:.1f}%。"
        draw.text(
            xy=(_s(46), _s(542)),
            text=_fit_text(draw=draw, text=caption, font=_font(pt=10.2), max_width=_s(448)),
            font=_font(pt=10.2),
            fill=(186, 230, 253, 215),
        )
    else:
        _draw_text_centered_box(
            draw=draw,
            text="今年群組話題多元，尚無壓倒性重複熱詞",
            box=(_s(46), _s(476), _s(494), _s(552)),
            font=_font(pt=12.0),
            fill=(203, 213, 225, 175),
        )

    _draw_glass_panel(
        canvas=canvas,
        box_logical=(30, 582, 510, 738),
        fill=(22, 14, 30, 184),
        outline=(255, 255, 255, 36),
        radius_logical=16.0,
    )
    draw = ImageDraw.Draw(im=canvas)
    links = stats.links
    segments = _top_guild_link_segments(stats=stats)
    draw.text(
        xy=(_s(46), _s(596)),
        text=f"外部連結轟炸戰場 · 共 {links.total_links:,} 則",
        font=_font(pt=12.8, bold=True),
        fill=(248, 250, 252, 255),
    )
    top_named_link = _top_named_guild_link_platform(stats=stats)
    dom_name = top_named_link[0] if top_named_link is not None else "今年少貼連結"
    _draw_text_right(
        draw=draw,
        text=f"主力戰場: {dom_name}" if top_named_link is not None else dom_name,
        right_x=_s(494),
        y=_s(598),
        font=_font(pt=9.8),
        fill=(253, 186, 116, 220),
    )

    draw.rounded_rectangle(
        xy=(_s(46), _s(628), _s(494), _s(646)), radius=_s(9.0), fill=(255, 255, 255, 22)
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
                xy=(_s(cursor_x), _s(628), _s(cursor_x + seg_w), _s(646)),
                radius=_s(6.0),
                fill=(*col, 255),
            )
            cursor_x += seg_w + 3.0

    for idx, (label, cnt, col) in enumerate(segments):
        lx0 = 46.0 + (idx % 2) * 232.0
        ly0 = 664.0 + (idx // 2) * 30.0
        draw.ellipse(xy=(_s(lx0), _s(ly0 + 4), _s(lx0 + 8.5), _s(ly0 + 12.5)), fill=(*col, 255))
        draw.text(
            xy=(_s(lx0 + 15), _s(ly0)),
            text=_fit_text(draw=draw, text=label, font=_font(pt=10.8), max_width=_s(118)),
            font=_font(pt=10.8),
            fill=(226, 232, 240, 220),
        )
        pct = round((cnt / links.total_links) * 100) if links.total_links > 0 else 0
        _draw_text_right(
            draw=draw,
            text=f"{cnt:,} ({pct}%)",
            right_x=_s(lx0 + 214),
            y=_s(ly0),
            font=_font(pt=10.8, bold=True),
            fill=(255, 255, 255, 255),
        )


def _render_guild_card_3(stats: GuildRecapStats, talker_avatars: Mapping[int, bytes]) -> bytes:
    """Renders Guild Card 3: Top 5 human talkers, Top 5 catchphrases, and external links."""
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
    _draw_guild_chrome(
        canvas=canvas,
        pill_text="話癆榜 · 群組熱詞 · 連結戰場",
        icon_kind="crown",
        icon_color=(251, 191, 36, 255),
        right_badge="03 / 05",
        footer_left="HUMAN LEADERBOARD & COMMUNITY PULSE",
        year=stats.year,
    )

    draw = ImageDraw.Draw(im=canvas)
    draw.text(
        xy=(_s(30), _s(64)),
        text="SERVER HALL OF FAME",
        font=_mono(pt=10.6),
        fill=(251, 113, 133, 255),
    )
    head_font = _font(pt=26.0, bold=True)
    if stats.top_talkers:
        p1 = "核心話癆扛下 "
        pct_str = f"{stats.top_talkers_share_pct:.1f}%"
        p3 = " 發言"
        draw.text(xy=(_s(30), _s(84)), text=p1, font=head_font, fill=(255, 255, 255, 255))
        w1 = _text_width(draw=draw, text=p1, font=head_font)
        draw.text(
            xy=(_s(30) + w1, _s(84)), text=pct_str, font=head_font, fill=(253, 186, 116, 255)
        )
        w2 = _text_width(draw=draw, text=pct_str, font=head_font)
        draw.text(
            xy=(_s(30) + w1 + w2, _s(84)), text=p3, font=head_font, fill=(255, 255, 255, 255)
        )
    else:
        draw.text(
            xy=(_s(30), _s(84)),
            text="群組年度名場面與熱詞",
            font=head_font,
            fill=(255, 255, 255, 255),
        )

    _draw_guild_card_3_talkers(canvas=canvas, stats=stats, talker_avatars=talker_avatars)
    _draw_guild_card_3_phrases_and_links(canvas=canvas, stats=stats)
    return _finalize_png(canvas=canvas)


def _draw_guild_card_4_banner(
    canvas: Image.Image,
    stats: GuildRecapStats,
    highlights_art: bytes | None,
    guild_icon: bytes | None,
    bot_avatar: bytes | None,
) -> None:
    """Draws Card 4's rounded 16:9 banner (AI artwork or sleek geometric guild+破貓 emblem)."""
    bx0, by0, bx1, by1 = _s(30), _s(132), _s(510), _s(314)
    bw, bh = bx1 - bx0, by1 - by0
    banner = _linear_gradient(
        size=(bw, bh),
        stops=((0.0, (12, 46, 40)), (0.52, (16, 32, 42)), (1.0, (44, 24, 22))),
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
            # Broad on purpose: corrupt banner bytes degrade to geometric emblem banner.
            banner_loaded = False

    if not banner_loaded:
        bdraw = ImageDraw.Draw(im=banner)
        for gx in range(_s(40), bw, _s(44)):
            bdraw.line(xy=[(gx, 0), (gx, bh)], fill=(255, 255, 255, 12), width=max(1, _s(0.8)))
        for gy in range(_s(36), bh, _s(44)):
            bdraw.line(xy=[(0, gy), (bw, gy)], fill=(255, 255, 255, 12), width=max(1, _s(0.8)))

        # Decorative trend line on left + chat cards on right.
        trend_pts = [
            (_s(20), _s(118)),
            (_s(58), _s(84)),
            (_s(86), _s(102)),
            (_s(120), _s(52)),
            (_s(154), _s(126)),
            (_s(186), _s(94)),
        ]
        bdraw.line(xy=trend_pts[:3], fill=(52, 211, 153, 220), width=_s(2.8))
        bdraw.line(xy=trend_pts[2:4], fill=(251, 191, 36, 220), width=_s(2.8))
        bdraw.line(xy=trend_pts[3:], fill=(244, 63, 94, 220), width=_s(2.8))
        for px, py in (trend_pts[3], trend_pts[4]):
            bdraw.ellipse(
                xy=(px - _s(4), py - _s(4), px + _s(4), py + _s(4)), fill=(253, 230, 138, 255)
            )

        cx, cy = bw // 2, bh // 2 - _s(8)
        for radius, alpha in ((58, 72), (82, 42)):
            bdraw.ellipse(
                xy=(cx - _s(radius), cy - _s(radius), cx + _s(radius), cy + _s(radius)),
                outline=(251, 191, 36, alpha),
                width=max(2, _s(1.2)),
            )

        bdraw.rounded_rectangle(
            xy=(_s(308), _s(42), _s(386), _s(72)),
            radius=_s(10),
            fill=(244, 63, 94, 42),
            outline=(251, 113, 133, 120),
            width=_s(1.1),
        )
        bdraw.line(
            xy=[(_s(322), _s(57)), (_s(372), _s(57))], fill=(254, 205, 211, 200), width=_s(2.2)
        )
        bdraw.rounded_rectangle(
            xy=(_s(326), _s(84), _s(422), _s(114)),
            radius=_s(10),
            fill=(245, 158, 11, 36),
            outline=(251, 191, 36, 120),
            width=_s(1.1),
        )
        bdraw.line(
            xy=[(_s(342), _s(99)), (_s(406), _s(99))], fill=(253, 230, 138, 200), width=_s(2.2)
        )

        bot_badge = _make_circular_avatar(
            avatar_bytes=bot_avatar,
            diameter=_s(96),
            fallback_initial="貓",
            fallback_bg=(245, 158, 11),
            ring_color=(251, 191, 36, 245),
            ring_width=_s(3.0),
        )
        banner.alpha_composite(im=bot_badge, dest=(cx - _s(48), cy - _s(48)))

        g_emblem = _make_rounded_guild_icon(
            icon_bytes=guild_icon,
            size=_s(46),
            fallback_initial=stats.guild_name or "G",
            ring_color=(251, 113, 133, 245),
            ring_width=_s(2.2),
        )
        banner.alpha_composite(im=g_emblem, dest=(bw - _s(66), _s(20)))

    banner.alpha_composite(
        im=_alpha_vertical_scrim(
            size=(bw, bh), color=(7, 20, 17), alpha_stops=((0.0, 0), (0.62, 24), (1.0, 215))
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

    draw = ImageDraw.Draw(im=canvas)
    _draw_vector_icon(
        draw=draw, cx=_s(50), cy=_s(295), size=_s(9), kind="spark", color=(167, 243, 208, 255)
    )
    draw.text(
        xy=(_s(60), _s(287)),
        text=f"嚴選自本群 {stats.year} 公開社群記憶檔案",
        font=_font(pt=10.6, bold=True),
        fill=(167, 243, 208, 245),
    )


def _render_guild_card_4(
    stats: GuildRecapStats,
    copy: GuildRecapCopy,
    highlights_art: bytes | None,
    guild_icon: bytes | None,
    bot_avatar: bytes | None,
) -> bytes:
    """Renders Guild Card 4: Widescreen highlights banner and 2x2 server lore awards grid."""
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
    _draw_guild_chrome(
        canvas=canvas,
        pill_text=f"{stats.year} 群組名場面大獎",
        icon_kind="trophy",
        icon_color=(253, 230, 138, 255),
        right_badge="04 / 05",
        footer_left=f"COMMUNITY MEMORY · GUILD {stats.guild_id}",
        year=stats.year,
    )

    draw = ImageDraw.Draw(im=canvas)
    draw.text(
        xy=(_s(30), _s(66)),
        text="SERVER LORE AWARDS",
        font=_mono(pt=10.8),
        fill=(52, 211, 153, 255),
    )
    hfont = _font(pt=27.0, bold=True)
    p1 = "破貓欽點 "
    draw.text(xy=(_s(30), _s(84)), text=p1, font=hfont, fill=(255, 255, 255, 255))
    draw.text(
        xy=(_s(30) + _text_width(draw=draw, text=p1, font=hfont), _s(84)),
        text="四大群組名場面",
        font=hfont,
        fill=(253, 230, 138, 255),
    )

    _draw_guild_card_4_banner(
        canvas=canvas,
        stats=stats,
        highlights_art=highlights_art,
        guild_icon=guild_icon,
        bot_avatar=bot_avatar,
    )

    fallback_themes: tuple[RecapAwardTheme, ...] = ("gold", "coral", "emerald", "cyan")
    awards = list(copy.awards[:4])
    while len(awards) < 4:
        awards.append(
            RecapAward(
                badge="年度精選獎",
                headline=f"{stats.year} 群組名場面",
                kicker="這一年全群一起寫下的真實歷史",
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
        tfont = _font(pt=20.0, bold=True)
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
        kfont = _font(pt=11.2)
        for line_i, line in enumerate(
            _wrap_cjk(draw=draw, text=award.kicker, font=kfont, max_width=_s(206), max_lines=2)
        ):
            draw.text(
                xy=(_s(ax0 + 14), _s(ay0 + 135 + line_i * 20)),
                text=line,
                font=kfont,
                fill=(226, 232, 240, 215),
            )

    return _finalize_png(canvas=canvas)


def _derive_guild_profile_tags(stats: GuildRecapStats) -> list[str]:
    """Derives up to 3 crisp stat-backed `#` chips for Card 5's certified guild header."""
    tags: list[str] = []
    if stats.catchphrases:
        top = stats.catchphrases[0]
        tags.append(f"#{top.phrase[:4]} {top.count:,}")
    top_named_link = _top_named_guild_link_platform(stats=stats)
    if top_named_link is not None:
        _, tag_label, dom_cnt = top_named_link
        tags.append(f"#{tag_label} {dom_cnt:,}")
    if stats.bot_guild_rank is not None:
        tags.append(f"#全站第{stats.bot_guild_rank}")
    else:
        tags.append(f"#{stats.active_human_members:,}人活躍")
    return tags[:3]


def _draw_guild_card_5_header(
    canvas: Image.Image,
    stats: GuildRecapStats,
    copy: GuildRecapCopy,
    guild_icon: bytes | None,
    bot_avatar: bytes | None,
) -> None:
    """Draws Card 5's certified guild ID header card and rank stamp."""
    guild_name = stats.guild_name or f"Server {stats.guild_id}"
    _draw_gradient_panel(
        canvas=canvas,
        box_logical=(30, 68, 510, 174),
        top_color=(56, 36, 42),
        bottom_color=(36, 24, 66),
        outline=(251, 191, 36, 128),
        radius_logical=18.0,
        alpha=226,
    )
    canvas.alpha_composite(
        im=_make_rounded_guild_icon(
            icon_bytes=guild_icon,
            size=_s(64),
            fallback_initial=guild_name,
            ring_color=(251, 113, 133, 255),
            ring_width=_s(2.5),
        ),
        dest=(_s(46), _s(88)),
    )
    canvas.alpha_composite(
        im=_make_circular_avatar(
            avatar_bytes=bot_avatar,
            diameter=_s(25),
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
        text=f"{stats.year} CERTIFIED GUILD",
        font=_mono(pt=9.6),
        fill=(253, 230, 138, 255),
    )
    id_title_pt = 23.0
    while id_title_pt > 16.0 and _text_width(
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
    tag_font = _font(pt=9.4, bold=True)
    for raw_tag in _derive_guild_profile_tags(stats=stats):
        tag = _fit_text(draw=draw, text=raw_tag, font=tag_font, max_width=_s(110))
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
        fill=(15, 10, 30, 205),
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


def _draw_guild_card_5_roast_and_radar(canvas: Image.Image, copy: GuildRecapCopy) -> None:
    """Draws Card 5's 破貓 roast stamp box and 4-axis diamond radar + horizontal bars."""
    _draw_glass_panel(
        canvas=canvas,
        box_logical=(30, 190, 510, 298),
        fill=(18, 15, 38, 222),
        outline=(167, 139, 250, 108),
        radius_logical=17.0,
        outline_width=1.2,
    )
    draw = ImageDraw.Draw(im=canvas)
    _draw_guild_icon(
        draw=draw, cx=_s(52), cy=_s(210), size=_s(11), kind="paw", color=(196, 181, 253, 255)
    )
    draw.text(
        xy=(_s(64), _s(202)),
        text="破貓一句話蓋章",
        font=_font(pt=10.5, bold=True),
        fill=(196, 181, 253, 255),
    )
    roast_font = _font(pt=15.5, bold=True)
    roast_quote = f"「{copy.one_liner_roast.strip().strip('「」')}」"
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
        fill=(15, 20, 34, 178),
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


def _render_guild_card_5(
    stats: GuildRecapStats,
    copy: GuildRecapCopy,
    guild_icon: bytes | None,
    bot_avatar: bytes | None,
) -> bytes:
    """Renders Guild Card 5: 群組破貓鑑定頁 with rank stamp, roast, radar, ranks, and 2027 watchpoints."""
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
        color=(244, 63, 94),
        max_alpha=64,
    )

    guild_name = stats.guild_name or f"Server {stats.guild_id}"
    _draw_guild_chrome(
        canvas=canvas,
        pill_text=f"{stats.year} 群組破貓鑑定頁",
        icon_kind="id",
        icon_color=(125, 211, 252, 255),
        right_badge="05 / 05",
        footer_left=f"{guild_name.upper()} · GUILD PROFILE",
        year=stats.year,
    )
    _draw_guild_card_5_header(
        canvas=canvas, stats=stats, copy=copy, guild_icon=guild_icon, bot_avatar=bot_avatar
    )
    _draw_guild_card_5_roast_and_radar(canvas=canvas, copy=copy)

    rank_val = (
        f"#{stats.bot_guild_rank} / {stats.bot_total_ranked_guilds:,}"
        if stats.bot_guild_rank is not None and stats.bot_total_ranked_guilds > 0
        else f"{stats.bot_feature_count:,} 次"
    )
    if stats.bot_feedback_total > 0:
        up_pct = (stats.bot_feedback_up / stats.bot_feedback_total) * 100.0
        third_tile = (f"{up_pct:.1f}%", "嘴臭好評率")
    else:
        third_tile = (f"{stats.active_human_members:,} 位", "今年活躍成員")

    tiles = (
        (rank_val, "全站破貓互動榜"),
        (f"{stats.bot_reply_count:,} 次", "破貓全年出手"),
        third_tile,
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
            fill=(203, 213, 225, 175),
        )

    _draw_gradient_panel(
        canvas=canvas,
        box_logical=(30, 622, 510, 740),
        top_color=(34, 24, 64),
        bottom_color=(16, 22, 42),
        outline=(167, 139, 250, 118),
        radius_logical=16.0,
        alpha=234,
    )
    draw = ImageDraw.Draw(im=canvas)
    _draw_guild_icon(
        draw=draw, cx=_s(52), cy=_s(642), size=_s(11), kind="pin", color=(251, 113, 133, 255)
    )
    draw.text(
        xy=(_s(64), _s(633)),
        text=f"破貓幫你們記著的 {stats.year + 1} 觀察重點",
        font=_font(pt=11.0, bold=True),
        fill=(253, 230, 138, 255),
    )
    _draw_text_right(
        draw=draw,
        text="MEMORY-DRIVEN",
        right_x=_s(494),
        y=_s(635),
        font=_mono(pt=8.8),
        fill=(196, 181, 253, 190),
    )

    watchpoints = [item.strip() for item in copy.next_year_watchpoints if item.strip()][:3]
    if not watchpoints:
        watchpoints = [
            f"延續 {stats.year} 年的群組火力，看看明年誰會搶下話癆王寶座",
            "記得繼續 @ 破貓主持公審與開荒，明年一樣照嘴不誤",
        ]
    wp_font = _font(pt=10.8)
    num_font = _mono(pt=10.2)
    step_y = 25.5 if len(watchpoints) >= 3 else 32.0
    for idx, point in enumerate(watchpoints):
        wy = 659.0 + idx * step_y
        draw.text(
            xy=(_s(46), _s(wy + 1)),
            text=f"{idx + 1:02d}",
            font=num_font,
            fill=(196, 181, 253, 235),
        )
        draw.text(
            xy=(_s(70), _s(wy)),
            text=_fit_text(draw=draw, text=point, font=wp_font, max_width=_s(424)),
            font=wp_font,
            fill=(241, 245, 249, 232),
        )

    return _finalize_png(canvas=canvas)


def _draw_guild_share_hero_and_kpis(  # noqa: PLR0913 -- hero strip needs stats, copy, art, and emblems
    canvas: Image.Image,
    stats: GuildRecapStats,
    copy: GuildRecapCopy,
    cover_art: bytes | None,
    guild_icon: bytes | None,
    bot_avatar: bytes | None,
) -> None:
    """Draws the top guild hero banner and 4 KPI tiles on `share_card.png`."""
    guild_name = stats.guild_name or f"Server {stats.guild_id}"
    hx0, hy0, hx1, hy1 = _s(28), _s(64), _s(512), _s(170)
    hw, hh = hx1 - hx0, hy1 - hy0
    hero = _linear_gradient(
        size=(hw, hh),
        stops=((0.0, (72, 24, 38)), (0.55, (48, 28, 34)), (1.0, (56, 38, 20))),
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
                    centering=(0.5, 0.44),
                )
                hero.paste(fitted, (0, 0))
                hero_art_ok = True
        except Exception:
            # Broad on purpose: corrupt artwork degrades cleanly to gradient hero banner.
            hero_art_ok = False
    if hero_art_ok:
        hero.alpha_composite(
            im=_alpha_vertical_scrim(
                size=(hw, hh), color=(14, 10, 20), alpha_stops=((0.0, 168), (1.0, 215))
            )
        )

    hmask = Image.new(mode="L", size=(hw, hh), color=0)
    ImageDraw.Draw(im=hmask).rounded_rectangle(xy=(0, 0, hw - 1, hh - 1), radius=_s(18), fill=255)
    rounded_hero = Image.new(mode="RGBA", size=(hw, hh), color=(0, 0, 0, 0))
    rounded_hero.paste(hero, (0, 0), hmask)
    ImageDraw.Draw(im=rounded_hero).rounded_rectangle(
        xy=(0, 0, hw - 1, hh - 1),
        radius=_s(18),
        outline=(251, 146, 60, 128),
        width=max(1, _s(1.25)),
    )
    canvas.alpha_composite(im=rounded_hero, dest=(hx0, hy0))

    canvas.alpha_composite(
        im=_make_rounded_guild_icon(
            icon_bytes=guild_icon,
            size=_s(64),
            fallback_initial=guild_name,
            ring_color=(251, 113, 133, 255),
            ring_width=_s(2.4),
        ),
        dest=(_s(44), _s(84)),
    )
    canvas.alpha_composite(
        im=_make_circular_avatar(
            avatar_bytes=bot_avatar,
            diameter=_s(25),
            fallback_initial="貓",
            fallback_bg=(245, 158, 11),
            ring_color=(14, 10, 22, 255),
            ring_width=_s(2.0),
        ),
        dest=(_s(86), _s(124)),
    )

    draw = ImageDraw.Draw(im=canvas)
    draw.text(
        xy=(_s(124), _s(77)),
        text=_fit_text(
            draw=draw, text=guild_name, font=_font(pt=11.0, bold=True), max_width=_s(284)
        ),
        font=_font(pt=11.0, bold=True),
        fill=(254, 215, 170, 235),
    )
    st_pt = 26.0
    while st_pt > 17.0 and _text_width(
        draw=draw, text=copy.annual_title, font=_font(pt=st_pt, bold=True)
    ) > _s(284):
        st_pt -= 1.5
    st_font = _font(pt=st_pt, bold=True)
    draw.text(
        xy=(_s(124), _s(96)),
        text=_fit_text(draw=draw, text=copy.annual_title, font=st_font, max_width=_s(284)),
        font=st_font,
        fill=(255, 255, 255, 255),
    )
    sub_meta = (
        f"{_format_guild_date_range(stats=stats)} · "
        f"{stats.active_human_members:,} 位活躍成員 · {stats.active_days} 個活躍日"
    )
    draw.text(
        xy=(_s(124), _s(136)),
        text=_fit_text(draw=draw, text=sub_meta, font=_font(pt=9.6), max_width=_s(286)),
        font=_font(pt=9.6),
        fill=(226, 232, 240, 210),
    )

    _draw_glass_panel(
        canvas=canvas,
        box_logical=(420, 82, 496, 152),
        fill=(15, 10, 30, 215),
        outline=(251, 191, 36, 175),
        radius_logical=14.0,
        outline_width=1.25,
    )
    draw = ImageDraw.Draw(im=canvas)
    _draw_text_centered_box(
        draw=draw,
        text="RANK",
        box=(_s(420), _s(88), _s(496), _s(106)),
        font=_mono(pt=9.0),
        fill=(226, 232, 240, 175),
    )
    _draw_text_centered_box(
        draw=draw,
        text=copy.rank_grade,
        box=(_s(420), _s(106), _s(496), _s(148)),
        font=_mono(pt=24.0),
        fill=(251, 191, 36, 255),
    )

    rank_val = (
        f"#{stats.bot_guild_rank} / {stats.bot_total_ranked_guilds}"
        if stats.bot_guild_rank is not None and stats.bot_total_ranked_guilds > 0
        else f"{stats.bot_feature_count:,} 次"
    )
    kpis = (
        (f"{stats.total_human_msgs:,}", "群友總發言", (56, 189, 248, 255)),
        (f"{stats.longest_streak} 天", "最長連聊不斷", (190, 242, 100, 255)),
        (f"{stats.peak_hour:02d}:00", "開噴巔峰時段", (251, 191, 36, 255)),
        (rank_val, "全站破貓互動", (251, 113, 133, 255)),
    )
    for idx, (val, lbl, col) in enumerate(kpis):
        kx0 = 28.0 + idx * 123.5
        _draw_glass_panel(
            canvas=canvas,
            box_logical=(kx0, 184, kx0 + 113.5, 250),
            fill=(15, 20, 34, 190),
            outline=(255, 255, 255, 38),
            radius_logical=14.0,
        )
        draw = ImageDraw.Draw(im=canvas)
        vfont = _font(pt=16.5, bold=True)
        _draw_text_centered_box(
            draw=draw,
            text=_fit_text(draw=draw, text=val, font=vfont, max_width=_s(101)),
            box=(_s(kx0), _s(192), _s(kx0 + 113.5), _s(222)),
            font=vfont,
            fill=col,
        )
        _draw_text_centered_box(
            draw=draw,
            text=lbl,
            box=(_s(kx0), _s(223), _s(kx0 + 113.5), _s(243)),
            font=_font(pt=9.6),
            fill=(203, 213, 225, 185),
        )


def _draw_guild_share_middle(
    canvas: Image.Image, stats: GuildRecapStats, talker_avatars: Mapping[int, bytes]
) -> None:
    """Draws the 2-column talker champion and hot-word/link king strip on `share_card.png`."""
    _draw_glass_panel(
        canvas=canvas,
        box_logical=(28, 264, 264, 394),
        fill=(18, 16, 32, 192),
        outline=(255, 255, 255, 36),
        radius_logical=15.0,
    )
    _draw_glass_panel(
        canvas=canvas,
        box_logical=(276, 264, 512, 394),
        fill=(18, 16, 32, 192),
        outline=(255, 255, 255, 36),
        radius_logical=15.0,
    )

    draw = ImageDraw.Draw(im=canvas)
    _draw_guild_icon(
        draw=draw, cx=_s(48), cy=_s(284), size=_s(11), kind="crown", color=(251, 191, 36, 255)
    )
    draw.text(
        xy=(_s(60), _s(276)),
        text=f"{stats.year} 話癆榜冠軍",
        font=_font(pt=10.6, bold=True),
        fill=(253, 230, 138, 255),
    )

    if stats.top_talkers:
        champ = stats.top_talkers[0]
        avatar = _make_circular_avatar(
            avatar_bytes=talker_avatars.get(champ.user_id),
            diameter=_s(46),
            fallback_initial=champ.display_name,
            fallback_bg=(245, 158, 11),
            ring_color=(251, 191, 36, 255),
            ring_width=_s(2.0),
        )
        canvas.alpha_composite(im=avatar, dest=(_s(42), _s(302)))
        draw = ImageDraw.Draw(im=canvas)
        nfont = _font(pt=14.0, bold=True)
        draw.text(
            xy=(_s(98), _s(304)),
            text=_fit_text(draw=draw, text=champ.display_name, font=nfont, max_width=_s(154)),
            font=nfont,
            fill=(255, 255, 255, 255),
        )
        draw.text(
            xy=(_s(98), _s(326)),
            text=_fit_text(
                draw=draw,
                text=f"{champ.message_count:,} 則 ({champ.share_pct:.1f}%)",
                font=_font(pt=11.2, bold=True),
                max_width=_s(154),
            ),
            font=_font(pt=11.2, bold=True),
            fill=(251, 191, 36, 255),
        )
        draw.line(
            xy=[(_s(42), _s(360)), (_s(250), _s(360))],
            fill=(255, 255, 255, 24),
            width=max(1, _s(1)),
        )
        if len(stats.top_talkers) >= 2:
            t2 = stats.top_talkers[1]
            draw.text(
                xy=(_s(42), _s(368)),
                text=_fit_text(
                    draw=draw,
                    text=f"#2 {t2.display_name} {_format_compact_count(count=t2.message_count)}",
                    font=_font(pt=9.6),
                    max_width=_s(102),
                ),
                font=_font(pt=9.6),
                fill=(203, 213, 225, 210),
            )
        if len(stats.top_talkers) >= 3:
            t3 = stats.top_talkers[2]
            _draw_text_right(
                draw=draw,
                text=_fit_text(
                    draw=draw,
                    text=f"#3 {t3.display_name} {_format_compact_count(count=t3.message_count)}",
                    font=_font(pt=9.6),
                    max_width=_s(102),
                ),
                right_x=_s(250),
                y=_s(368),
                font=_font(pt=9.6),
                fill=(203, 213, 225, 210),
            )
    else:
        _draw_text_centered_box(
            draw=draw,
            text="尚無話癆榜紀錄",
            box=(_s(42), _s(302), _s(250), _s(376)),
            font=_font(pt=11.0),
            fill=(148, 163, 184, 180),
        )

    draw = ImageDraw.Draw(im=canvas)
    _draw_guild_icon(
        draw=draw, cx=_s(296), cy=_s(284), size=_s(11), kind="flame", color=(251, 113, 133, 255)
    )
    draw.text(
        xy=(_s(308), _s(276)),
        text="熱詞與連結王",
        font=_font(pt=10.6, bold=True),
        fill=(253, 164, 175, 255),
    )

    top_phrase = (
        f"「{stats.catchphrases[0].phrase}」 {stats.catchphrases[0].count:,} 則"
        if stats.catchphrases
        else "多元簡潔派"
    )
    top_named_link = _top_named_guild_link_platform(stats=stats)
    if top_named_link is not None:
        dom_label, _, dom_cnt = top_named_link
        top_link = f"{dom_label.split(' ', maxsplit=1)[0]} · {dom_cnt:,} 則"
    else:
        top_link = "今年少貼連結"
    bot_calls = stats.bot_feature_count if stats.bot_feature_count > 0 else stats.bot_reply_count

    rows = (
        ("年度 #1 熱詞", top_phrase, (251, 113, 133, 255)),
        ("連結 #1 平台", top_link, (251, 191, 36, 255)),
        ("召喚破貓開噴", f"{bot_calls:,} 次", (56, 189, 248, 255)),
    )
    for idx, (lbl, val, col) in enumerate(rows):
        ry = 304.0 + idx * 28.0
        draw.text(xy=(_s(290), _s(ry)), text=lbl, font=_font(pt=10.4), fill=(203, 213, 225, 195))
        _draw_text_right(
            draw=draw,
            text=_fit_text(draw=draw, text=val, font=_font(pt=11.0, bold=True), max_width=_s(132)),
            right_x=_s(498),
            y=_s(ry),
            font=_font(pt=11.0, bold=True),
            fill=col,
        )


def _draw_guild_share_bottom(
    canvas: Image.Image, stats: GuildRecapStats, copy: GuildRecapCopy
) -> None:
    """Draws Top 2 awards, 4-axis radar summary strip, roast box, and footer on `share_card.png`."""
    draw = ImageDraw.Draw(im=canvas)
    _draw_guild_icon(
        draw=draw, cx=_s(38), cy=_s(414), size=_s(11), kind="trophy", color=(251, 191, 36, 255)
    )
    draw.text(
        xy=(_s(50), _s(406)),
        text="TOP 2 群組年度名場面",
        font=_font(pt=10.8, bold=True),
        fill=(110, 231, 183, 255),
    )

    fallback_awards = [
        RecapAward(
            badge="年度焦點獎",
            headline=f"{stats.year} 群組亮點",
            kicker="今年全群一起寫下的傳奇",
            theme="gold",
        ),
        RecapAward(
            badge="社群迷因獎",
            headline="全場最洗腦熱詞",
            kicker="整年洗版不斷的共同回憶",
            theme="emerald",
        ),
    ]
    top_two = list(copy.awards[:2])
    while len(top_two) < 2:
        top_two.append(fallback_awards[len(top_two)])

    for idx, award in enumerate(top_two):
        ax0 = 28.0 + idx * 248.0
        ay0 = 428.0
        top_c, bot_c, accent_c, border_c = _AWARD_PALETTE[award.theme]
        _draw_gradient_panel(
            canvas=canvas,
            box_logical=(ax0, ay0, ax0 + 236.0, ay0 + 114.0),
            top_color=top_c,
            bottom_color=bot_c,
            outline=border_c,
            radius_logical=15.0,
            alpha=234,
        )
        draw = ImageDraw.Draw(im=canvas)
        badge_font = _font(pt=9.6, bold=True)
        badge_txt = _fit_text(draw=draw, text=award.badge, font=badge_font, max_width=_s(150))
        bw_log = _text_width(draw=draw, text=badge_txt, font=badge_font) / _SCALE + 16
        _draw_glass_panel(
            canvas=canvas,
            box_logical=(ax0 + 12, ay0 + 12, ax0 + 12 + bw_log, ay0 + 32),
            fill=(*accent_c, 48),
            outline=(*accent_c, 92),
            radius_logical=10.0,
            outline_width=0.9,
        )
        draw = ImageDraw.Draw(im=canvas)
        _draw_text_centered_box(
            draw=draw,
            text=badge_txt,
            box=(_s(ax0 + 12), _s(ay0 + 12), _s(ax0 + 12 + bw_log), _s(ay0 + 32)),
            font=badge_font,
            fill=(*accent_c, 255),
        )
        _draw_vector_icon(
            draw=draw,
            cx=_s(ax0 + 214),
            cy=_s(ay0 + 22),
            size=_s(14),
            kind=award.theme,
            color=(*accent_c, 235),
        )
        draw.text(
            xy=(_s(ax0 + 12), _s(ay0 + 44)),
            text=_fit_text(
                draw=draw, text=award.headline, font=_font(pt=16.5, bold=True), max_width=_s(212)
            ),
            font=_font(pt=16.5, bold=True),
            fill=(255, 255, 255, 255),
        )
        draw.text(
            xy=(_s(ax0 + 12), _s(ay0 + 78)),
            text=_fit_text(draw=draw, text=award.kicker, font=_font(pt=10.0), max_width=_s(212)),
            font=_font(pt=10.0),
            fill=(226, 232, 240, 215),
        )

    _draw_glass_panel(
        canvas=canvas,
        box_logical=(28, 556, 512, 634),
        fill=(15, 20, 34, 188),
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
        rx0 = 40.0 + idx * 118.0
        _draw_text_centered_box(
            draw=draw,
            text=str(score),
            box=(_s(rx0), _s(564), _s(rx0 + 106.0), _s(592)),
            font=_mono(pt=20.0),
            fill=(*col, 255),
        )
        _draw_text_centered_box(
            draw=draw,
            text=_fit_text(
                draw=draw, text=label, font=_font(pt=10.2, bold=True), max_width=_s(104)
            ),
            box=(_s(rx0), _s(593), _s(rx0 + 106.0), _s(612)),
            font=_font(pt=10.2, bold=True),
            fill=(226, 232, 240, 230),
        )
        draw.rounded_rectangle(
            xy=(_s(rx0), _s(618), _s(rx0 + 106.0), _s(623.5)),
            radius=_s(2.8),
            fill=(255, 255, 255, 26),
        )
        fill_w = max(8.0, (max(10, min(100, score)) / 100.0) * 106.0)
        draw.rounded_rectangle(
            xy=(_s(rx0), _s(618), _s(rx0 + fill_w), _s(623.5)), radius=_s(2.8), fill=(*col, 255)
        )

    _draw_glass_panel(
        canvas=canvas,
        box_logical=(28, 648, 512, 740),
        fill=(18, 15, 38, 224),
        outline=(167, 139, 250, 118),
        radius_logical=15.0,
        outline_width=1.2,
    )
    draw = ImageDraw.Draw(im=canvas)
    _draw_guild_icon(
        draw=draw, cx=_s(48), cy=_s(666), size=_s(10), kind="paw", color=(196, 181, 253, 255)
    )
    draw.text(
        xy=(_s(59), _s(659)),
        text="破貓一句話蓋章",
        font=_font(pt=9.8, bold=True),
        fill=(196, 181, 253, 255),
    )
    roast_font = _font(pt=13.5, bold=True)
    roast_quote = f"「{copy.one_liner_roast.strip().strip('「」')}」"
    for idx, line in enumerate(
        _wrap_cjk(draw=draw, text=roast_quote, font=roast_font, max_width=_s(452), max_lines=2)
    ):
        draw.text(
            xy=(_s(44), _s(682 + idx * 23)),
            text=line,
            font=roast_font,
            fill=(255, 255, 255, 255) if idx == 0 else (253, 230, 138, 255),
        )


def render_guild_share_card(  # noqa: PLR0913 -- explicit inputs for 5-in-1 guild share poster
    stats: GuildRecapStats,
    copy: GuildRecapCopy,
    cover_art: bytes | None = None,
    guild_icon: bytes | None = None,
    bot_avatar: bytes | None = None,
    talker_avatars: Mapping[int, bytes] | None = None,
) -> bytes:
    """Renders a consolidated 5-in-1 `1080x1620` guild share card (`share_card.png`)."""
    canvas = _linear_gradient(
        size=_CANVAS_SIZE,
        stops=((0.0, (22, 10, 24)), (0.5, (15, 13, 30)), (1.0, (9, 9, 20))),
        direction="diagonal",
    )
    _paste_radial_glow(
        canvas=canvas,
        center_logical=(450, 110),
        radius_logical=240,
        color=(245, 158, 11),
        max_alpha=64,
    )
    _paste_radial_glow(
        canvas=canvas,
        center_logical=(80, 660),
        radius_logical=240,
        color=(139, 92, 246),
        max_alpha=72,
    )
    _draw_guild_chrome(
        canvas=canvas,
        pill_text=f"破貓 \u00d7 {stats.year} 群組年度一圖分享卡",
        icon_kind="house",
        icon_color=(251, 146, 60, 255),
        right_badge="5-IN-1",
        footer_left=f"{stats.year} SERVER WRAPPED · 5-IN-1 SHARE CARD",
        year=stats.year,
    )
    _draw_guild_share_hero_and_kpis(
        canvas=canvas,
        stats=stats,
        copy=copy,
        cover_art=cover_art,
        guild_icon=guild_icon,
        bot_avatar=bot_avatar,
    )
    _draw_guild_share_middle(canvas=canvas, stats=stats, talker_avatars=talker_avatars or {})
    _draw_guild_share_bottom(canvas=canvas, stats=stats, copy=copy)
    return _finalize_png(canvas=canvas)


def render_guild_recap_cards(  # noqa: PLR0913 -- all card inputs are explicit per-render arguments
    stats: GuildRecapStats,
    copy: GuildRecapCopy,
    cover_art: bytes | None = None,
    highlights_art: bytes | None = None,
    guild_icon: bytes | None = None,
    bot_avatar: bytes | None = None,
    talker_avatars: Mapping[int, bytes] | None = None,
) -> list[bytes]:
    """Renders all 5 vertical `1080x1620` guild recap story PNGs in page order."""
    avatars = talker_avatars or {}
    return [
        _render_guild_card_1(
            stats=stats,
            copy=copy,
            cover_art=cover_art,
            guild_icon=guild_icon,
            bot_avatar=bot_avatar,
        ),
        _render_guild_card_2(stats=stats),
        _render_guild_card_3(stats=stats, talker_avatars=avatars),
        _render_guild_card_4(
            stats=stats,
            copy=copy,
            highlights_art=highlights_art,
            guild_icon=guild_icon,
            bot_avatar=bot_avatar,
        ),
        _render_guild_card_5(stats=stats, copy=copy, guild_icon=guild_icon, bot_avatar=bot_avatar),
    ]


def render_guild_recap_bundle(  # noqa: PLR0913 -- explicit inputs for 5 story cards + share card
    stats: GuildRecapStats,
    copy: GuildRecapCopy,
    cover_art: bytes | None = None,
    highlights_art: bytes | None = None,
    guild_icon: bytes | None = None,
    bot_avatar: bytes | None = None,
    talker_avatars: Mapping[int, bytes] | None = None,
) -> tuple[list[bytes], bytes]:
    """Renders the 5 guild story cards plus the consolidated 5-in-1 `share_card.png`."""
    avatars = talker_avatars or {}
    cards = render_guild_recap_cards(
        stats=stats,
        copy=copy,
        cover_art=cover_art,
        highlights_art=highlights_art,
        guild_icon=guild_icon,
        bot_avatar=bot_avatar,
        talker_avatars=avatars,
    )
    share_card = render_guild_share_card(
        stats=stats,
        copy=copy,
        cover_art=cover_art,
        guild_icon=guild_icon,
        bot_avatar=bot_avatar,
        talker_avatars=avatars,
    )
    return cards, share_card
