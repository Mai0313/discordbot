"""Pillow podium and ranking board renderers for public economy leaderboards."""

from time import monotonic
from typing import Final, Literal
import hashlib
from functools import cache
from collections.abc import Mapping, Sequence

from PIL import Image, ImageDraw
from pydantic import Field, BaseModel, ConfigDict

from discordbot.typings.economy import LEADERBOARD_SIZE, LeaderboardEntry, LossLeaderboardEntry
from discordbot.utils.number_text import compact_amount
from discordbot.cogs.economy.pil_text import (
    RGB,
    RGBA,
    SUPERSAMPLE,
    Font,
    fit_text,
    load_font,
    finalize_png,
    round_corners,
    load_mono_font,
    draw_text_right,
    linear_gradient,
    draw_text_center,
    make_circular_avatar,
    draw_text_centered_box,
)
from discordbot.services.economy.presentation import CURRENCY_NAME

BALANCE_LEADERBOARD_BOARD_FILENAME: Final[str] = "economy_leaderboard.png"
LOSS_LEADERBOARD_BOARD_FILENAME: Final[str] = "economy_loss_leaderboard.png"

_LOGICAL_WIDTH: Final[int] = 640
_PAD_X: Final[int] = 24
_PAD_TOP: Final[int] = 20
_PAD_BOTTOM: Final[int] = 18
_HEADER_HEIGHT: Final[int] = 52
_PODIUM_HEIGHT: Final[int] = 206
_DIVIDER_GAP: Final[int] = 14
_ROW_HEIGHT: Final[int] = 36
_ROW_GAP: Final[int] = 6
_CORNER_RADIUS: Final[int] = 18
_BOARD_IMAGE_CACHE_TTL_SECONDS: Final[float] = 5.0

_MONOGRAM_PALETTE: Final[tuple[RGB, ...]] = (
    (88, 101, 242),
    (16, 185, 129),
    (245, 158, 11),
    (236, 72, 153),
    (14, 165, 233),
    (168, 85, 247),
)

_S = SUPERSAMPLE


class _BoardFonts(BaseModel):
    """Scaled font set used by economy podium leaderboard renders."""

    model_config = ConfigDict(arbitrary_types_allowed=True, frozen=True)

    title: Font = Field(..., description="Board title font.")
    subtitle: Font = Field(..., description="Board subtitle font.")
    badge: Font = Field(..., description="Header tag badge font.")
    podium_name: Font = Field(..., description="Top-3 player name font.")
    podium_rank: Font = Field(..., description="Top-3 pedestal rank font.")
    podium_amount: Font = Field(..., description="Top-3 pedestal amount font.")
    row_rank: Font = Field(..., description="Lower-rank position font.")
    row_name: Font = Field(..., description="Lower-rank player name font.")
    row_amount: Font = Field(..., description="Lower-rank amount font.")


class _BoardTheme(BaseModel):
    """Color theme for one leaderboard variant."""

    model_config = ConfigDict(frozen=True)

    bg_stops: tuple[tuple[float, RGB], ...] = Field(
        ..., description="Card background gradient stops."
    )
    border_rgba: RGBA = Field(..., description="Outer card border color.")
    accent: RGB = Field(..., description="Primary highlight RGB color.")
    badge_bg: RGBA = Field(..., description="Header pill background RGBA.")
    badge_text: RGB = Field(..., description="Header pill text RGB.")
    pedestal_stops: tuple[
        tuple[tuple[float, RGB], ...], tuple[tuple[float, RGB], ...], tuple[tuple[float, RGB], ...]
    ] = Field(..., description="Pedestal gradients for ranks 1, 2, and 3.")
    pedestal_text: tuple[RGB, RGB, RGB] = Field(
        ..., description="Pedestal label colors for ranks 1, 2, and 3."
    )
    ring_colors: tuple[RGBA, RGBA, RGBA] = Field(
        ..., description="Avatar border ring colors for ranks 1, 2, and 3."
    )
    row_bg: RGBA = Field(..., description="Lower-rank row surface RGBA.")
    row_alt_bg: RGBA = Field(..., description="Alternating lower-rank row surface RGBA.")
    row_amount_color: RGB = Field(..., description="Amount color in lower-rank rows.")


_WEALTH_THEME: Final[_BoardTheme] = _BoardTheme(
    bg_stops=((0.0, (17, 24, 39)), (0.55, (15, 23, 42)), (1.0, (11, 17, 32))),
    border_rgba=(250, 204, 21, 70),
    accent=(250, 204, 21),
    badge_bg=(250, 204, 21, 34),
    badge_text=(253, 224, 71),
    pedestal_stops=(
        ((0.0, (250, 204, 21)), (0.55, (234, 179, 8)), (1.0, (180, 83, 9))),
        ((0.0, (226, 232, 240)), (0.55, (148, 163, 184)), (1.0, (71, 85, 105))),
        ((0.0, (217, 119, 6)), (0.55, (180, 83, 9)), (1.0, (120, 53, 15))),
    ),
    pedestal_text=((28, 25, 23), (15, 23, 42), (254, 243, 199)),
    ring_colors=((254, 240, 138, 255), (226, 232, 240, 255), (251, 191, 36, 255)),
    row_bg=(30, 41, 59, 175),
    row_alt_bg=(23, 32, 48, 165),
    row_amount_color=(248, 250, 252),
)

_LOSS_THEME: Final[_BoardTheme] = _BoardTheme(
    bg_stops=((0.0, (36, 15, 20)), (0.55, (26, 12, 17)), (1.0, (18, 10, 14))),
    border_rgba=(248, 113, 113, 75),
    accent=(248, 113, 113),
    badge_bg=(239, 68, 68, 42),
    badge_text=(252, 165, 165),
    pedestal_stops=(
        ((0.0, (248, 113, 113)), (0.55, (220, 38, 38)), (1.0, (153, 27, 27))),
        ((0.0, (251, 146, 60)), (0.55, (234, 88, 12)), (1.0, (154, 52, 18))),
        ((0.0, (245, 158, 11)), (0.55, (180, 83, 9)), (1.0, (120, 53, 15))),
    ),
    pedestal_text=((255, 255, 255), (255, 247, 237), (254, 243, 199)),
    ring_colors=((254, 202, 202, 255), (254, 215, 170, 255), (253, 230, 138, 255)),
    row_bg=(48, 22, 28, 175),
    row_alt_bg=(38, 17, 22, 165),
    row_amount_color=(254, 202, 202),
)


class _RankingRow(BaseModel):
    """One row in a rendered ranking board."""

    model_config = ConfigDict(frozen=True)

    position: int = Field(..., description="One-based ranking position.")
    name: str = Field(..., description="Player display name.")
    amount: int = Field(..., description="Amount shown in the row.")
    avatar_url: str = Field(default="", description="Optional avatar URL for lookup.")
    avatar_digest: str = Field(
        default="", description="Short content digest of attached avatar bytes for cache keys."
    )


class _RankingBoardSpec(BaseModel):
    """Immutable cache key and layout specification for one ranking board."""

    model_config = ConfigDict(frozen=True)

    variant: Literal["wealth", "loss"] = Field(..., description="Visual theme variant.")
    title: str = Field(..., description="Board title text.")
    subtitle: str = Field(..., description="Subtitle line under the title.")
    badge: str = Field(..., description="Top-right status badge text.")
    amount_prefix: str = Field(..., description="Optional prefix before each formatted amount.")
    rows: tuple[_RankingRow, ...] = Field(..., description="Ranked rows to render, best first.")


_board_image_cache: dict[_RankingBoardSpec, tuple[float, bytes]] = {}


def _avatar_digest(avatar_bytes: bytes | None) -> str:
    """Returns a short content hash for cache differentiation, or empty string when absent."""
    if not avatar_bytes:
        return ""
    return hashlib.blake2b(avatar_bytes, digest_size=8).hexdigest()


def build_balance_leaderboard_board_image(
    rows: Sequence[LeaderboardEntry], avatars: Mapping[str, bytes] | None = None
) -> bytes:
    """Returns the public balance leaderboard rendered as a 2x supersampled podium PNG.

    Args:
        rows (Sequence[LeaderboardEntry]): Ranked balance entries, best first.
        avatars (Mapping[str, bytes] | None): Optional map of avatar URL to raw image bytes.
    """
    avatar_map = avatars or {}
    return _build_ranking_board_image(
        spec=_RankingBoardSpec(
            variant="wealth",
            title=f"{CURRENCY_NAME} 排行榜",
            subtitle=f"TOP {LEADERBOARD_SIZE} PUBLIC BALANCES",
            badge="WEALTH",
            amount_prefix="",
            rows=tuple(
                _RankingRow(
                    position=index + 1,
                    name=row.name,
                    amount=row.balance,
                    avatar_url=row.avatar_url,
                    avatar_digest=_avatar_digest(
                        avatar_bytes=avatar_map.get(row.avatar_url) if index < 3 else None
                    ),
                )
                for index, row in enumerate(iterable=rows)
            ),
        ),
        avatars=avatar_map,
    )


def build_loss_leaderboard_board_image(
    rows: Sequence[LossLeaderboardEntry], avatars: Mapping[str, bytes] | None = None
) -> bytes:
    """Returns the public daily loss leaderboard rendered as a 2x supersampled podium PNG.

    Args:
        rows (Sequence[LossLeaderboardEntry]): Ranked daily loss entries, highest loss first.
        avatars (Mapping[str, bytes] | None): Optional map of avatar URL to raw image bytes.
    """
    avatar_map = avatars or {}
    return _build_ranking_board_image(
        spec=_RankingBoardSpec(
            variant="loss",
            title="今日輸錢榜",
            subtitle="DAILY CASINO LOSS · TAIPEI 00:00 RESET",
            badge="DAILY LOSS",
            amount_prefix="-",
            rows=tuple(
                _RankingRow(
                    position=index + 1,
                    name=row.name,
                    amount=row.loss_amount,
                    avatar_url=row.avatar_url,
                    avatar_digest=_avatar_digest(
                        avatar_bytes=avatar_map.get(row.avatar_url) if index < 3 else None
                    ),
                )
                for index, row in enumerate(iterable=rows)
            ),
        ),
        avatars=avatar_map,
    )


def _build_ranking_board_image(spec: _RankingBoardSpec, avatars: Mapping[str, bytes]) -> bytes:
    """Returns a cached rendered ranking board image."""
    now = monotonic()
    _drop_expired_boards(now=now)
    cached = _board_image_cache.get(spec)
    if cached is not None:
        _, image = cached
        return image
    image = _render_ranking_board_image(spec=spec, avatars=avatars)
    _board_image_cache[spec] = (now, image)
    return image


def _drop_expired_boards(now: float) -> None:
    """Evicts board images past the TTL.

    The key is the spec that was rendered, so an entry can never go stale in
    content: expiry is the size bound rather than a freshness rule, and nothing
    on the write side has to clear this.
    """
    expired = [
        spec
        for spec, (cached_at, _) in _board_image_cache.items()
        if now - cached_at > _BOARD_IMAGE_CACHE_TTL_SECONDS
    ]
    for spec in expired:
        del _board_image_cache[spec]


def _render_ranking_board_image(spec: _RankingBoardSpec, avatars: Mapping[str, bytes]) -> bytes:
    """Renders the podium Top 3 and clean `#4-#10` rows on a 2x supersampled canvas."""
    theme = _WEALTH_THEME if spec.variant == "wealth" else _LOSS_THEME
    top_rows = spec.rows[:3]
    rest_rows = spec.rows[3:]

    rest_height = (
        (_DIVIDER_GAP + len(rest_rows) * _ROW_HEIGHT + max(len(rest_rows) - 1, 0) * _ROW_GAP)
        if rest_rows
        else 0
    )
    podium_height = _PODIUM_HEIGHT if top_rows else 0
    logical_height = _PAD_TOP + _HEADER_HEIGHT + podium_height + rest_height + _PAD_BOTTOM
    width = _LOGICAL_WIDTH * _S
    height = logical_height * _S

    bg = linear_gradient(size=(width, height), stops=theme.bg_stops, direction="diagonal")
    canvas = round_corners(image=bg, radius=_CORNER_RADIUS * _S)
    draw = ImageDraw.Draw(im=canvas, mode="RGBA")
    fonts = _board_fonts()

    # Subtle outer frame border.
    draw.rounded_rectangle(
        xy=(_S, _S, width - _S - 1, height - _S - 1),
        radius=_CORNER_RADIUS * _S,
        outline=theme.border_rgba,
        width=_S,
    )

    _draw_header(draw=draw, fonts=fonts, spec=spec, theme=theme, width=width)

    cursor_y = (_PAD_TOP + _HEADER_HEIGHT) * _S
    if top_rows:
        _draw_podium(
            canvas=canvas,
            draw=draw,
            fonts=fonts,
            top_rows=top_rows,
            avatars=avatars,
            theme=theme,
            amount_prefix=spec.amount_prefix,
            top_y=cursor_y,
            width=width,
        )
        cursor_y += _PODIUM_HEIGHT * _S

    if rest_rows:
        divider_y = cursor_y + (_DIVIDER_GAP // 2) * _S
        draw.line(
            xy=(_PAD_X * _S, divider_y, width - _PAD_X * _S, divider_y),
            fill=(255, 255, 255, 28),
            width=_S,
        )
        row_y = cursor_y + _DIVIDER_GAP * _S
        for idx, row in enumerate(iterable=rest_rows):
            _draw_rest_row(
                draw=draw,
                fonts=fonts,
                row=row,
                theme=theme,
                amount_prefix=spec.amount_prefix,
                y=row_y + idx * (_ROW_HEIGHT + _ROW_GAP) * _S,
                width=width,
            )

    return finalize_png(canvas=canvas, target_size=(_LOGICAL_WIDTH, logical_height))


@cache
def _board_fonts() -> _BoardFonts:
    """Loads 2x supersampled fonts for leaderboard rendering."""
    return _BoardFonts(
        title=load_font(size=22 * _S, bold=True),
        subtitle=load_mono_font(size=10 * _S, bold=True),
        badge=load_mono_font(size=10 * _S, bold=True),
        podium_name=load_font(size=13 * _S, bold=True),
        podium_rank=load_mono_font(size=22 * _S, bold=True),
        podium_amount=load_mono_font(size=13 * _S, bold=True),
        row_rank=load_mono_font(size=12 * _S, bold=True),
        row_name=load_font(size=14 * _S, bold=False),
        row_amount=load_mono_font(size=14 * _S, bold=True),
    )


def _draw_header(
    draw: ImageDraw.ImageDraw,
    fonts: _BoardFonts,
    spec: _RankingBoardSpec,
    theme: _BoardTheme,
    width: int,
) -> None:
    """Draws the title, subtitle, and top-right variant badge."""
    left = _PAD_X * _S
    top = _PAD_TOP * _S
    draw.text(xy=(left, top), text=spec.title, font=fonts.title, fill=(248, 250, 252, 255))
    draw.text(
        xy=(left, top + 30 * _S),
        text=spec.subtitle,
        font=fonts.subtitle,
        fill=(148, 163, 184, 255),
    )

    badge_w = 104 * _S
    badge_h = 24 * _S
    badge_x0 = width - _PAD_X * _S - badge_w
    badge_y0 = top + 4 * _S
    draw.rounded_rectangle(
        xy=(badge_x0, badge_y0, badge_x0 + badge_w, badge_y0 + badge_h),
        radius=12 * _S,
        fill=theme.badge_bg,
        outline=(*theme.accent, 120),
        width=_S,
    )
    draw_text_centered_box(
        draw=draw,
        text=spec.badge,
        box=(badge_x0, badge_y0, badge_x0 + badge_w, badge_y0 + badge_h),
        font=fonts.badge,
        fill=(*theme.badge_text, 255),
    )


def _draw_crown(draw: ImageDraw.ImageDraw, center_x: int, bottom_y: int, color: RGB) -> None:
    """Draws a crisp geometric 3-peak crown above the #1 avatar without emoji glyphs."""
    half_w = 13 * _S
    h = 11 * _S
    base_y = bottom_y
    points = [
        (center_x - half_w, base_y),
        (center_x - half_w - 2 * _S, base_y - h + 2 * _S),
        (center_x - half_w // 2, base_y - h // 2),
        (center_x, base_y - h - 2 * _S),
        (center_x + half_w // 2, base_y - h // 2),
        (center_x + half_w + 2 * _S, base_y - h + 2 * _S),
        (center_x + half_w, base_y),
    ]
    draw.polygon(xy=points, fill=(*color, 255))
    draw.rounded_rectangle(
        xy=(center_x - half_w, base_y - 2 * _S, center_x + half_w, base_y + 2 * _S),
        radius=_S,
        fill=(*color, 255),
    )


def _draw_podium(  # noqa: PLR0913 -- Pillow layout helper carries canvas, theme, and geometry inputs
    canvas: Image.Image,
    draw: ImageDraw.ImageDraw,
    fonts: _BoardFonts,
    top_rows: Sequence[_RankingRow],
    avatars: Mapping[str, bytes],
    theme: _BoardTheme,
    amount_prefix: str,
    top_y: int,
    width: int,
) -> None:
    """Draws the Top-3 Olympic podium with circular avatars and gradient pedestals."""
    podium_bottom = top_y + (_PODIUM_HEIGHT - 8) * _S
    inner_w = width - 2 * _PAD_X * _S
    gap = 12 * _S
    slot_w = (inner_w - 2 * gap) // 3

    # Order slots visually: [#2, #1, #3] for 3 rows, [#1, #2] centered for 2, [#1] centered for 1.
    if len(top_rows) >= 3:
        slots = [
            (top_rows[1], _PAD_X * _S, 68 * _S, 44 * _S),
            (top_rows[0], _PAD_X * _S + slot_w + gap, 94 * _S, 54 * _S),
            (top_rows[2], _PAD_X * _S + 2 * (slot_w + gap), 54 * _S, 42 * _S),
        ]
    elif len(top_rows) == 2:
        total_w = 2 * slot_w + gap
        start_x = (width - total_w) // 2
        slots = [
            (top_rows[0], start_x, 94 * _S, 54 * _S),
            (top_rows[1], start_x + slot_w + gap, 68 * _S, 44 * _S),
        ]
    else:
        start_x = (width - slot_w) // 2
        slots = [(top_rows[0], start_x, 94 * _S, 54 * _S)]

    for row, slot_x, pedestal_h, avatar_d in slots:
        rank_idx = min(max(row.position - 1, 0), 2)
        center_x = slot_x + slot_w // 2
        pedestal_top = podium_bottom - pedestal_h

        # Gradient pedestal block with rounded corners.
        pedestal_img = linear_gradient(
            size=(slot_w, pedestal_h), stops=theme.pedestal_stops[rank_idx], direction="vertical"
        )
        pedestal_rounded = round_corners(image=pedestal_img, radius=12 * _S)
        canvas.alpha_composite(im=pedestal_rounded, dest=(slot_x, pedestal_top))

        # Top highlight sheen along pedestal top edge.
        draw.line(
            xy=(slot_x + 12 * _S, pedestal_top + _S, slot_x + slot_w - 12 * _S, pedestal_top + _S),
            fill=(255, 255, 255, 110),
            width=_S,
        )

        # Rank label & compact amount inside pedestal.
        ped_text_color = (*theme.pedestal_text[rank_idx], 255)
        rank_y = pedestal_top + (
            12 * _S if rank_idx == 0 else (8 * _S if rank_idx == 1 else 4 * _S)
        )
        draw_text_center(
            draw=draw,
            text=f"#{row.position}",
            center=(center_x, rank_y),
            font=fonts.podium_rank,
            fill=ped_text_color,
        )
        amount_text = f"{amount_prefix}{compact_amount(amount=row.amount)}"
        amount_y = podium_bottom - 24 * _S
        draw_text_center(
            draw=draw,
            text=amount_text,
            center=(center_x, amount_y),
            font=fonts.podium_amount,
            fill=ped_text_color,
        )

        # Display name cleanly seated above the pedestal.
        display_name = fit_text(
            draw=draw,
            text=row.name or "未知玩家",
            font=fonts.podium_name,
            max_width=slot_w - 8 * _S,
        )
        name_y = pedestal_top - 22 * _S
        draw_text_center(
            draw=draw,
            text=display_name,
            center=(center_x, name_y),
            font=fonts.podium_name,
            fill=(248, 250, 252, 255),
        )

        # Circular avatar above the display name.
        avatar_y = name_y - avatar_d - 6 * _S
        fallback_bg = _MONOGRAM_PALETTE[(row.position - 1) % len(_MONOGRAM_PALETTE)]
        avatar_img = make_circular_avatar(
            avatar_bytes=avatars.get(row.avatar_url),
            diameter=avatar_d,
            fallback_initial=row.name or "?",
            fallback_bg=fallback_bg,
            ring_color=theme.ring_colors[rank_idx],
            ring_width=3 * _S,
        )
        canvas.alpha_composite(im=avatar_img, dest=(center_x - avatar_d // 2, avatar_y))

        # Geometric crown perched above #1.
        if row.position == 1:
            _draw_crown(
                draw=draw, center_x=center_x, bottom_y=avatar_y - 4 * _S, color=theme.accent
            )


def _draw_rest_row(  # noqa: PLR0913 -- Pillow row renderer carries draw context, row, theme, and geometry
    draw: ImageDraw.ImageDraw,
    fonts: _BoardFonts,
    row: _RankingRow,
    theme: _BoardTheme,
    amount_prefix: str,
    y: int,
    width: int,
) -> None:
    """Draws one clean dark row for ranks #4 through #10."""
    x0 = _PAD_X * _S
    x1 = width - _PAD_X * _S
    h = _ROW_HEIGHT * _S
    fill = theme.row_bg if row.position % 2 == 0 else theme.row_alt_bg
    draw.rounded_rectangle(xy=(x0, y, x1, y + h), radius=10 * _S, fill=fill)

    # Rank badge pill on the left.
    rank_box = (x0 + 10 * _S, y + 7 * _S, x0 + 50 * _S, y + h - 7 * _S)
    draw.rounded_rectangle(xy=rank_box, radius=6 * _S, fill=(255, 255, 255, 16))
    draw_text_centered_box(
        draw=draw,
        text=f"#{row.position}",
        box=rank_box,
        font=fonts.row_rank,
        fill=(148, 163, 184, 255),
    )

    # Player name.
    name_x = x0 + 64 * _S
    amount_text = f"{amount_prefix}{compact_amount(amount=row.amount)}"
    amount_right = x1 - 16 * _S
    max_name_w = (x1 - x0) - 210 * _S
    display_name = fit_text(
        draw=draw, text=row.name or "未知玩家", font=fonts.row_name, max_width=max_name_w
    )
    draw.text(
        xy=(name_x, y + 9 * _S), text=display_name, font=fonts.row_name, fill=(241, 245, 249, 255)
    )
    draw_text_right(
        draw=draw,
        text=amount_text,
        xy=(amount_right, y + 10 * _S),
        font=fonts.row_amount,
        fill=(*theme.row_amount_color, 255),
    )
