"""Pillow 2x supersampled fintech card renderers for economy Components V2 surfaces."""

from typing import Final, Literal
from functools import cache

from PIL import Image, ImageDraw
from pydantic import Field, BaseModel, ConfigDict

from discordbot.typings.economy import (
    MIN_INTEREST_DAYS,
    VIP_WIN_MULTIPLIER_LABEL,
    CENTRAL_BANK_BASE_CAPACITY,
    PortfolioView,
    CentralBankStatus,
    CasinoLedgerSnapshot,
    apply_vip_blackjack_bonus,
    monthly_rate_bps_to_percent,
)
from discordbot.utils.number_text import compact_amount
from discordbot.cogs.economy.pil_text import (
    RGB,
    RGBA,
    SUPERSAMPLE,
    Font,
    fit_text,
    load_font,
    text_width,
    finalize_png,
    round_corners,
    load_mono_font,
    draw_text_right,
    linear_gradient,
    draw_text_centered_box,
)
from discordbot.services.economy.presentation import CURRENCY_NAME

type LoanCardKind = Literal["central_bank", "credit"]
type LoanCardStatus = Literal["pending", "approved", "rejected", "canceled", "expired"]

BALANCE_CARD_FILENAME: Final[str] = "economy_balance_card.png"
VIP_CARD_FILENAME: Final[str] = "economy_vip_card.png"
CENTRAL_BANK_STATUS_CARD_FILENAME: Final[str] = "economy_central_bank_status.png"
CREDIT_STATUS_CARD_FILENAME: Final[str] = "economy_credit_status.png"
TRANSFER_CARD_FILENAME: Final[str] = "economy_transfer_card.png"
CASINO_CARD_FILENAME: Final[str] = "economy_casino_card.png"
POCAT_CARD_FILENAME: Final[str] = "economy_pocat_card.png"

_CARD_WIDTH: Final[int] = 600
_CORNER_RADIUS: Final[int] = 18
_PAD_X: Final[int] = 24
_PAD_Y: Final[int] = 20
_S = SUPERSAMPLE


def loan_note_filename(status: LoanCardStatus) -> str:
    """Returns a status-specific attachment filename so Discord clients never reuse stale PNGs.

    Args:
        status (LoanCardStatus): Current lifecycle state of the promissory note.
    """
    return f"economy_loan_note_{status}.png"


class _CardFonts(BaseModel):
    """Scaled font set shared across economy fintech cards."""

    model_config = ConfigDict(arbitrary_types_allowed=True, frozen=True)

    eyebrow: Font = Field(..., description="Tracked uppercase eyebrow label font.")
    badge: Font = Field(..., description="Compact pill badge font.")
    label: Font = Field(..., description="Muted field label font.")
    hero_lg: Font = Field(..., description="Primary hero figure font.")
    hero_md: Font = Field(..., description="Compact fallback hero figure font for long numbers.")
    title: Font = Field(..., description="Card section heading font.")
    body: Font = Field(..., description="Regular body value font.")
    body_bold: Font = Field(..., description="Emphasized body value font.")
    mono_sm: Font = Field(..., description="Small monospace figure font.")
    mono_md: Font = Field(..., description="Medium monospace metric font.")
    stamp: Font = Field(..., description="Promissory note status stamp font.")


@cache
def _card_fonts() -> _CardFonts:
    """Loads 2x supersampled fonts shared by all economy cards."""
    return _CardFonts(
        eyebrow=load_mono_font(size=10 * _S, bold=True),
        badge=load_mono_font(size=10 * _S, bold=True),
        label=load_font(size=12 * _S, bold=False),
        hero_lg=load_mono_font(size=32 * _S, bold=True),
        hero_md=load_mono_font(size=24 * _S, bold=True),
        title=load_font(size=17 * _S, bold=True),
        body=load_font(size=13 * _S, bold=False),
        body_bold=load_font(size=14 * _S, bold=True),
        mono_sm=load_mono_font(size=11 * _S, bold=True),
        mono_md=load_mono_font(size=15 * _S, bold=True),
        stamp=load_mono_font(size=12 * _S, bold=True),
    )


def _new_card_canvas(
    logical_height: int, stops: tuple[tuple[float, RGB], ...], border_rgba: RGBA
) -> tuple[Image.Image, ImageDraw.ImageDraw, int, int]:
    """Creates a rounded 2x supersampled gradient card canvas with a subtle highlight frame."""
    width = _CARD_WIDTH * _S
    height = logical_height * _S
    bg = linear_gradient(size=(width, height), stops=stops, direction="diagonal")
    canvas = round_corners(image=bg, radius=_CORNER_RADIUS * _S)
    draw = ImageDraw.Draw(im=canvas, mode="RGBA")

    # Subtle ambient light highlight circles clipped naturally by the rounded card canvas.
    glow = Image.new(mode="RGBA", size=(width, height), color=(0, 0, 0, 0))
    glow_draw = ImageDraw.Draw(im=glow)
    glow_draw.ellipse(
        xy=(width - 210 * _S, -90 * _S, width + 70 * _S, 190 * _S), fill=(255, 255, 255, 14)
    )
    glow_draw.ellipse(
        xy=(-80 * _S, height - 130 * _S, 170 * _S, height + 110 * _S), fill=(255, 255, 255, 9)
    )
    glow_clipped = round_corners(image=glow, radius=_CORNER_RADIUS * _S)
    canvas.alpha_composite(im=glow_clipped, dest=(0, 0))

    draw = ImageDraw.Draw(im=canvas, mode="RGBA")
    draw.rounded_rectangle(
        xy=(_S, _S, width - _S - 1, height - _S - 1),
        radius=_CORNER_RADIUS * _S,
        outline=border_rgba,
        width=_S,
    )
    return canvas, draw, width, height


def _draw_pill(  # noqa: PLR0913 -- Pillow badge helper takes explicit geometry and RGBA styling
    draw: ImageDraw.ImageDraw,
    text: str,
    right_x: int,
    top_y: int,
    font: Font,
    bg_rgba: RGBA,
    border_rgba: RGBA,
    text_rgba: RGBA,
    height: int = 24 * _S,
    pad_x: int = 12 * _S,
) -> int:
    """Draws a right-aligned pill badge and returns its left x coordinate."""
    pill_w = text_width(draw=draw, text=text, font=font) + pad_x * 2
    x0 = right_x - pill_w
    draw.rounded_rectangle(
        xy=(x0, top_y, right_x, top_y + height),
        radius=height // 2,
        fill=bg_rgba,
        outline=border_rgba,
        width=_S,
    )
    draw_text_centered_box(
        draw=draw, text=text, box=(x0, top_y, right_x, top_y + height), font=font, fill=text_rgba
    )
    return x0


def _draw_hero_number(  # noqa: PLR0913 -- Pillow text helper takes draw context, fonts, bounds, and color
    draw: ImageDraw.ImageDraw,
    fonts: _CardFonts,
    text: str,
    xy: tuple[int, int],
    max_width: int,
    fill: RGBA,
) -> tuple[int, int]:
    """Draws a hero amount, stepping down to hero_md if needed, and returns `(right_x, baseline_y)`."""
    font = fonts.hero_lg
    if text_width(draw=draw, text=text, font=font) > max_width:
        font = fonts.hero_md
    fitted = fit_text(draw=draw, text=text, font=font, max_width=max_width)
    draw.text(xy=xy, text=fitted, font=font, fill=fill)
    rendered_w = text_width(draw=draw, text=fitted, font=font)
    offset_y = 14 * _S if font is fonts.hero_lg else 8 * _S
    return xy[0] + rendered_w, xy[1] + offset_y


def _draw_emv_chip(draw: ImageDraw.ImageDraw, x0: int, y0: int) -> None:
    """Draws a stylized metallic gold EMV card chip using pure Pillow geometry."""
    w = 42 * _S
    h = 30 * _S
    draw.rounded_rectangle(
        xy=(x0, y0, x0 + w, y0 + h),
        radius=6 * _S,
        fill=(217, 173, 72, 235),
        outline=(254, 240, 138, 220),
        width=_S,
    )
    line_color = (120, 84, 18, 185)
    # Horizontal and vertical contact seams.
    draw.line(
        xy=(x0 + 3 * _S, y0 + h // 3, x0 + w - 3 * _S, y0 + h // 3), fill=line_color, width=_S
    )
    draw.line(
        xy=(x0 + 3 * _S, y0 + (2 * h) // 3, x0 + w - 3 * _S, y0 + (2 * h) // 3),
        fill=line_color,
        width=_S,
    )
    draw.line(
        xy=(x0 + w // 3, y0 + 3 * _S, x0 + w // 3, y0 + h - 3 * _S), fill=line_color, width=_S
    )
    draw.line(
        xy=(x0 + (2 * w) // 3, y0 + 3 * _S, x0 + (2 * w) // 3, y0 + h - 3 * _S),
        fill=line_color,
        width=_S,
    )
    draw.rounded_rectangle(
        xy=(x0 + w // 3, y0 + h // 3, x0 + (2 * w) // 3, y0 + (2 * h) // 3),
        radius=2 * _S,
        fill=(238, 202, 108, 235),
        outline=line_color,
        width=_S,
    )


def _draw_metric_tile(  # noqa: PLR0913 -- Pillow tile helper takes box, labels, and surface colors
    draw: ImageDraw.ImageDraw,
    fonts: _CardFonts,
    box: tuple[int, int, int, int],
    label: str,
    value: str,
    value_color: RGBA = (248, 250, 252, 255),
    bg_rgba: RGBA = (255, 255, 255, 16),
    border_rgba: RGBA = (255, 255, 255, 28),
) -> None:
    """Draws a recessed translucent metric tile with a label and right-safe monospace value."""
    x0, y0, x1, y1 = box
    draw.rounded_rectangle(
        xy=(x0, y0, x1, y1), radius=10 * _S, fill=bg_rgba, outline=border_rgba, width=_S
    )
    pad = 12 * _S
    inner_w = (x1 - x0) - pad * 2
    draw.text(
        xy=(x0 + pad, y0 + 8 * _S),
        text=fit_text(draw=draw, text=label, font=fonts.label, max_width=inner_w),
        font=fonts.label,
        fill=(148, 163, 184, 255),
    )
    draw.text(
        xy=(x0 + pad, y0 + 27 * _S),
        text=fit_text(draw=draw, text=value, font=fonts.mono_md, max_width=inner_w),
        font=fonts.mono_md,
        fill=value_color,
    )


def _format_figure(amount: int, signed: bool = False) -> str:
    """Formats an integer with commas, falling back to compact notation for huge values."""
    if abs(amount) >= 1_000_000_000_000:
        prefix = "+" if signed and amount > 0 else ""
        return f"{prefix}{compact_amount(amount=amount)}"
    return f"{amount:+,}" if signed else f"{amount:,}"


def _balance_card_palette(
    net_worth: int, is_vip: bool
) -> tuple[tuple[tuple[float, RGB], ...], RGBA, str, RGBA, RGBA, RGBA, RGBA]:
    """Selects gradient stops, border, badge colors, and hero color for a balance card."""
    if net_worth < 0:
        return (
            ((0.0, (88, 20, 34)), (0.55, (48, 16, 26)), (1.0, (24, 13, 20))),
            (248, 113, 113, 120),
            "IN DEBT",
            (239, 68, 68, 52),
            (248, 113, 113, 150),
            (254, 202, 202, 255),
            (254, 202, 202, 255),
        )
    if is_vip:
        return (
            ((0.0, (66, 32, 132)), (0.52, (49, 46, 129)), (1.0, (23, 23, 56))),
            (250, 204, 21, 130),
            "VIP MEMBER",
            (250, 204, 21, 44),
            (250, 204, 21, 175),
            (254, 240, 138, 255),
            (255, 255, 255, 255),
        )
    return (
        ((0.0, (16, 44, 78)), (0.55, (19, 58, 98)), (1.0, (15, 23, 42))),
        (56, 189, 248, 95),
        "STANDARD",
        (56, 189, 248, 32),
        (125, 211, 252, 120),
        (186, 230, 253, 255),
        (248, 250, 252, 255),
    )


def _draw_balance_ratio_bar(  # noqa: PLR0913 -- Pillow bar helper takes draw context, fonts, bounds, and portfolio
    draw: ImageDraw.ImageDraw,
    fonts: _CardFonts,
    left: int,
    right: int,
    bar_y: int,
    portfolio: PortfolioView,
    total_debt: int,
) -> None:
    """Draws the cash-vs-debt split progress bar and legend row on the balance card."""
    bar_h = 10 * _S
    bar_w = right - left
    draw.rounded_rectangle(
        xy=(left, bar_y, right, bar_y + bar_h), radius=bar_h // 2, fill=(15, 23, 42, 165)
    )
    positive_cash = max(portfolio.balance, 0)
    gross = positive_cash + total_debt
    if gross > 0:
        cash_w = round(bar_w * (positive_cash / gross))
        debt_w = bar_w - cash_w
        if cash_w > 0:
            draw.rounded_rectangle(
                xy=(left, bar_y, left + max(cash_w, bar_h), bar_y + bar_h),
                radius=bar_h // 2,
                fill=(52, 211, 153, 240),
            )
        if debt_w > 0:
            debt_x0 = max(left, right - max(debt_w, bar_h))
            draw.rounded_rectangle(
                xy=(debt_x0, bar_y, right, bar_y + bar_h),
                radius=bar_h // 2,
                fill=(248, 113, 113, 240),
            )

    legend_y = bar_y + 18 * _S
    dot_r = 4 * _S
    draw.ellipse(
        xy=(left, legend_y + 4 * _S, left + dot_r * 2, legend_y + 4 * _S + dot_r * 2),
        fill=(52, 211, 153, 255),
    )
    cash_label = f"可用餘額 {compact_amount(amount=portfolio.balance)}"
    draw.text(
        xy=(left + 14 * _S, legend_y), text=cash_label, font=fonts.body, fill=(226, 232, 240, 255)
    )

    debt_label = (
        f"負債 {compact_amount(amount=total_debt)} (本 {compact_amount(amount=portfolio.debt_principal)} / 息 {compact_amount(amount=portfolio.debt_interest)})"
        if total_debt > 0
        else "負債 0"
    )
    debt_color = (252, 165, 165, 255) if total_debt > 0 else (148, 163, 184, 255)
    draw_text_right(
        draw=draw,
        text=fit_text(draw=draw, text=debt_label, font=fonts.body, max_width=320 * _S),
        xy=(right, legend_y),
        font=fonts.body,
        fill=debt_color,
    )


def render_balance_card(display_name: str, portfolio: PortfolioView, is_vip: bool) -> bytes:
    """Renders the `/balance` fintech asset card PNG across VIP, normal, and debt states.

    Args:
        display_name (str): Cardholder display name.
        portfolio (PortfolioView): Aggregated wallet and debt snapshot.
        is_vip (bool): Whether the cardholder owns permanent VIP status.
    """
    logical_h = 240
    total_debt = portfolio.debt_principal + portfolio.debt_interest
    stops, border, badge_text, badge_bg, badge_border, badge_fg, hero_color = (
        _balance_card_palette(net_worth=portfolio.net_worth, is_vip=is_vip)
    )

    canvas, draw, width, height = _new_card_canvas(
        logical_height=logical_h, stops=stops, border_rgba=border
    )
    fonts = _card_fonts()
    left = _PAD_X * _S
    right = width - _PAD_X * _S
    top = _PAD_Y * _S

    # Header eyebrow & tier badge.
    draw.text(
        xy=(left, top + 4 * _S),
        text="POCAT ASSET CARD",
        font=fonts.eyebrow,
        fill=(203, 213, 225, 215),
    )
    _draw_pill(
        draw=draw,
        text=badge_text,
        right_x=right,
        top_y=top,
        font=fonts.badge,
        bg_rgba=badge_bg,
        border_rgba=badge_border,
        text_rgba=badge_fg,
    )

    # Hero net worth section.
    draw.text(
        xy=(left, top + 34 * _S),
        text="淨資產 NET WORTH",
        font=fonts.label,
        fill=(148, 163, 184, 255),
    )
    hero_str = _format_figure(amount=portfolio.net_worth, signed=portfolio.net_worth < 0)
    end_x, unit_y = _draw_hero_number(
        draw=draw,
        fonts=fonts,
        text=hero_str,
        xy=(left, top + 54 * _S),
        max_width=width - 2 * left - 96 * _S,
        fill=hero_color,
    )
    draw.text(
        xy=(end_x + 10 * _S, unit_y),
        text=CURRENCY_NAME,
        font=fonts.label,
        fill=(203, 213, 225, 220),
    )

    _draw_balance_ratio_bar(
        draw=draw,
        fonts=fonts,
        left=left,
        right=right,
        bar_y=top + 114 * _S,
        portfolio=portfolio,
        total_debt=total_debt,
    )

    # Bottom footer divider and cardholder line.
    footer_y = height - 44 * _S
    draw.line(
        xy=(left, footer_y - 8 * _S, right, footer_y - 8 * _S), fill=(255, 255, 255, 26), width=_S
    )
    draw.text(
        xy=(left, footer_y),
        text=fit_text(
            draw=draw, text=display_name or "未知使用者", font=fonts.body_bold, max_width=360 * _S
        ),
        font=fonts.body_bold,
        fill=(248, 250, 252, 255),
    )
    draw_text_right(
        draw=draw,
        text=f"BLACKJACK {VIP_WIN_MULTIPLIER_LABEL}" if is_vip else "ECONOMY WALLET",
        xy=(right, footer_y + 2 * _S),
        font=fonts.eyebrow,
        fill=(254, 240, 138, 225) if is_vip else (148, 163, 184, 220),
    )

    return finalize_png(canvas=canvas, target_size=(_CARD_WIDTH, logical_h))


def render_vip_card(
    display_name: str, already_vip: bool, cost: int, new_balance: int | None
) -> bytes:
    """Renders the black-gold Centurion VIP membership card PNG.

    Args:
        display_name (str): VIP cardholder display name.
        already_vip (bool): Whether the user already owned VIP before this command.
        cost (int): Permanent VIP purchase cost.
        new_balance (int | None): Post-purchase balance, or None when already VIP.
    """
    logical_h = 244
    stops = ((0.0, (20, 19, 22)), (0.55, (32, 27, 20)), (1.0, (48, 36, 18)))
    canvas, draw, width, height = _new_card_canvas(
        logical_height=logical_h, stops=stops, border_rgba=(217, 173, 72, 170)
    )
    fonts = _card_fonts()
    left = _PAD_X * _S
    right = width - _PAD_X * _S
    top = _PAD_Y * _S

    # Inner double gold hairline accent frame.
    inset = 6 * _S
    draw.rounded_rectangle(
        xy=(inset, inset, width - inset - 1, height - inset - 1),
        radius=(_CORNER_RADIUS - 4) * _S,
        outline=(250, 204, 21, 48),
        width=_S,
    )

    # Header eyebrow & metallic EMV chip.
    draw.text(
        xy=(left, top + 2 * _S),
        text="POCAT CENTURION · BLACK EDITION",
        font=fonts.eyebrow,
        fill=(238, 202, 108, 240),
    )
    draw.text(
        xy=(left, top + 20 * _S),
        text="永久貴賓專屬禮遇" if already_vip else "歡迎加入永久貴賓席次",
        font=fonts.label,
        fill=(214, 211, 209, 220),
    )
    _draw_emv_chip(draw=draw, x0=right - 42 * _S, y0=top + 2 * _S)

    # Perk hero highlight derived from typings/economy.py constants.
    perk_y = top + 58 * _S
    draw.text(
        xy=(left, perk_y),
        text=f"BLACKJACK {VIP_WIN_MULTIPLIER_LABEL}",
        font=fonts.hero_lg,
        fill=(254, 240, 138, 255),
    )
    draw.text(
        xy=(left, perk_y + 42 * _S),
        text="21 點勝場獎金永久加成",
        font=fonts.body_bold,
        fill=(245, 245, 244, 240),
    )

    sample_in = 10_000
    sample_out = apply_vip_blackjack_bonus(delta=sample_in, is_vip=True)
    sample_text = (
        f"勝場 +{compact_amount(amount=sample_in)} -> +{compact_amount(amount=sample_out)}"
    )
    _draw_pill(
        draw=draw,
        text=sample_text,
        right_x=right,
        top_y=perk_y + 40 * _S,
        font=fonts.mono_sm,
        bg_rgba=(217, 173, 72, 36),
        border_rgba=(250, 204, 21, 130),
        text_rgba=(254, 240, 138, 255),
    )

    # Bottom holder & settlement footer.
    footer_y = height - 54 * _S
    draw.line(
        xy=(left, footer_y - 10 * _S, right, footer_y - 10 * _S), fill=(250, 204, 21, 55), width=_S
    )
    draw.text(
        xy=(left, footer_y), text="CARDHOLDER", font=fonts.eyebrow, fill=(168, 162, 158, 230)
    )
    draw.text(
        xy=(left, footer_y + 15 * _S),
        text=fit_text(
            draw=draw, text=display_name or "未知使用者", font=fonts.body_bold, max_width=320 * _S
        ),
        font=fonts.body_bold,
        fill=(255, 251, 235, 255),
    )

    if already_vip or new_balance is None:
        right_label = "MEMBERSHIP"
        right_value = "LIFETIME ACTIVE"
    else:
        right_label = f"PAID {compact_amount(amount=cost)}"
        right_value = f"BAL {compact_amount(amount=new_balance)}"
    draw_text_right(
        draw=draw,
        text=right_label,
        xy=(right, footer_y),
        font=fonts.eyebrow,
        fill=(168, 162, 158, 230),
    )
    draw_text_right(
        draw=draw,
        text=right_value,
        xy=(right, footer_y + 15 * _S),
        font=fonts.mono_md,
        fill=(254, 240, 138, 255),
    )

    return finalize_png(canvas=canvas, target_size=(_CARD_WIDTH, logical_h))


def render_loan_note_card(  # noqa: PLR0913 -- mirrors promissory note fields for every loan state
    kind: LoanCardKind,
    status: LoanCardStatus,
    borrower_name: str,
    lender_name: str,
    amount: int,
    monthly_rate_bps: int,
    actor_name: str | None = None,
) -> bytes:
    """Renders a formal bank promissory note PNG stamped with its current decision status.

    Args:
        kind (LoanCardKind): Whether the lender is the central bank or a user.
        status (LoanCardStatus): Current note state (`pending`, `approved`, `rejected`, `canceled`, `expired`).
        borrower_name (str): Borrower display name.
        lender_name (str): Lender display name.
        amount (int): Proposed loan principal amount.
        monthly_rate_bps (int): Monthly simple-interest rate in basis points.
        actor_name (str | None): Optional operator/approver name for terminal states.
    """
    logical_h = 236
    palette: dict[
        LoanCardStatus, tuple[tuple[tuple[float, RGB], ...], RGBA, str, RGBA, RGBA, RGBA]
    ] = {
        "pending": (
            ((0.0, (24, 34, 58)), (0.55, (20, 29, 48)), (1.0, (15, 23, 42))),
            (250, 204, 21, 125),
            "PENDING",
            (250, 204, 21, 34),
            (250, 204, 21, 185),
            (254, 240, 138, 255),
        ),
        "approved": (
            ((0.0, (12, 48, 42)), (0.55, (14, 38, 36)), (1.0, (10, 24, 26))),
            (52, 211, 153, 145),
            "APPROVED",
            (16, 185, 129, 42),
            (52, 211, 153, 210),
            (167, 243, 208, 255),
        ),
        "rejected": (
            ((0.0, (58, 18, 26)), (0.55, (42, 16, 22)), (1.0, (26, 12, 18))),
            (248, 113, 113, 145),
            "REJECTED",
            (239, 68, 68, 42),
            (248, 113, 113, 205),
            (254, 202, 202, 255),
        ),
        "canceled": (
            ((0.0, (36, 42, 54)), (0.55, (28, 33, 44)), (1.0, (20, 24, 33))),
            (148, 163, 184, 120),
            "CANCELED",
            (148, 163, 184, 34),
            (148, 163, 184, 170),
            (226, 232, 240, 255),
        ),
        "expired": (
            ((0.0, (40, 36, 48)), (0.55, (30, 28, 38)), (1.0, (22, 20, 28))),
            (148, 163, 184, 115),
            "EXPIRED",
            (148, 163, 184, 30),
            (148, 163, 184, 165),
            (203, 213, 225, 255),
        ),
    }
    stops, border, stamp_text, stamp_bg, stamp_border, stamp_fg = palette[status]
    canvas, draw, width, height = _new_card_canvas(
        logical_height=logical_h, stops=stops, border_rgba=border
    )
    fonts = _card_fonts()
    left = _PAD_X * _S
    right = width - _PAD_X * _S
    top = _PAD_Y * _S

    eyebrow = "CENTRAL BANK PROMISSORY NOTE" if kind == "central_bank" else "PERSONAL CREDIT NOTE"
    subtitle = (
        "央行借款本票 · 需銀行核准" if kind == "central_bank" else "個人借貸本票 · 需雙方同意"
    )
    draw.text(xy=(left, top + 2 * _S), text=eyebrow, font=fonts.eyebrow, fill=(203, 213, 225, 225))
    draw.text(xy=(left, top + 19 * _S), text=subtitle, font=fonts.label, fill=(148, 163, 184, 245))

    # Framed double-border bank stamp on top right.
    stamp_w = max(98 * _S, text_width(draw=draw, text=stamp_text, font=fonts.stamp) + 24 * _S)
    stamp_h = 30 * _S
    stamp_x0 = right - stamp_w
    stamp_y0 = top + 2 * _S
    draw.rounded_rectangle(
        xy=(stamp_x0, stamp_y0, right, stamp_y0 + stamp_h),
        radius=6 * _S,
        fill=stamp_bg,
        outline=stamp_border,
        width=2 * _S,
    )
    draw.rounded_rectangle(
        xy=(stamp_x0 + 3 * _S, stamp_y0 + 3 * _S, right - 3 * _S, stamp_y0 + stamp_h - 3 * _S),
        radius=4 * _S,
        outline=(stamp_border[0], stamp_border[1], stamp_border[2], 105),
        width=_S,
    )
    draw_text_centered_box(
        draw=draw,
        text=stamp_text,
        box=(stamp_x0, stamp_y0, right, stamp_y0 + stamp_h),
        font=fonts.stamp,
        fill=stamp_fg,
    )

    # Dashed perforation divider across the check.
    dash_y = top + 46 * _S
    dash_x = left
    while dash_x < right:
        dash_end = min(dash_x + 8 * _S, right)
        draw.line(xy=(dash_x, dash_y, dash_end, dash_y), fill=(255, 255, 255, 45), width=_S)
        dash_x += 14 * _S

    # Principal hero & rate badge.
    rate_percent = monthly_rate_bps_to_percent(monthly_rate_bps=monthly_rate_bps)
    amount_y = dash_y + 12 * _S
    draw.text(
        xy=(left, amount_y), text="本金 PRINCIPAL", font=fonts.label, fill=(148, 163, 184, 255)
    )
    end_x, unit_y = _draw_hero_number(
        draw=draw,
        fonts=fonts,
        text=_format_figure(amount=amount),
        xy=(left, amount_y + 18 * _S),
        max_width=width - 2 * left - 180 * _S,
        fill=(248, 250, 252, 255),
    )
    draw.text(
        xy=(end_x + 8 * _S, unit_y),
        text=CURRENCY_NAME,
        font=fonts.label,
        fill=(203, 213, 225, 215),
    )

    _draw_pill(
        draw=draw,
        text=f"月利率 {rate_percent:g}% · {MIN_INTEREST_DAYS}天起息",
        right_x=right,
        top_y=amount_y + 24 * _S,
        font=fonts.mono_sm,
        bg_rgba=(255, 255, 255, 16),
        border_rgba=(255, 255, 255, 44),
        text_rgba=(226, 232, 240, 255),
    )

    # Borrower & Lender tiles.
    tile_y = height - 74 * _S
    tile_h = 54 * _S
    tile_gap = 12 * _S
    tile_w = (right - left - tile_gap) // 2
    _draw_metric_tile(
        draw=draw,
        fonts=fonts,
        box=(left, tile_y, left + tile_w, tile_y + tile_h),
        label="借款人 BORROWER",
        value=borrower_name or "未知使用者",
        value_color=(248, 250, 252, 255),
    )
    right_label = (
        f"貸方 LENDER · {actor_name}"
        if actor_name and status in ("approved", "rejected")
        else "貸方 LENDER"
    )
    _draw_metric_tile(
        draw=draw,
        fonts=fonts,
        box=(left + tile_w + tile_gap, tile_y, right, tile_y + tile_h),
        label=right_label,
        value=lender_name or "中央銀行",
        value_color=stamp_fg,
    )

    return finalize_png(canvas=canvas, target_size=(_CARD_WIDTH, logical_h))


def render_central_bank_status_card(status: CentralBankStatus) -> bytes:
    """Renders the `/central_bank status` reserve gauge card PNG.

    Args:
        status (CentralBankStatus): Guild central-bank capacity and utilization snapshot.
    """
    logical_h = 232
    stops = ((0.0, (24, 30, 66)), (0.55, (18, 25, 50)), (1.0, (12, 17, 34)))
    canvas, draw, width, height = _new_card_canvas(
        logical_height=logical_h, stops=stops, border_rgba=(129, 140, 248, 115)
    )
    fonts = _card_fonts()
    left = _PAD_X * _S
    right = width - _PAD_X * _S
    top = _PAD_Y * _S

    draw.text(
        xy=(left, top + 4 * _S),
        text="CENTRAL BANK RESERVE",
        font=fonts.eyebrow,
        fill=(165, 180, 252, 235),
    )
    _draw_pill(
        draw=draw,
        text=f"{status.participant_count} MEMBERS",
        right_x=right,
        top_y=top,
        font=fonts.badge,
        bg_rgba=(99, 102, 241, 44),
        border_rgba=(129, 140, 248, 145),
        text_rgba=(199, 210, 254, 255),
    )

    draw.text(
        xy=(left, top + 30 * _S),
        text="本伺服器目前可借額度 AVAILABLE CREDIT",
        font=fonts.label,
        fill=(148, 163, 184, 255),
    )
    end_x, unit_y = _draw_hero_number(
        draw=draw,
        fonts=fonts,
        text=_format_figure(amount=status.available_credit),
        xy=(left, top + 48 * _S),
        max_width=width - 2 * left - 96 * _S,
        fill=(248, 250, 252, 255),
    )
    draw.text(
        xy=(end_x + 10 * _S, unit_y),
        text=CURRENCY_NAME,
        font=fonts.label,
        fill=(199, 210, 254, 225),
    )

    # Utilization bar.
    total_pool = status.available_credit + status.outstanding_principal
    used_ratio = (
        min(max(status.outstanding_principal / total_pool, 0.0), 1.0) if total_pool > 0 else 0.0
    )
    bar_y = top + 104 * _S
    bar_h = 10 * _S
    bar_w = right - left
    draw.rounded_rectangle(
        xy=(left, bar_y, right, bar_y + bar_h), radius=bar_h // 2, fill=(15, 23, 42, 180)
    )
    if used_ratio > 0:
        fill_color = (
            (52, 211, 153, 240)
            if used_ratio < 0.5
            else ((250, 204, 21, 240) if used_ratio < 0.8 else (248, 113, 113, 240))
        )
        fill_w = max(round(bar_w * used_ratio), bar_h)
        draw.rounded_rectangle(
            xy=(left, bar_y, min(left + fill_w, right), bar_y + bar_h),
            radius=bar_h // 2,
            fill=fill_color,
        )
    draw_text_right(
        draw=draw,
        text=f"放款使用率 {used_ratio * 100:.0f}%",
        xy=(right, bar_y - 18 * _S),
        font=fonts.mono_sm,
        fill=(165, 180, 252, 235),
    )

    # Three compact reserve tiles.
    tile_y = height - 74 * _S
    tile_h = 54 * _S
    gap = 10 * _S
    tile_w = (right - left - 2 * gap) // 3
    _draw_metric_tile(
        draw=draw,
        fonts=fonts,
        box=(left, tile_y, left + tile_w, tile_y + tile_h),
        label="本伺服器儲備",
        value=compact_amount(amount=status.total_positive_user_balance),
        value_color=(167, 243, 208, 255),
    )
    _draw_metric_tile(
        draw=draw,
        fonts=fonts,
        box=(left + tile_w + gap, tile_y, left + 2 * tile_w + gap, tile_y + tile_h),
        label="全行已借出本金",
        value=compact_amount(amount=status.outstanding_principal),
        value_color=(253, 230, 138, 255),
    )
    _draw_metric_tile(
        draw=draw,
        fonts=fonts,
        box=(left + 2 * (tile_w + gap), tile_y, right, tile_y + tile_h),
        label="基本額度 / 留存息",
        value=f"{compact_amount(amount=CENTRAL_BANK_BASE_CAPACITY)} / {compact_amount(amount=status.ledger_balance)}",
        value_color=(199, 210, 254, 255),
    )

    return finalize_png(canvas=canvas, target_size=(_CARD_WIDTH, logical_h))


def render_credit_status_card(
    display_name: str, receivable_total: int, payable_total: int, contract_count: int
) -> bytes:
    """Renders the `/credit status` dual receivable/payable summary card PNG.

    Args:
        display_name (str): Account owner display name.
        receivable_total (int): Total principal + interest owed to the viewer.
        payable_total (int): Total principal + interest owed by the viewer.
        contract_count (int): Number of active loan contracts shown.
    """
    logical_h = 214
    stops = ((0.0, (24, 32, 48)), (0.55, (18, 25, 39)), (1.0, (13, 18, 30)))
    canvas, draw, width, height = _new_card_canvas(
        logical_height=logical_h, stops=stops, border_rgba=(148, 163, 184, 95)
    )
    fonts = _card_fonts()
    left = _PAD_X * _S
    right = width - _PAD_X * _S
    top = _PAD_Y * _S

    draw.text(
        xy=(left, top + 2 * _S),
        text="CREDIT LEDGER · 個人借貸總覽",
        font=fonts.eyebrow,
        fill=(148, 163, 184, 240),
    )
    draw.text(
        xy=(left, top + 20 * _S),
        text=fit_text(
            draw=draw, text=display_name or "未知使用者", font=fonts.title, max_width=360 * _S
        ),
        font=fonts.title,
        fill=(248, 250, 252, 255),
    )
    _draw_pill(
        draw=draw,
        text=f"{contract_count} ACTIVE",
        right_x=right,
        top_y=top + 4 * _S,
        font=fonts.badge,
        bg_rgba=(148, 163, 184, 34),
        border_rgba=(148, 163, 184, 130),
        text_rgba=(226, 232, 240, 255),
    )

    # Dual high-contrast receivable & payable panels.
    panel_y = top + 56 * _S
    panel_h = 78 * _S
    gap = 12 * _S
    panel_w = (right - left - gap) // 2

    # Receivable panel (emerald).
    draw.rounded_rectangle(
        xy=(left, panel_y, left + panel_w, panel_y + panel_h),
        radius=12 * _S,
        fill=(16, 185, 129, 26),
        outline=(52, 211, 153, 110),
        width=_S,
    )
    draw.text(
        xy=(left + 14 * _S, panel_y + 12 * _S),
        text="應收總計 RECEIVABLE",
        font=fonts.label,
        fill=(167, 243, 208, 235),
    )
    draw.text(
        xy=(left + 14 * _S, panel_y + 34 * _S),
        text=fit_text(
            draw=draw,
            text=f"+{compact_amount(amount=receivable_total)}",
            font=fonts.hero_md,
            max_width=panel_w - 28 * _S,
        ),
        font=fonts.hero_md,
        fill=(110, 231, 183, 255),
    )

    # Payable panel (amber-rose).
    rx0 = left + panel_w + gap
    draw.rounded_rectangle(
        xy=(rx0, panel_y, right, panel_y + panel_h),
        radius=12 * _S,
        fill=(245, 158, 11, 24),
        outline=(251, 191, 36, 110),
        width=_S,
    )
    draw.text(
        xy=(rx0 + 14 * _S, panel_y + 12 * _S),
        text="應付總計 PAYABLE",
        font=fonts.label,
        fill=(253, 230, 138, 235),
    )
    draw.text(
        xy=(rx0 + 14 * _S, panel_y + 34 * _S),
        text=fit_text(
            draw=draw,
            text=f"-{compact_amount(amount=payable_total)}",
            font=fonts.hero_md,
            max_width=panel_w - 28 * _S,
        ),
        font=fonts.hero_md,
        fill=(252, 211, 77, 255),
    )

    # Net credit strip.
    net = receivable_total - payable_total
    footer_y = height - 42 * _S
    draw.line(
        xy=(left, footer_y - 10 * _S, right, footer_y - 10 * _S),
        fill=(255, 255, 255, 26),
        width=_S,
    )
    draw.text(
        xy=(left, footer_y),
        text="淨借貸部位 NET CREDIT POSITION",
        font=fonts.label,
        fill=(148, 163, 184, 240),
    )
    net_color = (
        (110, 231, 183, 255)
        if net > 0
        else ((252, 165, 165, 255) if net < 0 else (203, 213, 225, 255))
    )
    draw_text_right(
        draw=draw,
        text=_format_figure(amount=net, signed=net != 0),
        xy=(right, footer_y - 2 * _S),
        font=fonts.mono_md,
        fill=net_color,
    )

    return finalize_png(canvas=canvas, target_size=(_CARD_WIDTH, logical_h))


def render_transfer_card(
    amount: int, sender_name: str, receiver_name: str, received_amount: int, tax_amount: int
) -> bytes:
    """Renders the `/give` transfer receipt card PNG.

    Args:
        amount (int): Gross transfer amount debited from sender.
        sender_name (str): Sender display name.
        receiver_name (str): Receiver display name.
        received_amount (int): Net amount credited to receiver after tax.
        tax_amount (int): Transfer tax burned.
    """
    logical_h = 210
    stops = ((0.0, (12, 46, 66)), (0.55, (14, 58, 78)), (1.0, (11, 28, 44)))
    canvas, draw, width, height = _new_card_canvas(
        logical_height=logical_h, stops=stops, border_rgba=(56, 189, 248, 115)
    )
    fonts = _card_fonts()
    left = _PAD_X * _S
    right = width - _PAD_X * _S
    top = _PAD_Y * _S

    draw.text(
        xy=(left, top + 4 * _S),
        text="INSTANT TRANSFER · 轉帳成功",
        font=fonts.eyebrow,
        fill=(125, 211, 252, 235),
    )
    _draw_pill(
        draw=draw,
        text="COMPLETED",
        right_x=right,
        top_y=top,
        font=fonts.badge,
        bg_rgba=(16, 185, 129, 44),
        border_rgba=(52, 211, 153, 155),
        text_rgba=(167, 243, 208, 255),
    )

    # Hero transfer amount + tax / net badges.
    draw.text(
        xy=(left, top + 32 * _S),
        text="轉出金額 AMOUNT",
        font=fonts.label,
        fill=(148, 163, 184, 245),
    )
    end_x, unit_y = _draw_hero_number(
        draw=draw,
        fonts=fonts,
        text=_format_figure(amount=amount),
        xy=(left, top + 50 * _S),
        max_width=width - 2 * left - 200 * _S,
        fill=(248, 250, 252, 255),
    )
    draw.text(
        xy=(end_x + 8 * _S, unit_y),
        text=CURRENCY_NAME,
        font=fonts.label,
        fill=(186, 230, 253, 225),
    )

    if tax_amount > 0:
        _draw_pill(
            draw=draw,
            text=f"實收 {compact_amount(amount=received_amount)} · 稅 -{compact_amount(amount=tax_amount)}",
            right_x=right,
            top_y=top + 58 * _S,
            font=fonts.mono_sm,
            bg_rgba=(255, 255, 255, 18),
            border_rgba=(125, 211, 252, 95),
            text_rgba=(224, 242, 254, 255),
        )
    else:
        _draw_pill(
            draw=draw,
            text=f"實收 {compact_amount(amount=received_amount)}",
            right_x=right,
            top_y=top + 58 * _S,
            font=fonts.mono_sm,
            bg_rgba=(16, 185, 129, 32),
            border_rgba=(52, 211, 153, 115),
            text_rgba=(167, 243, 208, 255),
        )

    # Sender -> Receiver flow strip.
    flow_y = height - 74 * _S
    flow_h = 52 * _S
    arrow_w = 34 * _S
    box_w = (right - left - arrow_w) // 2
    _draw_metric_tile(
        draw=draw,
        fonts=fonts,
        box=(left, flow_y, left + box_w, flow_y + flow_h),
        label="轉出方 FROM",
        value=sender_name or "未知使用者",
        value_color=(248, 250, 252, 255),
    )
    _draw_metric_tile(
        draw=draw,
        fonts=fonts,
        box=(right - box_w, flow_y, right, flow_y + flow_h),
        label="收款方 TO",
        value=receiver_name or "未知使用者",
        value_color=(167, 243, 208, 255),
    )

    # Crisp geometric right arrow between sender and receiver boxes.
    mid_y = flow_y + flow_h // 2
    arrow_x0 = left + box_w + 6 * _S
    arrow_x1 = right - box_w - 6 * _S
    draw.line(
        xy=(arrow_x0, mid_y, arrow_x1 - 5 * _S, mid_y), fill=(125, 211, 252, 235), width=2 * _S
    )
    draw.polygon(
        xy=[
            (arrow_x1, mid_y),
            (arrow_x1 - 8 * _S, mid_y - 6 * _S),
            (arrow_x1 - 8 * _S, mid_y + 6 * _S),
        ],
        fill=(125, 211, 252, 235),
    )

    return finalize_png(canvas=canvas, target_size=(_CARD_WIDTH, logical_h))


def render_casino_card(snapshot: CasinoLedgerSnapshot) -> bytes:
    """Renders the `/casino` house ledger scoreboard card PNG.

    Args:
        snapshot (CasinoLedgerSnapshot): Current casino ledger totals.
    """
    logical_h = 210
    stops = ((0.0, (48, 18, 76)), (0.55, (32, 18, 58)), (1.0, (18, 14, 34)))
    canvas, draw, width, height = _new_card_canvas(
        logical_height=logical_h, stops=stops, border_rgba=(192, 132, 252, 115)
    )
    fonts = _card_fonts()
    left = _PAD_X * _S
    right = width - _PAD_X * _S
    top = _PAD_Y * _S

    draw.text(
        xy=(left, top + 4 * _S),
        text="CASINO VAULT · 賭場資金池",
        font=fonts.eyebrow,
        fill=(216, 180, 254, 235),
    )
    _draw_pill(
        draw=draw,
        text="HOUSE LEDGER",
        right_x=right,
        top_y=top,
        font=fonts.badge,
        bg_rgba=(168, 85, 247, 42),
        border_rgba=(192, 132, 252, 145),
        text_rgba=(233, 213, 255, 255),
    )

    draw.text(
        xy=(left, top + 32 * _S),
        text="目前淨損益 NET BALANCE",
        font=fonts.label,
        fill=(167, 155, 195, 255),
    )
    bal_color = (
        (110, 231, 183, 255)
        if snapshot.balance > 0
        else ((252, 165, 165, 255) if snapshot.balance < 0 else (248, 250, 252, 255))
    )
    end_x, unit_y = _draw_hero_number(
        draw=draw,
        fonts=fonts,
        text=_format_figure(amount=snapshot.balance, signed=snapshot.balance != 0),
        xy=(left, top + 50 * _S),
        max_width=width - 2 * left - 96 * _S,
        fill=bal_color,
    )
    draw.text(
        xy=(end_x + 10 * _S, unit_y),
        text=CURRENCY_NAME,
        font=fonts.label,
        fill=(216, 180, 254, 220),
    )

    tile_y = height - 74 * _S
    tile_h = 54 * _S
    gap = 12 * _S
    tile_w = (right - left - gap) // 2
    _draw_metric_tile(
        draw=draw,
        fonts=fonts,
        box=(left, tile_y, left + tile_w, tile_y + tile_h),
        label="累計收入 TOTAL EARNED",
        value=compact_amount(amount=snapshot.total_earned),
        value_color=(167, 243, 208, 255),
    )
    _draw_metric_tile(
        draw=draw,
        fonts=fonts,
        box=(left + tile_w + gap, tile_y, right, tile_y + tile_h),
        label="累計支出 TOTAL SPENT",
        value=compact_amount(amount=snapshot.total_spent),
        value_color=(253, 230, 138, 255),
    )

    return finalize_png(canvas=canvas, target_size=(_CARD_WIDTH, logical_h))


def render_pocat_card(name: str, balance: int, total_earned: int, total_spent: int) -> bytes:
    """Renders the `/pocat` bot treasury account summary card PNG.

    Args:
        name (str): Bot account display name.
        balance (int): Current treasury balance.
        total_earned (int): Lifetime gross earned amount.
        total_spent (int): Lifetime gross spent amount.
    """
    logical_h = 210
    stops = ((0.0, (58, 34, 18)), (0.55, (42, 25, 16)), (1.0, (24, 16, 14)))
    canvas, draw, width, height = _new_card_canvas(
        logical_height=logical_h, stops=stops, border_rgba=(251, 191, 36, 115)
    )
    fonts = _card_fonts()
    left = _PAD_X * _S
    right = width - _PAD_X * _S
    top = _PAD_Y * _S

    draw.text(
        xy=(left, top + 4 * _S),
        text="POCAT TREASURY · 系統帳戶",
        font=fonts.eyebrow,
        fill=(253, 230, 138, 235),
    )
    _draw_pill(
        draw=draw,
        text="TREASURY",
        right_x=right,
        top_y=top,
        font=fonts.badge,
        bg_rgba=(245, 158, 11, 42),
        border_rgba=(251, 191, 36, 145),
        text_rgba=(254, 243, 199, 255),
    )

    draw.text(
        xy=(left, top + 32 * _S),
        text=f"{name or '破貓'} 帳戶餘額 BALANCE",
        font=fonts.label,
        fill=(214, 195, 175, 255),
    )
    end_x, unit_y = _draw_hero_number(
        draw=draw,
        fonts=fonts,
        text=_format_figure(amount=balance),
        xy=(left, top + 50 * _S),
        max_width=width - 2 * left - 96 * _S,
        fill=(255, 251, 235, 255),
    )
    draw.text(
        xy=(end_x + 10 * _S, unit_y),
        text=CURRENCY_NAME,
        font=fonts.label,
        fill=(253, 230, 138, 220),
    )

    tile_y = height - 74 * _S
    tile_h = 54 * _S
    gap = 12 * _S
    tile_w = (right - left - gap) // 2
    _draw_metric_tile(
        draw=draw,
        fonts=fonts,
        box=(left, tile_y, left + tile_w, tile_y + tile_h),
        label="累計收入 TOTAL EARNED",
        value=compact_amount(amount=total_earned),
        value_color=(167, 243, 208, 255),
    )
    _draw_metric_tile(
        draw=draw,
        fonts=fonts,
        box=(left + tile_w + gap, tile_y, right, tile_y + tile_h),
        label="累計支出 TOTAL SPENT",
        value=compact_amount(amount=total_spent),
        value_color=(253, 230, 138, 255),
    )

    return finalize_png(canvas=canvas, target_size=(_CARD_WIDTH, logical_h))
