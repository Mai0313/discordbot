"""Components V2 presentation boundary and delivery helpers for the economy cog.

This module is the sole boundary between economy commands/views and Pillow rendering:
`cog.py` and `views.py` pass domain models and receive `EconomyMessage` / `Container`
payloads without constructing Pillow images, `BytesIO`, `attachment://` URLs, or
`nextcord.File` directly. Swapping graphic cards back to pure text Components V2 only
requires editing this module and removing `cards.py`, `boards.py`, `avatars.py`, and
`pil_text.py`.
"""

from io import BytesIO
from typing import Any, Final, Literal
import asyncio
from collections.abc import Sequence

import logfire
from nextcord import File, Interaction, MessageFlags, HTTPException
from pydantic import Field, BaseModel, ConfigDict
from nextcord.ext import commands
from nextcord.components import (
    Section,
    ActionRow,
    Component,
    Container,
    Separator,
    Thumbnail,
    TextDisplay,
    MediaGallery,
    UnfurledMedia,
    MediaGalleryItem,
    SeparatorSpacingSize,
)

from discordbot.typings.colors import DISCORD_RED, NEUTRAL_BLUE, DISCORD_GREEN, DISCORD_YELLOW
from discordbot.typings.economy import (
    LEADERBOARD_SIZE,
    VIP_PURCHASE_COST,
    LOAN_PROPOSAL_TIMEOUT_SECONDS,
    PortfolioView,
    TransferResult,
    LeaderboardEntry,
    LoanContractView,
    CentralBankStatus,
    LoanPaymentResult,
    VipPurchaseResult,
    CasinoLedgerSnapshot,
    LossLeaderboardEntry,
    BalanceAdjustmentResult,
    LoanProposalAcceptResult,
    apply_vip_blackjack_bonus,
    monthly_rate_bps_to_percent,
)
from discordbot.utils.logged_ui import LoggedView
from discordbot.cogs.economy.cards import (
    VIP_CARD_FILENAME,
    POCAT_CARD_FILENAME,
    CASINO_CARD_FILENAME,
    BALANCE_CARD_FILENAME,
    TRANSFER_CARD_FILENAME,
    CREDIT_STATUS_CARD_FILENAME,
    CENTRAL_BANK_STATUS_CARD_FILENAME,
    render_vip_card,
    render_pocat_card,
    loan_note_filename,
    render_casino_card,
    render_balance_card,
    render_transfer_card,
    render_loan_note_card,
    render_credit_status_card,
    render_central_bank_status_card,
)
from discordbot.cogs.economy.boards import (
    LOSS_LEADERBOARD_BOARD_FILENAME,
    BALANCE_LEADERBOARD_BOARD_FILENAME,
    build_loss_leaderboard_board_image,
    build_balance_leaderboard_board_image,
)
from discordbot.cogs.economy.avatars import AvatarFetcher, fetch_avatars
from discordbot.utils.message_cleanup import (
    PressBoundView,
    track_public_message,
    schedule_public_message_delete,
)
from discordbot.services.economy.presentation import (
    CURRENCY_NAME,
    amount_code,
    bold_currency,
    currency_text,
)

type LoanKind = Literal["central_bank", "credit"]
type LoanStatus = Literal["pending", "approved", "rejected", "canceled", "expired"]

BALANCE_COLOR: Final[int] = DISCORD_GREEN
LEADERBOARD_COLOR: Final[int] = DISCORD_YELLOW
LOSS_LEADERBOARD_COLOR: Final[int] = 0xE67E22
ADMIN_COLOR: Final[int] = 0x3498DB
TRANSFER_COLOR: Final[int] = NEUTRAL_BLUE
CASINO_COLOR: Final[int] = 0xEB459E
BORROW_COLOR: Final[int] = 0xF1C40F
REPAY_COLOR: Final[int] = 0x2ECC71
CENTRAL_BANK_COLOR: Final[int] = 0x1ABC9C
VIP_COLOR: Final[int] = 0xF1C40F
ERROR_COLOR: Final[int] = DISCORD_RED

LEADERBOARD_TITLE: Final[str] = f"🏆 {CURRENCY_NAME} Top {LEADERBOARD_SIZE}"
LOSS_LEADERBOARD_TITLE: Final[str] = f"💸 今日輸局累計 {CURRENCY_NAME}"
ON_TABLE_NOTE: Final[str] = "-# 21 點桌上的錢要等這局結束才能動"


def _utf16_len(text: str) -> int:
    """Returns the UTF-16 code-unit length Discord enforces on Components V2 text totals."""
    return len(text.encode("utf-16-le")) // 2


# Headroom under Discord's 4,000 UTF-16 code-unit Components V2 text total so the remainder line
# stays strictly additive and can never cost a listed contract.
_CREDIT_STATUS_TEXT_BUDGET: Final[int] = 3_600


class EconomyAttachment(BaseModel):
    """One in-memory PNG attachment paired with a Components V2 economy message."""

    model_config = ConfigDict(frozen=True)

    filename: str = Field(..., description="Attachment filename referenced by attachment:// URLs.")
    data: bytes = Field(..., description="Raw PNG bytes to upload.")

    def to_file(self) -> File:
        """Returns a fresh `nextcord.File` backed by a new `BytesIO` stream."""
        return File(fp=BytesIO(self.data), filename=self.filename)


class EconomyMessage(BaseModel):
    """Typed Components V2 message payload returned by economy presentation builders."""

    model_config = ConfigDict(arbitrary_types_allowed=True, frozen=True)

    container: Container = Field(..., description="Top-level Components V2 container.")
    attachments: tuple[EconomyAttachment, ...] = Field(
        default=(),
        description="Optional PNG attachments referenced by MediaGallery items inside `container`.",
    )

    def to_files(self) -> list[File]:
        """Returns fresh `nextcord.File` instances for every attachment on this message."""
        return [attachment.to_file() for attachment in self.attachments]


class EconomyParty(BaseModel):
    """Display identity for one side of a transfer or loan request."""

    model_config = ConfigDict(frozen=True)

    mention: str = Field(..., description="Discord mention string (<@user_id>).")
    display_name: str = Field(..., description="Human-readable display name shown on cards.")
    avatar_url: str = Field(default="", description="Optional Discord avatar URL.")


class StaticContainerView(LoggedView):
    """A stopped view wrapping a non-interactive V2 `Container` for message edits.

    `nextcord 3.2.0`'s `Message.edit` only serializes V2 components through `view.to_components()`,
    so terminal loan edits pass a stopped `StaticContainerView` that never registers in `ViewStore`.
    """

    def __init__(self, container: Container) -> None:
        """Initializes the stopped wrapper around `container`.

        Args:
            container (Container): Non-interactive V2 container to render on edit.
        """
        super().__init__(timeout=None, prevent_update=False)
        self.container = container
        self.stop()

    def to_components(self) -> list[Any]:
        """Serializes the wrapped V2 `Container` as a single top-level component payload."""
        return [self.container.to_dict()]


async def send_ephemeral_response(
    interaction: Interaction[commands.Bot], message: EconomyMessage
) -> None:
    """Sends an ephemeral Components V2 `EconomyMessage` as the initial interaction response.

    Args:
        interaction (Interaction[commands.Bot]): Interaction to respond to.
        message (EconomyMessage): Typed V2 message payload to send.
    """
    files = message.to_files()
    kwargs: dict[str, Any] = {
        "components": [message.container],
        "flags": MessageFlags(is_components_v2=True, ephemeral=True),
        "ephemeral": True,
    }
    if files:
        kwargs["files"] = files
    await interaction.response.send_message(**kwargs)


async def send_private_followup(
    interaction: Interaction[commands.Bot], message: EconomyMessage
) -> None:
    """Sends a private Components V2 `EconomyMessage` as an interaction followup.

    Args:
        interaction (Interaction[commands.Bot]): Deferred interaction to follow up on.
        message (EconomyMessage): Typed V2 message payload to send.
    """
    files = message.to_files()
    kwargs: dict[str, Any] = {
        "components": [message.container],
        "flags": MessageFlags(is_components_v2=True, ephemeral=True),
        "ephemeral": True,
    }
    if files:
        kwargs["files"] = files
    await interaction.followup.send(**kwargs)


async def send_expiring_followup(
    interaction: Interaction[commands.Bot], message: EconomyMessage
) -> None:
    """Sends a public Components V2 `EconomyMessage` followup and schedules its deletion.

    Args:
        interaction (Interaction[commands.Bot]): Deferred interaction to follow up on.
        message (EconomyMessage): Typed V2 message payload to send.
    """
    files = message.to_files()
    kwargs: dict[str, Any] = {
        "components": [message.container],
        "flags": MessageFlags(is_components_v2=True),
        "wait": True,
    }
    if files:
        kwargs["files"] = files
    sent = await interaction.followup.send(**kwargs)
    user_name = interaction.user.name if interaction.user is not None else None
    schedule_public_message_delete(message=sent, user_name=user_name)


async def send_expiring_followup_after_private_defer(
    interaction: Interaction[commands.Bot], message: EconomyMessage
) -> None:
    """Publishes an expiring public V2 followup after an ephemeral defer and withdraws the private copy.

    Args:
        interaction (Interaction[commands.Bot]): Interaction that deferred ephemerally.
        message (EconomyMessage): Public V2 message payload to publish.
    """
    await send_private_followup(interaction=interaction, message=message)
    await send_expiring_followup(interaction=interaction, message=message)
    try:
        await interaction.delete_original_message()
    except HTTPException:
        # The public message is already up; a failure here only leaves the caller a second copy.
        logfire.warn(
            "Could not withdraw the private copy of a public followup",
            interaction_id=interaction.id,
            guild_id=interaction.guild_id,
            _exc_info=True,
        )


async def send_tracked_view_followup(
    interaction: Interaction[commands.Bot],
    view: PressBoundView,
    attachments: Sequence[EconomyAttachment] = (),
    user_name: str | None = None,
) -> None:
    """Sends a public Components V2 view followup, binds `view.message`, and tracks restart cleanup.

    Args:
        interaction (Interaction[commands.Bot]): Deferred interaction to follow up on.
        view (PressBoundView): Components V2 view whose `to_components()` renders its container.
        attachments (Sequence[EconomyAttachment]): Optional PNG attachments referenced by the view.
        user_name (str | None): Account name recorded for cleanup logs.
    """
    files = [attachment.to_file() for attachment in attachments]
    kwargs: dict[str, Any] = {
        "view": view,
        "flags": MessageFlags(is_components_v2=True),
        "wait": True,
    }
    if files:
        kwargs["files"] = files
    sent = await interaction.followup.send(**kwargs)
    view.message = sent
    resolved_user = (
        user_name
        if user_name is not None
        else (interaction.user.name if interaction.user is not None else None)
    )
    await track_public_message(message=sent, user_name=resolved_user)


async def edit_response_message(
    interaction: Interaction[commands.Bot], message: EconomyMessage
) -> None:
    """Edits the interaction's original public V2 message, clearing old controls and attachments.

    Args:
        interaction (Interaction[commands.Bot]): Deferred interaction whose original message is edited.
        message (EconomyMessage): Updated V2 message payload.
    """
    files = message.to_files()
    kwargs: dict[str, Any] = {
        "view": StaticContainerView(container=message.container),
        "attachments": [],
    }
    if files:
        kwargs["files"] = files
    await interaction.edit_original_message(**kwargs)


def timeout_edit_payload(message: EconomyMessage) -> dict[str, Any]:
    """Returns the `edit_or_report` payload for editing an expired V2 loan panel.

    Args:
        message (EconomyMessage): Stamped expired V2 message payload.
    """
    payload: dict[str, Any] = {
        "view": StaticContainerView(container=message.container),
        "attachments": [],
    }
    files = message.to_files()
    if files:
        payload["files"] = files
    return payload


def _vip_perk_lines() -> str:
    """Formats VIP perks with the base number and the boosted number."""
    sample_win = 10_000
    boosted_win = apply_vip_blackjack_bonus(delta=sample_win, is_vip=True)
    return (
        f"Blackjack 贏局例 {amount_code(amount=sample_win, signed=True, compact=True)} → "
        f"{amount_code(amount=boosted_win, signed=True, compact=True)}"
    )


def _rate_text(monthly_rate_bps: int) -> str:
    """Formats a monthly loan rate."""
    return f"每月 {monthly_rate_bps_to_percent(monthly_rate_bps=monthly_rate_bps):g}%"


def _payment_summary_text(result: LoanPaymentResult) -> str:
    """Formats one repayment or collection result."""
    return (
        f"本次扣款 {amount_code(amount=result.paid_amount, compact=True)}\n"
        f"償還利息 {amount_code(amount=result.interest_paid, compact=True)}\n"
        f"償還本金 {amount_code(amount=result.principal_paid, compact=True)}\n"
        f"剩餘本金 {amount_code(amount=result.remaining_principal, compact=True)}\n"
        f"剩餘利息 {amount_code(amount=result.remaining_interest, compact=True)}\n"
        f"借方餘額 {amount_code(amount=result.borrower_balance, compact=True)}"
    )


def _header_component(text: str, thumbnail_url: str | None = None) -> Component:
    """Builds a `Section` with a thumbnail accessory when `thumbnail_url` is set, else `TextDisplay`."""
    display = TextDisplay(content=text)
    if thumbnail_url:
        return Section(
            accessory=Thumbnail(media=UnfurledMedia(url=thumbnail_url)), components=[display]
        )
    return display


def _gallery_container(
    filename: str, png_bytes: bytes, trailing_components: Sequence[Component] = ()
) -> EconomyMessage:
    """Wraps a Pillow PNG in a clean borderless Components V2 `Container` with optional subtext."""
    items: list[Component] = [
        MediaGallery(
            items=[MediaGalleryItem(media=UnfurledMedia(url=f"attachment://{filename}"))]
        ),
        *trailing_components,
    ]
    return EconomyMessage(
        container=Container(components=items),
        attachments=(EconomyAttachment(filename=filename, data=png_bytes),),
    )


# --- Pure Components V2 semantic cards (no PNGs) ---


def build_error_message(
    title: str, description: str, actor_name: str | None = None, thumbnail_url: str | None = None
) -> EconomyMessage:
    """Returns a red semantic Components V2 error card.

    Args:
        title (str): Error title.
        description (str): Error detail body, including any leading Markdown heading.
        actor_name (str | None): Optional actor display name shown in the footer.
        thumbnail_url (str | None): Optional thumbnail avatar URL.
    """
    heading = f"**{title}**\n{description}"
    items: list[Component] = [_header_component(text=heading, thumbnail_url=thumbnail_url)]
    if actor_name:
        items.append(TextDisplay(content=f"-# {actor_name}"))
    return EconomyMessage(container=Container(accent_color=ERROR_COLOR, components=items))


def build_invalid_amount_message(title: str) -> EconomyMessage:
    """Returns the validation card for malformed point amount text.

    Args:
        title (str): Failure title for the command that rejected the amount.
    """
    return build_error_message(
        title=title, description="### 金額格式錯誤\n請輸入正整數，可以加逗號，例如 `1,000`。"
    )


def build_transfer_insufficient_message(
    sender_name: str, sender_avatar_url: str, balance_now: int, amount: int, on_table: bool = False
) -> EconomyMessage:
    """Returns the red V2 error card for an insufficient transfer balance.

    Args:
        sender_name (str): Display name of the sender.
        sender_avatar_url (str): Avatar URL of the sender.
        balance_now (int): Spendable balance available to the sender.
        amount (int): Requested transfer amount.
        on_table (bool): Whether a Blackjack round holds the rest of the sender's wallet.
    """
    return build_error_message(
        title="轉帳失敗",
        description=(
            f"### 餘額不足\n"
            f"目前 {bold_currency(amount=balance_now, compact=True)}\n"
            f"想轉 {bold_currency(amount=amount, compact=True)}"
            + (f"\n{ON_TABLE_NOTE}" if on_table else "")
        ),
        actor_name=sender_name,
        thumbnail_url=sender_avatar_url or None,
    )


def build_vip_insufficient_message(
    actor_name: str, avatar_url: str, balance_now: int, on_table: bool = False
) -> EconomyMessage:
    """Returns the red V2 error card for an insufficient VIP purchase balance.

    Args:
        actor_name (str): Display name of the buyer.
        avatar_url (str): Avatar URL of the buyer.
        balance_now (int): Spendable balance available to the buyer.
        on_table (bool): Whether a Blackjack round holds the rest of the buyer's wallet.
    """
    items: list[Component] = [
        _header_component(
            text=(
                f"**VIP 購買失敗**\n### 餘額不足\n"
                f"目前 {bold_currency(amount=balance_now, compact=True)}\n"
                f"需要 {bold_currency(amount=VIP_PURCHASE_COST, compact=True)}"
                + (f"\n{ON_TABLE_NOTE}" if on_table else "")
            ),
            thumbnail_url=avatar_url or None,
        ),
        Separator(divider=True, spacing=SeparatorSpacingSize.small),
        TextDisplay(content=f"👑 **VIP 權益**\n{_vip_perk_lines()}\n-# {actor_name}"),
    ]
    return EconomyMessage(container=Container(accent_color=ERROR_COLOR, components=items))


def build_central_bank_ceiling_message(
    borrower_mention: str, requested: int, ceiling: int
) -> EconomyMessage:
    """Returns the refusal card shown when a request exceeds the borrower's personal ceiling.

    Args:
        borrower_mention (str): Discord mention of the borrower.
        requested (int): Requested principal amount.
        ceiling (int): Maximum additional credit the borrower may draw.
    """
    items: list[Component] = [
        TextDisplay(
            content=(
                f"**🏛️ 超過個人信用上限**\n"
                f"### {borrower_mention} 目前最多可借 {bold_currency(amount=ceiling, compact=True)}\n"
                f"申請金額 {amount_code(amount=requested, compact=True)}"
            )
        ),
        Separator(divider=True, spacing=SeparatorSpacingSize.small),
        TextDisplay(content="-# 上限跟著你的餘額扣掉所有欠款走，還款或多賺一點就會提高"),
    ]
    return EconomyMessage(container=Container(accent_color=ERROR_COLOR, components=items))


def build_empty_leaderboard_message() -> EconomyMessage:
    """Returns the pure V2 card shown when no visible account exists to rank."""
    return EconomyMessage(
        container=Container(
            accent_color=LEADERBOARD_COLOR,
            components=[
                TextDisplay(
                    content=(
                        f"**{LEADERBOARD_TITLE}**\n"
                        "### 尚未開張\n"
                        "/games blackjack 或 /games dragon_gate 開局就會上榜"
                    )
                )
            ],
        )
    )


def build_empty_loss_leaderboard_message() -> EconomyMessage:
    """Returns the pure V2 card shown when no visible account has lost today."""
    return EconomyMessage(
        container=Container(
            accent_color=LOSS_LEADERBOARD_COLOR,
            components=[
                TextDisplay(
                    content=(
                        f"**{LOSS_LEADERBOARD_TITLE}**\n"
                        "### 今天還沒有人輸錢\n"
                        "/games blackjack 或 /games dragon_gate 開局就可能進榜"
                    )
                )
            ],
        )
    )


def build_admin_adjustment_message(  # noqa: PLR0913 -- mirrors every visible adjustment field
    title: str,
    member_mention: str,
    actor_name: str,
    member_avatar_url: str,
    requested_delta: int,
    result: BalanceAdjustmentResult,
    is_collect_clamped: bool,
) -> EconomyMessage:
    """Returns the public V2 card for an admin balance adjustment.

    Args:
        title (str): Operation title.
        member_mention (str): Discord mention of the adjusted member.
        actor_name (str): Display name of the admin who ran the adjustment.
        member_avatar_url (str): Avatar URL of the adjusted member.
        requested_delta (int): Signed delta requested before any clamp.
        result (BalanceAdjustmentResult): Applied delta and post-adjustment balance.
        is_collect_clamped (bool): Whether a debit was clamped at zero balance.
    """
    items: list[Component] = [
        _header_component(
            text=(
                f"**{title}**\n### {member_mention}\n"
                f"{currency_text(amount=result.applied_delta, signed=True, compact=True)}"
            ),
            thumbnail_url=member_avatar_url or None,
        ),
        Separator(divider=True, spacing=SeparatorSpacingSize.small),
        TextDisplay(
            content=(
                f"**操作結果**\n"
                f"申請 {amount_code(amount=requested_delta, signed=True, compact=True)}\n"
                f"實際 {amount_code(amount=result.applied_delta, signed=True, compact=True)}\n"
                f"餘額 {amount_code(amount=result.new_balance, compact=True)}"
            )
        ),
    ]
    footer_parts = [f"執行人 {actor_name}"]
    if is_collect_clamped:
        footer_parts.append("收稅最多扣到餘額 0")
    items.append(TextDisplay(content=f"-# {' · '.join(footer_parts)}"))
    return EconomyMessage(container=Container(accent_color=ADMIN_COLOR, components=items))


def build_credit_repay_message(
    actor_name: str, actor_avatar_url: str, lender_display_name: str, result: LoanPaymentResult
) -> EconomyMessage:
    """Returns the pure V2 personal credit repayment confirmation card.

    Args:
        actor_name (str): Display name of the repaying borrower.
        actor_avatar_url (str): Avatar URL of the repaying borrower.
        lender_display_name (str): Display name of the lender repaid.
        result (LoanPaymentResult): Applied payment breakdown and remaining debt.
    """
    items: list[Component] = [
        _header_component(
            text=(
                f"**🧾 信貸還款完成**\n"
                f"### {currency_text(amount=-result.paid_amount, signed=True, compact=True)} 扣款"
            ),
            thumbnail_url=actor_avatar_url or None,
        ),
        Separator(divider=True, spacing=SeparatorSpacingSize.small),
        TextDisplay(
            content=f"**還給 {lender_display_name}**\n{_payment_summary_text(result=result)}\n-# {actor_name}"
        ),
    ]
    return EconomyMessage(container=Container(accent_color=REPAY_COLOR, components=items))


def build_credit_call_message(
    actor_name: str, actor_avatar_url: str, borrower_mention: str, result: LoanPaymentResult
) -> EconomyMessage:
    """Returns the pure V2 personal credit forced-collection confirmation card.

    Args:
        actor_name (str): Display name of the collecting lender.
        actor_avatar_url (str): Avatar URL of the collecting lender.
        borrower_mention (str): Discord mention of the borrower collected from.
        result (LoanPaymentResult): Applied collection breakdown and remaining debt.
    """
    items: list[Component] = [
        _header_component(
            text=(
                f"**📣 信貸催收完成**\n"
                f"### 從 {borrower_mention} 回收 "
                f"{currency_text(amount=result.paid_amount, compact=True)}"
            ),
            thumbnail_url=actor_avatar_url or None,
        ),
        Separator(divider=True, spacing=SeparatorSpacingSize.small),
        TextDisplay(
            content=f"**回收明細**\n{_payment_summary_text(result=result)}\n-# {actor_name}"
        ),
    ]
    return EconomyMessage(container=Container(accent_color=REPAY_COLOR, components=items))


def build_central_bank_repay_message(
    actor_name: str, actor_avatar_url: str, user_mention: str, result: LoanPaymentResult
) -> EconomyMessage:
    """Returns the pure V2 central-bank repayment confirmation card.

    Args:
        actor_name (str): Display name of the repaying borrower.
        actor_avatar_url (str): Avatar URL of the repaying borrower.
        user_mention (str): Discord mention of the repaying borrower.
        result (LoanPaymentResult): Applied payment breakdown and remaining debt.
    """
    items: list[Component] = [
        _header_component(
            text=f"**🏛️ 央行還款完成**\n### {user_mention}\n{_payment_summary_text(result=result)}",
            thumbnail_url=actor_avatar_url or None,
        ),
        TextDisplay(content=f"-# {actor_name}"),
    ]
    return EconomyMessage(container=Container(accent_color=CENTRAL_BANK_COLOR, components=items))


def build_central_bank_call_message(
    actor_name: str, borrower_mention: str, borrower_avatar_url: str, result: LoanPaymentResult
) -> EconomyMessage:
    """Returns the pure V2 central-bank forced-collection confirmation card.

    Args:
        actor_name (str): Display name of the admin who ran the collection.
        borrower_mention (str): Discord mention of the borrower collected from.
        borrower_avatar_url (str): Avatar URL of the borrower collected from.
        result (LoanPaymentResult): Applied collection breakdown and remaining debt.
    """
    items: list[Component] = [
        _header_component(
            text=f"**🏛️ 央行催收完成**\n### 從 {borrower_mention} 回收\n{_payment_summary_text(result=result)}",
            thumbnail_url=borrower_avatar_url or None,
        ),
        TextDisplay(content=f"-# 執行人 {actor_name}"),
    ]
    return EconomyMessage(container=Container(accent_color=CENTRAL_BANK_COLOR, components=items))


# --- Graphic Card + Components V2 Container builders ---


async def build_balance_message(
    display_name: str, portfolio: PortfolioView, is_vip: bool, age_days: int
) -> EconomyMessage:
    """Builds the private `/balance` fintech asset card PNG inside a V2 container.

    Args:
        display_name (str): Member display name.
        portfolio (PortfolioView): Balance, debt, and net worth snapshot.
        is_vip (bool): Whether the member owns permanent VIP status.
        age_days (int): Age of the Discord account in days.
    """
    png_bytes = await asyncio.to_thread(
        render_balance_card, display_name=display_name, portfolio=portfolio, is_vip=is_vip
    )
    status_part = f"👑 VIP · {_vip_perk_lines()}" if is_vip else "一般會員"
    subtext = f"-# 帳號 {age_days} 天 · {status_part}"
    return _gallery_container(
        filename=BALANCE_CARD_FILENAME,
        png_bytes=png_bytes,
        trailing_components=(TextDisplay(content=subtext),),
    )


async def build_leaderboard_message(
    rows: Sequence[LeaderboardEntry], avatar_fetcher: AvatarFetcher | None = None
) -> EconomyMessage:
    """Builds the public `/leaderboard` podium PNG inside a V2 container, or its empty card.

    Args:
        rows (Sequence[LeaderboardEntry]): Ranked balance entries, best first.
        avatar_fetcher (AvatarFetcher | None): Optional injectable avatar fetcher for tests.
    """
    if not rows:
        return build_empty_leaderboard_message()
    avatars = await fetch_avatars(
        urls=[row.avatar_url for row in rows[:3]], fetcher=avatar_fetcher
    )
    png_bytes = await asyncio.to_thread(
        build_balance_leaderboard_board_image, rows=rows, avatars=avatars
    )
    champion = rows[0]
    footer = f"-# 🏆 公開排行榜 · 依可用餘額排序 · 目前第一名: {champion.name}"
    return _gallery_container(
        filename=BALANCE_LEADERBOARD_BOARD_FILENAME,
        png_bytes=png_bytes,
        trailing_components=(TextDisplay(content=footer),),
    )


async def build_loss_leaderboard_message(
    rows: Sequence[LossLeaderboardEntry], avatar_fetcher: AvatarFetcher | None = None
) -> EconomyMessage:
    """Builds the public `/loss_leaderboard` podium PNG inside a V2 container, or its empty card.

    Args:
        rows (Sequence[LossLeaderboardEntry]): Ranked daily loss entries, highest loss first.
        avatar_fetcher (AvatarFetcher | None): Optional injectable avatar fetcher for tests.
    """
    if not rows:
        return build_empty_loss_leaderboard_message()
    avatars = await fetch_avatars(
        urls=[row.avatar_url for row in rows[:3]], fetcher=avatar_fetcher
    )
    png_bytes = await asyncio.to_thread(
        build_loss_leaderboard_board_image, rows=rows, avatars=avatars
    )
    footer = "-# 💸 今日累計輸排序 (贏回來不抵扣) · 每天 0:00 (Asia/Taipei) 重置"
    return _gallery_container(
        filename=LOSS_LEADERBOARD_BOARD_FILENAME,
        png_bytes=png_bytes,
        trailing_components=(TextDisplay(content=footer),),
    )


async def build_vip_success_message(actor_name: str, result: VipPurchaseResult) -> EconomyMessage:
    """Builds the Centurion VIP purchase success card PNG inside a V2 container.

    Args:
        actor_name (str): Display name of the buyer.
        result (VipPurchaseResult): Cost debited and post-purchase balance.
    """
    png_bytes = await asyncio.to_thread(
        render_vip_card,
        display_name=actor_name,
        already_vip=False,
        cost=result.cost,
        new_balance=result.new_balance,
    )
    footer = (
        f"👑 **升級 VIP 成功** · 扣款 {currency_text(amount=-result.cost, signed=True, compact=True)}\n"
        f"-# 目前餘額 {amount_code(amount=result.new_balance, compact=True)} · {_vip_perk_lines()}"
    )
    return _gallery_container(
        filename=VIP_CARD_FILENAME,
        png_bytes=png_bytes,
        trailing_components=(TextDisplay(content=footer),),
    )


async def build_vip_already_message(actor_name: str) -> EconomyMessage:
    """Builds the Centurion VIP card PNG shown when a member already owns VIP.

    Args:
        actor_name (str): Display name of the VIP member.
    """
    png_bytes = await asyncio.to_thread(
        render_vip_card,
        display_name=actor_name,
        already_vip=True,
        cost=VIP_PURCHASE_COST,
        new_balance=None,
    )
    footer = f"-# 👑 你已經擁有永久 VIP，不用再買一次 · {_vip_perk_lines()}"
    return _gallery_container(
        filename=VIP_CARD_FILENAME,
        png_bytes=png_bytes,
        trailing_components=(TextDisplay(content=footer),),
    )


async def build_transfer_message(
    amount: int, sender: EconomyParty, receiver: EconomyParty, result: TransferResult
) -> EconomyMessage:
    """Builds the public `/give` transfer receipt card PNG inside a V2 container.

    Args:
        amount (int): Gross amount debited from the sender.
        sender (EconomyParty): Display identity of the sender.
        receiver (EconomyParty): Display identity of the receiver.
        result (TransferResult): Post-transfer balances, net received, and tax burned.
    """
    png_bytes = await asyncio.to_thread(
        render_transfer_card,
        amount=amount,
        sender_name=sender.display_name,
        receiver_name=receiver.display_name,
        received_amount=result.received_amount,
        tax_amount=result.tax_amount,
    )
    tax_suffix = (
        f"（已扣稅 {currency_text(amount=result.tax_amount, compact=True)}）"
        if result.tax_amount > 0
        else ""
    )
    summary = (
        f"💸 {sender.mention} → {receiver.mention} · 實收 "
        f"{currency_text(amount=result.received_amount, compact=True)}{tax_suffix}\n"
        f"-# 轉帳後餘額 · {sender.display_name} "
        f"{amount_code(amount=result.sender_balance, compact=True)} · "
        f"{receiver.display_name} {amount_code(amount=result.receiver_balance, compact=True)}"
    )
    return _gallery_container(
        filename=TRANSFER_CARD_FILENAME,
        png_bytes=png_bytes,
        trailing_components=(TextDisplay(content=summary),),
    )


async def build_casino_message(snapshot: CasinoLedgerSnapshot) -> EconomyMessage:
    """Builds the public `/casino` house ledger card PNG inside a V2 container.

    Args:
        snapshot (CasinoLedgerSnapshot): Cumulative casino balance and gross flows.
    """
    png_bytes = await asyncio.to_thread(render_casino_card, snapshot=snapshot)
    footer = "-# 🎰 賭場系統 · 跨伺服器累積 · 賭場資金無上限"
    return _gallery_container(
        filename=CASINO_CARD_FILENAME,
        png_bytes=png_bytes,
        trailing_components=(TextDisplay(content=footer),),
    )


async def build_pocat_message(
    name: str, balance: int, total_earned: int, total_spent: int
) -> EconomyMessage:
    """Builds the public `/pocat` bot treasury summary card PNG inside a V2 container.

    Args:
        name (str): Bot display name.
        balance (int): Current wallet balance.
        total_earned (int): Lifetime gross inflows.
        total_spent (int): Lifetime gross outflows.
    """
    png_bytes = await asyncio.to_thread(
        render_pocat_card,
        name=name,
        balance=balance,
        total_earned=total_earned,
        total_spent=total_spent,
    )
    footer = f"-# 🐱 {name} · bot 玩家錢包"
    return _gallery_container(
        filename=POCAT_CARD_FILENAME,
        png_bytes=png_bytes,
        trailing_components=(TextDisplay(content=footer),),
    )


async def build_central_bank_status_message(status: CentralBankStatus) -> EconomyMessage:
    """Builds the public `/central_bank status` gauge card PNG inside a V2 container.

    Args:
        status (CentralBankStatus): Collateral, outstanding principal, and available credit.
    """
    png_bytes = await asyncio.to_thread(render_central_bank_status_card, status=status)
    footer = (
        f"-# 🏛️ 中央銀行狀態 · 可放貸 {bold_currency(amount=status.available_credit, compact=True)} · "
        "實際可借還會受你個人的信用上限限制"
    )
    return _gallery_container(
        filename=CENTRAL_BANK_STATUS_CARD_FILENAME,
        png_bytes=png_bytes,
        trailing_components=(TextDisplay(content=footer),),
    )


async def build_credit_status_message(
    viewer_name: str, contracts: list[LoanContractView], viewer_id: int
) -> EconomyMessage:
    """Builds the private `/credit status` summary card + contract list, or its empty card.

    Overflow past the text budget is counted rather than dropped: a debt the borrower cannot
    see is one they will not repay while interest keeps accruing. Contracts arrive oldest first,
    so the ones held back are the newest.

    Args:
        viewer_name (str): Display name of the caller viewing their contracts.
        contracts (list[LoanContractView]): Active personal credit contracts, oldest first.
        viewer_id (int): Discord user ID of the caller viewing the status.
    """
    if not contracts:
        return EconomyMessage(
            container=Container(
                accent_color=BORROW_COLOR,
                components=[TextDisplay(content="**信貸狀態**\n### 目前沒有有效信貸")],
            )
        )

    receivable_total = sum(
        contract.principal_remaining + contract.interest_due
        for contract in contracts
        if contract.borrower_id != viewer_id
    )
    payable_total = sum(
        contract.principal_remaining + contract.interest_due
        for contract in contracts
        if contract.borrower_id == viewer_id
    )
    png_bytes = await asyncio.to_thread(
        render_credit_status_card,
        display_name=viewer_name,
        receivable_total=receivable_total,
        payable_total=payable_total,
        contract_count=len(contracts),
    )

    lines = [
        (
            f"{'欠 ' + contract.lender_name if contract.borrower_id == viewer_id else contract.borrower_name + ' 欠你'} "
            f"本金 {amount_code(amount=contract.principal_remaining, compact=True)} · "
            f"利息 {amount_code(amount=contract.interest_due, compact=True)} · "
            f"{_rate_text(monthly_rate_bps=contract.monthly_rate_bps)}"
        )
        for contract in contracts
    ]
    unlisted = 0
    while len(lines) > 1 and _utf16_len("\n".join(lines)) > _CREDIT_STATUS_TEXT_BUDGET:
        lines.pop()
        unlisted += 1
    if unlisted:
        lines.append(f"-# 還有 {unlisted} 筆未顯示")

    return _gallery_container(
        filename=CREDIT_STATUS_CARD_FILENAME,
        png_bytes=png_bytes,
        trailing_components=(
            Separator(divider=True, spacing=SeparatorSpacingSize.small),
            TextDisplay(content="\n".join(lines)),
        ),
    )


async def build_loan_request_attachments(
    kind: LoanKind, borrower_name: str, lender_name: str, amount: int, monthly_rate_bps: int
) -> tuple[EconomyAttachment, ...]:
    """Builds the initial attachment tuple (the `PENDING` promissory note PNG) for a loan request.

    Args:
        kind (LoanKind): Whether this is a `"central_bank"` or `"credit"` loan.
        borrower_name (str): Borrower display name.
        lender_name (str): Lender display name.
        amount (int): Requested loan principal amount.
        monthly_rate_bps (int): Monthly simple-interest rate in basis points.
    """
    png_bytes = await asyncio.to_thread(
        render_loan_note_card,
        kind=kind,
        status="pending",
        borrower_name=borrower_name,
        lender_name=lender_name,
        amount=amount,
        monthly_rate_bps=monthly_rate_bps,
    )
    return (EconomyAttachment(filename=loan_note_filename(status="pending"), data=png_bytes),)


def build_loan_request_container(  # noqa: PLR0913 -- mirrors live loan panel header fields and embedded button rows
    kind: LoanKind,
    borrower_mention: str,
    lender_mention: str,
    amount: int,
    monthly_rate_bps: int,
    action_rows: Sequence[ActionRow],
) -> Container:
    """Builds the live Components V2 container for an active loan-decision view.

    Args:
        kind (LoanKind): Whether this is a `"central_bank"` or `"credit"` loan.
        borrower_mention (str): Borrower mention or display label.
        lender_mention (str): Lender mention or display label.
        amount (int): Proposed loan principal amount.
        monthly_rate_bps (int): Monthly simple-interest rate in basis points.
        action_rows (Sequence[ActionRow]): Native V2 button rows embedded inside the container.
    """
    filename = loan_note_filename(status="pending")
    rate_str = _rate_text(monthly_rate_bps=monthly_rate_bps)
    if kind == "central_bank":
        header_line = (
            f"🏛️ **央行借款申請** · {borrower_mention} · "
            f"{currency_text(amount=amount, compact=True)} (`{rate_str}`)"
        )
        hint_line = (
            f"-# 單利按日計息，還款先抵利息再抵本金；貸方可催收 · "
            f"伺服器管理員可批准/拒絕，發起者可取消，{LOAN_PROPOSAL_TIMEOUT_SECONDS} 秒後自動拒絕"
        )
    else:
        header_line = (
            f"💴 **信貸申請** · {borrower_mention} → {lender_mention} · "
            f"{currency_text(amount=amount, compact=True)} (`{rate_str}`)"
        )
        hint_line = (
            f"-# 單利按日計息，還款先抵利息再抵本金；貸方可催收 · "
            f"貸方可批准/拒絕，發起者可取消，{LOAN_PROPOSAL_TIMEOUT_SECONDS} 秒後自動拒絕"
        )

    items: list[Component] = [
        MediaGallery(
            items=[MediaGalleryItem(media=UnfurledMedia(url=f"attachment://{filename}"))]
        ),
        TextDisplay(content=f"{header_line}\n{hint_line}"),
    ]
    if action_rows:
        items.append(Separator(divider=True, spacing=SeparatorSpacingSize.small))
        items.extend(action_rows)
    return Container(components=items)


async def build_loan_approved_message(
    kind: LoanKind, result: LoanProposalAcceptResult, approver_name: str, approver_mention: str
) -> EconomyMessage:
    """Builds the stamped `APPROVED` promissory note PNG + V2 summary after approval.

    Args:
        kind (LoanKind): Whether this is a `"central_bank"` or `"credit"` loan.
        result (LoanProposalAcceptResult): Opened contract and post-approval balances.
        approver_name (str): Display name of the approver shown on the stamped note.
        approver_mention (str): Discord mention of the approver shown in V2 text.
    """
    contract = result.contract
    lender_label = "中央銀行" if kind == "central_bank" else contract.lender_name
    png_bytes = await asyncio.to_thread(
        render_loan_note_card,
        kind=kind,
        status="approved",
        borrower_name=contract.borrower_name,
        lender_name=lender_label,
        amount=contract.principal_remaining,
        monthly_rate_bps=contract.monthly_rate_bps,
        actor_name=approver_name,
    )
    if kind == "central_bank":
        summary = (
            f"🏛️ **央行借款已批准** · "
            f"{currency_text(amount=contract.principal_remaining, compact=True)} 已入帳\n"
            f"-# 批准者 {approver_mention} · 央行剩餘額度 "
            f"{amount_code(amount=result.central_bank_available_credit or 0, compact=True)}"
        )
    else:
        summary = (
            f"✅ **信貸已批准** · "
            f"{currency_text(amount=contract.principal_remaining, compact=True)} 已入帳\n"
            f"-# 批准者 {approver_mention} · 利率 `{_rate_text(monthly_rate_bps=contract.monthly_rate_bps)}` · "
            f"貸方餘額 {amount_code(amount=result.lender_balance or 0, compact=True)}"
        )
    return _gallery_container(
        filename=loan_note_filename(status="approved"),
        png_bytes=png_bytes,
        trailing_components=(TextDisplay(content=summary),),
    )


async def build_loan_closed_message(  # noqa: PLR0913 -- mirrors promissory note fields for stamped terminal states
    kind: LoanKind,
    status: LoanStatus,
    title: str,
    heading: str,
    borrower_name: str,
    lender_name: str,
    amount: int,
    monthly_rate_bps: int,
    actor_name: str | None = None,
    actor_mention: str | None = None,
    actor_label: str | None = None,
) -> EconomyMessage:
    """Builds a stamped `REJECTED` / `CANCELED` / `EXPIRED` promissory note PNG + V2 summary.

    Args:
        kind (LoanKind): Whether this is a `"central_bank"` or `"credit"` loan.
        status (LoanStatus): Terminal note stamp (`rejected`, `canceled`, or `expired`).
        title (str): Closed panel title.
        heading (str): Status explanation line.
        borrower_name (str): Borrower display name.
        lender_name (str): Lender display name.
        amount (int): Proposed loan principal amount.
        monthly_rate_bps (int): Monthly simple-interest rate in basis points.
        actor_name (str | None): Optional actor display name printed on the note.
        actor_mention (str | None): Optional actor Discord mention printed below the note.
        actor_label (str | None): Optional label before `actor_mention` (e.g. `處理人`, `發起者`).
    """
    png_bytes = await asyncio.to_thread(
        render_loan_note_card,
        kind=kind,
        status=status,
        borrower_name=borrower_name,
        lender_name=lender_name,
        amount=amount,
        monthly_rate_bps=monthly_rate_bps,
        actor_name=actor_name,
    )
    actor_part = f" · {actor_label} {actor_mention}" if actor_label and actor_mention else ""
    summary = f"**{title}**\n{heading}{actor_part}"
    return _gallery_container(
        filename=loan_note_filename(status=status),
        png_bytes=png_bytes,
        trailing_components=(TextDisplay(content=summary),),
    )
