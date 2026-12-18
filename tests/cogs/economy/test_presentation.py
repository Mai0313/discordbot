"""Tests for economy Components V2 presentation, Pillow cards, and avatar fetching."""

from io import BytesIO
import asyncio
from datetime import UTC, datetime
from collections.abc import Iterator

from PIL import Image
import pytest
from nextcord import File
from nextcord.components import Section, ActionRow, Component, Container, MediaGallery

from discordbot.typings.economy import (
    VIP_PURCHASE_COST,
    PortfolioView,
    TransferResult,
    LeaderboardEntry,
    CentralBankStatus,
    VipPurchaseResult,
    CasinoLedgerSnapshot,
    LossLeaderboardEntry,
    LoanProposalAcceptResult,
)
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
from discordbot.cogs.economy.avatars import fetch_avatars, clear_avatar_cache
from discordbot.cogs.economy.pil_text import make_circular_avatar
from discordbot.utils.message_cleanup import edit_public_message
from discordbot.utils.discord_components import extract_component_text, extract_component_media
from discordbot.cogs.economy.presentation import (
    LoanKind,
    LoanStatus,
    EconomyParty,
    StaticContainerView,
    build_error_message,
    build_pocat_message,
    build_casino_message,
    timeout_edit_payload,
    build_balance_message,
    edit_response_message,
    build_transfer_message,
    build_leaderboard_message,
    build_loan_closed_message,
    build_vip_already_message,
    build_vip_success_message,
    build_credit_status_message,
    build_loan_approved_message,
    build_loss_leaderboard_message,
    build_vip_insufficient_message,
    build_central_bank_status_message,
)

from tests.helpers.casting import as_message, as_interaction, make_server_error
from tests.helpers.economy import personal_loan_contract
from tests.helpers.discord_mocks import FakeUser, FakeInteraction, FakeDiscordMessage

_DISCORD_V2_COMPONENT_LIMIT = 40
_DISCORD_V2_TEXT_LIMIT = 4_000


@pytest.fixture(autouse=True)
def _clean_avatar_cache() -> Iterator[None]:
    """Starts and ends every test with an empty avatar cache."""
    clear_avatar_cache()
    yield
    clear_avatar_cache()


def _solid_png(color: tuple[int, int, int] = (88, 101, 242)) -> bytes:
    """Returns minimal valid PNG bytes for avatar tests."""
    buf = BytesIO()
    Image.new(mode="RGB", size=(48, 48), color=color).save(buf, format="PNG")
    return buf.getvalue()


def _assert_valid_png(data: bytes) -> None:
    """Asserts bytes decode as a valid, reasonably compact PNG image."""
    assert data
    assert len(data) < 500_000
    with Image.open(BytesIO(data)) as opened:
        assert opened.format == "PNG"
        opened.verify()


def _count_components(components: list[Component]) -> int:
    """Counts total Discord Components V2 nodes recursively across a component tree."""
    total = 0
    for component in components:
        total += 1
        if isinstance(component, Container):
            total += _count_components(components=list(component.components))
        elif isinstance(component, Section):
            total += _count_components(components=list(component.components))
            if component.accessory is not None:
                total += 1
        elif isinstance(component, ActionRow):
            total += len(component.children)
        elif isinstance(component, MediaGallery):
            total += len(component.items)
    return total


def _assert_v2_limits(container: Container) -> None:
    """Verifies Discord Components V2 component-count and UTF-16 text-length ceilings."""
    assert _count_components(components=[container]) <= _DISCORD_V2_COMPONENT_LIMIT
    text = extract_component_text(components=[container])
    assert len(text.encode("utf-16-le")) // 2 <= _DISCORD_V2_TEXT_LIMIT


async def test_credit_status_lists_an_eleventh_contract() -> None:
    """An eleventh contract is on the V2 container, and nothing claims anything was held back."""
    contracts = [
        personal_loan_contract(contract_id=index, lender_name=f"lender-{index:02d}")
        for index in range(11)
    ]
    message = await build_credit_status_message(
        viewer_name="alice", contracts=contracts, viewer_id=1
    )
    text = extract_component_text(components=[message.container])
    for contract in contracts:
        assert contract.lender_name in text
    assert "未顯示" not in text
    assert len(text.split("\n")) == len(contracts)
    _assert_v2_limits(container=message.container)


async def test_credit_status_reports_what_it_could_not_list() -> None:
    """A list past the text budget states its remainder instead of dropping it."""
    lender_name = "長名字測試借款人帳號" * 3
    contracts = [
        personal_loan_contract(contract_id=index, lender_name=lender_name) for index in range(200)
    ]
    message = await build_credit_status_message(
        viewer_name="alice", contracts=contracts, viewer_id=1
    )
    text = extract_component_text(components=[message.container])
    _assert_v2_limits(container=message.container)
    lines = text.split("\n")
    listed = len(lines) - 1
    # The last line is the notice, not one more contract, and it counts what was held back.
    assert lender_name not in lines[-1]
    assert str(len(contracts) - listed) in lines[-1]


async def test_credit_status_labels_the_side_the_viewer_is_on() -> None:
    """A contract the viewer lent on names who owes them; one they borrowed on, whom they owe."""
    contract = personal_loan_contract()
    as_lender = extract_component_text(
        components=[
            (
                await build_credit_status_message(
                    viewer_name="bob", contracts=[contract], viewer_id=2
                )
            ).container
        ]
    )
    as_borrower = extract_component_text(
        components=[
            (
                await build_credit_status_message(
                    viewer_name="alice", contracts=[contract], viewer_id=1
                )
            ).container
        ]
    )
    assert "alice" in as_lender
    assert "bob" not in as_lender
    assert "bob" in as_borrower
    assert "alice" not in as_borrower


@pytest.mark.parametrize(
    argnames=("balance", "debt", "is_vip"),
    argvalues=[(500_000, 0, True), (50_000, 10_000, False), (200, 50_000, False)],
    ids=["vip", "normal", "debt"],
)
def test_render_balance_card_variants_produce_valid_pngs(
    balance: int, debt: int, is_vip: bool
) -> None:
    """All three balance card themes (VIP, normal, debt) render to valid compact PNGs."""
    portfolio = PortfolioView(
        user_id=1,
        name="alpha",
        balance=balance,
        debt_principal=debt,
        debt_interest=0,
        net_worth=balance - debt,
        is_vip=is_vip,
    )
    _assert_valid_png(
        data=render_balance_card(
            display_name="長名稱測試使用者 Alpha", portfolio=portfolio, is_vip=is_vip
        )
    )


@pytest.mark.parametrize("already_vip", [False, True], ids=["purchased", "already"])
def test_render_vip_card_variants_produce_valid_pngs(already_vip: bool) -> None:
    """Both VIP card states render to valid compact PNGs."""
    _assert_valid_png(
        data=render_vip_card(
            display_name="Alice",
            already_vip=already_vip,
            cost=VIP_PURCHASE_COST,
            new_balance=None if already_vip else 12_500,
        )
    )


@pytest.mark.parametrize("kind", ["central_bank", "credit"])
@pytest.mark.parametrize("status", ["pending", "approved", "rejected", "canceled", "expired"])
def test_render_loan_note_card_all_kinds_and_stamps(kind: LoanKind, status: LoanStatus) -> None:
    """Every loan note kind and stamp combination produces a valid PNG."""
    _assert_valid_png(
        data=render_loan_note_card(
            kind=kind,
            status=status,
            borrower_name="Alice",
            lender_name="中央銀行" if kind == "central_bank" else "Bob",
            amount=120_000,
            monthly_rate_bps=350,
            actor_name=None if status == "pending" else "Banker",
        )
    )


def test_render_status_and_ledger_cards_produce_valid_pngs() -> None:
    """Status, transfer, casino, and pocat cards all render to valid compact PNGs."""
    now = datetime.now(tz=UTC)
    _assert_valid_png(
        data=render_central_bank_status_card(
            status=CentralBankStatus(
                participant_count=12,
                total_positive_user_balance=8_000_000,
                outstanding_principal=3_200_000,
                available_credit=5_800_000,
                ledger_balance=45_000,
            )
        )
    )
    _assert_valid_png(
        data=render_credit_status_card(
            display_name="Alice", receivable_total=50_000, payable_total=12_000, contract_count=4
        )
    )
    for tax in (0, 2_500):
        _assert_valid_png(
            data=render_transfer_card(
                amount=50_000,
                sender_name="Alice",
                receiver_name="Bob",
                received_amount=50_000 - tax,
                tax_amount=tax,
            )
        )
    for balance in (-15_000, 0, 250_000):
        _assert_valid_png(
            data=render_casino_card(
                snapshot=CasinoLedgerSnapshot(
                    balance=balance,
                    total_earned=400_000,
                    total_spent=400_000 - balance,
                    updated_at=now,
                )
            )
        )
    _assert_valid_png(
        data=render_pocat_card(
            name="破貓", balance=88_888, total_earned=200_000, total_spent=111_112
        )
    )


def test_make_circular_avatar_handles_valid_corrupt_and_missing_bytes() -> None:
    """Circular avatar helper decodes valid PNGs and falls back cleanly on bad or missing input."""
    valid = make_circular_avatar(
        avatar_bytes=_solid_png(),
        diameter=80,
        fallback_initial="A",
        fallback_bg=(245, 200, 76),
        ring_color=(245, 200, 76, 255),
        ring_width=4,
    )
    corrupt = make_circular_avatar(
        avatar_bytes=b"corrupt-bytes",
        diameter=80,
        fallback_initial="A",
        fallback_bg=(245, 200, 76),
    )
    missing = make_circular_avatar(
        avatar_bytes=None, diameter=80, fallback_initial="王", fallback_bg=(245, 200, 76)
    )
    for image in (valid, corrupt, missing):
        assert image.size == (80, 80)
        assert image.mode == "RGBA"


async def test_fetch_avatars_caches_hits_misses_and_handles_timeouts() -> None:
    """Concurrent avatar fetches cache hits and misses and degrade cleanly on timeout."""
    png = _solid_png()
    calls: dict[str, int] = {}

    async def fake_fetcher(url: str, timeout_seconds: float) -> bytes | None:
        calls[url] = calls.get(url, 0) + 1
        if url.endswith("good.png"):
            return png
        if url.endswith("slow.png"):
            await asyncio.sleep(timeout_seconds + 0.1)
            return png
        return None

    first = await fetch_avatars(
        urls=[
            "https://cdn.test/good.png",
            "https://cdn.test/miss.png",
            "https://cdn.test/slow.png",
        ],
        timeout_seconds=0.05,
        fetcher=fake_fetcher,
    )
    assert first == {"https://cdn.test/good.png": png}

    second = await fetch_avatars(
        urls=[
            "https://cdn.test/good.png",
            "https://cdn.test/miss.png",
            "https://cdn.test/slow.png",
        ],
        timeout_seconds=0.05,
        fetcher=fake_fetcher,
    )
    assert second == {"https://cdn.test/good.png": png}
    assert calls == {
        "https://cdn.test/good.png": 1,
        "https://cdn.test/miss.png": 1,
        "https://cdn.test/slow.png": 1,
    }


async def test_fetch_avatars_degrades_offline_without_raising() -> None:
    """Default network fetcher degrades to an empty map under the offline socket guard."""
    fetched = await fetch_avatars(urls=["https://example.invalid/avatar.png"])
    assert fetched == {}


async def test_graphic_card_builders_match_attachment_urls_and_v2_limits() -> None:
    """Every graphic-card builder produces a borderless V2 container matching its PNG filename."""
    now = datetime.now(tz=UTC)
    party_a = EconomyParty(display_name="Alice", mention="<@1>")
    party_b = EconomyParty(display_name="Bob", mention="<@2>")
    contract = personal_loan_contract()
    messages = [
        (
            await build_balance_message(
                display_name="Alice",
                portfolio=PortfolioView(
                    user_id=1,
                    name="alice",
                    balance=1_000,
                    debt_principal=200,
                    debt_interest=0,
                    net_worth=800,
                    is_vip=True,
                ),
                is_vip=True,
                age_days=100,
            ),
            BALANCE_CARD_FILENAME,
        ),
        (
            await build_vip_success_message(
                actor_name="Alice",
                result=VipPurchaseResult(new_balance=10_000, cost=VIP_PURCHASE_COST),
            ),
            VIP_CARD_FILENAME,
        ),
        (await build_vip_already_message(actor_name="Alice"), VIP_CARD_FILENAME),
        (
            await build_transfer_message(
                amount=1_000,
                sender=party_a,
                receiver=party_b,
                result=TransferResult(
                    sender_balance=500, receiver_balance=1_450, received_amount=950, tax_amount=50
                ),
            ),
            TRANSFER_CARD_FILENAME,
        ),
        (
            await build_casino_message(
                snapshot=CasinoLedgerSnapshot(
                    balance=5_000, total_earned=9_000, total_spent=4_000, updated_at=now
                )
            ),
            CASINO_CARD_FILENAME,
        ),
        (
            await build_pocat_message(name="破貓", balance=100, total_earned=200, total_spent=100),
            POCAT_CARD_FILENAME,
        ),
        (
            await build_central_bank_status_message(
                status=CentralBankStatus(
                    participant_count=1,
                    total_positive_user_balance=1_000,
                    outstanding_principal=100,
                    available_credit=4_999_900,
                    ledger_balance=5,
                )
            ),
            CENTRAL_BANK_STATUS_CARD_FILENAME,
        ),
        (
            await build_credit_status_message(
                viewer_name="Alice", contracts=[contract], viewer_id=1
            ),
            CREDIT_STATUS_CARD_FILENAME,
        ),
        (
            await build_loan_approved_message(
                kind="credit",
                result=LoanProposalAcceptResult(
                    contract=contract, borrower_balance=1_500, lender_balance=5_000
                ),
                approver_name="Bob",
                approver_mention="<@2>",
            ),
            loan_note_filename(status="approved"),
        ),
        (
            await build_loan_closed_message(
                kind="central_bank",
                status="rejected",
                title="央行借款已拒絕",
                heading="管理員已拒絕這筆借款申請",
                borrower_name="Alice",
                lender_name="中央銀行",
                amount=1_000,
                monthly_rate_bps=300,
                actor_name="Banker",
                actor_mention="<@99>",
                actor_label="處理人",
            ),
            loan_note_filename(status="rejected"),
        ),
        (
            await build_leaderboard_message(
                rows=[LeaderboardEntry(user_id=1, name="Alice", balance=1_000)],
                avatar_fetcher=None,
            ),
            "economy_leaderboard.png",
        ),
        (
            await build_loss_leaderboard_message(
                rows=[LossLeaderboardEntry(user_id=1, name="Alice", loss_amount=500)],
                avatar_fetcher=None,
            ),
            "economy_loss_leaderboard.png",
        ),
    ]

    for message, expected_filename in messages:
        assert "accent_color" not in message.container.to_dict()
        assert len(message.attachments) == 1
        assert message.attachments[0].filename == expected_filename
        _assert_valid_png(data=message.attachments[0].data)
        assert [item.url for item in extract_component_media(components=[message.container])] == [
            f"attachment://{expected_filename}"
        ]
        _assert_v2_limits(container=message.container)


async def test_pure_v2_semantic_cards_have_accent_and_no_attachments() -> None:
    """Pure semantic cards carry a status accent color and zero PNG attachments."""
    error = build_error_message(title="轉帳失敗", description="不能轉給自己")
    vip_short = build_vip_insufficient_message(
        actor_name="Alice", avatar_url="", balance_now=1_000, on_table=True
    )
    for message in (error, vip_short):
        assert "accent_color" in message.container.to_dict()
        assert message.attachments == ()
        _assert_v2_limits(container=message.container)


async def test_edit_response_message_replaces_attachments_with_stopped_static_view() -> None:
    """Terminal loan edits clear stale attachments, attach the stamped PNG, and stop the view."""
    interaction = FakeInteraction(user=FakeUser(user_id=1, name="alice"))
    closed = await build_loan_closed_message(
        kind="credit",
        status="canceled",
        title="信貸申請已取消",
        heading="發起者已取消這筆申請",
        borrower_name="Alice",
        lender_name="Bob",
        amount=500,
        monthly_rate_bps=100,
    )

    await edit_response_message(interaction=as_interaction(fake=interaction), message=closed)

    assert len(interaction.edits) == 1
    edit = interaction.edits[0]
    assert isinstance(edit["view"], StaticContainerView)
    assert edit["view"].is_finished()
    assert edit["attachments"] == []
    assert [file.filename for file in edit["files"]] == [loan_note_filename(status="canceled")]

    payload = timeout_edit_payload(message=closed)
    assert isinstance(payload["view"], StaticContainerView)
    assert payload["view"].is_finished()
    assert payload["attachments"] == []
    assert [file.filename for file in payload["files"]] == [loan_note_filename(status="canceled")]


async def test_edit_public_message_rewinds_files_before_message_fallback() -> None:
    """If editing through an interaction fails after reading a file, fallback rewinds it."""
    raw = _solid_png()
    buf = BytesIO(raw)
    interaction = FakeInteraction(user=FakeUser(user_id=1, name="alice"))
    message = FakeDiscordMessage()

    async def consume_then_fail(**payload: object) -> None:
        files = payload.get("files")
        if isinstance(files, list):
            for item in files:
                if isinstance(item, File):
                    item.fp.read()
        raise make_server_error()

    interaction.edit_original_message = consume_then_fail  # type: ignore[method-assign]

    await edit_public_message(
        message=as_message(fake=message),
        interaction=as_interaction(fake=interaction),
        payload={"files": [File(fp=buf, filename="stamped.png")]},
    )

    assert len(message.edits) == 1
    fallback_file = message.edits[0]["files"][0]
    assert fallback_file.fp.tell() == 0
    assert fallback_file.fp.read() == raw
