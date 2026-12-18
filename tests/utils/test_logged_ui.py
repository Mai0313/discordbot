"""A failing button, select, modal or view timeout reaches `./data/logs` instead of stderr.

Each test drives nextcord's own dispatch (`_scheduled_task`, `_dispatch_timeout`), which is what
decides where the raise goes, so a callback called directly would prove nothing here.
"""

from typing import Any, cast
import asyncio
import sqlite3

import pytest
import nextcord
from nextcord import ButtonStyle, Interaction
from sqlalchemy import select
from nextcord.ui import View, Button
from nextcord.ext import commands
from sqlalchemy.exc import OperationalError

from discordbot.utils.ai_ban import AccessDenialRow, record_user_restriction
from discordbot.utils.logged_ui import LoggedView
from discordbot.cogs.memory.views import MemoryPagesView
from discordbot.cogs.economy.views import CreditLoanDecisionView
from discordbot.utils.sqlite_config import open_reply_session
from discordbot.cogs.games.interactions import GameView
from discordbot.cogs.games.dragon_gate_views import DragonGateView, DragonGateBetModal

from tests.helpers.casting import as_message, as_interaction, make_not_found
from tests.helpers.discord_mocks import FakeUser, FakeInteraction, FakeDiscordMessage
from tests.helpers.logfire_capture import capture_logs


async def test_a_failing_memory_page_press_is_logged(monkeypatch: pytest.MonkeyPatch) -> None:
    """A page turn whose edit Discord refused leaves a line naming the control and the user."""
    logged = capture_logs(monkeypatch=monkeypatch, level="error")
    view = MemoryPagesView(pages=["一", "二"], footer_text="footer", title="title")
    button = cast("Button[Any]", view.next_page)
    message = FakeDiscordMessage()
    interaction = FakeInteraction(user=FakeUser(user_id=7), message=message)
    error = make_not_found()

    async def refused(**_kwargs: object) -> None:
        """Stands in for Discord refusing the page edit."""
        raise error

    monkeypatch.setattr(target=interaction.response, name="edit_message", value=refused)
    await view._scheduled_task(item=button, interaction=as_interaction(fake=interaction))

    assert len(logged) == 1
    _message, fields = logged[0]
    assert fields["view"] == "MemoryPagesView"
    assert fields["custom_id"] == button.custom_id
    assert fields["user_id"] == 7
    assert fields["message_id"] == message.id
    assert fields["_exc_info"] is error


async def test_a_failing_loan_decision_is_logged(monkeypatch: pytest.MonkeyPatch) -> None:
    """A cancel whose ledger write failed after the defer is no longer silent anywhere."""
    logged = capture_logs(monkeypatch=monkeypatch, level="error")
    error = OperationalError("cancel", None, sqlite3.OperationalError("database is locked"))

    async def locked(**_kwargs: object) -> None:
        """Stands in for the ledger write losing its lock."""
        raise error

    monkeypatch.setattr("discordbot.cogs.economy.views.cancel_loan_proposal", locked)
    view = CreditLoanDecisionView(proposal_id=42, lender_id=2, creator_id=1)
    button = cast("Button[Any]", view.cancel)
    interaction = FakeInteraction(user=FakeUser(user_id=1))
    await view._scheduled_task(item=button, interaction=as_interaction(fake=interaction))

    assert interaction.response.deferred
    assert len(logged) == 1
    _message, fields = logged[0]
    assert fields["view"] == "CreditLoanDecisionView"
    assert fields["custom_id"] == button.custom_id
    assert fields["_exc_info"] is error


async def test_a_failing_custom_bet_submit_is_logged(monkeypatch: pytest.MonkeyPatch) -> None:
    """A custom bet that raised past the table's own catches is logged by the modal."""
    logged = capture_logs(monkeypatch=monkeypatch, level="error")
    error = RuntimeError("bet failed")

    class _Table:
        async def submit_custom_bet(self, **_kwargs: object) -> None:
            """Stands in for a table whose bet raised past its own catches."""
            raise error

    modal = DragonGateBetModal(view=cast("DragonGateView", _Table()), minimum=1, maximum=10)
    interaction = FakeInteraction(user=FakeUser(user_id=8))
    interaction.data = cast("Any", {"components": []})
    await modal._scheduled_task(interaction=as_interaction(fake=interaction))

    assert len(logged) == 1
    _message, fields = logged[0]
    assert fields["modal"] == "DragonGateBetModal"
    assert fields["user_id"] == 8
    assert fields["_exc_info"] is error


class _ProbeGameView(GameView):
    interaction_failure_log = "Probe game control failed"
    notice_failure_log = "Probe game notice failed"

    @nextcord.ui.button(label="probe", style=ButtonStyle.secondary)
    async def press(
        self, _button: Button["_ProbeGameView"], _interaction: Interaction[commands.Bot]
    ) -> None:
        """Raises the way a game control's unexpected failure does."""
        raise RuntimeError("probe")


async def test_a_game_view_keeps_its_own_failure_line(monkeypatch: pytest.MonkeyPatch) -> None:
    """A game names the line its failing control logs, as it did before the shared base."""
    logged = capture_logs(monkeypatch=monkeypatch, level="error")
    view = _ProbeGameView()
    button = cast("Button[Any]", view.press)
    await view._scheduled_task(
        item=button, interaction=as_interaction(fake=FakeInteraction(user=FakeUser(user_id=9)))
    )

    assert [message for message, _fields in logged] == ["Probe game control failed"]
    assert logged[0][1]["item_label"] == "probe"


async def _run_dispatched_timeout(view: View) -> None:
    """Fires nextcord's own timeout dispatch and waits out the task it hands `on_timeout` to."""
    view._dispatch_timeout()
    (timeout,) = [
        task
        for task in asyncio.all_tasks()
        if task.get_name() == f"discord-ui-view-timeout-{view.id}"
    ]
    await timeout


async def test_a_failing_loan_timeout_is_logged(monkeypatch: pytest.MonkeyPatch) -> None:
    """An expiry whose ledger write failed leaves a line naming the view and its message."""
    logged = capture_logs(monkeypatch=monkeypatch, level="error")
    error = OperationalError("reject", None, sqlite3.OperationalError("database is locked"))

    async def locked(**_kwargs: object) -> None:
        """Stands in for the ledger write losing its lock."""
        raise error

    monkeypatch.setattr("discordbot.cogs.economy.views.reject_expired_loan_proposal", locked)
    view = CreditLoanDecisionView(proposal_id=42, lender_id=2, creator_id=1)
    message = FakeDiscordMessage()
    view.message = as_message(fake=message)
    await _run_dispatched_timeout(view=view)

    assert len(logged) == 1
    _message, fields = logged[0]
    assert fields["view"] == "CreditLoanDecisionView"
    assert fields["message_id"] == message.id
    assert fields["_exc_info"] is error


class _CustomCheckView(LoggedView):
    """Subclass overriding `interaction_check` (mirroring game views) to verify ban pre-emption."""

    def __init__(self) -> None:
        super().__init__(timeout=None)
        self.subclass_check_calls = 0
        self.callback_calls = 0

    async def interaction_check(self, interaction: Interaction[commands.Bot]) -> bool:
        del interaction
        self.subclass_check_calls += 1
        return True

    @nextcord.ui.button(label="go", custom_id="probe:go", style=ButtonStyle.primary)
    async def go(
        self, _button: Button["_CustomCheckView"], interaction: Interaction[commands.Bot]
    ) -> None:
        self.callback_calls += 1
        await interaction.response.send_message(content="ok", ephemeral=True)


async def test_logged_view_and_modal_block_banned_users_and_allow_cooldown() -> None:
    """`LoggedView` (including `interaction_check` overrides) and `LoggedModal` block bans only."""
    await record_user_restriction(
        target_user_id=6101, kind="ban", source="operator", reason="全站封鎖", expires_at=None
    )
    await record_user_restriction(
        target_user_id=6102, kind="cooldown", source="operator", reason="只停 AI", expires_at=None
    )

    # 1. Plain LoggedView (MemoryPagesView) blocks banned user ephemerally before button runs.
    pages_view = MemoryPagesView(pages=["一", "二"], footer_text="footer", title="title")
    next_btn = cast("Button[Any]", pages_view.next_page)
    banned_page_interaction = FakeInteraction(
        user=FakeUser(user_id=6101, name="banned"),
        message=FakeDiscordMessage(message_id=8001),
        custom_id=next_btn.custom_id,
    )
    await pages_view._scheduled_task(
        item=next_btn, interaction=as_interaction(fake=banned_page_interaction)
    )
    assert banned_page_interaction.response.edited == []
    assert len(banned_page_interaction.response.sent) == 1
    assert banned_page_interaction.response.sent[0]["ephemeral"] is True
    assert "全站封鎖" in str(banned_page_interaction.response.sent[0]["content"])

    # 2. Subclass overriding `interaction_check`: banned user rejected BEFORE subclass check runs.
    custom_view = _CustomCheckView()
    go_btn = cast("Button[Any]", custom_view.go)
    banned_custom = FakeInteraction(
        user=FakeUser(user_id=6101, name="banned"),
        message=FakeDiscordMessage(message_id=8002),
        custom_id="probe:go",
    )
    await custom_view._scheduled_task(item=go_btn, interaction=as_interaction(fake=banned_custom))
    assert custom_view.subclass_check_calls == 0
    assert custom_view.callback_calls == 0
    assert len(banned_custom.response.sent) == 1
    assert banned_custom.response.sent[0]["ephemeral"] is True

    # Cooled-down user passes both LoggedView and subclass `interaction_check`.
    cd_custom = FakeInteraction(
        user=FakeUser(user_id=6102, name="cooled"),
        message=FakeDiscordMessage(message_id=8003),
        custom_id="probe:go",
    )
    await custom_view._scheduled_task(item=go_btn, interaction=as_interaction(fake=cd_custom))
    assert custom_view.subclass_check_calls == 1
    assert custom_view.callback_calls == 1
    assert cd_custom.response.sent[0]["content"] == "ok"

    # 3. LoggedModal (DragonGateBetModal) blocks banned user before submit callback runs; cooldown passes.
    submit_calls: list[int] = []

    class _Table:
        async def submit_custom_bet(
            self, interaction: Interaction[commands.Bot], **_kwargs: object
        ) -> None:
            assert interaction.user is not None
            submit_calls.append(interaction.user.id)

    modal = DragonGateBetModal(view=cast("DragonGateView", _Table()), minimum=1, maximum=10)
    banned_modal = FakeInteraction(user=FakeUser(user_id=6101, name="banned"), interaction_id=8004)
    banned_modal.data = cast("Any", {"components": []})
    await modal._scheduled_task(interaction=as_interaction(fake=banned_modal))
    assert submit_calls == []
    assert len(banned_modal.response.sent) == 1
    assert banned_modal.response.sent[0]["ephemeral"] is True
    assert "全站封鎖" in str(banned_modal.response.sent[0]["content"])

    cd_modal = FakeInteraction(user=FakeUser(user_id=6102, name="cooled"), interaction_id=8005)
    cd_modal.data = cast("Any", {"components": []})
    await modal._scheduled_task(interaction=as_interaction(fake=cd_modal))
    assert submit_calls == [6102]

    async with open_reply_session() as session:
        denials = list(
            (await session.execute(select(AccessDenialRow).order_by(AccessDenialRow.id))).scalars()
        )
    assert [(row.user_id, row.surface, row.notice_sent, row.content) for row in denials] == [
        (6101, "ui_component", "ephemeral", f"MemoryPagesView:{next_btn.custom_id}"),
        (6101, "ui_component", "ephemeral", "_CustomCheckView:probe:go"),
        (6101, "modal_submit", "ephemeral", "DragonGateBetModal"),
    ]
