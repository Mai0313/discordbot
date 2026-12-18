"""`nextcord.ui.View` and `Modal` subclasses enforcing bot-wide bans and logging failures.

`nextcord` routes view/modal errors to `on_error` (defaulting to `sys.stderr`) and runs
`on_timeout` as an unawaited task; both bypass `DiscordBot.on_error` and `./data/logs`. Every
subclass also rejects bot-banned users ephemerally before any control or modal submit runs.
"""

from typing import Any, Self, ClassVar
from functools import wraps
from collections.abc import Mapping, Callable, Coroutine

import logfire
from nextcord import Interaction
from nextcord.ui import Item, View, Modal
from nextcord.ext import commands

from discordbot.utils.ai_ban import reject_banned_interaction


def _component_audit_label(view: "LoggedView", interaction: Interaction[Any]) -> str:
    """Returns a concise audit label combining the view class name and component `custom_id`."""
    view_name = type(view).__name__
    data = interaction.data
    custom_id = data.get("custom_id") if isinstance(data, Mapping) else None
    if isinstance(custom_id, str) and custom_id:
        return f"{view_name}:{custom_id}"
    return view_name


async def _reject_banned_view_interaction(
    view: "LoggedView", interaction: Interaction[Any]
) -> bool:
    """Blocks a bot-banned user's component press ephemerally, returning True when blocked."""
    return await reject_banned_interaction(
        interaction=interaction,
        surface="ui_component",
        log_event="ui component blocked banned user",
        source_message_id=getattr(interaction.message, "id", None) or interaction.id,
        content=_component_audit_label(view=view, interaction=interaction),
    )


class LoggedView(View):
    """A view that blocks bot-banned users and logs failing controls or timeouts."""

    interaction_failure_log: ClassVar[str] = "View control failed"

    def __init_subclass__(cls) -> None:
        """Wraps subclass `on_timeout` for logging and `interaction_check` for bot-wide bans."""
        super().__init_subclass__()
        if "on_timeout" in vars(cls):
            cls.on_timeout = _logging_timeout(on_timeout=cls.on_timeout)
        if "interaction_check" in vars(cls):
            # Reassigning a same-class `def` attribute to a `@wraps` closure trips ty's method-type check.
            cls.interaction_check = _ban_checked_interaction_check(  # ty: ignore[invalid-assignment]
                interaction_check=cls.interaction_check
            )

    async def interaction_check(self, interaction: Interaction[commands.Bot]) -> bool:
        """Rejects bot-banned users ephemerally before any control callback runs.

        Args:
            interaction (Interaction[commands.Bot]): Component interaction targeting this view.
        """
        return not await _reject_banned_view_interaction(view=self, interaction=interaction)

    async def on_error(
        self, error: Exception, item: Item[Self], interaction: Interaction[commands.Bot]
    ) -> None:
        """Logs a control's failure instead of letting nextcord only print it to stderr.

        Args:
            error (Exception): Exception raised by the control or `interaction_check`.
            item (Item[Self]): Control that raised `error`.
            interaction (Interaction[commands.Bot]): Interaction that triggered the control.
        """
        logfire.error(
            self.interaction_failure_log,
            view=type(self).__name__,
            custom_id=getattr(item, "custom_id", None),
            item_label=getattr(item, "label", None),
            user_id=getattr(interaction.user, "id", None),
            message_id=getattr(interaction.message, "id", None),
            error_type=type(error).__name__,
            _exc_info=error,
        )


def _logging_timeout(
    on_timeout: Callable[[LoggedView], Coroutine[None, None, None]],
) -> Callable[[LoggedView], Coroutine[None, None, None]]:
    """Returns `on_timeout` logging whatever escapes it instead of raising it."""

    @wraps(wrapped=on_timeout)
    async def logged(view: LoggedView) -> None:
        # Broad on purpose: nothing awaits the task nextcord runs this in, so whatever escapes
        # here would reach only asyncio's stderr print.
        try:
            await on_timeout(view)
        except Exception as error:
            logfire.error(
                "View timeout failed",
                view=type(view).__name__,
                message_id=getattr(getattr(view, "message", None), "id", None),
                error_type=type(error).__name__,
                _exc_info=error,
            )

    return logged


def _ban_checked_interaction_check(
    interaction_check: Callable[
        [LoggedView, Interaction[commands.Bot]], Coroutine[Any, Any, bool]
    ],
) -> Callable[[LoggedView, Interaction[commands.Bot]], Coroutine[Any, Any, bool]]:
    """Returns `interaction_check` rejecting bot-banned users before subclass checks run."""

    @wraps(wrapped=interaction_check)
    async def checked(view: LoggedView, interaction: Interaction[commands.Bot]) -> bool:
        if await _reject_banned_view_interaction(view=view, interaction=interaction):
            return False
        return await interaction_check(view, interaction)

    return checked


class LoggedModal(Modal):
    """A modal that blocks bot-banned users and logs failing submits."""

    def __init_subclass__(cls) -> None:
        """Wraps subclass `callback` so bot-banned users are refused before modal handling runs."""
        super().__init_subclass__()
        if "callback" in vars(cls):
            cls.callback = _ban_checked_modal_callback(callback=cls.callback)

    async def on_error(self, error: Exception, interaction: Interaction[commands.Bot]) -> None:
        """Logs a submit's failure instead of letting nextcord only print it to stderr.

        Args:
            error (Exception): Exception raised by `callback`.
            interaction (Interaction[commands.Bot]): Interaction that submitted the modal.
        """
        logfire.error(
            "Modal submit failed",
            modal=type(self).__name__,
            user_id=getattr(interaction.user, "id", None),
            message_id=getattr(interaction.message, "id", None),
            error_type=type(error).__name__,
            _exc_info=error,
        )


def _ban_checked_modal_callback(
    callback: Callable[[LoggedModal, Interaction[commands.Bot]], Coroutine[Any, Any, object]],
) -> Callable[[LoggedModal, Interaction[commands.Bot]], Coroutine[Any, Any, object]]:
    """Returns `callback` rejecting bot-banned users ephemerally before modal handling runs."""

    @wraps(wrapped=callback)
    async def checked(modal: LoggedModal, interaction: Interaction[commands.Bot]) -> object:
        if await reject_banned_interaction(
            interaction=interaction,
            surface="modal_submit",
            log_event="modal submit blocked banned user",
            source_message_id=getattr(interaction.message, "id", None) or interaction.id,
            content=type(modal).__name__,
        ):
            return None
        return await callback(modal, interaction)

    return checked
