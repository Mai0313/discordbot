"""`nextcord.ui.View` and `Modal` subclasses enforcing bot-wide bans and logging failures.

`nextcord` routes view/modal errors to `on_error` (defaulting to `sys.stderr`) and runs
`on_timeout` as an unawaited task; both bypass `DiscordBot.on_error` and `./data/logs`. Every
subclass also rejects bot-banned users ephemerally before any control or modal submit runs.
"""

import time
from typing import Any, Self, Final, ClassVar, cast
from functools import wraps
from collections.abc import Mapping, Callable, Iterator, Sequence, Coroutine

import logfire
from nextcord import Interaction
from pydantic import Field, BaseModel, ConfigDict
from nextcord.ui import Item, View, Modal, TextInput, StringSelect
from nextcord.ext import commands
from nextcord.utils import MISSING

from discordbot.utils.ai_ban import reject_banned_interaction

LABEL_COMPONENT_TYPE: Final[int] = 18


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


class ModalLabel(BaseModel):
    """One Discord Modal `Label` (`type: 18`) wrapping a single `TextInput` or `StringSelect`."""

    model_config = ConfigDict(frozen=True, arbitrary_types_allowed=True)

    label: str = Field(
        ..., description="Visible label heading shown above the modal control (1-45 characters)."
    )
    component: TextInput[Any] | StringSelect[Any] = Field(
        ..., description="Wrapped modal control serialized under the Label's `component` key."
    )
    description: str | None = Field(
        default=None,
        description="Optional helper text rendered beneath the label heading (up to 100 characters).",
    )
    required: bool | None = Field(
        default=None,
        description="Optional `required` flag emitted on wrapped modal `StringSelect` controls.",
    )

    def to_component_dict(self) -> dict[str, Any]:
        """Serializes this label entry to a Discord Modal `Label` (`type: 18`) payload."""
        inner = dict(self.component.to_component_dict())
        if isinstance(self.component, TextInput):
            # Inside a Label (type 18), Discord deprecates and rejects `TextInput.label`.
            inner.pop("label", None)
        elif isinstance(self.component, StringSelect):
            # Discord rejects `disabled` on modal StringSelects and accepts `required` instead.
            inner.pop("disabled", None)
            if self.required is not None:
                inner["required"] = self.required
        payload: dict[str, Any] = {
            "type": LABEL_COMPONENT_TYPE,
            "label": self.label,
            "component": inner,
        }
        if self.description is not None:
            payload["description"] = self.description
        return payload


def walk_modal_component_data(
    components: Sequence[Mapping[str, Any]],
) -> Iterator[Mapping[str, Any]]:
    """Yields submitted modal controls from both `Label` (`component`) and `ActionRow` (`components`).

    Args:
        components (Sequence[Mapping[str, Any]]): Raw `interaction.data["components"]` sequence.
    """
    for item in components:
        nested_single = item.get("component")
        if isinstance(nested_single, Mapping):
            yield from walk_modal_component_data(components=(nested_single,))
            continue
        nested_many = item.get("components")
        if isinstance(nested_many, Sequence) and not isinstance(nested_many, (str, bytes)):
            yield from walk_modal_component_data(components=nested_many)
            continue
        yield item


class ModernModal(LoggedModal):
    """A `LoggedModal` supporting Discord `Label` (`type: 18`) layouts with `StringSelect` and `TextInput`.

    `nextcord 3.2.0`'s `Modal.to_components()` only emits `ActionRow` (`type: 1`) wrappers and its
    `_walk_component_interaction_data` only traverses `"components"` (plural), raising `KeyError` on
    `Label`'s `"component"` (singular). Subclasses add controls with `add_label()` and read
    `TextInput.value` / `StringSelect.values` normally inside `callback()`.
    """

    def __init__(
        self,
        title: str,
        timeout: float | None = None,
        custom_id: str | None = None,
        auto_defer: bool = True,
    ) -> None:
        """Initializes the modal with an empty list of `Label` entries.

        Args:
            title (str): Modal dialog title (1-45 characters).
            timeout (float | None): Optional timeout in seconds before ignoring submissions.
            custom_id (str | None): Optional stable custom_id for the modal.
            auto_defer (bool): Whether to defer automatically if `callback` does not respond.
        """
        super().__init__(
            title=title,
            timeout=timeout,
            custom_id=MISSING if custom_id is None else custom_id,
            auto_defer=auto_defer,
        )
        self._labels: list[ModalLabel] = []

    def add_label(
        self,
        label: str,
        component: TextInput[Any] | StringSelect[Any],
        description: str | None = None,
        required: bool | None = None,
    ) -> Self:
        """Registers `component` wrapped in a Discord `Label` (`type: 18`) and returns `self`.

        Args:
            label (str): Label heading shown above the control (1-45 characters).
            component (TextInput[Any] | StringSelect[Any]): Modal control to wrap.
            description (str | None): Optional helper text below `label`.
            required (bool | None): Optional `required` flag for wrapped `StringSelect` controls.
        """
        self.add_item(item=component)
        self._labels.append(
            ModalLabel(
                label=label, component=component, description=description, required=required
            )
        )
        return self

    def to_components(self) -> list[Any]:
        """Serializes registered `Label` entries, or falls back to legacy `ActionRow` layout."""
        if self._labels:
            return [entry.to_component_dict() for entry in self._labels]
        return super().to_components()

    def _refresh_submitted_children(self, interaction: Interaction[Any]) -> None:
        """Populates `TextInput.value` and `StringSelect.values` from `interaction.data`."""
        data = interaction.data
        if not isinstance(data, Mapping):
            return
        raw_components = data.get("components")
        if not isinstance(raw_components, Sequence) or isinstance(raw_components, (str, bytes)):
            return
        by_custom_id: dict[str, Mapping[str, Any]] = {}
        for component_data in walk_modal_component_data(components=raw_components):
            custom_id = component_data.get("custom_id")
            if isinstance(custom_id, str):
                by_custom_id[custom_id] = component_data
        state = cast("Any", getattr(interaction, "_state", None))
        guild = getattr(interaction, "guild", None)
        for child in self.children:
            child_custom_id = getattr(child, "custom_id", None)
            if isinstance(child_custom_id, str) and child_custom_id in by_custom_id:
                child.refresh_state(cast("Any", by_custom_id[child_custom_id]), state, guild)

    async def _scheduled_task(self, interaction: Interaction[Any]) -> None:
        """Refreshes Label/ActionRow children, runs `callback`, auto-defers, and logs errors."""
        self._refresh_submitted_children(interaction=interaction)
        try:
            if self.timeout:
                # Mirror `Modal._scheduled_task`'s timeout renewal on its private expiry slot.
                setattr(self, "_Modal__timeout_expiry", time.monotonic() + self.timeout)  # noqa: B010 -- base Modal keeps timeout expiry in a name-mangled attribute
            await cast("Any", self.callback)(interaction)
            if (
                not interaction.response.is_done()
                and not interaction.is_expired()
                and self.auto_defer
            ):
                await interaction.response.defer()
        # Broad on purpose: mirrors `Modal._scheduled_task`, routing every failure into `on_error`.
        except Exception as error:
            await self.on_error(error=error, interaction=interaction)
