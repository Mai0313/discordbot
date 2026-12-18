"""Shared helpers for Components V2 game view interactions."""

from typing import Any, Final, Unpack, ClassVar, TypedDict, cast
from collections.abc import Mapping, Sequence

from nextcord import Message, Interaction, MessageFlags
from nextcord.ui import Item, View, Button
from nextcord.ext import commands
from nextcord.components import (
    Section,
    ActionRow,
    Component,
    Container,
    Thumbnail,
    TextDisplay,
    UnfurledMedia,
    resolve_component,
)

from discordbot.utils.logged_ui import LoggedView
from discordbot.typings.timeouts import GAME_FINAL_EDIT_TIMEOUT_SECONDS
from discordbot.utils.discord_embeds import utf16_length
from discordbot.utils.message_cleanup import (
    PressBoundView,
    edit_or_report,
    track_public_message,
    schedule_public_message_delete,
)
from discordbot.utils.interaction_responses import send_ephemeral_notice

DISCORD_V2_TEXT_TOTAL_LIMIT: Final[int] = 4_000
DISCORD_V2_MAX_COMPONENTS: Final[int] = 40


class _FinalRenderFailureFields(TypedDict, total=False):
    """Extra logfire fields attached when a table's final render fails."""

    channel_id: int
    message_id: int
    players: int
    reason: str


def count_v2_components(components: Sequence[Mapping[str, Any]]) -> int:
    """Returns the total Discord component count across a serialized Components V2 payload.

    Counts every node recursively, including nested `"components"` lists and `Section`
    `"accessory"` items, matching Discord's 40-component per-message limit.

    Args:
        components (Sequence[Mapping[str, Any]]): Serialized top-level component dicts.
    """
    total = 0
    for component in components:
        total += 1
        accessory = component.get("accessory")
        if isinstance(accessory, Mapping):
            total += count_v2_components(components=(accessory,))
        children = component.get("components")
        if isinstance(children, Sequence) and not isinstance(children, (str, bytes)):
            total += count_v2_components(components=children)
    return total


def container_text_utf16_length(container: Container) -> int:
    """Returns total UTF-16 code units across every `TextDisplay` inside `container`.

    Args:
        container (Container): Components V2 container to measure.
    """

    def _measure(components: Sequence[Component]) -> int:
        length = 0
        for component in components:
            if isinstance(component, TextDisplay):
                length += utf16_length(value=component.content)
            elif isinstance(component, (Section, Container)):
                length += _measure(components=component.components)
        return length

    return _measure(components=container.components)


def build_header_component(text: str, avatar_url: str | None) -> Component:
    """Builds a `Section` with a thumbnail accessory when `avatar_url` exists, else `TextDisplay`.

    Args:
        text (str): Markdown text placed inside the header `TextDisplay`.
        avatar_url (str | None): Optional avatar image URL for the `Thumbnail` accessory.
    """
    text_display = TextDisplay(content=text)
    if avatar_url:
        return Section(
            accessory=Thumbnail(media=UnfurledMedia(url=avatar_url)), components=[text_display]
        )
    return text_display


class StaticContainerView(LoggedView):
    """A stopped view wrapping a non-interactive V2 `Container` for message edits.

    `nextcord 3.2.0`'s `Message.edit` and `WebhookMessage.edit` only serialize components through
    `view.to_components()`, so terminal V2 renders pass a stopped `StaticContainerView` that
    renders the final container without registering anything in `ViewStore`.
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


class GameView(PressBoundView):
    """Failure logging, private notices, V2 rendering, and button disabling for game views.

    Attributes:
        interaction_failure_log (ClassVar[str]): Log message when a control callback raises.
        notice_failure_log (ClassVar[str]): Log message when Discord refuses a private notice.
    """

    interaction_failure_log: ClassVar[str]
    notice_failure_log: ClassVar[str]

    async def _send_notice(self, interaction: Interaction[commands.Bot], content: str) -> None:
        """Defers `interaction` if needed, records it, and sends an ephemeral notice."""
        if not interaction.response.is_done():
            await interaction.response.defer()
        self.keep_press(interaction=interaction)
        await send_ephemeral_notice(
            interaction=interaction, content=content, log_message=self.notice_failure_log
        )

    def _disable_buttons(self) -> None:
        """Disables every button currently attached to the view."""
        for child in self.children:
            if isinstance(child, Button):
                child.disabled = True

    def build_action_rows(self) -> list[ActionRow]:
        """Groups attached interactive items by row into V2 `ActionRow` components."""
        if not self.children:
            return []
        return [
            cast("ActionRow", resolve_component(cast("Any", row)))
            for row in super().to_components()
        ]

    def build_container(self) -> Container | None:
        """Returns the Components V2 `Container` representing this view, or None for plain rows."""
        return None

    def to_components(self) -> list[Any]:
        """Serializes `build_container()` when implemented, else falls back to standard rows."""
        container = self.build_container()
        if container is None:
            return super().to_components()
        return [container.to_dict()]


def table_edit_kwargs(view: View) -> dict[str, Any]:
    """Returns the shared edit payload for a Components V2 game table render.

    Args:
        view (View): Active V2 `GameView` or stopped `StaticContainerView` to render.
    """
    return {"view": view}


def set_view_item_visible(view: View, item: Item[View], visible: bool) -> None:
    """Adds or removes `item` on `view` without recreating the component.

    Args:
        view (View): Target view to mutate.
        item (Item[View]): Control to show or hide.
        visible (bool): Whether `item` should be present in `view.children`.
    """
    if visible and item not in view.children:
        view.add_item(item=item)
    elif not visible and item in view.children:
        view.remove_item(item=item)


async def send_v2_ephemeral_response(
    interaction: Interaction[commands.Bot], container: Container
) -> None:
    """Sends an ephemeral Components V2 `Container` as the initial interaction response.

    Args:
        interaction (Interaction[commands.Bot]): Interaction to respond to.
        container (Container): Ephemeral V2 container to send.
    """
    await interaction.response.send_message(
        components=[container],
        flags=MessageFlags(is_components_v2=True, ephemeral=True),
        ephemeral=True,
    )


async def send_v2_private_followup(
    interaction: Interaction[commands.Bot], container: Container
) -> None:
    """Sends an ephemeral Components V2 `Container` as an interaction followup.

    Args:
        interaction (Interaction[commands.Bot]): Deferred interaction to follow up on.
        container (Container): Ephemeral V2 container to send.
    """
    await interaction.followup.send(  # ty: ignore[no-matching-overload] -- nextcord 3.2.0 Webhook.send overloads omit components
        components=[container],
        flags=MessageFlags(is_components_v2=True, ephemeral=True),
        ephemeral=True,
    )


async def send_v2_expiring_followup(
    interaction: Interaction[commands.Bot], container: Container
) -> None:
    """Sends a public Components V2 `Container` followup and schedules its deletion.

    Args:
        interaction (Interaction[commands.Bot]): Deferred interaction to follow up on.
        container (Container): Public V2 container to send.
    """
    message = await interaction.followup.send(  # ty: ignore[no-matching-overload] -- nextcord 3.2.0 Webhook.send overloads omit components
        components=[container], flags=MessageFlags(is_components_v2=True), wait=True
    )
    user_name = interaction.user.name if interaction.user is not None else None
    schedule_public_message_delete(message=message, user_name=user_name)


async def send_tracked_v2_view_followup(
    interaction: Interaction[commands.Bot], view: PressBoundView, user_name: str | None = None
) -> None:
    """Sends a public Components V2 view followup, binds `view.message`, and tracks cleanup.

    Args:
        interaction (Interaction[commands.Bot]): Deferred interaction to follow up on.
        view (PressBoundView): Components V2 view whose `to_components()` renders its container.
        user_name (str | None): Account name recorded for cleanup logs.
    """
    message = await interaction.followup.send(
        view=view, flags=MessageFlags(is_components_v2=True), wait=True
    )
    view.message = message
    resolved_user = (
        user_name
        if user_name is not None
        else (interaction.user.name if interaction.user is not None else None)
    )
    await track_public_message(message=message, user_name=resolved_user)


async def publish_final_table(
    message: Message,
    container: Container,
    user_name: str,
    game_name: str,
    interaction: Interaction[commands.Bot] | None,
    **failure_fields: Unpack[_FinalRenderFailureFields],
) -> bool:
    """Returns whether the settled table's final V2 container rendered, and schedules deletion.

    `interaction` is the press that settled the table or, on a timeout, the last press
    acknowledged on it; the render and the deletion both go through it while its token lives
    (`edit_or_report`). Never raises: render failures are logged with `failure_fields` and
    deletion is scheduled regardless.

    Args:
        message (Message): Public table message to edit and schedule for deletion.
        container (Container): Final settled Components V2 table container.
        user_name (str): Account name of the table owner for cleanup tracking.
        game_name (str): Game label used in failure logs.
        interaction (Interaction[commands.Bot] | None): Press whose token drives the edit and
            deletion while alive.
        **failure_fields (Unpack[_FinalRenderFailureFields]): Structured fields attached to
            render-failure warnings.
    """
    fields: dict[str, object] = {"message_id": message.id, **failure_fields}
    final_view = StaticContainerView(container=container)
    landed = await edit_or_report(
        message=message,
        interaction=interaction,
        payload=table_edit_kwargs(view=final_view),
        not_found_message=f"{game_name} table message gone before final edit",
        forbidden_message=(
            f"Discord refused the {game_name} final table edit; settled round never rendered"
        ),
        other_message=f"{game_name} final table edit failed; settled round never rendered",
        timeout_seconds=GAME_FINAL_EDIT_TIMEOUT_SECONDS,
        **fields,
    )
    schedule_public_message_delete(message=message, user_name=user_name, interaction=interaction)
    return landed
