"""Builds `nextcord.Message` objects from a `/ask` interaction.

Synthesized `/ask` messages carry two deliberate omissions:

- `message.guild` is always `None` (even inside a guild); guild context comes from `TurnSurface`.
- `message.mentions` is always empty, since Discord does not resolve mentions inside command
  options, so a `<@id>` typed into the question never widens the memory allowlist.
"""

from typing import TYPE_CHECKING, Any, cast

from nextcord import Message, Interaction, PartialMessageable
from nextcord.ext import commands

if TYPE_CHECKING:
    from nextcord.state import ConnectionState
    from nextcord.types.message import Message as MessagePayload


def _base_payload(message_id: int, channel_id: int, content: str) -> dict[str, Any]:
    """Returns the minimal payload dict `Message.__init__` reads, with optional keys omitted.

    `Message.created_at` derives from `snowflake_time(self.id)`, so `message_id` must be a real
    snowflake.
    """
    return {
        "id": str(message_id),
        "channel_id": str(channel_id),
        "content": content,
        "edited_timestamp": None,
        "type": 0,
        "pinned": False,
        "mention_everyone": False,
        "tts": False,
        "mentions": [],
        "mention_roles": [],
        "attachments": [],
        "embeds": [],
    }


def _build(
    state: "ConnectionState", channel: PartialMessageable, payload: dict[str, Any]
) -> Message:
    """Constructs the message over the connection state the interaction arrived on."""
    return Message(state=state, channel=channel, data=cast("MessagePayload", payload))


def interaction_channel(interaction: Interaction[commands.Bot]) -> PartialMessageable:
    """Returns the `PartialMessageable` channel for a `/ask` turn.

    Args:
        interaction (Interaction[commands.Bot]): Invocation whose channel is resolved.

    Raises:
        RuntimeError: The interaction names no channel.
    """
    channel = interaction.channel
    if isinstance(channel, PartialMessageable):
        return channel
    if interaction.channel_id is None:
        raise RuntimeError("The interaction names no channel")
    return PartialMessageable(state=interaction._state, id=interaction.channel_id)  # noqa: SLF001 -- mirrors `Interaction.channel`, which builds its own the same way


def resolved_attachment_payloads(interaction: Interaction[commands.Bot]) -> list[dict[str, Any]]:
    """Returns the raw attachment payloads carried by `interaction.data`, if any.

    Produces raw payload dicts for `Message.__init__` rather than `nextcord.Attachment` objects.

    Args:
        interaction (Interaction[commands.Bot]): Invocation to inspect for resolved attachments.
    """
    data = interaction.data or {}
    resolved = cast("dict[str, Any]", data.get("resolved") or {})
    attachments = cast("dict[str, Any]", resolved.get("attachments") or {})
    return list(attachments.values())


def build_ask_message(interaction: Interaction[commands.Bot], question: str) -> Message:
    """Returns the synthesized `Message` the pipeline answers for one `/ask` invocation.

    Reuses the interaction's snowflake as `message.id` so `Message.created_at` reflects when the
    command ran and anchors every log record for the turn.

    Args:
        interaction (Interaction[commands.Bot]): The invocation being answered.
        question (str): The `question` option, verbatim.

    Raises:
        RuntimeError: The interaction names no channel or no user.
    """
    channel = interaction_channel(interaction=interaction)
    user = interaction.user
    if user is None:
        raise RuntimeError("The interaction names no user")
    payload = _base_payload(message_id=interaction.id, channel_id=channel.id, content=question)
    payload["attachments"] = resolved_attachment_payloads(interaction=interaction)
    message = _build(
        state=interaction._state,  # noqa: SLF001 -- the connection state the interaction arrived on
        channel=channel,
        payload=payload,
    )
    # Assigned rather than rendered into the payload: `interaction.user` is the real Member
    # nextcord already built, so the server nickname every identity line renders survives.
    message.author = user
    return message
