"""The stored memory one conversation may use, resolved in one place for every reader.

One rule holds everywhere: a conversation uses only the memory its place opens. A server opens the
shared memory plus its own, a 1:1 DM with the owner happens to open all of it, and anywhere else
opens the shared memory alone. Replies render `UsableMemory` for the model and `/memory show`
renders the same object for a person, so the command always shows what a reply there would carry.
Change what a place opens here, never in a reader.
"""

from pydantic import Field, BaseModel, ConfigDict

from discordbot.services.memory.store import (
    DM_COMPARTMENT,
    GLOBAL_COMPARTMENT,
    read_tone,
    user_scope,
    server_scope,
    guild_compartment,
    list_compartments,
    read_memory_document,
)


class RecallContext(BaseModel):
    """Where a conversation is happening, which decides the memory it may use."""

    guild_id: int | None = Field(..., description="Current guild id; None outside guilds.")
    dm_partner_id: int | None = Field(
        ...,
        description=(
            "The human user in a 1:1 DM; None in guilds and group DMs, so a group DM "
            "reads the cross-server compartment only."
        ),
    )


class UsableMemory(BaseModel):
    """The part of one scope's stored memory that a conversation may use, read on access."""

    model_config = ConfigDict(frozen=True)

    scope: str = Field(..., description="Memory scope key the memory is stored under.")
    compartments: list[str] = Field(
        ..., description="Compartments the conversation opens, in display order."
    )

    @property
    def document(self) -> str:
        """The facts of every opened compartment merged into one document, or `""`."""
        return read_memory_document(scope=self.scope, compartments=self.compartments)

    @property
    def documents_by_compartment(self) -> dict[str, str]:
        """The facts of `document`, kept apart by the compartment each is stored in.

        Each compartment is capped on its own, so this lists more than `document` once the merged
        facts pass `MEMORY_INJECTION_MAX_CHARS`; consolidation warns before a scope gets there.
        """
        return {
            compartment: read_memory_document(scope=self.scope, compartments=[compartment])
            for compartment in self.compartments
        }

    @property
    def tone(self) -> str:
        """The tone note every conversation with the owner uses, or `""`."""
        return read_tone(scope=self.scope)

    @property
    def dm_tone(self) -> str:
        """The DM-only tone note, or `""` where the DM compartment is not open."""
        return read_tone(scope=self.scope, dm=True) if DM_COMPARTMENT in self.compartments else ""


def build_recall_context(
    author_id: int, guild_id: int | None, is_direct_message: bool
) -> RecallContext:
    """Returns the memory-read context for one turn from the surface's location and DM status.

    Args:
        author_id (int): Discord user id of the user being replied to.
        guild_id (int | None): Guild id where the conversation happens, or None outside guilds.
        is_direct_message (bool): Whether the conversation is a 1:1 DM with the bot.
    """
    return RecallContext(guild_id=guild_id, dm_partner_id=author_id if is_direct_message else None)


def usable_user_memory(owner_id: int, context: RecallContext) -> UsableMemory:
    """Returns the memory about `owner_id` that a conversation in `context` may use.

    Args:
        owner_id (int): Discord user id whose memory is being read.
        context (RecallContext): Where the conversation is happening.
    """
    scope = user_scope(user_id=owner_id)
    compartments = [GLOBAL_COMPARTMENT]
    if context.dm_partner_id == owner_id:
        # Deduplicated: `list_compartments` names `global` and `dm` itself once they exist on disk.
        compartments = list(
            dict.fromkeys([GLOBAL_COMPARTMENT, *list_compartments(scope=scope), DM_COMPARTMENT])
        )
    elif context.guild_id is not None:
        compartments.append(guild_compartment(guild_id=context.guild_id))
    return UsableMemory(scope=scope, compartments=compartments)


def usable_server_memory(server_id: int) -> UsableMemory:
    """Returns the community memory of `server_id`, which only that server's conversations use.

    Args:
        server_id (int): Discord guild id whose community memory is being read.
    """
    return UsableMemory(scope=server_scope(server_id=server_id), compartments=[GLOBAL_COMPARTMENT])
