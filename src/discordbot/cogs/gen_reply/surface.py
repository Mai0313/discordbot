"""Discord surface abstraction separating gateway message replies from scheduled turns.

`TurnSurface` encapsulates message sending, overflow follow-ups, history loading, reactions, and
guild/DM identity across both paths. Progress reactions are no-ops on scheduled turns.
`send_or_unparented` handles the deleted-target fallback, accepting fresh-file factories or
rewinding seekable `nextcord.File` payloads on retry.
"""

from typing import Any, Literal
from datetime import datetime
from collections.abc import Callable, Awaitable

import logfire
from nextcord import File, Message, DMChannel, MessageFlags, HTTPException, AllowedMentions
from pydantic import Field, BaseModel, ConfigDict, SkipValidation
from nextcord.ui import View

from discordbot.utils.timezone import database_now
from discordbot.utils.reactions import update_reaction
from discordbot.utils.discord_errors import is_reply_target_gone

TurnSurfaceKind = Literal["gateway", "scheduled"]


class ScheduledTurnTrigger(BaseModel):
    """Metadata describing the scheduled task that triggered a proactive QA turn."""

    model_config = ConfigDict(frozen=True)

    task_id: int = Field(..., description="Primary key of the triggered `scheduled_task` row.")
    owner_id: int = Field(..., description="Discord user ID who owns the scheduled task.")
    schedule_summary: str = Field(
        ..., description="Concise English description of the task's timing specification."
    )
    scheduled_for: datetime = Field(
        ..., description="Originally scheduled Asia/Taipei execution timestamp for this firing."
    )
    delayed: bool = Field(
        default=False,
        description=(
            "True when a one-shot task fired late during downtime recovery and the model should "
            "briefly note the delay."
        ),
    )


def _payload(  # noqa: PLR0913 -- mirrors Discord send/edit payload fields
    content: str | None,
    file: File | None,
    files: list[File] | None,
    allowed_mentions: AllowedMentions | None,
    view: View | None = None,
    flags: MessageFlags | None = None,
) -> dict[str, Any]:
    """Drops every unset argument, so nothing hands Discord a None it reads as "clear this"."""
    given = {
        "content": content,
        "file": file,
        "files": files,
        "allowed_mentions": allowed_mentions,
        "view": view,
        "flags": flags,
    }
    return {key: value for key, value in given.items() if value is not None}


def extract_guild_member_count(guild: object) -> int | None:
    """Returns Discord's cached member count for `guild`, or None when unavailable.

    Args:
        guild (object): Discord guild object (or None / minimal stub).
    """
    raw = getattr(guild, "member_count", None)
    if isinstance(raw, int) and not isinstance(raw, bool) and raw > 0:
        return raw
    return None


class TurnSurface(BaseModel):
    """One turn's Discord surface: how it answers, what it can read, and where it is."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    message: SkipValidation[Message] = Field(
        ...,
        description=(
            "The turn's source message, real on gateway turns and synthesized on scheduled turns."
        ),
    )
    guild_id: int | None = Field(
        default=None,
        description=(
            "The guild this conversation is happening in, even where `message.guild` is None."
        ),
    )
    guild_member_count: int | None = Field(
        default=None,
        description=(
            "Total Discord server member count (including bots) from the cached guild, "
            "or None in DMs or when unavailable."
        ),
    )
    is_direct_message: bool = Field(
        default=False, description="Whether this is a 1:1 DM between the author and the bot."
    )
    scheduled_trigger: ScheduledTurnTrigger | None = Field(
        default=None,
        description="Scheduled-task metadata when this turn was triggered by the background scheduler.",
    )
    claim_delivery: SkipValidation[Callable[[], Awaitable[bool]] | None] = Field(
        default=None,
        description=(
            "Waits for the scheduled time, then returns whether the finished answer may still "
            "post; None posts it as soon as it is ready."
        ),
    )

    @property
    def is_scheduled(self) -> bool:
        """Returns whether this turn was triggered by the background scheduler."""
        return self.scheduled_trigger is not None

    @property
    def is_ahead_of_schedule(self) -> bool:
        """Returns whether this is a scheduled turn whose time has not come yet."""
        return (
            self.scheduled_trigger is not None
            and database_now() < self.scheduled_trigger.scheduled_for
        )

    @property
    def kind(self) -> TurnSurfaceKind:
        """Returns the normalized surface category (`gateway` or `scheduled`)."""
        if self.scheduled_trigger is not None:
            return "scheduled"
        return "gateway"

    @classmethod
    def for_message(cls, message: Message) -> "TurnSurface":
        """Returns a gateway `TurnSurface` for `message`.

        Args:
            message (Message): Triggering gateway message.
        """
        return cls(
            message=message,
            guild_id=message.guild.id if message.guild else None,
            guild_member_count=extract_guild_member_count(guild=message.guild),
            is_direct_message=message.guild is None and isinstance(message.channel, DMChannel),
        )

    @classmethod
    def for_scheduled(  # noqa: PLR0913 -- one argument per field a scheduled turn sets
        cls,
        message: Message,
        trigger: ScheduledTurnTrigger,
        guild_id: int | None,
        is_direct_message: bool,
        guild_member_count: int | None = None,
        claim_delivery: Callable[[], Awaitable[bool]] | None = None,
    ) -> "TurnSurface":
        """Returns a scheduler-triggered `TurnSurface` backed by a synthesized source message.

        Args:
            message (Message): Synthesized source message carrying the real channel and author.
            trigger (ScheduledTurnTrigger): Trigger metadata for `Current Turn Context`.
            guild_id (int | None): Guild ID where the task fires, or None in a 1:1 DM.
            is_direct_message (bool): Whether the target channel is a 1:1 DM with the task owner.
            guild_member_count (int | None): Cached Discord server member count (including bots),
                falling back to `message.guild.member_count` when omitted on a guild turn.
            claim_delivery (Callable[[], Awaitable[bool]] | None): Gate awaited before the answer
                posts; see the field.
        """
        resolved_member_count: int | None = None
        if guild_id is not None:
            if (
                isinstance(guild_member_count, int)
                and not isinstance(guild_member_count, bool)
                and guild_member_count > 0
            ):
                resolved_member_count = guild_member_count
            elif guild_member_count is None:
                resolved_member_count = extract_guild_member_count(
                    guild=getattr(message, "guild", None)
                )
        return cls(
            message=message,
            guild_id=guild_id,
            guild_member_count=resolved_member_count,
            is_direct_message=is_direct_message,
            scheduled_trigger=trigger,
            claim_delivery=claim_delivery,
        )

    def _effective_allowed_mentions(
        self, allowed_mentions: AllowedMentions | None
    ) -> AllowedMentions | None:
        """Restricts scheduled sends to user mentions only so `@everyone`/roles cannot fire."""
        if allowed_mentions is not None or not self.is_scheduled:
            return allowed_mentions
        return AllowedMentions(everyone=False, roles=False, users=True)

    async def send(  # noqa: PLR0913 -- mirrors Discord send/edit fields
        self,
        content: str | None = None,
        file: File | None = None,
        files: list[File] | None = None,
        allowed_mentions: AllowedMentions | None = None,
        view: View | None = None,
        flags: MessageFlags | None = None,
    ) -> Message:
        """Returns the sent message, replying on gateway or posting unparented on scheduled turns.

        Args:
            content (str | None): Message text content.
            file (File | None): Single file attachment.
            files (list[File] | None): Multiple file attachments.
            allowed_mentions (AllowedMentions | None): Mention policy for the send.
            view (View | None): Optional component view to attach.
            flags (MessageFlags | None): Optional Discord message flags (e.g. `is_components_v2`).
        """
        payload = _payload(
            content=content,
            file=file,
            files=files,
            allowed_mentions=self._effective_allowed_mentions(allowed_mentions=allowed_mentions),
            view=view,
            flags=flags,
        )
        if self.is_scheduled:
            return await self.message.channel.send(**payload)
        return await self.message.reply(**payload)

    async def send_unparented(  # noqa: PLR0913 -- mirrors Discord send fields
        self,
        content: str | None = None,
        file: File | None = None,
        files: list[File] | None = None,
        allowed_mentions: AllowedMentions | None = None,
        view: View | None = None,
        flags: MessageFlags | None = None,
    ) -> Message:
        """Returns a message sent to the channel without a reply reference when the source was deleted.

        Args:
            content (str | None): Message text content.
            file (File | None): Single file attachment.
            files (list[File] | None): Multiple file attachments.
            allowed_mentions (AllowedMentions | None): Mention policy for the send.
            view (View | None): Optional component view to attach.
            flags (MessageFlags | None): Optional Discord message flags (e.g. `is_components_v2`).
        """
        payload = _payload(
            content=content,
            file=file,
            files=files,
            allowed_mentions=self._effective_allowed_mentions(allowed_mentions=allowed_mentions),
            view=view,
            flags=flags,
        )
        return await self.message.channel.send(**payload)

    async def send_or_unparented(  # noqa: PLR0913 -- mirrors Discord send fields plus fallback log
        self,
        content: str | None = None,
        file: Callable[[], File] | None = None,
        files: Callable[[], list[File] | None] | None = None,
        allowed_mentions: AllowedMentions | None = None,
        view: View | None = None,
        flags: MessageFlags | None = None,
        unparented_log: str | None = None,
    ) -> Message:
        """Sends a reply, falling back to an unparented channel send when the source was deleted.

        `file` and `files` take zero-argument factories because `nextcord` closes `File` handles
        in `send`'s `finally` block before raising, so retries require fresh handles.

        Args:
            content (str | None): Message text content.
            file (Callable[[], File] | None): Zero-argument factory for a single file attachment.
            files (Callable[[], list[File] | None] | None): Zero-argument factory for multiple file
                attachments.
            allowed_mentions (AllowedMentions | None): Mention policy for the send.
            view (View | None): Optional component view to attach.
            flags (MessageFlags | None): Optional Discord message flags (e.g. `is_components_v2`).
            unparented_log (str | None): Optional info log emitted when falling back unparented.
        """
        try:
            return await self.send(
                content=content,
                file=file() if file is not None else None,
                files=files() if files is not None else None,
                allowed_mentions=allowed_mentions,
                view=view,
                flags=flags,
            )
        except HTTPException as exc:
            if not is_reply_target_gone(error=exc):
                raise
            if unparented_log:
                logfire.info(unparented_log, message_id=self.message.id)
            return await self.send_unparented(
                content=content,
                file=file() if file is not None else None,
                files=files() if files is not None else None,
                allowed_mentions=allowed_mentions,
                view=view,
                flags=flags,
            )

    async def follow_up(
        self,
        previous: Message,
        content: str | None = None,
        allowed_mentions: AllowedMentions | None = None,
        view: View | None = None,
        flags: MessageFlags | None = None,
    ) -> Message:
        """Returns the message sent as the next overflow chunk after `previous`.

        Args:
            previous (Message): Preceding chunk's message.
            content (str | None): Text content for this overflow chunk (None for Components V2).
            allowed_mentions (AllowedMentions | None): Mention policy for the send.
            view (View | None): Optional component view to attach.
            flags (MessageFlags | None): Optional Discord message flags (e.g. `is_components_v2`).
        """
        payload = _payload(
            content=content,
            file=None,
            files=None,
            allowed_mentions=self._effective_allowed_mentions(allowed_mentions=allowed_mentions),
            view=view,
            flags=flags,
        )
        return await previous.reply(**payload)

    async def fetch_history(self, limit: int) -> list[Message]:
        """Returns up to `limit` conversation messages before this turn, oldest first.

        Args:
            limit (int): Maximum number of historical messages to return.
        """
        # Fetch newest first and reverse: oldest_first=True reverses each 100-message page.
        history = [m async for m in self.message.channel.history(limit=limit, before=self.message)]
        history.reverse()
        return history

    async def mark(self, emoji: str) -> None:
        """Adds a status or provenance reaction `emoji` to `message` on the gateway path.

        No-op on scheduled turns, where the synthesized message does not exist on Discord.

        Args:
            emoji (str): Reaction emoji to add.
        """
        if self.kind != "gateway":
            return
        await update_reaction(message=self.message, bot_user=None, emoji=emoji)
