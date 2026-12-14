"""Discord surface abstraction separating gateway message replies from `/ask` interactions.

`TurnSurface` encapsulates message sending, overflow follow-ups, history loading, reactions, and
guild/DM identity across both paths. Progress reactions are no-ops on `/ask`; `hint` queues
dropped-media emojis for `take_hints` instead. `send_or_unparented` handles the deleted-target
fallback, accepting fresh-file factories or rewinding seekable `nextcord.File` payloads on retry.
"""

from typing import Any, Literal
from datetime import datetime
from collections.abc import Callable

import logfire
from nextcord import (
    File,
    Embed,
    Message,
    DMChannel,
    ClientUser,
    Interaction,
    HTTPException,
    AllowedMentions,
)
from pydantic import Field, BaseModel, ConfigDict, PrivateAttr, SkipValidation
from nextcord.ui import View
from nextcord.ext import commands
from nextcord.enums import InteractionContextType
from nextcord.utils import utcnow

from discordbot.utils.reactions import ReactionStatusChain, update_reaction
from discordbot.typings.timeouts import INTERACTION_DELIVERY_MARGIN_SECONDS
from discordbot.utils.discord_errors import is_reply_target_gone
from discordbot.cogs.gen_reply.ask_message import build_ask_message

TurnSurfaceKind = Literal["gateway", "ask", "scheduled"]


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


# Discord caps user-installed app follow-up POSTs at 5 per interaction outside bot guilds;
# editing the original response or existing follow-ups is uncapped.
INTERACTION_FOLLOWUP_LIMIT = 5

# Explicit message for /ask TimeoutError so extract_friendly_error avoids an empty code block.
WINDOW_EXPIRED_NOTICE = (
    "This took longer than Discord keeps a slash command open, "
    "so there was nowhere left to deliver it."
)


def _payload(  # noqa: PLR0913 -- mirrors Discord send/edit payload fields
    content: str | None,
    embed: Embed | None,
    file: File | None,
    files: list[File] | None,
    allowed_mentions: AllowedMentions | None,
    view: View | None = None,
) -> dict[str, Any]:
    """Drops every unset argument, so nothing hands Discord a None it reads as "clear this"."""
    given = {
        "content": content,
        "embed": embed,
        "file": file,
        "files": files,
        "allowed_mentions": allowed_mentions,
        "view": view,
    }
    return {key: value for key, value in given.items() if value is not None}


class TurnSurface(BaseModel):
    """One turn's Discord surface: how it answers, what it can read, and where it is."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    message: SkipValidation[Message] = Field(
        ...,
        description=(
            "The turn's source message, real on the gateway path and synthesized on `/ask`."
        ),
    )
    interaction: SkipValidation[Interaction[commands.Bot] | None] = Field(
        default=None, description="The `/ask` invocation, or None for a gateway message."
    )
    guild_id: int | None = Field(
        default=None,
        description=(
            "The guild this conversation is happening in, even where `message.guild` is None."
        ),
    )
    is_direct_message: bool = Field(
        default=False, description="Whether this is a 1:1 DM between the author and the bot."
    )
    scheduled_trigger: ScheduledTurnTrigger | None = Field(
        default=None,
        description="Scheduled-task metadata when this turn was triggered by the background scheduler.",
    )

    # First /ask send edits the deferred response; later sends consume follow-up slots.
    _original_consumed: bool = PrivateAttr(default=False)
    _followups_spent: int = PrivateAttr(default=0)
    _hints: list[str] = PrivateAttr(default_factory=list)

    @property
    def is_scheduled(self) -> bool:
        """Returns whether this turn was triggered by the background scheduler."""
        return self.scheduled_trigger is not None

    @property
    def kind(self) -> TurnSurfaceKind:
        """Returns the normalized surface category (`gateway`, `ask`, or `scheduled`)."""
        if self.interaction is not None:
            return "ask"
        if self.scheduled_trigger is not None:
            return "scheduled"
        return "gateway"

    def answer_capacity(self, has_landed_reply: bool) -> int | None:
        """Returns how many messages one answer may occupy on this surface, or None when unbounded.

        Counts the remaining interaction follow-up POSTs plus one for the original response when it
        has not been consumed yet or when `has_landed_reply` is already occupying it.

        Args:
            has_landed_reply (bool): Whether the current answer has already created its parent
                reply message.
        """
        if self.interaction is None:
            return None
        remaining = max(0, INTERACTION_FOLLOWUP_LIMIT - self._followups_spent)
        if has_landed_reply or not self._original_consumed:
            return remaining + 1
        return remaining

    def delivery_budget_seconds(self) -> float | None:
        """Returns seconds remaining to produce a deliverable before the surface expires, or None.

        Returns None on the gateway path. On `/ask`, returns time until `interaction.expires_at`
        minus `INTERACTION_DELIVERY_MARGIN_SECONDS`, clamped to `0.0`. Assumes the interaction is
        deferred.
        """
        if self.interaction is None:
            return None
        remaining = (self.interaction.expires_at - utcnow()).total_seconds()
        return max(0.0, remaining - INTERACTION_DELIVERY_MARGIN_SECONDS)

    @classmethod
    def for_message(cls, message: Message) -> "TurnSurface":
        """Returns a gateway `TurnSurface` for `message`.

        Args:
            message (Message): Triggering gateway message.
        """
        return cls(
            message=message,
            guild_id=message.guild.id if message.guild else None,
            is_direct_message=message.guild is None and isinstance(message.channel, DMChannel),
        )

    @classmethod
    def for_interaction(
        cls, interaction: Interaction[commands.Bot], question: str
    ) -> "TurnSurface":
        """Returns an `/ask` `TurnSurface` backed by `interaction` and a synthesized source message.

        Only `InteractionContextType.bot_dm` counts as a 1:1 DM; `private_channel` also covers
        group DMs and other users' DMs, which share the same `PartialMessageable` channel type.

        Args:
            interaction (Interaction[commands.Bot]): Deferred `/ask` slash-command interaction.
            question (str): User prompt text passed to `/ask`.

        Raises:
            RuntimeError: `interaction` has no channel or no user.
        """
        return cls(
            message=build_ask_message(interaction=interaction, question=question),
            interaction=interaction,
            guild_id=interaction.guild_id,
            is_direct_message=interaction.context is InteractionContextType.bot_dm,
        )

    @classmethod
    def for_scheduled(
        cls,
        message: Message,
        trigger: ScheduledTurnTrigger,
        guild_id: int | None,
        is_direct_message: bool,
    ) -> "TurnSurface":
        """Returns a scheduler-triggered `TurnSurface` backed by a synthesized source message.

        Args:
            message (Message): Synthesized source message carrying the real channel and author.
            trigger (ScheduledTurnTrigger): Trigger metadata for `Current Turn Context`.
            guild_id (int | None): Guild ID where the task fires, or None in a 1:1 DM.
            is_direct_message (bool): Whether the target channel is a 1:1 DM with the task owner.
        """
        return cls(
            message=message,
            guild_id=guild_id,
            is_direct_message=is_direct_message,
            scheduled_trigger=trigger,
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
        embed: Embed | None = None,
        file: File | None = None,
        files: list[File] | None = None,
        allowed_mentions: AllowedMentions | None = None,
        view: View | None = None,
    ) -> Message:
        """Returns the sent message, replying on gateway, posting unparented on scheduled, or editing/following up on `/ask`.

        Args:
            content (str | None): Message text content.
            embed (Embed | None): Single embed to attach.
            file (File | None): Single file attachment.
            files (list[File] | None): Multiple file attachments.
            allowed_mentions (AllowedMentions | None): Mention policy for the send.
            view (View | None): Optional component view to attach.
        """
        payload = _payload(
            content=content,
            embed=embed,
            file=file,
            files=files,
            allowed_mentions=self._effective_allowed_mentions(allowed_mentions=allowed_mentions),
            view=view,
        )
        if self.is_scheduled:
            return await self.message.channel.send(**payload)
        if self.interaction is None:
            return await self.message.reply(**payload)
        if not self._original_consumed:
            sent = await self.interaction.edit_original_message(**payload)
            self._original_consumed = True
            return sent
        sent = await self.interaction.followup.send(**payload, wait=True)
        self._followups_spent += 1
        return sent

    async def send_unparented(  # noqa: PLR0913 -- mirrors Discord send fields
        self,
        content: str | None = None,
        embed: Embed | None = None,
        file: File | None = None,
        files: list[File] | None = None,
        allowed_mentions: AllowedMentions | None = None,
        view: View | None = None,
    ) -> Message:
        """Returns a message sent to the channel without a reply reference when the source was deleted.

        On `/ask`, delegates to `send`.

        Args:
            content (str | None): Message text content.
            embed (Embed | None): Single embed to attach.
            file (File | None): Single file attachment.
            files (list[File] | None): Multiple file attachments.
            allowed_mentions (AllowedMentions | None): Mention policy for the send.
            view (View | None): Optional component view to attach.
        """
        payload = _payload(
            content=content,
            embed=embed,
            file=file,
            files=files,
            allowed_mentions=self._effective_allowed_mentions(allowed_mentions=allowed_mentions),
            view=view,
        )
        if self.interaction is not None:
            return await self.send(**payload)
        return await self.message.channel.send(**payload)

    async def send_or_unparented(  # noqa: PLR0913 -- mirrors Discord send fields plus fallback log
        self,
        content: str | None = None,
        embed: Embed | None = None,
        file: Callable[[], File] | None = None,
        files: Callable[[], list[File] | None] | None = None,
        allowed_mentions: AllowedMentions | None = None,
        view: View | None = None,
        unparented_log: str | None = None,
    ) -> Message:
        """Sends a reply, falling back to an unparented channel send when the source was deleted.

        `file` and `files` take zero-argument factories because `nextcord` closes `File` handles
        in `send`'s `finally` block before raising, so retries require fresh handles.

        Args:
            content (str | None): Message text content.
            embed (Embed | None): Single embed to attach.
            file (Callable[[], File] | None): Zero-argument factory for a single file attachment.
            files (Callable[[], list[File] | None] | None): Zero-argument factory for multiple file
                attachments.
            allowed_mentions (AllowedMentions | None): Mention policy for the send.
            view (View | None): Optional component view to attach.
            unparented_log (str | None): Optional info log emitted when falling back unparented.
        """
        try:
            return await self.send(
                content=content,
                embed=embed,
                file=file() if file is not None else None,
                files=files() if files is not None else None,
                allowed_mentions=allowed_mentions,
                view=view,
            )
        except HTTPException as exc:
            if self.interaction is not None or not is_reply_target_gone(error=exc):
                raise
            if unparented_log:
                logfire.info(unparented_log, message_id=self.message.id)
            return await self.send_unparented(
                content=content,
                embed=embed,
                file=file() if file is not None else None,
                files=files() if files is not None else None,
                allowed_mentions=allowed_mentions,
                view=view,
            )

    async def follow_up(
        self,
        previous: Message,
        content: str,
        allowed_mentions: AllowedMentions | None = None,
        view: View | None = None,
    ) -> Message:
        """Returns the message sent as the next overflow chunk after `previous`.

        Replies to `previous` on the gateway path, and sends an interaction follow-up on `/ask`
        where `previous.channel` is a `PartialMessageable` the bot cannot post into directly.

        Args:
            previous (Message): Preceding chunk's message.
            content (str): Text content for this overflow chunk.
            allowed_mentions (AllowedMentions | None): Mention policy for the send.
            view (View | None): Optional component view to attach.
        """
        payload = _payload(
            content=content,
            embed=None,
            file=None,
            files=None,
            allowed_mentions=self._effective_allowed_mentions(allowed_mentions=allowed_mentions),
            view=view,
        )
        if self.interaction is None:
            return await previous.reply(**payload)
        sent = await self.interaction.followup.send(**payload, wait=True)
        self._followups_spent += 1
        return sent

    async def fetch_history(self, limit: int) -> list[Message]:
        """Returns up to `limit` conversation messages before this turn, oldest first.

        Reads channel history on the gateway path, and returns an empty list on `/ask`.

        Args:
            limit (int): Maximum number of historical messages to return.
        """
        if self.interaction is not None:
            return []
        # Fetch newest first and reverse: oldest_first=True reverses each 100-message page.
        history = [m async for m in self.message.channel.history(limit=limit, before=self.message)]
        history.reverse()
        return history

    def status_chain(self, bot_user: ClientUser | None) -> ReactionStatusChain:
        """Returns the turn's status-reaction chain, enabled only on real gateway messages.

        Args:
            bot_user (ClientUser | None): The bot's own user for removing prior status reactions.
        """
        return ReactionStatusChain(
            message=self.message, bot_user=bot_user, enabled=self.kind == "gateway"
        )

    async def mark(self, emoji: str) -> None:
        """Adds a status or provenance reaction `emoji` to `message` on the gateway path.

        No-op on `/ask` and scheduled turns, where the synthesized message does not exist on Discord.

        Args:
            emoji (str): Reaction emoji to add.
        """
        if self.kind != "gateway":
            return
        await update_reaction(message=self.message, bot_user=None, emoji=emoji)

    async def hint(self, emoji: str) -> None:
        """Records a best-effort dropped-media hint `emoji` as a reaction or queued `/ask` subtext.

        Reacts on `message` on the gateway path, queues `emoji` for `take_hints` on `/ask`, and
        no-ops on scheduled turns where no source message exists.

        Args:
            emoji (str): Hint emoji to record.
        """
        if self.is_scheduled:
            return
        if self.interaction is None:
            await update_reaction(message=self.message, bot_user=None, emoji=emoji)
            return
        if emoji not in self._hints:
            self._hints.append(emoji)

    def take_hints(self) -> list[str]:
        """Returns and clears the queued `/ask` failure-hint emojis."""
        hints = list(self._hints)
        self._hints.clear()
        return hints
