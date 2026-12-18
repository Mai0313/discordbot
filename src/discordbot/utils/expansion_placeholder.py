"""Persisted reply placeholders and restart resumption for link auto-expansions.

Claims a reply slot under the source link immediately, persists it in `pending_expansion`
(`data/database/reply.db`), and edits the finished card onto it. Undelivered placeholders are
deleted on failure; rows left by a restart are resumed on `on_ready` via
`resume_expansion_placeholders`.
"""

from typing import TYPE_CHECKING, Final, Protocol, cast
from datetime import datetime
from collections.abc import Sequence

import logfire
from nextcord import (
    File,
    Message,
    NotFound,
    Forbidden,
    MessageFlags,
    HTTPException,
    AllowedMentions,
)
from pydantic import Field, BaseModel, ConfigDict, SkipValidation
from sqlalchemy import Text, Index, Integer, DateTime, delete, select
from nextcord.ext import commands
from sqlalchemy.orm import Mapped, DeclarativeBase, mapped_column
from nextcord.components import Component, TextDisplay

from discordbot.typings.emojis import DONE_EMOJI, FAILED_EMOJI, LinkSourceName
from discordbot.utils.timezone import as_taipei as _as_taipei
from discordbot.utils.timezone import database_now as _database_now
from discordbot.utils.logged_ui import LoggedView
from discordbot.utils.reactions import update_reaction
from discordbot.utils.sqlite_config import open_reply_session
from discordbot.utils.discord_errors import is_reply_target_gone, report_discord_failure

if TYPE_CHECKING:
    from nextcord.types.components import ActionRow as ActionRowPayload

# Shared auto-expansion reaction outcomes (independent of reply-turn marks):
# WORKING: in progress; DONE: card delivered; RETRY_LATER: transient fetch/timeout failure;
# UNREADABLE: gone, private, or over Discord limits; FAILED: unexpected bot error.
EXPANSION_WORKING_EMOJI: Final[str] = "🔗"
EXPANSION_DONE_EMOJI: Final[str] = DONE_EMOJI
EXPANSION_RETRY_LATER_EMOJI: Final[str] = "⏱️"
EXPANSION_UNREADABLE_EMOJI: Final[str] = "⚠️"
EXPANSION_FAILED_EMOJI: Final[str] = FAILED_EMOJI


class Base(DeclarativeBase):
    """Base class for the pending-expansion model, with metadata of its own."""


class PendingExpansionRow(Base):
    """A posted placeholder not yet delivered onto or discarded.

    Attributes:
        message_id (Mapped[int]): Placeholder Discord message id (primary key).
        channel_id (Mapped[int]): Channel holding both the source and placeholder messages.
        source_message_id (Mapped[int]): Source Discord message carrying the link.
        source (Mapped[str]): Owning cog key matching `typings/emojis.py::LINK_SOURCE_EMOJIS`.
        url (Mapped[str]): Matched post URL persisted for restart resumption.
        created_at (Mapped[datetime]): Write timestamp in Asia/Taipei; sweeps oldest first.
    """

    __tablename__ = "pending_expansion"

    message_id: Mapped[int] = mapped_column(Integer, primary_key=True)
    channel_id: Mapped[int] = mapped_column(Integer, nullable=False)
    source_message_id: Mapped[int] = mapped_column(Integer, nullable=False)
    source: Mapped[str] = mapped_column(Text, nullable=False)
    url: Mapped[str] = mapped_column(Text, nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_database_now)

    __table_args__ = (Index("ix_pending_expansion_source", "source", "created_at"),)


class PendingExpansion(BaseModel):
    """One interrupted expansion, read back for the restart sweep."""

    model_config = ConfigDict(from_attributes=True)

    message_id: int = Field(..., description="The placeholder message to deliver onto or remove.")
    channel_id: int = Field(..., description="The channel holding both messages.")
    source_message_id: int = Field(..., description="The message carrying the link.")
    url: str = Field(..., description="The URL the interrupted expansion was reading.")


class ExpansionRetry(Protocol):
    """A cog's own `_expand`, called with exactly what its listener passes it."""

    async def __call__(
        self, message: Message, url: str, current_emoji: str, placeholder: "ExpansionPlaceholder"
    ) -> None:
        """Runs the expansion and reports its own failures; never raises for a bad post.

        Args:
            message (Message): The message carrying the link.
            url (str): The post to expand.
            current_emoji (str): The mark already on the message, which each outcome replaces.
            placeholder (ExpansionPlaceholder): The reply slot to deliver onto.
        """
        ...


async def _record_pending(
    placeholder: Message, source_message: Message, source: LinkSourceName, url: str
) -> None:
    """Persists a posted placeholder so a restart can find it again, best-effort."""
    try:
        async with open_reply_session() as session, session.begin():
            session.add(
                instance=PendingExpansionRow(
                    message_id=placeholder.id,
                    channel_id=placeholder.channel.id,
                    source_message_id=source_message.id,
                    source=source,
                    url=url,
                )
            )
    # Broad on purpose: best-effort bookkeeping must not abort an in-flight expansion.
    except Exception as error:
        logfire.warn(
            "Could not record a pending expansion",
            source=source,
            message_id=placeholder.id,
            error_type=type(error).__name__,
            _exc_info=error,
        )


async def _forget_pending(message_id: int) -> None:
    """Drops the row for a placeholder that is now settled, best effort."""
    try:
        async with open_reply_session() as session, session.begin():
            await session.execute(
                statement=delete(PendingExpansionRow).where(
                    PendingExpansionRow.message_id == message_id
                )
            )
    # Broad on purpose: a row that outlives its placeholder costs one resume that finds the
    # message already gone and drops the row then, which is a path this already has.
    except Exception as error:
        logfire.warn(
            "Could not clear a pending expansion",
            message_id=message_id,
            error_type=type(error).__name__,
            _exc_info=error,
        )


async def _load_pending(
    source: LinkSourceName, created_before: datetime
) -> list[PendingExpansion]:
    """Reads one cog's expansions recorded before `created_before`, oldest first."""
    async with open_reply_session() as session:
        rows = await session.scalars(
            statement=select(PendingExpansionRow)
            .where(
                PendingExpansionRow.source == source,
                # SQLite keeps the Taipei wall clock without its offset.
                PendingExpansionRow.created_at < _as_taipei(dt=created_before),
            )
            .order_by(PendingExpansionRow.created_at, PendingExpansionRow.message_id)
        )
        return [PendingExpansion.model_validate(obj=row) for row in rows]


class StaticV2View(LoggedView):
    """Non-interactive Components V2 carrier for `Message.reply` and `Message.edit`.

    `nextcord 3.2.0` serializes raw Components V2 payloads on message sends and edits through
    `View.to_components`. Setting `timeout=None` and `prevent_update=False` keeps static social
    cards out of nextcord's `ViewStore` while still satisfying `LoggedView` guards.
    """

    def __init__(self, components: Sequence[Component]) -> None:
        """Initializes the carrier with top-level Components V2 items.

        Args:
            components (Sequence[Component]): Top-level V2 components to serialize.
        """
        super().__init__(timeout=None, prevent_update=False)
        self.v2_components: tuple[Component, ...] = tuple(components)

    def to_components(self) -> "list[ActionRowPayload]":
        """Serializes held V2 components to Discord API payload dictionaries."""
        # nextcord's base View signature narrows to ActionRowPayload even though Discord accepts
        # any top-level ComponentPayload when MessageFlags.is_components_v2 is set.
        return cast("list[ActionRowPayload]", [item.to_dict() for item in self.v2_components])


class ExpansionPlaceholder(BaseModel):
    """A posted placeholder and whether the expansion has landed on it yet."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    message: SkipValidation[Message] = Field(
        ..., description="The placeholder reply the finished expansion is edited into."
    )
    delivered: bool = Field(
        default=False,
        description=(
            "Whether the expansion landed, which is what stops `discard` from removing an "
            "expansion the reader can already see."
        ),
    )

    async def deliver(
        self, components: Sequence[Component], files: list[File] | None = None
    ) -> None:
        """Edits the finished V2 expansion onto the placeholder and drops its pending row on success.

        Propagates edit errors without clearing the pending row so a restart sweep can retry.

        Args:
            components (Sequence[Component]): Top-level Components V2 items for the card.
            files (list[File] | None): Media attachments referenced by `attachment://` URLs.
        """
        view = StaticV2View(components=components)
        if files:
            await self.message.edit(
                view=view, files=files, allowed_mentions=AllowedMentions.none()
            )
        else:
            await self.message.edit(view=view, allowed_mentions=AllowedMentions.none())
        self.delivered = True
        await _forget_pending(message_id=self.message.id)

    async def discard(self) -> None:
        """Deletes an undelivered placeholder and clears its pending row, swallowing delete errors.

        No-op if `delivered` is True; safe to call in a `finally` block.
        """
        if self.delivered:
            return
        try:
            await self.message.delete()
        # Broad on purpose: the expansion has already failed and the reaction says so, so
        # nothing here can improve the outcome or is worth reaching the listener's handler.
        except Exception as error:
            logfire.debug(
                "Could not remove an expansion placeholder",
                message_id=self.message.id,
                error_type=type(error).__name__,
                _exc_info=error,
            )
        await _forget_pending(message_id=self.message.id)


async def send_expansion_placeholder(
    message: Message, text: str, source: LinkSourceName, url: str
) -> ExpansionPlaceholder | None:
    """Returns a posted placeholder replying to `message`, or None if refused or target is gone.

    Persists the placeholder in `pending_expansion` before returning.

    Args:
        message (Message): Source message carrying the link.
        text (str): Temporary placeholder line.
        source (LinkSourceName): Owning cog key from `typings/emojis.py::LINK_SOURCE_EMOJIS`.
        url (str): Post URL being expanded, stored for restart resumption.
    """
    try:
        placeholder = await message.reply(
            view=StaticV2View(components=[TextDisplay(content=text)]),
            flags=MessageFlags(is_components_v2=True),
            mention_author=False,
            allowed_mentions=AllowedMentions.none(),
        )
    except HTTPException as error:
        if not isinstance(error, Forbidden) and not is_reply_target_gone(error=error):
            raise
        if isinstance(error, NotFound | Forbidden):
            report_discord_failure(
                error=error,
                not_found_message="The message to expand is gone",
                forbidden_message="Missing permission to post an expansion placeholder",
                other_message="Failed to post an expansion placeholder",
                message_id=message.id,
                channel_id=message.channel.id,
            )
        else:
            logfire.info(
                "The message to expand is gone",
                message_id=message.id,
                channel_id=message.channel.id,
                code=error.code,
                error_type=type(error).__name__,
            )
        return None
    await _record_pending(placeholder=placeholder, source_message=message, source=source, url=url)
    return ExpansionPlaceholder(message=placeholder)


async def _resume_one(bot: commands.Bot, record: PendingExpansion, expand: ExpansionRetry) -> None:
    """Re-runs one interrupted expansion or cleans up its placeholder if channel/source is gone."""
    from discordbot.utils.message_cleanup import resolve_message_channel  # noqa: PLC0415 -- deferred so alembic -n reply does not import cleanup.db metadata

    try:
        channel = await resolve_message_channel(bot=bot, channel_id=record.channel_id)
        placeholder_message = await channel.fetch_message(record.message_id)
    # Drop row only on NotFound/Forbidden/non-fetchable channel; transient errors keep it for
    # the next restart.
    except (NotFound, Forbidden) as error:
        report_discord_failure(
            error=error,
            not_found_message=None,
            forbidden_message="Missing permission to fetch an interrupted expansion placeholder",
            other_message="Failed to fetch an interrupted expansion placeholder",
            channel_id=record.channel_id,
            message_id=record.message_id,
        )
        await _forget_pending(message_id=record.message_id)
        return
    except TypeError:
        await _forget_pending(message_id=record.message_id)
        return
    placeholder = ExpansionPlaceholder(message=placeholder_message)

    try:
        source_message = await channel.fetch_message(record.source_message_id)
    # Source link deleted while down; discard the placeholder.
    except (NotFound, Forbidden) as error:
        report_discord_failure(
            error=error,
            not_found_message=None,
            forbidden_message="Missing permission to fetch an interrupted expansion source",
            other_message="Failed to fetch an interrupted expansion source",
            channel_id=record.channel_id,
            message_id=record.source_message_id,
        )
        await placeholder.discard()
        return

    try:
        await expand(
            message=source_message,
            url=record.url,
            current_emoji=EXPANSION_WORKING_EMOJI,
            placeholder=placeholder,
        )
    # Broad on purpose: mark unexpected _expand failures on the source message before re-raising
    # so the working reaction does not remain stuck.
    except Exception:
        await update_reaction(
            message=source_message,
            bot_user=bot.user,
            emoji=EXPANSION_FAILED_EMOJI,
            previous=EXPANSION_WORKING_EMOJI,
        )
        raise
    finally:
        # Cleans up the placeholder on early returns; no-op once delivered.
        await placeholder.discard()


async def resume_expansion_placeholders(
    bot: commands.Bot, source: LinkSourceName, expand: ExpansionRetry, created_before: datetime
) -> None:
    """Resumes pending expansions for `source` recorded before `created_before`, sequentially.

    Args:
        bot (commands.Bot): Bot used to resolve channels and messages.
        source (LinkSourceName): Cog key matching `PendingExpansionRow.source`.
        expand (ExpansionRetry): Cog `_expand` callback.
        created_before (datetime): Process start timestamp; skips rows created by this process.
    """
    try:
        records = await _load_pending(source=source, created_before=created_before)
    # Broad on purpose: an unreadable table must not stop the cog from serving new links.
    except Exception as error:
        logfire.warn(
            "Could not read the interrupted expansions",
            source=source,
            error_type=type(error).__name__,
            _exc_info=error,
        )
        return

    if not records:
        return
    logfire.info("Resuming interrupted expansions", source=source, pending=len(records))
    # Sequential to avoid bursting a platform WAF on restart backlogs.
    for record in records:
        try:
            await _resume_one(bot=bot, record=record, expand=expand)
        # Broad on purpose: one failing resume must not strand the rest of the backlog; a
        # transient channel or message fetch error leaves the row for the next restart, while
        # an `expand` failure has already discarded its placeholder and row in `_resume_one`.
        except Exception as error:
            logfire.warn(
                "Could not resume an interrupted expansion",
                source=source,
                message_id=record.message_id,
                error_type=type(error).__name__,
                _exc_info=error,
            )
