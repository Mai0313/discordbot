"""Shared helpers for status reactions on a Discord message."""

import contextlib

from nextcord import Message, ClientUser

from discordbot.utils.discord_errors import report_discord_failure


async def update_reaction(
    message: Message, bot_user: ClientUser | None, emoji: str, previous: str | None = None
) -> str:
    """Returns `emoji` after adding it to `message` and removing `previous` if present.

    Both add and remove are best-effort; `NotFound` is suppressed silently, a refused add is
    logged with its ids, and unexpected add errors are logged at `warn` so reaction bookkeeping
    never breaks the surrounding flow.

    Args:
        message (Message): The message to react on.
        bot_user (ClientUser | None): The bot's own user, used to scope the removal of `previous`.
        emoji (str): The reaction to add.
        previous (str | None): The bot's prior reaction to remove first, if any.
    """
    if previous and bot_user:
        with contextlib.suppress(Exception):
            await message.remove_reaction(emoji=previous, member=bot_user)
    try:
        await message.add_reaction(emoji=emoji)
    except Exception as exc:
        # Broad on purpose: reaction bookkeeping is best-effort and must never break the caller.
        report_discord_failure(
            error=exc,
            not_found_message=None,
            forbidden_message="Discord refused a reaction",
            other_message="Failed to add a reaction",
            message_id=message.id,
            channel_id=message.channel.id,
            emoji=emoji,
        )
    return emoji
