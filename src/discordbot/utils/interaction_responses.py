"""Shared ephemeral notice helper for interaction callbacks."""

import logfire
from nextcord import Interaction
from nextcord.ext import commands


async def send_ephemeral_notice(
    interaction: Interaction[commands.Bot], content: str, log_message: str
) -> None:
    """Sends an ephemeral interaction notice with response/followup fallback.

    Args:
        interaction (Interaction[commands.Bot]): Interaction to notify.
        content (str): Notice text shown to the caller.
        log_message (str): Warning log message if Discord refuses the notice.
    """
    try:
        if interaction.response.is_done():
            await interaction.followup.send(content=content, ephemeral=True)
            return
        await interaction.response.send_message(content=content, ephemeral=True)
    # Broad on purpose: the notice is advisory, and every way Discord can refuse it (an expired
    # token, an already-answered response, a transient HTTP error) must leave the caller's own
    # flow running, whether that is an interaction check or a button callback.
    except Exception as exc:
        logfire.warn(
            log_message,
            user_id=interaction.user.id if interaction.user is not None else None,
            channel_id=interaction.channel_id,
            error_type=type(exc).__name__,
            _exc_info=exc,
        )
