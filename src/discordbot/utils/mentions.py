"""Bot-addressing predicates shared by the reply pipeline and link-expansion cogs.

A message is addressed to the bot when it is a DM or explicitly mentions the bot (or its managed
integration role) in raw text. Expansion cogs use this predicate in reverse so a link is either
expanded or answered, not both; the check is intentionally coarser than `gen_reply`'s full routing
guards.
"""

import re
from collections.abc import Collection

from nextcord import Guild, Message, ClientUser


def bot_managed_role_ids(guild: Guild | None, bot_user: ClientUser | None) -> tuple[int, ...]:
    """Returns the ids of managed integration roles in `guild` belonging to `bot_user`.

    Resolves from `guild.roles` rather than `message.role_mentions` because Discord creates a bot's
    managed role with `mentionable = False`, leaving `message.role_mentions` empty when a non-admin
    member types `<@&role_id>`.

    Args:
        guild (Guild | None): Guild whose roles are inspected, or None in DMs.
        bot_user (ClientUser | None): Bot user, or None before gateway connect.
    """
    if guild is None or bot_user is None:
        return ()
    roles = getattr(guild, "roles", None)
    if not roles:
        return ()
    return tuple(
        role.id
        for role in roles
        if (tags := getattr(role, "tags", None)) is not None
        and getattr(tags, "bot_id", None) == bot_user.id
    )


def bot_mention_pattern(bot_id: int, role_ids: Collection[int] = ()) -> re.Pattern[str]:
    """Returns the compiled pattern matching `<@id>`, `<@!id>`, and managed `<@&role_id>` mentions.

    Args:
        bot_id (int): The bot's own user id.
        role_ids (Collection[int]): Managed integration role ids owned by the bot in the guild.
    """
    alternatives = [rf"<@!?{re.escape(pattern=str(bot_id))}>"]
    alternatives.extend(rf"<@&{re.escape(pattern=str(role_id))}>" for role_id in role_ids)
    return re.compile(pattern="|".join(alternatives))


def has_bot_mention(
    content: str, bot_user: ClientUser | None, role_ids: Collection[int] = ()
) -> bool:
    """Returns whether `content` explicitly mentions `bot_user` or one of its managed `role_ids`.

    Inspects raw content rather than `message.mentions` (which includes reply notifications to the
    bot's own messages) or `message.role_mentions` (which omits unmentionable managed bot roles).

    Args:
        content (str): Raw message content.
        bot_user (ClientUser | None): Bot user, or None before gateway connect.
        role_ids (Collection[int]): Managed integration role ids owned by the bot in the guild.
    """
    if bot_user is None:
        return False
    return (
        bot_mention_pattern(bot_id=bot_user.id, role_ids=role_ids).search(string=content)
        is not None
    )


def is_addressed_to_bot(message: Message, bot_user: ClientUser | None) -> bool:
    """Returns whether the reply pipeline will treat `message` as directed at `bot_user`.

    A DM needs no mention (every DM reaches `gen_reply`), so it counts as addressed.

    Args:
        message (Message): The incoming message.
        bot_user (ClientUser | None): The bot's own user, or None before the gateway connects.
    """
    if message.guild is None:
        return True
    return has_bot_mention(
        content=message.content,
        bot_user=bot_user,
        role_ids=bot_managed_role_ids(guild=message.guild, bot_user=bot_user),
    )
