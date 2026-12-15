"""Tests for the shared "is this message addressed to the bot" predicate."""

from types import SimpleNamespace
from typing import TYPE_CHECKING, cast

from discordbot.utils.mentions import (
    has_bot_mention,
    bot_mention_pattern,
    is_addressed_to_bot,
    bot_managed_role_ids,
)

from tests.helpers.casting import as_message
from tests.helpers.discord_mocks import FakeUser

if TYPE_CHECKING:
    from nextcord import Guild, ClientUser

BOT = cast("ClientUser", SimpleNamespace(id=999))


def _guild_with_roles() -> "Guild":
    """Returns a guild stub holding this bot's managed role, another bot's role, and normal roles."""
    return cast(
        "Guild",
        SimpleNamespace(
            id=1,
            roles=[
                SimpleNamespace(id=501, mentionable=False, tags=SimpleNamespace(bot_id=999)),
                SimpleNamespace(id=502, mentionable=False, tags=SimpleNamespace(bot_id=888)),
                SimpleNamespace(id=503, mentionable=True, tags=None),
                SimpleNamespace(id=504, mentionable=True, tags=SimpleNamespace(bot_id=None)),
            ],
        ),
    )


def test_bot_managed_role_ids_returns_only_this_bots_managed_roles() -> None:
    """Only roles tagged with this bot's own `bot_id` count as its managed roles."""
    guild = _guild_with_roles()
    assert bot_managed_role_ids(guild=guild, bot_user=BOT) == (501,)
    assert bot_managed_role_ids(guild=None, bot_user=BOT) == ()
    assert bot_managed_role_ids(guild=guild, bot_user=None) == ()
    assert bot_managed_role_ids(guild=cast("Guild", SimpleNamespace(id=1)), bot_user=BOT) == ()


def test_bot_mention_pattern_matches_user_and_managed_role_ids() -> None:
    """Pattern matches user mentions and `<@&role_id>` for every supplied managed role id."""
    pattern = bot_mention_pattern(bot_id=999, role_ids=(501, 502))
    assert pattern.search(string="hi <@999>") is not None
    assert pattern.search(string="hi <@!999>") is not None
    assert pattern.search(string="hi <@&501>") is not None
    assert pattern.search(string="hi <@&502>") is not None
    assert pattern.search(string="hi <@&503>") is None
    assert pattern.search(string="hi <@501>") is None
    assert pattern.search(string="hi <@&999>") is None


def test_has_bot_mention_matches_both_mention_forms() -> None:
    """Both `<@id>` and the legacy nickname form `<@!id>` count as a mention."""
    assert has_bot_mention(content="hey <@999> hi", bot_user=BOT) is True
    assert has_bot_mention(content="hey <@!999> hi", bot_user=BOT) is True


def test_has_bot_mention_matches_managed_role_ids() -> None:
    """Managed role ids passed to `has_bot_mention` match `<@&role_id>` in raw content."""
    assert has_bot_mention(content="hey <@&501> hi", bot_user=BOT, role_ids=(501,)) is True
    assert has_bot_mention(content="hey <@&502> hi", bot_user=BOT, role_ids=(501,)) is False
    assert has_bot_mention(content="hey <@&501> hi", bot_user=None, role_ids=(501,)) is False


def test_has_bot_mention_ignores_another_user() -> None:
    """A mention of somebody else is not a mention of the bot."""
    assert has_bot_mention(content="hey <@111> hi", bot_user=BOT) is False


def test_has_bot_mention_without_bot_user() -> None:
    """Before the gateway connects there is no bot user, so nothing can match."""
    assert has_bot_mention(content="hey <@999>", bot_user=None) is False


def test_is_addressed_to_bot_treats_every_dm_as_addressed() -> None:
    """A DM reaches the reply pipeline without a mention, so it counts as addressed."""
    message = SimpleNamespace(guild=None, content="no mention here", author=FakeUser())
    assert is_addressed_to_bot(message=as_message(fake=message), bot_user=BOT) is True


def test_is_addressed_to_bot_needs_a_mention_in_a_guild() -> None:
    """In a guild without `.roles`, only an explicit user mention counts."""
    guild = SimpleNamespace(id=1)
    plain = SimpleNamespace(guild=guild, content="just a link", author=FakeUser())
    mentioned = SimpleNamespace(guild=guild, content="<@999> look", author=FakeUser())
    role_text = SimpleNamespace(guild=guild, content="<@&501> look", author=FakeUser())
    assert is_addressed_to_bot(message=as_message(fake=plain), bot_user=BOT) is False
    assert is_addressed_to_bot(message=as_message(fake=mentioned), bot_user=BOT) is True
    assert is_addressed_to_bot(message=as_message(fake=role_text), bot_user=BOT) is False


def test_is_addressed_to_bot_matches_own_managed_role_only() -> None:
    """Bot's own unmentionable managed role triggers even with empty `role_mentions`; other roles do not."""
    guild = _guild_with_roles()
    own_role = SimpleNamespace(
        guild=guild, content="<@&501> hi", author=FakeUser(), role_mentions=[]
    )
    other_bot_role = SimpleNamespace(
        guild=guild, content="<@&502> hi", author=FakeUser(), role_mentions=[]
    )
    ordinary_role = SimpleNamespace(
        guild=guild, content="<@&503> hi", author=FakeUser(), role_mentions=[]
    )
    plain_reply = SimpleNamespace(
        guild=guild, content="follow-up", author=FakeUser(), mentions=[BOT], role_mentions=[]
    )
    assert is_addressed_to_bot(message=as_message(fake=own_role), bot_user=BOT) is True
    assert is_addressed_to_bot(message=as_message(fake=other_bot_role), bot_user=BOT) is False
    assert is_addressed_to_bot(message=as_message(fake=ordinary_role), bot_user=BOT) is False
    assert is_addressed_to_bot(message=as_message(fake=plain_reply), bot_user=BOT) is False
