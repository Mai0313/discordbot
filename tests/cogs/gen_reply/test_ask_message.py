"""Tests for the message `/ask` synthesizes from its interaction."""

from tests.helpers.ask_interaction import (
    _CAT_PNG,
    CHANNEL_ID,
    ASK_SNOWFLAKE,
    _ask_message,
    _interaction,
)


def test_the_synthesized_message_is_the_invocation_itself() -> None:
    """Id, author and text all come off the interaction, and no guild comes off the cache."""
    interaction = _interaction()

    message = _ask_message(interaction=interaction)

    assert message.id == ASK_SNOWFLAKE
    assert message.created_at.year == 2026
    assert message.author is interaction.user
    assert message.content == "在幹嘛"
    assert message.channel.id == CHANNEL_ID
    # Every one of these is read by the pipeline and every one is unset unless the payload
    # carries its key, because `Message` has `__slots__` and no defaults.
    assert message.guild is None
    assert message.mentions == []
    assert message.role_mentions == []
    assert message.attachments == []
    assert message.reference is None


def test_an_attached_file_reaches_the_message() -> None:
    """The option's payload is read back out of the interaction, not off the bound object."""
    interaction = _interaction()
    interaction.data = {"resolved": {"attachments": {"9": _CAT_PNG}}}

    message = _ask_message(interaction=interaction)

    assert [attachment.filename for attachment in message.attachments] == ["cat.png"]
