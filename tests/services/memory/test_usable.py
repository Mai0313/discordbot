"""Tests for the one rule deciding which stored memory a conversation may use."""

import pytest

from discordbot.services.memory.store import (
    DM_COMPARTMENT,
    GLOBAL_COMPARTMENT,
    user_scope,
    write_fact,
    write_tone,
    server_scope,
    guild_compartment,
)
from discordbot.services.memory.usable import (
    RecallContext,
    usable_user_memory,
    usable_server_memory,
)

from tests.helpers.user_memory import _fact
from tests.helpers.server_memory import _server_fact

_OWNER_ID = 111
_SCOPE = user_scope(user_id=_OWNER_ID)
_OWN_DM = RecallContext(guild_id=None, dm_partner_id=_OWNER_ID)


@pytest.mark.parametrize(
    ("context", "compartments", "dm_tone"),
    [
        (RecallContext(guild_id=222, dm_partner_id=None), ["global", "g/222"], ""),
        # A guild the owner has no memory in names a directory that does not exist.
        (RecallContext(guild_id=999, dm_partner_id=None), ["global", "g/999"], ""),
        # A user's own information cannot leak to themselves, so their DM opens it all.
        (_OWN_DM, ["global", "g/222", "g/333", "dm"], "私訊語氣"),
        # A group DM, and a third party's memory read inside a 1:1 DM.
        (RecallContext(guild_id=None, dm_partner_id=None), ["global"], ""),
        (RecallContext(guild_id=None, dm_partner_id=555), ["global"], ""),
    ],
    ids=["guild", "guild-without-memory", "own-dm", "group-dm", "other-owner-in-dm"],
)
def test_a_place_opens_only_its_own_compartments(
    context: RecallContext, compartments: list[str], dm_tone: str
) -> None:
    """Facts and tone follow the same boundary, and each fact is read once."""
    write_tone(scope=_SCOPE, content="共用語氣")
    write_tone(scope=_SCOPE, content="私訊語氣", dm=True)
    stored = (
        GLOBAL_COMPARTMENT,
        guild_compartment(guild_id=222),
        guild_compartment(guild_id=333),
        DM_COMPARTMENT,
    )
    for index, compartment in enumerate(stored):
        write_fact(
            scope=_SCOPE,
            fact=_fact(fact_id=f"{index:016x}", compartment=compartment, text=f"<{compartment}>"),
        )

    memory = usable_user_memory(owner_id=_OWNER_ID, context=context)

    assert memory.compartments == compartments
    assert memory.tone == "共用語氣"
    assert memory.dm_tone == dm_tone
    for compartment in stored:
        expected = int(compartment in compartments)
        assert memory.document.count(f"<{compartment}>") == expected
        shown = memory.documents_by_compartment.get(compartment, "")
        assert shown.count(f"<{compartment}>") == expected


def test_dm_tone_is_usable_before_any_dm_fact_exists() -> None:
    """The DM compartment is open in the owner's DM whether or not its directory exists yet."""
    write_tone(scope=_SCOPE, content="私訊語氣", dm=True)
    memory = usable_user_memory(owner_id=_OWNER_ID, context=_OWN_DM)
    assert memory.document == ""
    assert memory.dm_tone == "私訊語氣"


def test_server_memory_is_that_servers_alone() -> None:
    write_fact(scope=server_scope(server_id=222), fact=_server_fact(text="本群文化"))
    assert "本群文化" in usable_server_memory(server_id=222).document
    assert usable_server_memory(server_id=333).document == ""
