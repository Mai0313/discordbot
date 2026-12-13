"""Tests for guild-aware Discord avatar selection."""

from types import SimpleNamespace
from typing import TYPE_CHECKING

from nextcord import User, Member

from discordbot.utils.avatars import guild_avatar_url, global_avatar_url

from tests.helpers.casting import as_guild, as_avatar_user
from tests.helpers.discord_mocks import FakeUser, FakeGuild

if TYPE_CHECKING:
    from nextcord.types.user import User as UserPayload


class _MemberState:
    """The slice of `nextcord.ConnectionState` that constructing a `Member` reads."""

    def store_user(self, data: "UserPayload") -> User:
        """Builds the member's user the way the real state does on a cache miss."""
        return User(state=self, data=data)  # ty: ignore[invalid-argument-type] -- the state slice a user reads


def _discord_member(
    user_id: int, guild: FakeGuild, guild_avatar: str, user_avatar: str | None = None
) -> Member:
    """Builds a real `nextcord.Member`, since avatar helpers inspect real member attributes."""
    return Member(
        data={
            "user": {
                "id": str(user_id),
                "username": "tester",
                "discriminator": "0",
                "avatar": user_avatar,
            },
            "roles": [],
            "joined_at": "2020-01-01T00:00:00+00:00",
            "deaf": "false",
            "mute": "false",
            "flags": 0,
            "avatar": guild_avatar,
        },
        guild=guild,  # ty: ignore[invalid-argument-type] -- only its id is read, for the avatar URL
        state=_MemberState(),  # ty: ignore[invalid-argument-type] -- the state slice a member reads
    )


async def test_guild_avatar_url_reads_a_member_without_asking_the_guild() -> None:
    """A Member already carries its own guild avatar, so a stale guild cache is never read."""
    guild = FakeGuild(
        members=[FakeUser(user_id=7, guild_avatar_url="https://cdn.test/stale.png")], cached=True
    )
    member = _discord_member(user_id=7, guild=guild, guild_avatar="fresh")

    avatar_url = await guild_avatar_url(user=member, guild=as_guild(fake=guild))

    assert avatar_url == member.display_avatar.url


async def test_guild_avatar_url_prefers_cached_guild_avatar() -> None:
    """Cached guild members provide the guild avatar without a REST fetch."""
    guild = FakeGuild(
        members=[FakeUser(guild_avatar_url="https://cdn.test/cached.png")], cached=True
    )

    avatar_url = await guild_avatar_url(
        user=as_avatar_user(fake=FakeUser()), guild=as_guild(fake=guild)
    )

    assert avatar_url == "https://cdn.test/cached.png"
    assert guild.fetch_count == 0


async def test_guild_avatar_url_fetches_member_when_cache_misses() -> None:
    """A fetch can recover the guild avatar when the event only has a user."""
    guild = FakeGuild(members=[FakeUser(guild_avatar_url="https://cdn.test/fetched.png")])

    avatar_url = await guild_avatar_url(
        user=as_avatar_user(fake=FakeUser()), guild=as_guild(fake=guild)
    )

    assert avatar_url == "https://cdn.test/fetched.png"
    assert guild.fetch_count == 1


async def test_guild_avatar_url_falls_back_to_global_avatar() -> None:
    """A member the guild cannot find falls back to the global avatar."""
    guild = FakeGuild()

    avatar_url = await guild_avatar_url(
        user=as_avatar_user(fake=FakeUser(avatar_url="https://cdn.test/global.png")),
        guild=as_guild(fake=guild),
    )

    assert avatar_url == "https://cdn.test/global.png"
    assert guild.fetch_count == 1


async def test_a_member_without_a_guild_avatar_falls_back_to_global_avatar() -> None:
    """A member the guild knows but who set no server avatar shows the global one."""
    guild = FakeGuild(members=[FakeUser(avatar_url="https://cdn.test/global.png")], cached=True)

    avatar_url = await guild_avatar_url(
        user=as_avatar_user(fake=FakeUser(avatar_url="https://cdn.test/global.png")),
        guild=as_guild(fake=guild),
    )

    assert avatar_url == "https://cdn.test/global.png"
    assert guild.fetch_count == 0


def test_global_avatar_url_prefers_global_or_default_avatar_on_real_member() -> None:
    """`global_avatar_url` never returns a real `Member`'s guild avatar."""
    guild = FakeGuild()
    custom_member = _discord_member(
        user_id=7, guild=guild, guild_avatar="guildhash", user_avatar="globalhash"
    )
    default_only_member = _discord_member(
        user_id=8, guild=guild, guild_avatar="guildhash", user_avatar=None
    )

    assert custom_member.avatar is not None
    assert global_avatar_url(user=custom_member) == custom_member.avatar.url
    assert global_avatar_url(user=custom_member) != custom_member.display_avatar.url

    assert default_only_member.avatar is None
    assert global_avatar_url(user=default_only_member) == default_only_member.default_avatar.url
    assert global_avatar_url(user=default_only_member) != default_only_member.display_avatar.url


def test_global_avatar_url_stub_fallback_and_blank_guard() -> None:
    """Falls back to `display_avatar` only for minimal stubs without a guild avatar."""
    minimal_stub = SimpleNamespace(display_avatar=SimpleNamespace(url="https://cdn.test/stub.png"))
    guild_only_stub = SimpleNamespace(
        guild_avatar=SimpleNamespace(url="https://cdn.test/server.png"),
        display_avatar=SimpleNamespace(url="https://cdn.test/server.png"),
    )
    blank_stub = SimpleNamespace(avatar=SimpleNamespace(url="   "), default_avatar=None)
    missing_stub = SimpleNamespace()

    assert global_avatar_url(user=minimal_stub) == "https://cdn.test/stub.png"
    assert global_avatar_url(user=guild_only_stub) is None
    assert global_avatar_url(user=blank_stub) is None
    assert global_avatar_url(user=missing_stub) is None
