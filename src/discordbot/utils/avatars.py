"""Discord avatar selection helpers."""

from typing import Protocol
import contextlib

from nextcord import Asset, Guild, Member, HTTPException


class AvatarUser(Protocol):
    """Discord user-like object with enough identity for avatar lookup."""

    # Read-only properties: nextcord's User/Member expose these as properties,
    # which cannot satisfy a mutable protocol attribute.
    @property
    def id(self) -> int:
        """Returns the user's Discord id."""
        ...

    @property
    def display_avatar(self) -> Asset:
        """Returns the user's display avatar asset."""
        ...


def _asset_url(asset: object) -> str | None:
    """Returns a non-empty stripped `.url` string from an asset-like object, or None."""
    url = getattr(asset, "url", None)
    if not isinstance(url, str):
        return None
    cleaned = url.strip()
    return cleaned or None


def global_avatar_url(user: object) -> str | None:
    """Returns the user's global (or default) avatar URL without falling back to a guild avatar.

    On real `nextcord.User` and `nextcord.Member` objects, both `avatar` and `default_avatar`
    delegate to the underlying global user, excluding server-specific avatars. Falls back to
    `display_avatar` only when `avatar`, `default_avatar`, and `guild_avatar` are all absent
    (for minimal test stubs).

    Args:
        user (object): Discord user, member, or stub object.
    """
    avatar = getattr(user, "avatar", None)
    if (url := _asset_url(asset=avatar)) is not None:
        return url
    default_avatar = getattr(user, "default_avatar", None)
    if (url := _asset_url(asset=default_avatar)) is not None:
        return url
    if avatar is None and default_avatar is None and getattr(user, "guild_avatar", None) is None:
        return _asset_url(asset=getattr(user, "display_avatar", None))
    return None


async def guild_avatar_url(user: AvatarUser, guild: Guild | None = None) -> str:
    """Returns the member's guild avatar URL when available, else the global display avatar URL.

    Args:
        user (AvatarUser): Discord user or member whose avatar should be stored.
        guild (Guild | None): Guild context used to resolve a member when only a global user is
            available.
    """
    member: Member | None = None
    if isinstance(user, Member):
        member = user
    elif guild is not None:
        member = guild.get_member(user.id)
        if member is None:
            with contextlib.suppress(HTTPException):
                member = await guild.fetch_member(user.id)
    # A Member's display avatar is its guild avatar when it has one.
    return (user if member is None else member).display_avatar.url
