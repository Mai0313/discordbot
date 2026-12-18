"""Discord Application Emoji registry and idempotent startup sync for playing cards.

Uploads the 53 procedural card PNGs (52 playing cards plus the card back) as Bot Application
Emojis on first run and caches their `<:name:id>` strings in memory. Subsequent boots perform
a single `fetch_application_emojis` call and zero uploads. When an emoji is not cached (offline
or unit tests), rendering falls back seamlessly to plain-text card labels (`A♠`, `🂠`).
"""

from typing import Final
import asyncio
from collections.abc import Mapping, Sequence

import logfire
import nextcord
from pydantic import Field, BaseModel, ConfigDict

from discordbot.typings.games import Card
from discordbot.utils.asyncio_locks import LoopLocalLock
from discordbot.cogs.games.blackjack import CARD_RANKS, CARD_SUITS
from discordbot.cogs.games.card_images import render_card_png, render_card_back_png

CARD_BACK_EMOJI_NAME: Final[str] = "card_back"
CARD_BACK_FALLBACK: Final[str] = "🂠"
UPLOAD_PACING_SECONDS: Final[float] = 0.25

_SUIT_SLUGS: Final[dict[str, str]] = {"♠": "spade", "♥": "heart", "♦": "diamond", "♣": "club"}


def card_emoji_name(card: Card) -> str:
    """Returns the deterministic Discord Application Emoji name for `card`.

    Args:
        card (Card): Playing card to name (e.g. `Card(rank="A", suit="♠")` -> `"card_spade_a"`).
    """
    suit_slug = _SUIT_SLUGS.get(card.suit)
    if suit_slug is None:
        raise ValueError(f"Unsupported card suit: {card.suit!r}")
    return f"card_{suit_slug}_{card.rank.lower()}"


CARD_BY_EMOJI_NAME: Final[dict[str, Card]] = {
    card_emoji_name(card=Card(rank=rank, suit=suit)): Card(rank=rank, suit=suit)
    for suit in CARD_SUITS
    for rank in CARD_RANKS
}
ALL_CARD_EMOJI_NAMES: Final[tuple[str, ...]] = (CARD_BACK_EMOJI_NAME, *CARD_BY_EMOJI_NAME.keys())
_VALID_EMOJI_NAMES: Final[frozenset[str]] = frozenset(ALL_CARD_EMOJI_NAMES)

_EMOJI_CACHE: dict[str, str] = {}
_SYNC_LOCK: Final[LoopLocalLock] = LoopLocalLock()


class CardEmojiSyncResult(BaseModel):
    """Summary counts from one Application Emoji sync run."""

    model_config = ConfigDict(frozen=True)

    cached: int = Field(
        ..., description="Card emojis already present on the application and cached."
    )
    uploaded: int = Field(..., description="Missing card emojis newly uploaded during this run.")
    deleted: int = Field(..., description="Existing card emojis removed when `replace=True`.")
    failed: int = Field(..., description="Card emoji uploads or deletions that failed.")


def render_emoji_image(name: str) -> bytes:
    """Renders the PNG bytes for one canonical card emoji `name`.

    Args:
        name (str): Canonical name from `ALL_CARD_EMOJI_NAMES`.
    """
    if name == CARD_BACK_EMOJI_NAME:
        return render_card_back_png()
    card = CARD_BY_EMOJI_NAME.get(name)
    if card is None:
        raise ValueError(f"Unknown card emoji name: {name!r}")
    return render_card_png(card=card)


def register_card_emojis(mapping: Mapping[str, str]) -> None:
    """Registers formatted emoji strings (`<:name:id>`) into the in-memory card registry.

    Args:
        mapping (Mapping[str, str]): Mapping from canonical card emoji name to Discord markup.
    """
    _EMOJI_CACHE.update({
        name: markup for name, markup in mapping.items() if name in _VALID_EMOJI_NAMES and markup
    })


def clear_card_emojis() -> None:
    """Clears all cached card emoji markups (primarily for test isolation)."""
    _EMOJI_CACHE.clear()


def all_card_emojis_loaded() -> bool:
    """Returns whether every one of the 53 canonical card emojis is cached in memory."""
    return len(_EMOJI_CACHE) == len(ALL_CARD_EMOJI_NAMES)


def card_emoji(card: Card) -> str:
    """Returns the cached Application Emoji markup for `card`, or plain text `str(card)`."""
    suit_slug = _SUIT_SLUGS.get(card.suit)
    if suit_slug is None:
        return str(card)
    name = f"card_{suit_slug}_{card.rank.lower()}"
    return _EMOJI_CACHE.get(name, str(card))


def card_back_emoji() -> str:
    """Returns the cached card-back Application Emoji markup, or `🂠` when unavailable."""
    return _EMOJI_CACHE.get(CARD_BACK_EMOJI_NAME, CARD_BACK_FALLBACK)


def render_card_row(cards: Sequence[Card], hide_first: bool = False) -> str:
    """Returns a space-separated emoji-only hand row for standalone 48px Discord `TextDisplay`.

    Contains only emoji tokens (or plain-text fallbacks when offline) separated by single spaces,
    with no headings, dashes, or labels so Discord renders cached custom emojis at 48x48px jumbo
    size.

    Args:
        cards (Sequence[Card]): Cards to render left to right.
        hide_first (bool): Whether to render the first card face-down as the card back.
    """
    if not cards:
        return ""
    tokens = [
        card_back_emoji() if (hide_first and index == 0) else card_emoji(card=card)
        for index, card in enumerate(cards)
    ]
    return " ".join(tokens)


def render_dragon_gate_card_row(pillars: Sequence[Card], third_card: Card | None = None) -> str:
    """Returns the 3-card emoji-only row (`left middle right`) for 射龍門.

    Places the card back in the middle while waiting for the draw, or `third_card` once drawn,
    with zero dashes or extra text so Discord keeps all three cards at 48x48px jumbo size.

    Args:
        pillars (Sequence[Card]): Two gate pillar cards `(left, right)`.
        third_card (Card | None): Drawn third card, or None to show the face-down card back.
    """
    if len(pillars) < 2:
        return render_card_row(cards=pillars)
    left_card, right_card = pillars[0], pillars[1]
    middle = card_emoji(card=third_card) if third_card is not None else card_back_emoji()
    return f"{card_emoji(card=left_card)} {middle} {card_emoji(card=right_card)}"


async def _delete_existing_card_emojis(
    bot: nextcord.Client,
    app_id: int,
    matching_by_name: dict[str, nextcord.Emoji],
    pacing_seconds: float,
) -> tuple[int, int]:
    """Deletes each emoji in `matching_by_name` from the bot application, returning `(deleted, failed)`."""
    deleted = 0
    failed = 0
    for name, emoji in list(matching_by_name.items()):
        try:
            await bot.http.delete_application_emoji(app_id, emoji.id)
        except Exception as exc:
            failed += 1
            logfire.warn(
                "Failed to delete existing card Application Emoji",
                emoji_name=name,
                emoji_id=emoji.id,
                error_type=type(exc).__name__,
                _exc_info=exc,
            )
            continue
        deleted += 1
        _EMOJI_CACHE.pop(name, None)
        matching_by_name.pop(name, None)
        if pacing_seconds > 0:
            await asyncio.sleep(delay=pacing_seconds)
    return deleted, failed


async def _upload_missing_card_emojis(
    bot: nextcord.Client, missing: Sequence[str], pacing_seconds: float
) -> tuple[int, int]:
    """Renders and uploads each missing card emoji name, returning `(uploaded, failed)`."""
    uploaded = 0
    failed = 0
    for index, name in enumerate(missing):
        try:
            png_bytes = await asyncio.to_thread(render_emoji_image, name)
            created = await bot.create_application_emoji(name=name, image=png_bytes)
        except Exception as exc:
            failed += 1
            logfire.warn(
                "Failed to upload card Application Emoji",
                emoji_name=name,
                error_type=type(exc).__name__,
                _exc_info=exc,
            )
        else:
            _EMOJI_CACHE[name] = str(created)
            uploaded += 1
        if pacing_seconds > 0 and index + 1 < len(missing):
            await asyncio.sleep(delay=pacing_seconds)
    return uploaded, failed


async def sync_application_card_emojis(
    bot: nextcord.Client, replace: bool = False, pacing_seconds: float = UPLOAD_PACING_SECONDS
) -> CardEmojiSyncResult:
    """Fetches, caches, and uploads any missing playing-card Application Emojis.

    Idempotent on steady-state startups: when all 53 emojis already exist on the application and
    `replace=False`, only a single `fetch_application_emojis` call runs. Per-emoji failures are
    logged and counted rather than raised so startup never aborts on partial rate limits.

    Args:
        bot (nextcord.Client): Ready Discord bot or REST client with `application_id` set.
        replace (bool): When True, deletes existing card emojis and re-uploads all 53.
        pacing_seconds (float): Delay between consecutive Discord write requests.
    """
    async with _SYNC_LOCK.get():
        app_id = bot.application_id
        if app_id is None:
            logfire.warn("Skipped card Application Emoji sync; application_id is not set")
            return CardEmojiSyncResult(cached=0, uploaded=0, deleted=0, failed=0)

        existing = await bot.fetch_application_emojis()
        matching_by_name: dict[str, nextcord.Emoji] = {
            emoji.name: emoji for emoji in existing if emoji.name in _VALID_EMOJI_NAMES
        }

        deleted = 0
        delete_failed = 0
        if replace:
            deleted, delete_failed = await _delete_existing_card_emojis(
                bot=bot,
                app_id=app_id,
                matching_by_name=matching_by_name,
                pacing_seconds=pacing_seconds,
            )

        for name, emoji in matching_by_name.items():
            _EMOJI_CACHE[name] = str(emoji)
        cached = len(matching_by_name)

        missing = [name for name in ALL_CARD_EMOJI_NAMES if name not in matching_by_name]
        uploaded, upload_failed = await _upload_missing_card_emojis(
            bot=bot, missing=missing, pacing_seconds=pacing_seconds
        )

        result = CardEmojiSyncResult(
            cached=cached, uploaded=uploaded, deleted=deleted, failed=delete_failed + upload_failed
        )
        logfire.info(
            "Card Application Emoji sync completed",
            cached=result.cached,
            uploaded=result.uploaded,
            deleted=result.deleted,
            failed=result.failed,
            replace=replace,
        )
        return result
