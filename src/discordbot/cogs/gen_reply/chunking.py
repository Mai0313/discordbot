"""Code-fence-aware Discord message chunking for streamed replies."""

import re
from typing import Final
import unicodedata

from discordbot.utils.discord_embeds import DISCORD_MESSAGE_LIMIT, utf16_length

# Discord Components V2 per-message TextDisplay cap (UTF-16 code units) and safe card body budget.
DISCORD_V2_CARD_TEXT_LIMIT: Final[int] = 4_000
V2_CARD_BODY_BUDGET: Final[int] = 3_750
V2_FINAL_CARD_NOTE_HEADROOM: Final[int] = 150

_CODE_FENCE = "```"
# Bounded language tag carried onto reopened code blocks so splitting always makes progress.
_FENCE_LANGUAGE_RE = re.compile(pattern=r"[A-Za-z0-9_+\-.#]{0,20}")
# Combining, format, and emoji categories not to split beside when hard-cutting.
_CLINGING_CATEGORIES = frozenset({"Mn", "Mc", "Me", "Cf", "Sk", "So"})


def _in_code_block(text: str, cut: int) -> bool:
    """Whether `cut` falls inside a code block of `text`, pairing fences the way Discord does."""
    return text.count(_CODE_FENCE, 0, cut) % 2 == 1 and text.find(_CODE_FENCE, cut) != -1


def _last_break(text: str, end: int, floor: int, outside_code: bool) -> int:
    """Returns the cleanest break index in `text[:end]` at or after `floor`."""
    for separator in ("\n\n", "\n", " "):
        cut = text.rfind(separator, 0, end)
        while outside_code and cut >= floor and _in_code_block(text=text, cut=cut):
            cut = text.rfind(separator, 0, cut)
        if cut >= floor:
            return cut
    cut = end
    opening = text.rfind("<", 0, end)
    if opening >= floor and opening > text.rfind(">", 0, end):
        cut = opening
    while cut > floor and _CLINGING_CATEGORIES & {
        unicodedata.category(text[cut - 1]),
        unicodedata.category(text[cut]),
    }:
        cut -= 1
    return cut


def _cut_cleanly(text: str, budget: int) -> tuple[str, str]:
    """Splits `text` within `budget`, closing and reopening overrun code fences."""
    floor = budget // 2
    cut = _last_break(text=text, end=budget, floor=floor, outside_code=True)
    if not _in_code_block(text=text, cut=cut):
        return text[:cut], text[cut:]
    opener = text.rfind(_CODE_FENCE, 0, cut)
    if opener >= 0 and text[:opener].strip():
        return text[:opener], text[opener:]
    language = text[opener + len(_CODE_FENCE) :].split("\n", 1)[0]
    fence = (
        _CODE_FENCE + language if _FENCE_LANGUAGE_RE.fullmatch(string=language) else _CODE_FENCE
    )
    # Reserve room for the closing fence here and reopening fence on the remainder.
    end = budget - len(_CODE_FENCE) - 1
    fenced_floor = max(floor, len(fence) + 1)
    if fenced_floor > end:
        return text[:cut], text[cut:]
    cut = _last_break(text=text, end=end, floor=fenced_floor, outside_code=False)
    head, rest = text[:cut], text[cut:]
    if not _in_code_block(text=text, cut=cut):
        return head, rest
    reopened = f"{fence}{rest}" if rest.startswith("\n") else f"{fence}\n{rest}"
    return f"{head}\n{_CODE_FENCE}", reopened


def split_reply_for_discord(content: str, footer: str) -> tuple[str, list[str]]:
    """Splits `content` and `footer` into parent and follow-up chunks.

    Args:
        content (str): Reply body text before the usage footer.
        footer (str): Usage footer appended to the final message chunk.

    Raises:
        ValueError: `footer` alone meets or exceeds `DISCORD_MESSAGE_LIMIT`.
    """
    if len(f"{content}{footer}") <= DISCORD_MESSAGE_LIMIT:
        return f"{content}{footer}", []
    if len(footer) >= DISCORD_MESSAGE_LIMIT:
        raise ValueError("Usage footer is too long for Discord message content")

    messages: list[str] = []
    remaining = content
    while len(remaining) + len(footer) > DISCORD_MESSAGE_LIMIT:
        if not messages and len(remaining) <= DISCORD_MESSAGE_LIMIT:
            # An answer that fits one message is not split for its footer, which follows alone.
            messages.append(remaining)
            remaining = ""
            break
        # Keep text ahead of the footer on follow-ups so Discord does not strip
        # USAGE_FOOTER_RE's leading blank line.
        budget = (
            DISCORD_MESSAGE_LIMIT
            if len(remaining) > DISCORD_MESSAGE_LIMIT
            else DISCORD_MESSAGE_LIMIT - len(footer)
        )
        head, remaining = _cut_cleanly(text=remaining, budget=budget)
        messages.append(head)
    messages.append(f"{remaining}{footer}")
    return messages[0], messages[1:]


def _char_limit_for_utf16(text: str, max_utf16: int) -> int:
    """Returns the largest index `i <= len(text)` with `utf16_length(text[:i]) <= max_utf16`."""
    low, high = 0, min(len(text), max_utf16)
    while low < high:
        mid = (low + high + 1) // 2
        if utf16_length(value=text[:mid]) <= max_utf16:
            low = mid
        else:
            high = mid - 1
    return low


def _cut_cleanly_utf16(text: str, max_utf16: int) -> tuple[str, str]:
    """Splits `text` via `_cut_cleanly` while ensuring `utf16_length(head) <= max_utf16`."""
    if utf16_length(value=text) <= max_utf16:
        return text, ""
    budget = _char_limit_for_utf16(text=text, max_utf16=max_utf16)
    if budget == 0:
        return text[:1], text[1:]
    head, rest = _cut_cleanly(text=text, budget=budget)
    while head and utf16_length(value=head) > max_utf16 and budget > 1:
        excess = utf16_length(value=head) - max_utf16
        budget = max(1, min(len(head), budget) - max(1, excess))
        head, rest = _cut_cleanly(text=text, budget=budget)
    if not head and text:
        return text[:1], text[1:]
    return head, rest


def split_reply_for_v2_cards(
    content: str,
    footer_utf16: int = 0,
    card_limit: int = DISCORD_V2_CARD_TEXT_LIMIT,
    body_budget: int = V2_CARD_BODY_BUDGET,
    note_headroom: int = V2_FINAL_CARD_NOTE_HEADROOM,
) -> list[str]:
    """Splits `content` across Components V2 `Container` cards preserving code fences and UTF-16 caps.

    Keeps non-final cards within `body_budget` UTF-16 code units and reserves `footer_utf16` plus
    `note_headroom` on the final card so post-finalization notes and the usage footer fit cleanly
    under `card_limit` (`4,000` UTF-16 code units).

    Args:
        content (str): Reply body text before the usage footer.
        footer_utf16 (int): UTF-16 code-unit length of the footer/notes rendered on the final card.
        card_limit (int): Hard per-card `TextDisplay` UTF-16 limit (Discord enforces 4,000).
        body_budget (int): Target maximum UTF-16 body length per card.
        note_headroom (int): Extra UTF-16 headroom reserved on the final card for later status notes.

    Raises:
        ValueError: `footer_utf16` alone meets or exceeds `card_limit`.
    """
    if footer_utf16 >= card_limit:
        raise ValueError("Usage footer is too long for a Discord Components V2 card")
    if not content:
        return [""]

    non_final_limit = max(1, min(body_budget, card_limit))
    effective_headroom = min(max(0, note_headroom), max(0, card_limit - footer_utf16 - 1))
    final_limit = max(1, min(body_budget, card_limit - footer_utf16 - effective_headroom))

    if utf16_length(value=content) <= final_limit:
        return [content]

    cards: list[str] = []
    remaining = content
    while utf16_length(value=remaining) > final_limit:
        budget = (
            non_final_limit if utf16_length(value=remaining) > non_final_limit else final_limit
        )
        head, remaining = _cut_cleanly_utf16(text=remaining, max_utf16=budget)
        cards.append(head)
        if not remaining:
            break
    if remaining:
        cards.append(remaining)
    return cards
