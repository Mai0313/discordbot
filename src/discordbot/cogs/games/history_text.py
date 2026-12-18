"""Markdown text formatter for the `/games blackjack_history` query.

Renders a player's recent Blackjack rounds as a space-padded monospace
code-block table inside a Components V2 `Container`, using a short ASCII
outcome tag plus signed P&L per row.
"""

from collections.abc import Sequence

from pydantic import Field, BaseModel, ConfigDict
from nextcord.components import Container, Separator, TextDisplay, SeparatorSpacingSize

from discordbot.typings.games import SettleOutcome, BlackjackHistoryRecord, BlackjackHistoryPayload
from discordbot.utils.number_text import grouped_amount
from discordbot.utils.discord_embeds import utf16_length
from discordbot.cogs.games.interactions import DISCORD_V2_TEXT_TOTAL_LIMIT
from discordbot.cogs.games.presentation import PUSH_COLOR, delta_color


class _HistorySummary(BaseModel):
    """Aggregate win/loss/push counts and net delta over every fetched round."""

    model_config = ConfigDict(frozen=True)

    rounds: int = Field(..., description="Number of rounds included in the summary.")
    wins: int = Field(..., description="Rounds with a positive net delta.")
    losses: int = Field(..., description="Rounds with a negative net delta.")
    pushes: int = Field(..., description="Rounds with a zero net delta.")
    net_delta: int = Field(..., description="Sum of every round's net delta.")


class _Row(BaseModel):
    """One pre-formatted table row before column padding."""

    model_config = ConfigDict(frozen=True)

    when: str = Field(..., description="Round timestamp as MM/DD HH:MM.")
    player: str = Field(..., description="Player hand cell, possibly truncated.")
    dealer: str = Field(..., description="Dealer hand cell, possibly truncated.")
    bet: str = Field(..., description="Comma-formatted bet amount.")
    pnl: str = Field(..., description="Signed comma-formatted net delta.")
    tag: str = Field(..., description="Short ASCII outcome tag.")


def _summarize(records: Sequence[BlackjackHistoryRecord]) -> _HistorySummary:
    """Counts wins, losses, and pushes by net round delta."""
    wins = sum(1 for record in records if record.delta > 0)
    losses = sum(1 for record in records if record.delta < 0)
    pushes = sum(1 for record in records if record.delta == 0)
    net_delta = sum(record.delta for record in records)
    return _HistorySummary(
        rounds=len(records), wins=wins, losses=losses, pushes=pushes, net_delta=net_delta
    )


def _truncate(text: str, width: int) -> str:
    """Clamps `text` to `width` characters with a trailing ellipsis."""
    if len(text) <= width:
        return text
    return f"{text[: width - 1]}…"


def _hand_cell(payload: BlackjackHistoryPayload) -> str:
    """Renders the player's hand(s); split hands are space-separated."""
    parts = [
        "".join(str(card) for card in hand.cards) + f"({hand.total})" for hand in payload.hands
    ]
    return " ".join(parts) if parts else "-"


def _dealer_cell(payload: BlackjackHistoryPayload) -> str:
    """Renders the dealer hand and final total."""
    cards = "".join(str(card) for card in payload.dealer_cards)
    return f"{cards}({payload.dealer_total})" if cards else "-"


def _build_rows(records: Sequence[BlackjackHistoryRecord]) -> list[_Row]:
    """Pre-formats every record into a padding-ready row."""
    result_tags: dict[SettleOutcome, str] = {
        "win": "WIN",
        "lose": "LOSE",
        "push": "PUSH",
        "blackjack": "BJ",
        "five_card_win": "5CARD",
        "five_card_twenty_one": "5C21",
        "player_bust": "BUST",
        "dealer_bust": "WIN",
        "surrender": "SUR",
    }
    return [
        _Row(
            when=record.created_at.strftime("%m/%d %H:%M"),
            player=_truncate(text=_hand_cell(payload=record.payload), width=26),
            dealer=_truncate(text=_dealer_cell(payload=record.payload), width=16),
            bet=grouped_amount(amount=record.bet),
            pnl=grouped_amount(amount=record.delta, signed=True),
            tag=result_tags.get(record.outcome, record.outcome.upper()),
        )
        for record in records
    ]


def _render_block(rows: Sequence[_Row]) -> str:
    """Aligns rows into a fenced monospace table block."""
    player_width = max(len(row.player) for row in rows)
    dealer_width = max(len(row.dealer) for row in rows)
    bet_width = max(len(row.bet) for row in rows)
    pnl_width = max(len(row.pnl) for row in rows)
    lines = [
        f"{row.when}  {row.player:<{player_width}}  {row.dealer:<{dealer_width}}  "
        f"{row.bet:>{bet_width}}  {row.pnl:>{pnl_width}} {row.tag}"
        for row in rows
    ]
    body = "\n".join(lines)
    return f"```\n{body}\n```"


def build_blackjack_history_container(
    player_name: str, records: Sequence[BlackjackHistoryRecord]
) -> Container:
    """Returns the public Components V2 `Container` for a player's recent Blackjack rounds.

    The summary line counts every record passed in, while the table below it drops the oldest rows
    until the total `TextDisplay` length fits `DISCORD_V2_TEXT_TOTAL_LIMIT` and states how many it
    dropped, so the two can legitimately disagree on round count.

    Args:
        player_name (str): Display name of the inspected player.
        records (Sequence[BlackjackHistoryRecord]): Recent round records, newest first.
    """
    title = f"### 🃏 {player_name} 的二十一點紀錄"
    if not records:
        return Container(
            accent_color=PUSH_COLOR,
            components=[
                TextDisplay(content=title),
                Separator(divider=True, spacing=SeparatorSpacingSize.small),
                TextDisplay(content="還沒有任何二十一點對局紀錄。"),
            ],
        )
    summary = _summarize(records=records)
    summary_line = (
        f"近 {summary.rounds} 場 · "
        f"{summary.wins} 勝 {summary.losses} 敗 {summary.pushes} 和 · "
        f"淨損益 {grouped_amount(amount=summary.net_delta, signed=True)}"
    )
    header_text = f"{title}\n{summary_line}"
    header_len = utf16_length(value=header_text)

    rows = _build_rows(records=records)
    omitted = 0

    def _table_body(current_rows: Sequence[_Row], omitted_count: int) -> str:
        parts = [_render_block(rows=current_rows)]
        if omitted_count:
            parts.append(f"-# 還有 {omitted_count} 場較舊紀錄未顯示")
        return "\n".join(parts)

    body_text = _table_body(current_rows=rows, omitted_count=omitted)
    while (
        len(rows) > 1 and header_len + utf16_length(value=body_text) > DISCORD_V2_TEXT_TOTAL_LIMIT
    ):
        rows = rows[:-1]
        omitted += 1
        body_text = _table_body(current_rows=rows, omitted_count=omitted)

    return Container(
        accent_color=delta_color(delta=summary.net_delta),
        components=[
            TextDisplay(content=header_text),
            Separator(divider=True, spacing=SeparatorSpacingSize.small),
            TextDisplay(content=body_text),
        ],
    )
