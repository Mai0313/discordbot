"""Offline report over reply turns and user feedback stored in `data/database/reply.db`.

Reads `reply_turn`, `reply_feedback`, and optionally `data/database/messages.db` in SQLite
read-only mode so it is safe to run alongside a live bot writing through WAL.

Run from the repo root::

    uv run feedback-report
    uv run feedback-report --route QA --down-only
    uv run feedback-report --asker-only --model gemini-4-neon
    uv run feedback-report --inspect --down-only --context 5
    uv run feedback-report --show 1371849201948271616
"""

from pathlib import Path
import sqlite3
import argparse
from datetime import date
from collections import Counter, defaultdict

from rich import box
from pydantic import Field, BaseModel
from rich.text import Text
from rich.panel import Panel
from rich.table import Table
from rich.console import Console

DEFAULT_DB_PATH = Path("data/database/reply.db")
DEFAULT_MESSAGES_DB_PATH = Path("data/database/messages.db")
REASON_TAGS = ("off_topic", "inaccurate", "tone", "verbose", "other")
REASON_LABELS = {
    "off_topic": "答非所問",
    "inaccurate": "資訊錯誤",
    "tone": "語氣怪",
    "verbose": "太囉嗦",
    "other": "其他",
    "regen": "重新生成",
}


class TurnRecord(BaseModel):
    """One `reply_turn` row read from `reply.db`."""

    reply_message_id: int = Field(..., description="Discord message id holding the buttons.")
    source_message_id: int = Field(
        ..., description="Triggering message id (or historical interaction id)."
    )
    guild_id: int | None = Field(..., description="Discord guild id, or None in a DM.")
    channel_id: int = Field(..., description="Discord channel id.")
    author_id: int = Field(..., description="Discord user id who asked the prompt.")
    author_name: str | None = Field(
        default=None, description="Write-time username of the prompt author, if recorded."
    )
    author_display_name: str | None = Field(
        default=None, description="Write-time display name or guild nick of the prompt author."
    )
    surface: str = Field(
        ..., description="Surface that ran the turn (`gateway`, `scheduled`, or historical `ask`)."
    )
    route: str = Field(..., description="Pipeline route (`QA`, `IMAGE`, or `VIDEO`).")
    model: str = Field(..., description="Actual model recorded for this turn.")
    effort: str = Field(..., description="Reasoning effort recorded for this turn.")
    backend: str = Field(..., description="Backend label (`responses` or `interactions`).")
    question: str = Field(..., description="Snapshot of the user prompt.")
    answer: str = Field(..., description="Snapshot of the finalized reply text.")
    regen_of_reply_message_id: int | None = Field(
        default=None, description="Parent reply message id replaced by this regen turn, or None."
    )
    answer_seconds: float | None = Field(
        default=None,
        description="Recorded answer or media generation duration in seconds, or None.",
    )
    requested_model: str | None = Field(
        default=None, description="Model requested before any proxy fallback, or None."
    )
    streaming: bool | None = Field(
        default=None, description="Whether the reply streamed live preview edits, or None."
    )
    input_tokens: int | None = Field(
        default=None, description="Billed input tokens reported by the model, or None."
    )
    output_tokens: int | None = Field(
        default=None, description="Billed output tokens reported by the model, or None."
    )
    cached_tokens: int | None = Field(
        default=None, description="Cached input read tokens reported by the model, or None."
    )
    cache_write_tokens: int | None = Field(
        default=None, description="Cache-creation input tokens reported by the model, or None."
    )
    cost_usd: float | None = Field(
        default=None, description="Estimated USD cost for the turn, or None."
    )
    first_reasoning_seconds: float | None = Field(
        default=None, description="Seconds to first reasoning delta, or None."
    )
    first_token_seconds: float | None = Field(
        default=None, description="Seconds to first content delta, or None."
    )
    reasoning_chars: int | None = Field(
        default=None, description="Character count of reasoning-summary text, or None."
    )
    history_count: int | None = Field(
        default=None, description="Discord history messages included in context, or None."
    )
    anchor_reused: bool | None = Field(
        default=None, description="Whether the history prefix-cache anchor was reused, or None."
    )
    media_parts: int | None = Field(
        default=None, description="Count of input_file/input_image parts, or None."
    )
    link_blocks: int | None = Field(
        default=None, description="Count of linked-post context blocks, or None."
    )
    has_server_memory: bool | None = Field(
        default=None, description="Whether server memory was injected, or None."
    )
    has_user_memory: bool | None = Field(
        default=None, description="Whether user memory was injected, or None."
    )
    has_tone: bool | None = Field(
        default=None, description="Whether author tone instructions were injected, or None."
    )
    memory_users_count: int | None = Field(
        default=None, description="Number of users whose memory was credited, or None."
    )
    web_search_queries: int | None = Field(
        default=None, description="Web search queries issued by the model, or None."
    )
    url_fetches: int | None = Field(
        default=None, description="URL fetches issued by the model, or None."
    )
    url_citations: int | None = Field(
        default=None, description="URL citations returned by the model, or None."
    )
    inline_voice: bool | None = Field(
        default=None, description="Whether inline voice was requested, or None."
    )
    inline_images: int | None = Field(
        default=None, description="Count of inline images requested, or None."
    )
    inline_music: bool | None = Field(
        default=None, description="Whether inline music was requested, or None."
    )
    inline_video: bool | None = Field(
        default=None, description="Whether inline video was requested, or None."
    )
    inline_research: bool | None = Field(
        default=None, description="Whether inline deep research was launched, or None."
    )
    created_at: str = Field(..., description="ISO timestamp written to `reply_turn`.")


class ResearchRecord(BaseModel):
    """One completed `research` row read from `reply.db`."""

    thread_id: int = Field(..., description="Discord thread id of the research session.")
    owner_id: int = Field(..., description="Discord user id who launched the research.")
    agent: str = Field(..., description="Gemini agent identifier that ran the research.")
    input_tokens: int | None = Field(
        default=None, description="Reported input tokens for the research run."
    )
    output_tokens: int | None = Field(
        default=None, description="Reported output tokens for the research run."
    )
    cached_tokens: int | None = Field(
        default=None, description="Reported cached input tokens for the research run."
    )
    cost_usd: float | None = Field(
        default=None, description="Estimated USD cost for the research run."
    )
    created_at: str = Field(..., description="ISO timestamp when the research row was created.")


class FeedbackRecord(BaseModel):
    """One joined `reply_feedback` + `reply_turn` record."""

    reply_message_id: int = Field(..., description="Discord message id voted on.")
    source_message_id: int = Field(..., description="Triggering message id for log lookup.")
    author_id: int = Field(..., description="Original asker's Discord user id.")
    route: str = Field(..., description="Pipeline route of the rated reply.")
    model: str = Field(..., description="Actual model of the rated reply.")
    effort: str = Field(..., description="Reasoning effort of the rated reply.")
    question: str = Field(..., description="Snapshot of the original question.")
    answer: str = Field(..., description="Snapshot of the original answer.")
    user_id: int = Field(..., description="Discord user id who voted.")
    user_name: str = Field(..., description="Username snapshot at vote time.")
    user_display_name: str | None = Field(
        default=None, description="Display name or guild nick snapshot at vote time."
    )
    vote: str = Field(..., description="Vote value (`up` or `down`).")
    reason_tag: str | None = Field(..., description="Optional downvote reason category.")
    reason_text: str | None = Field(..., description="Optional free-text detail for `other`.")
    updated_at: str = Field(..., description="Last update timestamp on the feedback row.")

    @property
    def is_asker(self) -> bool:
        """Returns whether the voter is the original author of the prompt."""
        return self.user_id == self.author_id


class VoteRecord(BaseModel):
    """One `reply_feedback` vote row shown inside a turn scene card."""

    user_id: int = Field(..., description="Discord user id who voted.")
    user_name: str = Field(..., description="Username snapshot at vote time.")
    user_display_name: str | None = Field(
        default=None, description="Display name or guild nick snapshot at vote time."
    )
    vote: str = Field(..., description="Vote value (`up` or `down`).")
    reason_tag: str | None = Field(..., description="Optional downvote reason category.")
    reason_text: str | None = Field(..., description="Optional free-text detail for `other`.")
    updated_at: str = Field(..., description="Last update timestamp on the feedback row.")


class ContextMessage(BaseModel):
    """One preceding channel message read from `messages.db`."""

    created_at: str = Field(..., description="Timestamp stored in `messages.created_at`.")
    author: str = Field(..., description="Author username stored in `messages.author`.")
    author_id: str = Field(..., description="Author id string stored in `messages.author_id`.")
    content: str = Field(..., description="Message body stored in `messages.content`.")
    attachments: str = Field(..., description="Semicolon-separated attachment URLs, or empty.")
    stickers: str = Field(..., description="Semicolon-separated sticker URLs, or empty.")


class PairwiseStats(BaseModel):
    """Aggregated pairwise regeneration outcomes for one `(from_model, to_model)` pair."""

    pairs: int = Field(default=0, description="Total regen edges from `from_model` to `to_model`.")
    explicit_win: int = Field(
        default=0,
        description="Regen targets with an upvote, no downvote, and no further regeneration.",
    )
    soft_accept: int = Field(
        default=0,
        description="Regen targets with no upvote, no downvote, and no further regeneration.",
    )
    both_failed: int = Field(
        default=0, description="Regen targets with any downvote or a further regeneration child."
    )


def _connect_readonly(db_path: Path) -> sqlite3.Connection:
    """Opens `db_path` in SQLite read-only mode; exits cleanly when the file is missing."""
    if not db_path.is_file():
        raise SystemExit(f"no reply database at {db_path}")
    conn = sqlite3.connect(database=f"file:{db_path.resolve()}?mode=ro", uri=True)
    conn.row_factory = sqlite3.Row
    return conn


def _connect_optional_readonly(db_path: Path) -> sqlite3.Connection | None:
    """Opens an optional SQLite database read-only, returning None when absent or unreadable."""
    if not db_path.is_file():
        return None
    try:
        conn = sqlite3.connect(database=f"file:{db_path.resolve()}?mode=ro", uri=True)
    except sqlite3.Error:
        return None
    conn.row_factory = sqlite3.Row
    return conn


def _resolve_console(out: Console | None) -> Console:
    """Returns `out` or a default Console widened to at least 160 columns when non-interactive."""
    if out is not None:
        return out
    default_console = Console()
    if not default_console.is_terminal:
        return Console(width=max(default_console.width, 160))
    return default_console


def _validate_since(value: str | None) -> str | None:
    """Validates a `YYYY-MM-DD` date filter string, raising ValueError on invalid input."""
    if value is None:
        return None
    if len(value) != 10:
        raise ValueError("expected YYYY-MM-DD")
    date.fromisoformat(value)
    return value


_TURN_COLUMNS = (
    "reply_message_id, source_message_id, guild_id, channel_id, author_id, "
    "author_name, author_display_name, surface, route, model, effort, backend, question, "
    "answer, regen_of_reply_message_id, answer_seconds, requested_model, streaming, "
    "input_tokens, output_tokens, cached_tokens, cache_write_tokens, cost_usd, "
    "first_reasoning_seconds, first_token_seconds, reasoning_chars, history_count, "
    "anchor_reused, media_parts, link_blocks, has_server_memory, has_user_memory, "
    "has_tone, memory_users_count, web_search_queries, url_fetches, url_citations, "
    "inline_voice, inline_images, inline_music, inline_video, inline_research, created_at"
)


def _author_filter_parts(author: str | None) -> tuple[str | None, int | None]:
    """Splits `--author` into `(normalized_text, numeric_id_or_none)` for SQL filtering."""
    if author is None:
        return None, None
    cleaned = author.strip()
    if not cleaned:
        return None, None
    numeric_id = int(cleaned) if cleaned.isascii() and cleaned.isdigit() else None
    return cleaned, numeric_id


def _load_turns(
    conn: sqlite3.Connection,
    route: str | None,
    model: str | None,
    since: str | None,
    author: str | None = None,
) -> list[TurnRecord]:
    """Returns `reply_turn` rows matching optional `route`, `model`, `since`, and `author` filters."""
    author_text, author_id = _author_filter_parts(author=author)
    rows = conn.execute(
        f"SELECT {_TURN_COLUMNS} "  # noqa: S608 -- fixed column list constant
        "FROM reply_turn "
        "WHERE (? IS NULL OR route = ?) "
        "AND (? IS NULL OR model = ?) "
        "AND (? IS NULL OR created_at >= ?) "
        "AND (? IS NULL OR LOWER(COALESCE(author_name, '')) = LOWER(?) "
        "     OR (? IS NOT NULL AND author_id = ?)) "
        "ORDER BY created_at ASC",
        (route, route, model, model, since, since, author_text, author_text, author_id, author_id),
    ).fetchall()
    return [TurnRecord(**dict(row)) for row in rows]


def _load_feedback(  # noqa: PLR0913 -- mirrors CLI filter dimensions
    conn: sqlite3.Connection,
    route: str | None,
    model: str | None,
    asker_only: bool,
    since: str | None,
    author: str | None = None,
) -> list[FeedbackRecord]:
    """Returns joined feedback rows matching filters, newest first."""
    author_text, author_id = _author_filter_parts(author=author)
    rows = conn.execute(
        "SELECT f.reply_message_id, t.source_message_id, t.author_id, t.route, t.model, "
        "t.effort, t.question, t.answer, f.user_id, f.user_name, f.user_display_name, f.vote, "
        "f.reason_tag, f.reason_text, f.updated_at "
        "FROM reply_feedback AS f "
        "JOIN reply_turn AS t ON t.reply_message_id = f.reply_message_id "
        "WHERE (? IS NULL OR t.route = ?) "
        "AND (? IS NULL OR t.model = ?) "
        "AND (? = 0 OR f.user_id = t.author_id) "
        "AND (? IS NULL OR t.created_at >= ?) "
        "AND (? IS NULL OR LOWER(COALESCE(t.author_name, '')) = LOWER(?) "
        "     OR (? IS NOT NULL AND t.author_id = ?)) "
        "ORDER BY f.updated_at DESC",
        (
            route,
            route,
            model,
            model,
            1 if asker_only else 0,
            since,
            since,
            author_text,
            author_text,
            author_id,
            author_id,
        ),
    ).fetchall()
    return [FeedbackRecord(**dict(row)) for row in rows]


def _resolve_author_ids(conn: sqlite3.Connection, author: str | None) -> set[int]:
    """Resolves `--author` (username or numeric id) to all matching `reply_turn.author_id` values."""
    author_text, author_id = _author_filter_parts(author=author)
    if author_text is None:
        return set()
    ids: set[int] = set()
    if author_id is not None:
        ids.add(author_id)
    rows = conn.execute(
        "SELECT DISTINCT author_id FROM reply_turn WHERE LOWER(COALESCE(author_name, '')) = LOWER(?)",
        (author_text,),
    ).fetchall()
    ids.update(int(row["author_id"]) for row in rows)
    return ids


def _load_research(
    conn: sqlite3.Connection,
    since: str | None,
    author: str | None = None,
    model: str | None = None,
) -> list[ResearchRecord]:
    """Returns completed `research` rows matching `--since`, `--author`, and `--model`."""
    author_text, _ = _author_filter_parts(author=author)
    try:
        rows = conn.execute(
            "SELECT thread_id, owner_id, agent, input_tokens, output_tokens, "
            "cached_tokens, cost_usd, created_at "
            "FROM research "
            "WHERE phase = 'done' "
            "AND (? IS NULL OR created_at >= ?) "
            "AND (? IS NULL OR agent = ?) "
            "ORDER BY created_at ASC",
            (since, since, model, model),
        ).fetchall()
    except sqlite3.OperationalError:
        return []
    records = [ResearchRecord(**dict(row)) for row in rows]
    if author_text is None:
        return records
    allowed_ids = _resolve_author_ids(conn=conn, author=author)
    return [record for record in records if record.owner_id in allowed_ids]


def _filter_feedback(
    feedback: list[FeedbackRecord], down_only: bool, reason: str | None
) -> list[FeedbackRecord]:
    """Narrows feedback rows by `--down-only` and `--reason`."""
    return [
        item
        for item in feedback
        if (not down_only or item.vote == "down") and (reason is None or item.reason_tag == reason)
    ]


def _lookup_author_name(
    messages_conn: sqlite3.Connection | None, author_id: int, cache: dict[int, str | None]
) -> str | None:
    """Looks up the latest logged username for `author_id` in `messages.db` via its author index."""
    if author_id in cache:
        return cache[author_id]
    if messages_conn is None:
        cache[author_id] = None
        return None
    try:
        row = messages_conn.execute(
            "SELECT author FROM messages "
            "WHERE author_id = ? AND author IS NOT NULL AND author != '' "
            "ORDER BY created_at DESC LIMIT 1",
            (str(author_id),),
        ).fetchone()
    except sqlite3.Error:
        cache[author_id] = None
        return None
    name = str(row["author"]) if row is not None and row["author"] else None
    cache[author_id] = name
    return name


def _load_preceding_context(
    messages_conn: sqlite3.Connection | None, turn: TurnRecord, limit: int
) -> tuple[list[ContextMessage], str | None]:
    """Reads up to `limit` channel messages before `turn.source_message_id` from `messages.db`."""
    if limit <= 0:
        return [], None
    if messages_conn is None:
        return [], "messages.db not found"
    try:
        anchor = messages_conn.execute(
            "SELECT id, created_at FROM messages WHERE discord_message_id = ? LIMIT 1",
            (str(turn.source_message_id),),
        ).fetchone()
        if anchor is None:
            return [], "source message not found in messages.db"
        anchor_id = anchor["id"]
        anchor_created_at = anchor["created_at"]
        source_type = "dm" if turn.guild_id is None else None
        channel_key = str(turn.author_id if turn.guild_id is None else turn.channel_id)
        rows = messages_conn.execute(
            "SELECT author, author_id, content, created_at, attachments, stickers "
            "FROM messages "
            "WHERE (? IS NULL OR source_type = ?) AND channel_id = ? "
            "AND created_at <= ? AND (created_at < ? OR id < ?) "
            "ORDER BY created_at DESC, id DESC LIMIT ?",
            (
                source_type,
                source_type,
                channel_key,
                anchor_created_at,
                anchor_created_at,
                anchor_id,
                limit,
            ),
        ).fetchall()
    except sqlite3.Error:
        return [], "messages.db unreadable"
    messages = [
        ContextMessage(
            created_at=str(row["created_at"] or ""),
            author=str(row["author"] or ""),
            author_id=str(row["author_id"] or ""),
            content=str(row["content"] or ""),
            attachments=str(row["attachments"] or ""),
            stickers=str(row["stickers"] or ""),
        )
        for row in reversed(rows)
    ]
    return messages, None


def _snippet(text: str, limit: int = 48) -> str:
    """Flattens newlines and clips `text` to `limit` characters for compact table display."""
    flat = " ".join(text.split())
    return flat if len(flat) <= limit else f"{flat[: limit - 1]}…"


def _format_identity(
    user_id: int, username: str | None = None, display_name: str | None = None
) -> str:
    """Formats a Discord user identity as `display_name (@username, id)`, `username (id)`, or `id`."""
    if display_name and username and display_name != username:
        return f"{display_name} (@{username}, {user_id})"
    if display_name:
        return f"{display_name} ({user_id})"
    if username:
        return f"{username} ({user_id})"
    return str(user_id)


def _format_reason(tag: str | None, text: str | None) -> str:
    """Formats a downvote reason tag and optional detail for table or detail rendering."""
    if tag is None:
        return "-"
    label = REASON_LABELS.get(tag, tag)
    return f"{label}: {text}" if text else label


def _format_model_reasons(reasons: Counter[str]) -> str:
    """Formats per-model downvote reason counts as `太囉嗦x3, 其他x1` using ASCII `x`."""
    if not reasons:
        return "-"
    order = {tag: idx for idx, tag in enumerate(REASON_TAGS)}
    ordered = sorted(
        reasons.items(), key=lambda pair: (-pair[1], order.get(pair[0], len(REASON_TAGS)), pair[0])
    )
    return ", ".join(f"{REASON_LABELS.get(tag, tag)}x{count}" for tag, count in ordered)


def _format_media_markers(attachments: str, stickers: str) -> str:
    """Returns compact `[attachment]` / `[sticker]` markers when a logged message carried media."""
    attachment_count = len([part for part in attachments.split(";") if part.strip()])
    sticker_count = len([part for part in stickers.split(";") if part.strip()])
    markers: list[str] = []
    if attachment_count == 1:
        markers.append("[attachment]")
    elif attachment_count > 1:
        markers.append(f"[attachments x{attachment_count}]")
    if sticker_count == 1:
        markers.append("[sticker]")
    elif sticker_count > 1:
        markers.append(f"[stickers x{sticker_count}]")
    return " ".join(markers)


def _format_tokens(count: int) -> str:
    """Formats a token count compactly (`1.2M`, `12.3k`, or exact integer below 1,000)."""
    if count >= 1_000_000:
        return f"{count / 1_000_000:.1f}M"
    if count >= 1_000:
        return f"{count / 1_000:.1f}k"
    return str(count)


def _format_usd(amount: float | None) -> str:
    """Formats a USD cost with 4 decimals below $1 and 2 decimals at or above $1, or `-`."""
    if amount is None:
        return "-"
    if abs(amount) < 1.0:
        return f"${amount:.4f}"
    return f"${amount:.2f}"


def _effective_cached_tokens(cached_tokens: int | None, input_tokens: int | None) -> int:
    """Clamps one row's cached token count to `input_tokens` so multi-step search Cache% stays <= 100%."""
    if cached_tokens is None or cached_tokens <= 0 or input_tokens is None or input_tokens <= 0:
        return 0
    return min(cached_tokens, input_tokens)


def _format_cache_pct(cached: int, input_tokens: int) -> str:
    """Returns formatted cache-read percentage over total input tokens, or `-` when zero."""
    if input_tokens <= 0:
        return "-"
    return f"{cached / input_tokens * 100:.1f}%"


def _render_overview(
    turns: list[TurnRecord],
    feedback: list[FeedbackRecord],
    regenerated_parent_ids: set[int] | frozenset[int] = frozenset(),
    research: list[ResearchRecord] | None = None,
) -> Table:
    """Returns the top-level summary grid."""
    explicit = [item for item in feedback if item.reason_tag != "regen"]
    up = sum(1 for item in explicit if item.vote == "up")
    down = sum(1 for item in explicit if item.vote == "down")
    voters = len({item.user_id for item in explicit})
    regens = sum(1 for turn in turns if turn.reply_message_id in regenerated_parent_ids)
    regen_label = f"{regens} ({regens / len(turns) * 100:.1f}%)" if turns else "-"
    period = (
        f"{turns[0].created_at[:10]} - {turns[-1].created_at[:10]}"
        if turns
        else "no turns recorded"
    )
    token_turns = [turn for turn in turns if turn.input_tokens is not None]
    total_in = sum(turn.input_tokens or 0 for turn in token_turns)
    total_out = sum(turn.output_tokens or 0 for turn in token_turns)
    total_cached = sum(
        _effective_cached_tokens(cached_tokens=turn.cached_tokens, input_tokens=turn.input_tokens)
        for turn in token_turns
    )
    cache_label = (
        _format_cache_pct(cached=total_cached, input_tokens=total_in) if token_turns else "-"
    )
    avg_io_label = (
        f"{_format_tokens(count=round(total_in / len(token_turns)))} / "
        f"{_format_tokens(count=round(total_out / len(token_turns)))}"
        if token_turns
        else "-"
    )
    turn_costs = [turn.cost_usd for turn in turns if turn.cost_usd is not None]
    total_turn_cost = sum(turn_costs) if turn_costs else None
    avg_turn_cost = (total_turn_cost / len(turn_costs)) if total_turn_cost is not None else None
    spend_label = (
        f"{_format_usd(amount=total_turn_cost)} (avg {_format_usd(amount=avg_turn_cost)}/turn)"
        if total_turn_cost is not None
        else "-"
    )

    grid = Table.grid(padding=(0, 2))
    grid.add_column(style="bold cyan")
    grid.add_column()
    grid.add_row("period", Text(text=period))
    grid.add_row("turns", str(len(turns)))
    grid.add_row("votes", f"{len(explicit)}  (👍 {up} / 👎 {down}, {voters} voter(s))")
    grid.add_row("regens", regen_label)
    grid.add_row("avg in/out", f"{avg_io_label}  (cache {cache_label})")
    grid.add_row("spend", spend_label)
    if research:
        research_costs = [item.cost_usd for item in research if item.cost_usd is not None]
        research_cost_label = _format_usd(amount=sum(research_costs)) if research_costs else "-"
        grid.add_row("research", f"{len(research)} completed (total {research_cost_label})")
    return grid


def _latency_summary(durations: list[float]) -> tuple[str, str]:
    """Returns formatted `(p50, avg)` latency strings, or `("-", "-")` when empty."""
    if not durations:
        return "-", "-"
    ordered = sorted(durations)
    mid = len(ordered) // 2
    p50 = ordered[mid] if len(ordered) % 2 else (ordered[mid - 1] + ordered[mid]) / 2
    avg = sum(ordered) / len(ordered)
    return f"{p50:.1f}s", f"{avg:.1f}s"


def _model_telemetry_cells(group: list[TurnRecord]) -> tuple[str, str, str, str]:
    """Returns `(cache_pct, avg_in_out, avg_usd, total_usd)` formatted strings for one model group."""
    token_turns = [turn for turn in group if turn.input_tokens is not None]
    if token_turns:
        group_in = sum(turn.input_tokens or 0 for turn in token_turns)
        group_out = sum(turn.output_tokens or 0 for turn in token_turns)
        group_cached = sum(
            _effective_cached_tokens(
                cached_tokens=turn.cached_tokens, input_tokens=turn.input_tokens
            )
            for turn in token_turns
        )
        cache_label = _format_cache_pct(cached=group_cached, input_tokens=group_in)
        avg_io_label = (
            f"{_format_tokens(count=round(group_in / len(token_turns)))} / "
            f"{_format_tokens(count=round(group_out / len(token_turns)))}"
        )
    else:
        cache_label = "-"
        avg_io_label = "-"
    costs = [turn.cost_usd for turn in group if turn.cost_usd is not None]
    if costs:
        return (
            cache_label,
            avg_io_label,
            _format_usd(amount=sum(costs) / len(costs)),
            _format_usd(amount=sum(costs)),
        )
    return cache_label, avg_io_label, "-", "-"


def _render_model_summary(
    turns: list[TurnRecord],
    feedback: list[FeedbackRecord],
    regenerated_parent_ids: set[int] | frozenset[int] = frozenset(),
) -> Table:
    """Returns one row per `(route, model)` summarizing turns, votes, latency, tokens, cost, and reasons."""
    turn_counts: Counter[tuple[str, str]] = Counter((turn.route, turn.model) for turn in turns)
    regen_counts: Counter[tuple[str, str]] = Counter(
        (turn.route, turn.model)
        for turn in turns
        if turn.reply_message_id in regenerated_parent_ids
    )
    latencies: dict[tuple[str, str], list[float]] = defaultdict(list)
    turns_by_key: dict[tuple[str, str], list[TurnRecord]] = defaultdict(list)
    for turn in turns:
        key = (turn.route, turn.model)
        turns_by_key[key].append(turn)
        if turn.answer_seconds is not None:
            latencies[key].append(turn.answer_seconds)
    up_counts: Counter[tuple[str, str]] = Counter()
    down_counts: Counter[tuple[str, str]] = Counter()
    reason_counts: dict[tuple[str, str], Counter[str]] = defaultdict(Counter)
    for item in feedback:
        if item.reason_tag == "regen":
            continue
        key = (item.route, item.model)
        if item.vote == "up":
            up_counts[key] += 1
        else:
            down_counts[key] += 1
            if item.reason_tag is not None:
                reason_counts[key][item.reason_tag] += 1

    keys = sorted(
        set(turn_counts) | set(up_counts) | set(down_counts),
        key=lambda k: (k[0], -(up_counts[k] + down_counts[k]), -turn_counts[k], k[1]),
    )
    table = Table(title="By Model", box=box.SIMPLE_HEAVY, show_edge=False)
    for header, style, justify in (
        ("Route", None, "left"),
        ("Model", "bold", "left"),
        ("Turns", None, "right"),
        ("👍", "green", "right"),
        ("👎", "red", "right"),
        ("Appr", None, "right"),
        ("Regen", None, "right"),
        ("P50", None, "right"),
        ("Avg", None, "right"),
        ("Cache%", None, "right"),
        ("Avg In/Out", None, "right"),
        ("Avg $", None, "right"),
        ("Total $", None, "right"),
    ):
        table.add_column(header, style=style, justify=justify, no_wrap=True)
    table.add_column("Reasons")

    for key in keys:
        up, down = up_counts[key], down_counts[key]
        total = up + down
        total_turns = turn_counts[key]
        regens = regen_counts[key]
        p50_label, avg_label = _latency_summary(durations=latencies[key])
        cache_label, avg_io_label, avg_cost_label, total_cost_label = _model_telemetry_cells(
            group=turns_by_key[key]
        )
        table.add_row(
            Text(text=key[0]),
            Text(text=key[1]),
            str(total_turns),
            str(up),
            str(down),
            f"{up / total * 100:.1f}%" if total else "-",
            f"{regens} ({regens / total_turns * 100:.1f}%)" if total_turns else "-",
            p50_label,
            avg_label,
            cache_label,
            avg_io_label,
            avg_cost_label,
            total_cost_label,
            Text(text=_format_model_reasons(reasons=reason_counts[key])),
        )
    return table


class _UserUsageBucket(BaseModel):
    """Per-user aggregated turn, token, tool, media, and USD spend counters."""

    user_id: int = Field(..., description="Discord user id.")
    username: str | None = Field(default=None, description="Latest seen Discord username.")
    display_name: str | None = Field(default=None, description="Latest seen Discord display name.")
    qa_turns: int = Field(default=0, description="Count of QA turns.")
    img_turns: int = Field(default=0, description="Count of IMAGE turns.")
    vid_turns: int = Field(default=0, description="Count of VIDEO turns.")
    input_tokens: int = Field(
        default=0, description="Total input tokens across turns and research."
    )
    output_tokens: int = Field(
        default=0, description="Total output tokens across turns and research."
    )
    cached_tokens: int = Field(
        default=0, description="Total cached tokens across turns and research."
    )
    has_tokens: bool = Field(default=False, description="Whether any row recorded token counts.")
    search_queries: int = Field(default=0, description="Total web search queries.")
    has_search: bool = Field(default=False, description="Whether any turn recorded search count.")
    media_count: int = Field(
        default=0, description="Total generated media items (routes, inline media, research)."
    )
    total_cost_usd: float = Field(
        default=0.0, description="Combined reply-turn and research USD spend."
    )
    has_cost: bool = Field(default=False, description="Whether any row recorded USD cost.")

    @property
    def total_turns(self) -> int:
        """Returns total reply turns across QA, IMAGE, and VIDEO."""
        return self.qa_turns + self.img_turns + self.vid_turns

    def add_turn(self, turn: TurnRecord) -> None:
        """Accumulates one `reply_turn` row into this user's bucket."""
        if turn.author_name:
            self.username = turn.author_name
        if turn.author_display_name:
            self.display_name = turn.author_display_name
        if turn.route == "QA":
            self.qa_turns += 1
        elif turn.route == "IMAGE":
            self.img_turns += 1
            self.media_count += 1
        elif turn.route == "VIDEO":
            self.vid_turns += 1
            self.media_count += 1
        self._add_tokens_and_cost(
            input_tokens=turn.input_tokens,
            output_tokens=turn.output_tokens,
            cached_tokens=turn.cached_tokens,
            cost_usd=turn.cost_usd,
        )
        if turn.web_search_queries is not None:
            self.has_search = True
            self.search_queries += turn.web_search_queries
        self.media_count += (
            int(bool(turn.inline_voice))
            + (turn.inline_images or 0)
            + int(bool(turn.inline_music))
            + int(bool(turn.inline_video))
        )

    def add_research(self, item: ResearchRecord) -> None:
        """Accumulates one completed `research` row into this user's bucket."""
        self.media_count += 1
        self._add_tokens_and_cost(
            input_tokens=item.input_tokens,
            output_tokens=item.output_tokens,
            cached_tokens=item.cached_tokens,
            cost_usd=item.cost_usd,
        )

    def _add_tokens_and_cost(
        self,
        input_tokens: int | None,
        output_tokens: int | None,
        cached_tokens: int | None,
        cost_usd: float | None,
    ) -> None:
        """Accumulates optional token counts and USD spend."""
        if input_tokens is not None:
            self.has_tokens = True
            self.input_tokens += input_tokens
            self.output_tokens += output_tokens or 0
            self.cached_tokens += _effective_cached_tokens(
                cached_tokens=cached_tokens, input_tokens=input_tokens
            )
        if cost_usd is not None:
            self.has_cost = True
            self.total_cost_usd += cost_usd


def _render_user_summary(
    turns: list[TurnRecord], research: list[ResearchRecord] | None = None, limit: int = 20
) -> Table | None:
    """Returns top `limit` users ordered by total USD spend desc, then turns desc, or None if empty."""
    buckets: dict[int, _UserUsageBucket] = {}
    for turn in turns:
        bucket = buckets.setdefault(turn.author_id, _UserUsageBucket(user_id=turn.author_id))
        bucket.add_turn(turn=turn)
    for item in research or ():
        bucket = buckets.setdefault(item.owner_id, _UserUsageBucket(user_id=item.owner_id))
        bucket.add_research(item=item)
    if not buckets:
        return None

    ordered = sorted(
        buckets.values(),
        key=lambda b: (
            -(b.total_cost_usd if b.has_cost else -1.0),
            -b.total_turns,
            -b.media_count,
            b.user_id,
        ),
    )[:limit]

    table = Table(title="User Usage & Spend", box=box.SIMPLE_HEAVY, show_edge=False)
    table.add_column("User", style="bold")
    for header in ("Turns (QA/IMG/VID)", "In / Out Tok", "Cache%", "Search", "Media", "Total $"):
        table.add_column(header, justify="right", no_wrap=True)

    for bucket in ordered:
        identity = _format_identity(
            user_id=bucket.user_id, username=bucket.username, display_name=bucket.display_name
        )
        io_label = (
            f"{_format_tokens(count=bucket.input_tokens)} / "
            f"{_format_tokens(count=bucket.output_tokens)}"
            if bucket.has_tokens
            else "-"
        )
        cache_label = (
            _format_cache_pct(cached=bucket.cached_tokens, input_tokens=bucket.input_tokens)
            if bucket.has_tokens
            else "-"
        )
        table.add_row(
            Text(text=identity),
            f"{bucket.total_turns} ({bucket.qa_turns}/{bucket.img_turns}/{bucket.vid_turns})",
            io_label,
            cache_label,
            str(bucket.search_queries) if bucket.has_search else "-",
            str(bucket.media_count),
            _format_usd(amount=bucket.total_cost_usd) if bucket.has_cost else "-",
        )
    return table


def _render_pairwise(
    scope_turns: list[TurnRecord],
    scope_feedback: list[FeedbackRecord],
    model_filter: str | None = None,
) -> Table | None:
    """Returns a head-to-head table for `R1 (M1) -> R2 (M2)` regen edges, or None if none exist."""
    turns_by_id = {turn.reply_message_id: turn for turn in scope_turns}
    regenerated_parent_ids = {
        turn.regen_of_reply_message_id
        for turn in scope_turns
        if turn.regen_of_reply_message_id is not None
    }
    votes_by_reply: dict[int, list[FeedbackRecord]] = defaultdict(list)
    for item in scope_feedback:
        votes_by_reply[item.reply_message_id].append(item)

    stats: dict[tuple[str, str], PairwiseStats] = defaultdict(PairwiseStats)
    for child in scope_turns:
        if child.regen_of_reply_message_id is None:
            continue
        parent = turns_by_id.get(child.regen_of_reply_message_id)
        if parent is None:
            continue
        if model_filter is not None and model_filter not in (parent.model, child.model):
            continue
        child_votes = votes_by_reply.get(child.reply_message_id, [])
        has_down = any(vote.vote == "down" for vote in child_votes)
        has_up = any(vote.vote == "up" for vote in child_votes)
        has_further_regen = child.reply_message_id in regenerated_parent_ids
        bucket = stats[(parent.model, child.model)]
        bucket.pairs += 1
        if has_down or has_further_regen:
            bucket.both_failed += 1
        elif has_up:
            bucket.explicit_win += 1
        else:
            bucket.soft_accept += 1

    if not stats:
        return None

    table = Table(title="Pairwise", box=box.SIMPLE_HEAVY, show_edge=False)
    table.add_column("From", style="bold", no_wrap=True)
    table.add_column("To", style="bold", no_wrap=True)
    table.add_column("Pairs", justify="right", no_wrap=True)
    table.add_column("Explicit Win", justify="right", style="green", no_wrap=True)
    table.add_column("Soft Accept", justify="right", no_wrap=True)
    table.add_column("Both Failed", justify="right", style="red", no_wrap=True)
    table.add_column("Accept Rate", justify="right", no_wrap=True)

    ordered = sorted(stats.items(), key=lambda entry: (-entry[1].pairs, entry[0][0], entry[0][1]))
    for (from_model, to_model), bucket in ordered:
        accept_rate = f"{(bucket.explicit_win + bucket.soft_accept) / bucket.pairs * 100:.1f}%"
        table.add_row(
            Text(text=from_model),
            Text(text=to_model),
            str(bucket.pairs),
            str(bucket.explicit_win),
            str(bucket.soft_accept),
            str(bucket.both_failed),
            accept_rate,
        )
    return table


def _render_details(
    feedback: list[FeedbackRecord], down_only: bool, reason: str | None, limit: int
) -> Table:
    """Returns recent feedback rows with voter, model, reason, question, and answer snippets."""
    shown = _filter_feedback(feedback=feedback, down_only=down_only, reason=reason)[:limit]
    title = f"Recent Feedback ({len(shown)} shown)"
    table = Table(title=title, box=box.SIMPLE_HEAVY, show_edge=False)
    table.add_column("Time")
    table.add_column("Reply ID", no_wrap=True)
    table.add_column("Model")
    table.add_column("Voter")
    table.add_column("Vote")
    table.add_column("Reason")
    table.add_column("Question")
    table.add_column("Answer")
    for item in shown:
        model_label = f"{item.model} ({item.effort})" if item.effort else item.model
        voter_identity = _format_identity(
            user_id=item.user_id, username=item.user_name, display_name=item.user_display_name
        )
        voter_label = f"{voter_identity} *" if item.is_asker else voter_identity
        vote_label = Text(
            text="👍" if item.vote == "up" else "👎", style="green" if item.vote == "up" else "red"
        )
        table.add_row(
            Text(text=item.updated_at[:16].replace("T", " ")),
            str(item.reply_message_id),
            Text(text=model_label),
            Text(text=voter_label),
            vote_label,
            Text(text=_format_reason(tag=item.reason_tag, text=item.reason_text)),
            Text(text=_snippet(text=item.question)),
            Text(text=_snippet(text=item.answer)),
        )
    return table


def _render_context_panel(messages: list[ContextMessage]) -> Panel:
    """Renders preceding channel messages as a literal-text Rich panel."""
    body = Text()
    for index, msg in enumerate(messages):
        if index > 0:
            body.append("\n")
        sender = f"{msg.author} ({msg.author_id})" if msg.author else msg.author_id or "unknown"
        markers = _format_media_markers(attachments=msg.attachments, stickers=msg.stickers)
        parts = [part for part in (msg.content.strip(), markers) if part]
        text_body = " ".join(parts) if parts else "(empty)"
        body.append(f"[{msg.created_at}] ", style="dim")
        body.append(sender, style="bold")
        body.append(": ")
        body.append(text_body)
    return Panel(renderable=body, title=f"Context (preceding {len(messages)})", border_style="dim")


def _format_tokens_summary(turn: TurnRecord) -> str | None:
    """Formats token, cache, and cost telemetry for `--show`, or None when unrecorded."""
    if turn.input_tokens is None and turn.cost_usd is None:
        return None
    parts: list[str] = []
    if turn.input_tokens is not None:
        cache_bits: list[str] = []
        if turn.cached_tokens:
            cache_pct = _format_cache_pct(
                cached=_effective_cached_tokens(
                    cached_tokens=turn.cached_tokens, input_tokens=turn.input_tokens
                ),
                input_tokens=turn.input_tokens,
            )
            cache_bits.append(f"cached {turn.cached_tokens:,} ({cache_pct})")
        if turn.cache_write_tokens:
            cache_bits.append(f"write {turn.cache_write_tokens:,}")
        cache_suffix = f" [{', '.join(cache_bits)}]" if cache_bits else ""
        parts.append(f"in {turn.input_tokens:,}{cache_suffix} / out {(turn.output_tokens or 0):,}")
    if turn.cost_usd is not None:
        parts.append(_format_usd(amount=turn.cost_usd))
    return " · ".join(parts)


def _format_context_summary(turn: TurnRecord) -> str | None:
    """Formats history, media, link, and memory context flags for `--show`, or None."""
    parts: list[str] = []
    if turn.history_count is not None:
        anchor_notes = {True: " (anchor reused)", False: " (anchor fresh)"}
        parts.append(f"hist {turn.history_count}{anchor_notes.get(turn.anchor_reused, '')}")
    if turn.media_parts is not None:
        parts.append(f"media {turn.media_parts}")
    if turn.link_blocks is not None:
        parts.append(f"links {turn.link_blocks}")
    mem_inputs = (turn.has_server_memory, turn.has_user_memory, turn.has_tone)
    if any(flag is not None for flag in mem_inputs) or turn.memory_users_count is not None:
        flags = [name for name, on in zip(("srv", "usr", "tone"), mem_inputs, strict=True) if on]
        mem_label = "/".join(flags) if flags else "none"
        if turn.memory_users_count is not None:
            mem_label = f"{mem_label} ({turn.memory_users_count}u)"
        parts.append(f"mem {mem_label}")
    return " · ".join(parts) if parts else None


def _format_inline_media_summary(turn: TurnRecord) -> str | None:
    """Formats inline media side-effects for `--show`, or None when all columns are NULL."""
    fields = (
        turn.inline_voice,
        turn.inline_images,
        turn.inline_music,
        turn.inline_video,
        turn.inline_research,
    )
    if all(value is None for value in fields):
        return None
    tags = [
        label
        for label, active in (
            ("voice", bool(turn.inline_voice)),
            (f"images x{turn.inline_images}", bool(turn.inline_images)),
            ("music", bool(turn.inline_music)),
            ("video", bool(turn.inline_video)),
            ("research", bool(turn.inline_research)),
        )
        if active
    ]
    return ", ".join(tags) if tags else "none"


def _append_telemetry_rows(meta: Table, turn: TurnRecord) -> None:
    """Appends concise telemetry metadata rows to `meta` for `--show` when recorded."""
    dispatch_parts = [
        part
        for part in (
            (
                f"requested {turn.requested_model}"
                f"{' (fallback)' if turn.requested_model != turn.model else ''}"
                if turn.requested_model is not None
                else None
            ),
            (
                ("stream" if turn.streaming else "non-stream")
                if turn.streaming is not None
                else None
            ),
        )
        if part is not None
    ]
    if dispatch_parts:
        meta.add_row("dispatch", Text(text=" · ".join(dispatch_parts)))

    latency_parts = [
        part
        for part in (
            f"TTFR {turn.first_reasoning_seconds:.2f}s"
            if turn.first_reasoning_seconds is not None
            else None,
            f"TTFT {turn.first_token_seconds:.2f}s"
            if turn.first_token_seconds is not None
            else None,
            f"reasoning {turn.reasoning_chars:,} chars"
            if turn.reasoning_chars is not None
            else None,
        )
        if part is not None
    ]
    if latency_parts:
        meta.add_row("timing / thinking", Text(text=" · ".join(latency_parts)))

    for label, summary in (
        ("tokens / cost", _format_tokens_summary(turn=turn)),
        ("context", _format_context_summary(turn=turn)),
        (
            "tools",
            (
                f"search {'-' if turn.web_search_queries is None else turn.web_search_queries} · "
                f"fetch {'-' if turn.url_fetches is None else turn.url_fetches} · "
                f"cite {'-' if turn.url_citations is None else turn.url_citations}"
            )
            if any(
                val is not None
                for val in (turn.web_search_queries, turn.url_fetches, turn.url_citations)
            )
            else None,
        ),
        ("inline_media", _format_inline_media_summary(turn=turn)),
    ):
        if summary is not None:
            meta.add_row(label, Text(text=summary))


def _show_turn(  # noqa: PLR0913 -- scene rendering reads both DBs, cache, context cap, and console
    conn: sqlite3.Connection,
    messages_conn: sqlite3.Connection | None,
    reply_message_id: int,
    context_limit: int,
    author_cache: dict[int, str | None],
    out: Console,
) -> None:
    """Prints full metadata, preceding context, Q&A, and every vote on `reply_message_id`."""
    row = conn.execute(
        f"SELECT {_TURN_COLUMNS} FROM reply_turn WHERE reply_message_id = ?",  # noqa: S608 -- fixed column list constant
        (reply_message_id,),
    ).fetchone()
    if row is None:
        raise SystemExit(f"no reply_turn found for reply_message_id={reply_message_id}")
    turn = TurnRecord(**dict(row))
    child_row = conn.execute(
        "SELECT reply_message_id FROM reply_turn WHERE regen_of_reply_message_id = ? LIMIT 1",
        (reply_message_id,),
    ).fetchone()
    child_reply_id = int(child_row["reply_message_id"]) if child_row is not None else None
    vote_rows = conn.execute(
        "SELECT user_id, user_name, user_display_name, vote, reason_tag, reason_text, updated_at "
        "FROM reply_feedback WHERE reply_message_id = ? ORDER BY updated_at ASC",
        (reply_message_id,),
    ).fetchall()
    votes = [VoteRecord(**dict(vote_row)) for vote_row in vote_rows]

    author_name = turn.author_name or _lookup_author_name(
        messages_conn=messages_conn, author_id=turn.author_id, cache=author_cache
    )
    asker_identity = _format_identity(
        user_id=turn.author_id, username=author_name, display_name=turn.author_display_name
    )
    location = (
        f"DM / {turn.channel_id}"
        if turn.guild_id is None
        else f"{turn.guild_id} / {turn.channel_id}"
    )

    meta = Table.grid(padding=(0, 2))
    meta.add_column(style="bold cyan")
    meta.add_column()
    meta.add_row("reply_message_id", str(turn.reply_message_id))
    meta.add_row("source_message_id", str(turn.source_message_id))
    if turn.regen_of_reply_message_id is not None:
        meta.add_row("regen_of", str(turn.regen_of_reply_message_id))
    if child_reply_id is not None:
        meta.add_row("regenerated_to", str(child_reply_id))
    meta.add_row("route / surface", Text(text=f"{turn.route} / {turn.surface}"))
    meta.add_row(
        "model / effort / backend",
        Text(text=f"{turn.model} / {turn.effort or '-'} / {turn.backend}"),
    )
    meta.add_row(
        "answer_seconds", f"{turn.answer_seconds:.1f}s" if turn.answer_seconds is not None else "-"
    )
    _append_telemetry_rows(meta=meta, turn=turn)
    meta.add_row("asker", Text(text=asker_identity))
    meta.add_row("guild / channel", Text(text=location))
    meta.add_row("created_at", Text(text=turn.created_at))
    out.print(meta)

    if context_limit > 0:
        context_messages, unavailable = _load_preceding_context(
            messages_conn=messages_conn, turn=turn, limit=context_limit
        )
        if context_messages:
            out.print(_render_context_panel(messages=context_messages))
        elif unavailable is not None:
            out.print(Text(text=f"Context: unavailable ({unavailable})", style="dim"))

    out.print(
        Panel(
            renderable=Text(text=turn.question or "(empty)"),
            title=Text(text=f"Question ({asker_identity})"),
            border_style="cyan",
        )
    )
    out.print(
        Panel(renderable=Text(text=turn.answer or "(empty)"), title="Answer", border_style="green")
    )

    vote_table = Table(title="Votes", box=box.SIMPLE_HEAVY, show_edge=False)
    vote_table.add_column("Time")
    vote_table.add_column("Voter")
    vote_table.add_column("Vote")
    vote_table.add_column("Reason")
    for vote in votes:
        voter_identity = _format_identity(
            user_id=vote.user_id, username=vote.user_name, display_name=vote.user_display_name
        )
        voter = f"{voter_identity} (asker)" if vote.user_id == turn.author_id else voter_identity
        vote_table.add_row(
            Text(text=vote.updated_at[:19].replace("T", " ")),
            Text(text=voter),
            "👍" if vote.vote == "up" else "👎",
            Text(text=_format_reason(tag=vote.reason_tag, text=vote.reason_text)),
        )
    out.print(vote_table)


def _inspect_turns(  # noqa: PLR0913 -- batch scene inspection carries DBs, filtered feedback, and limits
    conn: sqlite3.Connection,
    messages_conn: sqlite3.Connection | None,
    feedback: list[FeedbackRecord],
    down_only: bool,
    reason: str | None,
    limit: int,
    context_limit: int,
    out: Console,
) -> None:
    """Prints deduplicated full-scene cards for feedback turns matching the active filters."""
    filtered = _filter_feedback(feedback=feedback, down_only=down_only, reason=reason)
    reply_ids: list[int] = []
    seen: set[int] = set()
    for item in filtered:
        if len(reply_ids) >= limit:
            break
        if item.reply_message_id not in seen:
            seen.add(item.reply_message_id)
            reply_ids.append(item.reply_message_id)
    if not reply_ids:
        out.print(Text(text="No matching feedback turns.", style="dim"))
        return

    author_cache: dict[int, str | None] = {}
    for index, reply_id in enumerate(reply_ids, start=1):
        out.rule(title=Text(text=f"[{index}/{len(reply_ids)}] reply {reply_id}"))
        _show_turn(
            conn=conn,
            messages_conn=messages_conn,
            reply_message_id=reply_id,
            context_limit=context_limit,
            author_cache=author_cache,
            out=out,
        )


def _build_parser() -> argparse.ArgumentParser:
    """Returns the CLI argument parser for `uv run feedback-report`."""
    parser = argparse.ArgumentParser(
        description="Inspect reply_turn snapshots and user feedback in data/database/reply.db."
    )
    parser.add_argument("--db", type=Path, default=DEFAULT_DB_PATH, help="Path to reply.db.")
    parser.add_argument(
        "--messages-db",
        type=Path,
        default=DEFAULT_MESSAGES_DB_PATH,
        help="Path to messages.db for preceding context and author-name fallback.",
    )
    parser.add_argument(
        "--route", choices=("QA", "IMAGE", "VIDEO"), default=None, help="Filter by reply route."
    )
    parser.add_argument("--model", default=None, help="Filter by exact recorded model name.")
    parser.add_argument(
        "--author",
        default=None,
        help="Filter by prompt author username (case-insensitive) or numeric author_id.",
    )
    parser.add_argument(
        "--down-only", action="store_true", help="Show only thumbs-down rows in details / inspect."
    )
    parser.add_argument(
        "--asker-only",
        action="store_true",
        help="Include only votes by the original prompt author.",
    )
    parser.add_argument(
        "--reason",
        choices=REASON_TAGS,
        default=None,
        help="Filter detail / inspect rows by downvote reason tag.",
    )
    parser.add_argument(
        "--since",
        default=None,
        metavar="YYYY-MM-DD",
        help="Include only turns created on or after this date (YYYY-MM-DD).",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=30,
        help="Maximum detail rows or inspected turns (default: 30).",
    )
    parser.add_argument(
        "--context",
        type=int,
        default=5,
        help="Preceding channel messages to read from messages.db in --show / --inspect (default: 5).",
    )
    parser.add_argument(
        "--inspect",
        action="store_true",
        help="Print batch full-scene cards for matching feedback turns instead of summary tables.",
    )
    parser.add_argument(
        "--show",
        type=int,
        default=None,
        metavar="REPLY_MESSAGE_ID",
        help="Show the full scene, question, answer, and votes for one reply_message_id.",
    )
    return parser


def run_report(argv: list[str] | None = None, out: Console | None = None) -> None:
    """Parses CLI arguments and renders the feedback report to `out`."""
    parser = _build_parser()
    args = parser.parse_args(args=argv)
    try:
        since = _validate_since(value=args.since)
    except ValueError:
        parser.error("--since must be in YYYY-MM-DD format")
    if args.limit < 0:
        parser.error("--limit must be >= 0")
    if args.context < 0:
        parser.error("--context must be >= 0")

    target = _resolve_console(out=out)
    conn = _connect_readonly(db_path=args.db)
    messages_conn = _connect_optional_readonly(db_path=args.messages_db)
    try:
        try:
            if args.show is not None:
                _show_turn(
                    conn=conn,
                    messages_conn=messages_conn,
                    reply_message_id=args.show,
                    context_limit=args.context,
                    author_cache={},
                    out=target,
                )
                return
            scope_turns = _load_turns(
                conn=conn, route=args.route, model=None, since=since, author=args.author
            )
            scope_feedback = _load_feedback(
                conn=conn,
                route=args.route,
                model=None,
                asker_only=args.asker_only,
                since=since,
                author=args.author,
            )
            research = (
                []
                if args.route is not None
                else _load_research(conn=conn, since=since, author=args.author, model=args.model)
            )
        except sqlite3.OperationalError as exc:
            raise SystemExit(
                f"reply feedback tables missing in {args.db} (run migrations first): {exc}"
            ) from exc
        turns = (
            scope_turns
            if args.model is None
            else [turn for turn in scope_turns if turn.model == args.model]
        )
        feedback = (
            scope_feedback
            if args.model is None
            else [item for item in scope_feedback if item.model == args.model]
        )
        if args.inspect:
            _inspect_turns(
                conn=conn,
                messages_conn=messages_conn,
                feedback=feedback,
                down_only=args.down_only,
                reason=args.reason,
                limit=args.limit,
                context_limit=args.context,
                out=target,
            )
            return
    finally:
        conn.close()
        if messages_conn is not None:
            messages_conn.close()

    regenerated_parent_ids = {
        turn.regen_of_reply_message_id
        for turn in scope_turns
        if turn.regen_of_reply_message_id is not None
    }
    target.print(
        _render_overview(
            turns=turns,
            feedback=feedback,
            regenerated_parent_ids=regenerated_parent_ids,
            research=research,
        )
    )
    target.print()
    target.print(
        _render_model_summary(
            turns=turns, feedback=feedback, regenerated_parent_ids=regenerated_parent_ids
        )
    )
    user_summary = _render_user_summary(turns=turns, research=research)
    if user_summary is not None:
        target.print()
        target.print(user_summary)
    pairwise = _render_pairwise(
        scope_turns=scope_turns, scope_feedback=scope_feedback, model_filter=args.model
    )
    if pairwise is not None:
        target.print()
        target.print(pairwise)
    target.print()
    target.print(
        _render_details(
            feedback=feedback, down_only=args.down_only, reason=args.reason, limit=args.limit
        )
    )


def main() -> None:
    """Entry point for `uv run feedback-report`."""
    run_report()


if __name__ == "__main__":
    main()
