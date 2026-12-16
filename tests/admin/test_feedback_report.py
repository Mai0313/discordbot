"""Tests for the offline `uv run feedback-report` CLI."""

from io import StringIO
from pathlib import Path
import sqlite3

import pytest
from rich.console import Console

from discordbot.admin.feedback_report import (
    run_report,
    _format_identity,
    _resolve_console,
    _render_model_summary,
)


def _seed_db(db_path: Path) -> None:
    """Populates a migrated `reply.db` copy with turns and feedback rows."""
    conn = sqlite3.connect(database=db_path)
    try:
        conn.execute(
            """
            INSERT INTO reply_turn (
                reply_message_id, source_message_id, guild_id, channel_id, author_id,
                author_name, author_display_name, surface, route, model, effort, backend,
                question, answer, created_at
            ) VALUES
                (101, 1001, 1, 10, 500, 'mai9999', '麥麥', 'gateway', 'QA', 'gemini-4-neon',
                 'medium', 'responses', 'Explain WAL mode',
                 'WAL lets readers and writers run together.', '2026-11-20T10:00:00+08:00'),
                (102, 1002, 1, 10, 500, NULL, NULL, 'ask', 'QA', 'gemini-4-carbon',
                 'high', 'responses', 'Fix my async bug',
                 'Await the coroutine before returning.', '2026-11-20T11:00:00+08:00'),
                (103, 1003, 1, 10, 600, 'catlover', 'catlover', 'gateway', 'IMAGE',
                 'gemini-nano-banana-2.1', '', 'responses', 'Draw a cat',
                 'Here is your cat!', '2026-11-18T12:00:00+08:00'),
                (105, 1005, NULL, 999, 800, 'dmuser', 'DM Nick', 'gateway', 'QA',
                 'gemini-4-neon', 'low', 'responses', 'Remember what I said earlier?',
                 'Yes, you asked about Rust lifetimes.', '2026-11-21T09:00:00+08:00')
            """
        )
        conn.execute(
            """
            INSERT INTO reply_feedback (
                reply_message_id, user_id, user_name, user_display_name, vote,
                reason_tag, reason_text, created_at, updated_at
            ) VALUES
                (101, 500, 'mai9999', '麥麥', 'up', NULL, NULL,
                 '2026-11-20T10:01:00+08:00', '2026-11-20T10:01:00+08:00'),
                (102, 500, 'mai9999', '麥麥', 'down', 'inaccurate', NULL,
                 '2026-11-20T11:02:00+08:00', '2026-11-20T11:02:00+08:00'),
                (102, 777, 'bystander', NULL, 'down', 'other', 'wrong line number',
                 '2026-11-20T11:05:00+08:00', '2026-11-20T11:05:00+08:00'),
                (105, 800, 'dmuser', 'DM Nick', 'down', 'verbose', NULL,
                 '2026-11-21T09:02:00+08:00', '2026-11-21T09:02:00+08:00')
            """
        )
        conn.commit()
    finally:
        conn.close()


def _seed_messages_db(db_path: Path) -> None:
    """Populates a migrated `messages.db` copy with guild and DM channel history."""
    conn = sqlite3.connect(database=db_path)
    try:
        conn.execute(
            """
            INSERT INTO messages (
                discord_message_id, source_type, author, author_id, content, created_at,
                channel_name, channel_id, attachments, stickers
            ) VALUES
                ('990', 'guild', 'other_chan', '900', 'Unrelated channel message',
                 '2026-11-20 01:55:00', 'channel_other_20', '20', '', ''),
                ('995', 'guild', 'alice', '501', 'First context line',
                 '2026-11-20 01:57:00', 'channel_general_10', '10',
                 'https://cdn.example/a.png;https://cdn.example/b.png', ''),
                ('996', 'guild', 'bob', '502', '',
                 '2026-11-20 01:58:00', 'channel_general_10', '10',
                 '', 'https://cdn.example/sticker.png'),
                ('997', 'guild', 'mai9999', '500', 'Same-second earlier message [/] [b]',
                 '2026-11-20 02:00:00', 'channel_general_10', '10',
                 'https://cdn.example/c.png', ''),
                ('1001', 'guild', 'mai9999', '500', 'Explain WAL mode',
                 '2026-11-20 02:00:00', 'channel_general_10', '10', '', ''),
                ('1009', 'guild', 'later_user', '503', 'Message after source',
                 '2026-11-20 02:01:00', 'channel_general_10', '10', '', ''),
                ('2001', 'dm', 'dmuser', '800', 'Earlier DM about Rust lifetimes',
                 '2026-11-21 00:58:00', 'DM_dmuser_800', '800', '', ''),
                ('1005', 'dm', 'dmuser', '800', 'Remember what I said earlier?',
                 '2026-11-21 01:00:00', 'DM_dmuser_800', '800', '', '')
            """
        )
        conn.commit()
    finally:
        conn.close()


def _copy_reply_db(tmp_path: Path, migrated_databases: dict[str, Path]) -> Path:
    """Copies the migrated `reply.db` template into `tmp_path` and seeds sample rows."""
    db_path = tmp_path / "reply.db"
    db_path.write_bytes(migrated_databases["reply"].read_bytes())
    _seed_db(db_path=db_path)
    return db_path


def _copy_messages_db(tmp_path: Path, migrated_databases: dict[str, Path]) -> Path:
    """Copies the migrated `messages.db` template into `tmp_path` and seeds channel history."""
    db_path = tmp_path / "messages.db"
    db_path.write_bytes(migrated_databases["messages"].read_bytes())
    _seed_messages_db(db_path=db_path)
    return db_path


def _capture(argv: list[str], width: int = 240) -> str:
    """Runs `run_report` into an in-memory Rich console and returns plain output."""
    buf = StringIO()
    console = Console(file=buf, width=width, force_terminal=False, color_system=None)
    run_report(argv=argv, out=console)
    return buf.getvalue()


def test_feedback_report_summarizes_by_model_and_filters(
    tmp_path: Path, migrated_databases: dict[str, Path]
) -> None:
    """Default view prints collapsed ASCII reasons, answer snippets, and supports filters."""
    db_path = _copy_reply_db(tmp_path=tmp_path, migrated_databases=migrated_databases)

    full = _capture(argv=["--db", str(db_path), "--messages-db", str(tmp_path / "none.db")])
    assert "gemini-4-neon" in full
    assert "gemini-4-carbon" in full
    assert "gemini-nano-banana-2.1" in full
    assert "Appr" in full
    assert "Reasons" in full
    assert "Answer" in full
    assert "資訊錯誤x1, 其他x1" in full
    assert "太囉嗦x1" in full
    assert "\u00d7" not in full
    assert "wrong line number" in full
    assert "WAL lets readers and writers run together." in full
    assert "麥麥 (@mai9999, 500) *" in full
    assert "bystander (777)" in full

    asker_down = _capture(
        argv=[
            "--db",
            str(db_path),
            "--messages-db",
            str(tmp_path / "none.db"),
            "--route",
            "QA",
            "--down-only",
            "--asker-only",
        ]
    )
    assert "麥麥 (@mai9999, 500) *" in asker_down
    assert "bystander" not in asker_down
    assert "gemini-nano-banana-2.1" not in asker_down

    reason_filtered = _capture(
        argv=[
            "--db",
            str(db_path),
            "--messages-db",
            str(tmp_path / "none.db"),
            "--reason",
            "verbose",
        ]
    )
    assert "DM Nick (@dmuser, 800) *" in reason_filtered
    assert "wrong line number" not in reason_filtered

    since_filtered = _capture(
        argv=[
            "--db",
            str(db_path),
            "--messages-db",
            str(tmp_path / "none.db"),
            "--since",
            "2026-11-20",
        ]
    )
    assert "gemini-nano-banana-2.1" not in since_filtered
    assert "gemini-4-carbon" in since_filtered


def test_feedback_report_no_wrap_and_non_terminal_widening(
    tmp_path: Path, migrated_databases: dict[str, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Key summary/detail columns disable wrapping and non-terminal consoles widen to at least 160."""
    table = _render_model_summary(turns=[], feedback=[])
    no_wrap_headers = {col.header: col.no_wrap for col in table.columns}
    for header in (
        "Route",
        "Model",
        "Turns",
        "👍",
        "👎",
        "Appr",
        "Regen",
        "P50",
        "Avg",
        "Cache%",
        "Avg In/Out",
        "Avg $",
        "Total $",
    ):
        assert no_wrap_headers[header] is True
    justify_by_header = {col.header: col.justify for col in table.columns}
    assert justify_by_header["P50"] == "right"
    assert justify_by_header["Avg"] == "right"
    assert justify_by_header["Cache%"] == "right"
    assert justify_by_header["Total $"] == "right"

    db_path = _copy_reply_db(tmp_path=tmp_path, migrated_databases=migrated_databases)
    narrow = _capture(
        argv=["--db", str(db_path), "--messages-db", str(tmp_path / "none.db")], width=130
    )
    assert "gemini-nano-banana-2.1" in narrow
    assert "gemini-4-carbon" in narrow

    class _FakeConsole:
        def __init__(self, width: int = 80) -> None:
            self.width = width
            self.is_terminal = False

    monkeypatch.setattr("discordbot.admin.feedback_report.Console", _FakeConsole)
    widened = _resolve_console(out=None)
    assert widened.width == 160


def test_feedback_report_show_reads_guild_and_dm_context_and_falls_back_author(
    tmp_path: Path, migrated_databases: dict[str, Path]
) -> None:
    """`--show` prints preceding guild/DM messages, media markers, and falls back author name."""
    db_path = _copy_reply_db(tmp_path=tmp_path, migrated_databases=migrated_databases)
    msg_db = _copy_messages_db(tmp_path=tmp_path, migrated_databases=migrated_databases)

    # Guild turn with preceding context (including same-second id tie-break, attachments, stickers).
    guild_scene = _capture(
        argv=[
            "--db",
            str(db_path),
            "--messages-db",
            str(msg_db),
            "--show",
            "101",
            "--context",
            "5",
        ]
    )
    assert "麥麥 (@mai9999, 500)" in guild_scene
    assert "First context line [attachments x2]" in guild_scene
    assert "bob (502): [sticker]" in guild_scene
    assert "Same-second earlier message [/] [b] [attachment]" in guild_scene
    assert "Unrelated channel message" not in guild_scene
    assert "Message after source" not in guild_scene
    assert guild_scene.index("First context line") < guild_scene.index("Same-second earlier")

    # Older turn with author_name IS NULL and `/ask` source_message_id absent from messages.db.
    older_scene = _capture(
        argv=["--db", str(db_path), "--messages-db", str(msg_db), "--show", "102"]
    )
    assert "mai9999 (500)" in older_scene
    assert "Fix my async bug" in older_scene
    assert "Await the coroutine before returning." in older_scene
    assert "麥麥 (@mai9999, 500) (asker)" in older_scene
    assert "bystander (777)" in older_scene
    assert "wrong line number" in older_scene
    assert "source message not found in messages.db" in older_scene

    # DM turn queries source_type='dm' AND channel_id=str(turn.author_id).
    dm_scene = _capture(argv=["--db", str(db_path), "--messages-db", str(msg_db), "--show", "105"])
    assert "DM / 999" in dm_scene
    assert "Earlier DM about Rust lifetimes" in dm_scene
    assert "DM Nick (@dmuser, 800)" in dm_scene
    assert "DM Nick (@dmuser, 800) (asker)" in dm_scene


def test_feedback_report_inspect_deduplicates_turns_and_degrades_without_messages_db(
    tmp_path: Path, migrated_databases: dict[str, Path]
) -> None:
    """`--inspect` prints one scene card per matched turn and degrades cleanly when messages.db is missing."""
    db_path = _copy_reply_db(tmp_path=tmp_path, migrated_databases=migrated_databases)
    missing_msg_db = tmp_path / "missing_messages.db"

    inspected = _capture(
        argv=[
            "--db",
            str(db_path),
            "--messages-db",
            str(missing_msg_db),
            "--inspect",
            "--down-only",
            "--context",
            "3",
        ]
    )
    # Turn 102 has two downvotes (asker + bystander) but appears once with both votes listed.
    assert inspected.count("reply 102") == 1
    assert inspected.count("reply 105") == 1
    assert "reply 101" not in inspected
    assert "messages.db not found" in inspected
    assert "bystander (777)" in inspected
    assert "wrong line number" in inspected
    # Without messages.db, NULL author_name falls back to bare numeric id.
    assert "Question (500)" in inspected

    empty = _capture(
        argv=[
            "--db",
            str(db_path),
            "--messages-db",
            str(missing_msg_db),
            "--inspect",
            "--reason",
            "tone",
        ]
    )
    assert "No matching feedback turns." in empty

    zero_limit = _capture(
        argv=[
            "--db",
            str(db_path),
            "--messages-db",
            str(missing_msg_db),
            "--inspect",
            "--limit",
            "0",
        ]
    )
    assert "No matching feedback turns." in zero_limit


def test_feedback_report_exits_cleanly_on_missing_db_or_bad_args(
    tmp_path: Path, migrated_databases: dict[str, Path]
) -> None:
    """Missing database, unknown `--show` id, invalid `--since`, or negative bounds exit cleanly."""
    missing_msg_db = str(tmp_path / "none.db")
    with pytest.raises(SystemExit, match="no reply database"):
        _capture(argv=["--db", str(tmp_path / "missing.db"), "--messages-db", missing_msg_db])

    db_path = _copy_reply_db(tmp_path=tmp_path, migrated_databases=migrated_databases)
    with pytest.raises(SystemExit, match="no reply_turn found"):
        _capture(argv=["--db", str(db_path), "--messages-db", missing_msg_db, "--show", "999999"])

    with pytest.raises(SystemExit):
        _capture(
            argv=["--db", str(db_path), "--messages-db", missing_msg_db, "--since", "20261120"]
        )

    with pytest.raises(SystemExit):
        _capture(argv=["--db", str(db_path), "--messages-db", missing_msg_db, "--context", "-1"])

    with pytest.raises(SystemExit):
        _capture(argv=["--db", str(db_path), "--messages-db", missing_msg_db, "--limit", "-1"])

    empty_db = tmp_path / "empty_reply.db"
    sqlite3.connect(database=empty_db).close()
    with pytest.raises(SystemExit, match="reply feedback tables missing"):
        _capture(argv=["--db", str(empty_db), "--messages-db", missing_msg_db, "--show", "101"])


def test_feedback_report_preserves_bracketed_text_without_rich_markup_errors(
    tmp_path: Path, migrated_databases: dict[str, Path]
) -> None:
    """Square brackets such as `[attachment]` and `[/]` render literally without Rich errors."""
    db_path = _copy_reply_db(tmp_path=tmp_path, migrated_databases=migrated_databases)
    conn = sqlite3.connect(database=db_path)
    try:
        conn.execute(
            """
            INSERT INTO reply_turn (
                reply_message_id, source_message_id, guild_id, channel_id, author_id,
                author_name, author_display_name, surface, route, model, effort, backend,
                question, answer, created_at
            ) VALUES (
                104, 1004, 1, 10, 500, 'user[/]name', '[Owner] [/b]Nick', 'gateway', 'QA',
                'gemini-4-neon', 'low', 'responses', '[attachment] check [/]',
                'See [docs](https://example.com) [/b]', '2026-11-20T13:00:00+08:00'
            )
            """
        )
        conn.execute(
            """
            INSERT INTO reply_feedback (
                reply_message_id, user_id, user_name, user_display_name, vote, reason_tag,
                reason_text, created_at, updated_at
            ) VALUES (
                104, 500, 'user[/]name', '[Owner] [/b]Nick', 'down', 'other', 'broken [/] [b]tag',
                '2026-11-20T13:01:00+08:00', '2026-11-20T13:01:00+08:00'
            )
            """
        )
        conn.commit()
    finally:
        conn.close()

    summary = _capture(argv=["--db", str(db_path), "--messages-db", str(tmp_path / "none.db")])
    assert "[attachment] check [/]" in summary
    assert "[Owner] [/b]Nick (@user[/]name, 500)" in summary
    assert "broken [/] [b]tag" in summary

    detail = _capture(
        argv=["--db", str(db_path), "--messages-db", str(tmp_path / "none.db"), "--show", "104"]
    )
    assert "[attachment] check [/]" in detail
    assert "See [docs](https://example.com) [/b]" in detail
    assert "[Owner] [/b]Nick (@user[/]name, 500)" in detail
    assert "broken [/] [b]tag" in detail


def test_format_identity_handles_all_combinations() -> None:
    """Identity formatter covers distinct display name, identical name, username-only, and id-only."""
    assert (
        _format_identity(user_id=1, username="alice", display_name="Alice") == "Alice (@alice, 1)"
    )
    assert _format_identity(user_id=1, username="alice", display_name="alice") == "alice (1)"
    assert _format_identity(user_id=1, username="alice", display_name=None) == "alice (1)"
    assert _format_identity(user_id=1, username=None, display_name="Alice") == "Alice (1)"
    assert _format_identity(user_id=1, username=None, display_name=None) == "1"


def _seed_regen_db(db_path: Path) -> None:
    """Seeds regen chains covering explicit win, soft accept, both failed, and prior explicit downvote."""
    conn = sqlite3.connect(database=db_path)
    try:
        conn.execute(
            """
            INSERT INTO reply_turn (
                reply_message_id, source_message_id, guild_id, channel_id, author_id,
                author_name, author_display_name, surface, route, model, effort, backend,
                question, answer, regen_of_reply_message_id, created_at
            ) VALUES
                -- Chain 1: carbon (explicit down before regen) -> neon (explicit up => Explicit Win)
                (301, 3001, 1, 10, 500, 'mai9999', '麥麥', 'gateway', 'QA', 'gemini-4-carbon',
                 'high', 'responses', 'Q1', 'A1 carbon', NULL, '2026-11-20T10:00:00+08:00'),
                (302, 3001, 1, 10, 500, 'mai9999', '麥麥', 'gateway', 'QA', 'gemini-4-neon',
                 'high', 'responses', 'Q1', 'A2 neon', 301, '2026-11-20T10:00:30+08:00'),
                -- Chain 2: carbon (implicit regen) -> neon (no votes => Soft Accept)
                (303, 3002, 1, 10, 500, 'mai9999', '麥麥', 'gateway', 'QA', 'gemini-4-carbon',
                 'medium', 'responses', 'Q2', 'A1 carbon', NULL, '2026-11-20T11:00:00+08:00'),
                (304, 3002, 1, 10, 500, 'mai9999', '麥麥', 'gateway', 'QA', 'gemini-4-neon',
                 'medium', 'responses', 'Q2', 'A2 neon', 303, '2026-11-20T11:00:20+08:00'),
                -- Chain 3: carbon -> hydrogen (further regen child => Both Failed) -> neon (bystander down only)
                (305, 3003, 1, 10, 500, 'mai9999', '麥麥', 'gateway', 'QA', 'gemini-4-carbon',
                 'medium', 'responses', 'Q3', 'A1 carbon', NULL, '2026-11-21T12:00:00+08:00'),
                (306, 3003, 1, 10, 500, 'mai9999', '麥麥', 'gateway', 'QA', 'gemini-4-hydrogen',
                 'medium', 'responses', 'Q3', 'A2 hydrogen', 305, '2026-11-21T12:00:20+08:00'),
                (307, 3003, 1, 10, 500, 'mai9999', '麥麥', 'gateway', 'QA', 'gemini-4-neon',
                 'medium', 'responses', 'Q3', 'A3 neon', 306, '2026-11-21T12:00:40+08:00')
            """
        )
        conn.execute(
            """
            INSERT INTO reply_feedback (
                reply_message_id, user_id, user_name, user_display_name, vote,
                reason_tag, reason_text, created_at, updated_at
            ) VALUES
                (301, 500, 'mai9999', '麥麥', 'down', 'inaccurate', NULL,
                 '2026-11-20T10:00:10+08:00', '2026-11-20T10:00:10+08:00'),
                (302, 500, 'mai9999', '麥麥', 'up', NULL, NULL,
                 '2026-11-20T10:00:40+08:00', '2026-11-20T10:00:40+08:00'),
                (303, 500, 'mai9999', '麥麥', 'down', 'regen', NULL,
                 '2026-11-20T11:00:21+08:00', '2026-11-20T11:00:21+08:00'),
                (305, 500, 'mai9999', '麥麥', 'down', 'regen', NULL,
                 '2026-11-21T12:00:21+08:00', '2026-11-21T12:00:21+08:00'),
                (306, 500, 'mai9999', '麥麥', 'down', 'regen', NULL,
                 '2026-11-21T12:00:41+08:00', '2026-11-21T12:00:41+08:00'),
                (307, 777, 'bystander', NULL, 'down', 'verbose', NULL,
                 '2026-11-21T12:01:00+08:00', '2026-11-21T12:01:00+08:00')
            """
        )
        conn.commit()
    finally:
        conn.close()


def test_feedback_report_separates_regen_from_explicit_votes_and_renders_pairwise(
    tmp_path: Path, migrated_databases: dict[str, Path]
) -> None:
    """Explicit votes exclude `reason_tag='regen'`, `Regen` counts structurally, and `Pairwise` respects filters."""
    # Without any regen edges, the Pairwise table is omitted.
    plain_db = _copy_reply_db(tmp_path=tmp_path, migrated_databases=migrated_databases)
    plain_out = _capture(argv=["--db", str(plain_db), "--messages-db", str(tmp_path / "none.db")])
    assert "Pairwise" not in plain_out
    assert "regens" in plain_out
    assert "0 (0.0%)" in plain_out

    regen_db = tmp_path / "regen_reply.db"
    regen_db.write_bytes(migrated_databases["reply"].read_bytes())
    _seed_regen_db(db_path=regen_db)

    full = _capture(argv=["--db", str(regen_db), "--messages-db", str(tmp_path / "none.db")])
    # Overview: 7 turns, 3 explicit votes (1 up, 2 explicit down; 3 regen rows excluded), 4 regens (57.1%).
    assert "3  (👍 1 / 👎 2, 2 voter(s))" in full
    assert "4 (57.1%)" in full
    # By Model: carbon has 3 turns, 1 explicit down (301), 3 regens (100.0%), and reasons exclude 'regen'.
    assert "3 (100.0%)" in full
    assert "資訊錯誤x1" in full
    assert "重新生成x" not in full
    # Pairwise table present with all 3 model pairs:
    # carbon -> neon: 2 pairs (1 Explicit Win, 1 Soft Accept, 0 Both Failed, 100.0%)
    # carbon -> hydrogen: 1 pair (0, 0, 1 Both Failed, 0.0%)
    # hydrogen -> neon: 1 pair (bystander down => Both Failed, 0.0%)
    assert "Pairwise" in full
    assert "Explicit Win" in full
    assert "Soft Accept" in full
    assert "Both Failed" in full
    assert "Accept Rate" in full
    assert "100.0%" in full
    # Recent Feedback renders reason_tag='regen' as 重新生成.
    assert "重新生成" in full

    # --asker-only drops bystander's downvote on 307, turning hydrogen -> neon into Soft Accept (100.0%).
    asker_only = _capture(
        argv=[
            "--db",
            str(regen_db),
            "--messages-db",
            str(tmp_path / "none.db"),
            "--asker-only",
            "--since",
            "2026-11-21",
        ]
    )
    assert "gemini-4-hydrogen" in asker_only
    # On 2026-11-21, hydrogen -> neon has 1 pair with Soft Accept => 100.0%.
    assert "100.0%" in asker_only

    # --model keeps structural Regen count and cross-model Pairwise rows touching that model.
    carbon_only = _capture(
        argv=[
            "--db",
            str(regen_db),
            "--messages-db",
            str(tmp_path / "none.db"),
            "--model",
            "gemini-4-carbon",
        ]
    )
    assert "3 (100.0%)" in carbon_only
    assert "Pairwise" in carbon_only
    assert "gemini-4-neon" in carbon_only
    assert "gemini-4-hydrogen" in carbon_only

    # --show displays regen_of / regenerated_to links and renders 'regen' reason as 重新生成.
    show_middle = _capture(
        argv=["--db", str(regen_db), "--messages-db", str(tmp_path / "none.db"), "--show", "306"]
    )
    assert "regen_of" in show_middle
    assert "305" in show_middle
    assert "regenerated_to" in show_middle
    assert "307" in show_middle
    assert "重新生成" in show_middle


def test_feedback_report_renders_latency_summary_and_show_metadata(
    tmp_path: Path, migrated_databases: dict[str, Path]
) -> None:
    """`By Model` computes P50/Avg ignoring NULLs (showing `-` when all NULL) and `--show` prints `answer_seconds`."""
    db_path = tmp_path / "latency_reply.db"
    db_path.write_bytes(migrated_databases["reply"].read_bytes())
    conn = sqlite3.connect(database=db_path)
    try:
        conn.execute(
            """
            INSERT INTO reply_turn (
                reply_message_id, source_message_id, guild_id, channel_id, author_id,
                author_name, author_display_name, surface, route, model, effort, backend,
                question, answer, answer_seconds, created_at
            ) VALUES
                -- neon QA: 4 non-NULL [1.0, 2.0, 6.0, 11.0] + 1 NULL => P50=(2+6)/2=4.0s, Avg=5.0s
                (401, 4001, 1, 10, 500, 'mai9999', '麥麥', 'gateway', 'QA', 'gemini-4-neon',
                 'medium', 'responses', 'Q1', 'A1', 11.0, '2026-11-22T10:00:00+08:00'),
                (402, 4002, 1, 10, 500, 'mai9999', '麥麥', 'gateway', 'QA', 'gemini-4-neon',
                 'high', 'responses', 'Q2', 'A2', 1.0, '2026-11-22T10:01:00+08:00'),
                (403, 4003, 1, 10, 500, 'mai9999', '麥麥', 'gateway', 'QA', 'gemini-4-neon',
                 'low', 'responses', 'Q3', 'A3', NULL, '2026-11-22T10:02:00+08:00'),
                (404, 4004, 1, 10, 500, 'mai9999', '麥麥', 'gateway', 'QA', 'gemini-4-neon',
                 'xhigh', 'responses', 'Q4', 'A4', 6.0, '2026-11-22T10:03:00+08:00'),
                (405, 4005, 1, 10, 500, 'mai9999', '麥麥', 'gateway', 'QA', 'gemini-4-neon',
                 'medium', 'responses', 'Q5', 'A5', 2.0, '2026-11-22T10:04:00+08:00'),
                -- hydrogen QA: 3 non-NULL [3.0, 4.5, 10.5] => P50=4.5s, Avg=6.0s
                (406, 4006, 1, 10, 500, 'mai9999', '麥麥', 'gateway', 'QA', 'gemini-4-hydrogen',
                 'medium', 'responses', 'Q6', 'A6', 10.5, '2026-11-22T10:05:00+08:00'),
                (407, 4007, 1, 10, 500, 'mai9999', '麥麥', 'gateway', 'QA', 'gemini-4-hydrogen',
                 'medium', 'responses', 'Q7', 'A7', 3.0, '2026-11-22T10:06:00+08:00'),
                (408, 4008, 1, 10, 500, 'mai9999', '麥麥', 'gateway', 'QA', 'gemini-4-hydrogen',
                 'medium', 'responses', 'Q8', 'A8', 4.5, '2026-11-22T10:07:00+08:00'),
                -- IMAGE: all NULL => P50=-, Avg=-
                (409, 4009, 1, 10, 500, 'mai9999', '麥麥', 'gateway', 'IMAGE',
                 'gemini-nano-banana-2.1', '', 'responses', 'Q9', 'A9', NULL,
                 '2026-11-22T10:08:00+08:00')
            """
        )
        conn.commit()
    finally:
        conn.close()

    summary = _capture(argv=["--db", str(db_path), "--messages-db", str(tmp_path / "none.db")])
    assert "P50" in summary
    assert "Avg" in summary
    neon_line = next(line for line in summary.splitlines() if "gemini-4-neon" in line)
    assert "4.0s" in neon_line
    assert "5.0s" in neon_line
    hydrogen_line = next(line for line in summary.splitlines() if "gemini-4-hydrogen" in line)
    assert "4.5s" in hydrogen_line
    assert "6.0s" in hydrogen_line
    image_line = next(line for line in summary.splitlines() if "gemini-nano-banana-2.1" in line)
    assert " - " in image_line

    show_measured = _capture(
        argv=["--db", str(db_path), "--messages-db", str(tmp_path / "none.db"), "--show", "404"]
    )
    assert "answer_seconds" in show_measured
    assert "6.0s" in show_measured

    show_null = _capture(
        argv=["--db", str(db_path), "--messages-db", str(tmp_path / "none.db"), "--show", "403"]
    )
    assert "answer_seconds" in show_null
    null_line = next(line for line in show_null.splitlines() if "answer_seconds" in line)
    assert "-" in null_line


def test_feedback_report_telemetry_user_spend_research_and_author_filter(
    tmp_path: Path, migrated_databases: dict[str, Path]
) -> None:
    """Surfaces cache/cost in Overview & By Model, combines QA+research in User Usage & Spend, filters `--author`, and renders `--show` telemetry."""
    db_path = tmp_path / "telemetry_reply.db"
    db_path.write_bytes(migrated_databases["reply"].read_bytes())
    conn = sqlite3.connect(database=db_path)
    try:
        conn.execute(
            """
            INSERT INTO reply_turn (
                reply_message_id, source_message_id, guild_id, channel_id, author_id,
                author_name, author_display_name, surface, route, model, effort, backend,
                question, answer, answer_seconds, requested_model, streaming,
                input_tokens, output_tokens, cached_tokens, cache_write_tokens, cost_usd,
                first_reasoning_seconds, first_token_seconds, reasoning_chars,
                history_count, anchor_reused, media_parts, link_blocks,
                has_server_memory, has_user_memory, has_tone, memory_users_count,
                web_search_queries, url_fetches, url_citations,
                inline_voice, inline_images, inline_music, inline_video, inline_research,
                created_at
            ) VALUES
                (501, 5001, 1, 10, 500, 'mai9999', '麥麥', 'gateway', 'QA', 'gemini-4-neon',
                 'high', 'responses', 'Q1', 'A1', 8.5, 'gemini-4-carbon', 1,
                 10000, 500, 6000, 1000, 0.0500,
                 0.90, 2.30, 420,
                 6, 1, 2, 1,
                 1, 1, 1, 2,
                 3, 1, 4,
                 1, 2, 0, 1, 1,
                 '2026-11-25T10:00:00+08:00'),
                (502, 5002, 1, 10, 600, 'HeavyUser', 'Heavy', 'gateway', 'QA', 'gemini-4-neon',
                 'medium', 'responses', 'Q2', 'A2', 4.0, 'gemini-4-neon', 0,
                 20000, 1000, 10000, 0, 0.2500,
                 NULL, NULL, 0,
                 2, 0, 0, 0,
                 0, 1, 0, 1,
                 1, 0, 0,
                 0, 0, 0, 0, 0,
                 '2026-11-25T11:00:00+08:00'),
                (503, 5003, 1, 10, 600, 'HeavyUser', 'Heavy', 'gateway', 'IMAGE',
                 'gemini-nano-banana-2.1', '', 'responses', 'Draw', 'Done', 5.0,
                 'gemini-nano-banana-2.1', 1,
                 NULL, NULL, NULL, NULL, NULL,
                 NULL, NULL, NULL,
                 1, 1, NULL, NULL,
                 NULL, 1, 0, NULL,
                 NULL, NULL, NULL,
                 NULL, NULL, NULL, NULL, NULL,
                 '2026-11-25T11:05:00+08:00')
            """
        )
        conn.execute(
            """
            INSERT INTO research (
                thread_id, owner_id, channel_id, guild_id, source_message_id, agent,
                interaction_id, brief, phase, input_tokens, output_tokens, cached_tokens,
                cost_usd, created_at, updated_at
            ) VALUES
                (901, 500, 10, 1, 5001, 'antigravity-preview-09-2026', 'int_1', 'brief 1',
                 'done', 40000, 2000, 10000, 0.3000,
                 '2026-11-25T10:10:00+08:00', '2026-11-25T10:20:00+08:00'),
                (902, 600, 10, 1, 5002, 'antigravity-preview-09-2026', 'int_2', 'brief 2',
                 'failed', 5000, 100, 0, 0.9900,
                 '2026-11-25T11:10:00+08:00', '2026-11-25T11:11:00+08:00')
            """
        )
        conn.commit()
    finally:
        conn.close()

    full = _capture(argv=["--db", str(db_path), "--messages-db", str(tmp_path / "none.db")])
    # Overview shows completed research count + cost (excluding failed row 902).
    assert "1 completed (total $0.3000)" in full
    assert "$0.3000" in full
    # By Model shows Cache%, Avg In/Out, Avg $, Total $ for neon, and '-' for IMAGE.
    assert "Cache%" in full
    assert "Avg In/Out" in full
    assert "Total $" in full
    neon_line = next(line for line in full.splitlines() if "gemini-4-neon" in line)
    assert "53.3%" in neon_line
    assert "15.0k / 750" in neon_line
    assert "$0.1500" in neon_line
    # User Usage & Spend combines mai9999's QA ($0.05) + completed research ($0.30) = $0.3500,
    # ranking mai9999 ahead of HeavyUser ($0.2500).
    assert "User Usage & Spend" in full
    assert full.index("麥麥 (@mai9999, 500)") < full.index("Heavy (@HeavyUser, 600)")
    assert "$0.3500" in full
    assert "$0.2500" in full

    # --author filters case-insensitively by username and by numeric id.
    by_name = _capture(
        argv=[
            "--db",
            str(db_path),
            "--messages-db",
            str(tmp_path / "none.db"),
            "--author",
            "heavyuser",
        ]
    )
    assert "Heavy (@HeavyUser, 600)" in by_name
    assert "mai9999" not in by_name
    assert "research" not in by_name

    by_id = _capture(
        argv=["--db", str(db_path), "--messages-db", str(tmp_path / "none.db"), "--author", "500"]
    )
    assert "麥麥 (@mai9999, 500)" in by_id
    assert "HeavyUser" not in by_id
    assert "1 completed (total $0.3000)" in by_id

    # --show prints full telemetry card including fallback, TTFR/TTFT, cache, context, tools, media.
    scene = _capture(
        argv=["--db", str(db_path), "--messages-db", str(tmp_path / "none.db"), "--show", "501"]
    )
    assert "requested gemini-4-carbon (fallback) · stream" in scene
    assert "TTFR 0.90s · TTFT 2.30s · reasoning 420 chars" in scene
    assert "in 10,000 [cached 6,000 (60.0%), write 1,000] / out 500 · $0.0500" in scene
    assert "hist 6 (anchor reused) · media 2 · links 1 · mem srv/usr/tone (2u)" in scene
    assert "search 3 · fetch 1 · cite 4" in scene
    assert "voice, images x2, video, research" in scene


def test_feedback_report_telemetry_edge_cases(
    tmp_path: Path, migrated_databases: dict[str, Path]
) -> None:
    """Preserves `-` for unreported tool counts, resolves `--author --since` research, and survives missing `research` table."""
    db_path = tmp_path / "edge_reply.db"
    db_path.write_bytes(migrated_databases["reply"].read_bytes())
    conn = sqlite3.connect(database=db_path)
    try:
        conn.execute(
            """
            INSERT INTO reply_turn (
                reply_message_id, source_message_id, guild_id, channel_id, author_id,
                author_name, author_display_name, surface, route, model, effort, backend,
                question, answer, web_search_queries, url_fetches, url_citations, created_at
            ) VALUES (
                601, 6001, 1, 10, 500, 'mai9999', '麥麥', 'gateway', 'QA', 'gemini-4-neon',
                'medium', 'responses', 'Q', 'A', 1, NULL, 0, '2026-11-25T10:00:00+08:00'
            )
            """
        )
        conn.execute(
            """
            INSERT INTO research (
                thread_id, owner_id, channel_id, guild_id, source_message_id, agent,
                interaction_id, brief, phase, input_tokens, output_tokens, cached_tokens,
                cost_usd, created_at, updated_at
            ) VALUES (
                903, 500, 10, 1, 6001, 'antigravity-preview-09-2026', 'int_3', 'newer brief',
                'done', 10000, 1000, 2000, 0.4500,
                '2026-11-28T10:00:00+08:00', '2026-11-28T10:10:00+08:00'
            )
            """
        )
        conn.commit()
    finally:
        conn.close()

    scene_unreported = _capture(
        argv=["--db", str(db_path), "--messages-db", str(tmp_path / "none.db"), "--show", "601"]
    )
    assert "search 1 · fetch - · cite 0" in scene_unreported

    since_author = _capture(
        argv=[
            "--db",
            str(db_path),
            "--messages-db",
            str(tmp_path / "none.db"),
            "--author",
            "MAI9999",
            "--since",
            "2026-11-27",
        ]
    )
    assert "1 completed (total $0.4500)" in since_author

    conn = sqlite3.connect(database=db_path)
    try:
        conn.execute("DROP TABLE research")
        conn.commit()
    finally:
        conn.close()
    no_research_table = _capture(
        argv=["--db", str(db_path), "--messages-db", str(tmp_path / "none.db")]
    )
    assert "gemini-4-neon" in no_research_table
    assert "completed" not in no_research_table


def test_feedback_report_clamps_multistep_cached_tokens_to_100_percent(
    tmp_path: Path, migrated_databases: dict[str, Path]
) -> None:
    """Clamps per-turn `cached_tokens` to `input_tokens` so multi-step Gemini search Cache% stays <= 100.0%."""
    db_path = tmp_path / "clamped_cache_reply.db"
    db_path.write_bytes(migrated_databases["reply"].read_bytes())
    conn = sqlite3.connect(database=db_path)
    try:
        conn.execute(
            """
            INSERT INTO reply_turn (
                reply_message_id, source_message_id, guild_id, channel_id, author_id,
                author_name, author_display_name, surface, route, model, effort, backend,
                question, answer, input_tokens, output_tokens, cached_tokens, cost_usd,
                created_at
            ) VALUES (
                701, 7001, 1, 10, 500, 'mai9999', '麥麥', 'gateway', 'QA', 'gemini-4-neon',
                'medium', 'responses', 'search Q', 'search A', 10000, 400, 22000, 0.0100,
                '2026-11-29T10:00:00+08:00'
            )
            """
        )
        conn.commit()
    finally:
        conn.close()

    summary = _capture(argv=["--db", str(db_path), "--messages-db", str(tmp_path / "none.db")])
    assert "220.0%" not in summary
    assert "cache 100.0%" in summary
    model_line = next(line for line in summary.splitlines() if "gemini-4-neon" in line)
    assert "100.0%" in model_line
    user_line = next(line for line in summary.splitlines() if "mai9999" in line)
    assert "100.0%" in user_line

    show = _capture(
        argv=["--db", str(db_path), "--messages-db", str(tmp_path / "none.db"), "--show", "701"]
    )
    assert "220.0%" not in show
    assert "cached 22,000 (100.0%)" in show


def test_feedback_report_aggregates_image_and_video_spend(
    tmp_path: Path, migrated_databases: dict[str, Path]
) -> None:
    """Spend reporting includes token-priced VIDEO, flat-priced IMAGE, and unpriced media turns."""
    db_path = tmp_path / "media_spend_reply.db"
    db_path.write_bytes(migrated_databases["reply"].read_bytes())
    conn = sqlite3.connect(database=db_path)
    try:
        conn.execute(
            """
            INSERT INTO reply_turn (
                reply_message_id, source_message_id, guild_id, channel_id, author_id,
                author_name, author_display_name, surface, route, model, effort, backend,
                question, answer, answer_seconds, input_tokens, output_tokens, cached_tokens,
                cost_usd, created_at
            ) VALUES
                (801, 8001, 1, 10, 500, 'alice', 'Alice', 'gateway', 'QA', 'gemini-4-neon',
                 'low', 'responses', 'Q', 'A', 2.0, 1000, 100, 500, 0.0100,
                 '2026-12-01T10:00:00+08:00'),
                (802, 8002, 1, 10, 500, 'alice', 'Alice', 'gateway', 'IMAGE',
                 'gemini-nano-banana-2.1', '', 'responses', 'Draw cat', 'Done', 4.0,
                 NULL, NULL, NULL, 0.0336, '2026-12-01T10:05:00+08:00'),
                (803, 8003, 1, 10, 600, 'bob', 'Bob', 'gateway', 'VIDEO',
                 'gemini-omni-1.2-flash', '', 'interactions', 'Make video', 'Done', 15.0,
                 500, 10200, 0, 0.1225, '2026-12-01T10:10:00+08:00'),
                (804, 8004, 1, 10, 600, 'bob', 'Bob', 'gateway', 'IMAGE',
                 'unlisted-image-model', '', 'responses', 'Draw bird', 'Done', 3.0,
                 NULL, NULL, NULL, NULL, '2026-12-01T10:15:00+08:00')
            """
        )
        conn.commit()
    finally:
        conn.close()

    summary = _capture(argv=["--db", str(db_path), "--messages-db", str(tmp_path / "none.db")])
    # Overview totals QA ($0.0100) + IMAGE ($0.0336) + VIDEO ($0.1225) = $0.1661.
    assert "$0.1661" in summary
    image_line = next(line for line in summary.splitlines() if "gemini-nano-banana-2.1" in line)
    assert "$0.0336" in image_line
    video_line = next(line for line in summary.splitlines() if "gemini-omni-1.2-flash" in line)
    assert "$0.1225" in video_line
    assert "500 / 10.2k" in video_line
    # Bob ($0.1225 VIDEO) ranks ahead of Alice ($0.0100 QA + $0.0336 IMAGE = $0.0436).
    assert summary.index("Bob (@bob, 600)") < summary.index("Alice (@alice, 500)")
    assert "$0.0436" in summary

    # --show prints cost without fake token counts for flat-priced IMAGE turns.
    show_flat = _capture(
        argv=["--db", str(db_path), "--messages-db", str(tmp_path / "none.db"), "--show", "802"]
    )
    assert "tokens / cost" in show_flat
    assert "$0.0336" in show_flat
    assert "in 0" not in show_flat

    show_video = _capture(
        argv=["--db", str(db_path), "--messages-db", str(tmp_path / "none.db"), "--show", "803"]
    )
    assert "in 500 / out 10,200 · $0.1225" in show_video
