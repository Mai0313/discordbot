"""Tests for the `reply_turn` and `reply_feedback` store in `reply.db`."""

from pathlib import Path
import sqlite3

import pytest
from alembic import command
from sqlalchemy import select
from sqlalchemy.exc import IntegrityError

from discordbot.utils.reply_users import load_reply_users
from discordbot.cogs.gen_reply.feedback_store import (
    FAILURE_ERROR_MESSAGE_MAX_CHARS,
    ReplyTurnRow,
    ReplyFailureRow,
    ReplyFeedbackRow,
    ReplyTurnTelemetry,
    open_session,
    load_reply_turn,
    record_reply_turn,
    add_reply_turn_cost,
    clear_feedback_vote,
    record_reply_failure,
    toggle_feedback_vote,
    record_regen_feedback,
    load_regen_chain_state,
    parse_reply_message_ids,
    update_reply_message_ids,
    load_feedback_vote_context,
    record_downvote_with_reason,
    load_participant_feedback_summaries,
)

from tests.helpers.migrations import migration_config


async def _seed_turn(reply_message_id: int = 9001, author_id: int = 100) -> None:
    """Inserts one baseline `reply_turn` row for feedback tests."""
    await record_reply_turn(
        reply_message_id=reply_message_id,
        source_message_id=8001,
        guild_id=500,
        channel_id=600,
        author_id=author_id,
        author_name="asker",
        author_display_name="Asker Nick",
        surface="gateway",
        route="QA",
        model="gemini-4-neon",
        effort="medium",
        backend="responses",
        question="What is SQLite WAL?",
        answer="Write-ahead logging lets readers proceed alongside a writer.",
    )


async def test_vote_toggle_switch_and_cancel_leave_a_single_clean_row() -> None:
    """Misclicks overwrite in place, re-clicking cancels cleanly, and switching clears reasons."""
    await _seed_turn()

    first = await toggle_feedback_vote(
        reply_message_id=9001,
        user_id=100,
        user_name="asker",
        user_display_name="Old Nick",
        vote="down",
    )
    assert first is not None
    assert first.action == "set"
    assert first.vote == "down"
    assert first.is_asker is True
    assert first.model == "gemini-4-neon"

    async with open_session() as session:
        turn = await session.get(entity=ReplyTurnRow, ident=9001)
        initial_row = await session.get(entity=ReplyFeedbackRow, ident=(9001, 100))
    assert turn is not None
    assert turn.author_name == "asker"
    assert turn.author_display_name == "Asker Nick"
    assert initial_row is not None
    assert initial_row.user_display_name == "Old Nick"

    reason = await record_downvote_with_reason(
        reply_message_id=9001,
        user_id=100,
        user_name="asker",
        user_display_name="Old Nick",
        reason_tag="inaccurate",
    )
    assert reason is not None
    assert reason.vote == "down"
    async with open_session() as session:
        tagged_row = await session.get(entity=ReplyFeedbackRow, ident=(9001, 100))
    assert tagged_row is not None
    assert tagged_row.reason_tag == "inaccurate"

    switched = await toggle_feedback_vote(
        reply_message_id=9001,
        user_id=100,
        user_name="asker_renamed",
        user_display_name="New Nick",
        vote="up",
    )
    assert switched is not None
    assert switched.action == "change"
    assert switched.vote == "up"

    async with open_session() as session:
        rows = list((await session.execute(select(ReplyFeedbackRow))).scalars())
    assert len(rows) == 1
    assert rows[0].vote == "up"
    assert rows[0].user_name == "asker_renamed"
    assert rows[0].user_display_name == "New Nick"
    assert rows[0].reason_tag is None
    assert rows[0].reason_text is None

    cancelled = await toggle_feedback_vote(
        reply_message_id=9001, user_id=100, user_name="asker", vote="up"
    )
    assert cancelled is not None
    assert cancelled.action == "clear"
    assert cancelled.vote is None

    async with open_session() as session:
        rows = list((await session.execute(select(ReplyFeedbackRow))).scalars())
    assert rows == []


async def test_vote_returns_none_for_unknown_reply_message() -> None:
    """Pressing a button on a reply with no stored turn returns None instead of failing."""
    result = await toggle_feedback_vote(
        reply_message_id=999999, user_id=100, user_name="asker", vote="up"
    )
    assert result is None


async def test_downvote_with_reason_records_tags_optional_text_and_overwrites_in_place() -> None:
    """Single-step downvote stores any preset tag with optional details and overwrites cleanly."""
    await _seed_turn(reply_message_id=9002, author_id=100)

    tagged = await record_downvote_with_reason(
        reply_message_id=9002,
        user_id=200,
        user_name="viewer",
        reason_tag="verbose",
        reason_text=None,
    )
    assert tagged is not None
    assert tagged.action == "set"
    assert tagged.vote == "down"
    assert tagged.is_asker is False
    async with open_session() as session:
        tagged_row = await session.get(entity=ReplyFeedbackRow, ident=(9002, 200))
    assert tagged_row is not None
    assert tagged_row.reason_tag == "verbose"
    assert tagged_row.reason_text is None

    other = await record_downvote_with_reason(
        reply_message_id=9002,
        user_id=200,
        user_name="viewer",
        reason_tag="other",
        reason_text="  missed the image  ",
    )
    assert other is not None
    assert other.action == "set"
    async with open_session() as session:
        other_row = await session.get(entity=ReplyFeedbackRow, ident=(9002, 200))
    assert other_row is not None
    assert other_row.reason_tag == "other"
    assert other_row.reason_text == "missed the image"

    switched = await record_downvote_with_reason(
        reply_message_id=9002,
        user_id=200,
        user_name="viewer",
        reason_tag="tone",
        reason_text="   ",
    )
    assert switched is not None
    assert switched.action == "set"

    async with open_session() as session:
        row = await session.get(entity=ReplyFeedbackRow, ident=(9002, 200))
    assert row is not None
    assert row.vote == "down"
    assert row.reason_tag == "tone"
    assert row.reason_text is None

    # Switching from an existing upvote to a downvote reports action="change".
    await toggle_feedback_vote(reply_message_id=9002, user_id=200, user_name="viewer", vote="up")
    changed = await record_downvote_with_reason(
        reply_message_id=9002,
        user_id=200,
        user_name="viewer",
        reason_tag="off_topic",
        reason_text="switched from up",
    )
    assert changed is not None
    assert changed.action == "change"


async def test_record_reply_turn_is_idempotent_on_reply_message_id() -> None:
    """Re-recording the same `reply_message_id` updates in place rather than failing."""
    await _seed_turn(reply_message_id=9003)
    await record_reply_turn(
        reply_message_id=9003,
        source_message_id=8001,
        guild_id=500,
        channel_id=600,
        author_id=100,
        surface="gateway",
        route="QA",
        model="gemini-4-hydrogen",
        effort="xhigh",
        backend="interactions",
        question="Updated",
        answer="Updated answer",
        answer_seconds=3.75,
    )
    async with open_session() as session:
        turn = await session.get(entity=ReplyTurnRow, ident=9003)
    assert turn is not None
    assert turn.model == "gemini-4-hydrogen"
    assert turn.effort == "xhigh"
    assert turn.answer == "Updated answer"
    assert turn.answer_seconds == pytest.approx(expected=3.75)


async def test_deleting_reply_turn_cascades_to_feedback_rows() -> None:
    """`PRAGMA foreign_keys` is enabled on `feedback_store`, so deleting a turn cascades votes."""
    await _seed_turn(reply_message_id=9004)
    await toggle_feedback_vote(reply_message_id=9004, user_id=100, user_name="asker", vote="up")

    async with open_session() as session, session.begin():
        turn = await session.get(entity=ReplyTurnRow, ident=9004)
        assert turn is not None
        await session.delete(instance=turn)

    async with open_session() as session:
        remaining = list((await session.execute(select(ReplyFeedbackRow))).scalars())
    assert remaining == []


async def test_clear_feedback_vote_requires_matching_expected_vote() -> None:
    """`clear_feedback_vote` deletes only when the current vote matches `expected_vote`."""
    await _seed_turn(reply_message_id=9005, author_id=100)
    await toggle_feedback_vote(reply_message_id=9005, user_id=100, user_name="asker", vote="up")

    # Mismatched expected_vote leaves the row intact and signals not cleared.
    mismatch = await clear_feedback_vote(reply_message_id=9005, user_id=100, expected_vote="down")
    assert mismatch is None
    async with open_session() as session:
        still_present = await session.get(entity=ReplyFeedbackRow, ident=(9005, 100))
    assert still_present is not None
    assert still_present.vote == "up"

    # Matching expected_vote deletes the row and returns metadata with action="clear".
    cleared = await clear_feedback_vote(reply_message_id=9005, user_id=100, expected_vote="up")
    assert cleared is not None
    assert cleared.action == "clear"
    assert cleared.vote is None
    assert cleared.is_asker is True
    assert cleared.model == "gemini-4-neon"

    # Clearing again after removal returns None.
    again = await clear_feedback_vote(reply_message_id=9005, user_id=100, expected_vote="up")
    assert again is None


async def test_regen_chain_state_tracks_ancestry_chunk_ids_and_unique_parent() -> None:
    """`load_regen_chain_state` walks regen ancestors, reports child existence, and enforces unique parent."""
    await record_reply_turn(
        reply_message_id=9101,
        source_message_id=8100,
        guild_id=500,
        channel_id=600,
        author_id=100,
        surface="gateway",
        route="QA",
        model="gemini-4-carbon",
        effort="high",
        backend="responses",
        question="Compare A and B",
        answer="First try",
        reply_message_ids=[9100, 9101],
    )
    state1 = await load_regen_chain_state(reply_message_id=9101)
    assert state1 is not None
    assert state1.already_regenerated is False
    assert state1.chain_depth == 0
    assert state1.tried_models == ("gemini-4-carbon",)
    assert parse_reply_message_ids(raw=state1.reply_message_ids, fallback_id=9101) == [9100, 9101]

    await update_reply_message_ids(reply_message_id=9101, reply_message_ids=[9100, 9101, 9109])
    updated = await load_regen_chain_state(reply_message_id=9101)
    assert updated is not None
    assert parse_reply_message_ids(raw=updated.reply_message_ids, fallback_id=9101) == [
        9100,
        9101,
        9109,
    ]

    await record_reply_turn(
        reply_message_id=9102,
        source_message_id=8100,
        guild_id=500,
        channel_id=600,
        author_id=100,
        surface="gateway",
        route="QA",
        model="gemini-4-neon",
        effort="high",
        backend="responses",
        question="Compare A and B",
        answer="Second try",
        reply_message_ids=[9102],
        regen_of_reply_message_id=9101,
    )
    state1_after = await load_regen_chain_state(reply_message_id=9101)
    assert state1_after is not None
    assert state1_after.already_regenerated is True

    state2 = await load_regen_chain_state(reply_message_id=9102)
    assert state2 is not None
    assert state2.already_regenerated is False
    assert state2.chain_depth == 1
    assert state2.tried_models == ("gemini-4-neon", "gemini-4-carbon")

    await record_reply_turn(
        reply_message_id=9103,
        source_message_id=8100,
        guild_id=500,
        channel_id=600,
        author_id=100,
        surface="gateway",
        route="QA",
        model="gemini-4-hydrogen",
        effort="high",
        backend="responses",
        question="Compare A and B",
        answer="Third try",
        reply_message_ids=[9103],
        regen_of_reply_message_id=9102,
    )
    state3 = await load_regen_chain_state(reply_message_id=9103)
    assert state3 is not None
    assert state3.chain_depth == 2
    assert state3.tried_models == ("gemini-4-hydrogen", "gemini-4-neon", "gemini-4-carbon")

    # Unique index prevents a second regen row from pointing at the same parent reply.
    with pytest.raises(IntegrityError):
        await record_reply_turn(
            reply_message_id=9104,
            source_message_id=8100,
            guild_id=500,
            channel_id=600,
            author_id=100,
            surface="gateway",
            route="QA",
            model="gemini-4-hydrogen",
            effort="high",
            backend="responses",
            question="Compare A and B",
            answer="Duplicate regen",
            regen_of_reply_message_id=9101,
        )

    assert await load_regen_chain_state(reply_message_id=999999) is None


async def test_record_regen_feedback_inserts_overwrites_up_and_preserves_explicit_down() -> None:
    """Implicit regen downvote inserts or flips an upvote, while preserving any explicit downvote."""
    await _seed_turn(reply_message_id=9201, author_id=100)
    await record_regen_feedback(
        reply_message_id=9201, user_id=100, user_name="asker", user_display_name="Asker Nick"
    )
    async with open_session() as session:
        row1 = await session.get(entity=ReplyFeedbackRow, ident=(9201, 100))
        turn1 = await session.get(entity=ReplyTurnRow, ident=9201)
    assert turn1 is not None
    assert row1 is not None
    assert row1.vote == "down"
    assert row1.reason_tag == "regen"
    assert row1.reason_text is None

    # Prior upvote is overwritten to implicit regen downvote.
    await _seed_turn(reply_message_id=9202, author_id=100)
    await toggle_feedback_vote(reply_message_id=9202, user_id=100, user_name="asker", vote="up")
    await record_regen_feedback(
        reply_message_id=9202, user_id=100, user_name="asker", user_display_name="Updated Nick"
    )
    async with open_session() as session:
        row2 = await session.get(entity=ReplyFeedbackRow, ident=(9202, 100))
    assert row2 is not None
    assert row2.vote == "down"
    assert row2.reason_tag == "regen"
    assert row2.user_display_name == "Updated Nick"

    # Prior explicit downvote and its reason are preserved untouched.
    await _seed_turn(reply_message_id=9203, author_id=100)
    await record_downvote_with_reason(
        reply_message_id=9203,
        user_id=100,
        user_name="asker",
        reason_tag="other",
        reason_text="wrong code",
    )
    await record_regen_feedback(
        reply_message_id=9203, user_id=100, user_name="asker", user_display_name="Asker Nick"
    )
    async with open_session() as session:
        row3 = await session.get(entity=ReplyFeedbackRow, ident=(9203, 100))
    assert row3 is not None
    assert row3.vote == "down"
    assert row3.reason_tag == "other"
    assert row3.reason_text == "wrong code"


def test_parse_reply_message_ids_handles_legacy_malformed_and_missing_fallback() -> None:
    """Pre-migration NULL, invalid JSON, non-lists, and partial lists degrade cleanly."""
    assert parse_reply_message_ids(raw=None, fallback_id=50) == [50]
    assert parse_reply_message_ids(raw="not-json", fallback_id=50) == [50]
    assert parse_reply_message_ids(raw='{"a": 1}', fallback_id=50) == [50]
    assert parse_reply_message_ids(raw="[]", fallback_id=50) == [50]
    assert parse_reply_message_ids(raw="[10, 10, 20]", fallback_id=20) == [10, 20]
    assert parse_reply_message_ids(raw="[10, 11]", fallback_id=12) == [10, 11, 12]


async def test_record_reply_turn_persists_all_telemetry_fields_and_defaults_none() -> None:
    """`ReplyTurnTelemetry` round-trips every telemetry column, while omitted telemetry stores NULLs."""
    telemetry = ReplyTurnTelemetry(
        requested_model="gemini-4-carbon",
        streaming=True,
        input_tokens=12000,
        output_tokens=450,
        cached_tokens=8000,
        cache_write_tokens=1500,
        cost_usd=0.0123,
        first_reasoning_seconds=0.85,
        first_token_seconds=2.4,
        reasoning_chars=320,
        history_count=7,
        anchor_reused=True,
        media_parts=2,
        link_blocks=1,
        has_server_memory=True,
        has_user_memory=True,
        has_tone=False,
        memory_users_count=3,
        web_search_queries=2,
        url_fetches=1,
        url_citations=4,
        inline_voice=True,
        inline_images=2,
        inline_music=False,
        inline_video=True,
        inline_research=True,
        selected_tools='["web_search", "url_fetch"]',
        triage_model="gemini-4-hydrogen",
        triage_seconds=0.42,
        triage_fallback=False,
        watch_video=True,
        link_context_sources='["twitter"]',
        recall_user_ids='["123"]',
        pre_answer_seconds=0.95,
        cited_domains='["example.com", "docs.python.org"]',
        inline_memory_writes=2,
        inline_memory_forgets=1,
        inline_cooldown=True,
    )
    await record_reply_turn(
        reply_message_id=9501,
        source_message_id=8501,
        guild_id=500,
        channel_id=600,
        author_id=100,
        surface="gateway",
        route="QA",
        model="gemini-4-neon",
        effort="high",
        backend="responses",
        question="Summarize this",
        answer="Summary here",
        answer_seconds=5.5,
        telemetry=telemetry,
    )
    row = await load_reply_turn(reply_message_id=9501)
    assert row is not None
    for field_name, expected in telemetry.model_dump().items():
        assert getattr(row, field_name) == expected

    await record_reply_turn(
        reply_message_id=9502,
        source_message_id=8502,
        guild_id=500,
        channel_id=600,
        author_id=100,
        surface="gateway",
        route="QA",
        model="gemini-4-neon",
        effort="low",
        backend="responses",
        question="Legacy call",
        answer="No telemetry",
    )
    legacy = await load_reply_turn(reply_message_id=9502)
    assert legacy is not None
    for field_name in ReplyTurnTelemetry.model_fields:
        assert getattr(legacy, field_name) is None


async def test_vote_context_and_record_downvote_with_reason_upsert_cleanly() -> None:
    """Read-only lookup reports author + existing vote; modal upsert handles new and switched votes."""
    assert await load_feedback_vote_context(reply_message_id=9601, user_id=200) is None
    assert (
        await record_downvote_with_reason(
            reply_message_id=9601, user_id=200, user_name="bystander", reason_text="missing turn"
        )
        is None
    )

    await _seed_turn(reply_message_id=9601, author_id=100)
    lookup_initial = await load_feedback_vote_context(reply_message_id=9601, user_id=200)
    assert lookup_initial is not None
    assert lookup_initial.author_id == 100
    assert lookup_initial.existing_vote is None

    created = await record_downvote_with_reason(
        reply_message_id=9601,
        user_id=200,
        user_name="bystander",
        user_display_name="Bob",
        reason_text="  答錯了細節  ",
    )
    assert created is not None
    assert created.action == "set"
    assert created.vote == "down"
    assert created.is_asker is False

    lookup_down = await load_feedback_vote_context(reply_message_id=9601, user_id=200)
    assert lookup_down is not None
    assert lookup_down.existing_vote == "down"

    await toggle_feedback_vote(
        reply_message_id=9601, user_id=200, user_name="bystander", vote="up"
    )
    switched = await record_downvote_with_reason(
        reply_message_id=9601,
        user_id=200,
        user_name="bystander",
        user_display_name="Bob Updated",
        reason_text="改回倒讚原因",
    )
    assert switched is not None
    assert switched.action == "change"
    async with open_session() as session:
        row = await session.get(entity=ReplyFeedbackRow, ident=(9601, 200))
    assert row is not None
    assert row.vote == "down"
    assert row.reason_tag == "other"
    assert row.reason_text == "改回倒讚原因"
    assert row.user_display_name == "Bob Updated"


async def test_participant_feedback_summaries_isolate_scope_exclude_regen_and_cap_reasons() -> (
    None
):
    """Summaries isolate guild/DM scopes, count NULL-tag downvotes, exclude regen, and cap reasons."""
    # Guild 500 turns authored by speaker 100, bystander 200, and zero-vote member 300.
    for msg_id, author_id in (
        (9701, 100),
        (9702, 100),
        (9703, 100),
        (9704, 100),
        (9705, 100),
        (9706, 200),
        (9707, 300),
    ):
        await record_reply_turn(
            reply_message_id=msg_id,
            source_message_id=msg_id - 1000,
            guild_id=500,
            channel_id=600,
            author_id=author_id,
            surface="gateway",
            route="QA",
            model="gemini-4-neon",
            effort="medium",
            backend="responses",
            question="q",
            answer="a",
        )
    # Other guild (999) and DM (None) turns must never bleed into guild 500.
    await record_reply_turn(
        reply_message_id=9801,
        source_message_id=8801,
        guild_id=999,
        channel_id=601,
        author_id=100,
        surface="gateway",
        route="QA",
        model="gemini-4-neon",
        effort="medium",
        backend="responses",
        question="other guild",
        answer="a",
    )
    await record_reply_turn(
        reply_message_id=9901,
        source_message_id=8901,
        guild_id=None,
        channel_id=602,
        author_id=100,
        surface="gateway",
        route="QA",
        model="gemini-4-neon",
        effort="medium",
        backend="responses",
        question="dm q",
        answer="a",
    )

    # Speaker 100 casts 1 upvote, 1 untagged downvote (must count!), 4 tagged downvotes (cap 3),
    # and 1 implicit regen downvote (must be excluded!).
    await toggle_feedback_vote(reply_message_id=9701, user_id=100, user_name="u100", vote="up")
    await toggle_feedback_vote(reply_message_id=9702, user_id=100, user_name="u100", vote="down")
    await record_regen_feedback(reply_message_id=9706, user_id=100, user_name="u100")
    for msg_id, tag, text in (
        (9703, "inaccurate", None),
        (9704, "verbose", None),
        (9705, "other", "r3"),
        (9707, "tone", None),
    ):
        await record_downvote_with_reason(
            reply_message_id=msg_id,
            user_id=100,
            user_name="u100",
            reason_tag=tag,
            reason_text=text,
        )

    # Member 200 casts 3 explicit downvotes with reasons (capped at 2 for non-speaker).
    for msg_id, reason_text in ((9701, "bob r1"), (9702, "bob r2"), (9703, "bob r3")):
        await record_downvote_with_reason(
            reply_message_id=msg_id, user_id=200, user_name="u200", reason_text=reason_text
        )

    # Other guild and DM votes must stay isolated.
    await record_downvote_with_reason(
        reply_message_id=9801, user_id=100, user_name="u100", reason_text="guild 999 reason"
    )
    await record_downvote_with_reason(
        reply_message_id=9901, user_id=100, user_name="u100", reason_text="dm reason"
    )
    await record_downvote_with_reason(
        reply_message_id=9901, user_id=200, user_name="u200", reason_text="dm bystander"
    )

    guild_summaries = await load_participant_feedback_summaries(
        guild_id=500,
        author_id=100,
        scoped_user_ids=frozenset({100, 200, 300}),
        display_names={100: "Alice", 200: "Bob", 300: "ZeroVotes"},
    )
    # Member 300 has turns but 0 explicit votes, so they are omitted.
    assert [s.user_id for s in guild_summaries] == [100, 200]
    alice, bob = guild_summaries
    assert alice.is_speaker is True
    assert alice.turns_count == 5
    assert alice.upvotes == 1
    assert alice.downvotes == 5  # 1 NULL-tag + 4 tagged; regen excluded!
    assert len(alice.recent_downvote_reasons) == 3
    assert all(
        r.text not in {"guild 999 reason", "dm reason"} for r in alice.recent_downvote_reasons
    )

    assert bob.is_speaker is False
    assert bob.turns_count == 1
    assert bob.upvotes == 0
    assert bob.downvotes == 3
    assert len(bob.recent_downvote_reasons) == 2

    # DM scope returns ONLY author_id's DM rows (never guild rows and never other users).
    dm_summaries = await load_participant_feedback_summaries(
        guild_id=None,
        author_id=100,
        scoped_user_ids=frozenset({100, 200}),
        display_names={100: "Alice", 200: "Bob"},
    )
    assert len(dm_summaries) == 1
    assert dm_summaries[0].user_id == 100
    assert dm_summaries[0].turns_count == 1
    assert dm_summaries[0].downvotes == 1
    assert [r.text for r in dm_summaries[0].recent_downvote_reasons] == ["dm reason"]

    # Empty when nobody in scope has activity in this guild.
    assert (
        await load_participant_feedback_summaries(
            guild_id=77777, author_id=100, scoped_user_ids=frozenset({100, 200})
        )
        == []
    )


async def test_record_reply_failure_persists_fields_truncates_error_and_distinguishes_empty_tools() -> (
    None
):
    """`record_reply_failure` stores raw truncated errors and distinguishes `[]` from `None` tools."""
    long_message = "upstream 503: " + ("x" * (FAILURE_ERROR_MESSAGE_MAX_CHARS + 250))
    await record_reply_failure(
        source_message_id=7001,
        guild_id=500,
        channel_id=600,
        author_id=100,
        author_name="asker",
        author_display_name="Asker Nick",
        surface="gateway",
        route="QA",
        model="gemini-4-neon",
        effort="high",
        backend="responses",
        streaming=True,
        selected_tools=(),
        error_type="APIStatusError",
        status_code=503,
        error_message=long_message,
        elapsed_seconds=12.5,
        had_reasoning=True,
        had_content=False,
    )
    await record_reply_failure(
        source_message_id=7002,
        guild_id=None,
        channel_id=601,
        author_id=101,
        surface="scheduled",
        streaming=False,
        error_type="OpenAIError",
        error_message="api key missing",
        elapsed_seconds=0.05,
        had_reasoning=False,
        had_content=False,
    )

    async with open_session() as session:
        rows = list(
            (await session.execute(select(ReplyFailureRow).order_by(ReplyFailureRow.id))).scalars()
        )
    assert len(rows) == 2

    qa_fail, pre_route_fail = rows
    assert qa_fail.source_message_id == 7001
    assert qa_fail.guild_id == 500
    assert qa_fail.channel_id == 600
    assert qa_fail.author_id == 100
    assert qa_fail.author_name == "asker"
    assert qa_fail.author_display_name == "Asker Nick"
    assert qa_fail.surface == "gateway"
    assert qa_fail.route == "QA"
    assert qa_fail.model == "gemini-4-neon"
    assert qa_fail.effort == "high"
    assert qa_fail.backend == "responses"
    assert qa_fail.streaming is True
    assert qa_fail.selected_tools == "[]"
    assert qa_fail.error_type == "APIStatusError"
    assert qa_fail.status_code == 503
    assert len(qa_fail.error_message) == FAILURE_ERROR_MESSAGE_MAX_CHARS
    assert qa_fail.error_message == long_message[:FAILURE_ERROR_MESSAGE_MAX_CHARS]
    assert qa_fail.elapsed_seconds == pytest.approx(expected=12.5)
    assert qa_fail.had_reasoning is True
    assert qa_fail.had_content is False
    assert qa_fail.created_at is not None

    assert pre_route_fail.source_message_id == 7002
    assert pre_route_fail.guild_id is None
    assert pre_route_fail.surface == "scheduled"
    assert pre_route_fail.route is None
    assert pre_route_fail.model is None
    assert pre_route_fail.effort is None
    assert pre_route_fail.backend is None
    assert pre_route_fail.streaming is False
    assert pre_route_fail.selected_tools is None
    assert pre_route_fail.status_code is None
    assert pre_route_fail.error_message == "api key missing"


def test_reply_migration_from_e6f1a4b38d52_preserves_rows_and_adds_failure_table(
    tmp_path: Path,
) -> None:
    """Upgrading from `e6f1a4b38d52` to head keeps existing `reply_turn` rows and adds `reply_failure`."""
    db_path = tmp_path / "reply_upgrade.db"
    cfg = migration_config(database="reply", db_path=db_path)
    command.upgrade(config=cfg, revision="e6f1a4b38d52")

    with sqlite3.connect(database=db_path) as conn:
        conn.execute(
            """
            INSERT INTO reply_turn (
                reply_message_id, source_message_id, guild_id, channel_id, author_id,
                surface, route, model, effort, backend, question, answer, created_at
            ) VALUES (
                1001, 2001, 3001, 4001, 5001,
                'gateway', 'QA', 'gemini-4-neon', 'medium', 'responses',
                'hi', 'hello', '2026-12-08 12:00:00'
            )
            """
        )
        conn.commit()

    command.upgrade(config=cfg, revision="head")

    with sqlite3.connect(database=db_path) as conn:
        turn_cols = {row[1] for row in conn.execute("PRAGMA table_info(reply_turn)").fetchall()}
        failure_cols = {
            row[1] for row in conn.execute("PRAGMA table_info(reply_failure)").fetchall()
        }
        failure_indexes = {
            row[1] for row in conn.execute("PRAGMA index_list(reply_failure)").fetchall()
        }
        existing = conn.execute(
            "SELECT reply_message_id, selected_tools, triage_fallback, cited_domains FROM reply_turn"
        ).fetchall()

    expected_turn_cols = {
        "selected_tools",
        "triage_model",
        "triage_seconds",
        "triage_fallback",
        "watch_video",
        "link_context_sources",
        "recall_user_ids",
        "pre_answer_seconds",
        "cited_domains",
        "inline_memory_writes",
        "inline_memory_forgets",
        "inline_cooldown",
    }
    assert expected_turn_cols <= turn_cols
    assert {
        "id",
        "source_message_id",
        "guild_id",
        "channel_id",
        "author_id",
        "author_name",
        "author_display_name",
        "surface",
        "route",
        "model",
        "effort",
        "backend",
        "streaming",
        "selected_tools",
        "error_type",
        "status_code",
        "error_message",
        "elapsed_seconds",
        "had_reasoning",
        "had_content",
        "created_at",
    } == failure_cols
    assert {
        "ix_reply_failure_created_at",
        "ix_reply_failure_source_message_id",
        "ix_reply_failure_author_created_at",
    } <= failure_indexes
    assert existing == [(1001, None, None, None)]


async def test_feedback_store_writes_upsert_reply_user_and_skip_missing_turn() -> None:
    """Turn, failure, vote, modal downvote, and regen writes upsert `reply_user` atomically."""
    await record_reply_turn(
        reply_message_id=9801,
        source_message_id=8801,
        guild_id=10,
        channel_id=20,
        author_id=401,
        author_name="asker_one",
        author_display_name="Server Nick",
        author_global_name="Asker Global",
        author_avatar_url="https://cdn.test/401.png",
        surface="gateway",
        route="QA",
        model="m1",
        effort="medium",
        backend="responses",
        question="hi",
        answer="hello",
    )
    await record_reply_failure(
        source_message_id=8802,
        guild_id=10,
        channel_id=20,
        author_id=402,
        author_name="fail_user",
        author_global_name="Fail Global",
        author_avatar_url="https://cdn.test/402.png",
        surface="gateway",
        streaming=True,
        error_type="TimeoutError",
        error_message="boom",
        elapsed_seconds=1.0,
        had_reasoning=False,
        had_content=False,
    )
    await toggle_feedback_vote(
        reply_message_id=9801,
        user_id=403,
        user_name="voter_up",
        user_global_name="Voter Global",
        user_avatar_url="https://cdn.test/403.png",
        vote="up",
    )
    await record_downvote_with_reason(
        reply_message_id=9801,
        user_id=404,
        user_name="voter_down",
        user_global_name="Modal Global",
        user_avatar_url="https://cdn.test/404.png",
        reason_text="missing context",
    )
    await record_regen_feedback(
        reply_message_id=9801,
        user_id=405,
        user_name="regen_user",
        user_global_name="Regen Global",
        user_avatar_url="https://cdn.test/405.png",
    )
    # Missing-turn calls return early without writing `reply_user`.
    assert (
        await toggle_feedback_vote(
            reply_message_id=999999,
            user_id=406,
            user_name="ghost",
            user_global_name="Ghost",
            vote="up",
        )
        is None
    )
    assert (
        await record_downvote_with_reason(
            reply_message_id=999999, user_id=406, user_name="ghost", reason_text="nope"
        )
        is None
    )
    await record_regen_feedback(reply_message_id=999999, user_id=406, user_name="ghost")

    profiles = await load_reply_users(user_ids=[401, 402, 403, 404, 405, 406])
    assert set(profiles) == {401, 402, 403, 404, 405}
    assert (profiles[401].username, profiles[401].global_name, profiles[401].avatar_url) == (
        "asker_one",
        "Asker Global",
        "https://cdn.test/401.png",
    )
    assert (profiles[402].username, profiles[402].global_name, profiles[402].avatar_url) == (
        "fail_user",
        "Fail Global",
        "https://cdn.test/402.png",
    )
    assert (profiles[403].username, profiles[403].global_name, profiles[403].avatar_url) == (
        "voter_up",
        "Voter Global",
        "https://cdn.test/403.png",
    )
    assert (profiles[404].username, profiles[404].global_name, profiles[404].avatar_url) == (
        "voter_down",
        "Modal Global",
        "https://cdn.test/404.png",
    )
    assert (profiles[405].username, profiles[405].global_name, profiles[405].avatar_url) == (
        "regen_user",
        "Regen Global",
        "https://cdn.test/405.png",
    )


async def test_add_reply_turn_cost_adds_atomically_and_handles_null_and_missing() -> None:
    """`add_reply_turn_cost` adds onto float, initializes NULL, ignores missing rows, and rejects negative."""
    await record_reply_turn(
        reply_message_id=9501,
        source_message_id=8501,
        guild_id=500,
        channel_id=600,
        author_id=100,
        surface="gateway",
        route="QA",
        model="gemini-4-neon",
        effort="medium",
        backend="responses",
        question="draw a cat",
        answer="here",
        telemetry=ReplyTurnTelemetry(cost_usd=0.015),
    )
    await add_reply_turn_cost(reply_message_id=9501, additional_cost_usd=0.04)
    await add_reply_turn_cost(reply_message_id=9501, additional_cost_usd=0.08)
    row = await load_reply_turn(reply_message_id=9501)
    assert row is not None
    assert row.cost_usd == pytest.approx(0.015 + 0.04 + 0.08)

    # Unpriced QA row (`cost_usd=None`) still captures incurred inline media spend.
    await _seed_turn(reply_message_id=9502)
    before = await load_reply_turn(reply_message_id=9502)
    assert before is not None
    assert before.cost_usd is None
    await add_reply_turn_cost(reply_message_id=9502, additional_cost_usd=0.08)
    after = await load_reply_turn(reply_message_id=9502)
    assert after is not None
    assert after.cost_usd == pytest.approx(0.08)

    # Missing row is a clean no-op; negative cost raises ValueError.
    await add_reply_turn_cost(reply_message_id=999998, additional_cost_usd=0.05)
    with pytest.raises(ValueError, match="non-negative"):
        await add_reply_turn_cost(reply_message_id=9501, additional_cost_usd=-0.01)
