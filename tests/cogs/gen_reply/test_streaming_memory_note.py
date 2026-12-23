"""Tests for the memory note under a reply."""

from __future__ import annotations

import asyncio

import pytest

from discordbot.typings.memory import MemoryWriteSummary
from discordbot.utils.discord_embeds import DISCORD_MESSAGE_LIMIT
from discordbot.utils.llm_transcript import USAGE_FOOTER_RE
from discordbot.utils.media_delivery import MediaItem, MediaPlan, MediaDeliveryPlanner
from discordbot.cogs.gen_reply.answer import (
    memory_report_for,
    memory_reports_for,
    render_memory_note,
)
from discordbot.cogs.gen_reply.prompts import inline_tags_section
from discordbot.cogs.gen_reply.streaming import MEMORY_PENDING_NOTE
from discordbot.cogs.gen_reply.references import message_link_texts, authored_link_texts
from discordbot.cogs.gen_reply.inline_media import InlineMediaAttacher

from tests.helpers.casting import as_message
from tests.helpers.reply_fakes import (
    TEST_LLM_MODEL,
    FakeAuthor,
    FakeMessage,
    _stream,
    _streamer,
    _text_event,
    _media_builder,
    _completed_event,
    _stream_events_from,
)


async def test_set_memory_note_splices_before_the_usage_footer() -> None:
    """The memory note lands seconds after the answer and must not break the footer.

    It goes before the usage footer for the same reason the hosted-URL line does: appended
    after it, `USAGE_FOOTER_RE` could no longer strip the footer, and every later history
    render would carry the model / token / cost line inside the bot's own answer. Directly above
    the footer, the note comes off with it (#865).
    """
    message = FakeMessage()
    streamer = _streamer(message=message)
    await _stream(
        streamer=streamer,
        responses=_stream_events_from(
            events=[_text_event(delta="好喔"), _completed_event(input_tokens=3, output_tokens=4)]
        ),
    )
    await streamer.set_memory_note(line="-# ✏️ 記下了 使用者偏好繁體中文")

    content = message.replies[0].content or ""
    assert "記下了 使用者偏好繁體中文" in content
    assert content.index("記下了") < content.index(f"-# {TEST_LLM_MODEL}")
    assert USAGE_FOOTER_RE.sub("", content) == "好喔"


async def test_set_memory_note_declines_when_the_reply_is_already_full() -> None:
    """A reply whose final message has no room left keeps what it has rather than overflowing."""
    message = FakeMessage()
    streamer = _streamer(message=message)
    footer = f"\n\n-# {TEST_LLM_MODEL} · ⬆ 3 ⬇ 4"
    await _stream(
        streamer=streamer,
        responses=_stream_events_from(
            events=[
                _text_event(delta="x" * (DISCORD_MESSAGE_LIMIT - len(footer) - 5)),
                _completed_event(input_tokens=3, output_tokens=4),
            ]
        ),
    )
    assert len(streamer.reply_messages) == 1
    before = message.replies[0].content
    await streamer.set_memory_note(line="-# ✏️ 記下了 使用者偏好繁體中文")
    assert message.replies[0].content == before


async def test_the_outcome_note_replaces_the_pending_one() -> None:
    """One turn shows one memory note, not a running log of one.

    The pending note is a promise the outcome takes back, so it has to be removed rather than
    written under: two `-#` lines saying different things about the same turn read as two
    separate pieces of memory work.
    """
    message = FakeMessage()
    streamer = _streamer(message=message)
    await _stream(
        streamer=streamer,
        responses=_stream_events_from(
            events=[
                _text_event(delta="好喔<write-memory>他喜歡繁體中文</write-memory>"),
                _completed_event(input_tokens=3, output_tokens=4),
            ]
        ),
    )
    assert MEMORY_PENDING_NOTE in (message.replies[0].content or "")

    await streamer.set_memory_note(line="-# ✏️ 記下了 使用者偏好繁體中文")

    content = message.replies[0].content or ""
    assert MEMORY_PENDING_NOTE not in content
    assert content.count("-# ✏️") == 1


async def test_the_pending_note_survives_a_hosted_media_splice(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A hosted-URL line lands between the note and the footer, so the note is no longer last.

    `InlineMediaAttacher.apply_media_edit` rebuilds the content as body + hosted-URL line + footer,
    which puts the pending note mid-string. Removing it off the end would then leave both notes on
    screen.
    """
    message = FakeMessage()
    streamer = _streamer(message=message)
    await _stream(
        streamer=streamer,
        responses=_stream_events_from(
            events=[
                _text_event(delta="好喔<write-memory>他喜歡繁體中文</write-memory>"),
                _completed_event(input_tokens=3, output_tokens=4),
            ]
        ),
    )

    async def fake_collect(self: InlineMediaAttacher) -> list[MediaItem]:
        del self
        return [MediaItem(source=b"mp4", filename="x.mp4")]

    async def fake_plan(self: MediaDeliveryPlanner, **_kwargs: object) -> MediaPlan:
        del self
        return MediaPlan(hosted_urls=["https://media.example/x.mp4"])

    monkeypatch.setattr(InlineMediaAttacher, "_collect_generated_media", fake_collect)
    monkeypatch.setattr(MediaDeliveryPlanner, "plan", fake_plan)
    await streamer._attach_generated_media()

    await streamer.set_memory_note(line="-# ✏️ 記下了 使用者偏好繁體中文")

    content = message.replies[0].content or ""
    assert MEMORY_PENDING_NOTE not in content
    assert "https://media.example/x.mp4" in content
    assert content.count("-# ✏️") == 1


async def test_the_pending_note_never_reaches_the_answer_text() -> None:
    """`full_reply` is the transcript the memory reviewer reads and history renders later.

    The note is chrome the bot added, not something it said. `USAGE_FOOTER_RE` cannot be relied
    on to remove it downstream either: it takes the note only while the note sits directly above
    the footer, which a hosted-URL line breaks.
    """
    message = FakeMessage()
    streamer = _streamer(message=message)
    full_reply = await _stream(
        streamer=streamer,
        responses=_stream_events_from(
            events=[
                _text_event(delta="好喔<write-memory>他喜歡繁體中文</write-memory>"),
                _completed_event(input_tokens=3, output_tokens=4),
            ]
        ),
    )

    assert MEMORY_PENDING_NOTE in (message.replies[0].content or "")
    assert MEMORY_PENDING_NOTE not in full_reply
    assert USAGE_FOOTER_RE.sub("", full_reply) == "好喔"


@pytest.mark.parametrize(
    ("delta", "expected"),
    [
        ("好，我不會再提了<forget-memory>我住在台中</forget-memory>", "好，我不會再提了"),
        # No prose, so the message Discord stores opens on the note.
        ("<forget-memory>我住在台中</forget-memory>", ""),
    ],
    ids=["with_prose", "note_only"],
)
async def test_a_memory_note_never_reaches_a_later_turns_history(
    delta: str, expected: str
) -> None:
    """The memory note comes off wherever the bot's own reply is read back.

    A gateway turn re-reads the reply off Discord rather than `full_reply`, and the forget line
    quotes what the user asked to drop, so a note left on would hand the forgotten item back to
    the answer model and both memory reviews on every later turn (#865).
    """
    message = FakeMessage()
    streamer = _streamer(message=message)
    await _stream(
        streamer=streamer,
        responses=_stream_events_from(
            events=[_text_event(delta=delta), _completed_event(input_tokens=3, output_tokens=4)]
        ),
    )
    await memory_report_for(streamer=streamer)(
        MemoryWriteSummary(remembered=("使用者偏好繁體中文",), forgotten=("我住在台中",))
    )
    on_screen = message.replies[0].content or ""
    assert "我住在台中" in on_screen, "the note never landed, so this proves nothing"

    # Discord trims a message's leading and trailing whitespace before storing it.
    bot_reply = as_message(
        fake=FakeMessage(content=on_screen.strip(), author=FakeAuthor(bot=True, user_id=999))
    )
    assert _media_builder().get_cleaned_content(message=bot_reply) == expected
    spans = [
        *message_link_texts(message=bot_reply, strip_usage_footer=True),
        *authored_link_texts(message=bot_reply),
    ]
    assert all("使用者偏好繁體中文" not in span and "台中" not in span for span in spans)


@pytest.mark.parametrize(
    ("carries_turn_notices", "delta", "expected"),
    [
        (True, "好喔<write-memory>他喜歡繁體中文</write-memory>", True),
        (True, "好喔<forget-memory>他討厭貓</forget-memory>", True),
        (True, "好喔", False),
        (False, "好喔<write-memory>他喜歡繁體中文</write-memory>", False),
    ],
    ids=["a-write-marker", "a-forget-marker", "no-marker", "a-media-persona-reply"],
)
async def test_the_pending_note_is_written_only_when_something_can_take_it_back(
    carries_turn_notices: bool, delta: str, expected: bool
) -> None:
    """A promise of more to come must never outlive the thing that would withdraw it.

    A media persona reply is the case that makes this a guard rather than a formality: markers
    are extracted on every route, but only the QA route schedules memory, so that streamer would
    caption a delivered image with `正在整理記憶⋯` and nothing would ever replace it.
    """
    message = FakeMessage()
    streamer = _streamer(message=message, carries_turn_notices=carries_turn_notices)
    await _stream(
        streamer=streamer,
        responses=_stream_events_from(
            events=[_text_event(delta=delta), _completed_event(input_tokens=3, output_tokens=4)]
        ),
    )

    assert (MEMORY_PENDING_NOTE in (message.replies[0].content or "")) is expected


async def test_an_outcome_too_long_to_splice_withdraws_the_pending_note() -> None:
    """A reply can have room for the promise and none for the answer that replaces it.

    The pending note is a dozen characters; the outcome names what was recorded and runs
    several times that. Declining the edit would leave `正在整理記憶⋯` standing for good, which
    is the one outcome worse than showing nothing at all.
    """
    message = FakeMessage()
    streamer = _streamer(message=message)
    await _stream(
        streamer=streamer,
        responses=_stream_events_from(
            events=[
                _text_event(delta="x" * (DISCORD_MESSAGE_LIMIT - 90)),
                _text_event(delta="<write-memory>他喜歡繁體中文</write-memory>"),
                _completed_event(input_tokens=3, output_tokens=4),
            ]
        ),
    )
    assert MEMORY_PENDING_NOTE in (message.replies[0].content or "")

    await streamer.set_memory_note(line=f"-# ✏️ 記下了 {'長' * 60}")

    content = message.replies[0].content or ""
    assert MEMORY_PENDING_NOTE not in content
    assert "記下了" not in content
    assert USAGE_FOOTER_RE.search(content) is not None


async def test_pending_and_final_memory_notes_land_on_chunked_plain_text_tail() -> None:
    """Long replies chunk as plain text whose final chunk carries and replaces post-finalization notes."""
    message = FakeMessage()
    streamer = _streamer(message=message)
    await _stream(
        streamer=streamer,
        responses=_stream_events_from(
            events=[
                _text_event(delta="x" * 2300),
                _text_event(delta="<write-memory>他喜歡繁體中文</write-memory>"),
                _completed_event(input_tokens=3, output_tokens=4),
            ]
        ),
    )

    chunks = [message.replies[0]]
    while chunks[-1].replies:
        chunks.append(chunks[-1].replies[-1])
    assert len(chunks) == 2, "the reply did not chunk, so this test proves nothing"
    assert all(chunk.flags is None and chunk.components == [] for chunk in chunks)
    assert MEMORY_PENDING_NOTE not in (chunks[0].content or "")
    assert MEMORY_PENDING_NOTE in (chunks[-1].content or "")

    await streamer.set_schedule_note(line="-# ⏰ 已設定每日提醒")
    await streamer.set_cooldown_note(line="-# 🧊 已進入冷靜期")
    await streamer.set_quota_note(line="-# ⏳ 剩餘額度 20%")
    await streamer.set_memory_note(line="-# ✏️ 記下了 他喜歡繁體中文")
    await streamer._write_hint_line(notices=("影片生成失敗",))

    tail_text = chunks[-1].content or ""
    assert len(tail_text) <= DISCORD_MESSAGE_LIMIT
    assert MEMORY_PENDING_NOTE not in tail_text
    assert "-# 影片生成失敗" in tail_text
    assert "-# ⏰ 已設定每日提醒" in tail_text
    assert "-# 🧊 已進入冷靜期" in tail_text
    assert "-# ✏️ 記下了 他喜歡繁體中文" in tail_text
    assert "-# ⏳ 剩餘額度 20%" in tail_text
    assert tail_text.index("-# ✏️ 記下了 他喜歡繁體中文") < tail_text.index(f"-# {TEST_LLM_MODEL}")
    assert tail_text.index(f"-# {TEST_LLM_MODEL}") < tail_text.index("-# ⏳ 剩餘額度 20%")
    assert "✏️" not in streamer.final_answer_text()
    assert "⏰" not in streamer.final_answer_text()
    assert "🧊" not in streamer.final_answer_text()
    assert "⏳" not in streamer.final_answer_text()
    assert "影片生成失敗" not in streamer.final_answer_text()


async def test_post_finalization_notes_land_cleanly_on_footer_only_tail_chunk() -> None:
    """When body fits 2,000 chars alone and only the footer spills to chunk 2, notes land on chunk 2."""
    message = FakeMessage()
    streamer = _streamer(message=message)
    body = "x" * (DISCORD_MESSAGE_LIMIT - 5)
    await _stream(
        streamer=streamer,
        responses=_stream_events_from(
            events=[_text_event(delta=body), _completed_event(input_tokens=3, output_tokens=4)]
        ),
    )

    assert len(streamer.reply_messages) == 2
    assert message.replies[0].content == body
    tail = message.replies[0].replies[0]

    await streamer.set_memory_note(line="-# ✏️ 記下了 偏好繁體中文")
    await streamer.set_quota_note(line="-# ⏳ 剩餘額度 15%")

    tail_content = tail.content or ""
    assert message.replies[0].content == body
    assert "-# ✏️ 記下了 偏好繁體中文" in tail_content
    assert "-# ⏳ 剩餘額度 15%" in tail_content
    assert len(tail_content) <= DISCORD_MESSAGE_LIMIT
    bot_tail = as_message(
        fake=FakeMessage(content=tail_content.strip(), author=FakeAuthor(bot=True, user_id=999))
    )
    assert _media_builder().get_cleaned_content(message=bot_tail) == ""


async def test_memory_note_replacement_preserves_matching_body_text() -> None:
    """A reply whose body literally quotes `MEMORY_PENDING_NOTE` is never corrupted by note edits."""
    message = FakeMessage()
    streamer = _streamer(message=message)
    quoted_body = f"提示文字會顯示\n{MEMORY_PENDING_NOTE}\n像這樣"
    full_reply = await _stream(
        streamer=streamer,
        responses=_stream_events_from(
            events=[
                _text_event(delta=f"{quoted_body}<write-memory>喜歡貓</write-memory>"),
                _completed_event(input_tokens=3, output_tokens=4),
            ]
        ),
    )

    assert full_reply.startswith(quoted_body)
    assert (message.replies[0].content or "").count(MEMORY_PENDING_NOTE) == 2

    await streamer.set_memory_note(line="-# ✏️ 記下了 喜歡貓")

    content = message.replies[0].content or ""
    assert content.startswith(quoted_body)
    assert content.count(MEMORY_PENDING_NOTE) == 1
    assert "-# ✏️ 記下了 喜歡貓" in content


@pytest.mark.parametrize(
    ("summary", "expected_line"),
    [
        (
            MemoryWriteSummary(forgotten=("我住在台中",), forget_outcome="deleted"),
            "-# 🩹 不再記得 我住在台中",
        ),
        (MemoryWriteSummary(forget_outcome="not_found"), "-# 🩹 沒有找到可刪除的對應記憶"),
        (MemoryWriteSummary(forget_outcome="failed"), "-# 🩹 這次沒有刪掉任何記憶"),
        (
            MemoryWriteSummary(remembered=("現在住台南",), forget_outcome="not_found"),
            "-# ✏️ 記下了 現在住台南\n-# 🩹 沒有找到可刪除的對應記憶",
        ),
        (
            MemoryWriteSummary(remembered=("現在住台南",), forget_outcome="failed"),
            "-# ✏️ 記下了 現在住台南\n-# 🩹 這次沒有刪掉任何記憶",
        ),
        (MemoryWriteSummary(), "-# ✏️ 這次沒有記下什麼"),
    ],
    ids=[
        "forget-deleted",
        "forget-not-found",
        "forget-failed",
        "remember-and-forget-not-found",
        "remember-and-forget-failed",
        "nothing-recorded",
    ],
)
async def test_memory_report_renders_truthful_forget_outcomes_and_strips_from_history(
    summary: MemoryWriteSummary, expected_line: str
) -> None:
    """Every truthful forget/remember footer line renders cleanly and strips on re-read."""
    message = FakeMessage()
    streamer = _streamer(message=message)
    await _stream(
        streamer=streamer,
        responses=_stream_events_from(
            events=[_text_event(delta="好喔"), _completed_event(input_tokens=3, output_tokens=4)]
        ),
    )

    await memory_report_for(streamer=streamer)(summary)

    content = message.replies[0].content or ""
    assert expected_line in content
    assert USAGE_FOOTER_RE.sub("", content) == "好喔"


@pytest.mark.parametrize(
    ("server_memory_enabled", "expected"),
    [(True, True), (False, False)],
    ids=["public-guild-channel", "ineligible-channel"],
)
async def test_server_memory_pending_note_requires_server_memory_enabled(
    server_memory_enabled: bool, expected: bool
) -> None:
    """`<write-server-memory>` alone shows `正在整理記憶⋯` only when server memory will run."""
    message = FakeMessage()
    streamer = _streamer(message=message, server_memory_enabled=server_memory_enabled)
    await _stream(
        streamer=streamer,
        responses=_stream_events_from(
            events=[
                _text_event(delta="好喔<write-server-memory>週五聊炸雞</write-server-memory>"),
                _completed_event(input_tokens=3, output_tokens=4),
            ]
        ),
    )

    assert (MEMORY_PENDING_NOTE in (message.replies[0].content or "")) is expected


async def test_server_memory_only_report_updates_and_settles_pending_note() -> None:
    """Server-only turns show `群組記憶：...` when saved and `這次沒有記下什麼` when rejected."""
    for summary, expected in (
        (
            MemoryWriteSummary(remembered=("社群週五愛聊炸雞",)),
            "-# ✏️ 記下了 群組記憶：社群週五愛聊炸雞",
        ),
        (MemoryWriteSummary(), "-# ✏️ 這次沒有記下什麼"),
    ):
        message = FakeMessage()
        streamer = _streamer(message=message, server_memory_enabled=True)
        await _stream(
            streamer=streamer,
            responses=_stream_events_from(
                events=[
                    _text_event(delta="好喔<write-server-memory>週五聊炸雞</write-server-memory>"),
                    _completed_event(input_tokens=3, output_tokens=4),
                ]
            ),
        )
        assert MEMORY_PENDING_NOTE in (message.replies[0].content or "")
        user_report, server_report = memory_reports_for(
            streamer=streamer, expect_user=False, expect_server=True
        )
        assert user_report is None
        assert server_report is not None

        await server_report(summary)

        content = message.replies[0].content or ""
        assert MEMORY_PENDING_NOTE not in content
        assert expected in content
        assert USAGE_FOOTER_RE.sub("", content) == "好喔"


async def test_dual_scope_reports_merge_cleanly_without_clobbering_or_premature_empty() -> None:
    """Dual user + server reports keep pending until both settle and merge both scopes cleanly."""
    # Case 1: server settles first (with note), user settles second (with note) -> merged.
    message = FakeMessage()
    streamer = _streamer(message=message, server_memory_enabled=True)
    await _stream(
        streamer=streamer,
        responses=_stream_events_from(
            events=[
                _text_event(
                    delta=(
                        "好喔<write-memory>偏好繁體中文</write-memory>"
                        "<write-server-memory>社群週五愛聊炸雞</write-server-memory>"
                    )
                ),
                _completed_event(input_tokens=3, output_tokens=4),
            ]
        ),
    )
    user_report, server_report = memory_reports_for(
        streamer=streamer, expect_user=True, expect_server=True
    )
    assert user_report is not None
    assert server_report is not None

    await server_report(MemoryWriteSummary(remembered=("社群週五愛聊炸雞",)))
    interim = message.replies[0].content or ""
    assert "-# ✏️ 記下了 群組記憶：社群週五愛聊炸雞" in interim
    assert MEMORY_PENDING_NOTE in interim
    assert "這次沒有記下什麼" not in interim

    await user_report(MemoryWriteSummary(remembered=("偏好繁體中文",)))
    final = message.replies[0].content or ""
    assert MEMORY_PENDING_NOTE not in final
    assert "-# ✏️ 記下了 偏好繁體中文；群組記憶：社群週五愛聊炸雞" in final
    assert USAGE_FOOTER_RE.sub("", final) == "好喔"

    # Case 2: first scope yields nothing while second is pending -> stays pending until both empty.
    empty_msg = FakeMessage()
    empty_streamer = _streamer(message=empty_msg, server_memory_enabled=True)
    await _stream(
        streamer=empty_streamer,
        responses=_stream_events_from(
            events=[
                _text_event(
                    delta="<write-memory>無訊號</write-memory><write-server-memory>無訊號</write-server-memory>好"
                ),
                _completed_event(input_tokens=3, output_tokens=4),
            ]
        ),
    )
    u_rep, s_rep = memory_reports_for(
        streamer=empty_streamer, expect_user=True, expect_server=True
    )
    assert u_rep is not None
    assert s_rep is not None
    await s_rep(MemoryWriteSummary())
    assert MEMORY_PENDING_NOTE in (empty_msg.replies[0].content or "")
    assert "這次沒有記下什麼" not in (empty_msg.replies[0].content or "")
    await u_rep(MemoryWriteSummary())
    assert "-# ✏️ 這次沒有記下什麼" in (empty_msg.replies[0].content or "")
    assert MEMORY_PENDING_NOTE not in (empty_msg.replies[0].content or "")

    # Case 3: concurrent completion is serialized so neither scope clobbers the other.
    race_msg = FakeMessage()
    race_streamer = _streamer(message=race_msg, server_memory_enabled=True)
    await _stream(
        streamer=race_streamer,
        responses=_stream_events_from(
            events=[
                _text_event(
                    delta="<write-memory>喜歡貓</write-memory><write-server-memory>群梗</write-server-memory>好"
                ),
                _completed_event(input_tokens=3, output_tokens=4),
            ]
        ),
    )
    u_race, s_race = memory_reports_for(
        streamer=race_streamer, expect_user=True, expect_server=True
    )
    assert u_race is not None
    assert s_race is not None
    await asyncio.gather(
        u_race(MemoryWriteSummary(remembered=("喜歡貓",))),
        s_race(MemoryWriteSummary(remembered=("群梗",))),
    )
    raced = race_msg.replies[0].content or ""
    assert "-# ✏️ 記下了 喜歡貓；群組記憶：群梗" in raced
    assert MEMORY_PENDING_NOTE not in raced


def test_reply_prompt_forbids_claiming_completed_memory_writes_in_prose() -> None:
    """The memory prompt section forbids claiming memory writes/deletes already succeeded in prose."""
    tags_prompt = inline_tags_section(gemini_key_configured=False, cooldown_enabled=False)
    assert "NEVER state in your reply prose that you have already remembered" in tags_prompt
    assert "Acknowledging in persona what the user asked for is fine" not in tags_prompt
    assert (
        render_memory_note(user=MemoryWriteSummary(private=2)) == "-# ✏️ 記下了 另外私下記了 2 則"
    )
