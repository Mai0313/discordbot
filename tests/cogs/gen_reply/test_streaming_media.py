"""Tests for the media an answer's inline markers attach to its reply."""

from __future__ import annotations

from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, cast
import asyncio
from datetime import UTC, datetime

import pytest

from discordbot.typings.media import (
    VOICE_REPLY_FILENAME,
    INLINE_IMAGE_FILENAME,
    INLINE_VIDEO_FILENAME,
    LoadedMedia,
    music_filename,
)
from discordbot.utils.discord_embeds import DISCORD_MESSAGE_LIMIT
from discordbot.utils.llm_transcript import USAGE_FOOTER_RE
from discordbot.utils.media_delivery import (
    DISCORD_ATTACHMENT_LIMIT,
    MediaItem,
    MediaPlan,
    MediaDeliveryPlanner,
)
from discordbot.cogs.gen_reply.markers import MAX_INLINE_IMAGES, InlineMarkers, InlineMediaPrompt
from discordbot.cogs.gen_reply.surface import TurnSurface, ScheduledTurnTrigger
from discordbot.typings.context_budgets import MAX_VIDEO_REFERENCE_IMAGES
from discordbot.cogs.gen_reply.streaming import ResponseStreamer
from discordbot.cogs.gen_reply.generation import (
    MusicClip,
    VoiceClip,
    MediaOutcome,
    VoiceOutcome,
    RenderedMedia,
    ImageGenerator,
    MusicGenerator,
    VideoGenerator,
    VoiceGenerator,
    MediaRenderTelemetry,
    MediaGenerationResult,
)
from discordbot.cogs.gen_reply.inline_media import (
    IMAGE_SAFETY_NOTICE,
    VIDEO_SAFETY_NOTICE,
    IMAGE_FAILURE_NOTICE,
    MUSIC_FAILURE_NOTICE,
    VIDEO_FAILURE_NOTICE,
    VOICE_FAILURE_NOTICE,
    VOICE_TIMEOUT_NOTICE,
    MEDIA_ATTACH_FAILURE_NOTICE,
    MEDIA_OVERSIZE_FAILURE_NOTICE,
    InlineMediaAttacher,
)
from discordbot.cogs.gen_reply.status_marks import (
    IMAGE_EMOJI,
    MUSIC_EMOJI,
    VIDEO_EMOJI,
    VOICE_EMOJI,
)

from tests.helpers.casting import as_message, make_forbidden, make_not_found
from tests.helpers.reply_fakes import (
    FakeGuild,
    FakeReply,
    FakeMessage,
    _stream,
    _streamer,
    _text_event,
    _stream_events,
    _completed_event,
    _stream_events_from,
)
from tests.helpers.link_sources import hosting_planner, hosting_off_planner
from tests.helpers.logfire_capture import capture_logs

if TYPE_CHECKING:
    from pathlib import Path

    from discordbot.cogs.gen_reply.input import MessageInputBuilder


async def test_deleted_reply_skips_media_attach_without_hint() -> None:
    """Media requested on a since-deleted reply is dropped silently, with no notice or reaction."""
    message = FakeMessage()
    reply = FakeReply()
    reply.edit_error = make_not_found()
    synthesizer = _FakeVoiceGenerator()

    await _stream(
        streamer=_streamer(
            message=message, reply=reply, voice_generator=cast("VoiceGenerator", synthesizer)
        ),
        responses=_stream_events_from(events=_voice_marker_events()),
    )

    assert synthesizer.calls == []
    assert message.added_reactions == []


@pytest.mark.parametrize(
    argnames=("markers", "warned"),
    argvalues=[
        (InlineMarkers(cleaned_text="", voice_requested=True), True),
        (InlineMarkers(cleaned_text="", image_prompts=[InlineMediaPrompt(prompt="a cat")]), True),
        (InlineMarkers(cleaned_text="", music_prompt="a song"), True),
        (InlineMarkers(cleaned_text="", video_prompt=InlineMediaPrompt(prompt="a clip")), True),
        (InlineMarkers(cleaned_text=""), False),
    ],
    ids=["voice", "image", "music", "video", "none"],
)
async def test_media_a_never_sent_reply_asked_for_logs_without_reactions(
    monkeypatch: pytest.MonkeyPatch, markers: InlineMarkers, warned: bool
) -> None:
    """With no reply to attach to, requested media logs a warning and adds no reactions."""
    message = FakeMessage()
    streamer = _streamer(message=message)
    streamer.markers = markers
    warns = capture_logs(monkeypatch=monkeypatch, level="warn")

    notices = await streamer._attach_generated_media()

    assert notices == []
    assert message.added_reactions == []
    assert bool(warns) is warned


# ---- voice (spoken reply) ----


class _FakeVoiceGenerator:
    """Records generate calls and returns a configurable VoiceClip for streamer voice tests."""

    def __init__(
        self,
        audio: bytes | None = b"RIFFfake-wav",
        outcome: VoiceOutcome = "ok",
        telemetry: MediaRenderTelemetry | None = None,
    ) -> None:
        """Stores the audio bytes (None to simulate failure) and the reported outcome."""
        self.audio = audio
        self.outcome = outcome
        self.telemetry = telemetry or MediaRenderTelemetry()
        self.calls: list[dict[str, str]] = []
        self.styles: list[str | None] = []

    async def generate(self, text: str, end_user_id: str, style: str | None = None) -> VoiceClip:
        """Records the spoken-text request and its style, and returns the preset VoiceClip."""
        self.calls.append({"text": text, "end_user_id": end_user_id})
        self.styles.append(style)
        return VoiceClip(audio=self.audio, outcome=self.outcome, telemetry=self.telemetry)


def _voice_marker_events() -> list[SimpleNamespace]:
    """A single-turn stream whose reply wraps one segment in <generate-voice> tags."""
    return [
        _text_event(delta="閉嘴啦白痴 "),
        _text_event(delta="<generate-voice>嗆爆你</generate-voice>"),
        _text_event(delta=" 滾"),
        _completed_event(input_tokens=3, output_tokens=4),
    ]


def _assert_no_voice_tags(text: str) -> None:
    """Asserts neither voice tag leaked into the visible reply."""
    assert "<generate-voice>" not in text
    assert "</generate-voice>" not in text


async def test_voice_marker_triggers_synthesis_and_strips_tag() -> None:
    """A <generate-voice> segment is spoken (only that part), its tags stripped, the clip attached."""
    message = FakeMessage()
    synthesizer = _FakeVoiceGenerator()

    result = await _stream(
        streamer=_streamer(message=message, voice_generator=cast("VoiceGenerator", synthesizer)),
        responses=_stream_events_from(events=_voice_marker_events()),
    )

    _assert_no_voice_tags(result)
    # The wrapped content stays visible alongside the rest of the reply.
    assert "嗆爆你" in result
    assert "閉嘴啦白痴" in result
    # Only the wrapped segment (not the whole reply) is spoken.
    assert synthesizer.calls == [{"text": "嗆爆你", "end_user_id": message.author.name}]
    assert message.replies[0].file is not None
    assert message.replies[0].file.filename == VOICE_REPLY_FILENAME
    # The source message is marked with the voice app emoji while the clip is produced.
    assert message.added_reactions == [VOICE_EMOJI]
    assert synthesizer.styles == [None]


async def test_voice_style_reaches_synthesis_and_stays_hidden() -> None:
    """A <voice-style> direction is handed to synthesis and never shown in the reply."""
    message = FakeMessage()
    synthesizer = _FakeVoiceGenerator()
    events = _voice_marker_events()
    events.insert(1, _text_event(delta="<voice-style>whispering</voice-style>"))

    result = await _stream(
        streamer=_streamer(message=message, voice_generator=cast("VoiceGenerator", synthesizer)),
        responses=_stream_events_from(events=events),
    )

    assert synthesizer.styles == ["whispering"]
    assert synthesizer.calls == [{"text": "嗆爆你", "end_user_id": message.author.name}]
    assert "whispering" not in result
    assert "voice-style" not in result


async def test_voice_marker_absent_no_synthesis() -> None:
    """A normal reply (no <generate-voice>) never calls the synthesizer and attaches no file."""
    message = FakeMessage()
    synthesizer = _FakeVoiceGenerator()

    await _stream(
        streamer=_streamer(message=message, voice_generator=cast("VoiceGenerator", synthesizer)),
        responses=_stream_events(),
    )

    assert synthesizer.calls == []
    assert message.replies[0].file is None
    # The model chose no voice, so there is nothing to hint about.
    assert message.added_reactions == []


async def test_voice_disabled_still_strips_marker() -> None:
    """With no synthesizer (voice off) the tags are still stripped and no file attaches."""
    message = FakeMessage()

    result = await _stream(
        streamer=_streamer(message=message),
        responses=_stream_events_from(events=_voice_marker_events()),
    )

    _assert_no_voice_tags(result)
    assert "嗆爆你" in result
    assert message.replies[0].file is None
    assert message.added_reactions == []


async def test_voice_synthesis_failure_leaves_text_reply() -> None:
    """A synthesis error leaves a clean text reply with a plain -# notice and no warning reaction."""
    message = FakeMessage()
    synthesizer = _FakeVoiceGenerator(audio=None, outcome="error")

    result = await _stream(
        streamer=_streamer(message=message, voice_generator=cast("VoiceGenerator", synthesizer)),
        responses=_stream_events_from(events=_voice_marker_events()),
    )

    _assert_no_voice_tags(result)
    reply_content = message.replies[0].content or ""
    assert message.replies[0].file is None
    assert message.added_reactions == [VOICE_EMOJI]
    assert f"-# {VOICE_FAILURE_NOTICE}" in reply_content
    assert "⚠️" not in reply_content
    assert "⏱️" not in reply_content
    assert VOICE_FAILURE_NOTICE not in result


async def test_voice_synthesis_timeout_writes_timeout_subtext() -> None:
    """A synthesis timeout leaves a text reply with plain -# timeout subtext and no clock reaction."""
    message = FakeMessage()
    synthesizer = _FakeVoiceGenerator(audio=None, outcome="timeout")

    result = await _stream(
        streamer=_streamer(message=message, voice_generator=cast("VoiceGenerator", synthesizer)),
        responses=_stream_events_from(events=_voice_marker_events()),
    )

    _assert_no_voice_tags(result)
    reply_content = message.replies[0].content or ""
    assert message.replies[0].file is None
    assert message.added_reactions == [VOICE_EMOJI]
    assert f"-# {VOICE_TIMEOUT_NOTICE}" in reply_content
    assert "⏱️" not in reply_content
    assert VOICE_TIMEOUT_NOTICE not in result


async def test_voice_with_nothing_to_say_leaves_no_hint() -> None:
    """An empty clip is not a failure: no file attaches and no failure notice is written."""
    message = FakeMessage()
    synthesizer = _FakeVoiceGenerator(audio=None, outcome="empty")

    await _stream(
        streamer=_streamer(message=message, voice_generator=cast("VoiceGenerator", synthesizer)),
        responses=_stream_events_from(events=_voice_marker_events()),
    )

    reply_content = message.replies[0].content or ""
    assert message.replies[0].file is None
    assert message.added_reactions == [VOICE_EMOJI]
    assert VOICE_FAILURE_NOTICE not in reply_content
    assert VOICE_TIMEOUT_NOTICE not in reply_content


async def test_voice_too_big_falls_back_to_hosted_url(tmp_path: Path) -> None:
    """A voice clip past the upload limit is hosted and its URL appended, not silently dropped."""
    message = FakeMessage()
    # 4-byte ceiling so the fake WAV (larger) exceeds it, like a long WAV in a 20 MiB DM.
    message.guild = FakeGuild(filesize_limit=4)
    synthesizer = _FakeVoiceGenerator()

    result = await _stream(
        streamer=_streamer(
            message=message,
            voice_generator=cast("VoiceGenerator", synthesizer),
            media_delivery=hosting_planner(serve_dir=tmp_path),
        ),
        responses=_stream_events_from(events=_voice_marker_events()),
    )

    _assert_no_voice_tags(result)
    # The clip was hosted, not attached; its URL (a .wav) rides the reply content instead.
    assert message.replies[0].file is None
    content = message.replies[0].content or ""
    assert any(line.startswith("https://media.test/") for line in content.splitlines())
    assert ".wav" in content
    # The hosted link rides BEFORE the usage footer, so USAGE_FOOTER_RE still strips the footer from
    # later history; the link must survive that strip, and the footer must not (else it would leak
    # the model/token/cost line into the bot's answer in history / memory).
    assert USAGE_FOOTER_RE.search(content) is not None
    stripped = USAGE_FOOTER_RE.sub("", content)
    assert "media.test" in stripped
    assert "⬆" not in stripped
    # The media edit that appended the URL must carry AllowedMentions.none() so the already-pinged
    # author is never re-pinged; a regression dropping the kwarg would record None here.
    assert message.replies[0].allowed_mentions_seen[-1] is not None


async def test_finalize_media_edit_posts_followup_when_content_would_overflow(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A hosted URL on an already-near-2000-char reply rides a follow-up, not the main edit."""
    streamer = _streamer(message=FakeMessage())
    reply = FakeReply()
    streamer.reply = as_message(fake=reply)
    streamer.reply_messages = [as_message(fake=reply)]
    streamer._body_text = "x" * (DISCORD_MESSAGE_LIMIT - 10)
    streamer.stored_content = streamer._body_text

    async def fake_collect(self: InlineMediaAttacher) -> list[MediaItem]:
        del self
        return [MediaItem(source=b"wav", filename="abc.wav")]

    async def fake_plan(self: MediaDeliveryPlanner, **_kwargs: object) -> MediaPlan:
        del self
        return MediaPlan(hosted_urls=["https://media.test/abc.wav"])

    monkeypatch.setattr(InlineMediaAttacher, "_collect_generated_media", fake_collect)
    monkeypatch.setattr(MediaDeliveryPlanner, "plan", fake_plan)

    await streamer._attach_generated_media()

    # The URL did not fit the main content, so it was posted as a follow-up reply (which must keep
    # AllowedMentions.none()), appended to `reply_messages`, and the parent content was left unchanged.
    assert "media.test" not in (reply.content or "")
    assert len(reply.replies) == 1
    assert "media.test" in (reply.replies[0].content or "")
    assert streamer.reply_messages == [as_message(fake=reply), as_message(fake=reply.replies[0])]
    assert reply.allowed_mentions_seen[-1] is not None


async def test_finalize_media_edit_reports_notice_when_the_hosted_followup_fails() -> None:
    """A follow-up that never lands reports an attach failure notice instead of reacting."""
    message = FakeMessage()
    streamer = _streamer(message=message)
    reply = FakeReply()
    reply.reply_error = RuntimeError("follow-up refused")
    streamer.reply = as_message(fake=reply)
    streamer._body_text = "x" * (DISCORD_MESSAGE_LIMIT - 10)
    streamer.stored_content = streamer._body_text
    attacher = InlineMediaAttacher(
        message=streamer.message,
        surface=streamer.surface,
        markers=streamer.markers,
        media_delivery=streamer.media_delivery,
    )

    result = await attacher.apply_media_edit(
        reply=as_message(fake=reply),
        files=[],
        hosted_urls=["https://media.test/abc.wav"],
        render_with_hosted=lambda hosted_block: streamer._render_reply_content(
            hosted_block=hosted_block
        ),
    )

    assert result.landed is False
    assert result.failure_notices == [MEDIA_ATTACH_FAILURE_NOTICE]
    assert reply.replies == []
    assert message.added_reactions == []


async def test_finalize_media_edit_keeps_state_clean_when_edit_fails(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A failed hosted-URL edit must not mutate `stored_content` or leak into later memory edits."""
    message = FakeMessage()
    streamer = _streamer(message=message)
    await _stream(
        streamer=streamer,
        responses=_stream_events_from(
            events=[_text_event(delta="好喔"), _completed_event(input_tokens=3, output_tokens=4)]
        ),
    )
    reply = message.replies[0]
    before = streamer.stored_content
    reply.edit_error = RuntimeError("edit failed")

    async def fake_collect(self: InlineMediaAttacher) -> list[MediaItem]:
        del self
        return [MediaItem(source=b"mp4", filename="never-landed.mp4")]

    async def fake_plan(self: MediaDeliveryPlanner, **_kwargs: object) -> MediaPlan:
        del self
        return MediaPlan(hosted_urls=["https://media.test/never-landed.mp4"])

    monkeypatch.setattr(InlineMediaAttacher, "_collect_generated_media", fake_collect)
    monkeypatch.setattr(MediaDeliveryPlanner, "plan", fake_plan)

    notices = await streamer._attach_generated_media()

    assert streamer.stored_content == before
    assert "never-landed.mp4" not in streamer.final_answer_text()
    assert notices == [MEDIA_ATTACH_FAILURE_NOTICE]
    assert message.added_reactions == []

    reply.edit_error = None
    await streamer.set_memory_note(line="-# ✏️ 記下了 測試")
    assert "never-landed.mp4" not in (reply.content or "")
    assert "記下了 測試" in (reply.content or "")


@pytest.mark.parametrize("refused", [False, True], ids=["attached", "refused"])
async def test_only_a_landed_media_attach_is_logged_as_attached(
    monkeypatch: pytest.MonkeyPatch, refused: bool
) -> None:
    """The step's closing line says the media landed, so a refused edit must not reach it.

    Discord refuses the edit for inline music in a guild that limits uploads.
    """
    message = FakeMessage()
    reply = FakeReply()
    if refused:
        reply.edit_error = RuntimeError("file uploads are limited here")
    streamer = _streamer(message=message, reply=as_message(fake=reply))

    async def voice_clip(self: InlineMediaAttacher) -> MediaItem:
        """Stands in for a synthesized clip ready to attach."""
        del self
        return MediaItem(source=b"RIFF", filename="reply.wav")

    monkeypatch.setattr(InlineMediaAttacher, "_build_voice_candidate", voice_clip)
    logged = capture_logs(monkeypatch=monkeypatch, level="info")

    notices = await streamer._attach_generated_media()

    assert notices == ([MEDIA_ATTACH_FAILURE_NOTICE] if refused else [])
    assert message.added_reactions == []
    assert any("file_count" in fields for _, fields in logged) is not refused


async def test_media_past_the_attachment_cap_earns_the_dropped_hint(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Every inline marker at once outnumbers one message's attachments; the overflow is a loss.

    The planner reports it apart from a hosting failure, which this site treats alike.
    """
    message = FakeMessage()
    reply = FakeReply()
    streamer = _streamer(message=message, reply=as_message(fake=reply))

    async def clip(name: str) -> MediaItem:
        """Stands in for one rendered clip ready to attach."""
        return MediaItem(source=b"clip", filename=name)

    async def images(self: InlineMediaAttacher, source_images_task: object) -> list[MediaItem]:
        """Stands in for every inline image a reply may carry."""
        del self, source_images_task
        return [
            MediaItem(source=b"png", filename=f"generated_{index}.png")
            for index in range(MAX_INLINE_IMAGES)
        ]

    monkeypatch.setattr(
        InlineMediaAttacher, "_build_voice_candidate", lambda self: clip(name="reply.wav")
    )
    monkeypatch.setattr(
        InlineMediaAttacher, "_build_music_candidate", lambda self: clip(name="music.mp3")
    )
    monkeypatch.setattr(
        InlineMediaAttacher,
        "_build_video_candidate",
        lambda self, source_images_task: clip(name="video.mp4"),
    )
    monkeypatch.setattr(InlineMediaAttacher, "_build_image_candidates", images)

    notices = await streamer._attach_generated_media()

    assert reply.files is not None
    assert len(reply.files) == DISCORD_ATTACHMENT_LIMIT
    assert notices == [MEDIA_OVERSIZE_FAILURE_NOTICE]
    assert message.added_reactions == []


async def test_a_cancelled_turn_takes_its_inline_media_renders_with_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A render must not outlive the turn that wanted it, as it could not under `gather`."""
    message = FakeMessage()
    streamer = _streamer(message=message, reply=as_message(fake=FakeReply()))
    rendering = asyncio.Event()
    stopped = asyncio.Event()

    async def never_finishes(self: InlineMediaAttacher, source_images_task: object) -> MediaItem:
        """Stands in for a video render, noting when it is stopped."""
        del self, source_images_task
        rendering.set()
        try:
            await asyncio.sleep(60)
        finally:
            stopped.set()
        return MediaItem(source=b"mp4", filename="video.mp4")

    monkeypatch.setattr(InlineMediaAttacher, "_build_video_candidate", never_finishes)
    turn = asyncio.ensure_future(streamer._attach_generated_media())
    await rendering.wait()
    turn.cancel()

    with pytest.raises(asyncio.CancelledError):
        await turn
    await asyncio.wait_for(stopped.wait(), timeout=5)


def _voice_marker_mention_events() -> list[SimpleNamespace]:
    """A stream whose <generate-voice> segment contains a raw user mention."""
    return [
        _text_event(delta="<generate-voice>嗆爆 <@239270225441193986></generate-voice>"),
        _completed_event(input_tokens=3, output_tokens=4),
    ]


async def test_voice_text_strips_discord_markup() -> None:
    """The spoken clip narrates the resolved name while the visible reply keeps the mention."""
    message = FakeMessage()
    message.guild = FakeGuild(members={239270225441193986: SimpleNamespace(display_name="小明")})
    synthesizer = _FakeVoiceGenerator()

    result = await _stream(
        streamer=_streamer(message=message, voice_generator=cast("VoiceGenerator", synthesizer)),
        responses=_stream_events_from(events=_voice_marker_mention_events()),
    )

    # The visible reply keeps the clickable mention; only the spoken text is normalised.
    assert "<@239270225441193986>" in result
    assert synthesizer.calls == [{"text": "嗆爆 小明", "end_user_id": message.author.name}]


# ---- inline image (<generate-image>) ----


class _FakeImageGenerator:
    """Records generate calls and returns configurable MediaGenerationResult for streamer tests."""

    def __init__(
        self,
        image: bytes | None = b"\x89PNG-fake",
        telemetry: MediaRenderTelemetry | None = None,
        outcome: MediaOutcome | None = None,
    ) -> None:
        """Stores the PNG bytes (None to simulate a failed render), outcome, and telemetry."""
        self.image = image
        self.telemetry = telemetry or MediaRenderTelemetry()
        self.outcome: MediaOutcome = outcome or ("ok" if image is not None else "error")
        self.calls: list[dict[str, str]] = []
        self.image_bytes_lists: list[list[bytes] | None] = []

    async def generate_result(
        self, user_prompt: str, end_user_id: str, image_bytes_list: list[bytes] | None = None
    ) -> MediaGenerationResult:
        """Records the description request (and any edit source bytes) and returns the result."""
        self.calls.append({"user_prompt": user_prompt, "end_user_id": end_user_id})
        self.image_bytes_lists.append(image_bytes_list)
        if self.image is None:
            return MediaGenerationResult(media=None, outcome=self.outcome)
        return MediaGenerationResult(
            media=RenderedMedia(data=self.image, telemetry=self.telemetry), outcome="ok"
        )


def _image_marker_events() -> list[SimpleNamespace]:
    """A single-turn stream whose reply wraps an <generate-image> description."""
    return [
        _text_event(delta="這是你要的圖 "),
        _text_event(delta="<generate-image>a cute black cat</generate-image>"),
        _completed_event(input_tokens=3, output_tokens=4),
    ]


async def test_image_marker_generates_and_attaches() -> None:
    """An <generate-image> block is pulled from the reply, rendered, and the PNG attached to the reply."""
    message = FakeMessage()
    generator = _FakeImageGenerator()

    result = await _stream(
        streamer=_streamer(message=message, image_generator=cast("ImageGenerator", generator)),
        responses=_stream_events_from(events=_image_marker_events()),
    )

    # The block (tags AND description) never shows in chat.
    assert "<generate-image>" not in result
    assert "a cute black cat" not in result
    assert "這是你要的圖" in result
    # The rough description is handed to the generator and the PNG attached afterward.
    assert generator.calls == [
        {"user_prompt": "a cute black cat", "end_user_id": message.author.name}
    ]
    assert message.replies[0].file is not None
    assert message.replies[0].file.filename == INLINE_IMAGE_FILENAME
    # The source message is marked with the image app emoji while the image is rendered.
    assert message.added_reactions == [IMAGE_EMOJI]
    # No input_builder wired -> no source bytes -> a plain generation (not an edit).
    assert generator.image_bytes_lists == [None]


async def test_image_marker_edits_uploaded_image_with_source_bytes() -> None:
    """An uploaded image rides into the inline <generate-image> render as edit source, without refinement."""
    message = FakeMessage()
    generator = _FakeImageGenerator()

    async def _load(
        message: object, replied_to: object, guild_id: int | None = None
    ) -> list[LoadedMedia]:
        """Stands in for the input builder loading the message's uploaded image."""
        del message, replied_to, guild_id
        return [LoadedMedia(data=b"uploaded-bytes", mime_type="image/png")]

    builder = SimpleNamespace(get_turn_image_sources=_load)

    await _stream(
        streamer=_streamer(
            message=message,
            image_generator=cast("ImageGenerator", generator),
            input_builder=cast("MessageInputBuilder", builder),
        ),
        responses=_stream_events_from(events=_image_marker_events()),
    )

    # The uploaded bytes (mime stripped for the edit path) ride through to generate, so the inline
    # <generate-image> edits them.
    assert generator.image_bytes_lists == [[b"uploaded-bytes"]]
    # The marker description itself is passed through verbatim (the marker path never refines).
    assert generator.calls == [
        {"user_prompt": "a cute black cat", "end_user_id": message.author.name}
    ]


async def test_image_disabled_still_strips_marker() -> None:
    """With no generator (inline image off) the block is still pulled and no file attaches."""
    message = FakeMessage()

    result = await _stream(
        streamer=_streamer(message=message),
        responses=_stream_events_from(events=_image_marker_events()),
    )

    assert "<generate-image>" not in result
    assert "a cute black cat" not in result
    assert message.replies[0].file is None
    assert message.added_reactions == []


async def test_image_generation_failure_writes_plain_subtext_without_warning_reaction() -> None:
    """A failed render writes plain -# image failure subtext on the reply and adds no ⚠️ reaction."""
    message = FakeMessage()
    generator = _FakeImageGenerator(image=None)

    result = await _stream(
        streamer=_streamer(message=message, image_generator=cast("ImageGenerator", generator)),
        responses=_stream_events_from(events=_image_marker_events()),
    )

    reply_content = message.replies[0].content or ""
    assert "a cute black cat" not in result
    assert message.replies[0].file is None
    assert message.added_reactions == [IMAGE_EMOJI]
    assert f"-# {IMAGE_FAILURE_NOTICE}" in reply_content
    assert "⚠️" not in reply_content
    assert IMAGE_FAILURE_NOTICE not in result


async def test_partial_image_success_attaches_image_and_writes_failure_subtext() -> None:
    """When one inline image succeeds and another fails, the attachment stays and -# notice lands."""
    message = FakeMessage()
    outcomes: list[MediaGenerationResult] = [
        MediaGenerationResult(
            media=RenderedMedia(
                data=b"\x89PNG-ok", telemetry=MediaRenderTelemetry(input_tokens=50, cost_usd=0.04)
            ),
            outcome="ok",
        ),
        MediaGenerationResult(media=None, outcome="error"),
    ]

    class _PartialImageGenerator:
        async def generate_result(
            self, user_prompt: str, end_user_id: str, image_bytes_list: list[bytes] | None = None
        ) -> MediaGenerationResult:
            del user_prompt, end_user_id, image_bytes_list
            return outcomes.pop(0)

    result = await _stream(
        streamer=_streamer(
            message=message, image_generator=cast("ImageGenerator", _PartialImageGenerator())
        ),
        responses=_stream_events_from(
            events=[
                _text_event(delta="兩張圖 "),
                _text_event(
                    delta=(
                        "<generate-image>first cat</generate-image>"
                        "<generate-image>second dog</generate-image>"
                    )
                ),
                _completed_event(input_tokens=3, output_tokens=4),
            ]
        ),
    )

    reply = message.replies[0]
    reply_content = reply.content or ""
    assert reply.files is not None
    assert len(reply.files) == 1
    assert reply.files[0].filename == "generated_1.png"
    assert reply_content.count(f"-# {IMAGE_FAILURE_NOTICE}") == 1
    assert reply_content.index(f"-# {IMAGE_FAILURE_NOTICE}") < reply_content.index("\n\n-# ")
    assert message.added_reactions == [IMAGE_EMOJI]
    assert IMAGE_FAILURE_NOTICE not in result


async def test_multiple_failed_images_deduplicate_to_one_notice_line() -> None:
    """Several failed <generate-image> blocks collapse into one -# 圖片生成失敗 line."""
    message = FakeMessage()
    generator = _FakeImageGenerator(image=None)

    await _stream(
        streamer=_streamer(message=message, image_generator=cast("ImageGenerator", generator)),
        responses=_stream_events_from(
            events=[
                _text_event(delta="兩張都失敗 "),
                _text_event(
                    delta=(
                        "<generate-image>cat</generate-image><generate-image>dog</generate-image>"
                    )
                ),
                _completed_event(input_tokens=3, output_tokens=4),
            ]
        ),
    )

    reply_content = message.replies[0].content or ""
    assert reply_content.count(f"-# {IMAGE_FAILURE_NOTICE}") == 1
    assert message.added_reactions == [IMAGE_EMOJI]


async def test_image_safety_refusal_writes_safety_subtext_instead_of_generic_failure() -> None:
    """A safety-blocked inline image writes `IMAGE_SAFETY_NOTICE` instead of generic failure."""
    message = FakeMessage()
    generator = _FakeImageGenerator(image=None, outcome="safety")

    result = await _stream(
        streamer=_streamer(message=message, image_generator=cast("ImageGenerator", generator)),
        responses=_stream_events_from(events=_image_marker_events()),
    )

    reply_content = message.replies[0].content or ""
    assert message.replies[0].file is None
    assert message.added_reactions == [IMAGE_EMOJI]
    assert f"-# {IMAGE_SAFETY_NOTICE}" in reply_content
    assert IMAGE_FAILURE_NOTICE not in reply_content
    assert IMAGE_SAFETY_NOTICE not in result


async def test_mixed_image_safety_and_generic_failures_record_both_notices() -> None:
    """When one inline image hits safety refusal and another fails generically, both notices land."""
    message = FakeMessage()
    outcomes = [
        MediaGenerationResult(media=None, outcome="safety"),
        MediaGenerationResult(media=None, outcome="error"),
    ]

    class _MixedImageGenerator:
        async def generate_result(
            self, user_prompt: str, end_user_id: str, image_bytes_list: list[bytes] | None = None
        ) -> MediaGenerationResult:
            del user_prompt, end_user_id, image_bytes_list
            return outcomes.pop(0)

    await _stream(
        streamer=_streamer(
            message=message, image_generator=cast("ImageGenerator", _MixedImageGenerator())
        ),
        responses=_stream_events_from(
            events=[
                _text_event(delta="兩張圖 "),
                _text_event(
                    delta=(
                        "<generate-image>first</generate-image>"
                        "<generate-image>second</generate-image>"
                    )
                ),
                _completed_event(input_tokens=3, output_tokens=4),
            ]
        ),
    )

    reply_content = message.replies[0].content or ""
    assert f"-# {IMAGE_SAFETY_NOTICE}" in reply_content
    assert f"-# {IMAGE_FAILURE_NOTICE}" in reply_content


async def test_multiple_image_markers_attach_distinct_files() -> None:
    """Several <generate-image> blocks each render and attach under distinct filenames in one edit."""
    message = FakeMessage()
    generator = _FakeImageGenerator()

    result = await _stream(
        streamer=_streamer(message=message, image_generator=cast("ImageGenerator", generator)),
        responses=_stream_events_from(
            events=[
                _text_event(delta="兩張圖 "),
                _text_event(
                    delta="<generate-image>a red cat</generate-image><generate-image>a blue dog</generate-image>"
                ),
                _completed_event(input_tokens=3, output_tokens=4),
            ]
        ),
    )

    assert "<generate-image>" not in result
    # Each description renders independently, in order.
    assert [call["user_prompt"] for call in generator.calls] == ["a red cat", "a blue dog"]
    files = message.replies[0].files
    assert files is not None
    names = [item.filename for item in files]
    assert len(names) == len(set(names)) == 2


async def test_image_markers_capped_at_limit() -> None:
    """More <generate-image> blocks than the per-reply cap render only up to MAX_INLINE_IMAGES."""
    message = FakeMessage()
    generator = _FakeImageGenerator()
    blocks = "".join(
        f"<generate-image>image {index}</generate-image>" for index in range(MAX_INLINE_IMAGES + 3)
    )

    await _stream(
        streamer=_streamer(message=message, image_generator=cast("ImageGenerator", generator)),
        responses=_stream_events_from(
            events=[
                _text_event(delta=f"好多圖 {blocks}"),
                _completed_event(input_tokens=3, output_tokens=4),
            ]
        ),
    )

    # Only the first MAX_INLINE_IMAGES render and attach; the extra blocks are dropped.
    assert len(generator.calls) == MAX_INLINE_IMAGES
    files = message.replies[0].files
    assert files is not None
    assert len(files) == MAX_INLINE_IMAGES


# ---- inline music (<generate-music>) ----


class _FakeMusicGenerator:
    """Records generate calls and returns a configurable MusicClip (or None) for streamer tests."""

    def __init__(
        self,
        audio: bytes | None = b"ID3-fake-mp3",
        mime_type: str = "audio/mp3",
        telemetry: MediaRenderTelemetry | None = None,
    ) -> None:
        """Stores the clip (None audio simulates a failed render) returned by generate."""
        self.clip = (
            MusicClip(
                audio=audio, mime_type=mime_type, telemetry=telemetry or MediaRenderTelemetry()
            )
            if audio is not None
            else None
        )
        self.calls: list[str] = []

    async def generate(self, user_prompt: str) -> MusicClip | None:
        """Records the music description request and returns the preset clip."""
        self.calls.append(user_prompt)
        return self.clip


def _music_marker_events() -> list[SimpleNamespace]:
    """A single-turn stream whose reply wraps a <generate-music> description."""
    return [
        _text_event(delta="這首給你 "),
        _text_event(delta="<generate-music>upbeat anime J-pop, female vocals</generate-music>"),
        _completed_event(input_tokens=3, output_tokens=4),
    ]


async def test_music_marker_generates_and_attaches() -> None:
    """A <generate-music> block is pulled from the reply, generated, and the clip attached to the reply."""
    message = FakeMessage()
    generator = _FakeMusicGenerator()

    result = await _stream(
        streamer=_streamer(message=message, music_generator=cast("MusicGenerator", generator)),
        responses=_stream_events_from(events=_music_marker_events()),
    )

    # The block (tags AND description) never shows in chat.
    assert "<generate-music>" not in result
    assert "anime" not in result
    assert "這首給你" in result
    # The description is handed to the generator and the clip attached afterward.
    assert generator.calls == ["upbeat anime J-pop, female vocals"]
    assert message.replies[0].file is not None
    assert message.replies[0].file.filename == music_filename(mime_type="audio/mp3")
    # The source message is marked with the music emoji while the clip renders.
    assert message.added_reactions == [MUSIC_EMOJI]


async def test_music_disabled_still_strips_marker() -> None:
    """With no generator (music off) the block is still pulled and no file attaches."""
    message = FakeMessage()

    result = await _stream(
        streamer=_streamer(message=message),
        responses=_stream_events_from(events=_music_marker_events()),
    )

    assert "<generate-music>" not in result
    assert "anime" not in result
    assert message.replies[0].file is None
    assert message.added_reactions == []


async def test_music_generation_failure_writes_plain_subtext() -> None:
    """A failed music render writes plain -# music failure subtext on the reply with no ⚠️ reaction."""
    message = FakeMessage()
    generator = _FakeMusicGenerator(audio=None)

    result = await _stream(
        streamer=_streamer(message=message, music_generator=cast("MusicGenerator", generator)),
        responses=_stream_events_from(events=_music_marker_events()),
    )

    reply_content = message.replies[0].content or ""
    assert "anime" not in result
    assert message.replies[0].file is None
    assert message.added_reactions == [MUSIC_EMOJI]
    assert f"-# {MUSIC_FAILURE_NOTICE}" in reply_content
    assert "⚠️" not in reply_content
    assert MUSIC_FAILURE_NOTICE not in result


# ---- inline video (<generate-video>) ----


class _FakeVideoGenerator:
    """Records generate calls and returns configurable MediaGenerationResult for streamer tests."""

    def __init__(
        self,
        video: bytes | None = b"\x00\x00\x00\x18ftypmp4",
        telemetry: MediaRenderTelemetry | None = None,
        outcome: MediaOutcome | None = None,
    ) -> None:
        """Stores the MP4 bytes (None simulates a failed render), outcome, and telemetry."""
        self.video = video
        self.telemetry = telemetry or MediaRenderTelemetry()
        self.outcome: MediaOutcome = outcome or ("ok" if video is not None else "error")
        self.calls: list[str] = []
        self.reference_sources: list[list[tuple[bytes, str]] | None] = []

    async def generate_result(
        self, user_prompt: str, reference_image_sources: list[tuple[bytes, str]] | None = None
    ) -> MediaGenerationResult:
        """Records the description request (and any reference source images) and returns the result."""
        self.calls.append(user_prompt)
        self.reference_sources.append(reference_image_sources)
        if self.video is None:
            return MediaGenerationResult(media=None, outcome=self.outcome)
        return MediaGenerationResult(
            media=RenderedMedia(data=self.video, telemetry=self.telemetry), outcome="ok"
        )


def _video_marker_events() -> list[SimpleNamespace]:
    """A single-turn stream whose reply wraps a <generate-video> description."""
    return [
        _text_event(delta="幫你動起來 "),
        _text_event(delta="<generate-video>a wave crashing on rocks at sunset</generate-video>"),
        _completed_event(input_tokens=3, output_tokens=4),
    ]


async def test_video_marker_generates_and_attaches() -> None:
    """A <generate-video> block is pulled from the reply, generated, and the clip attached to the reply."""
    message = FakeMessage()
    generator = _FakeVideoGenerator()

    result = await _stream(
        streamer=_streamer(message=message, video_generator=cast("VideoGenerator", generator)),
        responses=_stream_events_from(events=_video_marker_events()),
    )

    # The block (tags AND description) never shows in chat.
    assert "<generate-video>" not in result
    assert "wave" not in result
    assert "幫你動起來" in result
    # The description is handed to the generator and the clip attached afterward.
    assert generator.calls == ["a wave crashing on rocks at sunset"]
    assert message.replies[0].file is not None
    assert message.replies[0].file.filename == INLINE_VIDEO_FILENAME
    # The source message is marked with the video emoji while the clip renders.
    assert message.added_reactions == [VIDEO_EMOJI]
    # No input_builder wired -> no source images -> plain text-to-video (not a reference render).
    assert generator.reference_sources == [None]


async def test_video_marker_uses_uploaded_image_as_reference() -> None:
    """An uploaded image rides into the inline <generate-video> render as a subject reference."""
    message = FakeMessage()
    generator = _FakeVideoGenerator()

    async def _load(
        message: object, replied_to: object, guild_id: int | None = None
    ) -> list[LoadedMedia]:
        """Stands in for the input builder loading the message's uploaded image."""
        del message, replied_to, guild_id
        return [LoadedMedia(data=b"uploaded-bytes", mime_type="image/png")]

    builder = SimpleNamespace(get_turn_image_sources=_load)

    await _stream(
        streamer=_streamer(
            message=message,
            video_generator=cast("VideoGenerator", generator),
            input_builder=cast("MessageInputBuilder", builder),
        ),
        responses=_stream_events_from(events=_video_marker_events()),
    )

    # The uploaded (bytes, mime) pair rides through to generate, so the inline <generate-video>
    # animates it and omni infers the task.
    assert generator.reference_sources == [
        [LoadedMedia(data=b"uploaded-bytes", mime_type="image/png")]
    ]
    assert generator.calls == ["a wave crashing on rocks at sunset"]


async def test_video_disabled_still_strips_marker() -> None:
    """With no generator (video off) the block is still pulled and no file attaches."""
    message = FakeMessage()

    result = await _stream(
        streamer=_streamer(message=message),
        responses=_stream_events_from(events=_video_marker_events()),
    )

    assert "<generate-video>" not in result
    assert "wave" not in result
    assert message.replies[0].file is None
    # The disabled path returns before the video emoji, so no spurious reaction is added.
    assert message.added_reactions == []


async def test_video_generation_failure_writes_plain_subtext() -> None:
    """A failed video render writes plain -# video failure subtext on the reply with no ⚠️ reaction."""
    message = FakeMessage()
    generator = _FakeVideoGenerator(video=None)

    result = await _stream(
        streamer=_streamer(message=message, video_generator=cast("VideoGenerator", generator)),
        responses=_stream_events_from(events=_video_marker_events()),
    )

    reply_content = message.replies[0].content or ""
    assert "wave" not in result
    assert message.replies[0].file is None
    assert message.added_reactions == [VIDEO_EMOJI]
    assert f"-# {VIDEO_FAILURE_NOTICE}" in reply_content
    assert "⚠️" not in reply_content
    assert VIDEO_FAILURE_NOTICE not in result


async def test_video_safety_refusal_writes_safety_subtext_instead_of_generic_failure() -> None:
    """A safety-blocked inline video writes `VIDEO_SAFETY_NOTICE` instead of generic failure."""
    message = FakeMessage()
    generator = _FakeVideoGenerator(video=None, outcome="safety")

    result = await _stream(
        streamer=_streamer(message=message, video_generator=cast("VideoGenerator", generator)),
        responses=_stream_events_from(events=_video_marker_events()),
    )

    reply_content = message.replies[0].content or ""
    assert message.replies[0].file is None
    assert message.added_reactions == [VIDEO_EMOJI]
    assert f"-# {VIDEO_SAFETY_NOTICE}" in reply_content
    assert VIDEO_FAILURE_NOTICE not in reply_content
    assert VIDEO_SAFETY_NOTICE not in result


async def test_voice_music_video_image_attach_in_one_edit() -> None:
    """A reply with all four markers rides one edit carrying the WAV, music, video, and PNG."""
    message = FakeMessage()
    voice_generator = _FakeVoiceGenerator()
    music_generator = _FakeMusicGenerator()
    video_generator = _FakeVideoGenerator()
    image_generator = _FakeImageGenerator()

    result = await _stream(
        streamer=_streamer(
            message=message,
            voice_generator=cast("VoiceGenerator", voice_generator),
            music_generator=cast("MusicGenerator", music_generator),
            video_generator=cast("VideoGenerator", video_generator),
            image_generator=cast("ImageGenerator", image_generator),
        ),
        responses=_stream_events_from(
            events=[
                _text_event(delta="來囉 <generate-voice>聽好</generate-voice> "),
                _text_event(
                    delta="<generate-music>a calm lo-fi beat</generate-music><generate-video>a wave</generate-video><generate-image>a red balloon</generate-image>"
                ),
                _completed_event(input_tokens=3, output_tokens=4),
            ]
        ),
    )

    assert "聽好" in result
    assert "<generate-music>" not in result
    assert "lo-fi" not in result
    assert "<generate-video>" not in result
    assert "a wave" not in result
    assert "<generate-image>" not in result
    assert "a red balloon" not in result
    files = message.replies[0].files
    assert files is not None
    assert {item.filename for item in files} == {
        VOICE_REPLY_FILENAME,
        music_filename(mime_type="audio/mp3"),
        INLINE_VIDEO_FILENAME,
        INLINE_IMAGE_FILENAME,
    }


async def test_voice_oversized_clip_not_attached() -> None:
    """A clip past the guild's upload limit is dropped and writes -# oversize notice on the reply."""
    message = FakeMessage()
    message.guild = FakeGuild(filesize_limit=8)
    synthesizer = _FakeVoiceGenerator(audio=b"x" * 16)

    result = await _stream(
        streamer=_streamer(message=message, voice_generator=cast("VoiceGenerator", synthesizer)),
        responses=_stream_events_from(events=_voice_marker_events()),
    )

    _assert_no_voice_tags(result)
    reply_content = message.replies[0].content or ""
    assert message.replies[0].file is None
    assert message.added_reactions == [VOICE_EMOJI]
    assert f"-# {MEDIA_OVERSIZE_FAILURE_NOTICE}" in reply_content
    assert "⚠️" not in reply_content
    assert MEDIA_OVERSIZE_FAILURE_NOTICE not in result


async def test_attach_generated_media_cancels_and_drains_source_images_task_on_cancellation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Cancelled inline media cancels and drains `source_images_task` so no background fetch leaks."""
    message = FakeMessage()
    reply = FakeReply()
    streamer = _streamer(
        message=message,
        reply=as_message(fake=reply),
        image_generator=cast("ImageGenerator", _FakeImageGenerator()),
        markers=InlineMarkers(
            cleaned_text="hi", image_prompts=[InlineMediaPrompt(prompt="cat")], image_requests=1
        ),
    )
    source_started = asyncio.Event()
    source_drained = asyncio.Event()

    async def slow_sources(self: InlineMediaAttacher) -> list[object]:
        del self
        source_started.set()
        try:
            await asyncio.sleep(60)
        finally:
            source_drained.set()
        return []

    async def slow_image_builder(
        self: InlineMediaAttacher, source_images_task: object
    ) -> list[MediaItem]:
        del self, source_images_task
        await asyncio.sleep(60)
        return []

    monkeypatch.setattr(InlineMediaAttacher, "_load_marker_source_images", slow_sources)
    monkeypatch.setattr(InlineMediaAttacher, "_build_image_candidates", slow_image_builder)

    task = asyncio.create_task(coro=streamer._attach_generated_media())
    await asyncio.wait_for(source_started.wait(), timeout=5)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task

    assert source_drained.is_set()


async def test_attach_generated_media_catches_unexpected_builder_exception(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An unexpected builder exception logs + reports its failure notice instead of escaping."""
    message = FakeMessage()
    reply = FakeReply()
    streamer = _streamer(message=message, reply=as_message(fake=reply))
    warns = capture_logs(monkeypatch=monkeypatch, level="warn")

    async def explode_voice(self: InlineMediaAttacher) -> MediaItem:
        del self
        raise RuntimeError("unexpected tts crash")

    async def ok_music(self: InlineMediaAttacher) -> MediaItem:
        del self
        return MediaItem(source=b"mp3", filename="song.mp3")

    monkeypatch.setattr(InlineMediaAttacher, "_build_voice_candidate", explode_voice)
    monkeypatch.setattr(InlineMediaAttacher, "_build_music_candidate", ok_music)

    notices = await streamer._attach_generated_media()

    assert reply.files is not None
    assert [file.filename for file in reply.files] == ["song.mp3"]
    assert notices == [VOICE_FAILURE_NOTICE]
    assert message.added_reactions == []
    assert any(
        fields.get("media") == "voice" and fields.get("error_type") == "RuntimeError"
        for _, fields in warns
    )


@pytest.mark.parametrize(
    ("failure", "expected_trace"),
    [
        (make_forbidden(message="Missing Access", code=50001), False),
        (make_not_found(message="Unknown Webhook", code=10015), True),
    ],
    ids=["forbidden_no_trace", "not_found_keeps_trace"],
)
async def test_apply_media_edit_drops_forbidden_trace_and_keeps_not_found_trace(
    monkeypatch: pytest.MonkeyPatch, failure: Exception, expected_trace: bool
) -> None:
    """Media edits omit 403 tracebacks while preserving 404 traces at `warn`."""
    message = FakeMessage()
    reply = FakeReply()
    reply.edit_error = failure
    attacher = InlineMediaAttacher(
        message=as_message(fake=message),
        surface=TurnSurface.for_message(message=as_message(fake=message)),
        markers=InlineMarkers(cleaned_text="hi"),
        media_delivery=hosting_off_planner(),
    )
    warns = capture_logs(monkeypatch=monkeypatch, level="warn")

    result = await attacher.apply_media_edit(
        reply=as_message(fake=reply),
        files=[MediaItem(source=b"png", filename="generated.png").to_file()],
        hosted_urls=[],
        render_with_hosted=lambda block: block,
    )

    assert result.landed is False
    assert len(warns) == 1
    _, fields = warns[0]
    assert fields["error_type"] == type(failure).__name__
    assert "code" in fields
    assert ("_exc_info" in fields) is expected_trace


@pytest.mark.parametrize(
    ("failure", "expected_trace"),
    [
        (make_forbidden(message="Missing Access", code=50001), False),
        (make_not_found(message="Unknown Webhook", code=10015), True),
    ],
    ids=["forbidden_no_trace", "not_found_keeps_trace"],
)
async def test_send_hosted_follow_up_drops_forbidden_trace_and_keeps_not_found_trace(
    monkeypatch: pytest.MonkeyPatch, failure: Exception, expected_trace: bool
) -> None:
    """Hosted-link follow-up omits 403 tracebacks while preserving 404 traces at `warn`."""
    message = FakeMessage()
    reply = FakeReply()
    surface = TurnSurface.for_message(message=as_message(fake=message))

    async def failing_follow_up(self: TurnSurface, **_kwargs: object) -> object:
        del self
        raise failure

    monkeypatch.setattr(TurnSurface, "follow_up", failing_follow_up)
    attacher = InlineMediaAttacher(
        message=as_message(fake=message),
        surface=surface,
        markers=InlineMarkers(cleaned_text="hi"),
        media_delivery=hosting_off_planner(),
    )
    warns = capture_logs(monkeypatch=monkeypatch, level="warn")

    sent = await attacher._send_hosted_follow_up(
        reply=as_message(fake=reply),
        follow_up="-# 媒體過大，改用連結\nhttps://media.test/a.mp4",
        hosted_count=1,
        file_count=0,
    )

    assert sent is None
    assert len(warns) == 1
    _, fields = warns[0]
    assert fields["error_type"] == type(failure).__name__
    assert "code" in fields
    assert ("_exc_info" in fields) is expected_trace


async def test_scheduled_surface_writes_plain_media_failure_subtext() -> None:
    """Scheduled turns also write plain -# failure subtext onto the sent reply with no reactions."""
    message = FakeMessage()
    trigger = ScheduledTurnTrigger(
        task_id=7,
        owner_id=message.author.id,
        schedule_summary="daily at 09:00",
        scheduled_for=datetime(2026, 12, 14, 9, 0, tzinfo=UTC),
    )
    surface = TurnSurface.for_scheduled(
        message=as_message(fake=message), trigger=trigger, guild_id=None, is_direct_message=True
    )
    streamer = ResponseStreamer(
        message=as_message(fake=message),
        surface=surface,
        media_delivery=hosting_off_planner(),
        image_generator=cast("ImageGenerator", _FakeImageGenerator(image=None)),
    )

    result = await _stream(
        streamer=streamer, responses=_stream_events_from(events=_image_marker_events())
    )

    assert len(message.channel.sent) == 1
    sent_content = message.channel.sent[0].content or ""
    assert f"-# {IMAGE_FAILURE_NOTICE}" in sent_content
    assert "⚠️" not in sent_content
    assert message.added_reactions == []
    assert IMAGE_FAILURE_NOTICE not in result


async def test_attach_failure_writes_media_attach_failure_subtext(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """When uploading files to the reply fails, a text-only edit writes -# 媒體附加失敗."""
    message = FakeMessage()
    reply = FakeReply()
    original_edit = reply.edit

    async def reject_files_only(**kwargs: Any) -> None:  # noqa: ANN401 -- FakeReply.edit kwargs
        if kwargs.get("files"):
            raise RuntimeError("upload rejected")
        await original_edit(**kwargs)

    monkeypatch.setattr(reply, "edit", reject_files_only)
    generator = _FakeImageGenerator()

    result = await _stream(
        streamer=_streamer(
            message=message,
            reply=as_message(fake=reply),
            image_generator=cast("ImageGenerator", generator),
        ),
        responses=_stream_events_from(events=_image_marker_events()),
    )

    reply_content = reply.content or ""
    assert reply.files is None
    assert f"-# {MEDIA_ATTACH_FAILURE_NOTICE}" in reply_content
    assert MEDIA_ATTACH_FAILURE_NOTICE not in result
    assert message.added_reactions == [IMAGE_EMOJI]


async def test_failure_subtext_survives_memory_and_schedule_notes_and_footer_stripping() -> None:
    """Failure subtext stays above schedule/memory notes and survives USAGE_FOOTER_RE stripping."""
    message = FakeMessage()
    streamer = _streamer(
        message=message, image_generator=cast("ImageGenerator", _FakeImageGenerator(image=None))
    )

    result = await _stream(
        streamer=streamer, responses=_stream_events_from(events=_image_marker_events())
    )
    await streamer.set_schedule_note(line="-# ⏰ 已建立排程 #1")
    await streamer.set_memory_note(line="-# ✏️ 記下了 喜歡黑貓")

    content = message.replies[0].content or ""
    assert content.index(f"-# {IMAGE_FAILURE_NOTICE}") < content.index("-# ⏰ 已建立排程 #1")
    assert content.index("-# ⏰ 已建立排程 #1") < content.index("-# ✏️ 記下了 喜歡黑貓")
    assert content.index("-# ✏️ 記下了 喜歡黑貓") < content.index("\n\n-# ")
    assert USAGE_FOOTER_RE.sub("", content) == f"這是你要的圖\n-# {IMAGE_FAILURE_NOTICE}"
    assert IMAGE_FAILURE_NOTICE not in result


async def test_cooldown_note_sits_between_schedule_and_memory_notes_and_is_stripped() -> None:
    """The 🧊 cooldown line lands below the schedule note, above the memory note, never in the result."""
    message = FakeMessage()
    streamer = _streamer(
        message=message, image_generator=cast("ImageGenerator", _FakeImageGenerator(image=None))
    )

    await _stream(streamer=streamer, responses=_stream_events_from(events=_image_marker_events()))
    await streamer.set_memory_note(line="-# ✏️ 記下了 喜歡黑貓")
    await streamer.set_cooldown_note(line="-# 🧊 已套用 AI 冷靜 10 分")
    await streamer.set_schedule_note(line="-# ⏰ 已建立排程 #1")

    content = message.replies[0].content or ""
    assert content.index("-# ⏰ 已建立排程 #1") < content.index("-# 🧊 已套用 AI 冷靜 10 分")
    assert content.index("-# 🧊 已套用 AI 冷靜 10 分") < content.index("-# ✏️ 記下了 喜歡黑貓")
    assert "🧊" not in streamer.final_answer_text()


async def test_inline_media_accumulates_telemetry_across_multi_image_video_music_and_voice() -> (
    None
):
    """Inline media telemetry sums tokens and USD cost across multi-image, video, music, and voice."""
    message = FakeMessage()
    image_gen = _FakeImageGenerator(
        telemetry=MediaRenderTelemetry(
            input_tokens=100, output_tokens=1000, cached_tokens=10, cost_usd=0.04
        )
    )
    video_gen = _FakeVideoGenerator(
        telemetry=MediaRenderTelemetry(
            input_tokens=300, output_tokens=5000, cached_tokens=50, cost_usd=0.25
        )
    )
    music_gen = _FakeMusicGenerator(
        telemetry=MediaRenderTelemetry(
            input_tokens=None, output_tokens=None, cached_tokens=None, cost_usd=0.08
        )
    )
    voice_gen = _FakeVoiceGenerator(
        telemetry=MediaRenderTelemetry(
            input_tokens=40, output_tokens=600, cached_tokens=0, cost_usd=0.0054
        )
    )
    streamer = _streamer(
        message=message,
        image_generator=cast("ImageGenerator", image_gen),
        video_generator=cast("VideoGenerator", video_gen),
        music_generator=cast("MusicGenerator", music_gen),
        voice_generator=cast("VoiceGenerator", voice_gen),
    )

    events = [
        _text_event(delta="<generate-voice>嗨</generate-voice>"),
        _text_event(delta="<generate-image>first cat</generate-image>"),
        _text_event(delta="<generate-image>second dog</generate-image>"),
        _text_event(delta="<generate-music>lofi beat</generate-music>"),
        _text_event(delta="<generate-video>sunset waves</generate-video>"),
        _completed_event(input_tokens=10, output_tokens=20),
    ]
    await _stream(streamer=streamer, responses=_stream_events_from(events=events))

    assert streamer.inline_media_telemetry.input_tokens == 100 + 100 + 300 + 40
    assert streamer.inline_media_telemetry.output_tokens == 1000 + 1000 + 5000 + 600
    assert streamer.inline_media_telemetry.cached_tokens == 10 + 10 + 50 + 0
    assert streamer.inline_media_telemetry.cost_usd == pytest.approx(
        0.04 + 0.04 + 0.25 + 0.08 + 0.0054
    )


async def test_inline_media_retains_incurred_cost_when_attach_fails(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Incurred generation cost stays recorded on the streamer even when Discord file attach fails."""
    message = FakeMessage()
    reply = FakeReply()
    original_edit = reply.edit

    async def reject_files_only(**kwargs: Any) -> None:  # noqa: ANN401 -- FakeReply.edit kwargs
        if kwargs.get("files"):
            raise RuntimeError("discord attach 500")
        await original_edit(**kwargs)

    monkeypatch.setattr(reply, "edit", reject_files_only)
    generator = _FakeImageGenerator(
        telemetry=MediaRenderTelemetry(input_tokens=100, output_tokens=1000, cost_usd=0.04)
    )
    streamer = _streamer(
        message=message,
        reply=as_message(fake=reply),
        image_generator=cast("ImageGenerator", generator),
    )

    await _stream(streamer=streamer, responses=_stream_events_from(events=_image_marker_events()))

    assert streamer.inline_media_telemetry.cost_usd == pytest.approx(0.04)
    assert streamer.inline_media_telemetry.input_tokens == 100


def _configure_persona_sheet(
    config_path: Path, asset_path: Path | None = None, payload: bytes = b""
) -> None:
    """Writes an optional persona asset and `[global.persona]` TOML entry synchronously."""
    if asset_path is not None:
        asset_path.write_bytes(data=payload)
    value = str(asset_path) if asset_path is not None else ""
    config_path.write_text(
        data=f'[global.persona]\nreference_image = "{value}"\n', encoding="utf-8"
    )


async def test_inline_image_self_reference_appends_persona_sheet_only_where_requested(
    bot_config_isolated: Path, tmp_path: Path
) -> None:
    """`<generate-image self="true">` appends the persona sheet as the final reference image."""
    persona_bytes = b"\xff\xd8\xff\xe0" + b"pocat-turnaround"
    _configure_persona_sheet(
        config_path=bot_config_isolated, asset_path=tmp_path / "pocat.jpg", payload=persona_bytes
    )

    message = FakeMessage()
    generator = _FakeImageGenerator()

    async def _load(
        message: object, replied_to: object, guild_id: int | None = None
    ) -> list[LoadedMedia]:
        del message, replied_to, guild_id
        return [LoadedMedia(data=b"user-photo", mime_type="image/png")]

    builder = SimpleNamespace(get_turn_image_sources=_load)

    await _stream(
        streamer=_streamer(
            message=message,
            image_generator=cast("ImageGenerator", generator),
            input_builder=cast("MessageInputBuilder", builder),
        ),
        responses=_stream_events_from(
            events=[
                _text_event(delta="給你兩張 "),
                _text_event(
                    delta='<generate-image self="true">pocat holding coffee</generate-image>'
                ),
                _text_event(delta="<generate-image>just an apple</generate-image>"),
                _completed_event(input_tokens=3, output_tokens=4),
            ]
        ),
    )

    assert [call["user_prompt"] for call in generator.calls] == [
        "pocat holding coffee",
        "just an apple",
    ]
    assert generator.image_bytes_lists == [[b"user-photo", persona_bytes], [b"user-photo"]]

    # Without configured persona reference image, `self="true"` degrades cleanly to prompt-only.
    _configure_persona_sheet(config_path=bot_config_isolated)
    degraded_gen = _FakeImageGenerator()
    await _stream(
        streamer=_streamer(
            message=FakeMessage(), image_generator=cast("ImageGenerator", degraded_gen)
        ),
        responses=_stream_events_from(
            events=[
                _text_event(delta='<generate-image self="true">pocat smiling</generate-image>'),
                _completed_event(input_tokens=3, output_tokens=4),
            ]
        ),
    )
    assert degraded_gen.image_bytes_lists == [None]


async def test_inline_video_self_reference_reserves_final_slot_within_video_cap(
    bot_config_isolated: Path, tmp_path: Path
) -> None:
    """`<generate-video self="true">` keeps the character sheet in the final slot even at the cap."""
    persona_bytes = b"\xff\xd8\xff\xe0" + b"pocat-turnaround"
    _configure_persona_sheet(
        config_path=bot_config_isolated, asset_path=tmp_path / "pocat.jpg", payload=persona_bytes
    )

    recorded_sources: list[list[LoadedMedia] | None] = []

    class _RecordingVideoGenerator:
        async def generate_result(
            self, user_prompt: str, reference_image_sources: list[LoadedMedia] | None = None
        ) -> MediaGenerationResult:
            del user_prompt
            recorded_sources.append(reference_image_sources)
            return MediaGenerationResult(media=RenderedMedia(data=b"mp4-fake"), outcome="ok")

    async def _load_capped(
        message: object, replied_to: object, guild_id: int | None = None
    ) -> list[LoadedMedia]:
        del message, replied_to, guild_id
        return [
            LoadedMedia(data=f"user-{idx}".encode(), mime_type="image/png")
            for idx in range(MAX_VIDEO_REFERENCE_IMAGES)
        ]

    await _stream(
        streamer=_streamer(
            message=FakeMessage(),
            video_generator=cast("VideoGenerator", _RecordingVideoGenerator()),
            input_builder=cast(
                "MessageInputBuilder", SimpleNamespace(get_turn_image_sources=_load_capped)
            ),
        ),
        responses=_stream_events_from(
            events=[
                _text_event(delta='<generate-video self="true">pocat waving</generate-video>'),
                _completed_event(input_tokens=3, output_tokens=4),
            ]
        ),
    )

    assert len(recorded_sources) == 1
    sources = recorded_sources[0]
    assert sources is not None
    assert len(sources) == MAX_VIDEO_REFERENCE_IMAGES
    assert sources[-1] == LoadedMedia(data=persona_bytes, mime_type="image/jpeg")
    assert [item.data for item in sources[:-1]] == [
        f"user-{idx}".encode() for idx in range(MAX_VIDEO_REFERENCE_IMAGES - 1)
    ]
