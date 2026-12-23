"""Tests for answer-stream errors, incomplete streams, and failure landing."""

from __future__ import annotations

import json
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, cast
import asyncio

import httpx2
from openai import APIError, AsyncOpenAI, APITimeoutError, BadRequestError
import pytest
from nextcord.components import Container

from discordbot.cogs.gen_reply import streaming as streaming_module
from discordbot.typings.colors import DISCORD_RED
from discordbot.utils.llm_errors import (
    HIGH_DEMAND_ERROR_NOTICE,
    InteractionsTimeoutError,
    llm_status_code,
    extract_friendly_error,
)
from discordbot.utils.discord_embeds import DISCORD_MESSAGE_LIMIT, DISCORD_V2_BYTE_LIMIT
from discordbot.cogs.gen_reply.surface import TurnSurface
from discordbot.cogs.gen_reply.pipeline import ReplyPipeline
from discordbot.cogs.gen_reply.tool_use import AnswerToolUse
from discordbot.cogs.gen_reply.streaming import (
    AnswerStreamError,
    IncompleteAnswerError,
    stream_answer,
)
from discordbot.utils.discord_components import v2_tree_utf8_bytes, extract_component_text
from discordbot.cogs.gen_reply.generation import MediaRenderTelemetry
from discordbot.cogs.gen_reply.status_marks import ANSWER_EMOJI

from tests.helpers.casting import as_message, make_not_found, make_payload_too_large
from tests.helpers.reply_fakes import (
    TEST_LLM_MODEL,
    FakeReply,
    FakeAuthor,
    FakeMessage,
    _cog,
    _streamer,
    _text_event,
    _completed_event,
    _incomplete_event,
    _stream_events_from,
    _mid_stream_unavailable,
    _stream_events_then_raise,
)
from tests.helpers.logfire_capture import capture_logs

if TYPE_CHECKING:
    from collections.abc import AsyncIterator

    from openai.types.responses import ResponseStreamEvent


def _paced_stream_events(
    events: list[SimpleNamespace], pause: float
) -> AsyncIterator[ResponseStreamEvent]:
    """Yields the given events with a gap between them, so the preview editor gets a tick."""

    async def _iter() -> AsyncIterator[SimpleNamespace]:
        for index, event in enumerate(events):
            if index:
                await asyncio.sleep(pause)
            yield event

    return cast("AsyncIterator[ResponseStreamEvent]", _iter())


async def test_a_provider_stream_error_retries_once_when_transient_and_fails_directly_on_refusal() -> (
    None
):
    """A pre-content 5xx retries once before surfacing, while a 400 refusal fails directly."""
    request = httpx2.Request(method="POST", url="http://proxy/v1/responses")
    refusal = BadRequestError(
        "blocked", response=httpx2.Response(status_code=400, request=request, json={}), body=None
    )
    for error, expected_type, expected_attempts in (
        (_mid_stream_unavailable(), APIError, 2),
        (refusal, BadRequestError, 1),
    ):
        message = FakeMessage()
        streamer = _streamer(message=message)
        opened = 0

        async def open_stream(err: Exception = error) -> AsyncIterator[ResponseStreamEvent]:
            nonlocal opened
            opened += 1
            return _stream_events_then_raise(events=[], error=err)

        with pytest.raises(expected_type):
            await stream_answer(streamer=streamer, open_stream=open_stream)

        assert opened == expected_attempts


async def test_a_failed_answer_lands_its_error_on_the_reply_it_was_streaming_into(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A turn that painted something before it died ends as ONE message, not two.

    The failure surfaces in `on_message`, several frames above the streamer that owns the
    reply handle, so this drives the real helper under the real error path: the pipeline is
    stubbed down to the one answer stream, and everything between the publish and the edit is
    the production code.
    """
    cog = _cog()
    message = FakeMessage(content="<@999> explain", author=FakeAuthor(user_id=1))
    reply = FakeReply()
    opened = 0

    async def open_stream() -> AsyncIterator[ResponseStreamEvent]:
        nonlocal opened
        opened += 1
        return _stream_events_then_raise(
            events=[_text_event(delta="half a sentence")],
            error=_mid_stream_unavailable(),
            pause=0.05,
        )

    async def failing_answer(self: object, **kwargs: object) -> None:
        """Streams half an answer onto a reply already on screen, then fails."""
        del kwargs
        streamer = _streamer(
            message=message, reply=as_message(fake=reply), preview_interval_seconds=0.01
        )
        await stream_answer(streamer=streamer, open_stream=open_stream)

    monkeypatch.setattr(ReplyPipeline, "run", failing_answer)
    await cog.on_message(message=as_message(fake=message))

    assert opened == 1
    # The plain-text preview is replaced by a single red V2 failure card carrying the partial text.
    assert reply.deleted is True
    assert len(message.replies) == 1
    failed_card = message.replies[0]
    assert failed_card.embed is None
    assert failed_card.flags is not None
    assert failed_card.flags.is_components_v2
    assert isinstance(failed_card.components[0], Container)
    assert failed_card.components[0].accent_color is not None
    assert failed_card.components[0].accent_color == DISCORD_RED
    card_text = extract_component_text(components=failed_card.components)
    assert "half a sentence" in card_text
    assert "APIError" in card_text


async def test_a_failure_over_a_thinking_preview_clears_it() -> None:
    """The preview is a live glance at a model that has now stopped thinking, so it is replaced."""
    message = FakeMessage()
    reply = FakeReply()
    reply.content = f"-# {ANSWER_EMOJI} Thinking..."
    streamer = _streamer(message=message, reply=as_message(fake=reply))
    streamer.reasoning_content = "weighing the options"

    assert (
        await streamer.land_failure(friendly_error="Upstream down", error_type="APIError") is True
    )

    assert reply.deleted is True
    assert len(message.replies) == 1
    card_text = extract_component_text(components=message.replies[0].components)
    assert "Thinking" not in card_text
    assert "Upstream down" in card_text
    assert "APIError" in card_text


async def test_a_failure_keeps_a_partial_answer_longer_than_one_message() -> None:
    """Partial text past one V2 card splits into plain-text chunks with the red V2 error last."""
    message = FakeMessage()
    reply = FakeReply()
    streamer = _streamer(message=message, reply=as_message(fake=reply))
    partial = " ".join(["word"] * 1000)
    streamer.stored_content = partial
    streamer.content_started = True

    assert (
        await streamer.land_failure(friendly_error="Connection reset", error_type="APIError")
        is True
    )

    assert reply.deleted is False
    chain = [reply]
    while chain[-1].replies:
        chain.append(chain[-1].replies[0])
    assert len(chain) > 2
    for chunk in chain[:-1]:
        assert chunk.flags is None
        assert chunk.components == []
        assert chunk.content is not None
        assert len(chunk.content) <= DISCORD_MESSAGE_LIMIT
    assert "".join(chunk.content or "" for chunk in chain[:-1]) == partial
    tail = chain[-1]
    assert tail.embed is None
    assert tail.flags is not None
    assert tail.flags.is_components_v2
    assert isinstance(tail.components[0], Container)
    assert tail.components[0].accent_color == DISCORD_RED
    tail_text = extract_component_text(components=tail.components)
    assert "Connection reset" in tail_text
    assert "APIError" in tail_text


async def test_a_reply_that_refuses_the_edit_sends_the_caller_back_to_a_fresh_message(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Discord turning the V2 failure send/edit down must not cost the user the error entirely."""
    message = FakeMessage()
    reply = FakeReply()
    streamer = _streamer(message=message, reply=as_message(fake=reply))

    async def fail_send(self: TurnSurface, **_kwargs: object) -> object:
        del self
        raise make_not_found()

    monkeypatch.setattr(TurnSurface, "send_or_unparented", fail_send)

    assert await streamer.land_failure(friendly_error="boom", error_type="RuntimeError") is False


async def test_land_failure_splits_cjk_partial_within_byte_limit() -> None:
    """A 3,650-char CJK partial answer chunks as plain text followed by a compact red V2 card."""
    message = FakeMessage()
    reply = FakeReply()
    streamer = _streamer(message=message, reply=as_message(fake=reply))
    partial = "繁體中文長文段落分析內容。" * 280
    streamer.stored_content = partial
    streamer.content_started = True

    assert (
        await streamer.land_failure(
            friendly_error="目前服務忙碌中，請稍後再試。", error_type="HTTPException"
        )
        is True
    )

    assert reply.deleted is False
    assert len(streamer.reply_messages) >= 3
    for chunk in streamer.reply_messages[:-1]:
        assert chunk.flags is None
        assert chunk.components == []
        assert chunk.content is not None
        assert len(chunk.content) <= DISCORD_MESSAGE_LIMIT
    assert "".join(chunk.content or "" for chunk in streamer.reply_messages[:-1]) == partial
    error_card_msg = streamer.reply_messages[-1]
    assert error_card_msg.flags is not None
    assert error_card_msg.flags.is_components_v2
    assert v2_tree_utf8_bytes(components=error_card_msg.components) <= DISCORD_V2_BYTE_LIMIT
    tail_text = extract_component_text(components=error_card_msg.components)
    assert "目前服務忙碌中" in tail_text
    assert "HTTPException" in tail_text


async def test_land_failure_drops_partial_body_when_discord_still_returns_40005(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """If landing the partial-body failure card still hits HTTP 413/40005, retries error-only."""
    message = FakeMessage()
    reply = FakeReply()
    streamer = _streamer(message=message, reply=as_message(fake=reply))
    streamer.stored_content = "已串流的部分回答文字"
    streamer.content_started = True

    original_reply = message.reply
    seen_texts: list[str] = []

    async def reject_partial_with_40005(**kwargs: object) -> object:
        view = kwargs.get("view")
        components = getattr(view, "v2_components", ())
        text = extract_component_text(components=components)
        seen_texts.append(text)
        if "已串流的部分回答文字" in text:
            raise make_payload_too_large()
        return await original_reply(**cast("dict[str, Any]", kwargs))

    monkeypatch.setattr(message, "reply", reject_partial_with_40005)

    assert (
        await streamer.land_failure(friendly_error="上游忙碌中", error_type="HTTPException")
        is True
    )

    assert len(seen_texts) == 2
    # order-contract: fallback ladder tries partial-body card before error-only card.
    assert "已串流的部分回答文字" in seen_texts[0]
    # order-contract: second attempt drops partial body after HTTP 413/40005.
    assert "已串流的部分回答文字" not in seen_texts[1]
    assert reply.deleted is True
    assert len(message.replies) == 1
    landed_text = extract_component_text(components=message.replies[0].components)
    assert "上游忙碌中" in landed_text
    assert "HTTPException" in landed_text


async def test_land_failure_posts_error_only_followup_when_partial_followup_hits_40005(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """If a partial follow-up hits HTTP 413/40005, still posts the compact error-only V2 follow-up."""
    message = FakeMessage()
    reply = FakeReply()
    streamer = _streamer(message=message, reply=as_message(fake=reply))
    streamer.stored_content = "繁體中文長文段落分析內容。" * 280
    streamer.content_started = True

    original_follow_up = TurnSurface.follow_up
    attempts = 0

    async def fail_partial_followup(self: TurnSurface, **kwargs: object) -> object:
        nonlocal attempts
        attempts += 1
        content = kwargs.get("content")
        if isinstance(content, str) and "繁體中文長文段落分析內容" in content:
            raise make_payload_too_large()
        return await original_follow_up(self, **cast("dict[str, Any]", kwargs))

    monkeypatch.setattr(TurnSurface, "follow_up", fail_partial_followup)

    assert (
        await streamer.land_failure(friendly_error="上游忙碌中", error_type="HTTPException")
        is True
    )

    assert attempts == 2
    assert len(streamer.reply_messages) == 2
    final_text = extract_component_text(components=streamer.reply_messages[-1].components)
    assert "上游忙碌中" in final_text
    assert "繁體中文長文段落分析內容" not in final_text


async def test_land_failure_drops_partial_when_cjk_friendly_error_fills_byte_cap() -> None:
    """A 3,200-char CJK error (< 4,000 UTF-16, > 9,500 bytes) skips partial rather than fragmenting."""
    message = FakeMessage()
    reply = FakeReply()
    streamer = _streamer(message=message, reply=as_message(fake=reply))
    streamer.stored_content = "已經輸出的部分回答文字" * 20
    streamer.content_started = True

    assert (
        await streamer.land_failure(friendly_error="錯" * 3_200, error_type="RuntimeError") is True
    )

    assert reply.deleted is True
    assert len(streamer.reply_messages) == 1
    card = streamer.reply_messages[0].components
    assert v2_tree_utf8_bytes(components=card) <= DISCORD_V2_BYTE_LIMIT
    text = extract_component_text(components=card)
    assert "已經輸出的部分回答文字" not in text
    assert "-# 錯誤類型: `RuntimeError`" in text


async def test_land_failure_never_clips_partial_at_short_error_boundary() -> None:
    """Partial text right below the single-card cap lands intact without ellipsis clipping."""
    message = FakeMessage()
    reply = FakeReply()
    streamer = _streamer(message=message, reply=as_message(fake=reply))
    partial = "a" * 3_910 + "TAIL_MARKER"
    streamer.stored_content = partial
    streamer.content_started = True

    assert (
        await streamer.land_failure(friendly_error=HIGH_DEMAND_ERROR_NOTICE, error_type="APIError")
        is True
    )

    assert len(streamer.reply_messages) == 1
    card = streamer.reply_messages[0].components
    assert v2_tree_utf8_bytes(components=card) <= DISCORD_V2_BYTE_LIMIT
    rendered = extract_component_text(components=card)
    assert partial in rendered
    assert "TAIL_MARKER" in rendered
    assert HIGH_DEMAND_ERROR_NOTICE in rendered
    assert "-# 錯誤類型: `APIError`" in rendered


async def test_a_delivered_answer_stops_being_the_failure_paths_target() -> None:
    """A failure after the answer landed is a separate event, not the reason one is truncated.

    The take-back happens as the footer is written rather than when the stream helper returns,
    because everything past that point -- the inline media attach, a hosted-URL follow-up -- can
    still raise, and an error landing on the finished reply would take its attachments with it.
    """
    message = FakeMessage()
    streamer = _streamer(message=message)
    published: list[object] = []

    async def events() -> AsyncIterator[SimpleNamespace]:
        """Notes which streamer the failure path would find while the answer is in flight."""
        yield _text_event(delta="done")
        published.append(streaming_module.current_answer_streamer.get())
        yield _completed_event(input_tokens=1, output_tokens=2)

    async def open_stream() -> AsyncIterator[ResponseStreamEvent]:
        return cast("AsyncIterator[ResponseStreamEvent]", events())

    await stream_answer(streamer=streamer, open_stream=open_stream)

    assert published == [streamer]
    assert streaming_module.current_answer_streamer.get() is None


def _proxy_sse(events: list[dict[str, object]]) -> bytes:
    """Frames Responses events the way the proxy streams them, one `data:` line each."""
    return b"".join(f"data: {json.dumps(obj=event)}\n\n".encode() for event in events)


def _proxy_response(status: str, usage: dict[str, int], **fields: object) -> dict[str, object]:
    """The `response` object a proxy terminal event carries, cut to what the stream reads."""
    return {
        "id": "resp_1",
        "object": "response",
        "model": TEST_LLM_MODEL,
        "status": status,
        "output": [],
        "usage": usage,
        **fields,
    }


def _proxy_sse_client(streams: list[bytes]) -> AsyncOpenAI:
    """Builds an `AsyncOpenAI` client whose `/v1/responses` calls replay `streams` in order."""
    return AsyncOpenAI(
        api_key="test",
        base_url="http://proxy.test/v1",
        max_retries=0,
        http_client=httpx2.AsyncClient(
            transport=httpx2.MockTransport(
                handler=lambda request: httpx2.Response(
                    status_code=200,
                    headers={"content-type": "text/event-stream"},
                    content=streams.pop(0),
                )
            )
        ),
    )


async def test_a_filtered_answer_raises_incomplete_without_retrying() -> None:
    """A proxy `response.incomplete` (`content_filter`) raises directly and records its usage.

    Driven through the real `openai` client over the proxy's framing, since what has to hold is
    that the SDK hands this event over at all and where the reason sits on it.
    """
    client = _proxy_sse_client(
        streams=[
            _proxy_sse(
                events=[
                    {"type": "response.output_text.delta", "delta": "half a sentence"},
                    {
                        "type": "response.incomplete",
                        "response": _proxy_response(
                            status="incomplete",
                            usage={"input_tokens": 100, "output_tokens": 55},
                            incomplete_details={"reason": "content_filter"},
                        ),
                    },
                ]
            )
        ]
    )
    message = FakeMessage()
    streamer = _streamer(message=message)
    opened = 0

    async def open_stream() -> AsyncIterator[ResponseStreamEvent]:
        nonlocal opened
        opened += 1
        return await client.responses.create(model=TEST_LLM_MODEL, input="hi", stream=True)

    with pytest.raises(IncompleteAnswerError, match="內容審查") as raised:
        await stream_answer(streamer=streamer, open_stream=open_stream)

    assert opened == 1
    assert raised.value.reason == "content_filter"
    assert str(raised.value) == "這則回覆被模型供應商的內容審查攔截了，換個說法再試一次看看。"
    assert (streamer.input_tokens, streamer.output_tokens) == (100, 55)


async def test_an_answer_that_spent_its_output_budget_logs_and_raises_incomplete(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An answer that exhausted `max_output_tokens` logs the reason and raises directly.

    Its log record is what the rate of cut-off answers is read back from in `data/logs`.
    """
    logged = capture_logs(monkeypatch=monkeypatch, level="warn")
    message = FakeMessage()
    streamer = _streamer(message=message)
    opened = 0

    async def open_stream() -> AsyncIterator[ResponseStreamEvent]:
        nonlocal opened
        opened += 1
        return _stream_events_from(
            events=[_text_event(delta="half"), _incomplete_event(reason="max_output_tokens")]
        )

    with pytest.raises(IncompleteAnswerError, match="單次輸出長度上限") as raised:
        await stream_answer(streamer=streamer, open_stream=open_stream)

    assert opened == 1
    assert str(raised.value) == "這則回覆超過單次輸出長度上限而被截斷了。"
    assert [fields for text, fields in logged if text == "gen_reply answer stream incomplete"] == [
        {
            "message_id": message.id,
            "model": TEST_LLM_MODEL,
            "backend": "responses",
            "reason": "max_output_tokens",
            "reply_chars": len("half"),
            "reasoning_chars": 0,
        }
    ]


async def test_a_stream_that_just_stops_raises_incomplete_without_retrying() -> None:
    """A stream with no terminal event at all raises `IncompleteAnswerError` on the first try."""
    message = FakeMessage()
    streamer = _streamer(message=message)
    opened = 0

    async def open_stream() -> AsyncIterator[ResponseStreamEvent]:
        nonlocal opened
        opened += 1
        return _stream_events_from(events=[_text_event(delta="cut")])

    with pytest.raises(IncompleteAnswerError) as raised:
        await stream_answer(streamer=streamer, open_stream=open_stream)

    assert opened == 1
    assert raised.value.reason == "no_terminal_event"
    assert str(raised.value) == "這次回覆還沒寫完就中斷了（no_terminal_event），請再試一次。"


async def test_a_cut_off_answer_says_why_under_the_text_it_managed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A filtered reply keeps its half-sentence with the reason embed under it.

    What this replaced was the half-sentence over a usage footer, which reads as an answer that
    simply stopped.
    """
    cog = _cog()
    message = FakeMessage(content="<@999> explain", author=FakeAuthor(user_id=1))
    reply = FakeReply()

    async def open_stream() -> AsyncIterator[ResponseStreamEvent]:
        # Paced so the preview editor writes the half-sentence before the stream ends.
        return _paced_stream_events(
            events=[
                _text_event(delta="half a sentence"),
                _incomplete_event(reason="content_filter"),
            ],
            pause=0.05,
        )

    async def cut_off_answer(self: object, **kwargs: object) -> None:
        """Streams a half-sentence onto a reply already on screen, then stops on content_filter."""
        del kwargs
        streamer = _streamer(
            message=message, reply=as_message(fake=reply), preview_interval_seconds=0.01
        )
        await stream_answer(streamer=streamer, open_stream=open_stream)

    monkeypatch.setattr(ReplyPipeline, "run", cut_off_answer)
    await cog.on_message(message=as_message(fake=message))

    assert reply.deleted is True
    assert len(message.replies) == 1
    failed_card = message.replies[0]
    assert failed_card.embed is None
    assert failed_card.flags is not None
    assert failed_card.flags.is_components_v2
    card_text = extract_component_text(components=failed_card.components)
    assert "half a sentence" in card_text
    assert "IncompleteAnswerError" in card_text
    assert "內容審查" in card_text


async def test_response_failed_server_error_retries_once_then_surfaces_friendly_message() -> None:
    """A pre-content LiteLLM `response.failed` `server_error` retries once, resets tokens, and masks the notice."""
    high_demand = (
        "This model is currently experiencing high demand. Spikes in demand are usually "
        "temporary. Please try again later."
    )
    document = {"error": {"code": 503, "message": high_demand, "status": "UNAVAILABLE"}}
    wrapped = (
        "litellm.ServiceUnavailableError: Vertex_ai_betaException - "
        f"{json.dumps(obj=document).encode()!r}"
    )
    failed_sse = _proxy_sse(
        events=[
            {
                "type": "response.failed",
                "sequence_number": 1,
                "response": _proxy_response(
                    status="failed",
                    usage={"input_tokens": 11, "output_tokens": 0},
                    error={"code": "server_error", "message": wrapped},
                ),
            }
        ]
    )
    client = _proxy_sse_client(streams=[failed_sse, failed_sse])
    message = FakeMessage()
    streamer = _streamer(message=message)
    opened = 0

    async def open_stream() -> AsyncIterator[ResponseStreamEvent]:
        nonlocal opened
        opened += 1
        return await client.responses.create(model=TEST_LLM_MODEL, input="hi", stream=True)

    with pytest.raises(AnswerStreamError) as raised:
        await stream_answer(streamer=streamer, open_stream=open_stream)

    assert opened == 2
    assert raised.value.code == "server_error"
    assert raised.value.status_code == 500
    assert llm_status_code(exc=raised.value) == 500
    assert extract_friendly_error(exc=raised.value) == HIGH_DEMAND_ERROR_NOTICE
    assert streamer.model_name == TEST_LLM_MODEL
    assert streamer.input_tokens == 11


@pytest.mark.parametrize(
    ("code", "expected_status", "expected_attempts", "upstream_message", "expected_friendly"),
    [
        ("server_error", 500, 2, "temporary failure", HIGH_DEMAND_ERROR_NOTICE),
        ("rate_limit_exceeded", 429, 2, "temporary failure", HIGH_DEMAND_ERROR_NOTICE),
        ("request_timeout", 408, 2, "Request timed out", "Request timed out"),
        ("503", 503, 2, "temporary failure", HIGH_DEMAND_ERROR_NOTICE),
        ("429", 429, 2, "temporary failure", HIGH_DEMAND_ERROR_NOTICE),
        ("408", 408, 2, "Request timed out", "Request timed out"),
        ("409", 409, 2, "Conflict", "Conflict"),
        ("invalid_request_error", 400, 1, "Unsupported parameter", "Unsupported parameter"),
        ("invalid_prompt", 400, 1, "Invalid prompt", "Invalid prompt"),
        (
            "insufficient_quota",
            402,
            1,
            "You exceeded your current quota",
            HIGH_DEMAND_ERROR_NOTICE,
        ),
        ("authentication_error", 401, 1, "Invalid API key", HIGH_DEMAND_ERROR_NOTICE),
        ("permission_error", 403, 1, "Forbidden", HIGH_DEMAND_ERROR_NOTICE),
        ("not_found_error", 404, 1, "Model not found", HIGH_DEMAND_ERROR_NOTICE),
        ("400", 400, 1, "Bad request", "Bad request"),
        (None, None, 1, "Unknown stream failure", "Unknown stream failure"),
        ("bio_policy", None, 1, "Policy violation", "Policy violation"),
    ],
)
async def test_response_failed_codes_map_status_and_retry_only_transient_statuses(
    code: str | None,
    expected_status: int | None,
    expected_attempts: int,
    upstream_message: str,
    expected_friendly: str,
) -> None:
    """`response.failed` maps error codes to HTTP statuses and retries only transient ones once."""
    failed_sse = _proxy_sse(
        events=[
            {
                "type": "response.failed",
                "sequence_number": 1,
                "response": _proxy_response(
                    status="failed",
                    usage={"input_tokens": 5, "output_tokens": 0},
                    error={"code": code, "message": upstream_message},
                ),
            }
        ]
    )
    client = _proxy_sse_client(streams=[failed_sse] * expected_attempts)
    message = FakeMessage()
    streamer = _streamer(message=message)
    opened = 0

    async def open_stream() -> AsyncIterator[ResponseStreamEvent]:
        nonlocal opened
        opened += 1
        return await client.responses.create(model=TEST_LLM_MODEL, input="hi", stream=True)

    with pytest.raises(AnswerStreamError) as raised:
        await stream_answer(streamer=streamer, open_stream=open_stream)

    assert opened == expected_attempts
    assert raised.value.code == code
    assert raised.value.status_code == expected_status
    assert extract_friendly_error(exc=raised.value) == expected_friendly


def test_answer_stream_error_masks_overload_and_quota_payloads() -> None:
    """`AnswerStreamError` masks operator/backend codes while preserving 400/408 and `IncompleteAnswerError`."""
    quota_msg = "You exceeded your current quota, please check your plan and billing details."
    for masked_code in (
        "rate_limit_exceeded",
        "insufficient_quota",
        "authentication_error",
        "permission_error",
        "not_found_error",
        "server_error",
        "500",
        "502",
        "503",
        "504",
    ):
        assert (
            extract_friendly_error(exc=AnswerStreamError(message=quota_msg, code=masked_code))
            == HIGH_DEMAND_ERROR_NOTICE
        )
    wrapped_429 = (
        "litellm.RateLimitError: Vertex_ai_betaException - "
        f"{json.dumps(obj={'error': {'code': 429, 'message': quota_msg}}).encode()!r}"
    )
    assert (
        extract_friendly_error(exc=AnswerStreamError(message=wrapped_429, code="server_error"))
        == HIGH_DEMAND_ERROR_NOTICE
    )
    wrapped_503 = (
        "litellm.ServiceUnavailableError: Vertex_ai_betaException - "
        f"{json.dumps(obj={'error': {'code': 503, 'message': 'Model overloaded'}}).encode()!r}"
    )
    assert (
        extract_friendly_error(exc=AnswerStreamError(message=wrapped_503, code="server_error"))
        == HIGH_DEMAND_ERROR_NOTICE
    )
    assert (
        extract_friendly_error(exc=AnswerStreamError(message="Request timed out", code="408"))
        == "Request timed out"
    )
    assert (
        extract_friendly_error(exc=AnswerStreamError(message="Bad request", code="400"))
        == "Bad request"
    )
    for reason, expected_notice in (
        ("content_filter", "這則回覆被模型供應商的內容審查攔截了，換個說法再試一次看看。"),
        ("max_output_tokens", "這則回覆超過單次輸出長度上限而被截斷了。"),
        ("no_terminal_event", "這次回覆還沒寫完就中斷了（no_terminal_event），請再試一次。"),
    ):
        incomplete = IncompleteAnswerError(reason=reason)
        assert str(incomplete) == expected_notice
        assert extract_friendly_error(exc=incomplete) == expected_notice


@pytest.mark.parametrize(
    ("code", "expected_status", "expected_attempts"),
    [
        ("rate_limit_exceeded", 429, 2),
        ("503", 503, 2),
        ("insufficient_quota", 402, 1),
        ("invalid_request_error", 400, 1),
    ],
)
async def test_response_error_event_retries_only_transient_codes(
    code: str, expected_status: int, expected_attempts: int
) -> None:
    """`ResponseErrorEvent` (`type="error"`) retries once for transient codes and fails directly otherwise."""
    error_sse = _proxy_sse(
        events=[
            {
                "type": "error",
                "sequence_number": 1,
                "code": code,
                "message": f"upstream {code}",
                "param": None,
            }
        ]
    )
    client = _proxy_sse_client(streams=[error_sse] * expected_attempts)
    message = FakeMessage()
    streamer = _streamer(message=message)
    opened = 0

    async def open_stream() -> AsyncIterator[ResponseStreamEvent]:
        nonlocal opened
        opened += 1
        return await client.responses.create(model=TEST_LLM_MODEL, input="hi", stream=True)

    with pytest.raises(AnswerStreamError) as raised:
        await stream_answer(streamer=streamer, open_stream=open_stream)

    assert opened == expected_attempts
    assert raised.value.code == code
    assert raised.value.status_code == expected_status
    assert str(raised.value) == f"upstream {code}"


async def test_response_failed_consume_finally_stamps_duration_and_stops_editor() -> None:
    """`consume`'s finally block stamps `answer_seconds`, stops the editor, and keeps created model."""
    message = FakeMessage()
    streamer = _streamer(message=message, preview_interval_seconds=0.01)

    async def _events() -> AsyncIterator[SimpleNamespace]:
        yield SimpleNamespace(
            type="response.created", response=SimpleNamespace(model="captured-model")
        )
        yield _text_event(delta="partial")
        await asyncio.sleep(0.03)
        yield SimpleNamespace(
            type="response.failed", response=SimpleNamespace(model="", usage=None, error=None)
        )

    with pytest.raises(
        AnswerStreamError, match=r"The model failed to generate a response\."
    ) as raised:
        await streamer.consume(responses=cast("AsyncIterator[ResponseStreamEvent]", _events()))

    assert raised.value.code is None
    assert streamer.model_name == "captured-model"
    assert streamer.answer_seconds > 0
    assert streamer._editor is not None
    assert streamer._editor._task is None


async def test_empty_stream_without_terminal_event_still_raises_no_terminal_event() -> None:
    """A genuine empty stream with no terminal event raises `IncompleteAnswerError` directly."""
    message = FakeMessage()
    streamer = _streamer(message=message)
    opened = 0

    async def open_stream() -> AsyncIterator[ResponseStreamEvent]:
        nonlocal opened
        opened += 1
        return _stream_events_from(events=[])

    with pytest.raises(IncompleteAnswerError) as raised:
        await stream_answer(streamer=streamer, open_stream=open_stream)

    assert opened == 1
    assert raised.value.reason == "no_terminal_event"
    assert str(raised.value) == "這次回覆還沒寫完就中斷了（no_terminal_event），請再試一次。"


async def test_pre_content_server_error_after_reasoning_retries_once_and_reuses_reply(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A mid-thinking `server_error` retries once, reuses the reply message, and resets attempt state."""
    logged = capture_logs(monkeypatch=monkeypatch, level="warn")
    message = FakeMessage()
    streamer = _streamer(message=message, preview_interval_seconds=0.01)
    opened = 0

    async def open_stream() -> AsyncIterator[ResponseStreamEvent]:
        nonlocal opened
        opened += 1
        if opened == 1:
            return _paced_stream_events(
                events=[
                    SimpleNamespace(
                        type="response.created", response=SimpleNamespace(model="attempt-1-model")
                    ),
                    SimpleNamespace(
                        type="response.reasoning_summary_text.delta", delta="stale thought"
                    ),
                    SimpleNamespace(
                        type="response.failed",
                        response=SimpleNamespace(
                            model="attempt-1-model",
                            usage=SimpleNamespace(
                                input_tokens=77,
                                output_tokens=13,
                                input_tokens_details=SimpleNamespace(
                                    cached_tokens=50, cache_write_tokens=10
                                ),
                            ),
                            error=SimpleNamespace(code="server_error", message="503 overloaded"),
                        ),
                    ),
                ],
                pause=0.05,
            )
        return _stream_events_from(
            events=[
                SimpleNamespace(
                    type="response.created", response=SimpleNamespace(model=TEST_LLM_MODEL)
                ),
                SimpleNamespace(
                    type="response.reasoning_summary_text.delta", delta="fresh thought"
                ),
                _text_event(delta="recovered answer"),
                _completed_event(input_tokens=20, output_tokens=5),
            ]
        )

    final_text = await stream_answer(streamer=streamer, open_stream=open_stream)

    assert opened == 2
    assert final_text.startswith("recovered answer")
    # Attempt 1 posted a thinking preview; attempt 2 edited that same message without duplicating it.
    assert len(message.replies) == 1
    assert streamer.reply is not None
    assert streamer.reply.id == message.replies[0].id
    assert message.replies[0].content is not None
    assert message.replies[0].content.startswith("recovered answer")
    assert streamer.reasoning_content == "fresh thought"
    assert streamer.model_name == TEST_LLM_MODEL
    assert (
        streamer.input_tokens,
        streamer.output_tokens,
        streamer.cached_tokens,
        streamer.cache_write_tokens,
    ) == (20, 5, 0, 0)
    retry_logs = [
        fields
        for text, fields in logged
        if text == "gen_reply answer stream failed before content; retrying once"
    ]
    assert len(retry_logs) == 1
    assert retry_logs[0]["message_id"] == message.id
    assert retry_logs[0]["model"] == "attempt-1-model"
    assert retry_logs[0]["backend"] == "responses"
    assert retry_logs[0]["error_type"] == "AnswerStreamError"
    assert retry_logs[0]["status_code"] == 500
    assert retry_logs[0]["had_reasoning"] is True


async def test_pre_content_server_error_on_both_attempts_raises_after_two_attempts() -> None:
    """When both attempts fail with a retryable error before content, `stream_answer` stops at two."""
    message = FakeMessage()
    streamer = _streamer(message=message)
    opened = 0

    async def open_stream() -> AsyncIterator[ResponseStreamEvent]:
        nonlocal opened
        opened += 1
        return _stream_events_from(
            events=[
                SimpleNamespace(type="response.reasoning_summary_text.delta", delta="thinking"),
                SimpleNamespace(
                    type="response.failed",
                    response=SimpleNamespace(
                        model=TEST_LLM_MODEL,
                        usage=None,
                        error=SimpleNamespace(code="server_error", message="still unavailable"),
                    ),
                ),
            ]
        )

    with pytest.raises(AnswerStreamError, match="still unavailable"):
        await stream_answer(streamer=streamer, open_stream=open_stream)

    assert opened == 2


async def test_answer_stream_error_after_content_started_does_not_retry() -> None:
    """Once any answer text delta has arrived, a `server_error` surfaces without retrying."""
    message = FakeMessage()
    streamer = _streamer(message=message)
    opened = 0

    async def open_stream() -> AsyncIterator[ResponseStreamEvent]:
        nonlocal opened
        opened += 1
        return _stream_events_from(
            events=[
                _text_event(delta="partial reply"),
                SimpleNamespace(
                    type="response.failed",
                    response=SimpleNamespace(
                        model=TEST_LLM_MODEL,
                        usage=None,
                        error=SimpleNamespace(code="server_error", message="mid-answer failure"),
                    ),
                ),
            ]
        )

    with pytest.raises(AnswerStreamError, match="mid-answer failure"):
        await stream_answer(streamer=streamer, open_stream=open_stream)

    assert opened == 1
    assert streamer.content_started is True
    assert streamer.stored_content == "partial reply"


@pytest.mark.parametrize(
    ("events", "raised_error", "expected_type"),
    [
        pytest.param(
            [_incomplete_event(reason="content_filter")],
            None,
            IncompleteAnswerError,
            id="incomplete-content-filter",
        ),
        pytest.param(
            [
                SimpleNamespace(
                    type="response.failed",
                    response=SimpleNamespace(
                        model=TEST_LLM_MODEL,
                        usage=None,
                        error=SimpleNamespace(code="400", message="bad request"),
                    ),
                )
            ],
            None,
            AnswerStreamError,
            id="answer-stream-400",
        ),
        pytest.param([], TimeoutError("stream timed out"), TimeoutError, id="timeout-error"),
        pytest.param(
            [],
            APITimeoutError(
                request=httpx2.Request(method="POST", url="http://proxy/v1/responses")
            ),
            APITimeoutError,
            id="api-timeout-error",
        ),
        pytest.param(
            [],
            InteractionsTimeoutError(
                request=httpx2.Request(
                    method="POST",
                    url="https://generativelanguage.googleapis.com/v1beta/interactions",
                )
            ),
            InteractionsTimeoutError,
            id="interactions-timeout-error",
        ),
    ],
)
async def test_non_retryable_and_timeout_failures_before_content_do_not_retry(
    events: list[SimpleNamespace], raised_error: Exception | None, expected_type: type[Exception]
) -> None:
    """Incomplete answers, 400 stream errors, and timeout errors never retry even before content."""
    message = FakeMessage()
    streamer = _streamer(message=message)
    opened = 0

    async def open_stream() -> AsyncIterator[ResponseStreamEvent]:
        nonlocal opened
        opened += 1
        if raised_error is not None:
            return _stream_events_then_raise(events=events, error=raised_error)
        return _stream_events_from(events=events)

    with pytest.raises(expected_type):
        await stream_answer(streamer=streamer, open_stream=open_stream)

    assert opened == 1


def test_reset_for_retry_clears_per_attempt_state_and_keeps_reply_surface() -> None:
    """`reset_for_retry` wipes attempt accumulators while preserving reply state and turn start."""
    message = FakeMessage()
    reply = FakeReply()
    streamer = _streamer(message=message, reply=as_message(fake=reply))
    original_created_at = streamer.created_at
    streamer.displayed_content = "-# Thinking..."
    streamer.reply_messages = [as_message(fake=reply)]
    streamer._reply_deleted = True
    streamer.stored_content = "stale"
    streamer.reasoning_content = "stale thought"
    streamer.content_started = True
    streamer.model_name = "attempt-1"
    streamer.tool_use = AnswerToolUse(web_search_queries=2, url_fetches=1, url_citations=1)
    streamer.input_tokens = 10
    streamer.output_tokens = 20
    streamer.cached_tokens = 3
    streamer.cache_write_tokens = 4
    streamer.cost_usd = 0.05
    streamer.inline_media_telemetry = MediaRenderTelemetry(input_tokens=10, cost_usd=0.04)
    streamer.first_reasoning_seconds = 1.2
    streamer.first_token_seconds = 2.3
    streamer._answer_seconds = 3.4
    streamer._preview_editor()

    streamer.reset_for_retry()

    assert streamer.stored_content == ""
    assert streamer.reasoning_content == ""
    assert streamer.content_started is False
    assert streamer.model_name == ""
    assert streamer.tool_use == AnswerToolUse()
    assert (
        streamer.input_tokens,
        streamer.output_tokens,
        streamer.cached_tokens,
        streamer.cache_write_tokens,
    ) == (0, 0, 0, 0)
    assert streamer.cost_usd is None
    assert streamer.inline_media_telemetry == MediaRenderTelemetry()
    assert streamer.first_reasoning_seconds is None
    assert streamer.first_token_seconds is None
    assert streamer.answer_seconds == 0.0
    assert streamer._editor is None
    # Preserved turn/surface fields.
    assert streamer.reply is as_message(fake=reply)
    assert streamer.displayed_content == "-# Thinking..."
    assert streamer.reply_messages == [as_message(fake=reply)]
    assert streamer._reply_deleted is True
    assert streamer.created_at == original_created_at
