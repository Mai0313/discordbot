"""Tests for the Gemini Interactions answer-path adapters."""

import json
from types import SimpleNamespace
from typing import TYPE_CHECKING, cast
import asyncio

from google import genai
import httpx2
import pytest
from google.genai import types
from google.genai.errors import APIError
from google.genai._gaos.lib.compat_errors import APIError as InteractionsAPIError

from discordbot.typings.models import AnswerToolName
from discordbot.typings.timeouts import YOUTUBE_ANSWER_MAX_REATTACHES
from discordbot.utils.llm_errors import (
    HIGH_DEMAND_ERROR_NOTICE,
    llm_status_code,
    extract_friendly_error,
    is_retryable_llm_error,
)
from discordbot.cogs.gen_reply.tool_use import AnswerToolUse
from discordbot.cogs.gen_reply.streaming import IncompleteAnswerError, stream_answer
from discordbot.cogs.gen_reply.interactions import (
    _reattaching,
    to_interactions_input,
    adapt_interactions_stream,
    interactions_answer_options,
    create_interactions_answer_stream,
)

from tests.helpers.casting import as_client, step_dicts, as_interaction_event_stream
from tests.helpers.gen_reply import event_stream, interactions_turn_events
from tests.helpers.reply_fakes import FakeMessage, _streamer
from tests.helpers.logfire_capture import capture_logs

if TYPE_CHECKING:
    from collections.abc import Callable, AsyncIterator

    from openai.types.responses import ResponseStreamEvent
    from openai.types.responses.response_input_param import ResponseInputParam

    from discordbot.cogs.gen_reply.streaming import ResponseStreamer


def test_to_interactions_input_maps_roles_and_appends_video() -> None:
    """System folds into user, assistant becomes model_output, and the video lands last."""
    answer_input = [
        {"role": "system", "content": "reference header"},
        {"role": "user", "content": "hello"},
        {"role": "assistant", "content": "hi there"},
        {"role": "user", "content": [{"type": "input_text", "text": "what happens here"}]},
    ]

    steps = step_dicts(
        steps=to_interactions_input(
            answer_input=cast("ResponseInputParam", answer_input),
            youtube_url="https://youtu.be/abcdefghijk",
        )
    )

    # system + user coalesce into one user_input step; assistant is its own model_output step.
    assert [s["type"] for s in steps] == ["user_input", "model_output", "user_input"]
    first_texts = [c["text"] for c in steps[0]["content"]]
    assert first_texts == ["reference header", "hello"]
    assert steps[1]["content"][0]["text"] == "hi there"
    last_parts = steps[-1]["content"]
    assert last_parts[0] == {"type": "text", "text": "what happens here"}
    assert last_parts[-1] == {
        "type": "video",
        "uri": "https://youtu.be/abcdefghijk",
        "processing": "agentic",
    }


def test_to_interactions_input_maps_media_parts_by_kind() -> None:
    """Files map to video / image / audio / document params by extension; images keep their URL."""
    answer_input = [
        {
            "role": "user",
            "content": [
                {"type": "input_text", "text": "compare these"},
                {"type": "input_file", "file_id": "https://x/files/v1", "filename": "clip.mp4"},
                {"type": "input_file", "file_id": "https://x/files/p1", "filename": "doc.pdf"},
                {"type": "input_file", "file_id": "https://x/files/i1", "filename": "shot.png"},
                {"type": "input_file", "file_id": "https://x/files/a1", "filename": "song.mp3"},
                {"type": "input_image", "image_url": "https://x/pic.jpg"},
            ],
        }
    ]

    steps = step_dicts(
        steps=to_interactions_input(
            answer_input=cast("ResponseInputParam", answer_input),
            youtube_url="https://youtu.be/abcdefghijk",
        )
    )

    parts = steps[-1]["content"]
    kinds = [p["type"] for p in parts]
    assert kinds == ["text", "video", "document", "image", "audio", "image", "video"]
    assert parts[1] == {"type": "video", "uri": "https://x/files/v1"}
    assert parts[2] == {"type": "document", "uri": "https://x/files/p1"}
    assert parts[4] == {"type": "audio", "uri": "https://x/files/a1"}
    assert parts[5] == {"type": "image", "uri": "https://x/pic.jpg"}


def test_to_interactions_input_sends_inlined_bytes_as_data_not_as_a_uri() -> None:
    """With the Files API off every attachment arrives inlined, and both halves must still land.

    `file_api_enabled=false` selects `InlineRenderer` for every provider, Gemini included, and
    it renders a base64 `data:` URI wherever the Files API path renders an https one. The two
    settings are independent — `use_interactions` never consults `file_api_enabled` — so a
    YouTube link plus an attachment reaches here inlined.

    The image must not go out in `uri`, which the SDK documents as a URI for the server to
    fetch, and the PDF arrives only in `file_data`, a field the Files API path never fills.
    """
    png = "data:image/png;base64,iVBORw0KGgo="
    pdf = "data:application/pdf;base64,JVBERi0xLjQK"
    answer_input = [
        {
            "role": "user",
            "content": [
                {"type": "input_image", "image_url": png},
                {"type": "input_file", "filename": "paper.pdf", "file_data": pdf},
            ],
        }
    ]

    steps = step_dicts(
        steps=to_interactions_input(
            answer_input=cast("ResponseInputParam", answer_input),
            youtube_url="https://youtu.be/abcdefghijk",
        )
    )

    parts = steps[-1]["content"]
    assert parts[0] == {"type": "image", "data": "iVBORw0KGgo=", "mime_type": "image/png"}
    assert parts[1] == {"type": "document", "data": "JVBERi0xLjQK", "mime_type": "application/pdf"}
    # The YouTube video itself is still a real URI and must not be inlined.
    assert parts[-1] == {
        "type": "video",
        "uri": "https://youtu.be/abcdefghijk",
        "processing": "agentic",
    }


def _inlined_image_parts(reference: str) -> list[dict[str, object]]:
    """The content of the one user step for a turn carrying a single inlined image."""
    answer_input = [{"role": "user", "content": [{"type": "input_image", "image_url": reference}]}]
    steps = step_dicts(
        steps=to_interactions_input(
            answer_input=cast("ResponseInputParam", answer_input),
            youtube_url="https://youtu.be/abcdefghijk",
        )
    )
    return steps[-1]["content"]


def test_to_interactions_input_strips_a_mime_parameter_rather_than_losing_the_image() -> None:
    """The image path hands over whatever MIME Discord reported, parameters and all.

    `attachment_mime` strips them for the file path and `shrink_image_bytes` returns the raw
    `content_type` unchanged for a GIF, an animated image, a within-bounds JPEG, or any PIL
    failure. There are real bytes here, so the parameter is dropped and the image is carried.
    """
    parts = _inlined_image_parts(reference="data:image/gif;charset=binary;base64,R0lGOD==")

    assert parts[0] == {"type": "image", "data": "R0lGOD==", "mime_type": "image/gif"}


@pytest.mark.parametrize(
    ("reference", "why"),
    [
        ("data:application/pdf;base64,", "an empty attachment, so no payload at all"),
        ("data:image/png,notbase64", "a data URI that is not base64"),
        ("data:;base64,R0lGOD==", "no MIME to declare"),
    ],
)
def test_to_interactions_input_never_demotes_an_unusable_data_uri_to_a_uri(
    reference: str, why: str
) -> None:
    """An inlined reference with nothing to send is dropped, never put in `uri`.

    Recognising one exact shape and falling through on everything else would put the odd one
    back in the field the server fetches from.
    """
    parts = _inlined_image_parts(reference=reference)

    assert all(part.get("uri") != reference for part in parts), f"{why} was sent as a uri"
    # Only the YouTube video is left, so the part was dropped rather than mangled.
    assert parts == [
        {"type": "video", "uri": "https://youtu.be/abcdefghijk", "processing": "agentic"}
    ]


def test_to_interactions_input_skips_empty_and_handles_no_user_step() -> None:
    """An answer input with no messages still yields one user step carrying just the video."""
    steps = step_dicts(
        steps=to_interactions_input(answer_input=[], youtube_url="https://youtu.be/abcdefghijk")
    )
    assert len(steps) == 1
    assert steps[0]["type"] == "user_input"
    assert steps[0]["content"] == [
        {"type": "video", "uri": "https://youtu.be/abcdefghijk", "processing": "agentic"}
    ]


def _ns(event: object) -> SimpleNamespace:
    """Narrows an adapted event to the namespace shape the adapter fabricates."""
    assert isinstance(event, SimpleNamespace)
    return event


async def test_adapt_interactions_stream_remaps_to_responses_events() -> None:
    """Interactions events become Responses-shaped events the streamer consumes."""
    events = interactions_turn_events()
    stream = adapt_interactions_stream(
        stream=as_interaction_event_stream(fake=event_stream(events=events))
    )
    out = [event async for event in stream]

    types = [event.type for event in out]
    assert types == [
        "response.created",
        "response.reasoning_summary_text.delta",
        "response.output_text.delta",
        "response.output_text.delta",
        "response.completed",
    ]
    assert _ns(event=out[0]).response.model == events[0].interaction.model
    assert _ns(event=out[1]).delta == "hmm"
    assert _ns(event=out[2]).delta == "Hello"
    # Usage is emitted once, on completion, with the Responses field names.
    assert _ns(event=out[-1]).response.usage.input_tokens == 12
    assert _ns(event=out[-1]).response.usage.output_tokens == 34
    # `output` is None rather than [], so the streamer logs grounding as "not reported" here.
    # An empty list would count as zero citations and read as an ungrounded answer.
    assert _ns(event=out[-1]).response.output is None
    assert _ns(event=out[0]).response.output is None


async def test_adapt_interactions_stream_falls_back_to_step_delta_usage() -> None:
    """A completed event with no usage of its own reports the last `total_usage` streamed.

    google-genai 2.22 moved `total_usage` onto `step.delta`, and `interaction.usage` is optional
    on a streaming payload, so without this the footer and the turn's token fields read zero.
    """
    events = interactions_turn_events()
    events[2].metadata = SimpleNamespace(
        total_usage=SimpleNamespace(total_input_tokens=7, total_output_tokens=9)
    )
    events[-1].interaction.usage = None

    out = [
        event
        async for event in adapt_interactions_stream(
            stream=as_interaction_event_stream(fake=event_stream(events=events))
        )
    ]

    assert _ns(event=out[-1]).response.usage.input_tokens == 7
    assert _ns(event=out[-1]).response.usage.output_tokens == 9


async def _raise_from_error_event(error: object) -> APIError:
    """Drives the adapter over one error event and returns what it raised."""
    events = [SimpleNamespace(event_type="error", error=error)]
    with pytest.raises(APIError) as raised:
        async for _ in adapt_interactions_stream(
            stream=as_interaction_event_stream(fake=event_stream(events=events))
        ):
            pass
    return raised.value


async def test_adapt_interactions_stream_raises_a_classifiable_error_event() -> None:
    """An in-band error surfaces as a classifiable SDK error whose user-facing notice is clean.

    A bare exception here would show the user this event's repr instead of what the provider
    actually said, and bypass structural status/retryability classification.
    """
    transient = await _raise_from_error_event(
        error=SimpleNamespace(code="503", message="high demand")
    )
    assert extract_friendly_error(exc=transient) == HIGH_DEMAND_ERROR_NOTICE
    assert is_retryable_llm_error(exc=transient) is True

    # What the SDK actually documents that field as is a URI identifying the error type, so
    # this is the shape a real in-band failure takes: unclassifiable, and left alone rather
    # than guessed at. The decimal case above is a hedge, not an observed path.
    opaque = await _raise_from_error_event(
        error=SimpleNamespace(code="UNAVAILABLE", message="high demand")
    )
    assert is_retryable_llm_error(exc=opaque) is False
    # Unicode superscripts pass `.isdigit()` but not `int()`, so they surface as unclassifiable.
    superscript = await _raise_from_error_event(
        error=SimpleNamespace(code="²", message="odd code")
    )
    assert extract_friendly_error(exc=superscript) == "odd code"
    assert llm_status_code(exc=superscript) is None
    assert is_retryable_llm_error(exc=superscript) is False
    assert is_retryable_llm_error(exc=await _raise_from_error_event(error=None)) is False


def _sse(events: list[dict[str, object]]) -> bytes:
    """Frames Interactions events the way the API streams them."""
    return b"".join(
        f"event: {event['event_type']}\ndata: {json.dumps(obj=event)}\n\n".encode()
        for event in events
    )


_INTERACTION_CREATED: dict[str, object] = {
    "event_type": "interaction.created",
    "interaction": {"id": "i1", "model": "gemini-3.1-pro-preview", "status": "in_progress"},
}


async def _tool_use_of(status: str) -> AnswerToolUse:
    """Streams a YouTube answer that searched, read URLs and cited, ending as `status`.

    Each call's arguments arrive the ways the SDK types allow: on its start, its delta, or both.
    """
    stream = _sse(
        events=[
            _INTERACTION_CREATED,
            {
                "event_type": "step.start",
                "index": 0,
                "step": {
                    "type": "google_search_call",
                    "id": "s1",
                    "arguments": {"queries": ["a", "b"]},
                },
            },
            {
                "event_type": "step.delta",
                "index": 0,
                "delta": {"type": "google_search_call", "arguments": {"queries": ["b", "c"]}},
            },
            {
                "event_type": "step.delta",
                "index": 1,
                "delta": {
                    "type": "url_context_call",
                    "arguments": {"urls": ["https://a.test/x", "https://b.test/y"]},
                },
            },
            {"event_type": "step.delta", "index": 2, "delta": {"type": "text", "text": "answer"}},
            {
                "event_type": "step.delta",
                "index": 2,
                "delta": {
                    "type": "text_annotation_delta",
                    "annotations": [
                        {"type": "url_citation", "url": "https://a.test/x", "title": "A"},
                        {"type": "file_citation", "document_uri": "files/f"},
                        {"type": "url_citation", "url": "https://a.test/z", "title": "Z"},
                    ],
                },
            },
            {
                "event_type": "interaction.completed",
                "interaction": {"id": "i1", "model": "gemini-3.1-pro-preview", "status": status},
            },
        ]
    )
    client = genai.Client(
        api_key="test",
        http_options=types.HttpOptions(
            httpx_async_client=httpx2.AsyncClient(
                transport=httpx2.MockTransport(
                    handler=lambda request: httpx2.Response(
                        status_code=200,
                        headers={"content-type": "text/event-stream"},
                        content=stream,
                    )
                )
            )
        ),
    )
    tool_use = AnswerToolUse()
    async for _ in create_interactions_answer_stream(
        client=client,
        model="gemini-3.1-pro-preview",
        system_instruction="",
        steps=[],
        effort="high",
        tool_use=tool_use,
        message_id=1,
    ):
        pass
    return tool_use


async def test_a_completed_youtube_answer_records_its_tool_use() -> None:
    """Distinct queries and fetched URLs are counted once however their calls arrive."""
    assert await _tool_use_of(status="completed") == AnswerToolUse(
        web_search_queries=3, url_fetches=2, url_citations=2, cited_domains=["a.test"]
    )


async def test_an_unfinished_youtube_answer_reports_no_tool_use() -> None:
    """An interaction that ends short of completed reports nothing, as the Responses path does."""
    assert await _tool_use_of(status="incomplete") == AnswerToolUse()


def _http_status(status: int) -> "Callable[[httpx2.Request], httpx2.Response]":
    """A failure the API answers with `status`."""

    def respond(request: httpx2.Request) -> httpx2.Response:
        return httpx2.Response(
            status_code=status,
            json={"error": {"code": status, "message": f"provider answered {status}"}},
        )

    return respond


def _connection_refused(request: httpx2.Request) -> httpx2.Response:
    """A failure before any response arrives."""
    raise httpx2.ConnectError("connection refused", request=request)


class _DroppedMidStream(httpx2.AsyncByteStream):
    """An answer stream whose connection dies after its first event."""

    async def __aiter__(self) -> "AsyncIterator[bytes]":
        yield _sse(events=[_INTERACTION_CREATED])
        raise httpx2.RemoteProtocolError("peer closed connection")


def _dropped_mid_stream(request: httpx2.Request) -> httpx2.Response:
    """A failure after the answer has started streaming."""
    return httpx2.Response(
        status_code=200, headers={"content-type": "text/event-stream"}, stream=_DroppedMidStream()
    )


class _TextStreamer:
    """The part of `ResponseStreamer` `stream_answer` drives: it joins the text deltas."""

    carries_turn_notices = False
    message = SimpleNamespace(id=1)
    model_name = ""
    backend = "interactions"
    content_started = False
    reasoning_content = ""
    text = ""

    def reset_for_retry(self) -> None:
        """Clears per-attempt text state before a pre-content retry."""
        self.content_started = False
        self.reasoning_content = ""
        self.text = ""

    async def consume(self, responses: "AsyncIterator[ResponseStreamEvent]") -> None:
        """Joins the answer's text, letting whatever the stream raises propagate."""
        parts: list[str] = []
        async for event in responses:
            if event.type == "response.output_text.delta":
                self.content_started = True
                parts.append(_ns(event=event).delta)
        self.text = "".join(parts)

    async def finalize_reply(self) -> str:
        """Hands back the text the stream joined."""
        return self.text


class _YouTubeAnswerTurn:
    """A YouTube answer turn on a real Gemini client whose request meets `first_attempt`.

    Every request made while the turn is open gets that response, however often the SDK re-sends
    it.
    """

    def __init__(self, first_attempt: "Callable[[httpx2.Request], httpx2.Response]") -> None:
        self.first_attempt = first_attempt
        self.opened = 0
        self.client = genai.Client(
            api_key="test",
            http_options=types.HttpOptions(
                httpx_async_client=httpx2.AsyncClient(
                    transport=httpx2.MockTransport(handler=self._respond)
                ),
                # Keeps the SDK's own re-sends but makes them sleepless.
                retry_options=types.HttpRetryOptions(initial_delay=0),
            ),
        )

    def _respond(self, request: httpx2.Request) -> httpx2.Response:
        return self.first_attempt(request)

    async def _open_stream(self) -> "AsyncIterator[ResponseStreamEvent]":
        self.opened += 1
        return create_interactions_answer_stream(
            client=self.client,
            model="gemini-3.1-pro-preview",
            system_instruction="",
            steps=[],
            effort="high",
            tool_use=AnswerToolUse(),
            message_id=1,
        )

    async def answer(self, streamer: "ResponseStreamer | None" = None) -> str:
        """Runs the turn through `stream_answer` and returns the reply text.

        The text is joined by a bare `_TextStreamer` unless `streamer` is given.
        """
        return await stream_answer(
            streamer=streamer or cast("ResponseStreamer", _TextStreamer()),
            open_stream=self._open_stream,
        )


@pytest.mark.parametrize(
    "first_attempt",
    [
        pytest.param(_http_status(status=503), id="http-503"),
        pytest.param(_http_status(status=429), id="http-429"),
        pytest.param(_connection_refused, id="connection-refused"),
        pytest.param(_dropped_mid_stream, id="dropped-mid-stream"),
    ],
)
async def test_a_transient_interactions_failure_retries_once_then_surfaces(
    first_attempt: "Callable[[httpx2.Request], httpx2.Response]",
) -> None:
    """Transient pre-content Interactions failures retry once before surfacing."""
    turn = _YouTubeAnswerTurn(first_attempt=first_attempt)

    with pytest.raises(InteractionsAPIError):
        await turn.answer()
    assert turn.opened == 2


_ANSWER_START: list[dict[str, object]] = [
    _INTERACTION_CREATED,
    {"event_type": "step.delta", "index": 0, "delta": {"type": "text", "text": "half"}},
]

_CUT_SHORT = {
    "failed": _sse(
        events=[
            *_ANSWER_START,
            {
                "event_type": "interaction.completed",
                "interaction": {"id": "i1", "model": "gemini-3.1-pro-preview", "status": "failed"},
            },
        ]
    ),
    "no_terminal_event": _sse(events=_ANSWER_START),
}


@pytest.mark.parametrize("reason", ["failed", "no_terminal_event"])
async def test_an_interactions_answer_that_ends_short_raises_incomplete_and_logs_reason(
    monkeypatch: pytest.MonkeyPatch, reason: str
) -> None:
    """A YouTube answer cut short fails directly with `IncompleteAnswerError` and logs why.

    The Interactions payload carries no finish reason, so the status the interaction ended in is
    the only reason there is to log.
    """
    logged = capture_logs(monkeypatch=monkeypatch, level="warn")
    turn = _YouTubeAnswerTurn(
        first_attempt=lambda request: httpx2.Response(
            status_code=200,
            headers={"content-type": "text/event-stream"},
            content=_CUT_SHORT[reason],
        )
    )

    with pytest.raises(IncompleteAnswerError) as raised:
        await turn.answer(streamer=_streamer(message=FakeMessage(), backend="interactions"))

    assert turn.opened == 1
    assert raised.value.reason == reason
    assert [
        (fields["backend"], fields["reason"])
        for text, fields in logged
        if text == "gen_reply answer stream incomplete"
    ] == [("interactions", reason)]


async def test_an_interactions_refusal_is_not_retried() -> None:
    """A 400 is the provider refusing the request itself, so the turn fails on its first try."""
    turn = _YouTubeAnswerTurn(first_attempt=_http_status(status=400))

    with pytest.raises(Exception, match="provider answered 400"):
        await turn.answer()
    assert turn.opened == 1


def _sse_response(content: bytes) -> httpx2.Response:
    """An event stream that sends `content` and then closes cleanly."""
    return httpx2.Response(
        status_code=200, headers={"content-type": "text/event-stream"}, content=content
    )


def _text_delta(text: str, event_id: str) -> dict[str, object]:
    """A delta adding `text` to the answer, carrying the resume token `event_id`."""
    return {
        "event_type": "step.delta",
        "event_id": event_id,
        "index": 0,
        "delta": {"type": "text", "text": text},
    }


def _completion(status: str, event_id: str) -> dict[str, object]:
    """The `interaction.completed` event that settles interaction `i1` with `status`."""
    return {
        "event_type": "interaction.completed",
        "event_id": event_id,
        "interaction": {"id": "i1", "model": "gemini-3.1-pro-preview", "status": status},
    }


# An answer under way whose events carry the resume tokens a re-attach starts from.
_RESUMABLE_START: list[dict[str, object]] = [
    {**_INTERACTION_CREATED, "event_id": "e1"},
    _text_delta(text="half", event_id="e2"),
]


class _ReattachedAnswerTurn(_YouTubeAnswerTurn):
    """A YouTube answer whose create stream sends `created` and whose re-attaches meet `reattach`."""

    def __init__(
        self, created: bytes, reattach: "Callable[[httpx2.Request], httpx2.Response]"
    ) -> None:
        self.created = created
        self.reattach = reattach
        # (interaction id, last_event_id) of every re-attach request, in order.
        self.reattaches: list[tuple[str, str | None]] = []
        super().__init__(first_attempt=self._route)

    def _route(self, request: httpx2.Request) -> httpx2.Response:
        if request.method == "POST":
            return _sse_response(content=self.created)
        self.reattaches.append((
            request.url.path.rsplit("/", 1)[-1],
            request.url.params.get("last_event_id"),
        ))
        return self.reattach(request)


@pytest.fixture
def no_reattach_delay(monkeypatch: pytest.MonkeyPatch) -> None:
    """Sends each re-attach at once instead of after its pause."""
    monkeypatch.setattr(
        "discordbot.cogs.gen_reply.interactions.STREAM_REATTACH_DELAY_SECONDS", 0.0
    )


@pytest.mark.usefixtures("no_reattach_delay")
async def test_a_youtube_answer_whose_stream_ends_early_carries_on_from_its_last_event() -> None:
    """A stream that closes before the interaction settles re-attaches to it instead of failing.

    The rest of the answer arrives on the re-attached stream, which starts after the last event
    received, and no second interaction is started.
    """
    turn = _ReattachedAnswerTurn(
        created=_sse(events=_RESUMABLE_START),
        reattach=lambda request: _sse_response(
            content=_sse(
                events=[
                    _text_delta(text=" and the rest", event_id="e3"),
                    _completion(status="completed", event_id="e4"),
                ]
            )
        ),
    )
    streamer = _streamer(message=FakeMessage(), backend="interactions")

    await turn.answer(streamer=streamer)

    assert streamer.markers.cleaned_text == "half and the rest"
    assert turn.opened == 1
    assert turn.reattaches == [("i1", "e2")]


@pytest.mark.usefixtures("no_reattach_delay")
async def test_a_youtube_answer_whose_interaction_is_gone_ends_cut_off() -> None:
    """A re-attach the API refuses leaves the answer cut off, as it was before re-attaching."""
    turn = _ReattachedAnswerTurn(
        created=_sse(events=_RESUMABLE_START), reattach=_http_status(status=404)
    )

    with pytest.raises(IncompleteAnswerError) as raised:
        await turn.answer(streamer=_streamer(message=FakeMessage(), backend="interactions"))

    assert raised.value.reason == "no_terminal_event"
    assert turn.opened == 1
    assert turn.reattaches == [("i1", "e2")]


@pytest.mark.usefixtures("no_reattach_delay")
async def test_re_attaches_that_deliver_nothing_give_up_counting_from_the_last_that_did() -> None:
    """Only consecutive re-attaches with no new event count toward the cap.

    The first re-attach delivers part of the answer, so the cap starts over from it.
    """
    bodies = iter([_sse(events=[_text_delta(text=" more", event_id="e3")])])
    turn = _ReattachedAnswerTurn(
        created=_sse(events=_RESUMABLE_START),
        reattach=lambda request: _sse_response(content=next(bodies, b"")),
    )
    streamer = _streamer(message=FakeMessage(), backend="interactions")

    with pytest.raises(IncompleteAnswerError):
        await turn.answer(streamer=streamer)

    assert streamer.stored_content == "half more"
    # order-contract: one generator sends the re-attaches one after another.
    assert turn.reattaches == [("i1", "e2")] + [("i1", "e3")] * YOUTUBE_ANSWER_MAX_REATTACHES


@pytest.mark.usefixtures("no_reattach_delay")
async def test_a_re_attach_that_never_answers_is_cut_short_and_tried_again(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A hung re-attach handshake is bounded and counted as one that delivered nothing."""
    monkeypatch.setattr(
        "discordbot.cogs.gen_reply.interactions.YOUTUBE_ANSWER_REATTACH_TIMEOUT_SECONDS", 0.01
    )
    completion = SimpleNamespace(
        event_type="interaction.completed",
        event_id="e3",
        interaction=SimpleNamespace(id="i1", status="completed"),
    )
    resumed_from: list[str] = []

    async def get(id: str, stream: bool, last_event_id: str) -> "AsyncIterator[SimpleNamespace]":  # noqa: A002 -- the SDK's own keyword
        resumed_from.append(last_event_id)
        if len(resumed_from) == 1:
            await asyncio.Event().wait()
        return event_stream(events=[completion])

    started = [
        SimpleNamespace(
            event_type="interaction.created", event_id="e1", interaction=SimpleNamespace(id="i1")
        ),
        SimpleNamespace(event_type="step.delta", event_id="e2"),
    ]
    stream = _reattaching(
        client=as_client(
            fake=SimpleNamespace(aio=SimpleNamespace(interactions=SimpleNamespace(get=get)))
        ),
        stream=as_interaction_event_stream(fake=event_stream(events=started)),
        message_id=1,
    )

    events = [event async for event in stream]

    assert events[-1] is completion
    # order-contract: one generator sends the re-attaches one after another.
    assert resumed_from == ["e2", "e2"]


@pytest.mark.parametrize(
    ("last_event", "reason"),
    [
        pytest.param(_completion(status="failed", event_id="e3"), "failed", id="completion"),
        pytest.param(
            {"event_type": "interaction.status_update", "event_id": "e3", "status": "failed"},
            "no_terminal_event",
            id="status-update",
        ),
    ],
)
async def test_a_youtube_answer_whose_interaction_settled_is_not_re_attached(
    last_event: dict[str, object], reason: str
) -> None:
    """A stream that ends on the interaction's own failure fails as it always has."""
    turn = _ReattachedAnswerTurn(
        created=_sse(events=[*_RESUMABLE_START, last_event]), reattach=_http_status(status=500)
    )

    with pytest.raises(IncompleteAnswerError) as raised:
        await turn.answer(streamer=_streamer(message=FakeMessage(), backend="interactions"))

    assert raised.value.reason == reason
    assert turn.reattaches == []


@pytest.mark.parametrize(
    ("selected_tools", "expected_types"),
    [
        (None, ["url_context", "google_search"]),
        ([], None),
        (["web_search"], ["google_search"]),
        (["url_fetch"], ["url_context"]),
        (["web_search", "url_fetch"], ["url_context", "google_search"]),
    ],
    ids=["default", "none", "web_search", "url_fetch", "both"],
)
async def test_interactions_answer_stream_attaches_only_selected_tools(
    selected_tools: list[AnswerToolName] | None, expected_types: list[str] | None
) -> None:
    """`create_interactions_answer_stream` omits `tools` when empty and attaches only chosen tools."""
    _, _, option_tools = interactions_answer_options(
        effort="medium", selected_tools=selected_tools
    )
    assert [tool.type for tool in option_tools] == (expected_types or [])

    bodies: list[dict[str, object]] = []
    stream = _sse(
        events=[
            _INTERACTION_CREATED,
            {
                "event_type": "interaction.completed",
                "interaction": {
                    "id": "i1",
                    "model": "gemini-3.1-pro-preview",
                    "status": "completed",
                },
            },
        ]
    )

    def handler(request: httpx2.Request) -> httpx2.Response:
        bodies.append(json.loads(request.content))
        return httpx2.Response(
            status_code=200, headers={"content-type": "text/event-stream"}, content=stream
        )

    client = genai.Client(
        api_key="test",
        http_options=types.HttpOptions(
            httpx_async_client=httpx2.AsyncClient(transport=httpx2.MockTransport(handler=handler))
        ),
    )
    async for _ in create_interactions_answer_stream(
        client=client,
        model="gemini-3.1-pro-preview",
        system_instruction="",
        steps=[],
        effort="medium",
        tool_use=AnswerToolUse(),
        message_id=1,
        selected_tools=selected_tools,
    ):
        pass

    assert len(bodies) == 1
    if expected_types is None:
        assert "tools" not in bodies[0]
    else:
        sent_tools = cast("list[dict[str, object]]", bodies[0]["tools"])
        assert [tool["type"] for tool in sent_tools] == expected_types
