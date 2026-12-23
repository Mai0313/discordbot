"""Tests for streaming an answer into Discord: previews, chunks and the footer."""

from __future__ import annotations

from types import SimpleNamespace
from typing import TYPE_CHECKING, cast
import asyncio
from datetime import UTC, datetime

import pytest
import nextcord
import requests

from discordbot.typings.memory import MemoryCredits
from discordbot.utils.model_pricing import ModelPriceEntry
from discordbot.cogs.gen_reply.v2_ui import (
    DISCORD_V2_TEXT_LIMIT,
    container_text_utf16_length,
    extract_component_text_without_usage_footer,
)
from discordbot.utils.discord_embeds import DISCORD_MESSAGE_LIMIT
from discordbot.utils.llm_transcript import USAGE_FOOTER_RE
from discordbot.cogs.gen_reply.surface import TurnSurface, ScheduledTurnTrigger
from discordbot.cogs.gen_reply.tool_use import _citation_domain
from discordbot.cogs.gen_reply.streaming import (
    SLOW_REPLY_NOTICE,
    SLOW_REPLY_NOTICE_SECONDS,
    REASONING_PREVIEW_MAX_CHARS,
    REASONING_PREVIEW_MAX_LINES,
    ResponseStreamer,
)
from discordbot.utils.discord_components import extract_component_text
from discordbot.cogs.gen_reply.status_marks import ANSWER_EMOJI
from discordbot.cogs.gen_reply.feedback_views import FEEDBACK_POLICY_NOTE, ReplyFeedbackView

from tests.helpers.casting import (
    as_message,
    make_forbidden,
    make_not_found,
    make_invalid_form_body,
)
from tests.helpers.reply_fakes import (
    TEST_LLM_MODEL,
    FakeReply,
    FakeMessage,
    _stream,
    _streamer,
    _text_event,
    _stream_events,
    _completed_event,
    _stream_events_from,
)
from tests.helpers.link_sources import hosting_off_planner
from tests.helpers.logfire_capture import capture_logs, capture_levels

if TYPE_CHECKING:
    from collections.abc import AsyncIterator

    from openai.types.responses import ResponseStreamEvent


_REDIRECT = "https://vertexaisearch.cloud.google.com/grounding-api-redirect/"


def _annotated_completed_event(
    annotations: list[SimpleNamespace], web_search_requests: int
) -> SimpleNamespace:
    """Builds a completed event whose output text carries `annotations`, as the proxy reports one."""
    return SimpleNamespace(
        type="response.completed",
        response=SimpleNamespace(
            model=TEST_LLM_MODEL,
            usage=SimpleNamespace(
                input_tokens=1,
                output_tokens=2,
                input_tokens_details=SimpleNamespace(
                    model_extra={"web_search_requests": web_search_requests}
                ),
            ),
            output=[
                SimpleNamespace(type="reasoning"),
                SimpleNamespace(
                    type="message",
                    content=[
                        SimpleNamespace(type="refusal"),
                        SimpleNamespace(type="output_text", annotations=annotations),
                    ],
                ),
            ],
        ),
    )


def _citation(url: str, title: str) -> SimpleNamespace:
    """A `url_citation` annotation as the Responses bridge carries one."""
    return SimpleNamespace(type="url_citation", url=url, title=title)


def _tool_use_logged(logged: list[tuple[str, dict[str, object]]]) -> list[tuple[object, ...]]:
    """The tool-use fields of every `gen_reply reply finalized` record."""
    return [
        (
            fields["web_search_queries"],
            fields["url_fetches"],
            fields["url_citations"],
            fields["cited_domains"],
        )
        for message, fields in logged
        if message == "gen_reply reply finalized"
    ]


async def test_streaming_logs_the_searches_and_cited_domains_the_proxy_reports(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Searches come off the usage counter and domains off the citations, past other shapes.

    A redirect's domain is its title only when the title is one; a page title names none. URL
    context reaches the bot through no field, so it stays "not reported".
    """
    logged = capture_logs(monkeypatch=monkeypatch, level="info")
    streamer = _streamer(message=FakeMessage())

    await _stream(
        streamer=streamer,
        responses=_stream_events_from(
            events=[
                _text_event(delta="grounded"),
                _annotated_completed_event(
                    annotations=[
                        _citation(url=f"{_REDIRECT}a", title="example.com"),
                        SimpleNamespace(type="file_citation"),
                        _citation(url=f"{_REDIRECT}b", title="Some Page - Wikipedia"),
                        _citation(url="https://news.example.org/a/b?c=d", title="A page"),
                        _citation(url=f"{_REDIRECT}c", title="Example.com"),
                    ],
                    web_search_requests=3,
                ),
            ]
        ),
    )

    assert _tool_use_logged(logged=logged) == [(3, None, 4, "example.com,news.example.org")]


async def test_streaming_logs_no_searches_when_the_proxy_reports_no_counter() -> None:
    """The proxy leaves the counter out of a completed answer that ran no search."""
    streamer = _streamer(message=FakeMessage())

    await _stream(streamer=streamer, responses=_stream_events())

    assert streamer.tool_use.web_search_queries == 0
    assert streamer.tool_use.url_citations == 0
    assert streamer.tool_use.cited_domains == []


async def test_streaming_shows_ten_cited_domains_and_counts_the_rest(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A long citation list is cut visibly, so the record stays short without hiding the cut."""
    logged = capture_logs(monkeypatch=monkeypatch, level="info")

    await _stream(
        streamer=_streamer(message=FakeMessage()),
        responses=_stream_events_from(
            events=[
                _text_event(delta="grounded"),
                _annotated_completed_event(
                    annotations=[
                        _citation(url=f"{_REDIRECT}{index}", title=f"site{index}.com")
                        for index in range(12)
                    ],
                    web_search_requests=1,
                ),
            ]
        ),
    )

    assert _tool_use_logged(logged=logged)[0][3] == ",".join(
        [f"site{index}.com" for index in range(10)] + ["+2"]
    )


async def test_streaming_leaves_grounding_unreported_when_the_backend_carries_no_output(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A completed event without output leaves the tool use to whatever filled it, never zero.

    The Interactions adapter fills it from its own events; zeros written here would read as an
    answer that neither searched nor cited.
    """
    logged = capture_logs(monkeypatch=monkeypatch, level="info")
    streamer = _streamer(message=FakeMessage(), backend="interactions")

    await _stream(
        streamer=streamer,
        responses=_stream_events_from(
            events=[
                _text_event(delta="watched"),
                SimpleNamespace(
                    type="response.completed",
                    response=SimpleNamespace(
                        model=TEST_LLM_MODEL,
                        usage=SimpleNamespace(input_tokens=1, output_tokens=2),
                        output=None,
                    ),
                ),
            ]
        ),
    )

    assert _tool_use_logged(logged=logged) == [(None, None, None, None)]


def _reply_chain(head: FakeReply) -> list[FakeReply]:
    """The messages of a reply chain in order: `head`, then each one's own follow-up reply."""
    chain = [head]
    while chain[-1].replies:
        chain.append(chain[-1].replies[0])
    return chain


@pytest.fixture
def price_table_unavailable(monkeypatch: pytest.MonkeyPatch) -> None:
    """Makes every price-table fetch fail, restoring the process-wide held table after."""

    def refuse(url: str, timeout: int) -> None:
        """Fails the way an unreachable raw.githubusercontent.com does."""
        del url, timeout
        raise requests.ConnectionError("name or service not known")

    monkeypatch.setattr("discordbot.utils.model_pricing._LOADED_TABLE", None)
    monkeypatch.setattr("discordbot.utils.model_pricing.requests.get", refuse)


async def test_streaming_delivers_the_reply_when_the_price_table_is_unavailable(
    price_table_unavailable: None,
) -> None:
    """The footer loses its estimate; the reply that is already on screen is not lost with it."""
    del price_table_unavailable
    message = FakeMessage()

    result = await _stream(streamer=_streamer(message=message), responses=_stream_events())

    assert USAGE_FOOTER_RE.search(result) is not None
    assert USAGE_FOOTER_RE.sub("", result) == "hello from stream"
    assert "$" not in result
    assert message.replies[0].content == result


async def test_handle_streaming_continues_long_reply_as_reply_chain() -> None:
    """Verifies replies over Discord's content limit continue as a reply chain."""
    message = FakeMessage(content="<@999> explain how long Discord replies are handled")
    body = "x" * 4500

    result = await _stream(
        streamer=_streamer(message=message),
        responses=_stream_events_from(
            events=[
                SimpleNamespace(type="response.output_text.delta", delta=body),
                SimpleNamespace(
                    type="response.completed",
                    response=SimpleNamespace(
                        model=TEST_LLM_MODEL,
                        usage=SimpleNamespace(
                            input_tokens=1, output_tokens=2, input_tokens_details=None
                        ),
                        output=[],
                    ),
                ),
            ]
        ),
    )

    assert USAGE_FOOTER_RE.sub("", result) == body
    chain = _reply_chain(head=message.replies[0])
    assert len(chain) == 2
    assert all(
        link.content is None and link.flags and link.flags.is_components_v2 for link in chain
    )
    assert (
        "".join(
            extract_component_text_without_usage_footer(components=link.components)
            for link in chain
        )
        == body
    )
    assert all(
        container_text_utf16_length(
            container=cast("nextcord.components.Container", link.components[0])
        )
        <= DISCORD_V2_TEXT_LIMIT
        for link in chain
    )
    assert TEST_LLM_MODEL in extract_component_text(components=chain[-1].components)


@pytest.mark.parametrize("error", [make_invalid_form_body(), make_not_found()])
async def test_streaming_falls_back_to_channel_send_when_source_deleted(
    error: nextcord.HTTPException,
) -> None:
    """A deleted source makes the final reply land unparented via channel.send, not crash."""
    message = FakeMessage()
    message.reply_error = error

    result = await _stream(streamer=_streamer(message=message), responses=_stream_events())

    assert message.replies == []  # reply() raised, so nothing was recorded there
    assert message.channel.sent[0].content == result


async def test_streaming_followup_chain_intact_after_channel_send_fallback() -> None:
    """Overflow follow-ups still chain off the unparented parent when the source is gone."""
    message = FakeMessage(content="<@999> explain")
    message.reply_error = make_invalid_form_body()
    body = "x" * 4500

    await _stream(
        streamer=_streamer(message=message),
        responses=_stream_events_from(
            events=[_text_event(delta=body), _completed_event(input_tokens=1, output_tokens=2)]
        ),
    )

    assert message.replies == []
    # The chain continues off the channel-sent V2 parent, not the deleted source.
    chain = _reply_chain(head=message.channel.sent[0])
    assert len(chain) == 2
    assert all(link.flags and link.flags.is_components_v2 for link in chain)
    assert (
        "".join(
            extract_component_text_without_usage_footer(components=link.components)
            for link in chain
        )
        == body
    )


async def test_streaming_reraises_non_deletion_http_errors() -> None:
    """A non-deletion HTTP error (e.g. Forbidden) propagates instead of silently channel.send."""
    message = FakeMessage()
    message.reply_error = make_forbidden()

    with pytest.raises(nextcord.HTTPException):
        await _stream(streamer=_streamer(message=message), responses=_stream_events())
    assert message.channel.sent == []


async def test_streaming_tolerates_reply_deleted_before_final_edit() -> None:
    """A reply deleted while streaming ends the turn quietly instead of raising to the cog."""
    message = FakeMessage()
    reply = FakeReply()
    reply.edit_error = make_not_found()
    streamer = _streamer(message=message, reply=reply)

    result = await _stream(streamer=streamer, responses=_stream_events())

    # The caller still gets the full text (memory / research follow-ups stay usable).
    assert USAGE_FOOTER_RE.sub("", result) == "hello from stream"
    assert streamer.reply is None
    # Nothing is re-sent: the user removed that message on purpose.
    assert message.replies == []
    assert message.channel.sent == []


async def test_streaming_reraises_non_deletion_edit_errors() -> None:
    """A non-deletion edit failure (e.g. Forbidden) still propagates as a real error."""
    message = FakeMessage()
    reply = FakeReply()
    reply.edit_error = make_forbidden()

    with pytest.raises(nextcord.HTTPException):
        await _stream(streamer=_streamer(message=message, reply=reply), responses=_stream_events())


async def test_a_refused_preview_write_stops_previewing_without_a_traceback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A channel that refuses the live preview is reported once by id and never asked again."""
    message = FakeMessage()
    reply = FakeReply()
    reply.edit_error = make_forbidden()
    streamer = _streamer(
        message=message, reply=as_message(fake=reply), preview_interval_seconds=0.01
    )
    streamer.content_started = True
    streamer.stored_content = "partial answer"
    warned = capture_logs(monkeypatch=monkeypatch, level="warn")

    await asyncio.wait_for(streamer._preview_editor().run(), timeout=1.0)

    assert [fields for _, fields in warned] == [
        {"channel_id": message.channel.id, "message_id": message.id}
    ]


async def test_streamer_reasoning_preview_then_content_overwrites() -> None:
    """The reasoning preview renders as -# subtext and real content replaces it in place."""
    message = FakeMessage()
    streamer = _streamer(message=message)
    streamer.reasoning_content = "first thought\n\nsecond thought"

    await streamer._write_preview_snapshot()
    assert len(message.replies) == 1
    preview = message.replies[0].content
    assert isinstance(preview, str)
    assert preview.splitlines()[0].startswith(f"-# {ANSWER_EMOJI}")
    assert "-# first thought" in preview
    assert "-# second thought" in preview

    streamer.content_started = True
    streamer.stored_content = "real answer"
    await streamer._write_preview_snapshot()
    assert len(message.replies) == 1
    assert message.replies[0].content == "real answer"


def test_streamer_reasoning_preview_keeps_newest_lines_within_limit() -> None:
    """A long think keeps only its newest tail lines within the short preview window."""
    streamer = _streamer(message=FakeMessage())
    streamer.reasoning_content = "\n".join(f"thought line {i} " + "x" * 80 for i in range(60))

    preview = streamer._render_preview()

    assert len(preview) <= DISCORD_MESSAGE_LIMIT
    lines = preview.splitlines()
    assert lines[0].startswith(f"-# {ANSWER_EMOJI}")
    assert all(line.startswith("-# ") for line in lines)
    assert "thought line 59" in preview
    assert "thought line 9 " not in preview
    # Header plus at most the capped number of thought lines, and a short body overall.
    assert len(lines) <= REASONING_PREVIEW_MAX_LINES + 1
    assert len(preview) - len(lines[0]) <= REASONING_PREVIEW_MAX_CHARS + len("-# ") * len(lines)


def test_streamer_reasoning_preview_caps_short_line_count() -> None:
    """Many short thought lines are trimmed to the newest few, not stacked up."""
    streamer = _streamer(message=FakeMessage())
    streamer.reasoning_content = "\n".join(f"step {i}" for i in range(20))

    lines = streamer._render_preview().splitlines()

    assert len(lines) == REASONING_PREVIEW_MAX_LINES + 1
    assert lines[-1] == "-# step 19"
    assert f"step {19 - REASONING_PREVIEW_MAX_LINES}" not in "\n".join(lines)


def test_streamer_reasoning_preview_keeps_tail_of_one_long_paragraph() -> None:
    """A single paragraph wider than the budget still shows its newest words."""
    streamer = _streamer(message=FakeMessage())
    streamer.reasoning_content = "a" * 900 + " ending words"

    lines = streamer._render_preview().splitlines()

    assert len(lines) == 2
    assert lines[1].startswith("-# …")
    assert lines[1].endswith("ending words")
    assert len(lines[1]) <= REASONING_PREVIEW_MAX_CHARS + len("-# …")


def test_streamer_reasoning_preview_escapes_mentions() -> None:
    """Transient thought text can never ping people or roles."""
    streamer = _streamer(message=FakeMessage())
    streamer.reasoning_content = "should I ping @everyone or <@123456789012345678>?"

    preview = streamer._render_preview()

    assert "@everyone" not in preview
    assert "<@123456789012345678>" not in preview


async def test_streamer_strips_leading_newlines_from_first_reasoning_delta() -> None:
    """Gemini's leading reasoning newlines are dropped like content newlines."""
    events = [
        SimpleNamespace(type="response.reasoning_summary_text.delta", delta="\n\n"),
        SimpleNamespace(type="response.reasoning_summary_text.delta", delta="\nthought"),
        _text_event(delta="answer"),
        _completed_event(input_tokens=1, output_tokens=1),
    ]
    streamer = _streamer(message=FakeMessage())

    await _stream(streamer=streamer, responses=_stream_events_from(events=events))

    assert streamer.reasoning_content == "thought"


async def test_streamer_edits_are_time_throttled() -> None:
    """The snapshot editor writes far fewer Discord edits than stream deltas."""
    message = FakeMessage()

    async def _events() -> AsyncIterator[SimpleNamespace]:
        yield SimpleNamespace(type="response.reasoning_summary_text.delta", delta="thinking hard")
        await asyncio.sleep(0.06)
        for index in range(40):
            yield SimpleNamespace(type="response.output_text.delta", delta=f"chunk{index} ")
            await asyncio.sleep(0.002)
        yield _completed_event(input_tokens=1, output_tokens=1)

    streamer = _streamer(message=message, preview_interval_seconds=0.02)
    result = await _stream(
        streamer=streamer, responses=cast("AsyncIterator[ResponseStreamEvent]", _events())
    )

    assert len(message.replies) == 1
    reply = message.replies[0]
    assert 1 + len(reply.edits) < 40
    assert result.startswith("chunk0 ")
    assert isinstance(reply.content, str)
    assert reply.content.startswith("chunk0 ")


async def test_streamer_footer_shows_route_effort() -> None:
    """The usage footer labels the model with the route-decided effort."""
    message = FakeMessage()

    result = await _stream(
        streamer=_streamer(message=message, model_effort="low"), responses=_stream_events()
    )

    footer_line = result.splitlines()[-1]
    assert TEST_LLM_MODEL in footer_line
    assert "low" in footer_line
    assert USAGE_FOOTER_RE.sub("", result) == "hello from stream"


@pytest.mark.parametrize(
    ("model_display_name", "show_effort", "expected_prefix"),
    [
        ("", False, f"-# {TEST_LLM_MODEL} · ⬆ "),
        ("", True, f"-# {TEST_LLM_MODEL} (high) · ⬆ "),
        ("Gemini Next", False, "-# Gemini Next · ⬆ "),
        ("Gemini Next", True, "-# Gemini Next (high) · ⬆ "),
    ],
    ids=["real-no-effort", "real-with-effort", "masked-no-effort", "masked-with-effort"],
)
async def test_streamer_footer_label_and_effort_are_orthogonal(
    monkeypatch: pytest.MonkeyPatch,
    model_display_name: str,
    show_effort: bool,
    expected_prefix: str,
) -> None:
    """`model_display_name` and `show_effort` compose independently while logs and pricing stay real."""
    rates = {
        TEST_LLM_MODEL: ModelPriceEntry(input_cost_per_token=1e-6, output_cost_per_token=2e-6)
    }
    monkeypatch.setattr("discordbot.utils.model_pricing.load_model_info", lambda: rates)
    recorded = capture_logs(monkeypatch=monkeypatch, level="info")
    message = FakeMessage()

    result = await _stream(
        streamer=_streamer(
            message=message,
            model_display_name=model_display_name,
            model_effort="high",
            show_effort=show_effort,
        ),
        responses=_stream_events_from(
            events=[_text_event(delta="hi"), _completed_event(input_tokens=100, output_tokens=50)]
        ),
    )

    footer_line = result.splitlines()[-1]
    assert footer_line.startswith(expected_prefix)
    assert "$" in footer_line
    assert USAGE_FOOTER_RE.sub("", result) == "hi"
    finalized = [fields for _, fields in recorded if "effort" in fields]
    assert len(finalized) == 1
    assert finalized[0]["model"] == TEST_LLM_MODEL
    assert finalized[0]["effort"] == "high"
    assert finalized[0]["cost"] == pytest.approx(0.0002)


async def test_streamer_footer_prices_the_model_it_labels_with_the_effort(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The footer prices the bare model name while showing it with its effort.

    Pricing the label instead would find no entry and show no cost.
    """
    rates = {
        TEST_LLM_MODEL: ModelPriceEntry(input_cost_per_token=1e-6, output_cost_per_token=2e-6)
    }
    monkeypatch.setattr("discordbot.utils.model_pricing.load_model_info", lambda: rates)
    recorded = capture_logs(monkeypatch=monkeypatch, level="info")
    message = FakeMessage()

    result = await _stream(
        streamer=_streamer(message=message, model_effort="high"),
        responses=_stream_events_from(
            events=[
                _text_event(delta="hello"),
                _completed_event(input_tokens=1234, output_tokens=567),
            ]
        ),
    )

    # 1,234 in at $1e-6 plus 567 out at $2e-6.
    assert [fields["cost"] for _, fields in recorded if "cost" in fields] == [
        pytest.approx(0.002368)
    ]
    footer_line = result.splitlines()[-1]
    assert TEST_LLM_MODEL in footer_line
    assert "high" in footer_line
    assert "$" in footer_line
    assert USAGE_FOOTER_RE.sub("", result) == "hello"
    assert message.replies[0].content == result


@pytest.mark.parametrize(
    ("listed", "logged_cost"),
    [(TEST_LLM_MODEL, 0.0), ("another-model", None)],
    ids=["listed-free", "unlisted"],
)
async def test_streamer_footer_shows_a_cost_only_for_a_model_the_table_lists(
    monkeypatch: pytest.MonkeyPatch, listed: str, logged_cost: float | None
) -> None:
    """A model listed at zero is free and says so; one the table lacks has no cost to show."""
    rates = {listed: ModelPriceEntry(input_cost_per_token=0.0, output_cost_per_token=0.0)}
    monkeypatch.setattr("discordbot.utils.model_pricing.load_model_info", lambda: rates)
    recorded = capture_logs(monkeypatch=monkeypatch, level="info")

    result = await _stream(streamer=_streamer(message=FakeMessage()), responses=_stream_events())

    assert [fields["cost"] for _, fields in recorded if "cost" in fields] == [logged_cost]
    assert ("$" in result.splitlines()[-1]) == (logged_cost is not None)
    assert USAGE_FOOTER_RE.sub("", result) == "hello from stream"


async def test_the_hint_line_lands_on_the_reply_but_not_in_the_transcript() -> None:
    """Failure notices show as plain -# subtext on the reply and stay out of `final_answer_text()`."""
    message = as_message(fake=FakeMessage(content="在幹嘛"))
    surface = TurnSurface.for_message(message=message)
    footer = "\n\n-# model · ⬆ 1 ⬇ 1 · $0.00000000"
    reply = FakeReply()
    streamer = ResponseStreamer(
        message=message, surface=surface, reply=reply, media_delivery=hosting_off_planner()
    )
    streamer._body_text = "答案"
    streamer.stored_content = f"答案{footer}"
    streamer._usage_footer = footer

    await streamer._write_hint_line(notices=["圖片生成失敗", "圖片生成失敗", "語音生成逾時"])

    (written,) = reply.edits
    assert written == f"答案\n-# 圖片生成失敗\n-# 語音生成逾時{footer}"
    assert "⚠️" not in written
    assert "⏱️" not in written
    assert streamer.final_answer_text() == f"答案{footer}"
    assert USAGE_FOOTER_RE.sub("", written) == "答案\n-# 圖片生成失敗\n-# 語音生成逾時"


def test_citation_domain_handles_malformed_and_redirect_urls() -> None:
    """Malformed URLs return None without raising; Vertex redirects fall back to title."""
    assert _citation_domain(url="https://[unbalanced/path", title="ignored") is None
    assert _citation_domain(url="", title="ignored") is None
    assert _citation_domain(url="https://Example.COM/page", title="Page") == "example.com"
    assert (
        _citation_domain(
            url="https://vertexaisearch.cloud.google.com/grounding-api-redirect/abc",
            title="Docs.Python.ORG",
        )
        == "docs.python.org"
    )


@pytest.mark.parametrize(
    ("failure", "expected_level", "expected_trace"),
    [
        (make_forbidden(message="Missing Access", code=50001), "warn", False),
        (make_not_found(message="Unknown Message", code=10008), "info", False),
    ],
    ids=["forbidden", "not_found"],
)
async def test_land_failure_uses_report_discord_failure_policy(
    monkeypatch: pytest.MonkeyPatch, failure: Exception, expected_level: str, expected_trace: bool
) -> None:
    """`land_failure` omits traceback on 403/404 and includes `code` and `error_type`."""
    message = FakeMessage()
    reply = FakeReply()
    reply.edit_error = failure
    streamer = _streamer(message=message, reply=as_message(fake=reply))
    streamer._is_v2_reply = True
    records = capture_levels(monkeypatch=monkeypatch, levels=("info", "warn"))

    landed = await streamer.land_failure(friendly_error="err", error_type="RuntimeError")

    assert landed is False
    assert len(records) == 1
    level, _, fields = records[0]
    assert level == expected_level
    assert fields["message_id"] == message.id
    assert fields["reply_id"] == reply.id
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
async def test_edit_reply_text_drops_forbidden_trace_and_keeps_not_found_trace(
    monkeypatch: pytest.MonkeyPatch, failure: Exception, expected_trace: bool
) -> None:
    """Footnote edits drop 403 tracebacks while preserving 404 traces at `warn`."""
    message = FakeMessage()
    reply = FakeReply()
    reply.edit_error = failure
    streamer = _streamer(message=message, reply=as_message(fake=reply))
    warns = capture_logs(monkeypatch=monkeypatch, level="warn")

    landed = await streamer._edit_reply_text(
        reply=as_message(fake=reply), content="updated", failure="footnote failed"
    )

    assert landed is False
    assert len(warns) == 1
    msg, fields = warns[0]
    assert msg == "footnote failed"
    assert fields["message_id"] == message.id
    assert fields["error_type"] == type(failure).__name__
    assert "code" in fields
    assert ("_exc_info" in fields) is expected_trace


async def test_streamer_scheduled_surface_skips_live_preview_and_posts_once_on_finalize() -> None:
    """Scheduled turns consume reasoning and content deltas without live preview edits and post once."""
    message = FakeMessage(content="早安提醒")
    typed_message = as_message(fake=message)
    surface = TurnSurface.for_scheduled(
        message=typed_message,
        trigger=ScheduledTurnTrigger(
            task_id=42,
            owner_id=701,
            schedule_summary="daily at 09:00",
            scheduled_for=datetime(year=2026, month=12, day=21, hour=9, minute=0, tzinfo=UTC),
        ),
        guild_id=1,
        is_direct_message=False,
    )
    streamer = ResponseStreamer(
        message=typed_message,
        surface=surface,
        preview_interval_seconds=0.01,
        media_delivery=hosting_off_planner(),
    )

    async def _events() -> AsyncIterator[SimpleNamespace]:
        yield SimpleNamespace(
            type="response.reasoning_summary_text.delta", delta="planning reminder"
        )
        await asyncio.sleep(0.04)
        yield _text_event(delta="<@701> ")
        await asyncio.sleep(0.04)
        yield _text_event(delta="早安，記得開會")
        yield _completed_event(input_tokens=10, output_tokens=5)

    result = await _stream(
        streamer=streamer, responses=cast("AsyncIterator[ResponseStreamEvent]", _events())
    )

    assert streamer._editor is None
    assert message.replies == []
    assert len(message.channel.sent) == 1
    sent = message.channel.sent[0]
    assert sent.edits == []
    assert sent.content == result
    assert USAGE_FOOTER_RE.sub("", result) == "<@701> 早安，記得開會"
    assert streamer.first_reasoning_seconds is not None
    assert streamer.first_token_seconds is not None
    am = sent.allowed_mentions_seen[0]
    assert isinstance(am, nextcord.AllowedMentions)
    assert am.everyone is False
    assert am.roles is False
    assert am.users is True


@pytest.mark.parametrize(
    ("answer_seconds", "noticed"),
    [(SLOW_REPLY_NOTICE_SECONDS - 0.1, False), (SLOW_REPLY_NOTICE_SECONDS, True)],
    ids=["fast", "slow"],
)
async def test_a_slow_answer_explains_itself_in_the_footer_and_strips_from_history(
    answer_seconds: float, noticed: bool
) -> None:
    """The peak-hour notice sits under the usage line, beside the credit and policy lines."""
    message = FakeMessage()
    streamer = _streamer(
        message=message,
        feedback_view=ReplyFeedbackView(allow_regen=False),
        memory_lookups=MemoryCredits(named=("Tester",)),
    )
    await streamer.consume(responses=_stream_events())
    streamer._answer_seconds = answer_seconds

    result = await streamer.finalize_reply()

    footer = result.split("\n\n")[-1].splitlines()
    assert (SLOW_REPLY_NOTICE in footer) is noticed
    if noticed:
        assert footer.index(SLOW_REPLY_NOTICE) == 1
    assert footer[-1] == FEEDBACK_POLICY_NOTE
    assert message.replies[0].content == result
    assert USAGE_FOOTER_RE.sub("", result) == "hello from stream"


async def test_a_slow_answer_keeps_its_notice_on_the_last_chunk_within_the_limit() -> None:
    """A long answer that splits across V2 cards carries the slow notice on its final card under 4,000."""
    message = FakeMessage()
    streamer = _streamer(message=message, feedback_view=ReplyFeedbackView(allow_regen=False))
    await streamer.consume(
        responses=_stream_events_from(
            events=[
                _text_event(delta="x" * 4300),
                _completed_event(input_tokens=1, output_tokens=1),
            ]
        )
    )
    streamer._answer_seconds = SLOW_REPLY_NOTICE_SECONDS

    await streamer.finalize_reply()

    chain = _reply_chain(head=message.replies[0])
    assert len(chain) == 2
    assert all(
        container_text_utf16_length(
            container=cast("nextcord.components.Container", reply.components[0])
        )
        <= DISCORD_V2_TEXT_LIMIT
        for reply in chain
    )
    assert SLOW_REPLY_NOTICE not in extract_component_text(components=chain[0].components)
    assert SLOW_REPLY_NOTICE in extract_component_text(components=chain[-1].components)


async def test_streaming_sanitizes_markdown_in_preview_and_final_reply() -> None:
    """Live previews and finalized replies strip horizontal rules and fix CJK bold outside code."""
    message = FakeMessage()
    streamer = _streamer(message=message)
    raw = "第一段\n\n---\n\n這是**「重點（一）」**的說明\n```yaml\n---\n**「保留」**的程式\n```"
    expected = "第一段\n\n這是 **「重點（一）」** 的說明\n```yaml\n---\n**「保留」**的程式\n```"

    streamer._on_content_delta(delta=raw)
    assert streamer._render_preview() == expected

    streamer.reset_for_retry()
    await streamer.consume(
        responses=_stream_events_from(
            events=[_text_event(delta=raw), _completed_event(input_tokens=1, output_tokens=1)]
        )
    )
    result = await streamer.finalize_reply()

    assert USAGE_FOOTER_RE.sub("", result) == expected
    assert message.replies[0].content == result
