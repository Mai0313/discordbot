"""Tests for the triage call that picks a reply's route."""

from __future__ import annotations

import asyncio

import httpx2
from openai import APIError, APITimeoutError, BadRequestError
import pytest
from pydantic import ValidationError

from discordbot.typings.models import RouteClassification, RecallRouteClassification
from discordbot.cogs.gen_reply.recall import (
    RecallCandidate,
    render_server_memory_block,
    render_callable_users_block,
)
from discordbot.services.memory.store import user_scope
from discordbot.cogs.gen_reply.prompts import ROUTE_RECALL_SECTION, route_prompt
from discordbot.cogs.gen_reply.references import AncestorLinkHint, render_ancestor_links_block
from discordbot.cogs.gen_reply.turn_state import dispatched_model

from tests.helpers.casting import as_message
from tests.helpers.llm_input import (
    request_input,
    extract_callable_user_ids,
    extract_user_memory_blocks,
)
from tests.helpers.reply_fakes import (
    _ROUTE_CURRENT,
    _ROUTE_REFERENCE,
    FakeAuthor,
    FakeMessage,
    FakeAttachment,
    _cog,
    _route,
    _recorded,
    _seed_fact,
    _classifier,
    _seed_alias,
    _text_event,
    _run_pipeline,
    _completed_event,
)
from tests.helpers.logfire_capture import capture_logs


@pytest.mark.usefixtures("no_memory_review")
async def test_an_unparseable_route_keeps_the_author_memory_and_drops_only_the_picks(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A triage answer outside its schema loses the optional pick, never the turn."""
    cog = _cog()
    _seed_fact(scope=user_scope(user_id=1), text="甲")
    _seed_fact(scope=user_scope(user_id=42), text="不該注入的第三人")
    _seed_alias(subject_id=42, text="Boss(社群暱稱:李董)")

    with pytest.raises(ValidationError) as invalid:
        RecallRouteClassification.model_validate(obj={"decision": "QA", "recall_user_ids": 42})

    async def reject(**kwargs: object) -> object:
        """Fails the way `responses.parse` does on a reply outside the schema."""
        del kwargs
        raise invalid.value

    monkeypatch.setattr(_recorded(cog).responses, "parse", reject)

    _recorded(cog).responses.stream_queue = [
        [_text_event(delta="照常回答"), _completed_event(input_tokens=5, output_tokens=6)]
    ]

    message = FakeMessage(content="<@999> 李董在嗎", author=FakeAuthor(user_id=1))
    await _run_pipeline(cog=cog, message=message)

    # The answer request still ran with the deterministic memory only.
    assert (message.replies[0].content or "").startswith("照常回答")
    answer = request_input(responses=_recorded(cog).responses)
    assert "甲" in (extract_user_memory_blocks(request=answer).get(1) or "")
    assert 42 not in extract_user_memory_blocks(request=answer)


async def test_route_classify_carries_decision_and_defaults_qa(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The route classifies the reply mode and grades effort; unparsed output falls back to QA."""
    cog = _cog()
    _recorded(cog).responses.output_parsed = RouteClassification(
        decision="IMAGE", link_context_sources=["threads", "bilibili"], effort="low"
    )
    message = FakeMessage(content="draw a cat", author=FakeAuthor(user_id=1))
    routed = await _route(cog=cog, message=message)
    assert routed.decision == "IMAGE"
    assert routed.link_context_sources == ["threads", "bilibili"]
    assert routed.effort == "low"

    warned = capture_logs(monkeypatch=monkeypatch, level="warn")
    _recorded(cog).responses.output_parsed = None
    fallback = await _route(cog=cog, message=message)
    assert fallback.decision == "QA"
    assert fallback.link_context_sources == []
    assert fallback.effort == cog.toolkit.runtime_models.slow_model.effort
    assert fallback.select_tools == list(
        cog.toolkit.runtime_models.slow_model.available_tool_names
    )
    # Nothing raised, so this record is the only trace that the route was never read.
    assert [fields["message_id"] for _, fields in warned] == [message.id]


async def test_route_grades_effort_even_on_what_it_cannot_read() -> None:
    """An attachment or a URL is graded by the model, not settled in code."""
    cog = _cog()
    _recorded(cog).responses.output_parsed = RouteClassification(decision="QA", effort="low")

    with_attachment = FakeMessage(content="how do I fix this", author=FakeAuthor(user_id=1))
    with_attachment.attachments = [FakeAttachment(filename="shot.png", content_type="image/png")]
    assert (await _route(cog=cog, message=with_attachment)).effort == "low"

    with_url = FakeMessage(content="這篇 https://example.test/post", author=FakeAuthor(user_id=1))
    assert (await _route(cog=cog, message=with_url)).effort == "low"

    # Both reached the model: a code-decided "high" for these would grade a sticker-only
    # reaction as if it hid something to read, and buys nothing the prompt does not already
    # deliver on its own.
    assert len(_recorded(cog).responses.parse_models) == 2


_ROUTE_SERVER_MEMORY = render_server_memory_block(
    memory="## 成員稱呼\n* Boss(社群暱稱:李董)[id: 42]"
)


async def test_the_route_reads_neither_memory_block_without_candidates(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """With nothing to pick from, the route asks the plain question over the messages alone.

    The server memory is handed in on every turn that has one, and must still stay out: only a
    candidate block gives the route a reason to read it. Its log record shows no picks.
    """
    logged = capture_logs(monkeypatch=monkeypatch, level="info")
    cog = _cog()
    # Staged with picks, which the plain schema has no field for.
    _recorded(cog).responses.output_parsed = RecallRouteClassification(
        decision="QA", effort="low", recall_user_ids=["42"]
    )

    route = await _classifier(cog=cog, message=as_message(fake=FakeMessage())).classify(
        reference_messages=_ROUTE_REFERENCE,
        current_message=_ROUTE_CURRENT,
        recall_candidates={},
        server_memory_block=_ROUTE_SERVER_MEMORY,
    )

    responses = _recorded(cog).responses
    assert responses.parse_text_formats == [RouteClassification]
    assert responses.parse_instructions == [route_prompt()]
    assert responses.parse_inputs == [[*_ROUTE_REFERENCE, *_ROUTE_CURRENT]]
    assert type(route) is RouteClassification
    assert route.effort == "low"
    assert [
        fields["recall_user_ids"] for msg, fields in logged if msg == "gen_reply route done"
    ] == [[]]


async def test_the_route_reads_the_server_memory_first_and_the_candidates_last(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Offered candidates, the route reads the table first and decides against the block last.

    Its log record shows which members it picked.
    """
    logged = capture_logs(monkeypatch=monkeypatch, level="info")
    cog = _cog()
    _recorded(cog).responses.output_parsed = RecallRouteClassification(
        decision="QA", effort="low", recall_user_ids=["42"]
    )
    candidates = {
        42: RecallCandidate(prompt_label="Boss(社群暱稱:李董)"),
        43: RecallCandidate(prompt_label="Bob(社群暱稱:阿伯)"),
    }
    classifier = _classifier(cog=cog, message=as_message(fake=FakeMessage()))

    route = await classifier.classify(
        reference_messages=_ROUTE_REFERENCE,
        current_message=_ROUTE_CURRENT,
        recall_candidates=candidates,
        server_memory_block=_ROUTE_SERVER_MEMORY,
    )
    # A guild with a candidate but no server memory of its own has no block to lead with.
    await classifier.classify(
        reference_messages=_ROUTE_REFERENCE,
        current_message=_ROUTE_CURRENT,
        recall_candidates=candidates,
        server_memory_block=None,
    )

    responses = _recorded(cog).responses
    assert responses.parse_text_formats == [RecallRouteClassification] * 2
    assert responses.parse_instructions == [route_prompt() + ROUTE_RECALL_SECTION] * 2
    candidate_block = render_callable_users_block(allowed=candidates)
    assert responses.parse_inputs == [
        [_ROUTE_SERVER_MEMORY, *_ROUTE_REFERENCE, *_ROUTE_CURRENT, candidate_block],
        [*_ROUTE_REFERENCE, *_ROUTE_CURRENT, candidate_block],
    ]
    assert extract_callable_user_ids(request=[candidate_block]) == {42, 43}
    assert isinstance(route, RecallRouteClassification)
    assert route.recall_user_ids == ["42"]
    assert route.effort == "low"
    assert [
        fields["recall_user_ids"] for msg, fields in logged if msg == "gen_reply route done"
    ] == [["42"], ["42"]]


async def test_route_places_ancestor_links_block_before_reference_messages() -> None:
    """When present, `ancestor_links_block` precedes reference/current (and sits after server memory)."""
    cog = _cog()
    classifier = _classifier(cog=cog, message=as_message(fake=FakeMessage()))
    hint_block = render_ancestor_links_block(
        hints=[
            AncestorLinkHint(
                source="bilibili", hop=2, url="https://www.bilibili.com/video/BV1xx411c7mD"
            )
        ]
    )
    assert hint_block is not None

    await classifier.classify(
        reference_messages=_ROUTE_REFERENCE,
        current_message=_ROUTE_CURRENT,
        recall_candidates={},
        server_memory_block=_ROUTE_SERVER_MEMORY,
        ancestor_links_block=hint_block,
    )
    candidates = {42: RecallCandidate(prompt_label="Boss(社群暱稱:李董)")}
    await classifier.classify(
        reference_messages=_ROUTE_REFERENCE,
        current_message=_ROUTE_CURRENT,
        recall_candidates=candidates,
        server_memory_block=_ROUTE_SERVER_MEMORY,
        ancestor_links_block=hint_block,
    )

    candidate_block = render_callable_users_block(allowed=candidates)
    assert _recorded(cog).responses.parse_inputs == [
        [hint_block, *_ROUTE_REFERENCE, *_ROUTE_CURRENT],
        [_ROUTE_SERVER_MEMORY, hint_block, *_ROUTE_REFERENCE, *_ROUTE_CURRENT, candidate_block],
    ]


async def test_an_unparseable_route_falls_back_to_plain_qa_with_configured_fallback_effort(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A triage answer that fails its schema loses the picks and uses the candidate fallback effort."""
    cog = _cog()
    with pytest.raises(ValidationError) as invalid:
        RecallRouteClassification.model_validate(obj={"decision": "SING"})

    async def reject(**kwargs: object) -> object:
        """Fails the way `responses.parse` does on a reply outside the schema."""
        del kwargs
        raise invalid.value

    monkeypatch.setattr(_recorded(cog).responses, "parse", reject)

    route = await _classifier(cog=cog, message=as_message(fake=FakeMessage())).classify(
        reference_messages=_ROUTE_REFERENCE,
        current_message=_ROUTE_CURRENT,
        recall_candidates={42: RecallCandidate(prompt_label="Boss(社群暱稱:李董)")},
        server_memory_block=_ROUTE_SERVER_MEMORY,
    )

    assert type(route) is RouteClassification
    assert route == RouteClassification(
        decision="QA",
        effort=cog.toolkit.runtime_models.slow_model.effort,
        select_tools=list(cog.toolkit.runtime_models.slow_model.available_tool_names),
    )

    explicit = await _classifier(cog=cog, message=as_message(fake=FakeMessage())).classify(
        reference_messages=_ROUTE_REFERENCE,
        current_message=_ROUTE_CURRENT,
        recall_candidates={},
        server_memory_block=None,
        fallback_effort="medium",
        available_tools=("web_search",),
    )
    assert explicit == RouteClassification(
        decision="QA", effort="medium", select_tools=["web_search"]
    )


async def test_a_transient_route_failure_falls_back_but_a_refusal_still_raises(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A provider outage on the triage call costs the route, not the reply.

    The same plain fallback QA as an answer outside the schema. A refusal keeps raising, so a
    defect in the request is not buried under a turn that looks routed.
    """
    cog = _cog()
    request = httpx2.Request(method="POST", url="http://proxy/v1/responses")
    failures: list[Exception] = [
        APIError(message="high demand", request=request, body={"code": "503"}),
        APITimeoutError(request=request),
        BadRequestError(
            "no", response=httpx2.Response(status_code=400, request=request, json={}), body=None
        ),
    ]

    async def fail(**kwargs: object) -> object:
        """Fails the way `responses.parse` does when the provider does."""
        del kwargs
        raise failures.pop(0)

    monkeypatch.setattr(_recorded(cog).responses, "parse", fail)
    classifier = _classifier(cog=cog, message=as_message(fake=FakeMessage()))

    async def classify() -> RouteClassification:
        """One route call on the candidate shape, which the fallback must also drop."""
        return await classifier.classify(
            reference_messages=_ROUTE_REFERENCE,
            current_message=_ROUTE_CURRENT,
            recall_candidates={42: RecallCandidate(prompt_label="Boss(社群暱稱:李董)")},
            server_memory_block=_ROUTE_SERVER_MEMORY,
            fallback_effort="medium",
        )

    for _ in range(2):
        route = await classify()
        assert type(route) is RouteClassification
        assert route == RouteClassification(
            decision="QA",
            effort="medium",
            select_tools=list(cog.toolkit.runtime_models.slow_model.available_tool_names),
        )
    with pytest.raises(BadRequestError):
        await classify()


async def test_a_stalled_route_falls_back_to_plain_qa_once_its_deadline_passes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A triage call past its deadline costs the route, not the turn; one within it is kept."""
    monkeypatch.setattr("discordbot.cogs.gen_reply.routing.TRIAGE_TIMEOUT_SECONDS", 0.05)
    warned = capture_logs(monkeypatch=monkeypatch, level="warn")
    cog = _cog()
    responses = _recorded(cog).responses
    responses.output_parsed = RouteClassification(decision="IMAGE", effort="low")
    classifier = _classifier(cog=cog, message=as_message(fake=FakeMessage()))

    async def classify() -> RouteClassification:
        """One plain route call with an explicit fallback effort and tool set."""
        return await classifier.classify(
            reference_messages=_ROUTE_REFERENCE,
            current_message=_ROUTE_CURRENT,
            recall_candidates={},
            server_memory_block=None,
            fallback_effort="high",
            available_tools=("web_search",),
        )

    assert await classify() == RouteClassification(decision="IMAGE", effort="low")
    assert classifier.last_telemetry is not None
    assert classifier.last_telemetry.fallback is False
    assert warned == []

    async def stall(**kwargs: object) -> object:
        """Hangs far past the deadline the way a stalled backend does."""
        del kwargs
        await asyncio.sleep(10)
        return None

    monkeypatch.setattr(responses, "parse", stall)
    assert await classify() == RouteClassification(
        decision="QA", effort="high", select_tools=["web_search"]
    )
    assert classifier.last_telemetry is not None
    assert classifier.last_telemetry.fallback is True
    assert dispatched_model.get() is None
    assert [fields["timeout_seconds"] for _, fields in warned] == [0.05]


async def test_route_normalizes_and_logs_selected_tools_for_offered_subset(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`RouteClassifier.classify` prompts only `available_tools`, normalizes picks, and logs them."""
    logged = capture_logs(monkeypatch=monkeypatch, level="info")
    cog = _cog()
    _recorded(cog).responses.output_parsed = RouteClassification(
        decision="QA", effort="medium", select_tools=["url_fetch", "web_search", "web_search"]
    )
    classifier = _classifier(cog=cog, message=as_message(fake=FakeMessage()))

    full = await classifier.classify(
        reference_messages=_ROUTE_REFERENCE,
        current_message=_ROUTE_CURRENT,
        recall_candidates={},
        server_memory_block=None,
        available_tools=("web_search", "url_fetch"),
    )
    search_only = await classifier.classify(
        reference_messages=_ROUTE_REFERENCE,
        current_message=_ROUTE_CURRENT,
        recall_candidates={},
        server_memory_block=None,
        available_tools=("web_search",),
    )

    assert full.select_tools == ["web_search", "url_fetch"]
    assert search_only.select_tools == ["web_search"]
    assert _recorded(cog).responses.parse_instructions == [
        route_prompt(available_tools=("web_search", "url_fetch")),
        route_prompt(available_tools=("web_search",)),
    ]
    assert [fields["select_tools"] for msg, fields in logged if msg == "gen_reply route done"] == [
        ["web_search", "url_fetch"],
        ["web_search"],
    ]


async def test_route_input_excludes_attachment_payloads() -> None:
    """The route request sees an attachment marker instead of the file payload."""
    cog = _cog()
    message = FakeMessage(content="<@999> see", author=FakeAuthor(user_id=1))
    message.attachments = [FakeAttachment(filename="note.txt", content_type="text/plain")]

    await _route(cog=cog, message=message)

    rendered = str(_recorded(cog).responses.parse_inputs[-1])
    assert "input_file" not in rendered
    assert "[attachment: file]" in rendered


async def test_route_classifier_records_triage_telemetry_for_normal_and_fallback_paths(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`last_telemetry` tracks model, elapsed time, fallback flag, and normalized route picks."""
    cog = _cog()
    triage_model = cog.toolkit.runtime_models.triage_model.name
    _recorded(cog).responses.output_parsed = RecallRouteClassification(
        decision="QA",
        effort="medium",
        watch_video=True,
        link_context_sources=["twitter", "threads", "twitter"],
        recall_user_ids=["99", "42", "99"],
        select_tools=["web_search"],
    )
    classifier = _classifier(cog=cog, message=as_message(fake=FakeMessage()))

    await classifier.classify(
        reference_messages=_ROUTE_REFERENCE,
        current_message=_ROUTE_CURRENT,
        recall_candidates={42: RecallCandidate(prompt_label="Boss")},
        server_memory_block=_ROUTE_SERVER_MEMORY,
    )
    normal = classifier.last_telemetry
    assert normal is not None
    assert dispatched_model.get() is None
    assert normal.model == triage_model
    assert normal.elapsed_seconds is not None
    assert normal.elapsed_seconds >= 0
    assert normal.fallback is False
    assert normal.watch_video is True
    assert normal.link_context_sources == ("threads", "twitter")
    assert normal.recall_user_ids == ("42", "99")

    # Empty parse output -> fallback=True and dispatched_model cleared.
    _recorded(cog).responses.output_parsed = None
    await classifier.classify(
        reference_messages=_ROUTE_REFERENCE,
        current_message=_ROUTE_CURRENT,
        recall_candidates={},
        server_memory_block=None,
    )
    empty_fallback = classifier.last_telemetry
    assert empty_fallback is not None
    assert dispatched_model.get() is None
    assert empty_fallback.model == triage_model
    assert empty_fallback.fallback is True
    assert empty_fallback.watch_video is False
    assert empty_fallback.link_context_sources == ()
    assert empty_fallback.recall_user_ids == ()

    # Retryable API error -> fallback=True + cleared; non-retryable -> raises keeping triage_model.
    request = httpx2.Request(method="POST", url="http://proxy/v1/responses")
    errors: list[Exception] = [
        APIError(message="overloaded", request=request, body={"code": "503"}),
        BadRequestError(
            "bad", response=httpx2.Response(status_code=400, request=request, json={}), body=None
        ),
    ]

    async def failing_parse(**kwargs: object) -> object:
        del kwargs
        raise errors.pop(0)

    monkeypatch.setattr(_recorded(cog).responses, "parse", failing_parse)
    await classifier.classify(
        reference_messages=_ROUTE_REFERENCE,
        current_message=_ROUTE_CURRENT,
        recall_candidates={},
        server_memory_block=None,
    )
    assert classifier.last_telemetry is not None
    assert classifier.last_telemetry.fallback is True
    assert dispatched_model.get() is None

    try:
        with pytest.raises(BadRequestError):
            await classifier.classify(
                reference_messages=_ROUTE_REFERENCE,
                current_message=_ROUTE_CURRENT,
                recall_candidates={},
                server_memory_block=None,
            )
        assert classifier.last_telemetry is None
        assert dispatched_model.get() == triage_model
    finally:
        dispatched_model.set(None)
