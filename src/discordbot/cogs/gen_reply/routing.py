"""Single-call triage for route selection, reasoning effort, and optional memory recall.

Runs on the critical path from text-only message renders without attachment uploads or history.
"""

import time
from typing import Literal, cast
import asyncio
from collections.abc import Sequence

from openai import APIError
import logfire
from nextcord import Message
from pydantic import Field, BaseModel, ConfigDict, PrivateAttr, SkipValidation, ValidationError
from openai.types.responses.response_input_param import ResponseInputParam, EasyInputMessageParam

from discordbot.typings.models import (
    ANSWER_TOOL_NAMES,
    AnswerToolName,
    RouteClassification,
    RecallRouteClassification,
)
from discordbot.typings.timeouts import TRIAGE_TIMEOUT_SECONDS
from discordbot.utils.llm_errors import llm_status_code, is_retryable_llm_error
from discordbot.cogs.gen_reply.recall import RecallCandidate, render_callable_users_block
from discordbot.cogs.gen_reply.prompts import ROUTE_RECALL_SECTION, route_prompt
from discordbot.cogs.gen_reply.toolkit import ReplyToolkit
from discordbot.cogs.gen_reply.turn_state import dispatched_model


class TriageTelemetry(BaseModel):
    """Per-turn triage metrics captured outside `RouteClassification` so its LLM schema stays pure."""

    model_config = ConfigDict(frozen=True)

    model: str | None = Field(
        default=None, description="Model name that ran the triage call, or None when unmeasured."
    )
    elapsed_seconds: float | None = Field(
        default=None, description="Elapsed seconds for the triage call, or None when unmeasured."
    )
    fallback: bool | None = Field(
        default=None,
        description=(
            "True when triage fell back to default QA on empty, parse, retryable API error, or "
            "timeout, False on normal triage."
        ),
    )
    watch_video: bool = Field(
        default=False, description="Triage `watch_video` decision for linked YouTube playback."
    )
    link_context_sources: tuple[str, ...] = Field(
        default=(), description="Sorted, deduplicated triage-selected link context sources."
    )
    recall_user_ids: tuple[str, ...] = Field(
        default=(), description="Sorted, deduplicated triage-selected oblique-recall user ids."
    )


class RouteClassifier(BaseModel):
    """Runs the triage call for one message."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    toolkit: ReplyToolkit = Field(
        ...,
        description=(
            "The reply toolkit: the proxy client the triage call dispatches on, and the model "
            "catalog that owns the triage tier."
        ),
    )
    message: SkipValidation[Message] = Field(..., description="The message being classified.")
    _last_telemetry: TriageTelemetry | None = PrivateAttr(default=None)

    @property
    def last_telemetry(self) -> TriageTelemetry | None:
        """Returns triage telemetry from the most recent completed `classify` call, if any."""
        return self._last_telemetry

    async def classify(  # noqa: PLR0913 -- carries message context, recall candidates, and slow-model defaults
        self,
        reference_messages: list[EasyInputMessageParam],
        current_message: list[EasyInputMessageParam],
        recall_candidates: dict[int, RecallCandidate],
        server_memory_block: EasyInputMessageParam | None,
        ancestor_links_block: EasyInputMessageParam | None = None,
        fallback_effort: Literal["low", "medium", "high"] | None = None,
        available_tools: Sequence[AnswerToolName] | None = None,
    ) -> RouteClassification:
        """Returns the route, effort, link-read flags, tool picks, and optional recall picks.

        Reads text-only message parts without waiting on attachment uploads. When
        `ancestor_links_block` is provided, prepends it ahead of `reference_messages` so triage
        can see matched links sitting deeper in the reply chain without widening channel history.
        When `recall_candidates` is non-empty, widens the schema to `RecallRouteClassification`
        and includes `server_memory_block` plus the candidate block to also pick obliquely
        referenced user ids.

        Args:
            reference_messages (list[EasyInputMessageParam]): Text-only render of the replied-to
                message, if any.
            current_message (list[EasyInputMessageParam]): Text-only render of the triggering
                message.
            recall_candidates (dict[int, RecallCandidate]): Optional oblique-reference candidates
                keyed by Discord user id.
            server_memory_block (EasyInputMessageParam | None): Server memory context block
                carrying the `## 成員稱呼` table, or None.
            ancestor_links_block (EasyInputMessageParam | None): Optional compact hint block
                naming matched platform links on reply-chain ancestors unseen in `reference_messages`.
            fallback_effort (Literal["low", "medium", "high"] | None): Reasoning effort used only
                when the triage call fails; defaults to the primary slow model's configured effort.
            available_tools (Sequence[AnswerToolName] | None): Built-in answer tools supported by
                the turn's QA model; defaults to the primary slow model's supported tools.
        """
        default_effort: Literal["low", "medium", "high"] = (
            fallback_effort
            if fallback_effort is not None
            else self.toolkit.runtime_models.slow_model.effort
        )
        allowed_tools: tuple[AnswerToolName, ...] = (
            tuple(tool for tool in ANSWER_TOOL_NAMES if tool in set(available_tools))
            if available_tools is not None
            else self.toolkit.runtime_models.slow_model.available_tool_names
        )
        message_list = [
            *([ancestor_links_block] if ancestor_links_block is not None else []),
            *reference_messages,
            *current_message,
        ]
        instructions = route_prompt(available_tools=allowed_tools)
        text_format: type[RouteClassification] = RouteClassification
        if recall_candidates:
            message_list = [
                *([server_memory_block] if server_memory_block is not None else []),
                *message_list,
                render_callable_users_block(allowed=recall_candidates),
            ]
            instructions += ROUTE_RECALL_SECTION
            text_format = RecallRouteClassification

        triage_model = self.toolkit.runtime_models.triage_model
        self._last_telemetry = None
        dispatched_model.set(triage_model.name)
        started = time.monotonic()
        triage_fallback = False
        try:
            with logfire.span("gen_reply route", message_id=self.message.id):
                async with asyncio.timeout(delay=TRIAGE_TIMEOUT_SECONDS):
                    responses = await self.toolkit.openai_client.responses.parse(
                        model=triage_model.name,
                        instructions=instructions,
                        input=cast("ResponseInputParam", message_list),
                        text_format=text_format,
                        reasoning=triage_model.reasoning,
                        service_tier="auto",
                        extra_headers={"x-litellm-end-user-id": self.message.author.name},
                    )
            route = responses.output_parsed
            if route is None:
                # Refusals or empty outputs parse to None without raising.
                triage_fallback = True
                logfire.warn(
                    "RouteClassification returned no parsed output; defaulting to QA",
                    message_id=self.message.id,
                    model=triage_model.name,
                )
                route = RouteClassification(
                    decision="QA", effort=default_effort, select_tools=list(allowed_tools)
                )
            else:
                normalized_tools = [
                    tool for tool in allowed_tools if tool in set(route.select_tools)
                ]
                if normalized_tools != route.select_tools:
                    route = route.model_copy(update={"select_tools": normalized_tools})
        except ValidationError as exc:
            # ValidationError covers both empty output text and schema mismatches.
            triage_fallback = True
            logfire.warn(
                "RouteClassification parse failed; defaulting to QA",
                message_id=self.message.id,
                model=triage_model.name,
                _exc_info=exc,
            )
            route = RouteClassification(
                decision="QA", effort=default_effort, select_tools=list(allowed_tools)
            )
        except TimeoutError as exc:
            triage_fallback = True
            logfire.warn(
                "RouteClassification timed out; defaulting to QA",
                message_id=self.message.id,
                model=triage_model.name,
                timeout_seconds=TRIAGE_TIMEOUT_SECONDS,
                _exc_info=exc,
            )
            route = RouteClassification(
                decision="QA", effort=default_effort, select_tools=list(allowed_tools)
            )
        except APIError as exc:
            # Retryable provider errors degrade to QA; non-retryable errors propagate.
            if not is_retryable_llm_error(exc=exc):
                raise
            triage_fallback = True
            logfire.warn(
                "RouteClassification call failed; defaulting to QA",
                message_id=self.message.id,
                model=triage_model.name,
                status_code=llm_status_code(exc=exc),
                error_type=type(exc).__name__,
                _exc_info=exc,
            )
            route = RouteClassification(
                decision="QA", effort=default_effort, select_tools=list(allowed_tools)
            )
        # Release triage attribution once routing finishes so post-route pre-dispatch failures report None.
        dispatched_model.set(None)
        elapsed_seconds = time.monotonic() - started
        recall_user_ids = (
            route.recall_user_ids if isinstance(route, RecallRouteClassification) else []
        )
        self._last_telemetry = TriageTelemetry(
            model=triage_model.name,
            elapsed_seconds=elapsed_seconds,
            fallback=triage_fallback,
            watch_video=route.watch_video,
            link_context_sources=tuple(sorted(dict.fromkeys(route.link_context_sources))),
            recall_user_ids=tuple(sorted(dict.fromkeys(recall_user_ids))),
        )
        # Log elapsed_seconds explicitly; logfire's console exporter prints no span duration.
        logfire.info(
            "gen_reply route done",
            elapsed_seconds=elapsed_seconds,
            model=triage_model.name,
            decision=route.decision,
            effort=route.effort,
            select_tools=list(route.select_tools),
            link_context_sources=route.link_context_sources,
            watch_video=route.watch_video,
            recall_candidates=len(recall_candidates),
            recall_user_ids=recall_user_ids,
            message_id=self.message.id,
        )
        return route
