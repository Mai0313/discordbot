"""Per-turn state a failing turn needs that the frame it fails in cannot see.

Every entry is a `ContextVar` for the same reason: a turn's failure is caught several frames above
the code that picked a model, routed the request, or opened a reply, and nextcord runs every event
it dispatches, a message or an interaction, as its own task, which copies the context — so a write
here can never be read by another user's turn.
"""

from typing import TYPE_CHECKING, Literal
from contextvars import ContextVar

from pydantic import Field, BaseModel

if TYPE_CHECKING:
    from discordbot.cogs.gen_reply.streaming import ResponseStreamer


class TurnDiagnostics(BaseModel):
    """Per-turn progress read by the cog when a turn fails or a shutdown cuts it off."""

    route: Literal["QA", "IMAGE", "VIDEO"] | None = Field(
        default=None, description="Resolved pipeline route when routing completed before failure."
    )
    effort: str | None = Field(
        default=None, description="Resolved reasoning effort for the turn, when applicable."
    )
    backend: Literal["responses", "interactions"] | None = Field(
        default=None,
        description="Dispatched answer or media backend (`responses` or `interactions`).",
    )
    selected_tools: tuple[str, ...] | None = Field(
        default=None,
        description="Normalized QA answer tools offered on this turn, or None when unresolved or non-QA.",
    )
    answered: bool = Field(
        default=False,
        description="Whether the finished answer is already on screen, side effects still pending.",
    )


# The model this turn most recently dispatched on, so `gen_reply failed` can name it: a provider
# error rarely says which model it refused. Set only where the turn itself dispatches; a generator
# that swallows its own failure logs its own model and never reaches the reader, and None means
# the turn failed before any model was asked for anything.
dispatched_model: ContextVar[str | None] = ContextVar("gen_reply_dispatched_model", default=None)


# The turn's unfinished answer, so the pipeline's failure path can land its error on the reply
# already on screen. It holds the streamer rather than the message because what the error path
# needs is decided at failure time -- whether a reply exists at all (a mid-stream delete drops it)
# and what it is showing. Published by `ResponseStreamer.consume` for a `carries_turn_notices`
# streamer, and taken back the moment its answer is written in full.
current_answer_streamer: "ContextVar[ResponseStreamer | None]" = ContextVar(
    "gen_reply_answer_streamer", default=None
)


# Structured routing/dispatch context for the active turn, initialized by `ReplyGeneratorCogs._run_turn`
# and cleared in its `finally` block so standalone calls never leak state across turns.
turn_diagnostics: ContextVar[TurnDiagnostics | None] = ContextVar(
    "gen_reply_turn_diagnostics", default=None
)


def set_turn_diagnostics(
    route: Literal["QA", "IMAGE", "VIDEO"] | None = None,
    effort: str | None = None,
    backend: Literal["responses", "interactions"] | None = None,
    selected_tools: tuple[str, ...] | None = None,
    answered: bool = False,
) -> None:
    """Updates the given fields on the active turn's `TurnDiagnostics`, if one is bound."""
    active = turn_diagnostics.get()
    if active is None:
        return
    if route is not None:
        active.route = route
    if effort is not None:
        active.effort = effort
    if backend is not None:
        active.backend = backend
    if selected_tools is not None:
        active.selected_tools = selected_tools
    if answered:
        active.answered = True
