"""Live reasoning preview for a running deep-research interaction.

Edits the research thread's opening status message on a fixed interval with a Components V2
progress `Container` holding elapsed time and a windowed tail of quoted `> -#` thought-summary
lines (falling back to legacy plain-text edits when resuming a pre-V2 status message). Consumes
an already-opened Interactions SSE stream without managing the SDK client, interaction ID,
reconnect loop, or final report delivery (`agent.py` and `delivery.py`).
"""

import time
from typing import TYPE_CHECKING, cast
from collections.abc import Sequence, AsyncIterator

import logfire
from nextcord import Message, NotFound, Forbidden, AllowedMentions
from pydantic import Field, BaseModel, ConfigDict, PrivateAttr, SkipValidation
from nextcord.utils import escape_mentions
from nextcord.components import Component, Container, Separator, TextDisplay, SeparatorSpacingSize

from discordbot.typings.colors import DISCORD_RED, NEUTRAL_BLUE, DISCORD_GREEN
from discordbot.utils.logged_ui import LoggedView
from discordbot.utils.discord_embeds import DISCORD_MESSAGE_LIMIT
from discordbot.utils.discord_errors import report_discord_failure
from discordbot.utils.preview_editor import CadencePreviewEditor

if TYPE_CHECKING:
    from nextcord import Thread
    from google.genai.interactions import InteractionSSEEvent
    from nextcord.types.components import ActionRow as ActionRowPayload

# Legacy prefix matched by restart resume on pre-V2 plain-text status messages.
RESEARCHING_PREFIX = "-# Researching..."
# V2 heading prefix matched by restart resume on Components V2 progress cards.
V2_RESEARCHING_HEADING = "### 🔬 深度研究進行中"
# Discord hard cap across all TextDisplay components in a single Components V2 message.
DISCORD_V2_TEXT_LIMIT = 4000
_PROGRESS_THOUGHT_BUDGET = 1500
_DEFAULT_THOUGHT_PLACEHOLDER = "> -# 正在啟動研究並整理檢索方向..."


class StaticV2View(LoggedView):
    """Non-interactive Components V2 carrier for `Messageable.send` and `Message.edit`.

    `nextcord 3.2.0` accepts `components=` only on interactions and webhooks; channel/thread
    sends and message edits serialize raw component payloads exclusively through
    `View.to_components`. Setting `timeout=None` and `prevent_update=False` keeps static V2 cards
    out of nextcord's `ViewStore` while still satisfying `LoggedView` guards.
    """

    def __init__(self, components: Sequence[Component]) -> None:
        """Initializes the carrier with top-level Components V2 items.

        Args:
            components (Sequence[Component]): Top-level V2 components to serialize.
        """
        super().__init__(timeout=None, prevent_update=False)
        self.v2_components: tuple[Component, ...] = tuple(components)

    def to_components(self) -> "list[ActionRowPayload]":
        """Serializes held V2 components to Discord API payload dictionaries."""
        # nextcord's base View signature narrows to ActionRowPayload even though Discord accepts
        # any top-level ComponentPayload when MessageFlags.is_components_v2 is set.
        return cast("list[ActionRowPayload]", [item.to_dict() for item in self.v2_components])


def is_v2_message(message: Message) -> bool:
    """Returns whether `message` carries the `IS_COMPONENTS_V2` message flag.

    Args:
        message (Message): Discord message to inspect.
    """
    flags = getattr(message, "flags", None)
    return bool(getattr(flags, "is_components_v2", False))


def extract_first_v2_text(message: Message) -> str:
    """Returns the first `TextDisplay` content nested in `message.components`, or `""`."""
    queue: list[object] = list(getattr(message, "components", None) or ())
    while queue:
        item = queue.pop(0)
        if isinstance(item, TextDisplay):
            return item.content
        children = getattr(item, "components", None)
        if isinstance(children, Sequence) and not isinstance(children, (str, bytes)):
            queue[:0] = list(children)
    return ""


def is_research_status_message(message: Message) -> bool:
    """Returns whether `message` is an in-progress research status (V2 card or legacy text).

    Args:
        message (Message): Bot-authored message from thread history.
    """
    if is_v2_message(message=message):
        return extract_first_v2_text(message=message).startswith(V2_RESEARCHING_HEADING)
    return message.content.startswith(RESEARCHING_PREFIX)


def _window_lines(lines: list[str], budget: int) -> list[str]:
    """Returns the newest suffix of `lines` whose newline-joined length fits within `budget`."""
    kept: list[str] = []
    remaining = budget
    for line in reversed(lines):
        cost = len(line) + (1 if kept else 0)
        if remaining - cost < 0:
            break
        kept.append(line)
        remaining -= cost
    kept.reverse()
    return kept


def build_progress_container(
    label: str, elapsed_seconds: int = 0, reasoning: str = "", interval_seconds: float = 3.0
) -> Container:
    """Builds the Components V2 live progress `Container` for an in-flight research run.

    Args:
        label (str): Agent label shown in the heading (e.g. `"Antigravity"`).
        elapsed_seconds (int): Whole elapsed seconds since the run started.
        reasoning (str): Accumulated thought-summary text; only a windowed tail is rendered.
        interval_seconds (float): Preview edit interval displayed in the status subtext.
    """
    mins, secs = divmod(max(0, elapsed_seconds), 60)
    interval_label = f"{interval_seconds:g}"
    header = (
        f"{V2_RESEARCHING_HEADING} · {label}\n"
        f"-# 已耗時 {mins}m{secs:02d}s · 每 {interval_label} 秒更新思考摘要, 完成後自動標記發起人"
    )
    thought_block = _DEFAULT_THOUGHT_PLACEHOLDER
    if reasoning:
        tail = escape_mentions(reasoning[-1500:])
        lines = [f"> -# {line}" for line in tail.splitlines() if line.strip()]
        budget = min(_PROGRESS_THOUGHT_BUDGET, DISCORD_V2_TEXT_LIMIT - len(header))
        kept = _window_lines(lines=lines, budget=budget)
        if kept:
            thought_block = "\n".join(kept)
    return Container(
        accent_color=NEUTRAL_BLUE,
        components=[
            TextDisplay(content=header),
            Separator(divider=True, spacing=SeparatorSpacingSize.small),
            TextDisplay(content=thought_block),
        ],
    )


def _build_terminal_status_container(label: str, failed: bool) -> Container:
    """Builds a compact V2 terminal status card used only if deleting the progress card fails."""
    if failed:
        return Container(
            accent_color=DISCORD_RED,
            components=[
                TextDisplay(
                    content=f"### ❌ 深度研究已終止 · {label}\n-# Research failed ({label})"
                )
            ],
        )
    return Container(
        accent_color=DISCORD_GREEN,
        components=[
            TextDisplay(
                content=f"### 🔬 深度研究已完成 · {label}\n-# Research completed ({label})"
            )
        ],
    )


async def dismiss_status_message(
    status: Message | None, thread: "Thread", label: str, failed: bool = False
) -> None:
    """Removes the temporary progress status message, falling back to a same-format edit on 5xx.

    Deleting handles both V2 progress cards and pre-restart legacy plain-text status messages
    uniformly without crossing Discord's V2/non-V2 edit barrier. If deletion fails transiently,
    falls back to editing in the message's own format so nothing remains stuck in progress.

    Args:
        status (Message | None): Opening status message to clear, if any.
        thread (Thread): Research thread owning `status`.
        label (str): Agent label used in the fallback terminal status text.
        failed (bool): Whether the research run ended in failure rather than completion.
    """
    if status is None:
        return
    try:
        await status.delete()
        return
    except NotFound:
        # Inert cleanup: the status message or thread is already gone.
        return
    except Forbidden as exc:
        report_discord_failure(
            error=exc,
            not_found_message="failed to delete research status message",
            forbidden_message="research thread refused status cleanup",
            other_message="failed to delete research status message",
            thread_id=thread.id,
        )
        return
    except Exception as exc:
        # Broad: a transient failure deleting the progress card falls back to editing it in place.
        report_discord_failure(
            error=exc,
            not_found_message="failed to delete research status message",
            not_found_level="warn",
            not_found_exc_info=True,
            forbidden_message="research thread refused status cleanup",
            other_message="failed to delete research status message",
            thread_id=thread.id,
        )
    try:
        if is_v2_message(message=status):
            container = _build_terminal_status_container(label=label, failed=failed)
            await status.edit(
                view=StaticV2View(components=[container]), allowed_mentions=AllowedMentions.none()
            )
        else:
            terminal_text = (
                f"-# Research failed ({label})" if failed else f"-# Research completed ({label})"
            )
            await status.edit(content=terminal_text, allowed_mentions=AllowedMentions.none())
    except Exception as exc:
        # Broad: best-effort fallback edit must not block run cleanup or phase release.
        report_discord_failure(
            error=exc,
            not_found_message="failed to edit research status message",
            not_found_level="warn",
            not_found_exc_info=True,
            forbidden_message="research thread refused the status edit",
            other_message="failed to edit research status message",
            thread_id=thread.id,
        )


class ResearchProgressStreamer(BaseModel):
    """Renders a running research interaction's reasoning onto its status message.

    Accumulates `thought_summary` deltas from `stream(events=...)` while a background cadence
    task edits `status` as a Components V2 progress `Container` (or legacy plain-text lines when
    resuming a pre-V2 status message), ignoring report text, images, and tool steps.
    """

    model_config = ConfigDict(arbitrary_types_allowed=True)

    status: SkipValidation[Message | None] = Field(
        ..., description="Opening status message edited in place; None disables the live view."
    )
    label: str = Field(
        ..., description="Agent label shown in the header; the cog passes its `RESEARCH_LABEL`."
    )
    reasoning: str = Field(
        default="", description="Accumulated thought-summary text; only a windowed tail is shown."
    )
    preview_interval_seconds: float = Field(
        default=3.0,
        description=(
            "Cadence of the editor's Discord edits; research runs for minutes, so a coarse "
            "interval keeps the single message well under Discord's edit rate limit."
        ),
    )
    started_at: float = Field(
        default_factory=time.monotonic,
        description="Monotonic start time, for the elapsed timer in the header.",
    )
    _editor: CadencePreviewEditor | None = PrivateAttr(default=None)
    _displayed: str = PrivateAttr(default="")

    def _feed(self, event: "InteractionSSEEvent") -> None:
        """Appends `thought_summary` delta text from `event` and starts the editor if needed."""
        if event.event_type != "step.delta":
            return
        delta = event.delta
        if delta.type != "thought_summary":
            return
        text = getattr(delta.content, "text", "") if delta.content is not None else ""
        if text:
            self.reasoning += text
            editor = self._preview_editor()
            if editor is not None:
                editor.start()

    def _render_v2_preview(self) -> tuple[Container, str]:
        """Returns the V2 progress `Container` and its deduplication snapshot key."""
        elapsed = int(time.monotonic() - self.started_at)
        container = build_progress_container(
            label=self.label,
            elapsed_seconds=elapsed,
            reasoning=self.reasoning,
            interval_seconds=self.preview_interval_seconds,
        )
        snapshot = "\n".join(
            child.content for child in container.components if isinstance(child, TextDisplay)
        )
        return container, snapshot

    def _render_legacy_preview(self) -> str:
        """Returns the legacy plain-text preview for pre-V2 status messages resumed after restart."""
        elapsed = int(time.monotonic() - self.started_at)
        mins, secs = divmod(max(0, elapsed), 60)
        header = f"{RESEARCHING_PREFIX} ({self.label}, {mins}m{secs:02d}s)"
        if not self.reasoning:
            return header
        tail = escape_mentions(self.reasoning[-1500:])
        lines = [f"-# {line}" for line in tail.splitlines() if line.strip()]
        kept = _window_lines(lines=lines, budget=DISCORD_MESSAGE_LIMIT - len(header) - 1)
        if not kept:
            return header
        return "\n".join([header, *kept])

    async def _write_preview_snapshot(self) -> None:
        """Writes the latest preview to the status message, skipping unchanged snapshots."""
        if self.status is None:
            return
        if is_v2_message(message=self.status):
            container, snapshot = self._render_v2_preview()
            if snapshot == self._displayed:
                return
            await self.status.edit(
                view=StaticV2View(components=[container]), allowed_mentions=AllowedMentions.none()
            )
            self._displayed = snapshot
            return
        preview = self._render_legacy_preview()
        if preview == self._displayed:
            return
        await self.status.edit(content=preview, allowed_mentions=AllowedMentions.none())
        self._displayed = preview

    def _preview_editor(self) -> CadencePreviewEditor | None:
        """Returns the cadence editor for `status`, or None when live preview is disabled."""
        if self.status is None:
            return None
        if self._editor is None:
            self._editor = CadencePreviewEditor(
                write_snapshot=self._write_preview_snapshot,
                interval_seconds=self.preview_interval_seconds,
                message_id=self.status.id,
                deleted_log="research status message deleted; stopping preview edits",
                forbidden_log="research thread refused the preview edit; stopping preview edits",
                error_log="research preview edit failed; continuing the run",
                crash_log="research preview editor ended with an error",
            )
        return self._editor

    async def stream(self, events: AsyncIterator["InteractionSSEEvent"]) -> None:
        """Paints reasoning onto `status` until `events` ends, stopping the editor in `finally`.

        Args:
            events (AsyncIterator[InteractionSSEEvent]): Stream of interaction SSE events.
        """
        editor = self._preview_editor()
        if editor is not None:
            editor.start()
        try:
            async for event in events:
                self._feed(event=event)
        finally:
            if self._editor is not None:
                await self._editor.stop()
        logfire.debug("research progress stream ended", reasoning_chars=len(self.reasoning))
