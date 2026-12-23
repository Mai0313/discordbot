"""Tests for the `/memory` Components V2 views: pagination and the clear confirmation."""

from typing import Any, cast
from collections.abc import Callable

import pytest
from nextcord import ButtonStyle
from nextcord.ui import Button
from nextcord.ui.view import ViewStore
from nextcord.components import Button as ComponentButton
from nextcord.components import (
    Section,
    ActionRow,
    Component,
    Container,
    Separator,
    TextDisplay,
    resolve_component,
)

from discordbot.typings.colors import DISCORD_RED, NEUTRAL_BLUE, DISCORD_GREEN, DISCORD_YELLOW
from discordbot.services.memory import database as memory_db
from discordbot.cogs.memory.views import (
    MEMORY_PAGE_MAX_CHARS,
    V2_MESSAGE_TEXT_LIMIT,
    MEMORY_PAGE_MAX_BLOCKS,
    MemoryPagesView,
    MemoryClearConfirmView,
    paginate_on_lines,
    paginate_sections,
    memory_footer_text,
    build_clear_failed_container,
    build_clear_result_container,
    build_clear_cancelled_container,
)
from discordbot.utils.discord_embeds import DISCORD_V2_BYTE_LIMIT
from discordbot.services.memory.store import (
    read_tone,
    write_fact,
    cleared_since,
    count_raw_entries,
)
from discordbot.utils.discord_components import v2_tree_utf8_bytes

from tests.helpers.memory import assert_cleared_row
from tests.helpers.casting import as_interaction
from tests.helpers.user_memory import (
    USER_SCOPE,
    _stage_row,
    _memory_text,
    _stored_fact,
    _populate_every_tier,
    _fail_the_file_delete,
)
from tests.helpers.discord_mocks import FakeInteraction

_DISCORD_V2_MAX_COMPONENTS = 40


def _collect_texts(component: Component) -> list[str]:
    """Returns all `TextDisplay.content` strings under `component` in document order."""
    if isinstance(component, TextDisplay):
        return [component.content]
    if isinstance(component, Section):
        texts: list[str] = []
        for child in component.components:
            texts.extend(_collect_texts(component=child))
        return texts
    if isinstance(component, (Container, ActionRow)):
        texts = []
        for child in component.components:
            texts.extend(_collect_texts(component=child))
        return texts
    return []


def _count_components(component: Component) -> int:
    """Counts total Discord components in a V2 tree (including containers, sections, and buttons)."""
    total = 1
    if isinstance(component, Section):
        total += _count_components(component=component.accessory)
        for child in component.components:
            total += _count_components(component=child)
    elif isinstance(component, (Container, ActionRow)):
        for child in component.components:
            total += _count_components(component=child)
    return total


def _embedded_buttons(container: Container) -> list[ComponentButton]:
    """Returns all `ComponentButton` instances embedded inside `ActionRow`s of `container`."""
    buttons: list[ComponentButton] = []
    for child in container.components:
        if isinstance(child, ActionRow):
            buttons.extend(item for item in child.components if isinstance(item, ComponentButton))
    return buttons


def test_paginate_on_lines_single_page_passthrough() -> None:
    assert paginate_on_lines(text="a\nb", limit=10) == ["a\nb"]
    assert paginate_on_lines(text="", limit=10) == [""]


def test_paginate_on_lines_splits_on_line_boundaries() -> None:
    lines = [f"* 第 {index} 行的記憶內容" for index in range(50)]
    text = "\n".join(lines)
    pages = paginate_on_lines(text=text, limit=100)
    assert len(pages) > 1
    for page in pages:
        assert len(page) <= 100
    # Joining the pages back reproduces the text exactly: no line was torn.
    assert "\n".join(pages) == text


def test_paginate_on_lines_hard_splits_oversized_line() -> None:
    pages = paginate_on_lines(text="x" * 250, limit=100)
    assert [len(page) for page in pages] == [100, 100, 50]


def test_paginate_on_lines_rejects_non_positive_limit() -> None:
    with pytest.raises(ValueError, match="limit must be positive"):
        paginate_on_lines(text="x", limit=0)


async def test_paginate_sections_respects_char_and_block_budgets() -> None:
    """Packs multiple compartments per page up to `max_blocks` and splits oversized sections."""
    many_tiny = [f"# 伺服器 {index}\n- 條目" for index in range(MEMORY_PAGE_MAX_BLOCKS + 5)]
    pages = paginate_sections(sections=many_tiny)
    assert len(pages) == 2
    assert len(pages[0]) == MEMORY_PAGE_MAX_BLOCKS
    assert len(pages[1]) == 5

    view = MemoryPagesView(
        pages=pages, footer_text=memory_footer_text(pending_count=1), title="🧠 我對你的記憶"
    )
    container = view.build_container()
    assert _count_components(component=container) <= _DISCORD_V2_MAX_COMPONENTS
    assert sum(len(text) for text in _collect_texts(component=container)) <= V2_MESSAGE_TEXT_LIMIT

    with pytest.raises(ValueError, match="limit must be positive"):
        paginate_sections(sections=["x"], limit=0)
    with pytest.raises(ValueError, match="max_blocks must be positive"):
        paginate_sections(sections=["x"], max_blocks=0)


async def test_memory_pages_view_enforces_v2_limits_at_max_page_budget() -> None:
    """Even a full `MEMORY_PAGE_MAX_CHARS` page stays under Discord's 4,000-char V2 cap."""
    pages = paginate_sections(
        sections=["\n".join(f"- 記憶條目 {i} " + "內" * 70 for i in range(90))],
        limit=MEMORY_PAGE_MAX_CHARS,
    )
    assert len(pages) > 1
    view = MemoryPagesView(
        pages=pages, footer_text=memory_footer_text(pending_count=42), title="🧠 我對你的記憶"
    )
    for index in range(len(pages)):
        view.page_index = index
        container = view.build_container()
        total_chars = sum(len(text) for text in _collect_texts(component=container))
        assert total_chars <= V2_MESSAGE_TEXT_LIMIT
        assert _count_components(component=container) <= _DISCORD_V2_MAX_COMPONENTS
        assert v2_tree_utf8_bytes(components=[container]) <= DISCORD_V2_BYTE_LIMIT


async def test_v2_views_serialize_containers_and_register_dispatchable_buttons() -> None:
    """`to_components()` emits V2 `Container` payloads whose button `custom_id`s match `ViewStore`."""
    pages_view = MemoryPagesView(
        pages=[["第一區", "第二區"], ["第三區"]],
        footer_text=memory_footer_text(pending_count=0),
        title="🧠 我對你的記憶",
    )
    payload = pages_view.to_components()
    assert len(payload) == 1
    resolved = resolve_component(payload[0])
    assert isinstance(resolved, Container)
    assert resolved.accent_color == NEUTRAL_BLUE
    # Two blocks on page 1 must be separated by a `Separator` between them.
    assert sum(isinstance(child, Separator) for child in resolved.components) == 3

    buttons = _embedded_buttons(container=resolved)
    assert [button.label for button in buttons] == ["◀ 上一頁", "第 1 / 2 頁", "下一頁 ▶"]
    assert buttons[1].disabled is True

    store = ViewStore(state=cast("Any", None))
    store.add_view(pages_view, message_id=None)
    assert (2, None, cast("Button[Any]", pages_view.previous_page).custom_id) in store._views
    assert (2, None, cast("Button[Any]", pages_view.next_page).custom_id) in store._views
    # Refreshing from Discord's resolved V2 payload must never crash.
    pages_view.refresh([resolved])


async def test_memory_pages_view_navigates_and_disables_bounds() -> None:
    view = MemoryPagesView(
        pages=[["第一頁"], ["第二頁"], ["第三頁"]],
        footer_text=memory_footer_text(pending_count=1),
        title="🧠 我對你的記憶",
    )
    prev_button = cast("Button[Any]", view.previous_page)
    next_button = cast("Button[Any]", view.next_page)
    assert prev_button.disabled is True
    assert next_button.disabled is False

    interaction = FakeInteraction()
    await next_button.callback(as_interaction(fake=interaction))
    assert view.page_index == 1
    assert interaction.response.edited[-1]["view"] is view
    container = view.build_container()
    texts = _collect_texts(component=container)
    assert any("第二頁" in text for text in texts)
    assert any("第 2 / 3 頁" in text for text in texts)
    assert any(memory_footer_text(pending_count=1) in text for text in texts)
    buttons = _embedded_buttons(container=container)
    assert buttons[1].label == "第 2 / 3 頁"
    assert buttons[1].disabled is True
    assert prev_button.disabled is False

    await next_button.callback(as_interaction(fake=interaction))
    assert view.page_index == 2
    assert next_button.disabled is True

    await prev_button.callback(as_interaction(fake=interaction))
    assert view.page_index == 1
    assert any("第二頁" in text for text in _collect_texts(component=view.build_container()))


@pytest.mark.parametrize(
    "build_view",
    [
        pytest.param(
            lambda: MemoryPagesView(
                pages=[["第一頁"], ["第二頁"]],
                footer_text=memory_footer_text(pending_count=0),
                title="🧠 我對你的記憶",
            ),
            id="pages",
        ),
        pytest.param(lambda: MemoryClearConfirmView(scope=USER_SCOPE), id="clear-confirm"),
    ],
)
async def test_an_idle_memory_view_disables_its_buttons(
    build_view: Callable[[], MemoryPagesView | MemoryClearConfirmView],
) -> None:
    """An idle view goes inert, so an abandoned clear prompt is no live one-click wipe."""
    view = build_view()
    # Without a bound origin the timeout is a silent no-op.
    await view.on_timeout()

    origin = FakeInteraction()
    view.bind_origin(interaction=as_interaction(fake=origin))
    await view.on_timeout()
    edited_components = origin.edits[-1]["components"]
    assert edited_components is not None
    assert len(edited_components) == 1
    container = edited_components[0]
    assert isinstance(container, Container)
    embedded = _embedded_buttons(container=container)
    assert embedded
    assert all(button.disabled for button in embedded)
    assert all(child.disabled for child in view.children if isinstance(child, Button))


@pytest.mark.parametrize("last_button", ["previous_page", "next_page"])
async def test_a_paged_memory_view_times_out_through_its_newest_press(last_button: str) -> None:
    """Every press restarts the timer, so the timeout edit rides the newest press's token.

    Paging long enough pushes the timeout past the command's own token, which can no longer
    disable the buttons.
    """
    view = MemoryPagesView(
        pages=[["第一頁"], ["第二頁"], ["第三頁"]],
        footer_text=memory_footer_text(pending_count=0),
        title="🧠 我對你的記憶",
    )
    command = FakeInteraction()
    view.bind_origin(interaction=as_interaction(fake=command))
    earlier_press = FakeInteraction()
    newest_press = FakeInteraction()

    await cast("Button[Any]", view.next_page).callback(as_interaction(fake=earlier_press))
    await cast("Button[Any]", getattr(view, last_button)).callback(
        as_interaction(fake=newest_press)
    )
    await view.on_timeout()

    assert (command.edits, earlier_press.edits) == ([], [])
    edited_components = newest_press.edits[-1]["components"]
    assert edited_components is not None
    assert isinstance(edited_components[0], Container)
    assert all(button.disabled for button in _embedded_buttons(container=edited_components[0]))


def _confirm_button(view: MemoryClearConfirmView) -> "Button[Any]":
    """Returns the view's confirm button, which `View.__init__` bound over the callback."""
    return cast("Button[Any]", view.confirm_clear)


def test_memory_footer_text_describes_buffered_notes_without_jargon() -> None:
    """Pending footer explains buffered notes waiting for consolidation without implying a stuck job."""
    pending = memory_footer_text(pending_count=2)
    assert "2" in pending
    assert "暫存中" in pending
    assert "觀察" not in pending
    assert "正在整理" not in pending
    idle = memory_footer_text(pending_count=0)
    assert "觀察" not in idle


async def test_memory_clear_confirm_view_builds_red_accent_v2_card() -> None:
    """Confirmation prompt uses red accent with embedded danger confirm and secondary cancel."""
    view = MemoryClearConfirmView(scope=USER_SCOPE)
    container = view.build_container()
    assert container.accent_color == DISCORD_RED
    buttons = _embedded_buttons(container=container)
    assert len(buttons) == 2
    assert buttons[0].style is ButtonStyle.danger
    assert buttons[0].label == "確認永久清除"
    assert buttons[1].style is ButtonStyle.secondary
    assert buttons[1].label == "取消"
    texts = "\n".join(_collect_texts(component=container))
    assert "無法復原" in texts
    assert "暫存筆記" in texts
    assert "觀察" not in texts


async def test_memory_clear_confirm_button_erases_memory() -> None:
    _populate_every_tier()
    await _stage_row()
    view = MemoryClearConfirmView(scope=USER_SCOPE)
    interaction = FakeInteraction()

    await _confirm_button(view=view).callback(as_interaction(fake=interaction))

    assert _memory_text() == ""
    await assert_cleared_row(scope=USER_SCOPE)
    # Acked before the work so a slow clear cannot miss Discord's response window.
    assert interaction.response.deferred is True
    components = interaction.edits[-1]["components"]
    assert components is not None
    container = components[0]
    assert isinstance(container, Container)
    assert container.accent_color == DISCORD_GREEN
    assert _embedded_buttons(container=container) == []
    assert _collect_texts(component=container) == _collect_texts(
        component=build_clear_result_container(removed=True)
    )
    assert view.is_finished() is True


async def test_memory_clear_confirm_button_reports_an_empty_scope() -> None:
    view = MemoryClearConfirmView(scope=USER_SCOPE)
    interaction = FakeInteraction()

    await _confirm_button(view=view).callback(as_interaction(fake=interaction))

    components = interaction.edits[-1]["components"]
    assert components is not None
    container = components[0]
    assert isinstance(container, Container)
    assert container.accent_color == DISCORD_YELLOW
    assert _embedded_buttons(container=container) == []
    assert _collect_texts(component=container) == _collect_texts(
        component=build_clear_result_container(removed=False)
    )


async def test_memory_clear_cancel_button_keeps_memory() -> None:
    write_fact(scope=USER_SCOPE, fact=_stored_fact(text="舊記憶"))
    view = MemoryClearConfirmView(scope=USER_SCOPE)
    interaction = FakeInteraction()

    await cast("Button[Any]", view.cancel_clear).callback(as_interaction(fake=interaction))

    assert "舊記憶" in _memory_text()
    # A cancel must not even stamp the scope, or it would abort in-flight turns.
    assert cleared_since(scope=USER_SCOPE, started_at=0.0) is False
    edited = interaction.response.edited[-1]
    assert "view" not in edited
    components = edited["components"]
    assert components is not None
    container = components[0]
    assert isinstance(container, Container)
    assert container.accent_color == NEUTRAL_BLUE
    assert _embedded_buttons(container=container) == []
    assert _collect_texts(component=container) == _collect_texts(
        component=build_clear_cancelled_container()
    )


async def test_memory_clear_second_click_does_not_overwrite_the_outcome() -> None:
    """A double click must not re-run the clear and report 'nothing to clear'."""
    _populate_every_tier()
    view = MemoryClearConfirmView(scope=USER_SCOPE)
    first = FakeInteraction()
    await _confirm_button(view=view).callback(as_interaction(fake=first))

    second = FakeInteraction()
    await _confirm_button(view=view).callback(as_interaction(fake=second))

    # The second press is acked and dropped, leaving the first press's message.
    assert second.response.deferred is True
    assert second.edits == []
    components = first.edits[-1]["components"]
    assert components is not None
    container = components[0]
    assert isinstance(container, Container)
    assert _collect_texts(component=container) == _collect_texts(
        component=build_clear_result_container(removed=True)
    )


async def test_memory_clear_cancel_after_confirm_does_not_overwrite_outcome() -> None:
    """Clicking Cancel after Confirm stops the view must not replace the clear result with '已取消'."""
    _populate_every_tier()
    view = MemoryClearConfirmView(scope=USER_SCOPE)
    confirm = FakeInteraction()
    await _confirm_button(view=view).callback(as_interaction(fake=confirm))

    cancel = FakeInteraction()
    await cast("Button[Any]", view.cancel_clear).callback(as_interaction(fake=cancel))

    assert cancel.response.deferred is True
    assert cancel.response.edited == []
    assert _memory_text() == ""


async def test_memory_clear_failure_keeps_memory_and_says_so(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A reply.db failure must not half-clear: the tombstone write runs before any unlink."""
    _populate_every_tier()

    async def exploding_clear_job(scope: str, flavor: str, token: int) -> bool:
        raise RuntimeError("reply.db unavailable")

    monkeypatch.setattr(memory_db, "clear_job", exploding_clear_job)
    view = MemoryClearConfirmView(scope=USER_SCOPE)
    interaction = FakeInteraction()

    await _confirm_button(view=view).callback(as_interaction(fake=interaction))

    assert "新記憶" in _memory_text()
    assert "本群記憶" in _memory_text()
    assert read_tone(scope=USER_SCOPE) == "## 語氣偏好\n* 輕鬆"
    assert count_raw_entries(scope=USER_SCOPE) == 1
    components = interaction.edits[-1]["components"]
    assert components is not None
    container = components[0]
    assert isinstance(container, Container)
    assert container.accent_color == DISCORD_RED
    assert _collect_texts(component=container) == _collect_texts(
        component=build_clear_failed_container()
    )
    # The stamp is deliberately NOT rolled back, which is why the message must
    # not claim nothing happened: turns in flight for this scope still abort.
    assert cleared_since(scope=USER_SCOPE, started_at=0.0) is True


async def test_memory_clear_reports_a_file_failure_without_claiming_success(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The file half walks the tiers one at a time, so it can stop part way.

    The message must not claim the memory survived intact (the reply.db row is
    already a scrubbed tombstone by then) nor that the clear succeeded; a retry
    finishes it.
    """
    _populate_every_tier()
    await _stage_row()
    _fail_the_file_delete(monkeypatch=monkeypatch)
    view = MemoryClearConfirmView(scope=USER_SCOPE)
    interaction = FakeInteraction()

    await _confirm_button(view=view).callback(as_interaction(fake=interaction))

    components = interaction.edits[-1]["components"]
    assert components is not None
    container = components[0]
    assert isinstance(container, Container)
    assert container.accent_color == DISCORD_RED
    assert _collect_texts(component=container) == _collect_texts(
        component=build_clear_failed_container()
    )
    # The durable marker goes before the files, so recovery can finish later.
    await assert_cleared_row(scope=USER_SCOPE)
