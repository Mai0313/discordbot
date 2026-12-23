"""Components V2 builders and views for showing and clearing memory."""

from typing import TYPE_CHECKING, Any, cast
import contextlib
from collections.abc import Sequence

import logfire
import nextcord
from nextcord import ButtonStyle, Interaction
from nextcord.ui import Button
from nextcord.ext import commands
from nextcord.components import Button as ComponentButton
from nextcord.components import (
    ActionRow,
    Component,
    Container,
    Separator,
    TextDisplay,
    SeparatorSpacingSize,
)

from discordbot.typings.colors import DISCORD_RED, NEUTRAL_BLUE, DISCORD_GREEN, DISCORD_YELLOW
from discordbot.utils.logged_ui import LoggedView
from discordbot.utils.discord_embeds import json_utf8_byte_length, prefix_length_for_v2_limits
from discordbot.services.memory.store import (
    DM_COMPARTMENT,
    GLOBAL_COMPARTMENT,
    compartment_guild_id,
)
from discordbot.services.memory.pipeline import clear_scope_memory

if TYPE_CHECKING:
    from nextcord.types.components import ActionRow as ActionRowPayload

MEMORY_VIEW_TIMEOUT_SECONDS = 180

MEMORY_ACCENT_COLOR = NEUTRAL_BLUE

MEMORY_CLEAR_TITLE = "🧠 清除記憶"

# Discord Components V2 caps total `TextDisplay` characters per message at 4,000.
V2_MESSAGE_TEXT_LIMIT = 4_000

# Below `V2_MESSAGE_TEXT_LIMIT` and Discord's ~10 KiB payload cap to reserve headroom for the
# header, up to `MEMORY_PAGE_MAX_BLOCKS` containers/dividers, pager buttons, and footer subtext.
MEMORY_PAGE_MAX_CHARS = 3_500
MEMORY_PAGE_MAX_BYTES = 8_000

# Keeps one page's component count (9 fixed + 2*N - 1 <= 32) safely below Discord's 40-component cap.
MEMORY_PAGE_MAX_BLOCKS = 12

_PAGE_INDICATOR_CUSTOM_ID = "memory_page_indicator"


def compartment_label(compartment: str, bot: commands.Bot) -> str:
    """Returns the Traditional Chinese heading label for `compartment` in `/memory show`.

    Resolves the guild name when `bot` is still in that guild and falls back to the guild id
    otherwise.

    Args:
        compartment (str): Compartment name (`'global'`, `'dm'`, or `'g/<guild_id>'`).
        bot (commands.Bot): Discord bot instance used to resolve guild names.
    """
    if compartment == GLOBAL_COMPARTMENT:
        return "全部聊天都看得到"
    if compartment == DM_COMPARTMENT:
        return "只有我們的私訊看得到"
    guild_id = compartment_guild_id(compartment=compartment)
    guild = bot.get_guild(guild_id) if guild_id is not None else None
    return f"只有 {guild.name} 看得到" if guild is not None else f"只有伺服器 {guild_id} 看得到"


def paginate_on_lines(text: str, limit: int, byte_limit: int | None = None) -> list[str]:
    """Returns `text` split into pages fitting `limit` chars and optional `byte_limit` JSON bytes.

    Hard-splits lines longer than either ceiling.

    Args:
        text (str): Text to paginate.
        limit (int): Maximum characters per page.
        byte_limit (int | None): Optional maximum compact JSON UTF-8 bytes per page.

    Raises:
        ValueError: `limit` or `byte_limit` is not positive.
    """
    if limit <= 0:
        raise ValueError(f"limit must be positive, got {limit}")
    if byte_limit is not None and byte_limit <= 0:
        raise ValueError(f"byte_limit must be positive, got {byte_limit}")

    def _fits(value: str) -> bool:
        return len(value) <= limit and (
            byte_limit is None or json_utf8_byte_length(value=value) <= byte_limit
        )

    pages: list[str] = []
    current = ""
    for raw_line in text.splitlines():
        line = raw_line
        while not _fits(value=line):
            if current:
                pages.append(current)
                current = ""
            if byte_limit is None:
                cut = limit
            else:
                cut = max(
                    1,
                    min(
                        limit,
                        prefix_length_for_v2_limits(
                            text=line, max_utf16=limit * 2, max_bytes=byte_limit
                        ),
                    ),
                )
            pages.append(line[:cut])
            line = line[cut:]
        candidate = f"{current}\n{line}" if current else line
        if not _fits(value=candidate):
            pages.append(current)
            current = line
        else:
            current = candidate
    if current:
        pages.append(current)
    return pages or [""]


def paginate_sections(
    sections: Sequence[str],
    limit: int = MEMORY_PAGE_MAX_CHARS,
    max_blocks: int = MEMORY_PAGE_MAX_BLOCKS,
    byte_limit: int = MEMORY_PAGE_MAX_BYTES,
) -> list[list[str]]:
    """Packs `sections` into pages of compartment blocks within V2 character, byte, and block caps.

    Each section stays intact as its own block unless it exceeds `limit` or `byte_limit`, in which
    case it splits on line boundaries via `paginate_on_lines`.

    Args:
        sections (Sequence[str]): Rendered memory sections (tone and per-compartment blocks).
        limit (int): Maximum combined characters across all blocks on one page.
        max_blocks (int): Maximum number of blocks on one page.
        byte_limit (int): Maximum combined compact JSON UTF-8 bytes across all blocks on one page.

    Raises:
        ValueError: `limit`, `max_blocks`, or `byte_limit` is not positive.
    """
    if limit <= 0:
        raise ValueError(f"limit must be positive, got {limit}")
    if max_blocks <= 0:
        raise ValueError(f"max_blocks must be positive, got {max_blocks}")
    if byte_limit <= 0:
        raise ValueError(f"byte_limit must be positive, got {byte_limit}")
    pages: list[list[str]] = []
    current_page: list[str] = []
    current_chars = 0
    current_bytes = 0
    for section in sections:
        if not section:
            continue
        for chunk in paginate_on_lines(text=section, limit=limit, byte_limit=byte_limit):
            chunk_bytes = json_utf8_byte_length(value=chunk)
            if current_page and (
                current_chars + len(chunk) > limit
                or current_bytes + chunk_bytes > byte_limit
                or len(current_page) >= max_blocks
            ):
                pages.append(current_page)
                current_page = [chunk]
                current_chars = len(chunk)
                current_bytes = chunk_bytes
            else:
                current_page.append(chunk)
                current_chars += len(chunk)
                current_bytes += chunk_bytes
    if current_page:
        pages.append(current_page)
    return pages or [[""]]


def memory_footer_text(pending_count: int) -> str:
    """Returns the footer line describing buffered raw notes awaiting consolidation.

    Args:
        pending_count (int): Number of raw entries awaiting consolidation.
    """
    if pending_count:
        return f"另有 {pending_count} 筆近期筆記暫存中，之後累積足夠互動時會自動整理進長期記憶"
    return "記憶會在你與我對話後於背景慢慢更新"


def build_memory_notice_container(
    title: str, description: str, accent_color: int, footer_text: str = ""
) -> Container:
    """Builds a Components V2 status or notice container with optional footer subtext.

    Args:
        title (str): Heading line displayed at the top of the card.
        description (str): Body markdown.
        accent_color (int): Left accent strip RGB integer.
        footer_text (str): Optional muted subtext shown below a bottom divider.
    """
    items: list[Component] = [
        TextDisplay(content=f"### {title}"),
        Separator(divider=True, spacing=SeparatorSpacingSize.small),
        TextDisplay(content=description),
    ]
    if footer_text:
        items.append(Separator(divider=True, spacing=SeparatorSpacingSize.small))
        items.append(TextDisplay(content=f"-# {footer_text}"))
    return Container(accent_color=accent_color, components=items)


def build_memory_page_container(  # noqa: PLR0913 -- explicit page metadata plus optional embedded pager row
    page_blocks: Sequence[str],
    page_index: int,
    page_count: int,
    footer_text: str,
    title: str,
    pager_row: ActionRow | None = None,
) -> Container:
    """Builds one Components V2 memory page with `Separator` dividers between compartment blocks.

    Args:
        page_blocks (Sequence[str]): Compartment/section markdown blocks on this page.
        page_index (int): Zero-based index of the page.
        page_count (int): Total number of pages.
        footer_text (str): Shared muted subtext shown at the bottom of the card.
        title (str): Card heading.
        pager_row (ActionRow | None): Optional embedded pagination button row for multi-page views.
    """
    header = (
        f"### {title}\n-# 第 {page_index + 1} / {page_count} 頁"
        if page_count > 1
        else f"### {title}"
    )
    items: list[Component] = [
        TextDisplay(content=header),
        Separator(divider=True, spacing=SeparatorSpacingSize.small),
    ]
    non_empty_blocks = [block for block in page_blocks if block]
    if not non_empty_blocks:
        # Discord rejects empty `TextDisplay` payloads; keep a zero-width placeholder if empty.
        items.append(TextDisplay(content="\u200b"))
    else:
        for index, block in enumerate(non_empty_blocks):
            if index > 0:
                items.append(Separator(divider=True, spacing=SeparatorSpacingSize.small))
            items.append(TextDisplay(content=block))
    items.append(Separator(divider=True, spacing=SeparatorSpacingSize.small))
    if pager_row is not None:
        items.append(pager_row)
    items.append(TextDisplay(content=f"-# {footer_text}"))
    return Container(accent_color=MEMORY_ACCENT_COLOR, components=items)


def build_clear_confirm_container(action_row: ActionRow) -> Container:
    """Returns the red-accent V2 confirmation container naming all erased tiers.

    Args:
        action_row (ActionRow): Embedded confirm and cancel button row.
    """
    return Container(
        accent_color=DISCORD_RED,
        components=[
            TextDisplay(
                content=(
                    "### ⚠️ 清除所有個人長期記憶\n"
                    "這個操作**無法復原**，將會移除以下個人資料：\n"
                    "- 我在所有伺服器和私訊裡對你的長期記憶與語氣偏好\n"
                    "- 尚未整理的近期暫存筆記與歷史對話記錄\n"
                    "-# 伺服器記憶不受影響 · `/memory show` 只會列出目前這裡用得到的部分，清除則是全部"
                )
            ),
            Separator(divider=True, spacing=SeparatorSpacingSize.small),
            action_row,
        ],
    )


def build_clear_result_container(removed: bool) -> Container:
    """Returns the outcome V2 container for a completed personal-memory clear.

    Args:
        removed (bool): Whether any stored memory or job row was removed.
    """
    if removed:
        return Container(
            accent_color=DISCORD_GREEN,
            components=[
                TextDisplay(
                    content=(
                        "### ✅ 個人長期記憶已清除\n"
                        "已經把我對你的記憶都清掉了，從下一次聊天開始重新認識你。"
                    )
                )
            ],
        )
    return Container(
        accent_color=DISCORD_YELLOW,
        components=[
            TextDisplay(
                content=(
                    f"### {MEMORY_CLEAR_TITLE}\n"
                    "我目前沒有留下任何對你的記憶，所以沒有東西需要清除。"
                )
            )
        ],
    )


def build_clear_failed_container() -> Container:
    """Returns the outcome V2 container for an incomplete clear, directing the user to retry."""
    return Container(
        accent_color=DISCORD_RED,
        components=[
            TextDisplay(
                content=(
                    f"### {MEMORY_CLEAR_TITLE}\n"
                    "清除沒有完成，可能還有一部分沒清掉。等一下再試一次，重複清除不會有問題。"
                )
            )
        ],
    )


def build_clear_cancelled_container() -> Container:
    """Returns the outcome V2 container for a cancelled clear."""
    return Container(
        accent_color=MEMORY_ACCENT_COLOR,
        components=[
            TextDisplay(
                content=(
                    "### 🧠 已取消清除\n"
                    "已取消，沒有清掉任何東西。可使用 `/memory show` 檢視現有記憶。"
                )
            )
        ],
    )


class _OriginBoundView(LoggedView):
    """Ephemeral V2 view tracking its newest interaction handle so `on_timeout` can disable buttons.

    No author check is needed because only the invoker can see or press an ephemeral prompt.
    """

    def __init__(self, timeout: float) -> None:
        """Initializes the view with no origin; `bind_origin` supplies it after the send."""
        super().__init__(timeout=timeout)
        self._origin: Interaction[commands.Bot] | None = None

    def bind_origin(self, interaction: Interaction[commands.Bot]) -> None:
        """Records the interaction the timeout disables the buttons through."""
        self._origin = interaction

    def build_container(self) -> Container:
        """Builds the Components V2 container reflecting this view's current button state."""
        raise NotImplementedError

    def to_components(self) -> list["ActionRowPayload"]:
        """Serializes the V2 `Container` payload while keeping `ViewStore` button dispatch intact."""
        return cast("list[ActionRowPayload]", [self.build_container().to_dict()])

    async def on_timeout(self) -> None:
        """Disables the buttons once the view goes idle, ignoring cleanup errors."""
        if self._origin is None:
            return
        for child in self.children:
            if isinstance(child, Button):
                child.disabled = True
        # Broad on purpose: inert cleanup when the ephemeral prompt may already be dismissed or
        # unreachable; suppressing aiohttp/HTTP errors avoids noise.
        with contextlib.suppress(Exception):
            await self._origin.edit_original_message(components=[self.build_container()])


def _component_button(button: Button[Any]) -> ComponentButton:
    """Converts a bound `nextcord.ui.Button` into its `nextcord.components.Button` equivalent."""
    return ComponentButton.from_dict(button.to_component_dict())


class MemoryClearConfirmView(_OriginBoundView):
    """Confirmation buttons embedded in a V2 container guarding an irreversible memory clear.

    An idle prompt disables its buttons and clears nothing: only the confirm button
    ever calls `clear_scope_memory`.

    Attributes:
        scope (str): The memory scope erased once the clear is confirmed.
    """

    def __init__(self, scope: str) -> None:
        """Initializes the confirmation prompt for one scope's pending clear.

        Args:
            scope (str): Memory scope erased once the clear is confirmed.
        """
        super().__init__(timeout=MEMORY_VIEW_TIMEOUT_SECONDS)
        self.scope = scope

    def build_container(self) -> Container:
        """Returns the confirmation V2 container embedding the confirm and cancel buttons."""
        action_row = ActionRow(
            components=[
                _component_button(
                    button=cast("Button[MemoryClearConfirmView]", self.confirm_clear)
                ),
                _component_button(
                    button=cast("Button[MemoryClearConfirmView]", self.cancel_clear)
                ),
            ]
        )
        return build_clear_confirm_container(action_row=action_row)

    @nextcord.ui.button(label="確認永久清除", emoji="🗑️", style=ButtonStyle.danger)
    async def confirm_clear(
        self, _button: Button["MemoryClearConfirmView"], interaction: Interaction[commands.Bot]
    ) -> None:
        """Erases the scope's memory and replaces the prompt with the outcome container.

        Args:
            _button (Button["MemoryClearConfirmView"]): Pressed confirm button.
            interaction (Interaction[commands.Bot]): Discord button interaction.
        """
        if self.is_finished():
            # Ignore duplicate clicks in flight so a second press cannot overwrite the outcome.
            await interaction.response.defer()
            return
        self.stop()
        # Defer first: clearing DB and disk can exceed Discord's 3s ack window.
        await interaction.response.defer()
        try:
            removed = await clear_scope_memory(scope=self.scope)
        except Exception as exc:
            # Broad on purpose: this is the button-callback boundary. The interaction
            # was deferred above, so anything escaping here leaves the prompt silently
            # unedited rather than showing Discord's "This interaction failed" — either
            # way the user learns nothing about what happened to their memory. A failed
            # delete of the reply.db row leaves every file in place; a filesystem
            # error can leave the scope half cleared, so the card points at a
            # retry rather than claiming either outcome.
            logfire.error(
                "Personal memory clear failed",
                scope=self.scope,
                error_type=type(exc).__name__,
                _exc_info=exc,
            )
            await interaction.edit_original_message(components=[build_clear_failed_container()])
            return
        await interaction.edit_original_message(
            components=[build_clear_result_container(removed=removed)]
        )

    @nextcord.ui.button(label="取消", style=ButtonStyle.secondary)
    async def cancel_clear(
        self, _button: Button["MemoryClearConfirmView"], interaction: Interaction[commands.Bot]
    ) -> None:
        """Dismisses the prompt without touching any memory.

        Args:
            _button (Button["MemoryClearConfirmView"]): Pressed cancel button.
            interaction (Interaction[commands.Bot]): Discord button interaction.
        """
        if self.is_finished():
            # Ignore duplicate clicks in flight so a cancel cannot overwrite a confirmed clear.
            await interaction.response.defer()
            return
        self.stop()
        await interaction.response.edit_message(components=[build_clear_cancelled_container()])


class MemoryPagesView(_OriginBoundView):
    """Ephemeral V2 pagination view for an oversized memory view, personal or per-server.

    Attributes:
        pages (list[list[str]]): Pre-split pages of compartment blocks, each within V2 budgets.
        footer_text (str): Footer subtext shared by every page.
        title (str): Card heading shared by every page.
        page_index (int): Zero-based index of the currently displayed page.
    """

    def __init__(self, pages: Sequence[str | Sequence[str]], footer_text: str, title: str) -> None:
        """Initializes the view on the first page.

        Args:
            pages (Sequence[str | Sequence[str]]): Pre-split page texts or lists of section blocks.
            footer_text (str): Footer subtext shared by every page.
            title (str): Card heading shared by every page.
        """
        super().__init__(timeout=MEMORY_VIEW_TIMEOUT_SECONDS)
        self.pages: list[list[str]] = [
            [page] if isinstance(page, str) else list(page) for page in pages
        ]
        self.footer_text = footer_text
        self.title = title
        self.page_index = 0
        self._sync_buttons()

    def build_container(self) -> Container:
        """Returns the Components V2 container for the currently displayed page."""
        pager_row = ActionRow(
            components=[
                _component_button(button=cast("Button[MemoryPagesView]", self.previous_page)),
                ComponentButton.as_secondary(
                    custom_id=_PAGE_INDICATOR_CUSTOM_ID,
                    label=f"第 {self.page_index + 1} / {len(self.pages)} 頁",
                    disabled=True,
                ),
                _component_button(button=cast("Button[MemoryPagesView]", self.next_page)),
            ]
        )
        return build_memory_page_container(
            page_blocks=self.pages[self.page_index],
            page_index=self.page_index,
            page_count=len(self.pages),
            footer_text=self.footer_text,
            title=self.title,
            pager_row=pager_row,
        )

    def _sync_buttons(self) -> None:
        """Disables the boundary buttons at the first and last page."""
        cast("Button[MemoryPagesView]", self.previous_page).disabled = self.page_index <= 0
        cast("Button[MemoryPagesView]", self.next_page).disabled = (
            self.page_index >= len(self.pages) - 1
        )

    @nextcord.ui.button(label="◀ 上一頁", style=ButtonStyle.secondary)
    async def previous_page(
        self, _button: Button["MemoryPagesView"], interaction: Interaction[commands.Bot]
    ) -> None:
        """Shows the previous page in place.

        Args:
            _button (Button["MemoryPagesView"]): Pressed previous-page button.
            interaction (Interaction[commands.Bot]): Discord button interaction.
        """
        self.page_index = max(self.page_index - 1, 0)
        self._sync_buttons()
        await interaction.response.edit_message(view=self)
        self.bind_origin(interaction=interaction)

    @nextcord.ui.button(label="下一頁 ▶", style=ButtonStyle.secondary)
    async def next_page(
        self, _button: Button["MemoryPagesView"], interaction: Interaction[commands.Bot]
    ) -> None:
        """Shows the next page in place.

        Args:
            _button (Button["MemoryPagesView"]): Pressed next-page button.
            interaction (Interaction[commands.Bot]): Discord button interaction.
        """
        self.page_index = min(self.page_index + 1, len(self.pages) - 1)
        self._sync_buttons()
        await interaction.response.edit_message(view=self)
        self.bind_origin(interaction=interaction)
