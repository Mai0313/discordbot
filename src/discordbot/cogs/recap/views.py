"""Components V2 builders and interactive views for personal and guild annual recaps."""

from io import BytesIO
from typing import TYPE_CHECKING, Any, Final, cast
import asyncio
from pathlib import Path
import secrets
import contextlib
from collections.abc import Mapping, Callable, Sequence, Awaitable

import logfire
import nextcord
from nextcord import (
    File,
    Message,
    ButtonStyle,
    Interaction,
    SelectOption,
    HTTPException,
    AllowedMentions,
)
from nextcord.ui import Button, StringSelect
from nextcord.ext import commands
from nextcord.components import Button as ComponentButton
from nextcord.components import (
    ActionRow,
    Component,
    Container,
    Separator,
    TextDisplay,
    MediaGallery,
    UnfurledMedia,
    MediaGalleryItem,
    SeparatorSpacingSize,
)
from nextcord.components import StringSelect as ComponentStringSelect

from discordbot.typings.colors import DISCORD_RED, DISCORD_YELLOW
from discordbot.utils.logged_ui import LoggedView
from discordbot.utils.asyncio_locks import LoopLocalLock
from discordbot.utils.discord_errors import report_discord_failure
from discordbot.utils.media_delivery import MEDIA_ENVELOPE_MARGIN, upload_limit_for
from discordbot.services.recap.models import RecapScopeType

if TYPE_CHECKING:
    from nextcord.types.components import ActionRow as ActionRowPayload

RECAP_ACCENT_COLOR: Final[int] = 0x7C5CFF
GUILD_RECAP_ACCENT_COLOR: Final[int] = 0xF59E0B
RECAP_VIEW_IDLE_SECONDS: Final[float] = 600.0

# Discord caps a single message at 10 attachments and StringSelect at 25 options.
_DISCORD_MAX_ATTACHMENTS: Final[int] = 10
_DISCORD_MAX_SELECT_OPTIONS: Final[int] = 25

_USER_CARD_PAGE_TITLES: Final[tuple[str, ...]] = (
    "封面 · 年度稱號",
    "年度節奏 · 活躍脈動",
    "年度熱詞 · 社群軌跡",
    "年度名場面 · 4 大獎項",
)
_GUILD_CARD_PAGE_TITLES: Final[tuple[str, ...]] = (
    "群組年度稱號",
    "群組脈搏與暴走節律",
    "話癆榜 · 群組熱詞 · 連結戰場",
    "破貓欽點四大群組名場面",
)

_PAGE_INDICATOR_CUSTOM_ID: Final[str] = "recap_page_indicator"

type OpenRecapCallback = Callable[[Interaction[commands.Bot], int], Awaitable[None]]
type GenerateRecapCallback = Callable[[Interaction[commands.Bot], int], Awaitable[None]]
type ViewedRecapCallback = Callable[[], Awaitable[None]]


def build_card_file(path: Path) -> File:
    """Reads `path` into a fresh `nextcord.File` so `File.fp` is never reused across edits.

    Args:
        path (Path): On-disk PNG card path to load.
    """
    return File(fp=BytesIO(path.read_bytes()), filename=path.name)


def _build_card_files(paths: Sequence[Path]) -> list[File]:
    """Reads every path in `paths` into fresh `nextcord.File` instances."""
    return [build_card_file(path=path) for path in paths]


def batch_card_files(card_paths: Sequence[Path], max_bytes: int) -> list[list[Path]]:
    """Partitions `card_paths` into attachment batches fitting `max_bytes` and Discord's 10-file cap.

    Args:
        card_paths (Sequence[Path]): Ordered recap card PNG paths.
        max_bytes (int): Effective Discord upload limit in bytes for the target surface.
    """
    budget = (
        max(1, max_bytes - MEDIA_ENVELOPE_MARGIN)
        if max_bytes > MEDIA_ENVELOPE_MARGIN
        else max(1, max_bytes)
    )
    batches: list[list[Path]] = []
    current: list[Path] = []
    current_bytes = 0
    for path in card_paths:
        size = path.stat().st_size if path.is_file() else 0
        if current and (len(current) >= _DISCORD_MAX_ATTACHMENTS or current_bytes + size > budget):
            batches.append(current)
            current = [path]
            current_bytes = size
        else:
            current.append(path)
            current_bytes += size
    if current:
        batches.append(current)
    return batches


def build_recap_notice_container(
    title: str, description: str, accent_color: int = RECAP_ACCENT_COLOR, footer_text: str = ""
) -> Container:
    """Builds a Components V2 status or notice container for `/recap`.

    Args:
        title (str): Card heading shown at the top.
        description (str): Body markdown.
        accent_color (int): Left accent strip RGB integer.
        footer_text (str): Optional muted footer subtext below a bottom divider.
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


def _component_button(button: Button[Any]) -> ComponentButton:
    """Converts a bound `nextcord.ui.Button` into its Components V2 `Button` equivalent."""
    return ComponentButton.from_dict(button.to_component_dict())


def _component_select(select: StringSelect[Any]) -> ComponentStringSelect:
    """Converts a bound `nextcord.ui.StringSelect` into its Components V2 `StringSelect`."""
    return ComponentStringSelect.from_dict(select.to_component_dict())


def _card_page_label(
    page_index: int, scope_type: RecapScopeType = "user", year: int = 2026
) -> str:
    """Returns the concise Traditional Chinese caption for `page_index`."""
    next_year = year + 1
    if scope_type == "guild":
        if 0 <= page_index < len(_GUILD_CARD_PAGE_TITLES):
            return _GUILD_CARD_PAGE_TITLES[page_index]
        if page_index == len(_GUILD_CARD_PAGE_TITLES):
            return f"群組破貓鑑定頁 & {next_year} 觀察重點"
        return f"第 {page_index + 1} 張卡片"
    if 0 <= page_index < len(_USER_CARD_PAGE_TITLES):
        return _USER_CARD_PAGE_TITLES[page_index]
    if page_index == len(_USER_CARD_PAGE_TITLES):
        return f"破貓鑑定頁 · {next_year} 觀察重點"
    return f"第 {page_index + 1} 張卡片"


def _short_status_tag(
    year: int, status: str, current_year: int, in_generation_window: bool
) -> str:
    """Returns a compact Traditional Chinese status tag for combined personal + guild options."""
    if status == "ready":
        return "已就緒"
    if status in {"pending", "generating"}:
        return "整理中"
    if year == current_year and in_generation_window:
        return "可生成"
    return "未開放"


def _year_status_description(
    year: int, status: str, title: str | None, current_year: int, in_generation_window: bool
) -> str:
    """Returns a short Traditional Chinese option description for one year in the selector."""
    if status == "ready":
        if title:
            return f"已就緒 · {title}"[:100]
        return "已就緒 · 點擊下方按鈕查看"
    if status in {"pending", "generating"}:
        return "破貓整理中，完成後會私訊通知"
    if year == current_year and in_generation_window:
        return "尚未生成 · 點擊下方按鈕開始整理"
    return "尚未開放生成"


class _YearSelect(StringSelect["RecapEntryView"]):
    """Year selector menu embedded inside `RecapEntryView`."""

    def __init__(self, options: list[SelectOption]) -> None:
        """Initializes the year selector with an explicit random `custom_id` for V2 serialization.

        Args:
            options (list[SelectOption]): Selectable year options.
        """
        super().__init__(
            custom_id=f"recap:year:{secrets.token_hex(8)}",
            placeholder="選擇年度回顧年份",
            min_values=1,
            max_values=1,
            options=options,
        )

    async def callback(self, interaction: Interaction[commands.Bot]) -> None:
        """Forwards the newly chosen year to the owning `RecapEntryView`."""
        if self.view is None or not self.values:
            return
        await self.view.handle_year_change(interaction=interaction, year=int(self.values[0]))


class _EntryActionButton(Button["RecapEntryView"]):
    """Primary personal action button in `RecapEntryView` (view ready recap or queue generation)."""

    def __init__(self, label: str, style: ButtonStyle, disabled: bool) -> None:
        """Initializes the personal entry action button.

        Args:
            label (str): Initial button label.
            style (ButtonStyle): Initial button style.
            disabled (bool): Whether the button starts disabled.
        """
        super().__init__(label=label, style=style, disabled=disabled)

    async def callback(self, interaction: Interaction[commands.Bot]) -> None:
        """Forwards the button press to the owning `RecapEntryView`."""
        if self.view is None:
            return
        await self.view.handle_action(interaction=interaction)


class _GuildEntryActionButton(Button["RecapEntryView"]):
    """Guild action button in `RecapEntryView` (shown only in member servers)."""

    def __init__(self, label: str, style: ButtonStyle, disabled: bool) -> None:
        """Initializes the guild entry action button.

        Args:
            label (str): Initial button label.
            style (ButtonStyle): Initial button style.
            disabled (bool): Whether the button starts disabled.
        """
        super().__init__(label=label, style=style, disabled=disabled)

    async def callback(self, interaction: Interaction[commands.Bot]) -> None:
        """Forwards the guild button press to the owning `RecapEntryView`."""
        if self.view is None:
            return
        await self.view.handle_guild_action(interaction=interaction)


class RecapEntryView(LoggedView):
    """Components V2 entry panel letting a user pick a year and view or generate recaps.

    In member servers (`guild_id is not None`), exposes a second action button for the server's
    guild annual recap while keeping the entry panel and personal recap strictly ephemeral.
    Never exposes a regeneration control: once a year is ready, the only action is viewing it.

    Attributes:
        user_id (int): Owner Discord user id allowed to interact with this view.
        display_name (str): User's display name rendered in the header.
        current_year (int): Current Taipei calendar year.
        in_generation_window (bool): Whether `current_year` is open for manual generation.
        selectable_years (tuple[int, ...]): Ordered years offered in the year selector.
        selected_year (int): Currently highlighted year.
        ephemeral (bool): Whether this view was sent ephemerally (True in guilds).
        guild_id (int | None): Optional member-server guild id enabling guild recap controls.
        guild_name (str | None): Optional server name shown in guild recap copy.
    """

    def __init__(  # noqa: PLR0913 -- carries personal and optional guild per-year status maps plus callbacks
        self,
        user_id: int,
        display_name: str,
        current_year: int,
        in_generation_window: bool,
        selectable_years: Sequence[int],
        year_statuses: Mapping[int, str],
        year_titles: Mapping[int, str | None],
        ephemeral: bool,
        on_open_recap: OpenRecapCallback,
        on_generate_recap: GenerateRecapCallback,
        guild_id: int | None = None,
        guild_name: str | None = None,
        guild_year_statuses: Mapping[int, str] | None = None,
        guild_year_titles: Mapping[int, str | None] | None = None,
        on_open_guild_recap: OpenRecapCallback | None = None,
        on_generate_guild_recap: GenerateRecapCallback | None = None,
    ) -> None:
        """Initializes the recap entry selector and personal (plus optional guild) action buttons.

        Args:
            user_id (int): Discord user id owning this entry panel.
            display_name (str): Display name shown in the card heading.
            current_year (int): Current Taipei calendar year.
            in_generation_window (bool): Whether generation is currently open for `current_year`.
            selectable_years (Sequence[int]): Non-empty years shown in descending order.
            year_statuses (Mapping[int, str]): Personal status per year (`ready`, `generating`, etc.).
            year_titles (Mapping[int, str | None]): Optional personal annual title per ready year.
            ephemeral (bool): Whether responses stay ephemeral (True outside 1:1 bot DM).
            on_open_recap (OpenRecapCallback): Async callback invoked to open a ready personal recap.
            on_generate_recap (GenerateRecapCallback): Async callback invoked to queue personal generation.
            guild_id (int | None): Member-server guild id; None hides all guild controls (DMs / non-member servers).
            guild_name (str | None): Optional server display name for guild status lines.
            guild_year_statuses (Mapping[int, str] | None): Guild recap status per year.
            guild_year_titles (Mapping[int, str | None] | None): Optional guild title per ready year.
            on_open_guild_recap (OpenRecapCallback | None): Async callback invoked to open a ready guild recap.
            on_generate_guild_recap (GenerateRecapCallback | None): Async callback invoked to queue guild generation.
        """
        super().__init__(timeout=RECAP_VIEW_IDLE_SECONDS)
        if not selectable_years:
            raise ValueError("selectable_years must not be empty")
        self.user_id = user_id
        self.display_name = display_name
        self.current_year = current_year
        self.in_generation_window = in_generation_window
        self.selectable_years: tuple[int, ...] = tuple(
            selectable_years[:_DISCORD_MAX_SELECT_OPTIONS]
        )
        self._year_statuses: dict[int, str] = dict(year_statuses)
        self._year_titles: dict[int, str | None] = dict(year_titles)
        self.selected_year: int = self.selectable_years[0]
        self.ephemeral = ephemeral
        self._on_open_recap = on_open_recap
        self._on_generate_recap = on_generate_recap
        self.guild_id = guild_id
        self.guild_name = guild_name
        self._guild_year_statuses: dict[int, str] = dict(guild_year_statuses or {})
        self._guild_year_titles: dict[int, str | None] = dict(guild_year_titles or {})
        self._on_open_guild_recap = on_open_guild_recap
        self._on_generate_guild_recap = on_generate_guild_recap
        self._origin: Interaction[commands.Bot] | None = None
        self._lock = LoopLocalLock()

        self._year_select = _YearSelect(options=self._build_select_options())
        self.add_item(item=self._year_select)

        label, style, disabled = self._action_button_spec()
        self._action_button = _EntryActionButton(label=label, style=style, disabled=disabled)
        self.add_item(item=self._action_button)

        self._guild_action_button: _GuildEntryActionButton | None = None
        if self.guild_id is not None:
            g_label, g_style, g_disabled = self._guild_action_button_spec()
            self._guild_action_button = _GuildEntryActionButton(
                label=g_label, style=g_style, disabled=g_disabled
            )
            self.add_item(item=self._guild_action_button)

    async def interaction_check(self, interaction: Interaction[commands.Bot]) -> bool:
        """Allows only the recap owner to operate this entry panel."""
        if interaction.user is not None and interaction.user.id == self.user_id:
            return True
        with contextlib.suppress(HTTPException):
            await interaction.response.send_message(
                components=[
                    build_recap_notice_container(
                        title="年度回顧",
                        description="這份年度回顧面板只屬於原本呼叫的使用者。",
                        accent_color=DISCORD_YELLOW,
                    )
                ],
                flags=nextcord.MessageFlags(is_components_v2=True),
                ephemeral=True,
            )
        return False

    def bind_origin(self, interaction: Interaction[commands.Bot]) -> None:
        """Records the newest interaction handle so `on_timeout` can disable controls.

        Args:
            interaction (Interaction[commands.Bot]): Slash command or newest component interaction.
        """
        self._origin = interaction

    def _selected_status(self) -> str:
        """Returns the personal status string for `self.selected_year`."""
        return self._year_statuses.get(self.selected_year, "none")

    def _guild_selected_status(self) -> str:
        """Returns the guild status string for `self.selected_year`."""
        return self._guild_year_statuses.get(self.selected_year, "none")

    def _build_select_options(self) -> list[SelectOption]:
        """Builds `SelectOption` entries with `default=True` on `self.selected_year`."""
        options: list[SelectOption] = []
        for year in self.selectable_years:
            status = self._year_statuses.get(year, "none")
            title = self._year_titles.get(year)
            if self.guild_id is not None:
                guild_status = self._guild_year_statuses.get(year, "none")
                personal_tag = _short_status_tag(
                    year=year,
                    status=status,
                    current_year=self.current_year,
                    in_generation_window=self.in_generation_window,
                )
                guild_tag = _short_status_tag(
                    year=year,
                    status=guild_status,
                    current_year=self.current_year,
                    in_generation_window=self.in_generation_window,
                )
                label = f"{year} 年度回顧"
                description = f"個人：{personal_tag} | 本群：{guild_tag}"[:100]
            else:
                label = f"{year} 個人年度回顧"
                description = _year_status_description(
                    year=year,
                    status=status,
                    title=title,
                    current_year=self.current_year,
                    in_generation_window=self.in_generation_window,
                )
            options.append(
                SelectOption(
                    label=label,
                    value=str(year),
                    description=description,
                    default=year == self.selected_year,
                )
            )
        return options

    def _action_button_spec(self) -> tuple[str, ButtonStyle, bool]:
        """Returns `(label, style, disabled)` for the personal action button on `selected_year`."""
        status = self._selected_status()
        if status == "ready":
            return f"查看 {self.selected_year} 個人回顧", ButtonStyle.primary, False
        if status in {"pending", "generating"}:
            return f"{self.selected_year} 個人回顧整理中⋯", ButtonStyle.secondary, True
        if self.selected_year == self.current_year and self.in_generation_window:
            return f"生成 {self.selected_year} 個人回顧", ButtonStyle.success, False
        return f"{self.selected_year} 個人回顧尚未開放", ButtonStyle.secondary, True

    def _guild_action_button_spec(self) -> tuple[str, ButtonStyle, bool]:
        """Returns `(label, style, disabled)` for the guild action button on `selected_year`."""
        status = self._guild_selected_status()
        if status == "ready":
            return f"🏠 查看本群 {self.selected_year} 回顧", ButtonStyle.primary, False
        if status in {"pending", "generating"}:
            return f"⏳ 本群 {self.selected_year} 回顧整理中", ButtonStyle.secondary, True
        if self.selected_year == self.current_year and self.in_generation_window:
            return f"🏠 生成本群 {self.selected_year} 回顧", ButtonStyle.success, False
        return f"🏠 本群 {self.selected_year} 回顧尚未開放", ButtonStyle.secondary, True

    def _sync_controls(self) -> None:
        """Synchronizes select defaults and action button states to `self.selected_year`."""
        self._year_select.options = self._build_select_options()
        label, style, disabled = self._action_button_spec()
        self._action_button.label = label
        self._action_button.style = style
        self._action_button.disabled = disabled
        if self._guild_action_button is not None:
            g_label, g_style, g_disabled = self._guild_action_button_spec()
            self._guild_action_button.label = g_label
            self._guild_action_button.style = g_style
            self._guild_action_button.disabled = g_disabled

    def _build_personal_detail(self) -> str:
        """Returns the personal status summary paragraph for `self.selected_year`."""
        status = self._selected_status()
        title = self._year_titles.get(self.selected_year)
        if status == "ready":
            if title:
                return (
                    f"**{self.selected_year} 個人年度稱號：** {title}\n"
                    "點擊下方按鈕即可翻閱全部 5 張個人年度回顧卡片。"
                )
            return f"你的 **{self.selected_year} 個人年度回顧**已經準備好了，點擊下方按鈕即可開始翻閱。"
        if status in {"pending", "generating"}:
            return (
                f"破貓正在背景整理你的 **{self.selected_year} 個人年度回顧**，"
                "完成後會直接私訊通知你，稍後也可以再回來查看。"
            )
        if self.selected_year == self.current_year and self.in_generation_window:
            return (
                f"**{self.selected_year} 個人年度回顧**已開放生成。"
                "點擊下方按鈕後，破貓會在背景幫你整理 5 張專屬年度回顧卡片並私訊給你。"
            )
        return f"**{self.selected_year}** 個人年度回顧目前沒有已儲存的紀錄，且不在開放生成期間。"

    def _build_guild_detail(self) -> str:
        """Returns the guild status summary line for `self.selected_year`."""
        guild_label = self.guild_name or "本群"
        status = self._guild_selected_status()
        title = self._guild_year_titles.get(self.selected_year)
        if status == "ready":
            if title:
                return f"🏠 **{guild_label} {self.selected_year} 群組回顧：** 已就緒（{title}）"
            return f"🏠 **{guild_label} {self.selected_year} 群組回顧：** 已就緒，點擊下方按鈕即可查看"
        if status in {"pending", "generating"}:
            return f"⏳ **{guild_label} {self.selected_year} 群組回顧：** 破貓正在整理中，完成後會張貼到頻道"
        if self.selected_year == self.current_year and self.in_generation_window:
            return f"🏠 **{guild_label} {self.selected_year} 群組回顧：** 已開放生成，僅採用本群公開訊息與群組記憶"
        return f"🏠 **{guild_label} {self.selected_year} 群組回顧：** 目前沒有已儲存的紀錄，且不在開放生成期間"

    def build_container(self) -> Container:
        """Builds the Components V2 `Container` for the current year selection."""
        personal_detail = self._build_personal_detail()
        if self._guild_action_button is not None:
            heading = f"### 🎁 {self.display_name} 的破貓年度回顧"
            body = f"{personal_detail}\n\n{self._build_guild_detail()}"
            action_buttons: list[Component] = [
                _component_button(button=self._action_button),
                _component_button(button=self._guild_action_button),
            ]
            privacy_note = (
                "個人回顧僅你可見，絕不外流；本群回顧查看後會公開張貼到頻道（權限不足時僅你可見）"
            )
        else:
            heading = f"### 🎁 {self.display_name} 的破貓個人年度回顧"
            body = personal_detail
            action_buttons = [_component_button(button=self._action_button)]
            privacy_note = (
                "伺服器內僅你可見，私人私訊記憶不會外流到公開頻道"
                if self.ephemeral
                else "1 對 1 私訊模式 · 翻閱完成後可一鍵保存全部原圖"
            )

        items: list[Component] = [
            TextDisplay(content=f"{heading}\n{body}"),
            Separator(divider=True, spacing=SeparatorSpacingSize.small),
            ActionRow(components=[_component_select(select=self._year_select)]),
            ActionRow(components=action_buttons),
            TextDisplay(content=f"-# {privacy_note}"),
        ]
        return Container(accent_color=RECAP_ACCENT_COLOR, components=items)

    def to_components(self) -> "list[ActionRowPayload]":
        """Serializes this entry view as a single Components V2 `Container`."""
        return cast("list[ActionRowPayload]", [self.build_container().to_dict()])

    async def handle_year_change(self, interaction: Interaction[commands.Bot], year: int) -> None:
        """Switches `self.selected_year` and redraws the entry panel in place.

        Args:
            interaction (Interaction[commands.Bot]): Select menu interaction.
            year (int): Newly selected calendar year.
        """
        async with self._lock.get():
            if year not in self.selectable_years:
                await interaction.response.defer()
                return
            self.selected_year = year
            self._sync_controls()
            await interaction.response.edit_message(view=self)
            self.bind_origin(interaction=interaction)

    async def handle_action(self, interaction: Interaction[commands.Bot]) -> None:
        """Opens a ready personal recap or queues personal generation for `self.selected_year`.

        Stops this entry view before transitioning so its idle timeout cannot later overwrite the
        flipper or confirmation card.

        Args:
            interaction (Interaction[commands.Bot]): Personal action button interaction.
        """
        if self.is_finished():
            await interaction.response.defer()
            return
        status = self._selected_status()
        if status == "ready":
            self.stop()
            await self._on_open_recap(interaction, self.selected_year)
            return
        if (
            status not in {"pending", "generating"}
            and self.selected_year == self.current_year
            and self.in_generation_window
        ):
            self.stop()
            await self._on_generate_recap(interaction, self.selected_year)
            return
        await interaction.response.defer()

    async def handle_guild_action(self, interaction: Interaction[commands.Bot]) -> None:
        """Opens a ready guild recap or queues guild generation for `self.selected_year`.

        Stops this entry view before transitioning so its idle timeout cannot later overwrite the
        confirmation card or ephemeral fallback flipper.

        Args:
            interaction (Interaction[commands.Bot]): Guild action button interaction.
        """
        if self.is_finished() or self.guild_id is None:
            await interaction.response.defer()
            return
        status = self._guild_selected_status()
        if status == "ready" and self._on_open_guild_recap is not None:
            self.stop()
            await self._on_open_guild_recap(interaction, self.selected_year)
            return
        if (
            status not in {"pending", "generating"}
            and self.selected_year == self.current_year
            and self.in_generation_window
            and self._on_generate_guild_recap is not None
        ):
            self.stop()
            await self._on_generate_guild_recap(interaction, self.selected_year)
            return
        await interaction.response.defer()

    async def on_timeout(self) -> None:
        """Disables the entry selector and action buttons once idle, ignoring cleanup errors."""
        if self._origin is None:
            return
        self._year_select.disabled = True
        self._action_button.disabled = True
        if self._guild_action_button is not None:
            self._guild_action_button.disabled = True
        # Broad on purpose: inert cleanup when an ephemeral panel may already be dismissed.
        with contextlib.suppress(Exception):
            await self._origin.edit_original_message(view=self)


class RecapFlipperView(LoggedView):
    """Single-container Components V2 card flipper with pagination and full-bundle download.

    Each page displays one card via a 1-item `MediaGallery` referencing `attachment://<filename>`.
    Flipping rebuilds a fresh `nextcord.File` and clears prior attachments with `attachments=[]`.

    Attributes:
        user_id (int): Owner Discord user id (used for personal recaps and ephemeral guild fallbacks).
        year (int): Recap calendar year.
        title (str | None): Optional annual title shown in the card header.
        card_paths (tuple[Path, ...]): Ordered PNG paths for the recap cards.
        share_card_path (Path | None): Optional 5-in-1 share poster PNG path (`share_card.png`).
        ephemeral (bool): Whether the flipper itself is ephemeral (True for guild personal recaps
            or guild fallback when channel send is denied).
        scope_type (RecapScopeType): `'user'` for personal recaps, `'guild'` for server recaps.
        guild_name (str | None): Optional server display name rendered in guild flipper headers.
        guild_id (int | None): Optional server id recorded in guild flipper failure logs.
        page_index (int): Zero-based index of the currently displayed card.
    """

    def __init__(  # noqa: PLR0913 -- carries owner, scope metadata, ordered card paths, share card, viewed hook, and privacy flag
        self,
        user_id: int,
        year: int,
        title: str | None,
        card_paths: Sequence[Path],
        ephemeral: bool,
        share_card_path: Path | None = None,
        page_index: int = 0,
        on_viewed: ViewedRecapCallback | None = None,
        scope_type: RecapScopeType = "user",
        guild_name: str | None = None,
        guild_id: int | None = None,
    ) -> None:
        """Initializes the flipper view on `page_index`.

        Args:
            user_id (int): Discord user id owning this recap (0 allowed for public guild cards).
            year (int): Recap calendar year.
            title (str | None): Optional annual title displayed in the header.
            card_paths (Sequence[Path]): Non-empty ordered PNG paths for the cards.
            ephemeral (bool): Whether the flipper is ephemeral.
            share_card_path (Path | None): Optional 5-in-1 shareable poster PNG path.
            page_index (int): Zero-based starting page index.
            on_viewed (ViewedRecapCallback | None): Optional one-shot async callback invoked on
                first user interaction (marks DM- or channel-delivered recaps viewed).
            scope_type (RecapScopeType): `'user'` (personal) or `'guild'` (server recap).
            guild_name (str | None): Optional guild display name for guild card headers.
            guild_id (int | None): Optional guild id for structured error logging.
        """
        super().__init__(timeout=RECAP_VIEW_IDLE_SECONDS)
        if not card_paths:
            raise ValueError("card_paths must not be empty")
        self.user_id = user_id
        self.year = year
        self.title = title
        self.card_paths: tuple[Path, ...] = tuple(card_paths)
        self.share_card_path = share_card_path
        self.ephemeral = ephemeral
        self.scope_type: RecapScopeType = scope_type
        self.guild_name = guild_name
        self.guild_id = guild_id
        self.page_index = max(0, min(page_index, len(self.card_paths) - 1))
        self._origin: Interaction[commands.Bot] | None = None
        self._message: Message | None = None
        self._on_viewed = on_viewed
        self._viewed_notified = False
        self._lock = LoopLocalLock()
        self._sync_buttons()

    async def _notify_viewed_once(self) -> None:
        """Fires `self._on_viewed` at most once on first flipper interaction, best-effort."""
        if self._viewed_notified or self._on_viewed is None:
            return
        self._viewed_notified = True
        try:
            await self._on_viewed()
        except Exception as exc:
            # Broad on purpose: best-effort viewed timestamp must never break card interaction.
            logfire.warn(
                "Failed to mark delivered recap viewed on interaction",
                scope_type=self.scope_type,
                user_id=self.user_id,
                guild_id=self.guild_id,
                year=self.year,
                error_type=type(exc).__name__,
                _exc_info=exc,
            )

    async def interaction_check(self, interaction: Interaction[commands.Bot]) -> bool:
        """Allows any member on a public guild recap, or only the owner on personal/ephemeral recaps."""
        if self.scope_type == "guild" and not self.ephemeral:
            return True
        if interaction.user is not None and interaction.user.id == self.user_id:
            return True
        with contextlib.suppress(HTTPException):
            await interaction.response.send_message(
                components=[
                    build_recap_notice_container(
                        title="個人年度回顧",
                        description="只有這份年度回顧的主人才能翻頁或領取原圖。",
                        accent_color=DISCORD_YELLOW,
                    )
                ],
                flags=nextcord.MessageFlags(is_components_v2=True),
                ephemeral=True,
            )
        return False

    def bind_origin(self, interaction: Interaction[commands.Bot]) -> None:
        """Records the newest interaction handle for timeout cleanup.

        Args:
            interaction (Interaction[commands.Bot]): Interaction that delivered or edited this view.
        """
        self._origin = interaction

    def bind_message(self, message: Message) -> None:
        """Records a DM or guild channel message handle for timeout cleanup.

        Args:
            message (Message): Message returned by `user.send` or `channel.send`.
        """
        self._message = message

    def current_card_path(self) -> Path:
        """Returns the PNG path of the currently displayed card."""
        return self.card_paths[self.page_index]

    def current_file(self) -> File:
        """Builds a fresh `nextcord.File` for the currently displayed card."""
        return build_card_file(path=self.current_card_path())

    def _download_ephemeral(self) -> bool:
        """Returns whether share/bundle followups should be ephemeral (always True for guild recaps)."""
        return True if self.scope_type == "guild" else self.ephemeral

    def _recap_label(self) -> str:
        """Returns the short Traditional Chinese label naming this personal or guild recap."""
        if self.scope_type == "guild":
            prefix = f"{self.guild_name} · " if self.guild_name else ""
            return f"{prefix}{self.year} 群組年度大回顧"
        return f"{self.year} 個人年度回顧"

    def _sync_buttons(self) -> None:
        """Updates boundary disabled states, share availability, and bundle button label."""
        total = len(self.card_paths)
        cast("Button[RecapFlipperView]", self.prev_card).disabled = self.page_index <= 0
        cast("Button[RecapFlipperView]", self.next_card).disabled = self.page_index >= total - 1
        cast("Button[RecapFlipperView]", self.send_share_card).disabled = (
            self.share_card_path is None
        )
        cast(
            "Button[RecapFlipperView]", self.download_all_cards
        ).label = f"📦 一次領全部 {total} 張"

    def build_container(self) -> Container:
        """Builds the single Components V2 `Container` for the current card page."""
        total = len(self.card_paths)
        page_num = self.page_index + 1
        current_path = self.current_card_path()
        page_label = _card_page_label(
            page_index=self.page_index, scope_type=self.scope_type, year=self.year
        )
        if self.scope_type == "guild":
            header_lines = [f"### 🏠 {self._recap_label()}"]
            if self.title:
                header_lines.append(f"**{self.title}**")
            header_lines.append(f"-# {page_num:02d} / {total:02d} · {page_label}")
            accent_color = GUILD_RECAP_ACCENT_COLOR
        else:
            header_lines = [f"### 🎁 {self._recap_label()}"]
            if self.title:
                header_lines.append(f"**{self.title}**")
            header_lines.append(f"-# 第 {page_num} / {total} 張 · {page_label}")
            accent_color = RECAP_ACCENT_COLOR

        pager_row = ActionRow(
            components=[
                _component_button(button=cast("Button[RecapFlipperView]", self.prev_card)),
                ComponentButton.as_secondary(
                    custom_id=_PAGE_INDICATOR_CUSTOM_ID,
                    label=f"{page_num} / {total}",
                    disabled=True,
                ),
                _component_button(button=cast("Button[RecapFlipperView]", self.next_card)),
            ]
        )
        export_buttons: list[Component] = []
        if self.share_card_path is not None:
            export_buttons.append(
                _component_button(button=cast("Button[RecapFlipperView]", self.send_share_card))
            )
        export_buttons.append(
            _component_button(button=cast("Button[RecapFlipperView]", self.download_all_cards))
        )
        export_row = ActionRow(components=export_buttons)
        return Container(
            accent_color=accent_color,
            components=[
                TextDisplay(content="\n".join(header_lines)),
                MediaGallery(
                    items=[
                        MediaGalleryItem(
                            media=UnfurledMedia(url=f"attachment://{current_path.name}")
                        )
                    ]
                ),
                Separator(divider=True, spacing=SeparatorSpacingSize.small),
                pager_row,
                export_row,
            ],
        )

    def to_components(self) -> "list[ActionRowPayload]":
        """Serializes the flipper view as a single Components V2 `Container`."""
        return cast("list[ActionRowPayload]", [self.build_container().to_dict()])

    async def _flip_to(self, interaction: Interaction[commands.Bot], target_index: int) -> None:
        """Defer-edits the card message to `target_index` with a fresh PNG attachment."""
        await interaction.response.defer()
        async with self._lock.get():
            await self._notify_viewed_once()
            previous_index = self.page_index
            clamped = max(0, min(target_index, len(self.card_paths) - 1))
            if clamped == self.page_index:
                self.bind_origin(interaction=interaction)
                return
            self.page_index = clamped
            self._sync_buttons()
            try:
                fresh_file = await asyncio.to_thread(build_card_file, self.current_card_path())
                await interaction.edit_original_message(
                    attachments=[], files=[fresh_file], view=self
                )
            except Exception as exc:
                # Broad on purpose: post-defer button callback boundary; restore page index and
                # report instead of leaving the interaction silently stuck.
                self.page_index = previous_index
                self._sync_buttons()
                report_discord_failure(
                    error=exc,
                    not_found_message="Recap flipper message gone during page flip",
                    forbidden_message="Recap flipper refused page edit",
                    other_message="Recap flipper failed to flip page",
                    scope_type=self.scope_type,
                    user_id=self.user_id,
                    guild_id=self.guild_id,
                    year=self.year,
                    target_page=clamped + 1,
                )
                with contextlib.suppress(HTTPException):
                    await interaction.followup.send(  # ty: ignore[no-matching-overload] -- nextcord 3.2.0 Webhook.send overloads omit components
                        components=[
                            build_recap_notice_container(
                                title="翻頁失敗",
                                description="切換回顧卡片時發生錯誤，請稍後再試。",
                                accent_color=DISCORD_RED,
                            )
                        ],
                        flags=nextcord.MessageFlags(is_components_v2=True),
                        ephemeral=True,
                        allowed_mentions=AllowedMentions.none(),
                    )
                return
            self.bind_origin(interaction=interaction)

    @nextcord.ui.button(label="◀ 上一頁", style=ButtonStyle.secondary)
    async def prev_card(
        self, _button: Button["RecapFlipperView"], interaction: Interaction[commands.Bot]
    ) -> None:
        """Flips to the previous recap card.

        Args:
            _button (Button["RecapFlipperView"]): Pressed previous-page button.
            interaction (Interaction[commands.Bot]): Discord button interaction.
        """
        await self._flip_to(interaction=interaction, target_index=self.page_index - 1)

    @nextcord.ui.button(label="下一頁 ▶", style=ButtonStyle.secondary)
    async def next_card(
        self, _button: Button["RecapFlipperView"], interaction: Interaction[commands.Bot]
    ) -> None:
        """Flips to the next recap card.

        Args:
            _button (Button["RecapFlipperView"]): Pressed next-page button.
            interaction (Interaction[commands.Bot]): Discord button interaction.
        """
        await self._flip_to(interaction=interaction, target_index=self.page_index + 1)

    @nextcord.ui.button(label="📤 一圖分享卡", style=ButtonStyle.primary)
    async def send_share_card(
        self, _button: Button["RecapFlipperView"], interaction: Interaction[commands.Bot]
    ) -> None:
        """Sends the dedicated 5-in-1 shareable poster (`share_card.png`) cleanly as an attachment.

        Args:
            _button (Button["RecapFlipperView"]): Pressed share-card button.
            interaction (Interaction[commands.Bot]): Discord button interaction.
        """
        await interaction.response.defer()
        async with self._lock.get():
            await self._notify_viewed_once()
            self.bind_origin(interaction=interaction)
            share_path = self.share_card_path
            if share_path is None or not share_path.is_file():
                with contextlib.suppress(HTTPException):
                    await interaction.followup.send(  # ty: ignore[no-matching-overload] -- nextcord 3.2.0 Webhook.send overloads omit components
                        components=[
                            build_recap_notice_container(
                                title="一圖分享卡",
                                description="這份年度回顧目前沒有一圖分享卡檔案。",
                                accent_color=DISCORD_YELLOW,
                            )
                        ],
                        flags=nextcord.MessageFlags(is_components_v2=True),
                        ephemeral=True,
                        allowed_mentions=AllowedMentions.none(),
                    )
                return
            try:
                share_file = await asyncio.to_thread(build_card_file, share_path)
                await interaction.followup.send(
                    content=f"📤 **{self._recap_label()} · 一圖分享卡**",
                    file=share_file,
                    ephemeral=self._download_ephemeral(),
                    allowed_mentions=AllowedMentions.none(),
                )
            except Exception as exc:
                # Broad on purpose: post-defer button callback boundary; report failure clearly.
                report_discord_failure(
                    error=exc,
                    not_found_message="Recap interaction expired before share card send",
                    forbidden_message="Recap share card send refused by Discord",
                    other_message="Recap share card send failed",
                    scope_type=self.scope_type,
                    user_id=self.user_id,
                    guild_id=self.guild_id,
                    year=self.year,
                )
                with contextlib.suppress(HTTPException):
                    await interaction.followup.send(  # ty: ignore[no-matching-overload] -- nextcord 3.2.0 Webhook.send overloads omit components
                        components=[
                            build_recap_notice_container(
                                title="傳送分享卡失敗",
                                description="傳送一圖分享卡時發生錯誤，請稍後再試。",
                                accent_color=DISCORD_RED,
                            )
                        ],
                        flags=nextcord.MessageFlags(is_components_v2=True),
                        ephemeral=True,
                        allowed_mentions=AllowedMentions.none(),
                    )

    @nextcord.ui.button(label="📦 一次領全部 5 張", style=ButtonStyle.secondary)
    async def download_all_cards(
        self, _button: Button["RecapFlipperView"], interaction: Interaction[commands.Bot]
    ) -> None:
        """Sends all recap PNGs cleanly as attachments so the user can save them.

        Args:
            _button (Button["RecapFlipperView"]): Pressed bundle button.
            interaction (Interaction[commands.Bot]): Discord button interaction.
        """
        await interaction.response.defer()
        async with self._lock.get():
            await self._notify_viewed_once()
            self.bind_origin(interaction=interaction)
            max_bytes = upload_limit_for(guild=interaction.guild, interaction=interaction)
            try:
                batches = await asyncio.to_thread(batch_card_files, self.card_paths, max_bytes)
                total = len(self.card_paths)
                recap_label = self._recap_label()
                followup_ephemeral = self._download_ephemeral()
                for batch_index, batch in enumerate(batches):
                    files = await asyncio.to_thread(_build_card_files, batch)
                    header = (
                        f"📦 **{recap_label}**（全部 {total} 張原圖）"
                        if len(batches) == 1
                        else f"📦 **{recap_label}**（第 {batch_index + 1}/{len(batches)} 批，共 {total} 張）"
                    )
                    await interaction.followup.send(
                        content=header,
                        files=files,
                        ephemeral=followup_ephemeral,
                        allowed_mentions=AllowedMentions.none(),
                    )
            except Exception as exc:
                # Broad on purpose: post-defer button callback boundary; report failure clearly
                # instead of dropping silently.
                report_discord_failure(
                    error=exc,
                    not_found_message="Recap interaction expired before bundle send",
                    forbidden_message="Recap bundle send refused by Discord",
                    other_message="Recap bundle send failed",
                    scope_type=self.scope_type,
                    user_id=self.user_id,
                    guild_id=self.guild_id,
                    year=self.year,
                )
                with contextlib.suppress(HTTPException):
                    await interaction.followup.send(  # ty: ignore[no-matching-overload] -- nextcord 3.2.0 Webhook.send overloads omit components
                        components=[
                            build_recap_notice_container(
                                title="領取原圖失敗",
                                description="傳送年度回顧原圖時發生錯誤，請稍後再試。",
                                accent_color=DISCORD_RED,
                            )
                        ],
                        flags=nextcord.MessageFlags(is_components_v2=True),
                        ephemeral=True,
                        allowed_mentions=AllowedMentions.none(),
                    )

    async def on_timeout(self) -> None:
        """Disables flipper buttons once idle while preserving the displayed card image."""
        for child in self.children:
            if isinstance(child, Button):
                child.disabled = True
        # Broad on purpose: inert cleanup when the ephemeral, DM, or channel message may be unreachable.
        if self._origin is not None:
            try:
                await self._origin.edit_original_message(view=self)
                return
            except Exception:
                if self._message is None:
                    return
        if self._message is not None:
            with contextlib.suppress(Exception):
                await self._message.edit(view=self)
