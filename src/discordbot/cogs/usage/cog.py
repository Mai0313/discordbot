"""Records slash-command usage and serves the public self-only `/usage` AI quota command.

Listens on `on_interaction` as a cog listener (preserving `Client.on_interaction` slash-command
dispatch) to capture rejected, unresolvable, and raising invocations alongside completed ones.
"""

from io import BytesIO
from typing import TYPE_CHECKING, Final, cast

import nextcord
from nextcord import (
    File,
    Locale,
    Interaction,
    MessageFlags,
    InteractionType,
    ApplicationCommandOptionType,
)
from nextcord.ext import commands
from nextcord.components import (
    Section,
    Component,
    Container,
    Separator,
    Thumbnail,
    TextDisplay,
    MediaGallery,
    UnfurledMedia,
    MediaGalleryItem,
    SeparatorSpacingSize,
)

from discordbot.utils.ai_quota import QuotaStatus, get_user_quota_status
from discordbot.utils.usage_log import UsageRecorder
from discordbot.typings.commands import INSTALL_CONTEXTS, INTERACTION_CONTEXTS
from discordbot.utils.sqlite_config import ensure_database_upgraded
from discordbot.cogs.usage.progress_bar import (
    USAGE_BAR_FILENAME,
    used_percent,
    render_usage_progress_bar,
)

if TYPE_CHECKING:
    from nextcord.types.interactions import ApplicationCommandInteractionData

_COLOR_DISABLED: Final[int] = 0x949BA4
_COLOR_ACTIVE_OK: Final[int] = 0x23A55A
_COLOR_WARNING: Final[int] = 0xF0B232
_COLOR_EXHAUSTED: Final[int] = 0xDA373C
_COLOR_ROLLING: Final[int] = 0x00A8FC


def command_path(data: "ApplicationCommandInteractionData") -> str:
    """Returns the full invoked command path (such as `"memory server show"`) from `data`.

    Walks the raw option tree; `interaction.application_command` is not populated during
    `on_interaction`.

    Args:
        data (ApplicationCommandInteractionData): Raw application-command interaction payload.
    """
    name = data.get("name")
    if not name:
        return ""
    subcommand_types = (
        ApplicationCommandOptionType.sub_command.value,
        ApplicationCommandOptionType.sub_command_group.value,
    )
    parts = [name]
    options = data.get("options") or []
    while options:
        nested = next((option for option in options if option["type"] in subcommand_types), None)
        if nested is None:
            break
        parts.append(nested["name"])
        options = nested.get("options") or []
    return " ".join(parts)


def format_compact_tokens(total_tokens: int) -> str:
    """Formats a non-negative token total compactly (e.g. `0`, `842`, `18.4k`, `1.42M`).

    Args:
        total_tokens (int): Combined input and output token count in the current window.
    """
    count = max(0, total_tokens)
    if count < 1_000:
        return str(count)
    if count < 999_950:
        return f"{count / 1_000:.1f}".rstrip("0").rstrip(".") + "k"
    if count < 999_950_000:
        return f"{count / 1_000_000:.2f}".rstrip("0").rstrip(".") + "M"
    return f"{count / 1_000_000_000:.2f}".rstrip("0").rstrip(".") + "B"


def format_window_hours(window_hours: float) -> str:
    """Formats `window_hours` as a concise Traditional Chinese duration label.

    Args:
        window_hours (float): Window duration in hours.
    """
    if window_hours < 1.0:
        minutes = round(window_hours * 60)
        if minutes >= 1:
            return f"{minutes} 分鐘"
    if window_hours.is_integer():
        return f"{int(window_hours)} 小時"
    return f"{window_hours:g} 小時"


def _build_header(display_name: str, headline: str, avatar_url: str | None) -> Component:
    """Builds the top header as a thumbnail `Section` when an avatar URL exists, else `TextDisplay`."""
    header_text = TextDisplay(content=f"### {display_name} 的 AI 額度\n{headline}")
    if avatar_url:
        return Section(
            accessory=Thumbnail(media=UnfurledMedia(url=avatar_url)), components=[header_text]
        )
    return header_text


def build_usage_message(
    status: QuotaStatus, display_name: str, avatar_url: str | None = None
) -> tuple[Container, bytes | None]:
    """Builds the `/usage` Components V2 `Container` and optional progress-bar PNG bytes.

    Covers all six quota states without exposing USD amounts. Returns `(container, None)` when
    quota enforcement is disabled, and `(container, png_bytes)` when enabled.

    Args:
        status (QuotaStatus): Read-only quota status for the invoking user.
        display_name (str): Invoking user's display name for the card header.
        avatar_url (str | None): Optional avatar URL rendered as a header thumbnail accessory.
    """
    if not status.enabled:
        header = _build_header(
            display_name=display_name, headline="目前沒有啟用 AI 用量上限", avatar_url=avatar_url
        )
        container = Container(
            accent_color=_COLOR_DISABLED,
            components=[
                header,
                Separator(divider=True, spacing=SeparatorSpacingSize.small),
                TextDisplay(content="無限制，盡情跟破貓聊吧"),
            ],
        )
        return container, None

    window_label = format_window_hours(window_hours=status.window_hours)
    tokens_text = f"{format_compact_tokens(total_tokens=status.total_tokens_in_window)} tokens"
    mode_text = (
        f"{window_label}起始計時"
        if status.window_mode == "anchored"
        else f"過去 {window_label}滾動累計"
    )
    reset_unix = int(status.reset_at.timestamp()) if status.reset_at is not None else None

    if status.exceeded:
        accent_color = _COLOR_EXHAUSTED
        headline = "已用 100% · 本輪額度已用完"
        reset_value = (
            f"<t:{reset_unix}:t> (<t:{reset_unix}:R>)" if reset_unix is not None else "即將恢復"
        )
        detail_lines = f"**預計恢復:** {reset_value}\n**本輪消耗:** {tokens_text} · {mode_text}"
        bar_ratio = status.used_ratio
    elif status.window_mode == "rolling":
        accent_color = _COLOR_ROLLING
        pct = used_percent(used_ratio=status.used_ratio, exceeded=False)
        headline = f"已用 {pct}% · 剩餘 {100 - pct}%"
        release_value = (
            f"最早一筆將於 <t:{reset_unix}:t> (<t:{reset_unix}:R>) 開始釋放"
            if reset_unix is not None
            else "目前無累計消耗"
        )
        detail_lines = f"**釋放預估:** {release_value}\n**本輪消耗:** {tokens_text} · {mode_text}"
        bar_ratio = status.used_ratio
    elif not status.window_active:
        accent_color = _COLOR_ACTIVE_OK
        headline = "已用 0% · 剩餘 100%"
        detail_lines = (
            f"**輪次狀態:** 尚未開始，下次與破貓互動起算 {window_label}\n"
            f"**本輪消耗:** 0 tokens · {mode_text}"
        )
        bar_ratio = 0.0
    else:
        near_limit = (
            status.warning_threshold > 0.0 and status.used_ratio >= status.warning_threshold
        )
        accent_color = _COLOR_WARNING if near_limit else _COLOR_ACTIVE_OK
        pct = used_percent(used_ratio=status.used_ratio, exceeded=False)
        suffix = " (快用完囉)" if near_limit else ""
        headline = f"已用 {pct}% · 剩餘 {100 - pct}%{suffix}"
        reset_value = (
            f"<t:{reset_unix}:t> (<t:{reset_unix}:R>)" if reset_unix is not None else "計算中"
        )
        detail_lines = f"**重置時間:** {reset_value}\n**本輪消耗:** {tokens_text} · {mode_text}"
        bar_ratio = status.used_ratio

    png_bytes = render_usage_progress_bar(
        used_ratio=bar_ratio, fill_color=accent_color, exceeded=status.exceeded
    )
    items: list[Component] = [
        _build_header(display_name=display_name, headline=headline, avatar_url=avatar_url),
        MediaGallery(
            items=[MediaGalleryItem(media=UnfurledMedia(url=f"attachment://{USAGE_BAR_FILENAME}"))]
        ),
        Separator(divider=True, spacing=SeparatorSpacingSize.small),
        TextDisplay(content=detail_lines),
    ]
    footer_note = status.usage_footer_note.strip()
    if footer_note:
        items.append(Separator(divider=True, spacing=SeparatorSpacingSize.small))
        items.append(TextDisplay(content=f"-# {footer_note}"))

    return Container(accent_color=accent_color, components=items), png_bytes


class UsageCogs(commands.Cog):
    """Records application-command invocations and serves the public `/usage` quota command.

    Attributes:
        bot (commands.Bot): The Discord bot instance that owns this cog.
        usage_recorder (UsageRecorder): Writer for the append-only usage records.
    """

    def __init__(self, bot: commands.Bot) -> None:
        """Initializes the cog with its own usage recorder.

        Args:
            bot (commands.Bot): The Discord bot instance.
        """
        self.bot = bot
        self.usage_recorder = UsageRecorder()

    @commands.Cog.listener()
    async def on_interaction(self, interaction: Interaction[commands.Bot]) -> None:
        """Records one slash-command invocation, ignoring components, modals, and autocomplete.

        Args:
            interaction (Interaction[commands.Bot]): The interaction Discord delivered.
        """
        if interaction.type is not InteractionType.application_command:
            return
        data = interaction.data
        user = interaction.user
        if data is None or user is None:
            return
        name = command_path(data=cast("ApplicationCommandInteractionData", data))
        if not name:
            return
        await self.usage_recorder.record(
            kind="slash",
            name=name,
            user_id=user.id,
            user_name=user.name,
            guild_id=interaction.guild_id,
            channel_id=interaction.channel_id,
        )

    @nextcord.slash_command(
        name="usage",
        description="Check your current AI usage quota and reset time.",
        name_localizations={Locale.zh_TW: "用量查詢", Locale.ja: "使用量"},
        description_localizations={
            Locale.zh_TW: "查看你目前的 AI 額度使用進度與重置時間",
            Locale.ja: "現在の AI 利用枠とリセット時刻を確認します",
        },
        nsfw=False,
        integration_types=INSTALL_CONTEXTS,
        contexts=INTERACTION_CONTEXTS,
    )
    async def usage(self, interaction: Interaction[commands.Bot]) -> None:
        """Replies publicly with the invoking user's AI quota status Components V2 card.

        Args:
            interaction (Interaction[commands.Bot]): The slash command interaction.
        """
        user = interaction.user
        if user is None:
            return
        await interaction.response.defer()
        status = await get_user_quota_status(user_id=user.id)
        container, png_bytes = build_usage_message(
            status=status, display_name=user.display_name, avatar_url=user.display_avatar.url
        )
        flags = MessageFlags(is_components_v2=True)
        if png_bytes is not None:
            await interaction.followup.send(  # ty: ignore[no-matching-overload] -- nextcord 3.2.0 Webhook.send overloads omit components
                components=[container],
                flags=flags,
                file=File(fp=BytesIO(png_bytes), filename=USAGE_BAR_FILENAME),
            )
            return
        await interaction.followup.send(  # ty: ignore[no-matching-overload] -- nextcord 3.2.0 Webhook.send overloads omit components
            components=[container], flags=flags
        )


def setup(bot: commands.Bot) -> None:
    """Upgrades `reply.db` and adds `UsageCogs` to the bot.

    Args:
        bot (commands.Bot): The Discord bot instance.
    """
    ensure_database_upgraded(section="reply")
    bot.add_cog(UsageCogs(bot), override=True)
