"""Records slash-command usage and serves the public self-only `/usage` AI quota command.

Listens on `on_interaction` as a cog listener (preserving `Client.on_interaction` slash-command
dispatch) to capture rejected, unresolvable, and raising invocations alongside completed ones.
"""

from typing import TYPE_CHECKING, Final, cast

import nextcord
from nextcord import Embed, Locale, Interaction, InteractionType, ApplicationCommandOptionType
from nextcord.ext import commands

from discordbot.typings.colors import NEUTRAL_BLUE
from discordbot.typings.config import QuotaProgressBarStyle
from discordbot.utils.ai_quota import QuotaStatus, get_user_quota_status
from discordbot.utils.usage_log import UsageRecorder
from discordbot.typings.commands import INSTALL_CONTEXTS, INTERACTION_CONTEXTS
from discordbot.utils.sqlite_config import ensure_database_upgraded
from discordbot.utils.discord_embeds import embed_spacer_payload

if TYPE_CHECKING:
    from nextcord.types.interactions import ApplicationCommandInteractionData

_PROGRESS_BAR_SLOTS: Final[int] = 12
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


def _used_percent(status: QuotaStatus) -> int:
    """Returns the display usage percentage in `[0, 100]` without rounding non-exceeded to 100."""
    if status.exceeded:
        return 100
    clamped = min(max(status.used_ratio, 0.0), 1.0)
    pct = round(clamped * 100)
    if pct >= 100:
        return 99
    return max(0, pct)


def render_progress_bar(
    used_ratio: float, style: QuotaProgressBarStyle, exceeded: bool = False
) -> str:
    """Renders a 12-slot progress bar string with percentage suffix for `/usage`.

    Args:
        used_ratio (float): Fraction of the quota window currently used.
        style (QuotaProgressBarStyle): Bar glyph style (`line` or `blocks`).
        exceeded (bool): Whether the user has reached or exceeded 100% of their quota.
    """
    filled_char, empty_char = ("█", "░") if style == "blocks" else ("━", "─")
    if exceeded:
        filled = _PROGRESS_BAR_SLOTS
        pct = 100
    else:
        clamped = min(max(used_ratio, 0.0), 1.0)
        filled = min(_PROGRESS_BAR_SLOTS - 1, round(clamped * _PROGRESS_BAR_SLOTS))
        pct = min(99, max(0, round(clamped * 100)))
    bar = (filled_char * filled) + (empty_char * (_PROGRESS_BAR_SLOTS - filled))
    return f"{bar} {pct}%"


def build_usage_embed(
    status: QuotaStatus, display_name: str, avatar_url: str | None = None
) -> Embed:
    """Builds the static `/usage` Discord embed across all six quota states without USD figures.

    Args:
        status (QuotaStatus): Read-only quota status for the invoking user.
        display_name (str): Invoking user's display name for the embed header.
        avatar_url (str | None): Optional avatar URL for the embed author icon.
    """
    window_label = format_window_hours(window_hours=status.window_hours)
    tokens_text = f"{format_compact_tokens(total_tokens=status.total_tokens_in_window)} tokens"
    mode_text = (
        f"{window_label}起始計時"
        if status.window_mode == "anchored"
        else f"過去 {window_label}滾動累計"
    )

    if not status.enabled:
        embed = Embed(description="目前沒有啟用 AI 用量上限", color=_COLOR_DISABLED)
        embed.set_author(name=f"{display_name} 的 AI 額度", icon_url=avatar_url or None)
        embed.add_field(name="額度狀態", value="無限制，盡情跟破貓聊吧", inline=False)
        return embed

    bar = render_progress_bar(
        used_ratio=status.used_ratio, style=status.progress_bar_style, exceeded=status.exceeded
    )
    pct = _used_percent(status=status)
    rem_pct = 100 - pct
    reset_unix = int(status.reset_at.timestamp()) if status.reset_at is not None else None

    if status.exceeded:
        embed = Embed(description=f"`{bar}`\n已用 100% · 本輪額度已用完", color=_COLOR_EXHAUSTED)
        reset_value = (
            f"<t:{reset_unix}:t> (<t:{reset_unix}:R>)" if reset_unix is not None else "即將恢復"
        )
        embed.add_field(name="預計恢復", value=reset_value, inline=True)
        embed.add_field(name="計算方式", value=mode_text, inline=True)
        embed.add_field(name="本輪消耗", value=tokens_text, inline=True)
    elif status.window_mode == "rolling":
        embed = Embed(description=f"`{bar}`\n已用 {pct}% · 剩餘 {rem_pct}%", color=_COLOR_ROLLING)
        release_value = (
            f"最早一筆將於 <t:{reset_unix}:R> 開始釋放"
            if reset_unix is not None
            else "目前無累計消耗"
        )
        embed.add_field(name="釋放預估", value=release_value, inline=False)
        embed.add_field(name="計算方式", value=mode_text, inline=True)
        embed.add_field(name="本輪消耗", value=tokens_text, inline=True)
    elif not status.window_active:
        embed = Embed(description=f"`{bar}`\n已用 0% · 剩餘 100%", color=NEUTRAL_BLUE)
        embed.add_field(
            name="輪次狀態", value=f"尚未開始，下次與破貓互動起算 {window_label}", inline=False
        )
        embed.add_field(name="本輪消耗", value="0 tokens", inline=True)
    else:
        near_limit = (
            status.warning_threshold > 0.0 and status.used_ratio >= status.warning_threshold
        )
        color = _COLOR_WARNING if near_limit else _COLOR_ACTIVE_OK
        suffix = " (快用完囉)" if near_limit else ""
        embed = Embed(description=f"`{bar}`\n已用 {pct}% · 剩餘 {rem_pct}%{suffix}", color=color)
        reset_value = (
            f"<t:{reset_unix}:t> (<t:{reset_unix}:R>)" if reset_unix is not None else "計算中"
        )
        embed.add_field(name="重置時間", value=reset_value, inline=True)
        embed.add_field(name="計算方式", value=mode_text, inline=True)
        embed.add_field(name="本輪消耗", value=tokens_text, inline=True)

    embed.set_author(name=f"{display_name} 的 AI 額度", icon_url=avatar_url or None)
    footer_note = status.usage_footer_note.strip()
    if footer_note:
        embed.set_footer(text=footer_note)
    return embed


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
        """Replies publicly with the invoking user's AI quota status embed.

        Args:
            interaction (Interaction[commands.Bot]): The slash command interaction.
        """
        user = interaction.user
        if user is None:
            return
        await interaction.response.defer()
        status = await get_user_quota_status(user_id=user.id)
        embed = build_usage_embed(
            status=status, display_name=user.display_name, avatar_url=user.display_avatar.url
        )
        await interaction.followup.send(
            embed=embed, **embed_spacer_payload(embeds=[embed], is_edit=False, target=interaction)
        )


def setup(bot: commands.Bot) -> None:
    """Upgrades `reply.db` and adds `UsageCogs` to the bot.

    Args:
        bot (commands.Bot): The Discord bot instance.
    """
    ensure_database_upgraded(section="reply")
    bot.add_cog(UsageCogs(bot), override=True)
