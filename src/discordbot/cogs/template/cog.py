"""Small utility cog for ping and simple message-trigger reactions."""

import time
from typing import Any, cast
import contextlib

import nextcord
from nextcord import Locale, Message, ButtonStyle, Interaction, MessageFlags
from nextcord.ui import Button
from nextcord.ext import commands
from nextcord.components import Button as V2Button
from nextcord.components import Section, Container, Separator, TextDisplay, SeparatorSpacingSize

from discordbot.utils.ai_ban import check_bot_ban_denial
from discordbot.typings.colors import DISCORD_GREEN
from discordbot.utils.logged_ui import LoggedView
from discordbot.utils.reactions import update_reaction
from discordbot.typings.commands import INSTALL_CONTEXTS, INTERACTION_CONTEXTS
from discordbot.utils.asyncio_locks import LoopLocalLock


class _RetestPingButton(Button["PingView"]):
    """Dispatch target for the `/ping` card's retest accessory button."""

    def __init__(self) -> None:
        """Initializes the retest button."""
        super().__init__(label="🔄 重測", style=ButtonStyle.secondary)

    async def callback(self, interaction: Interaction[commands.Bot]) -> None:
        """Re-measures gateway and API latency and refreshes the `/ping` V2 card."""
        if self.view is None:
            return
        await self.view.handle_retest(interaction=interaction)


class PingView(LoggedView):
    """Interactive Components V2 view for `/ping` with an in-place retest button.

    Attributes:
        bot (commands.Bot): Discord bot whose gateway latency is measured.
        requester_name (str | None): Display name of the user who invoked `/ping`.
        gateway_ms (float): Last measured gateway latency in milliseconds.
        api_ms (float): Last measured API round-trip latency in milliseconds.
    """

    def __init__(
        self, bot: commands.Bot, requester_name: str | None, gateway_ms: float, api_ms: float
    ) -> None:
        """Initializes the `/ping` view with the latest latency measurements.

        Args:
            bot (commands.Bot): Discord bot instance.
            requester_name (str | None): Invoking user's display name for the footer.
            gateway_ms (float): Gateway latency in milliseconds.
            api_ms (float): API round-trip latency in milliseconds.
        """
        super().__init__()
        self.bot = bot
        self.requester_name = requester_name
        self.gateway_ms = gateway_ms
        self.api_ms = api_ms
        self._origin: Interaction[commands.Bot] | None = None
        self._lock = LoopLocalLock()
        self._timed_out = False
        self._retest_button = _RetestPingButton()
        self.add_item(item=self._retest_button)

    def bind_origin(self, interaction: Interaction[commands.Bot]) -> None:
        """Records the newest interaction handle used by `on_timeout` to disable the button.

        Args:
            interaction (Interaction[commands.Bot]): Opening command or newest button interaction.
        """
        self._origin = interaction

    def build_container(self) -> Container:
        """Builds the Components V2 latency card with the right-side retest button."""
        footer_text = (
            f"-# Requested by {self.requester_name}" if self.requester_name else "-# Pong"
        )
        return Container(
            accent_color=DISCORD_GREEN,
            components=[
                Section(
                    accessory=V2Button(
                        style=self._retest_button.style,
                        label=self._retest_button.label or "🔄 重測",
                        custom_id=self._retest_button.custom_id,
                        disabled=self._retest_button.disabled,
                    ),
                    components=[
                        TextDisplay(
                            content=(
                                "### 🏓 Pong!\n"
                                f"Gateway 延遲 `{self.gateway_ms}ms`　·　API 往返 `{self.api_ms}ms`"
                            )
                        )
                    ],
                ),
                Separator(divider=True, spacing=SeparatorSpacingSize.small),
                TextDisplay(content=footer_text),
            ],
        )

    def to_components(self) -> list[dict[str, Any]]:  # ty: ignore[incompatible-method-override] -- V2 Container payload replaces ActionRowPayload
        """Serializes this view as its Components V2 `Container` payload."""
        return [cast("dict[str, Any]", self.build_container().to_dict())]

    async def handle_retest(self, interaction: Interaction[commands.Bot]) -> None:
        """Re-measures gateway and API round-trip latency and edits the V2 card in place.

        Args:
            interaction (Interaction[commands.Bot]): Discord button interaction.
        """
        start = time.perf_counter()
        await interaction.response.defer()
        api_ms = round((time.perf_counter() - start) * 1000, 2)
        async with self._lock.get():
            if self._timed_out:
                return
            self.bind_origin(interaction=interaction)
            self.gateway_ms = round(self.bot.latency * 1000, 2)
            self.api_ms = api_ms
            await interaction.edit_original_message(components=[self.build_container()], view=self)

    async def on_timeout(self) -> None:
        """Disables the retest button once the card goes idle, ignoring cleanup errors."""
        async with self._lock.get():
            self._timed_out = True
            if self._origin is None:
                return
            self._retest_button.disabled = True
            # Broad on purpose: inert cleanup when the message may be deleted or token expired.
            with contextlib.suppress(Exception):
                await self._origin.edit_original_message(
                    components=[self.build_container()], view=self
                )


class TemplateCogs(commands.Cog):
    """Provides simple message reactions and the ping slash command.

    Attributes:
        bot (commands.Bot): The Discord bot instance that owns this cog.
    """

    def __init__(self, bot: commands.Bot) -> None:
        """Initializes the cog.

        Args:
            bot (commands.Bot): The Discord bot instance.
        """
        self.bot = bot

    @commands.Cog.listener()
    async def on_message(self, message: Message) -> None:
        """Adds trigger reactions to matching non-bot messages.

        Args:
            message (Message): The message that was sent.
        """
        if message.author.bot:
            return

        trigger_reactions = {"debug": "🤬", "可愛捏": "↖️", "可爱捏": "↖️"}
        emoji = trigger_reactions.get(message.content.lower())
        if emoji is None:
            return
        if await check_bot_ban_denial(user_id=message.author.id) is not None:
            return
        await update_reaction(message=message, bot_user=None, emoji=emoji)

    @nextcord.slash_command(
        name="ping",
        description="Check the bot's response time.",
        name_localizations={Locale.zh_TW: "延遲測試", Locale.ja: "ピングテスト"},
        description_localizations={
            Locale.zh_TW: "測試機器人的回應時間",
            Locale.ja: "ボットの応答速度をテストします。",
        },
        nsfw=False,
        integration_types=INSTALL_CONTEXTS,
        contexts=INTERACTION_CONTEXTS,
    )
    async def ping(self, interaction: Interaction[commands.Bot]) -> None:
        """Replies with a Components V2 latency card and in-place retest button.

        Args:
            interaction (Interaction[commands.Bot]): The interaction that triggered the command.
        """
        start = time.perf_counter()
        await interaction.response.defer()
        api_ms = round((time.perf_counter() - start) * 1000, 2)
        gateway_ms = round(self.bot.latency * 1000, 2)
        requester_name = interaction.user.display_name if interaction.user is not None else None
        view = PingView(
            bot=self.bot, requester_name=requester_name, gateway_ms=gateway_ms, api_ms=api_ms
        )
        await interaction.followup.send(  # ty: ignore[no-matching-overload] -- nextcord 3.2.0 Webhook.send overloads omit components
            components=[view.build_container()],
            view=view,
            flags=MessageFlags(is_components_v2=True),
        )
        view.bind_origin(interaction=interaction)


def setup(bot: commands.Bot) -> None:
    """Adds `TemplateCogs` to the bot.

    Args:
        bot (commands.Bot): The Discord bot instance.
    """
    bot.add_cog(TemplateCogs(bot), override=True)
