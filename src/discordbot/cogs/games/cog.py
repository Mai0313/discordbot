"""The `/games` group: Blackjack, 射龍門, and the Blackjack history lookup."""

from random import SystemRandom
from functools import partial
from collections.abc import Callable

import logfire
import nextcord
from nextcord import User, Guild, Locale, Member, ClientUser, Interaction, SlashOption
from nextcord.ext import commands
from nextcord.components import Container, TextDisplay

from discordbot.typings.games import (
    GameParticipant,
    GameParticipantIdentity,
    RefreshParticipantsResult,
    ParticipantPreparationResult,
)
from discordbot.utils.avatars import guild_avatar_url
from discordbot.cogs.games.shoe import BlackjackShoeStore
from discordbot.cogs.games.lobby import BaseGameLobbyView
from discordbot.cogs.games.seats import seated_elsewhere
from discordbot.typings.commands import INSTALL_CONTEXTS, INTERACTION_CONTEXTS
from discordbot.cogs.games.wagers import WagerMode, build_wager_participant
from discordbot.cogs.games.database import fetch_recent_blackjack_rounds
from discordbot.utils.sqlite_config import ensure_database_upgraded
from discordbot.utils.amount_parsing import parse_decimal_amount
from discordbot.cogs.games.bot_player import kelly_bet, count_adjusted_edge
from discordbot.cogs.games.card_emojis import all_card_emojis_loaded, sync_application_card_emojis
from discordbot.cogs.games.dragon_gate import ANTE, GAME_ID
from discordbot.cogs.games.history_text import build_blackjack_history_container
from discordbot.cogs.games.interactions import (
    send_v2_private_followup,
    send_v2_expiring_followup,
    send_v2_ephemeral_response,
    send_tracked_v2_view_followup,
)
from discordbot.cogs.games.presentation import ERROR_COLOR
from discordbot.services.economy.database import get_balance, get_balances, get_jackpot_snapshot
from discordbot.cogs.games.blackjack_views import BlackjackLobbyView
from discordbot.utils.interaction_responses import send_ephemeral_notice
from discordbot.cogs.games.dragon_gate_views import DragonGateLobbyView
from discordbot.services.economy.presentation import CURRENCY_NAME, bold_currency


class GamesCogs(commands.Cog):
    """Slash commands for the `/games` group.

    Blackjack and 射龍門 are multiplayer tables played against the casino
    system; `blackjack_history` only reads stored rounds.

    Attributes:
        bot (commands.Bot): The Discord bot instance that owns this cog.
        rng (SystemRandom): System randomness used for card draws.
    """

    def __init__(self, bot: commands.Bot) -> None:
        """Initializes the `GamesCogs` instance.

        Args:
            bot (commands.Bot): The Discord bot instance.
        """
        self.bot = bot
        self.rng = SystemRandom()
        self._blackjack_shoes = BlackjackShoeStore()
        self._card_emojis_synced = False

    @commands.Cog.listener("on_ready")
    async def sync_card_emojis_on_ready(self) -> None:
        """Caches and uploads missing playing-card Application Emojis once the bot is ready."""
        if self._card_emojis_synced or all_card_emojis_loaded():
            self._card_emojis_synced = True
            return
        try:
            result = await sync_application_card_emojis(bot=self.bot)
        # Broad on purpose: a Discord outage or rate limit during emoji sync must never abort boot.
        except Exception as exc:
            logfire.warn(
                "Card Application Emoji startup sync failed; falling back to plain-text cards",
                error_type=type(exc).__name__,
                _exc_info=exc,
            )
            return
        if result.failed == 0 and all_card_emojis_loaded():
            self._card_emojis_synced = True

    async def _bot_blackjack_participant(
        self, guild: Guild | None, table_bet: int, channel_id: int
    ) -> GameParticipant | None:
        """Returns a Blackjack participant for the bot player, or None if it cannot join."""
        bot_user = self.bot.user
        if bot_user is None:
            return None
        balance = await get_balance(user_id=bot_user.id)
        if balance <= 0:
            logfire.info(
                "Bot player skipped Blackjack lobby; wallet is empty", user_id=bot_user.id
            )
            return None
        true_count = self._blackjack_shoes.true_count(channel_id=channel_id)
        decided_bet = kelly_bet(
            balance=balance,
            table_minimum=table_bet,
            edge=count_adjusted_edge(true_count=true_count),
        )
        identity = await self._identity_from_user(user=bot_user, guild=guild)
        return build_wager_participant(
            identity=identity, balance=balance, wager=decided_bet, mode="clamp"
        )

    @staticmethod
    async def _identity_from_user(
        user: User | Member | ClientUser, guild: Guild | None = None
    ) -> GameParticipantIdentity:
        """Builds the shared game identity for a Discord user."""
        avatar_url = await guild_avatar_url(user=user, guild=guild)
        return GameParticipantIdentity(
            user_id=user.id,
            account_name=user.name,
            display_name=user.display_name,
            avatar_url=avatar_url,
        )

    async def _participant_from_user(
        self, user: User | Member, wager: int | None, mode: WagerMode, guild: Guild | None = None
    ) -> ParticipantPreparationResult:
        """Builds a lobby participant under the requested wager and mode (`None` wagers full balance)."""
        balance = await get_balance(user_id=user.id)
        return ParticipantPreparationResult(
            participant=build_wager_participant(
                identity=await self._identity_from_user(user=user, guild=guild),
                balance=balance,
                wager=balance if wager is None else wager,
                mode=mode,
            ),
            balance=balance,
        )

    async def _prepare_participant(
        self,
        interaction: Interaction[commands.Bot],
        wager: int,
        mode: WagerMode,
        insufficient_container_builder: Callable[[int], Container],
    ) -> GameParticipant | None:
        """Validates a lobby Join press and returns the participant, or sends a private refusal."""
        if interaction.user is None:
            return None
        if seated_elsewhere(user_id=interaction.user.id):
            await send_v2_private_followup(
                interaction=interaction, container=self._seated_elsewhere_container()
            )
            return None
        result = await self._participant_from_user(
            user=interaction.user, wager=wager, mode=mode, guild=interaction.guild
        )
        if result.participant is None:
            await send_v2_private_followup(
                interaction=interaction, container=insufficient_container_builder(result.balance)
            )
        return result.participant

    async def _refresh_participants(
        self, participants: list[GameParticipant], mode: WagerMode
    ) -> RefreshParticipantsResult:
        """Re-checks balances against each queued participant wager."""
        balances = await get_balances(
            user_ids=[participant.user_id for participant in participants]
        )
        refreshed: list[GameParticipant] = []
        dropped: list[str] = []
        for participant in participants:
            balance = balances.get(participant.user_id, 0)
            refreshed_participant = build_wager_participant(
                identity=participant, balance=balance, wager=participant.bet, mode=mode
            )
            if refreshed_participant is None:
                dropped.append(participant.display_name)
                continue
            refreshed.append(refreshed_participant)
        return RefreshParticipantsResult(participants=refreshed, dropped_names=dropped)

    @staticmethod
    def _balance_container(balance: int, requirement_line: str) -> Container:
        """Builds an insufficient-balance V2 container around one game-specific requirement line."""
        return Container(
            accent_color=ERROR_COLOR,
            components=[
                TextDisplay(
                    content=(
                        "### 餘額不足\n"
                        f"### {bold_currency(amount=balance, compact=True)}\n"
                        f"{requirement_line}\n"
                        f"-# 跟機器人聊天可以累積{CURRENCY_NAME}"
                    )
                )
            ],
        )

    def _insufficient_balance_container(self, balance: int) -> Container:
        """Builds the shared insufficient-balance V2 container for clamp-mode tables."""
        return self._balance_container(
            balance=balance, requirement_line=f"沒有可下注的{CURRENCY_NAME}"
        )

    @staticmethod
    def _seated_elsewhere_container() -> Container:
        """Builds the V2 refusal container for a player another started round already seats."""
        return Container(
            accent_color=ERROR_COLOR,
            components=[
                TextDisplay(content="### 你正在另一桌\n21 點和射龍門一次只能坐一桌, 這局打完再來")
            ],
        )

    @staticmethod
    def _invalid_bet_container() -> Container:
        """Builds the V2 validation container for malformed bet input."""
        return Container(
            accent_color=ERROR_COLOR,
            components=[
                TextDisplay(
                    content=(
                        "### 下注格式錯誤\n"
                        "請輸入非負整數，可以加逗號，例如 `1,000`；輸入 `0` 會 all in。"
                    )
                )
            ],
        )

    def _dragon_gate_insufficient_balance_container(self, balance: int) -> Container:
        """Builds the insufficient-balance V2 container for 射龍門 ante checks."""
        return self._balance_container(
            balance=balance,
            requirement_line=(
                f"射龍門入場費固定 {bold_currency(amount=ANTE, compact=True)} 進彩金池"
            ),
        )

    @staticmethod
    async def _open_lobby(interaction: Interaction[commands.Bot], view: BaseGameLobbyView) -> None:
        """Posts a V2 lobby as the interaction's public followup and tracks it for cleanup."""
        await send_tracked_v2_view_followup(
            interaction=interaction, view=view, user_name=view.owner.account_name
        )

    @nextcord.slash_command(
        name="games",
        description="Game commands.",
        name_localizations={Locale.zh_TW: "小遊戲", Locale.ja: "ゲーム"},
        description_localizations={Locale.zh_TW: "小遊戲指令", Locale.ja: "ゲームコマンド。"},
        nsfw=False,
        integration_types=INSTALL_CONTEXTS,
        contexts=INTERACTION_CONTEXTS,
    )
    async def games(self, interaction: Interaction[commands.Bot]) -> None:
        """Slash command group; every game runs from one of its subcommands.

        Args:
            interaction (Interaction[commands.Bot]): Discord command interaction.
        """

    @games.subcommand(
        name="blackjack",
        description="Open a 21 lobby; the casino is the dealer and the bot joins as a player.",
        name_localizations={Locale.zh_TW: "二十一點", Locale.ja: "ブラックジャック"},
        description_localizations={
            Locale.zh_TW: "開一桌 21 點 lobby",
            Locale.ja: "21（ブラックジャック）の lobby を開きます。",
        },
    )
    async def blackjack(
        self,
        interaction: Interaction[commands.Bot],
        bet: str = SlashOption(
            name="bet",
            description=f"Table stake in {CURRENCY_NAME}; enter 0 to go all in. Commas are allowed.",
            name_localizations={Locale.zh_TW: "下注", Locale.ja: "賭け金"},
            description_localizations={
                Locale.zh_TW: f"這桌的基本下注{CURRENCY_NAME}; 可加逗號，輸入 0 會直接 all in",
                Locale.ja: f"Table の基本賭け金{CURRENCY_NAME}; カンマ可、0 で all in。",
            },
            required=True,
            min_length=1,
        ),
    ) -> None:
        """Opens a Blackjack lobby.

        Args:
            interaction (Interaction[commands.Bot]): Discord command interaction.
            bet (str): Table stake input string (`0` goes all in).
        """
        if interaction.user is None:
            return
        wager = parse_decimal_amount(raw=bet)
        if wager is None:
            await send_v2_ephemeral_response(
                interaction=interaction, container=self._invalid_bet_container()
            )
            return

        if seated_elsewhere(user_id=interaction.user.id):
            await send_v2_ephemeral_response(
                interaction=interaction, container=self._seated_elsewhere_container()
            )
            return

        await interaction.response.defer()

        guild = interaction.guild
        participant_result = await self._participant_from_user(
            user=interaction.user, wager=None if wager == 0 else wager, mode="clamp", guild=guild
        )
        owner = participant_result.participant
        if owner is None:
            await send_v2_expiring_followup(
                interaction=interaction,
                container=self._insufficient_balance_container(balance=participant_result.balance),
            )
            return

        table_bet = owner.bet
        channel_id = interaction.channel_id or 0
        bot_participant = await self._bot_blackjack_participant(
            guild=guild, table_bet=table_bet, channel_id=channel_id
        )
        extra_initial_participants: list[GameParticipant] = (
            [bot_participant] if bot_participant is not None else []
        )
        view = BlackjackLobbyView(
            owner=owner,
            requested_bet=table_bet,
            rng=self.rng,
            prepare_participant=partial(
                self._prepare_participant,
                wager=table_bet,
                mode="clamp",
                insufficient_container_builder=self._insufficient_balance_container,
            ),
            refresh_participants=partial(self._refresh_participants, mode="clamp"),
            bot_user_id=bot_participant.user_id if bot_participant is not None else None,
            extra_initial_participants=extra_initial_participants,
            shoe_store=self._blackjack_shoes,
            channel_id=channel_id,
        )
        await self._open_lobby(interaction=interaction, view=view)

    @games.subcommand(
        name="dragon_gate",
        description="Open an In-Between table with a shared jackpot pool.",
        name_localizations={Locale.zh_TW: "射龍門", Locale.ja: "インビトウィーン"},
        description_localizations={
            Locale.zh_TW: "開一桌共享全域彩金池的射龍門",
            Locale.ja: "共有ジャックポットのインビトウィーン table を開きます。",
        },
    )
    async def dragon_gate(self, interaction: Interaction[commands.Bot]) -> None:
        """Opens a 射龍門 lobby.

        Args:
            interaction (Interaction[commands.Bot]): Discord command interaction.
        """
        if interaction.user is None:
            return
        if seated_elsewhere(user_id=interaction.user.id):
            await send_v2_ephemeral_response(
                interaction=interaction, container=self._seated_elsewhere_container()
            )
            return
        await interaction.response.defer()

        participant_result = await self._participant_from_user(
            user=interaction.user, wager=ANTE, mode="exact", guild=interaction.guild
        )
        owner = participant_result.participant
        if owner is None:
            await send_v2_expiring_followup(
                interaction=interaction,
                container=self._dragon_gate_insufficient_balance_container(
                    balance=participant_result.balance
                ),
            )
            return

        initial_jackpot = await get_jackpot_snapshot(game_id=GAME_ID)
        view = DragonGateLobbyView(
            owner=owner,
            rng=self.rng,
            prepare_participant=partial(
                self._prepare_participant,
                wager=ANTE,
                mode="exact",
                insufficient_container_builder=self._dragon_gate_insufficient_balance_container,
            ),
            refresh_participants=partial(self._refresh_participants, mode="exact"),
            initial_jackpot=initial_jackpot.balance,
            initial_jackpot_generation=initial_jackpot.generation,
        )
        await self._open_lobby(interaction=interaction, view=view)

    @games.subcommand(
        name="blackjack_history",
        description="Show a player's recent Blackjack rounds: hands, bets, and results.",
        name_localizations={Locale.zh_TW: "二十一點紀錄", Locale.ja: "ブラックジャック履歴"},
        description_localizations={
            Locale.zh_TW: "查看某位玩家近期的 21 點對局紀錄：手牌、下注與結果",
            Locale.ja: "プレイヤーの最近のブラックジャックの手札・賭け金・結果を表示します。",
        },
    )
    async def blackjack_history(
        self,
        interaction: Interaction[commands.Bot],
        member: Member | None = SlashOption(
            name="member",
            description="Player to inspect; defaults to yourself.",
            name_localizations={Locale.zh_TW: "玩家", Locale.ja: "プレイヤー"},
            description_localizations={
                Locale.zh_TW: "要查看的玩家；預設是自己",
                Locale.ja: "表示するプレイヤー。省略時は自分。",
            },
            required=False,
            default=None,
        ),
        count: int = SlashOption(
            name="count",
            description="How many recent rounds to show (1-50, default 10).",
            name_localizations={Locale.zh_TW: "場數", Locale.ja: "件数"},
            description_localizations={
                Locale.zh_TW: "要顯示的最近場數（1-50，預設 10）",
                Locale.ja: "表示する直近の件数（1〜50、既定 10）。",
            },
            required=False,
            default=10,
            min_value=1,
            max_value=50,
        ),
    ) -> None:
        """Publicly posts a player's recent Blackjack rounds as a text table.

        Args:
            interaction (Interaction[commands.Bot]): Discord command interaction.
            member (Member | None): Player to inspect, or None for the caller.
            count (int): Maximum number of recent rounds to display.
        """
        if interaction.user is None:
            await send_ephemeral_notice(
                interaction=interaction,
                content="無法辨識使用者，請稍後再試",
                log_message="Failed to send Blackjack history missing-user notice",
            )
            return
        await interaction.response.defer()
        target = member or interaction.user
        target_name = target.display_name or target.name
        records = await fetch_recent_blackjack_rounds(user_id=target.id, limit=count)
        container = build_blackjack_history_container(player_name=target_name, records=records)
        await send_v2_expiring_followup(interaction=interaction, container=container)


def setup(bot: commands.Bot) -> None:
    """Upgrades `economy.db` and `games.db`, then adds `GamesCogs` to `bot`.

    Args:
        bot (commands.Bot): The Discord bot instance.
    """
    ensure_database_upgraded(section="economy")
    ensure_database_upgraded(section="games")
    bot.add_cog(cog=GamesCogs(bot=bot), override=True)
