"""Persistent thumbs-up / thumbs-down feedback buttons and single-step Modern Label downvote modal.

`ReplyFeedbackView` is registered once on the bot at startup with fixed `custom_id`s so buttons on
plain-text and Components V2 replies keep working across restarts. All SQLite writes run only after
the interaction has been acknowledged.
"""

from typing import ClassVar, cast
import contextlib
from collections.abc import Callable, Awaitable

import logfire
from nextcord import (
    ButtonStyle,
    Interaction,
    SelectOption,
    HTTPException,
    TextInputStyle,
    AllowedMentions,
)
from nextcord.ui import View, Button, TextInput, StringSelect, button
from nextcord.ext import commands

from discordbot.typings.llm import LLMConfig
from discordbot.utils.ai_ban import (
    BUTTON_SPAM_COOLDOWN_REASON,
    is_bot_owner,
    record_button_press,
    record_access_denial,
    check_ai_access_denial,
    interaction_channel_id,
    render_restriction_notice,
    persist_button_spam_cooldown,
)
from discordbot.typings.config import load_bot_config
from discordbot.utils.logged_ui import LoggedView, ModernModal
from discordbot.utils.reply_users import extract_reply_user_identity
from discordbot.cogs.gen_reply.v2_ui import (
    send_v2_ephemeral_notice,
    build_restriction_notice_container,
)
from discordbot.cogs.gen_reply.feedback_store import (
    FeedbackVote,
    DownvoteReasonTag,
    clear_feedback_vote,
    toggle_feedback_vote,
    load_feedback_vote_context,
    record_downvote_with_reason,
)

FEEDBACK_UP_CUSTOM_ID = "gen_reply:feedback:up"
FEEDBACK_DOWN_CUSTOM_ID = "gen_reply:feedback:down"
FEEDBACK_REGEN_CUSTOM_ID = "gen_reply:feedback:regen"
PERSONAL_RECAP_CUSTOM_ID = "gen_reply:recap:personal"
DOWNVOTE_REASON_TAG_CUSTOM_ID = "gen_reply:downvote:reason_tag"
DOWNVOTE_REASON_TEXT_CUSTOM_ID = "gen_reply:downvote:reason_text"
type RegenHandler = Callable[[Interaction[commands.Bot]], Awaitable[None]]
# Matches Discord's 15-minute ephemeral interaction token window.
FEEDBACK_REASON_VIEW_TIMEOUT_SECONDS = 900.0
# Minimum non-whitespace characters required when submitting a bystander downvote modal.
MANDATORY_DOWNVOTE_REASON_MIN_CHARS = 4
# Shared subtext notice appended to public feedback-enabled footers and ephemeral vote notices.
FEEDBACK_POLICY_NOTE = "-# 評分將用於架構改進，請依實際體驗選擇，惡意刷評將禁止使用"

DOWNVOTE_REASONS: tuple[tuple[DownvoteReasonTag, str], ...] = (
    ("off_topic", "答非所問"),
    ("inaccurate", "資訊錯誤"),
    ("tone", "語氣怪"),
    ("verbose", "太囉嗦"),
    ("other", "其他"),
)
REASON_LABELS: dict[DownvoteReasonTag, str] = dict(DOWNVOTE_REASONS)


def _log_personal_recap_click(interaction: Interaction[commands.Bot], has_recap: bool) -> None:
    """Logs who clicked the personal recap button and whether they had a page."""
    user = interaction.user
    logfire.info(
        "gen_reply personal recap click",
        user_id=user.id if user else None,
        user_name=user.name if user else None,
        guild_id=interaction.guild_id,
        channel_id=interaction.channel_id,
        has_recap=has_recap,
    )


class PersonalRecapButton(Button[View]):
    """Hands the person who clicks their own year-in-review link, visible to them alone."""

    def __init__(self) -> None:
        """Initializes the button with the `custom_id` that keeps it working across restarts."""
        super().__init__(
            label="🔒 我的 2026 (只有本人能開)",
            style=ButtonStyle.secondary,
            custom_id=PERSONAL_RECAP_CUSTOM_ID,
            row=0,
        )

    async def callback(self, interaction: Interaction[commands.Bot]) -> None:
        """Looks the page up by who clicked, never by whose reply carries the button."""
        if interaction.user is None:
            return
        url = load_bot_config().global_config.recap.personal_url_for(user_id=interaction.user.id)
        if url is None:
            await interaction.response.send_message(
                content="目前還沒有你的 2026 回顧, 可能是平常跟我聊得比較少, 或還在整理中, 以後多來找我聊吧",
                ephemeral=True,
            )
            _log_personal_recap_click(interaction=interaction, has_recap=False)
            return
        view = LoggedView(timeout=None, prevent_update=False)
        view.add_item(item=Button(label="打開我的回顧", url=url))
        await interaction.response.send_message(
            content="這是你的 2026 回顧, 別人看不到這則訊息", view=view, ephemeral=True
        )
        _log_personal_recap_click(interaction=interaction, has_recap=True)


class _CancelVoteButton(Button[View]):
    """Secondary `取消評分` button attached to ephemeral upvote and downvote confirmations."""

    def __init__(self, reply_message_id: int, expected_vote: FeedbackVote, row: int) -> None:
        """Initializes the cancel-vote button on `row` guarded on `expected_vote`."""
        super().__init__(label="取消評分", style=ButtonStyle.secondary, row=row)
        self.reply_message_id = reply_message_id
        self.expected_vote: FeedbackVote = expected_vote

    async def callback(self, interaction: Interaction[commands.Bot]) -> None:
        """Defers, clears the matching vote, logs `action="clear"`, and edits the notice."""
        if interaction.user is None:
            return
        await interaction.response.defer()
        try:
            result = await clear_feedback_vote(
                reply_message_id=self.reply_message_id,
                user_id=interaction.user.id,
                expected_vote=self.expected_vote,
            )
            if result is None:
                await interaction.edit_original_message(
                    content="你已變更或取消這則評分", view=None
                )
                return
            logfire.info(
                "gen_reply feedback",
                reply_message_id=self.reply_message_id,
                source_message_id=result.source_message_id,
                model=result.model,
                effort=result.effort,
                route=result.route,
                user_id=interaction.user.id,
                vote=self.expected_vote,
                action="clear",
                is_asker=result.is_asker,
            )
            await interaction.edit_original_message(content="已取消評分", view=None)
        except Exception as exc:
            # Broad on purpose: deferred button callbacks must finish with a notice on failure.
            logfire.error(
                "Failed to cancel reply feedback vote",
                reply_message_id=self.reply_message_id,
                user_id=interaction.user.id,
                expected_vote=self.expected_vote,
                error_type=type(exc).__name__,
                _exc_info=exc,
            )
            with contextlib.suppress(HTTPException):
                await interaction.edit_original_message(content="取消評分時發生錯誤，請稍後再試")


class UpvoteConfirmView(LoggedView):
    """Ephemeral confirmation view carrying a single `取消評分` button after a thumbs-up."""

    interaction_failure_log: ClassVar[str] = "Upvote confirmation button failed"

    def __init__(self, reply_message_id: int) -> None:
        """Initializes the upvote confirmation view for `reply_message_id`."""
        super().__init__(timeout=FEEDBACK_REASON_VIEW_TIMEOUT_SECONDS)
        self.reply_message_id = reply_message_id
        self.add_item(
            item=_CancelVoteButton(reply_message_id=reply_message_id, expected_vote="up", row=0)
        )


class DownvoteConfirmView(LoggedView):
    """Ephemeral confirmation view carrying a single `取消評分` button after a modal downvote."""

    interaction_failure_log: ClassVar[str] = "Downvote confirmation button failed"

    def __init__(self, reply_message_id: int) -> None:
        """Initializes the downvote confirmation view for `reply_message_id`."""
        super().__init__(timeout=FEEDBACK_REASON_VIEW_TIMEOUT_SECONDS)
        self.reply_message_id = reply_message_id
        self.add_item(
            item=_CancelVoteButton(reply_message_id=reply_message_id, expected_vote="down", row=0)
        )


class DownvoteModal(ModernModal):
    """Single-step Modern Label downvote modal combining reason selection and optional/mandatory details.

    All `StringSelect` options explicitly set `default=False` with `required=True` so users must
    actively pick a reason category instead of blindly clicking Submit. Details are optional for
    the original asker and require `>= MANDATORY_DOWNVOTE_REASON_MIN_CHARS` non-whitespace
    characters for bystanders.
    """

    def __init__(
        self, reply_message_id: int, is_asker: bool = True, config: LLMConfig | None = None
    ) -> None:
        """Initializes the single-step downvote modal for `reply_message_id`.

        Args:
            reply_message_id (int): Discord message id of the reply being downvoted.
            is_asker (bool): True when the voter authored the original prompt (details optional);
                False for bystanders (details mandatory, `>= 4` chars).
            config (LLMConfig | None): Optional runtime LLM config supplying restriction templates.
        """
        super().__init__(title="回饋這則回覆 (👎)")
        self.reply_message_id = reply_message_id
        self.is_asker = is_asker
        self._config = config
        self.reason_select: StringSelect[View] = StringSelect(
            custom_id=DOWNVOTE_REASON_TAG_CUSTOM_ID,
            placeholder="請選擇主要問題分類...",
            min_values=1,
            max_values=1,
            options=[
                SelectOption(label=label, value=tag, default=False)
                for tag, label in DOWNVOTE_REASONS
            ],
        )
        self.add_label(
            label="主要問題分類",
            component=self.reason_select,
            description="選擇最符合這則回覆的狀況",
            required=True,
        )
        self.reason_input: TextInput[View] = TextInput(
            label="補充說明",
            custom_id=DOWNVOTE_REASON_TEXT_CUSTOM_ID,
            style=TextInputStyle.paragraph,
            placeholder="例如：忘記前面的記憶、程式碼有錯、沒有看我附的圖...",
            required=not is_asker,
            min_length=MANDATORY_DOWNVOTE_REASON_MIN_CHARS if not is_asker else None,
            max_length=300,
        )
        self.add_label(
            label="補充說明",
            component=self.reason_input,
            description=(
                "選填，方便快速定位問題"
                if is_asker
                else f"請至少填寫 {MANDATORY_DOWNVOTE_REASON_MIN_CHARS} 個字的具體原因"
            ),
        )

    async def callback(self, interaction: Interaction[commands.Bot]) -> None:
        """Validates access, category, and optional/mandatory details, then persists the downvote."""
        if interaction.user is None:
            return
        user_identity = extract_reply_user_identity(user=interaction.user)
        denial = await check_ai_access_denial(user_id=interaction.user.id, config=self._config)
        if denial is not None:
            logfire.info(
                "gen_reply feedback blocked restricted user",
                restriction=denial.kind,
                remaining_seconds=denial.remaining_seconds,
                user_id=interaction.user.id,
                user_name=interaction.user.name,
                reply_message_id=self.reply_message_id,
                channel_id=interaction.channel_id,
                guild_id=interaction.guild_id,
                vote="down",
            )
            await send_v2_ephemeral_notice(
                interaction=interaction,
                container=build_restriction_notice_container(
                    restriction=denial.kind, notice=denial.notice
                ),
            )
            await record_access_denial(
                restriction=denial.kind,
                surface="feedback_button",
                user_id=interaction.user.id,
                user_name=interaction.user.name,
                user_display_name=interaction.user.display_name,
                user_global_name=user_identity.global_name,
                user_avatar_url=user_identity.avatar_url,
                guild_id=interaction.guild_id,
                channel_id=interaction_channel_id(interaction=interaction),
                source_message_id=self.reply_message_id,
                content="vote:down",
                notice_sent="ephemeral",
                remaining_seconds=denial.remaining_seconds,
            )
            return
        raw_tag = self.reason_select.values[0] if self.reason_select.values else None
        if raw_tag not in REASON_LABELS:
            await interaction.response.send_message(
                content="請先選擇一個主要問題分類",
                ephemeral=True,
                allowed_mentions=AllowedMentions.none(),
            )
            return
        reason_tag = cast("DownvoteReasonTag", raw_tag)
        cleaned = (self.reason_input.value or "").strip()
        if not self.is_asker and len(cleaned) < MANDATORY_DOWNVOTE_REASON_MIN_CHARS:
            await interaction.response.send_message(
                content="請至少填寫 4 個字的具體原因",
                ephemeral=True,
                allowed_mentions=AllowedMentions.none(),
            )
            return
        await interaction.response.defer(ephemeral=True, with_message=True)
        try:
            result = await record_downvote_with_reason(
                reply_message_id=self.reply_message_id,
                user_id=interaction.user.id,
                user_name=interaction.user.name,
                user_display_name=interaction.user.display_name,
                user_global_name=user_identity.global_name,
                user_avatar_url=user_identity.avatar_url,
                reason_tag=reason_tag,
                reason_text=cleaned or None,
            )
            if result is None:
                await interaction.edit_original_message(content="這則回覆已超過可評分範圍")
                return
            logfire.info(
                "gen_reply feedback",
                reply_message_id=self.reply_message_id,
                source_message_id=result.source_message_id,
                model=result.model,
                effort=result.effort,
                route=result.route,
                user_id=interaction.user.id,
                vote="down",
                action=result.action,
                is_asker=result.is_asker,
            )
            logfire.info(
                "gen_reply feedback reason",
                reply_message_id=self.reply_message_id,
                source_message_id=result.source_message_id,
                model=result.model,
                effort=result.effort,
                route=result.route,
                user_id=interaction.user.id,
                reason_tag=reason_tag,
                reason_chars=len(cleaned),
                is_asker=result.is_asker,
            )
            prefix = "已改為 👎" if result.action == "change" else "已記錄 👎"
            label = REASON_LABELS[reason_tag]
            detail = f"{label}：{cleaned}" if cleaned else label
            await interaction.edit_original_message(
                content=f"{prefix}（{detail}）\n{FEEDBACK_POLICY_NOTE}",
                view=DownvoteConfirmView(reply_message_id=self.reply_message_id),
            )
        except Exception as exc:
            # Broad on purpose: deferred modal callbacks must finish with a notice on failure.
            logfire.error(
                "Failed to record reply feedback",
                reply_message_id=self.reply_message_id,
                user_id=interaction.user.id,
                vote="down",
                error_type=type(exc).__name__,
                _exc_info=exc,
            )
            with contextlib.suppress(HTTPException):
                await interaction.edit_original_message(content="記錄評分時發生錯誤，請稍後再試")


class ReplyFeedbackView(LoggedView):
    """Persistent thumbs-up / thumbs-down (and optional regen) action row on finalized replies."""

    interaction_failure_log: ClassVar[str] = "Reply feedback button failed"

    def __init__(
        self,
        allow_regen: bool = False,
        on_regen: RegenHandler | None = None,
        config: LLMConfig | None = None,
        bot: commands.Bot | None = None,
    ) -> None:
        """Initializes the persistent view (`timeout=None`) with stable `custom_id`s.

        Args:
            allow_regen (bool): Whether to include the `🔄` regenerate button in this row.
            on_regen (RegenHandler | None): Callback invoked when `🔄` is clicked on the globally
                registered view.
            config (LLMConfig | None): Optional runtime LLM config supplying cooldown settings and
                restriction notice templates; falls back to live `[global.reply]` config when omitted.
            bot (commands.Bot | None): Bot instance used to exempt owners from button-spam cooldowns.
        """
        # `prevent_update=False` keeps nextcord from storing one immortal ViewStore entry per
        # delivered reply; `bot.add_view(ReplyFeedbackView(allow_regen=True, on_regen=...))`
        # registers the single global handler.
        super().__init__(timeout=None, prevent_update=False)
        self._on_regen = on_regen
        self._config = config
        self._bot = bot
        if not allow_regen:
            for child in list(self.children):
                if isinstance(child, Button) and child.custom_id == FEEDBACK_REGEN_CUSTOM_ID:
                    self.remove_item(item=child)

    async def _clear_existing_downvote(
        self, interaction: Interaction[commands.Bot], reply_message_id: int
    ) -> None:
        """Defers ephemerally and clears a voter's existing downvote."""
        if interaction.user is None:
            return
        await interaction.response.defer(ephemeral=True, with_message=True)
        try:
            result = await clear_feedback_vote(
                reply_message_id=reply_message_id,
                user_id=interaction.user.id,
                expected_vote="down",
            )
            if result is None:
                await interaction.edit_original_message(content="你已變更或取消這則評分")
                return
            logfire.info(
                "gen_reply feedback",
                reply_message_id=reply_message_id,
                source_message_id=result.source_message_id,
                model=result.model,
                effort=result.effort,
                route=result.route,
                user_id=interaction.user.id,
                vote="down",
                action="clear",
                is_asker=result.is_asker,
            )
            await interaction.edit_original_message(content="已取消評分")
        except Exception as exc:
            # Broad on purpose: deferred button callbacks must finish with a notice on failure.
            logfire.error(
                "Failed to cancel reply feedback vote",
                reply_message_id=reply_message_id,
                user_id=interaction.user.id,
                expected_vote="down",
                error_type=type(exc).__name__,
                _exc_info=exc,
            )
            with contextlib.suppress(HTTPException):
                await interaction.edit_original_message(content="記錄評分時發生錯誤，請稍後再試")

    async def _handle_downvote(
        self, interaction: Interaction[commands.Bot], reply_message_id: int
    ) -> None:
        """Handles `👎` clicks: clears an existing downvote or opens `DownvoteModal` directly."""
        if interaction.user is None:
            return
        # Read-only WAL lookup before ack so new/switched downvotes can open a modal directly.
        lookup = await load_feedback_vote_context(
            reply_message_id=reply_message_id, user_id=interaction.user.id
        )
        if lookup is None:
            await interaction.response.send_message(
                content="這則回覆已超過可評分範圍",
                ephemeral=True,
                allowed_mentions=AllowedMentions.none(),
            )
            return
        if lookup.existing_vote == "down":
            await self._clear_existing_downvote(
                interaction=interaction, reply_message_id=reply_message_id
            )
            return
        await interaction.response.send_modal(
            modal=DownvoteModal(
                reply_message_id=reply_message_id,
                is_asker=interaction.user.id == lookup.author_id,
                config=self._config,
            )
        )

    async def _maybe_trigger_button_spam_cooldown(
        self, interaction: Interaction[commands.Bot], reply_message_id: int, vote: FeedbackVote
    ) -> bool:
        """Triggers a temporary cooldown when a non-owner spams feedback buttons, returning True."""
        user = interaction.user
        if user is None:
            return False
        settings = (
            self._config.cooldown
            if self._config is not None
            else load_bot_config().global_config.reply.cooldown
        )
        if not settings.enabled:
            return False
        bot = self._bot or getattr(interaction, "client", None)
        if bot is not None and await is_bot_owner(bot=bot, user_id=user.id):
            return False
        if not record_button_press(user_id=user.id):
            return False
        notice = render_restriction_notice(
            template=settings.notice,
            reason=BUTTON_SPAM_COOLDOWN_REASON,
            remaining_seconds=settings.button_spam_seconds,
        )
        logfire.info(
            "gen_reply feedback button spam cooldown triggered",
            user_id=user.id,
            user_name=user.name,
            reply_message_id=reply_message_id,
            channel_id=interaction.channel_id,
            guild_id=interaction.guild_id,
            vote=vote,
            cooldown_seconds=settings.button_spam_seconds,
        )
        await send_v2_ephemeral_notice(
            interaction=interaction,
            container=build_restriction_notice_container(restriction="cooldown", notice=notice),
        )
        await persist_button_spam_cooldown(
            interaction=interaction,
            surface="feedback_button",
            reply_message_id=reply_message_id,
            content=f"vote:{vote}",
            cooldown_seconds=settings.button_spam_seconds,
        )
        return True

    async def _handle_vote(
        self, interaction: Interaction[commands.Bot], vote: FeedbackVote
    ) -> None:
        """Checks bans/cooldowns, routes downvotes to `DownvoteModal`, or toggles upvotes in `reply.db`."""
        if interaction.message is None or interaction.user is None:
            return
        reply_message_id = interaction.message.id
        user_identity = extract_reply_user_identity(user=interaction.user)
        denial = await check_ai_access_denial(user_id=interaction.user.id, config=self._config)
        if denial is not None:
            logfire.info(
                "gen_reply feedback blocked banned user"
                if denial.kind == "ban"
                else "gen_reply feedback blocked cooled-down user",
                restriction=denial.kind,
                remaining_seconds=denial.remaining_seconds,
                user_id=interaction.user.id,
                user_name=interaction.user.name,
                reply_message_id=reply_message_id,
                channel_id=interaction.channel_id,
                guild_id=interaction.guild_id,
                vote=vote,
            )
            await send_v2_ephemeral_notice(
                interaction=interaction,
                container=build_restriction_notice_container(
                    restriction=denial.kind, notice=denial.notice
                ),
            )
            await record_access_denial(
                restriction=denial.kind,
                surface="feedback_button",
                user_id=interaction.user.id,
                user_name=interaction.user.name,
                user_display_name=interaction.user.display_name,
                user_global_name=user_identity.global_name,
                user_avatar_url=user_identity.avatar_url,
                guild_id=interaction.guild_id,
                channel_id=interaction_channel_id(interaction=interaction),
                source_message_id=reply_message_id,
                content=f"vote:{vote}",
                notice_sent="ephemeral",
                remaining_seconds=denial.remaining_seconds,
            )
            return
        if await self._maybe_trigger_button_spam_cooldown(
            interaction=interaction, reply_message_id=reply_message_id, vote=vote
        ):
            return
        if vote == "down":
            await self._handle_downvote(interaction=interaction, reply_message_id=reply_message_id)
            return
        # `with_message=True` creates a new ephemeral reply instead of editing the public answer.
        await interaction.response.defer(ephemeral=True, with_message=True)
        try:
            result = await toggle_feedback_vote(
                reply_message_id=reply_message_id,
                user_id=interaction.user.id,
                user_name=interaction.user.name,
                user_display_name=interaction.user.display_name,
                user_global_name=user_identity.global_name,
                user_avatar_url=user_identity.avatar_url,
                vote="up",
            )
            if result is None:
                await interaction.edit_original_message(content="這則回覆已超過可評分範圍")
                return
            logfire.info(
                "gen_reply feedback",
                reply_message_id=reply_message_id,
                source_message_id=result.source_message_id,
                model=result.model,
                effort=result.effort,
                route=result.route,
                user_id=interaction.user.id,
                vote="up",
                action=result.action,
                is_asker=result.is_asker,
            )
            if result.action == "clear":
                await interaction.edit_original_message(content="已取消評分")
                return
            headline = "已改為 👍" if result.action == "change" else "已記錄 👍"
            await interaction.edit_original_message(
                content=f"{headline}\n{FEEDBACK_POLICY_NOTE}",
                view=UpvoteConfirmView(reply_message_id=reply_message_id),
            )
        except Exception as exc:
            # Broad on purpose: deferred button callbacks must finish with a notice on failure.
            logfire.error(
                "Failed to record reply feedback",
                reply_message_id=reply_message_id,
                user_id=interaction.user.id,
                vote="up",
                error_type=type(exc).__name__,
                _exc_info=exc,
            )
            with contextlib.suppress(HTTPException):
                await interaction.edit_original_message(content="記錄評分時發生錯誤，請稍後再試")

    @button(emoji="👍", style=ButtonStyle.secondary, custom_id=FEEDBACK_UP_CUSTOM_ID, row=0)
    async def vote_up(
        self, _button: Button["ReplyFeedbackView"], interaction: Interaction[commands.Bot]
    ) -> None:
        """Records, switches to, or cancels a thumbs-up vote."""
        await self._handle_vote(interaction=interaction, vote="up")

    @button(emoji="👎", style=ButtonStyle.secondary, custom_id=FEEDBACK_DOWN_CUSTOM_ID, row=0)
    async def vote_down(
        self, _button: Button["ReplyFeedbackView"], interaction: Interaction[commands.Bot]
    ) -> None:
        """Records, switches to, or cancels a thumbs-down vote."""
        await self._handle_vote(interaction=interaction, vote="down")

    @button(emoji="🔄", style=ButtonStyle.secondary, custom_id=FEEDBACK_REGEN_CUSTOM_ID, row=0)
    async def regenerate(
        self, _button: Button["ReplyFeedbackView"], interaction: Interaction[commands.Bot]
    ) -> None:
        """Delegates a regeneration button press to the registered cog handler."""
        if interaction.message is None or interaction.user is None:
            return
        if self._on_regen is None:
            await interaction.response.send_message(
                content="目前無法重新生成這則回覆", ephemeral=True
            )
            return
        await self._on_regen(interaction)
