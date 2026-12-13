"""Persistent thumbs-up / thumbs-down feedback buttons and ephemeral downvote reason picker.

`ReplyFeedbackView` is registered once on the bot at startup with fixed `custom_id`s so buttons on
replies keep working across restarts and in `/ask` contexts. All SQLite writes run only after the
interaction has been acknowledged.
"""

from typing import ClassVar
import contextlib
from collections.abc import Callable, Awaitable

import logfire
from nextcord import ButtonStyle, Interaction, HTTPException, TextInputStyle, AllowedMentions
from nextcord.ui import View, Button, TextInput, button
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
from discordbot.utils.logged_ui import LoggedView, LoggedModal
from discordbot.utils.reply_users import extract_reply_user_identity
from discordbot.cogs.gen_reply.feedback_store import (
    FeedbackVote,
    DownvoteReasonTag,
    clear_feedback_vote,
    set_feedback_reason,
    toggle_feedback_vote,
    load_feedback_vote_context,
    record_downvote_with_reason,
)

FEEDBACK_UP_CUSTOM_ID = "gen_reply:feedback:up"
FEEDBACK_DOWN_CUSTOM_ID = "gen_reply:feedback:down"
FEEDBACK_REGEN_CUSTOM_ID = "gen_reply:feedback:regen"
type RegenHandler = Callable[[Interaction[commands.Bot]], Awaitable[None]]
# Matches Discord's 15-minute ephemeral interaction token window.
FEEDBACK_REASON_VIEW_TIMEOUT_SECONDS = 900.0
# Minimum non-whitespace characters required when submitting a mandatory downvote reason modal.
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


class DownvoteReasonModal(LoggedModal):
    """Single-field modal opened only when the user explicitly clicks `其他`."""

    def __init__(self, parent_view: "DownvoteReasonView") -> None:
        """Initializes the modal pre-populated with any previously submitted text."""
        super().__init__(title="補充倒讚原因")
        self.parent_view = parent_view
        self.reason_input: TextInput[View] = TextInput(
            label="哪裡覺得不好?",
            style=TextInputStyle.paragraph,
            placeholder="例如：忘記前面的記憶、程式碼有錯、沒有看我附的圖...",
            default_value=parent_view.selected_text or None,
            required=True,
            max_length=300,
        )
        self.add_item(item=self.reason_input)

    async def callback(self, interaction: Interaction[commands.Bot]) -> None:
        """Acknowledges the submit, persists the free-text reason, and updates the ephemeral notice."""
        await self.parent_view.save_reason(
            interaction=interaction,
            reason_tag="other",
            reason_text=(self.reason_input.value or "").strip(),
        )


class _ReasonButton(Button["DownvoteReasonView"]):
    """One quick-pick button inside `DownvoteReasonView`."""

    def __init__(self, reason_tag: DownvoteReasonTag, label: str) -> None:
        """Initializes the button for `reason_tag` in the single action row."""
        super().__init__(label=label, style=ButtonStyle.secondary, row=0)
        self.reason_tag: DownvoteReasonTag = reason_tag

    async def callback(self, interaction: Interaction[commands.Bot]) -> None:
        """Opens the modal for `other`, or saves and highlights a preset tag in place."""
        view = self.view
        if view is None or interaction.user is None:
            return
        if self.reason_tag == "other":
            await interaction.response.send_modal(modal=DownvoteReasonModal(parent_view=view))
            return
        await view.save_reason(interaction=interaction, reason_tag=self.reason_tag)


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


class MandatoryDownvoteModal(LoggedModal):
    """Free-text downvote modal opened before writing to `reply.db` for non-asker downvotes."""

    def __init__(self, reply_message_id: int, config: LLMConfig | None = None) -> None:
        """Initializes the modal with neutral copy matching the optional downvote reason form."""
        super().__init__(title="補充倒讚原因")
        self.reply_message_id = reply_message_id
        self._config = config
        self.reason_input: TextInput[View] = TextInput(
            label="哪裡覺得不好?",
            style=TextInputStyle.paragraph,
            placeholder="例如：忘記前面的記憶、程式碼有錯、沒有看我附的圖...",
            required=True,
            min_length=MANDATORY_DOWNVOTE_REASON_MIN_CHARS,
            max_length=300,
        )
        self.add_item(item=self.reason_input)

    async def callback(self, interaction: Interaction[commands.Bot]) -> None:
        """Validates the submitted reason, persists the downvote, and replies ephemerally."""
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
            await interaction.response.send_message(
                content=denial.notice, ephemeral=True, allowed_mentions=AllowedMentions.none()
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
        cleaned = (self.reason_input.value or "").strip()
        if len(cleaned) < MANDATORY_DOWNVOTE_REASON_MIN_CHARS:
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
                reason_text=cleaned,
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
                reason_tag="other",
                reason_chars=len(cleaned),
                is_asker=result.is_asker,
            )
            await interaction.edit_original_message(
                content=f"已記錄 👎（原因：{cleaned}）\n{FEEDBACK_POLICY_NOTE}",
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


class DownvoteReasonView(LoggedView):
    """Ephemeral 5-button reason picker plus `取消評分` row attached after a thumbs-down vote."""

    interaction_failure_log: ClassVar[str] = "Downvote reason button failed"

    def __init__(self, reply_message_id: int, changed: bool = False) -> None:
        """Initializes the reason picker on row 0 and `取消評分` button on row 1.

        Args:
            reply_message_id (int): Discord message id the user downvoted.
            changed (bool): Whether this press switched an earlier thumbs-up to thumbs-down.
        """
        super().__init__(timeout=FEEDBACK_REASON_VIEW_TIMEOUT_SECONDS)
        self.reply_message_id = reply_message_id
        self.changed = changed
        self.selected_tag: DownvoteReasonTag | None = None
        self.selected_text: str | None = None
        self._reason_buttons: list[_ReasonButton] = []
        for reason_tag, label in DOWNVOTE_REASONS:
            btn = _ReasonButton(reason_tag=reason_tag, label=label)
            self._reason_buttons.append(btn)
            self.add_item(item=btn)
        self.add_item(
            item=_CancelVoteButton(reply_message_id=reply_message_id, expected_vote="down", row=1)
        )

    def apply_selection(
        self, reason_tag: DownvoteReasonTag | None, reason_text: str | None
    ) -> None:
        """Updates internal selection state and highlights the active button."""
        self.selected_tag = reason_tag
        self.selected_text = reason_text
        for btn in self._reason_buttons:
            btn.style = (
                ButtonStyle.primary if btn.reason_tag == reason_tag else ButtonStyle.secondary
            )

    def status_text(self) -> str:
        """Returns the ephemeral message text reflecting the current downvote and reason."""
        prefix = "已改為 👎" if self.changed else "已記錄 👎"
        if self.selected_tag is None:
            headline = f"{prefix}，想順手點個原因嗎?（選填）"
        elif self.selected_tag == "other" and self.selected_text:
            headline = f"{prefix}（其他：{self.selected_text}）"
        else:
            headline = f"{prefix}（{REASON_LABELS[self.selected_tag]}）"
        return f"{headline}\n{FEEDBACK_POLICY_NOTE}"

    async def save_reason(
        self,
        interaction: Interaction[commands.Bot],
        reason_tag: DownvoteReasonTag,
        reason_text: str | None = None,
    ) -> None:
        """Defers `interaction`, persists `reason_tag`/`reason_text`, and updates the ephemeral notice."""
        if interaction.user is None:
            return
        await interaction.response.defer()
        try:
            result = await set_feedback_reason(
                reply_message_id=self.reply_message_id,
                user_id=interaction.user.id,
                reason_tag=reason_tag,
                reason_text=reason_text,
            )
            if not result.updated:
                await interaction.edit_original_message(
                    content="你已變更或取消這則評分", view=None
                )
                return
            self.apply_selection(reason_tag=result.reason_tag, reason_text=result.reason_text)
            logfire.info(
                "gen_reply feedback reason",
                reply_message_id=self.reply_message_id,
                source_message_id=result.source_message_id,
                model=result.model,
                effort=result.effort,
                route=result.route,
                user_id=interaction.user.id,
                reason_tag=result.reason_tag,
                reason_chars=len(result.reason_text or ""),
                is_asker=result.is_asker,
            )
            await interaction.edit_original_message(content=self.status_text(), view=self)
        except Exception as exc:
            # Broad on purpose: deferred reason interactions must surface a notice instead of stalling.
            logfire.error(
                "Failed to save downvote reason",
                reply_message_id=self.reply_message_id,
                user_id=interaction.user.id,
                reason_tag=reason_tag,
                error_type=type(exc).__name__,
                _exc_info=exc,
            )
            with contextlib.suppress(HTTPException):
                await interaction.edit_original_message(content="記錄原因時發生錯誤，請稍後再試")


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

    async def _handle_bystander_downvote_clear(
        self, interaction: Interaction[commands.Bot], reply_message_id: int
    ) -> None:
        """Defers ephemerally and clears a bystander's existing downvote."""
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

    async def _maybe_handle_bystander_downvote(
        self, interaction: Interaction[commands.Bot], reply_message_id: int
    ) -> bool:
        """Handles missing-turn or non-asker `👎` clicks before defer, returning True when handled."""
        if interaction.user is None:
            return True
        # Read-only WAL lookup before ack so new bystander downvotes can open a modal directly.
        lookup = await load_feedback_vote_context(
            reply_message_id=reply_message_id, user_id=interaction.user.id
        )
        if lookup is None:
            await interaction.response.send_message(
                content="這則回覆已超過可評分範圍",
                ephemeral=True,
                allowed_mentions=AllowedMentions.none(),
            )
            return True
        if interaction.user.id == lookup.author_id:
            return False
        if lookup.existing_vote == "down":
            await self._handle_bystander_downvote_clear(
                interaction=interaction, reply_message_id=reply_message_id
            )
            return True
        await interaction.response.send_modal(
            modal=MandatoryDownvoteModal(reply_message_id=reply_message_id, config=self._config)
        )
        return True

    async def _maybe_trigger_button_spam_cooldown(
        self, interaction: Interaction[commands.Bot], reply_message_id: int, vote: FeedbackVote
    ) -> bool:
        """Triggers a temporary cooldown when a non-owner spams feedback buttons, returning True."""
        user = interaction.user
        if user is None:
            return False
        if self._config is not None:
            cooldown_enabled = self._config.cooldown_enabled
            cooldown_seconds = self._config.cooldown_seconds
            cooldown_notice = self._config.cooldown_notice
        else:
            reply = load_bot_config().global_config.reply
            cooldown_enabled = reply.cooldown_enabled
            cooldown_seconds = reply.cooldown_seconds
            cooldown_notice = reply.cooldown_notice
        if not cooldown_enabled:
            return False
        bot = self._bot or getattr(interaction, "client", None)
        if bot is not None and await is_bot_owner(bot=bot, user_id=user.id):
            return False
        if not record_button_press(user_id=user.id):
            return False
        notice = render_restriction_notice(
            template=cooldown_notice,
            reason=BUTTON_SPAM_COOLDOWN_REASON,
            remaining_seconds=cooldown_seconds,
        )
        logfire.info(
            "gen_reply feedback button spam cooldown triggered",
            user_id=user.id,
            user_name=user.name,
            reply_message_id=reply_message_id,
            channel_id=interaction.channel_id,
            guild_id=interaction.guild_id,
            vote=vote,
            cooldown_seconds=cooldown_seconds,
        )
        await interaction.response.send_message(
            content=notice, ephemeral=True, allowed_mentions=AllowedMentions.none()
        )
        await persist_button_spam_cooldown(
            interaction=interaction,
            surface="feedback_button",
            reply_message_id=reply_message_id,
            content=f"vote:{vote}",
            cooldown_seconds=cooldown_seconds,
        )
        return True

    async def _handle_vote(
        self, interaction: Interaction[commands.Bot], vote: FeedbackVote
    ) -> None:
        """Checks bans/cooldowns, routes bystander downvotes to the modal, or toggles in `reply.db`."""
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
            await interaction.response.send_message(
                content=denial.notice, ephemeral=True, allowed_mentions=AllowedMentions.none()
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
        ) or (
            vote == "down"
            and await self._maybe_handle_bystander_downvote(
                interaction=interaction, reply_message_id=reply_message_id
            )
        ):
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
                vote=vote,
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
                vote=vote,
                action=result.action,
                is_asker=result.is_asker,
            )
            if result.action == "clear":
                await interaction.edit_original_message(content="已取消評分")
                return
            if vote == "up":
                headline = "已改為 👍" if result.action == "change" else "已記錄 👍"
                await interaction.edit_original_message(
                    content=f"{headline}\n{FEEDBACK_POLICY_NOTE}",
                    view=UpvoteConfirmView(reply_message_id=reply_message_id),
                )
                return
            reason_view = DownvoteReasonView(
                reply_message_id=reply_message_id, changed=result.action == "change"
            )
            await interaction.edit_original_message(
                content=reason_view.status_text(), view=reason_view
            )
        except Exception as exc:
            # Broad on purpose: deferred button callbacks must finish with a notice on failure.
            logfire.error(
                "Failed to record reply feedback",
                reply_message_id=reply_message_id,
                user_id=interaction.user.id,
                vote=vote,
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
