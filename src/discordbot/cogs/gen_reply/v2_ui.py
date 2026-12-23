"""Components V2 builders for error/restriction system notice cards and V2 text readback."""

from typing import TYPE_CHECKING, Final, cast
from collections.abc import Sequence

from nextcord import Interaction, MessageFlags, AllowedMentions
from nextcord.ext import commands
from nextcord.components import (
    Section,
    Component,
    Container,
    Separator,
    TextDisplay,
    SeparatorSpacingSize,
)

from discordbot.utils.ai_ban import AccessRestriction
from discordbot.typings.colors import DISCORD_RED
from discordbot.utils.logged_ui import LoggedView
from discordbot.utils.discord_embeds import (
    DISCORD_MESSAGE_LIMIT,
    DISCORD_V2_BYTE_LIMIT,
    utf16_length,
    clip_to_v2_limits,
    clip_to_utf16_limit,
    json_utf8_byte_length,
)
from discordbot.utils.llm_transcript import without_usage_footer
from discordbot.utils.discord_components import v2_tree_utf8_bytes

if TYPE_CHECKING:
    from nextcord.types.components import ActionRow as ActionRowPayload

# Discord per-message Components V2 TextDisplay UTF-16 cap.
DISCORD_V2_TEXT_LIMIT: Final[int] = 4_000
# Amber warning accent for cooldown / over-quota system notice cards.
SYSTEM_WARN_COLOR: Final[int] = 0xF0B232

_FAILURE_HEADING: Final[str] = "### ⚠️ 暫時無法產生回覆"
_DEFAULT_FAILURE_NOTICE: Final[str] = "發生未知錯誤，請稍後再試。"
_MIN_FAILURE_ERROR_UTF16: Final[int] = 64
_MIN_FAILURE_ERROR_BYTES: Final[int] = 192

_RESTRICTION_STYLES: Final[dict[AccessRestriction, tuple[int, str]]] = {
    "ban": (DISCORD_RED, "### ⛔ 帳號已被停權"),
    "cooldown": (SYSTEM_WARN_COLOR, "### 🧊 AI 冷靜期生效中"),
    "quota": (SYSTEM_WARN_COLOR, "### ⏳ 本輪 AI 額度已用完"),
}


class V2StaticView(LoggedView):
    """Non-interactive Components V2 carrier for `Message.reply`, `Channel.send`, and `Message.edit`.

    `nextcord 3.2.0` accepts `components=` only on interactions and webhooks; message sends and
    edits serialize raw component payloads exclusively through `View.to_components`. Setting
    `timeout=None`, `prevent_update=False`, and stopping immediately keeps these views out of
    nextcord's `ViewStore` while still satisfying `LoggedView` guards.
    """

    def __init__(self, components: Sequence[Component]) -> None:
        """Initializes the stopped wrapper holding top-level V2 components.

        Args:
            components (Sequence[Component]): Top-level Components V2 items to serialize.
        """
        super().__init__(timeout=None, prevent_update=False)
        self.v2_components: tuple[Component, ...] = tuple(components)
        self.stop()

    def to_components(self) -> "list[ActionRowPayload]":
        """Serializes held V2 components to Discord API payload dictionaries."""
        # nextcord's base View signature narrows to ActionRowPayload even though Discord accepts
        # any top-level ComponentPayload when MessageFlags.is_components_v2 is set.
        return cast("list[ActionRowPayload]", [item.to_dict() for item in self.v2_components])


def v2_message_flags(ephemeral: bool = False) -> MessageFlags:
    """Returns `MessageFlags` with `is_components_v2=True` and optional `ephemeral`.

    Args:
        ephemeral (bool): Whether to set the ephemeral flag alongside `is_components_v2`.
    """
    return MessageFlags(is_components_v2=True, ephemeral=ephemeral)


def _collect_text_displays(components: Sequence[Component], parts: list[str]) -> None:
    """Appends non-empty stripped `TextDisplay.content` strings in reading order."""
    for component in components:
        if isinstance(component, TextDisplay):
            if isinstance(component.content, str) and (stripped := component.content.strip()):
                parts.append(stripped)
        elif isinstance(component, (Container, Section)):
            _collect_text_displays(components=component.components, parts=parts)


def extract_component_text_without_usage_footer(components: Sequence[Component]) -> str:
    r"""Returns V2 `TextDisplay` text in reading order with any trailing bot usage footer stripped.

    Handles both single-block footers (`body\\n\\n-# model...`) and separate bottom `TextDisplay`
    footer blocks preceded by a `Separator`, `ActionRow`, or media element.

    Args:
        components (Sequence[Component]): Message or snapshot components to inspect.
    """
    parts: list[str] = []
    _collect_text_displays(components=components, parts=parts)
    if not parts:
        return ""
    # Strip the last TextDisplay on its own first so a standalone footer separated from the body
    # by a Separator or ActionRow still anchors `USAGE_FOOTER_RE` cleanly.
    last_cleaned = without_usage_footer(text=parts[-1])
    if last_cleaned:
        parts[-1] = last_cleaned
    else:
        parts.pop()
    if not parts:
        return ""
    return without_usage_footer(text="\n".join(parts))


def failure_notice_overhead_utf16(friendly_error: str, error_type: str) -> int:
    """Returns UTF-16 length of the failure notice text displays excluding any partial body.

    Args:
        friendly_error (str): User-facing error message.
        error_type (str): Exception class name displayed in the footer subtext.
    """
    clean_error = (friendly_error or "").strip() or _DEFAULT_FAILURE_NOTICE
    clean_type = (error_type or "").strip() or "Exception"
    header = f"{_FAILURE_HEADING}\n{clean_error}"
    footer = f"-# 錯誤類型: `{clean_type}`"
    return utf16_length(value=header) + utf16_length(value=footer)


def failure_notice_overhead_bytes(friendly_error: str, error_type: str) -> int:
    """Returns unclipped serialized JSON byte overhead of a failure notice excluding partial body.

    Mirrors `failure_notice_overhead_utf16` by measuring the unclipped error block so callers can
    detect when `friendly_error` alone leaves no room for `partial_body`.

    Args:
        friendly_error (str): User-facing error message.
        error_type (str): Exception class name displayed in the footer subtext.
    """
    clean_error = (friendly_error or "").strip() or _DEFAULT_FAILURE_NOTICE
    clean_type = (error_type or "").strip() or "Exception"
    container = Container(
        accent_color=DISCORD_RED,
        components=[
            TextDisplay(content=" "),
            Separator(divider=True, spacing=SeparatorSpacingSize.small),
            TextDisplay(content=f"{_FAILURE_HEADING}\n{clean_error}"),
            Separator(divider=True, spacing=SeparatorSpacingSize.small),
            TextDisplay(content=f"-# 錯誤類型: `{clean_type}`"),
        ],
    )
    # Replacing the 1-byte space placeholder with `partial` adds `json_utf8_byte_length(partial)`.
    return v2_tree_utf8_bytes(components=[container]) - 1


def build_failure_notice_container(
    friendly_error: str, error_type: str, partial_body: str | None = None
) -> Container:
    """Builds the red Components V2 error notice `Container`, optionally keeping `partial_body`.

    Args:
        friendly_error (str): User-facing explanation returned by `extract_friendly_error`.
        error_type (str): Exception class name shown in the bottom subtext line.
        partial_body (str | None): Optional partial answer text streamed before failure.
    """
    clean_error = (friendly_error or "").strip() or _DEFAULT_FAILURE_NOTICE
    clean_type = (error_type or "").strip() or "Exception"
    footer = f"-# 錯誤類型: `{clean_type}`"
    prefix = f"{_FAILURE_HEADING}\n"

    clean_partial = partial_body or ""
    reserved_utf16 = utf16_length(value=prefix) + utf16_length(value=footer)
    if clean_partial:
        skeleton_with_partial = Container(
            accent_color=DISCORD_RED,
            components=[
                TextDisplay(content=" "),
                Separator(divider=True, spacing=SeparatorSpacingSize.small),
                TextDisplay(content=prefix),
                Separator(divider=True, spacing=SeparatorSpacingSize.small),
                TextDisplay(content=footer),
            ],
        )
        base_bytes = v2_tree_utf8_bytes(components=[skeleton_with_partial]) - 1
        # Preserve partial answer text when fitting alongside the error block under UTF-16 and byte caps.
        error_reserve_utf16 = min(utf16_length(value=clean_error), _MIN_FAILURE_ERROR_UTF16)
        error_reserve_bytes = min(
            json_utf8_byte_length(value=clean_error), _MIN_FAILURE_ERROR_BYTES
        )
        max_partial_utf16 = max(0, DISCORD_V2_TEXT_LIMIT - reserved_utf16 - error_reserve_utf16)
        max_partial_bytes = max(0, DISCORD_V2_BYTE_LIMIT - base_bytes - error_reserve_bytes)
        clean_partial = clip_to_v2_limits(
            text=clean_partial,
            max_utf16=max_partial_utf16,
            max_bytes=max_partial_bytes,
            notice="…",
        )
        reserved_utf16 += utf16_length(value=clean_partial)

    skeleton_items: list[Component] = []
    if clean_partial:
        skeleton_items.append(TextDisplay(content=clean_partial))
        skeleton_items.append(Separator(divider=True, spacing=SeparatorSpacingSize.small))
    skeleton_items.extend((
        TextDisplay(content=prefix),
        Separator(divider=True, spacing=SeparatorSpacingSize.small),
        TextDisplay(content=footer),
    ))
    error_base_bytes = v2_tree_utf8_bytes(
        components=[Container(accent_color=DISCORD_RED, components=skeleton_items)]
    )
    error_utf16_budget = max(1, DISCORD_V2_TEXT_LIMIT - reserved_utf16)
    error_byte_budget = max(1, DISCORD_V2_BYTE_LIMIT - error_base_bytes)
    clipped_error = clip_to_v2_limits(
        text=clean_error, max_utf16=error_utf16_budget, max_bytes=error_byte_budget, notice="…"
    )

    items: list[Component] = []
    if clean_partial:
        items.append(TextDisplay(content=clean_partial))
        items.append(Separator(divider=True, spacing=SeparatorSpacingSize.small))
    items.append(TextDisplay(content=f"{prefix}{clipped_error}"))
    items.append(Separator(divider=True, spacing=SeparatorSpacingSize.small))
    items.append(TextDisplay(content=footer))
    return Container(accent_color=DISCORD_RED, components=items)


def render_failure_notice_plain_text(friendly_error: str, error_type: str) -> str:
    """Renders a clipped plain-text failure notice fallback when Discord refuses V2 with 403.

    Args:
        friendly_error (str): User-facing explanation returned by `extract_friendly_error`.
        error_type (str): Exception class name shown in the bottom subtext line.
    """
    clean_error = (friendly_error or "").strip() or _DEFAULT_FAILURE_NOTICE
    clean_type = (error_type or "").strip() or "Exception"
    text = f"{_FAILURE_HEADING}\n{clean_error}\n-# 錯誤類型: `{clean_type}`"
    return clip_to_utf16_limit(text=text, limit=DISCORD_MESSAGE_LIMIT, notice="…")


def _split_notice_footer(notice: str) -> tuple[str, str]:
    """Splits trailing `-# ` metadata lines off `notice` while preserving all configured wording."""
    lines = notice.strip().splitlines()
    footer_lines: list[str] = []
    while lines and lines[-1].strip().startswith("-# "):
        footer_lines.append(lines.pop().strip())
    footer_lines.reverse()
    body_text = "\n".join(lines).strip()
    footer_text = "\n".join(footer_lines)
    return body_text, footer_text


def build_restriction_notice_container(restriction: AccessRestriction, notice: str) -> Container:
    """Wraps a configured ban, cooldown, or over-quota notice in a V2 system status `Container`.

    Preserves every configured line of `notice` verbatim (including `{reason}`, `{remaining}`,
    `{reset_at}`, and custom operator overrides).

    Args:
        restriction (AccessRestriction): Restriction category (`"ban"`, `"cooldown"`, or `"quota"`).
        notice (str): Rendered notice text produced from `config.toml` templates.
    """
    accent_color, heading = _RESTRICTION_STYLES[restriction]
    body_text, footer_text = _split_notice_footer(notice=notice)

    if body_text and footer_text:
        skeleton = Container(
            accent_color=accent_color,
            components=[
                TextDisplay(content=f"{heading}\n"),
                Separator(divider=True, spacing=SeparatorSpacingSize.small),
                TextDisplay(content=""),
            ],
        )
        available_bytes = max(1, DISCORD_V2_BYTE_LIMIT - v2_tree_utf8_bytes(components=[skeleton]))
        footer_utf16_budget = min(utf16_length(value=footer_text), DISCORD_V2_TEXT_LIMIT // 2)
        clipped_footer = clip_to_v2_limits(
            text=footer_text,
            max_utf16=footer_utf16_budget,
            max_bytes=available_bytes // 2,
            notice="…",
        )
        body_utf16_budget = max(
            1,
            DISCORD_V2_TEXT_LIMIT
            - utf16_length(value=clipped_footer)
            - utf16_length(value=f"{heading}\n"),
        )
        footer_skeleton = Container(
            accent_color=accent_color,
            components=[
                TextDisplay(content=f"{heading}\n"),
                Separator(divider=True, spacing=SeparatorSpacingSize.small),
                TextDisplay(content=clipped_footer),
            ],
        )
        body_byte_budget = max(
            1, DISCORD_V2_BYTE_LIMIT - v2_tree_utf8_bytes(components=[footer_skeleton])
        )
        clipped_body = clip_to_v2_limits(
            text=body_text, max_utf16=body_utf16_budget, max_bytes=body_byte_budget, notice="…"
        )
        return Container(
            accent_color=accent_color,
            components=[
                TextDisplay(content=f"{heading}\n{clipped_body}"),
                Separator(divider=True, spacing=SeparatorSpacingSize.small),
                TextDisplay(content=clipped_footer),
            ],
        )

    full_notice = notice.strip()
    if full_notice:
        single_skeleton = Container(
            accent_color=accent_color, components=[TextDisplay(content=f"{heading}\n")]
        )
        utf16_budget = max(1, DISCORD_V2_TEXT_LIMIT - utf16_length(value=f"{heading}\n"))
        byte_budget = max(
            1, DISCORD_V2_BYTE_LIMIT - v2_tree_utf8_bytes(components=[single_skeleton])
        )
        clipped = clip_to_v2_limits(
            text=full_notice, max_utf16=utf16_budget, max_bytes=byte_budget, notice="…"
        )
        text = f"{heading}\n{clipped}"
    else:
        text = heading
    return Container(accent_color=accent_color, components=[TextDisplay(content=text)])


async def send_v2_ephemeral_notice(
    interaction: Interaction[commands.Bot], container: Container
) -> None:
    """Sends an ephemeral Components V2 `Container` as the initial interaction response.

    Args:
        interaction (Interaction[commands.Bot]): Unacknowledged interaction to reply to.
        container (Container): Components V2 system notice container to display.
    """
    await interaction.response.send_message(
        components=[container],
        flags=v2_message_flags(ephemeral=True),
        ephemeral=True,
        allowed_mentions=AllowedMentions.none(),
    )


async def send_v2_ephemeral_followup(
    interaction: Interaction[commands.Bot], container: Container
) -> None:
    """Sends an ephemeral Components V2 `Container` resolving a deferred interaction.

    Args:
        interaction (Interaction[commands.Bot]): Deferred interaction to follow up on.
        container (Container): Components V2 system notice container to display.
    """
    await interaction.followup.send(  # ty: ignore[no-matching-overload] -- nextcord 3.2.0 Webhook.send overloads omit components
        components=[container],
        flags=v2_message_flags(ephemeral=True),
        ephemeral=True,
        allowed_mentions=AllowedMentions.none(),
    )
