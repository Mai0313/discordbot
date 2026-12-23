"""Delivers a finished research report and failure status cards into a Discord thread.

Posts the report body as section-chunked plain-text messages (so long reports never hit Discord's
4,000-character Components V2 cap), then sends a Components V2 completion `Container` carrying
the summary, embedded `research.png` (`MediaGallery`), embedded `research.md` (`FileDisplay`),
requester mention, and usage footer. Dismisses the temporary progress status message afterward.
"""

from typing import TYPE_CHECKING
from collections.abc import Sequence

import logfire
from nextcord import File, Object, Message, MessageFlags, AllowedMentions
from nextcord.utils import escape_mentions
from nextcord.components import (
    Component,
    Container,
    Separator,
    FileDisplay,
    TextDisplay,
    MediaGallery,
    UnfurledMedia,
    MediaGalleryItem,
    SeparatorSpacingSize,
)

from discordbot.typings.colors import DISCORD_RED, DISCORD_GREEN
from discordbot.utils.discord_embeds import DISCORD_MESSAGE_LIMIT, clip_to_v2_limits
from discordbot.utils.discord_errors import report_discord_failure
from discordbot.utils.media_delivery import (
    MEDIA_ENVELOPE_MARGIN,
    MediaItem,
    MediaDeliveryPlanner,
    upload_limit_for,
)
from discordbot.utils.discord_markdown import sanitize_discord_markdown
from discordbot.cogs.research.streaming import StaticV2View, dismiss_status_message

if TYPE_CHECKING:
    from nextcord import Thread

    from discordbot.cogs.research.agent import ResearchResult

_FAILURE_REASON_MAX_CHARS = 3500
_FAILURE_REASON_MAX_BYTES = 8_500
_TITLE_MAX_CHARS = 90


def owner_allowed_mentions(owner_id: int) -> AllowedMentions:
    """Returns an `AllowedMentions` policy that permits pinging only `owner_id`.

    Args:
        owner_id (int): Discord user ID of the research requester.
    """
    return AllowedMentions(everyone=False, roles=False, users=[Object(id=owner_id)])


def split_report(text: str, limit: int = DISCORD_MESSAGE_LIMIT) -> list[str]:
    """Returns `text` split into chunks of at most `limit` characters.

    Prefers paragraph breaks, then line breaks, falling back to a hard cut at `limit` only when a
    single line exceeds `limit`.

    Args:
        text (str): Report markdown to split.
        limit (int): Maximum characters per chunk.
    """
    chunks: list[str] = []
    remaining = text.strip()
    while len(remaining) > limit:
        window = remaining[:limit]
        cut = window.rfind("\n\n")
        if cut < limit // 2:
            cut = window.rfind("\n")
        if cut < limit // 2:
            cut = limit
        chunks.append(remaining[:cut].rstrip())
        remaining = remaining[cut:].lstrip()
    if remaining:
        chunks.append(remaining)
    return chunks


def split_report_by_sections(text: str, limit: int = DISCORD_MESSAGE_LIMIT) -> list[str]:
    """Returns `text` split on blank-surrounded `---` thematic breaks and packed under `limit`.

    Drops the thematic-break lines themselves while leaving fenced code blocks, setext headings,
    and table delimiter rows intact. Each section is sub-packed via `split_report`.

    Args:
        text (str): Report markdown to split.
        limit (int): Maximum characters per chunk.
    """
    lines = text.split("\n")
    sections: list[str] = []
    current: list[str] = []
    in_fence = False
    for index, line in enumerate(lines):
        if line.lstrip().startswith("```"):
            in_fence = not in_fence
            current.append(line)
            continue
        prev_blank = index == 0 or lines[index - 1].strip() == ""
        next_blank = index == len(lines) - 1 or lines[index + 1].strip() == ""
        stripped = line.strip()
        is_break = (
            not in_fence
            and prev_blank
            and next_blank
            and len(stripped) >= 3
            and set(stripped) == {"-"}
        )
        if is_break:
            sections.append("\n".join(current))
            current = []
        else:
            current.append(line)
    sections.append("\n".join(current))

    chunks: list[str] = []
    for section in sections:
        chunks.extend(split_report(text=sanitize_discord_markdown(text=section), limit=limit))
    return chunks


def build_completion_container(
    title: str | None,
    owner_id: int,
    footer: str,
    attached_filenames: Sequence[str] = (),
    hosted_urls: Sequence[str] = (),
) -> Container:
    """Builds the Components V2 green completion summary `Container` for a finished report.

    Only embeds `MediaGallery` / `FileDisplay` items whose filenames are present in
    `attached_filenames`, matching the files actually uploaded alongside the message. Keeps a blank
    line directly before `footer` so `USAGE_FOOTER_RE` strips only the usage line on re-ingestion.

    Args:
        title (str | None): Short topic or thread title shown in the card heading, if available.
        owner_id (int): Discord user ID of the requester to ping.
        footer (str): Usage footer subtext line (`-# <agent> · ⬆ ... ⬇ ...`).
        attached_filenames (Sequence[str]): Filenames attached natively on this completion post.
        hosted_urls (Sequence[str]): Fallback hosted URLs for oversized report artifacts, if any.
    """
    clean_title = escape_mentions((title or "").strip())[:_TITLE_MAX_CHARS]
    heading = f"### 🔬 深度研究完成 · {clean_title}" if clean_title else "### 🔬 深度研究完成"
    has_png = "research.png" in attached_filenames
    has_md = "research.md" in attached_filenames
    notice = (
        "完整報告章節已分段發布於上方討論串，完整 Markdown 報告與引用來源請見下方檔案。"
        if has_md
        else "完整報告章節已分段發布於上方討論串。"
    )
    items: list[Component] = [TextDisplay(content=f"{heading}\n{notice}")]
    if has_png:
        items.append(
            MediaGallery(
                items=[MediaGalleryItem(media=UnfurledMedia(url="attachment://research.png"))]
            )
        )
    if has_md:
        items.append(FileDisplay(file=UnfurledMedia(url="attachment://research.md")))
    items.append(Separator(divider=True, spacing=SeparatorSpacingSize.small))
    hosted_lines = ("\n" + "\n".join(hosted_urls)) if hosted_urls else ""
    items.append(TextDisplay(content=f"<@{owner_id}> 報告已整理完畢{hosted_lines}\n\n{footer}"))
    return Container(accent_color=DISCORD_GREEN, components=items)


def build_failure_container(
    label: str, reason: str, owner_id: int, error_type: str | None = None
) -> Container:
    """Builds the Components V2 red failure status `Container` pinging `owner_id`.

    Args:
        label (str): Agent label shown in the heading (e.g. `"Antigravity"`).
        reason (str): User-facing failure explanation (mentions are escaped).
        owner_id (int): Discord user ID of the requester to ping.
        error_type (str | None): Optional exception class name shown in the footer subtext.
    """
    safe_reason = clip_to_v2_limits(
        text=escape_mentions((reason or "未知錯誤").strip() or "未知錯誤"),
        max_utf16=_FAILURE_REASON_MAX_CHARS,
        max_bytes=_FAILURE_REASON_MAX_BYTES,
        notice="…",
    )
    header = f"### ❌ 深度研究失敗 · {label}\n{safe_reason}"
    footer_line = (
        f"-# 錯誤類型: `{error_type}` · <@{owner_id}>" if error_type else f"-# <@{owner_id}>"
    )
    return Container(
        accent_color=DISCORD_RED,
        components=[
            TextDisplay(content=header),
            Separator(divider=True, spacing=SeparatorSpacingSize.small),
            TextDisplay(content=footer_line),
        ],
    )


async def deliver_report(  # noqa: PLR0913 -- the report body plus its completion-card inputs
    thread: "Thread",
    status: Message | None,
    owner_id: int,
    result: "ResearchResult",
    footer: str,
    media_delivery: MediaDeliveryPlanner,
    label: str = "Antigravity",
) -> None:
    """Delivers the completed research report and its V2 completion card into `thread`.

    Posts the report body as section-chunked plain-text messages, then sends a Components V2
    completion `Container` carrying `research.png` (`MediaGallery`), `research.md` (`FileDisplay`),
    the requester mention, and `footer`. Oversized files are hosted via `media_delivery` or omitted
    with a warning. Dismisses `status` afterward.

    Args:
        thread (Thread): Destination research thread.
        status (Message | None): Opening progress status message to dismiss after delivery.
        owner_id (int): Discord user ID of the requester to ping on completion.
        result (ResearchResult): Completed research result containing markdown and optional chart.
        footer (str): Usage footer appended to the completion card.
        media_delivery (MediaDeliveryPlanner): Planner for attaching or hosting report files.
        label (str): Agent label used if dismissing `status` falls back to an edit.
    """
    report = result.report_text.strip() or "(the research returned no report text)"
    chunks = split_report_by_sections(text=report) or ["(empty report)"]
    # Plan research.md before research.png against a shared remaining budget so .md keeps native
    # priority while combined attachments stay within upload_limit - MEDIA_ENVELOPE_MARGIN.
    remaining_limit = upload_limit_for(guild=thread.guild)
    items: list[MediaItem] = [MediaItem(source=report.encode("utf-8"), filename="research.md")]
    if result.image_bytes is not None:
        items.append(MediaItem(source=result.image_bytes, filename="research.png"))
    files: list[File] = []
    attached_filenames: list[str] = []
    hosted_urls: list[str] = []
    for item in items:
        item_plan = await media_delivery.plan(
            items=[item], upload_limit=remaining_limit, envelope_margin=MEDIA_ENVELOPE_MARGIN
        )
        remaining_limit = max(remaining_limit - sum(native.size for native in item_plan.native), 0)
        for native in item_plan.native:
            files.append(native.to_file())
            attached_filenames.append(native.filename)
        hosted_urls.extend(item_plan.hosted_urls)
        if item_plan.dropped_items:
            logfire.warn(
                "research report file too big to attach and not hosted; left out",
                thread_id=thread.id,
                filename=item.filename,
            )

    body_mentions = AllowedMentions.none()
    for index, chunk in enumerate(chunks):
        try:
            await thread.send(content=chunk, allowed_mentions=body_mentions)
        except Exception as exc:
            # Broad: best-effort chunk post must not abort the completion card or phase release.
            report_discord_failure(
                error=exc,
                not_found_message="failed to post research report message",
                not_found_level="warn",
                not_found_exc_info=True,
                forbidden_message="research thread refused a report message",
                other_message="failed to post research report message",
                other_level="warn",
                thread_id=thread.id,
                chunk_index=index,
            )

    raw_title = getattr(thread, "name", None)
    container = build_completion_container(
        title=raw_title if isinstance(raw_title, str) else None,
        owner_id=owner_id,
        footer=footer,
        attached_filenames=attached_filenames,
        hosted_urls=hosted_urls,
    )
    allowed_mentions = owner_allowed_mentions(owner_id=owner_id)
    flags = MessageFlags(is_components_v2=True)
    view = StaticV2View(components=[container])
    try:
        if files:
            await thread.send(
                view=view, flags=flags, files=files, allowed_mentions=allowed_mentions
            )
        else:
            await thread.send(view=view, flags=flags, allowed_mentions=allowed_mentions)
    except Exception as exc:
        # Broad: best-effort final send must not abort phase bookkeeping; losing the completion
        # card drops the attachments, ping, and footer.
        report_discord_failure(
            error=exc,
            not_found_message="failed to post research completion card",
            not_found_level="error",
            not_found_exc_info=True,
            forbidden_message="research thread refused the completion card",
            other_message="failed to post research completion card",
            other_level="error",
            thread_id=thread.id,
            is_last=True,
            has_files=bool(files),
        )

    await dismiss_status_message(status=status, thread=thread, label=label, failed=False)
