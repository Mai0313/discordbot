"""Tests for delivering a research report: splitting, V2 completion/failure cards, files, footer."""

from io import BytesIO
import json
from types import SimpleNamespace
from typing import TYPE_CHECKING, cast
from pathlib import Path

import pytest
from nextcord import File, Thread, MessageFlags, AllowedMentions
from nextcord.http import HTTPClient
from nextcord.components import Separator, FileDisplay, TextDisplay, MediaGallery

if TYPE_CHECKING:
    from nextcord.types.components import Component as ComponentPayload

from discordbot.cogs.research import agent
from discordbot.typings.colors import DISCORD_RED, DISCORD_GREEN
from discordbot.utils.llm_transcript import render_usage_footer, without_usage_footer
from discordbot.utils.media_delivery import MEDIA_ENVELOPE_MARGIN
from discordbot.cogs.research.delivery import (
    split_report,
    deliver_report,
    owner_allowed_mentions,
    build_failure_container,
    split_report_by_sections,
    build_completion_container,
)
from discordbot.cogs.research.streaming import StaticV2View

from tests.helpers.casting import as_message, make_forbidden
from tests.helpers.research import _THREAD_ID, _v2_text, _RunStatus, _RunThread, _v2_container
from tests.helpers.link_sources import hosting_planner, hosting_off_planner
from tests.helpers.logfire_capture import capture_logs

# ----- delivery splitting -------------------------------------------------------------------


def test_split_report_keeps_short_text_as_one_chunk() -> None:
    assert split_report(text="short report") == ["short report"]


def test_split_report_prefers_paragraph_boundaries() -> None:
    para_a = "A" * 1200
    para_b = "B" * 1200
    chunks = split_report(text=f"{para_a}\n\n{para_b}")
    assert len(chunks) == 2
    assert chunks[0] == para_a
    assert chunks[1] == para_b


def test_split_report_hard_cuts_an_oversized_line() -> None:
    chunks = split_report(text="C" * 5000, limit=2000)
    assert all(len(chunk) <= 2000 for chunk in chunks)
    assert "".join(chunks) == "C" * 5000


def test_split_report_by_sections_splits_on_thematic_breaks() -> None:
    chunks = split_report_by_sections(text="## A\n\nAlpha body\n\n---\n\n## B\n\nBeta body")
    assert chunks == ["## A\n\nAlpha body", "## B\n\nBeta body"]


def test_split_report_by_sections_subsplits_oversized_section() -> None:
    chunks = split_report_by_sections(text="intro\n\n---\n\n" + "X" * 2500, limit=2000)
    assert chunks[0] == "intro"
    assert all(len(chunk) <= 2000 for chunk in chunks)
    assert "".join(chunks[1:]) == "X" * 2500
    assert len(chunks) == 3


def test_split_report_by_sections_falls_back_to_paragraph_packing() -> None:
    text = f"{'A' * 1200}\n\n{'B' * 1200}"
    assert split_report_by_sections(text=text) == split_report(text=text)


def test_split_report_by_sections_ignores_break_inside_code_fence() -> None:
    chunks = split_report_by_sections(text="before\n\n```\n---\n```\n\nafter")
    assert len(chunks) == 1
    assert "---" in chunks[0]


def test_split_report_by_sections_keeps_table_delimiter_row() -> None:
    chunks = split_report_by_sections(text="| Col | Val |\n| --- | --- |\n| a | 1 |")
    assert len(chunks) == 1


def test_split_report_by_sections_keeps_setext_heading() -> None:
    chunks = split_report_by_sections(text="Heading\n---\n\nbody")
    assert len(chunks) == 1


def test_split_report_by_sections_drops_empty_sections() -> None:
    chunks = split_report_by_sections(text="---\n\nonly body\n\n---")
    assert chunks == ["only body"]


def test_owner_allowed_mentions_blocks_everyone_and_roles() -> None:
    mentions = owner_allowed_mentions(owner_id=42)
    assert mentions.everyone is False
    assert mentions.roles is False
    users = mentions.users
    assert isinstance(users, list)
    assert [obj.id for obj in users] == [42]


# ----- V2 card builders & nextcord multipart serialization ----------------------------------


async def test_completion_container_serializes_with_nextcord_multipart_form() -> None:
    """`MediaGallery` and `FileDisplay` serialize cleanly alongside uploaded `File` objects."""
    container = build_completion_container(
        title="Python 設定格式評比",
        owner_id=7,
        footer="-# antigravity-preview-09-2026 · ⬆ 1,234 ⬇ 567",
        attached_filenames=("research.md", "research.png"),
    )
    assert container.accent_color == DISCORD_GREEN
    types = [type(child) for child in container.components]
    assert types == [TextDisplay, MediaGallery, FileDisplay, Separator, TextDisplay]

    view = StaticV2View(components=[container])
    http = object.__new__(HTTPClient)
    form = http.get_message_multipart_form(
        payload={"tts": False, "attachments": []},
        files=[
            File(fp=BytesIO(b"# Report"), filename="research.md"),
            File(fp=BytesIO(b"PNG"), filename="research.png"),
        ],
        content=None,
        components=cast("list[ComponentPayload]", view.to_components()),
        flags=MessageFlags(is_components_v2=True).value,
        allowed_mentions=owner_allowed_mentions(owner_id=7).to_dict(),
    )
    payload_json = json.loads(form[-1]["value"])
    assert payload_json["flags"] == MessageFlags(is_components_v2=True).value
    assert "content" not in payload_json
    assert "embeds" not in payload_json
    assert [att["filename"] for att in payload_json["attachments"]] == [
        "research.md",
        "research.png",
    ]
    container_dict = payload_json["components"][0]
    assert container_dict["type"] == 17
    assert container_dict["accent_color"] == DISCORD_GREEN
    assert container_dict["components"][1] == {
        "type": 12,
        "items": [{"media": {"url": "attachment://research.png"}}],
    }
    assert container_dict["components"][2] == {
        "type": 13,
        "file": {"url": "attachment://research.md"},
    }


def test_failure_container_renders_red_v2_card_and_escapes_mentions() -> None:
    with_error = build_failure_container(
        label="Antigravity", reason="boom @everyone", owner_id=9, error_type="APIError"
    )
    assert with_error.accent_color == DISCORD_RED
    assert [type(child) for child in with_error.components] == [
        TextDisplay,
        Separator,
        TextDisplay,
    ]
    header = cast("TextDisplay", with_error.components[0]).content
    footer = cast("TextDisplay", with_error.components[2]).content
    assert header.startswith("### ❌ 深度研究失敗 · Antigravity\n")
    assert "@everyone" not in header
    assert footer == "-# 錯誤類型: `APIError` · <@9>"

    without_error = build_failure_container(label="Antigravity", reason="研究被取消了", owner_id=9)
    assert cast("TextDisplay", without_error.components[2]).content == "-# <@9>"


# ----- delivery flow ------------------------------------------------------------------------


def _completed_result(report_text: str, image_bytes: bytes | None = None) -> agent.ResearchResult:
    return agent.ResearchResult(
        status="completed", report_text=report_text, image_bytes=image_bytes
    )


async def test_delivery_posts_plain_chunks_then_v2_completion_card_and_dismisses_status() -> None:
    thread = _RunThread(name="Python 設定格式評比")
    status = _RunStatus(thread=thread, flags=MessageFlags(is_components_v2=True))
    footer = "-# antigravity-preview-09-2026 · ⬆ 0 ⬇ 0 · $0.00000000"

    await deliver_report(
        thread=cast("Thread", thread),
        status=as_message(fake=status),
        owner_id=1,
        result=_completed_result(report_text="X" * 1990),
        footer=footer,
        media_delivery=hosting_off_planner(),
    )

    # First post: plain-text body chunk (never exceeds 2000 chars, never pings anyone).
    assert len(thread.writes) == 2
    body_write, card_write = thread.writes
    assert len(str(body_write["content"])) == 1990
    body_mentions = cast("AllowedMentions", body_write["allowed_mentions"])
    assert body_mentions.everyone is False
    assert body_mentions.roles is False
    assert body_mentions.users is False

    # Second post: V2 green completion card with FileDisplay, owner ping, and usage footer.
    assert "content" not in card_write
    assert "embed" not in card_write
    assert cast("MessageFlags", card_write["flags"]).is_components_v2 is True
    container = _v2_container(write=card_write)
    assert container.accent_color == DISCORD_GREEN
    assert any(isinstance(child, FileDisplay) for child in container.components)
    assert not any(isinstance(child, MediaGallery) for child in container.components)
    card_text = _v2_text(write=card_write)
    assert "### 🔬 深度研究完成 · Python 設定格式評比" in card_text
    assert "<@1>" in card_text
    assert footer in card_text
    assert [file.filename for file in cast("list[File]", card_write["files"])] == ["research.md"]
    card_mentions = cast("AllowedMentions", card_write["allowed_mentions"])
    assert card_mentions.everyone is False
    assert card_mentions.roles is False
    assert isinstance(card_mentions.users, list)
    assert [user.id for user in card_mentions.users] == [1]

    # Opening progress status card is cleaned up once delivery finishes.
    assert status.deleted is True


async def test_delivery_hosts_oversized_report_file(tmp_path: Path) -> None:
    """A report file too big to attach is hosted and linked in the V2 card instead of FileDisplay."""
    thread = _RunThread()
    status = _RunStatus(thread=thread, flags=MessageFlags(is_components_v2=True))
    thread.guild = SimpleNamespace(filesize_limit=4)  # tiny ceiling so research.md is oversize
    await deliver_report(
        thread=cast("Thread", thread),
        status=as_message(fake=status),
        owner_id=1,
        result=_completed_result(report_text="# Report\nbody"),
        footer="-# footer",
        media_delivery=hosting_planner(serve_dir=tmp_path),
    )
    card_write = thread.writes[-1]
    assert not card_write.get("files")
    container = _v2_container(write=card_write)
    assert not any(isinstance(child, FileDisplay) for child in container.components)
    card_text = _v2_text(write=card_write)
    assert any(line.startswith("https://media.test/") for line in card_text.splitlines())


async def test_delivery_shares_remaining_budget_and_envelope_margin_across_md_and_png(
    tmp_path: Path,
) -> None:
    """Combined md + png respect `upload_limit - MEDIA_ENVELOPE_MARGIN` while prioritizing `.md`."""
    usable_limit = MEDIA_ENVELOPE_MARGIN + 100

    # Hosting on: .md (70 B) stays native FileDisplay, .png (50 B) overflows -> hosted URL.
    hosted_thread = _RunThread()
    hosted_thread.guild = SimpleNamespace(filesize_limit=usable_limit)
    await deliver_report(
        thread=cast("Thread", hosted_thread),
        status=as_message(fake=_RunStatus(thread=hosted_thread)),
        owner_id=1,
        result=_completed_result(report_text="R" * 70, image_bytes=b"x" * 50),
        footer="-# footer",
        media_delivery=hosting_planner(serve_dir=tmp_path),
    )
    hosted_card = hosted_thread.writes[-1]
    hosted_files = hosted_card["files"]
    assert isinstance(hosted_files, list)
    assert [file.filename for file in hosted_files] == ["research.md"]
    hosted_container = _v2_container(write=hosted_card)
    assert any(isinstance(child, FileDisplay) for child in hosted_container.components)
    assert not any(isinstance(child, MediaGallery) for child in hosted_container.components)
    assert any(
        line.startswith("https://media.test/") and line.endswith(".png")
        for line in _v2_text(write=hosted_card).splitlines()
    )

    # Hosting off: .md stays native, .png drops cleanly (no MediaGallery referencing missing file).
    drop_thread = _RunThread()
    drop_thread.guild = SimpleNamespace(filesize_limit=usable_limit)
    await deliver_report(
        thread=cast("Thread", drop_thread),
        status=as_message(fake=_RunStatus(thread=drop_thread)),
        owner_id=1,
        result=_completed_result(report_text="R" * 70, image_bytes=b"x" * 50),
        footer="-# footer",
        media_delivery=hosting_off_planner(),
    )
    drop_card = drop_thread.writes[-1]
    drop_files = drop_card["files"]
    assert isinstance(drop_files, list)
    assert [file.filename for file in drop_files] == ["research.md"]
    assert not any(
        isinstance(child, MediaGallery) for child in _v2_container(write=drop_card).components
    )

    # When both fit inside `upload_limit - MEDIA_ENVELOPE_MARGIN`, both attach and embed in V2.
    fit_thread = _RunThread()
    fit_thread.guild = SimpleNamespace(filesize_limit=usable_limit)
    await deliver_report(
        thread=cast("Thread", fit_thread),
        status=as_message(fake=_RunStatus(thread=fit_thread)),
        owner_id=1,
        result=_completed_result(report_text="R" * 40, image_bytes=b"x" * 60),
        footer="-# footer",
        media_delivery=hosting_off_planner(),
    )
    fit_card = fit_thread.writes[-1]
    fit_files = fit_card["files"]
    assert isinstance(fit_files, list)
    assert [file.filename for file in fit_files] == ["research.md", "research.png"]
    fit_container = _v2_container(write=fit_card)
    assert any(isinstance(child, MediaGallery) for child in fit_container.components)
    assert any(isinstance(child, FileDisplay) for child in fit_container.components)


async def test_delivery_names_a_report_file_it_leaves_out(monkeypatch: pytest.MonkeyPatch) -> None:
    """With hosting off, a file too big to attach is left out, and the log says which one."""
    warns = capture_logs(monkeypatch=monkeypatch, level="warn")
    thread = _RunThread()
    status = _RunStatus(thread=thread)
    thread.guild = SimpleNamespace(filesize_limit=4)  # tiny ceiling so research.md is oversize
    await deliver_report(
        thread=cast("Thread", thread),
        status=as_message(fake=status),
        owner_id=1,
        result=_completed_result(report_text="# Report\nbody"),
        footer="-# footer",
        media_delivery=hosting_off_planner(),
    )
    assert not thread.writes[-1].get("files")
    assert [fields for _, fields in warns] == [
        {"thread_id": _THREAD_ID, "filename": "research.md"}
    ]


@pytest.mark.parametrize(
    ("report_text", "hosted"),
    [("# Report\nbody", False), ("X" * 1990, False), ("# Report\nbody", True)],
    ids=["short", "near_limit", "hosted_file"],
)
async def test_a_delivered_reports_usage_footer_never_reaches_the_bots_history(
    tmp_path: Path, report_text: str, hosted: bool
) -> None:
    """The V2 completion card's text strips only its usage footer under `without_usage_footer`."""
    thread = _RunThread()
    status = _RunStatus(thread=thread, flags=MessageFlags(is_components_v2=True))
    planner = hosting_off_planner()
    if hosted:
        thread.guild = SimpleNamespace(filesize_limit=4)
        planner = hosting_planner(serve_dir=tmp_path)
    footer, _ = render_usage_footer(
        model_name="m", label="antigravity-preview-09-2026", input_tokens=1234, output_tokens=567
    )
    await deliver_report(
        thread=cast("Thread", thread),
        status=as_message(fake=status),
        owner_id=1,
        result=_completed_result(report_text=report_text),
        footer=footer,
        media_delivery=planner,
    )
    card_text = _v2_text(write=thread.writes[-1])
    assert footer in card_text
    cleaned = without_usage_footer(text=card_text)
    assert "⬆" not in cleaned
    assert cleaned == card_text.replace(f"\n\n{footer}", "").strip()


async def test_a_refused_report_is_a_warn_even_on_its_completion_card(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The completion card logs `error` for a real failure, but a refusal is the server's setting."""
    warns = capture_logs(monkeypatch=monkeypatch, level="warn")
    errors = capture_logs(monkeypatch=monkeypatch, level="error")
    thread = _RunThread(error=make_forbidden(message="Missing Permissions"), status_posts=False)

    await deliver_report(
        thread=cast("Thread", thread),
        status=None,
        owner_id=1,
        result=_completed_result(report_text="report"),
        footer="-# footer",
        media_delivery=hosting_off_planner(),
    )

    assert errors == []
    assert [fields for _, fields in warns] == [
        {"thread_id": _THREAD_ID, "chunk_index": 0, "code": 0, "error_type": "Forbidden"},
        {
            "thread_id": _THREAD_ID,
            "is_last": True,
            "has_files": True,
            "code": 0,
            "error_type": "Forbidden",
        },
    ]


async def test_delivery_sanitizes_discord_chunks_while_keeping_raw_research_md() -> None:
    """Discord chunks drop horizontal rules and fix CJK bold while `research.md` stays raw."""
    thread = _RunThread(name="研究測試")
    status = _RunStatus(thread=thread, flags=MessageFlags(is_components_v2=True))
    raw_report = "## 第一節\n\n這是**「結論（甲）」**：說明\n\n***\n\n第二段"

    await deliver_report(
        thread=cast("Thread", thread),
        status=as_message(fake=status),
        owner_id=1,
        result=_completed_result(report_text=raw_report),
        footer="-# footer",
        media_delivery=hosting_off_planner(),
    )

    body_write, card_write = thread.writes
    assert body_write["content"] == "## 第一節\n\n這是 **「結論（甲）」** ：說明\n\n第二段"
    attached = cast("list[File]", card_write["files"])
    assert len(attached) == 1
    assert attached[0].filename == "research.md"
    assert attached[0].fp.read().decode("utf-8") == raw_report
