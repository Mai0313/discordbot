"""Offline tests for the cog that auto-expands TikTok video links pasted into a channel."""

from types import SimpleNamespace
from typing import Unpack, NoReturn
import asyncio
from pathlib import Path
import threading

import pytest
from yt_dlp.utils import DownloadError
from nextcord.components import Container, TextDisplay

from discordbot.typings.emojis import TIKTOK_EMOJI
from discordbot.cogs.parse_tiktok import cog as parse_tiktok
from discordbot.utils.expansion_cog import (
    TRUNCATION_NOTICE,
    DISCORD_V2_TEXT_LIMIT,
    DISCORD_V2_COMPONENT_LIMIT,
    ConversationExpansionCog,
    v2_text_length,
    v2_component_count,
)
from discordbot.utils.file_downloads import DownloadTooLargeError
from discordbot.utils.media_delivery import MEDIA_ENVELOPE_MARGIN, DEFAULT_NON_NITRO_UPLOAD_LIMIT
from discordbot.cogs.parse_tiktok.cog import TikTokCogs, setup
from discordbot.services.platforms.ytdlp import VideoMetadata

from tests.helpers.casting import as_message
from tests.helpers.link_sources import (
    TIKTOK_URL,
    StubVideoOptions,
    StubVideoDownloader,
    guild_message,
    component_texts,
    hosting_planner,
    component_media_urls,
    component_thumbnails,
    expansion_components,
    stub_video_downloads,
    component_link_buttons,
    race_every_scratch_teardown,
)
from tests.helpers.discord_mocks import stub_bot, expansion_payload, placeholder_withdrawn
from tests.helpers.logfire_capture import capture_logs

_TRACKED_URL = f"{TIKTOK_URL}?_r=1&_t=ZS-secret"


def _cog(**canned: Unpack[StubVideoOptions]) -> tuple[TikTokCogs, list[StubVideoDownloader]]:
    """Builds a `TikTokCogs` wired to offline stub downloaders."""
    cog = TikTokCogs(bot=stub_bot())
    made: list[StubVideoDownloader] = []
    cog.__dict__["downloader_factory"] = stub_video_downloads(made=made, **canned)
    return cog, made


async def test_a_pasted_video_link_is_expanded_with_clean_button_url() -> None:
    """A plain paste attaches the clip in a 3B frameless V2 card, strips query params, and cleans scratch."""
    cog, made = _cog(
        metadata=VideoMetadata(
            title="short title",
            uploader="alice",
            description="full caption #fyp",
            duration_seconds=18.0,
            webpage_url=f"{TIKTOK_URL}?is_from_webapp=1",
        )
    )
    message = guild_message(content=_TRACKED_URL)

    await cog.on_message(message=as_message(fake=message))

    assert message.suppressed
    delivered = expansion_payload(message=message)
    components = expansion_components(message=message)
    assert not isinstance(components[0], Container)
    assert isinstance(components[0], TextDisplay)
    assert component_thumbnails(components=components) == []
    assert [file.filename for file in delivered["files"]] == ["7123456789012345678.mp4"]
    assert component_media_urls(components=components) == ["attachment://7123456789012345678.mp4"]
    texts = component_texts(components=components)
    assert "**alice**" in texts[0]
    assert "full caption #fyp" in texts[0]
    assert "short title" not in texts[0]
    assert ("在 TikTok 開啟 ↗", TIKTOK_URL) in component_link_buttons(components=components)
    assert v2_text_length(components=components) <= DISCORD_V2_TEXT_LIMIT
    assert v2_component_count(components=components) <= DISCORD_V2_COMPONENT_LIMIT
    assert message.reactions == [TIKTOK_EMOJI]
    assert made[0].download_calls[0]["quality"] == "best"
    assert made[0].download_calls[0]["max_items"] == 1
    assert made[0].download_calls[0]["max_bytes"] == (
        DEFAULT_NON_NITRO_UPLOAD_LIMIT - MEDIA_ENVELOPE_MARGIN
    )
    assert not await asyncio.to_thread(Path(made[0].output_folder).exists)


async def test_a_message_without_a_tiktok_link_is_ignored() -> None:
    """Non-TikTok messages and `/photo/` URLs do not trigger any download or reaction."""
    cog, made = _cog()
    for content in ("just chatting", "https://www.tiktok.com/@alice/photo/7123456789012345678"):
        message = guild_message(content=content)
        await cog.on_message(message=as_message(fake=message))
        assert message.reactions == []
        assert message.replies == []
    assert made == []


@pytest.mark.parametrize(
    argnames="metadata",
    argvalues=[
        VideoMetadata(
            title="slideshow",
            uploader="alice",
            webpage_url="https://www.tiktok.com/@alice/photo/7123456789012345678?_r=1",
        ),
        VideoMetadata(title="live", uploader="alice", webpage_url=TIKTOK_URL, is_live=True),
        VideoMetadata(
            title="playlist", uploader="alice", webpage_url=TIKTOK_URL, from_playlist=True
        ),
    ],
    ids=["photo-redirect", "live-stream", "playlist"],
)
async def test_unsupported_items_skip_download_silently_and_redact_log_url(
    metadata: VideoMetadata, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Photo redirects, live streams, and playlists never invoke `download`, post nothing, and log clean URLs."""
    infos = capture_logs(monkeypatch=monkeypatch, level="info")
    cog, made = _cog(metadata=metadata)
    short_url = "https://vt.tiktok.com/ZSj12345/?_r=1&_t=secret"
    message = guild_message(content=short_url)

    await cog.on_message(message=as_message(fake=message))

    assert made[0].download_calls == []
    assert placeholder_withdrawn(message=message)
    assert not message.suppressed
    assert message.reactions == [TIKTOK_EMOJI]
    assert any(
        fields.get("url") == "https://vt.tiktok.com/ZSj12345/"
        and "_t=secret" not in str(fields.get("url", ""))
        and "_r=1" not in str(fields.get("resolved_url", ""))
        for _msg, fields in infos
    )


async def test_empty_download_skips_silently(monkeypatch: pytest.MonkeyPatch) -> None:
    """An empty download result withdraws the placeholder without posting an error."""
    infos = capture_logs(monkeypatch=monkeypatch, level="info")
    cog, _ = _cog(files=[])
    message = guild_message(content=_TRACKED_URL)

    await cog.on_message(message=as_message(fake=message))

    assert placeholder_withdrawn(message=message)
    assert not message.suppressed
    assert any(fields.get("url") == TIKTOK_URL for _msg, fields in infos)


@pytest.mark.parametrize(
    argnames="error",
    argvalues=[
        DownloadError("ERROR: [TikTok] blocked by challenge"),
        RuntimeError("yt-dlp returned no metadata"),
    ],
    ids=["ytdlp-download-error", "empty-metadata-runtime-error"],
)
async def test_parse_failure_skips_silently_with_warn_and_sanitized_log_url(
    error: Exception, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Routine yt-dlp read failures classify as `LinkReadError` (warn) and redact query params."""
    warns = capture_logs(monkeypatch=monkeypatch, level="warn")
    cog, made = _cog(parse_error=error)
    message = guild_message(content=_TRACKED_URL)

    await cog.on_message(message=as_message(fake=message))

    assert made[0].download_calls == []
    assert placeholder_withdrawn(message=message)
    assert not message.suppressed
    assert any(fields.get("url") == TIKTOK_URL for _msg, fields in warns)


async def test_unexpected_bug_during_read_still_logs_at_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Unrelated exceptions such as `TypeError` are not masked as `LinkReadError`."""
    errors = capture_logs(monkeypatch=monkeypatch, level="error")
    cog, _ = _cog(parse_error=TypeError("unexpected bug"))
    message = guild_message(content=_TRACKED_URL)

    await cog.on_message(message=as_message(fake=message))

    assert placeholder_withdrawn(message=message)
    assert any(fields.get("url") == TIKTOK_URL for _msg, fields in errors)


async def test_an_oversize_clip_is_hosted_when_hosting_enabled(tmp_path: Path) -> None:
    """Oversize clips degrade to a hosted `🎬 觀看影片 ↗` link button when hosting is available."""
    cog, made = _cog()
    serve = tmp_path / "serve"
    serve.mkdir()
    cog.media_delivery = hosting_planner(serve_dir=serve)
    message = guild_message(content=_TRACKED_URL, filesize_limit=4)

    await cog.on_message(message=as_message(fake=message))

    assert (
        made[0].download_calls[0]["max_bytes"] == ConversationExpansionCog.VIDEO_DOWNLOAD_MAX_BYTES
    )
    components = expansion_components(message=message)
    buttons = component_link_buttons(components=components)
    assert any(
        label == "🎬 觀看影片 ↗" and url.startswith("https://media.test/")
        for label, url in buttons
    )
    assert ("在 TikTok 開啟 ↗", TIKTOK_URL) in buttons
    assert message.reactions == [TIKTOK_EMOJI]


async def test_download_too_large_skips_silently_with_warn_log(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Clips rejected by yt-dlp's `max_bytes` cap skip silently and warn with clean URL."""
    warns = capture_logs(monkeypatch=monkeypatch, level="warn")
    cog, made = _cog(download_error=DownloadTooLargeError("exceeds byte cap"))
    message = guild_message(content=_TRACKED_URL)

    await cog.on_message(message=as_message(fake=message))

    assert len(made[0].download_calls) == 1
    assert placeholder_withdrawn(message=message)
    assert not message.suppressed
    assert any(fields.get("url") == TIKTOK_URL for _msg, fields in warns)


async def test_an_oversize_clip_without_hosting_skips_silently_with_warn_log(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Clips that exceed the guild upload limit after download skip silently and warn with clean URL."""
    warns = capture_logs(monkeypatch=monkeypatch, level="warn")
    cog, _ = _cog(files=[("7123456789012345678.mp4", b"x" * 64)])
    # Limit is 1 byte above `MEDIA_ENVELOPE_MARGIN` so download runs, then `build_delivery` refuses.
    message = guild_message(content=_TRACKED_URL, filesize_limit=MEDIA_ENVELOPE_MARGIN + 1)

    await cog.on_message(message=as_message(fake=message))

    assert placeholder_withdrawn(message=message)
    assert not message.suppressed
    assert any(fields.get("url") == TIKTOK_URL for _msg, fields in warns)


async def test_tiktok_hosts_or_skips_without_downloading_when_channel_denies_file_uploads(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """When `Attach Files` is denied, skips before downloading when hosting is off, else hosts."""
    monkeypatch.setattr(
        "discordbot.cogs.parse_tiktok.cog.target_allows_file_uploads", lambda target: False
    )
    infos = capture_logs(monkeypatch=monkeypatch, level="info")
    cog_off, made_off = _cog()
    denied_off = guild_message(content=_TRACKED_URL)
    await cog_off.on_message(message=as_message(fake=denied_off))
    assert made_off == []
    assert denied_off.reactions == [TIKTOK_EMOJI]
    assert placeholder_withdrawn(message=denied_off)
    assert any(fields.get("url") == TIKTOK_URL for _msg, fields in infos)

    cog_on, made_on = _cog()
    serve = tmp_path / "serve"
    serve.mkdir()
    cog_on.media_delivery = hosting_planner(serve_dir=serve)
    denied_on = guild_message(content=TIKTOK_URL)
    await cog_on.on_message(message=as_message(fake=denied_on))
    assert len(made_on) == 1
    delivered = expansion_payload(message=denied_on)
    buttons = component_link_buttons(components=expansion_components(message=denied_on))
    assert any(url.startswith("https://media.test/") for _label, url in buttons)
    assert "7123456789012345678.mp4" not in [file.filename for file in delivered.get("files", [])]
    assert denied_on.reactions == [TIKTOK_EMOJI]


def _stall_every_read(cog: TikTokCogs, release: threading.Event) -> None:
    """Points the cog at a downloader whose calls block until `release`."""

    def stall(**kwargs: object) -> NoReturn:
        del kwargs
        release.wait(timeout=5.0)
        raise AssertionError("should have been abandoned")

    cog.__dict__["downloader_factory"] = lambda output_folder: SimpleNamespace(
        parse_metadata=stall, download=stall
    )


async def test_a_stalled_expansion_times_out_and_handles_raced_scratch_teardown(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A stalled read times out cleanly, withdraws the placeholder, and tolerates raced scratch cleanup."""
    monkeypatch.setattr(parse_tiktok, "TIKTOK_EXPAND_TIMEOUT_SECONDS", 0.05)
    removed = race_every_scratch_teardown(monkeypatch)
    cog, _ = _cog()
    release = threading.Event()
    _stall_every_read(cog=cog, release=release)
    message = guild_message(content=TIKTOK_URL)

    await cog.on_message(message=as_message(fake=message))
    release.set()

    assert removed
    assert message.reactions == [TIKTOK_EMOJI]
    assert placeholder_withdrawn(message=message)


def test_tiktok_components_clip_oversize_caption_and_fallback_to_title() -> None:
    """Captions over Discord's V2 limits clip with `TRUNCATION_NOTICE`, and empty descriptions use `title`."""
    long_meta = VideoMetadata(title="", uploader="author", description="字" * 5000)
    components = TikTokCogs._build_components(
        metadata=long_meta, url=TIKTOK_URL, total_mb=1.2, native=[], hosted_urls=[]
    )
    assert v2_text_length(components=components) <= DISCORD_V2_TEXT_LIMIT
    assert component_texts(components=components)[0].endswith(TRUNCATION_NOTICE)

    title_only = VideoMetadata(title="only title", uploader="author", description="")
    title_components = TikTokCogs._build_components(
        metadata=title_only, url=TIKTOK_URL, total_mb=0.0, native=[], hosted_urls=[]
    )
    assert "only title" in component_texts(components=title_components)[0]


def test_setup_registers_tiktok_cog() -> None:
    """`setup` attaches `TikTokCogs` to the bot."""
    added: list[object] = []
    bot = stub_bot()
    bot.add_cog = lambda cog, **_kwargs: added.append(cog)

    setup(bot=bot)

    assert len(added) == 1
    assert isinstance(added[0], TikTokCogs)
