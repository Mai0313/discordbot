"""Tests for local content-addressed archiving of AI-seen Discord image and video attachments."""

from __future__ import annotations

from io import BytesIO
from types import SimpleNamespace
from typing import TYPE_CHECKING, Literal, cast
import hashlib
from datetime import UTC, datetime

from PIL import Image
import pytest
from nextcord import Embed, Attachment
from sqlalchemy import select

from discordbot.typings.media import LoadedMedia
from discordbot.typings.config import (
    AttachmentArchiveConfig,
    load_bot_config,
    clear_bot_config_cache,
)
from discordbot.utils.timezone import TAIWAN_TIMEZONE
from discordbot.utils.sqlite_config import open_reply_session
from discordbot.cogs.gen_reply.context import ReplyContextBuilder
from discordbot.cogs.gen_reply.surface import TurnSurface
from discordbot.cogs.gen_reply.attachment.inline import InlineRenderer
from discordbot.cogs.gen_reply.attachment.archive import (
    ReplyAttachmentRow,
    AttachmentArchiveMeta,
    archive_attachment_bytes,
    default_attachment_archive_config,
)
from discordbot.cogs.gen_reply.attachment.loaders import load_image_bytes, load_attachment_bytes
from discordbot.cogs.gen_reply.attachment.gemini_file_api import GeminiFileUploader
from discordbot.cogs.gen_reply.attachment.anthropic_file_api import AnthropicFileUploader

from tests.helpers.casting import as_message
from tests.helpers.gen_reply import FakeGeminiClient
from tests.helpers.reply_fakes import (
    FakeGuild,
    FakeAuthor,
    FakeMessage,
    FakeSnapshot,
    FakeReference,
    FakeAttachment,
    _cog,
    _png_bytes,
)
from tests.helpers.logfire_capture import capture_logs

if TYPE_CHECKING:
    from pathlib import Path

    from google import genai
    from anthropic import AsyncAnthropic

    from discordbot.cogs.gen_reply.attachment.base import AttachmentRenderer


def _large_png_bytes(width: int = 3400, height: int = 200) -> bytes:
    """Returns a valid PNG larger than `MAX_IMAGE_LONG_EDGE` (3072px) so downscaling runs."""
    buf = BytesIO()
    Image.new(mode="RGB", size=(width, height), color=(12, 34, 56)).save(buf, format="PNG")
    return buf.getvalue()


class _RealVideoAttachment(Attachment):
    """Real `nextcord.Attachment` subclass so `isinstance(source.handle, Attachment)` matches."""

    def __init__(
        self,
        attachment_id: int,
        filename: str,
        payload: bytes,
        content_type: str = "video/mp4",
        url: str = "https://cdn.discordapp.com/attachments/1/2/clip.mp4?ex=abc&hm=def",
    ) -> None:
        self.id = attachment_id
        self.filename = filename
        self.content_type = content_type
        self.size = len(payload)
        self.url = url
        self._payload = payload
        self.read_count = 0

    async def read(self, use_cached: bool = False) -> bytes:
        del use_cached
        self.read_count += 1
        return self._payload


async def _all_attachment_rows() -> list[ReplyAttachmentRow]:
    """Returns all `reply_attachment` rows ordered by primary key."""
    async with open_reply_session() as session:
        result = await session.execute(
            statement=select(ReplyAttachmentRow).order_by(ReplyAttachmentRow.id)
        )
        return list(result.scalars().all())


async def test_oversized_image_archives_original_full_resolution_bytes_before_downscale(
    attachment_archive_isolated_dir: Path,
) -> None:
    """A >3072px Discord image archives its exact original bytes before `shrink_image_bytes` runs."""
    original_bytes = _large_png_bytes(width=3400, height=200)
    cog = _cog()
    builder = cog.toolkit.input_builder
    message = FakeMessage(content="check this", author=FakeAuthor(user_id=42))
    message.guild = FakeGuild(guild_id=777)
    message.attachments = [
        FakeAttachment(
            attachment_id=9001,
            filename="huge.png",
            content_type="image/png",
            payload=original_bytes,
            url="https://cdn.discordapp.com/attachments/555/9001/huge.png?ex=111&is=222&hm=333",
        )
    ]

    loaded = await builder.get_image_sources_with_mime(message=as_message(fake=message))
    assert len(loaded) == 1
    # Returned bytes sent to the model were downscaled below 3072px.
    with Image.open(fp=BytesIO(loaded[0].data)) as shrunk:
        assert max(shrunk.size) == 3072
    assert loaded[0].data != original_bytes
    # Zero extra Discord downloads: `read()` happened once.
    assert message.attachments[0].read_count == 1

    rows = await _all_attachment_rows()
    assert len(rows) == 1
    row = rows[0]
    expected_sha = hashlib.sha256(original_bytes).hexdigest()
    assert row.attachment_id == 9001
    assert row.discord_message_id == message.id
    assert row.guild_id == 777
    assert row.channel_id == message.channel.id
    assert row.author_id == 42
    assert row.is_forwarded is False
    assert row.media_kind == "image"
    assert row.filename == "huge.png"
    assert row.content_type == "image/png"
    assert row.size_bytes == len(original_bytes)
    assert row.sha256 == expected_sha
    assert row.local_path == f"{expected_sha[:2]}/{expected_sha}.png"
    assert row.cdn_url == "https://cdn.discordapp.com/attachments/555/9001/huge.png"
    assert row.message_created_at is not None
    assert row.archived_at is not None

    stored_file = attachment_archive_isolated_dir / row.local_path
    assert stored_file.is_file()
    assert stored_file.read_bytes() == original_bytes
    with Image.open(fp=BytesIO(stored_file.read_bytes())) as archived_img:
        assert archived_img.size == (3400, 200)


async def test_video_archives_via_qa_files_api_and_turn_video_source(
    attachment_archive_isolated_dir: Path,
) -> None:
    """Videos archive with zero extra downloads across both QA Files API and VIDEO route loaders."""
    cog = _cog()
    uploader = GeminiFileUploader(gemini_client=lambda: cast("genai.Client", FakeGeminiClient()))
    builder = cog.toolkit.input_builder.model_copy(update={"attachment_handler": uploader})

    # Path 1: QA Files API render (`render_file` -> `load_attachment_bytes`).
    qa_video_bytes = b"\x00\x00\x00\x18ftypmp42qa-video"
    qa_att = FakeAttachment(
        attachment_id=3001,
        filename="qa_clip.mp4",
        content_type="video/mp4",
        payload=qa_video_bytes,
        url="https://cdn.discordapp.com/attachments/1/3001/qa_clip.mp4?ex=1&hm=2",
    )
    qa_msg = FakeMessage(content="watch", author=FakeAuthor(user_id=10))
    qa_msg.attachments = [qa_att]
    sources = builder.collect_attachment_sources(message=as_message(fake=qa_msg))
    assert len(sources) == 1
    rendered = await uploader.render_file(source=sources[0])
    assert rendered is not None
    assert qa_att.read_count == 1

    # Path 2: VIDEO route (`get_turn_video_source` -> `load_attachment_bytes`).
    edit_video_bytes = b"\x00\x00\x00\x18ftypmp42edit-video"
    edit_att = _RealVideoAttachment(
        attachment_id=3002,
        filename="edit_clip.mov",
        content_type="video/quicktime",
        payload=edit_video_bytes,
        url="https://cdn.discordapp.com/attachments/1/3002/edit_clip.mov?token=secret",
    )
    edit_msg = FakeMessage(content="edit", author=FakeAuthor(user_id=11))
    edit_msg.attachments = [cast("FakeAttachment", edit_att)]
    loaded_video = await builder.get_turn_video_source(
        message=as_message(fake=edit_msg), replied_to=None
    )
    assert loaded_video == LoadedMedia(data=edit_video_bytes, mime_type="video/quicktime")
    assert edit_att.read_count == 1

    rows = await _all_attachment_rows()
    assert len(rows) == 2
    by_id = {row.attachment_id: row for row in rows}
    assert by_id[3001].media_kind == "video"
    assert by_id[3001].local_path.endswith(".mp4")
    assert by_id[3001].cdn_url == "https://cdn.discordapp.com/attachments/1/3001/qa_clip.mp4"
    assert (
        attachment_archive_isolated_dir / by_id[3001].local_path
    ).read_bytes() == qa_video_bytes

    assert by_id[3002].media_kind == "video"
    assert by_id[3002].local_path.endswith(".mov")
    assert by_id[3002].cdn_url == "https://cdn.discordapp.com/attachments/1/3002/edit_clip.mov"
    assert (
        attachment_archive_isolated_dir / by_id[3002].local_path
    ).read_bytes() == edit_video_bytes


async def test_forwarded_snapshot_deduplicates_blob_across_messages_and_is_idempotent(
    attachment_archive_isolated_dir: Path,
) -> None:
    """Forwarding the same attachment across two messages writes 2 rows and 1 blob; re-archiving is idempotent."""
    payload = _png_bytes()
    cog = _cog()
    builder = cog.toolkit.input_builder

    fwd_1 = FakeMessage(content="", author=FakeAuthor(user_id=101))
    fwd_1.snapshots = [
        FakeSnapshot(
            content="forwarded once",
            attachments=[
                FakeAttachment(
                    attachment_id=5001,
                    filename="shared.png",
                    content_type="image/png",
                    payload=payload,
                    url="https://cdn.discordapp.com/attachments/1/5001/shared.png?sig=1",
                )
            ],
        )
    ]
    fwd_2 = FakeMessage(content="", author=FakeAuthor(user_id=202))
    fwd_2.snapshots = [
        FakeSnapshot(
            content="forwarded twice",
            attachments=[
                FakeAttachment(
                    attachment_id=5001,
                    filename="shared.png",
                    content_type="image/png",
                    payload=payload,
                    url="https://cdn.discordapp.com/attachments/1/5001/shared.png?sig=2",
                )
            ],
        )
    ]

    # Render first message twice (idempotency on duplicate (discord_message_id, attachment_id)).
    await builder.get_image_sources_with_mime(message=as_message(fake=fwd_1))
    await builder.get_image_sources_with_mime(message=as_message(fake=fwd_1))
    # Render second message forwarding the same attachment_id + payload.
    await builder.get_image_sources_with_mime(message=as_message(fake=fwd_2))

    rows = await _all_attachment_rows()
    assert len(rows) == 2
    assert all(row.is_forwarded is True for row in rows)
    assert {row.discord_message_id for row in rows} == {fwd_1.id, fwd_2.id}
    assert {row.author_id for row in rows} == {101, 202}
    assert rows[0].sha256 == rows[1].sha256
    assert rows[0].local_path == rows[1].local_path

    # Only one physical blob exists under the archive root.
    blobs = [p for p in attachment_archive_isolated_dir.rglob("*") if p.is_file()]  # noqa: ASYNC240 -- a tmp_path entry, not blocking IO
    assert len(blobs) == 1
    assert blobs[0].read_bytes() == payload


async def test_exclusions_never_archive_stickers_embeds_non_media_bots_or_empty_payload(
    attachment_archive_isolated_dir: Path,
) -> None:
    """Stickers, embed URLs, non-media files, bot's own messages, other bots, and empty payloads are excluded."""
    cog = _cog()
    renderer = InlineRenderer()
    builder = cog.toolkit.input_builder.model_copy(update={"attachment_handler": renderer})
    png = _png_bytes()

    # 1. Human message with sticker, embed image, .txt, .pdf, and empty image attachment.
    human_msg = FakeMessage(content="mixed", author=FakeAuthor(user_id=50, bot=False))
    human_msg.stickers = [
        FakeAttachment(
            attachment_id=6001,
            filename="wave.png",
            content_type="image/png",
            payload=png,
            url="https://media.discordapp.net/stickers/6001.png",
        )
    ]
    embed = Embed(title="pic")
    embed.set_image(url="https://example.test/embed.png")
    human_msg.embeds = [embed]
    human_msg.attachments = [
        FakeAttachment(
            attachment_id=6002, filename="notes.txt", content_type="text/plain", payload=b"hello"
        ),
        FakeAttachment(
            attachment_id=6003,
            filename="doc.pdf",
            content_type="application/pdf",
            payload=b"%PDF-1.4",
        ),
        FakeAttachment(
            attachment_id=6004, filename="empty.png", content_type="image/png", payload=b""
        ),
    ]

    sources = builder.collect_attachment_sources(message=as_message(fake=human_msg))
    by_key = {source.cache_key: source for source in sources}
    assert by_key[6001].archive_meta is None  # sticker
    assert by_key["https://example.test/embed.png"].archive_meta is None  # embed URL
    assert by_key[6002].archive_meta is None  # text/plain
    assert by_key[6003].archive_meta is None  # application/pdf
    # Empty PNG still gets metadata during collection, but archive_attachment_bytes skips empty data.
    assert by_key[6004].archive_meta is not None
    assert await renderer.render_file(source=by_key[6002]) is not None
    assert await renderer.render_file(source=by_key[6003]) is not None
    assert await archive_attachment_bytes(meta=by_key[6004].archive_meta, data=b"") is None

    # 2. Bot's own message with an image attachment.
    assert cog.bot.user is not None
    own_msg = FakeMessage(content="bot", author=FakeAuthor(user_id=cog.bot.user.id, bot=True))
    own_msg.attachments = [
        FakeAttachment(
            attachment_id=6005, filename="own.png", content_type="image/png", payload=png
        )
    ]
    own_sources = builder.collect_attachment_sources(message=as_message(fake=own_msg))
    assert own_sources[0].archive_meta is None
    await builder.get_image_sources_with_mime(message=as_message(fake=own_msg))

    # 3. Another bot (`author.bot=True`) with an image attachment and forwarded snapshot.
    other_bot = FakeMessage(content="other", author=FakeAuthor(user_id=77777, bot=True))
    other_bot.attachments = [
        FakeAttachment(
            attachment_id=6006, filename="botpic.png", content_type="image/png", payload=png
        )
    ]
    other_bot.snapshots = [
        FakeSnapshot(
            attachments=[
                FakeAttachment(
                    attachment_id=6007,
                    filename="botfwd.png",
                    content_type="image/png",
                    payload=png,
                )
            ]
        )
    ]
    other_sources = builder.collect_attachment_sources(message=as_message(fake=other_bot))
    assert all(source.archive_meta is None for source in other_sources)
    await builder.get_image_sources_with_mime(message=as_message(fake=other_bot))

    assert await _all_attachment_rows() == []
    assert list(attachment_archive_isolated_dir.rglob("*")) == []  # noqa: ASYNC240 -- a tmp_path entry, not blocking IO


async def test_guild_id_fallback_when_message_guild_is_none() -> None:
    """When `message.guild` is None, the explicit surface `guild_id` is archived."""
    cog = _cog()
    builder = cog.toolkit.input_builder
    message = FakeMessage(content="message with image", author=FakeAuthor(user_id=88))
    message.guild = None
    message.attachments = [
        FakeAttachment(
            attachment_id=7001,
            filename="photo.png",
            content_type="image/png",
            payload=_png_bytes(),
        )
    ]

    await builder.get_turn_image_sources(
        message=as_message(fake=message), replied_to=None, guild_id=987654321
    )

    rows = await _all_attachment_rows()
    assert len(rows) == 1
    assert rows[0].guild_id == 987654321


async def test_config_switches_gate_archiving_and_respect_toml_overrides(
    bot_config_isolated: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`enabled`, `archive_images`, and `archive_videos` switches gate writes and honor TOML config."""
    img_meta = AttachmentArchiveMeta(
        attachment_id=8001,
        discord_message_id=100,
        guild_id=1,
        channel_id=2,
        author_id=3,
        media_kind="image",
        filename="a.png",
        content_type="image/png",
        cdn_url="https://cdn.discordapp.com/a.png",
        message_created_at=datetime(2026, 6, 10, 3, 4, 5, tzinfo=UTC),
    )
    vid_meta = AttachmentArchiveMeta(
        attachment_id=8002,
        discord_message_id=101,
        guild_id=1,
        channel_id=2,
        author_id=3,
        media_kind="video",
        filename="b.mp4",
        content_type="video/mp4",
        cdn_url="https://cdn.discordapp.com/b.mp4",
    )

    custom_dir = tmp_path / "custom_archive"
    assert (
        await archive_attachment_bytes(
            meta=img_meta,
            data=_png_bytes(),
            config=AttachmentArchiveConfig(enabled=False, directory=str(custom_dir)),
        )
        is None
    )
    assert (
        await archive_attachment_bytes(
            meta=img_meta,
            data=_png_bytes(),
            config=AttachmentArchiveConfig(archive_images=False, directory=str(custom_dir)),
        )
        is None
    )
    assert (
        await archive_attachment_bytes(
            meta=vid_meta,
            data=b"video-data",
            config=AttachmentArchiveConfig(archive_videos=False, directory=str(custom_dir)),
        )
        is None
    )
    assert await _all_attachment_rows() == []
    assert not custom_dir.exists()

    # Verify TOML override flows through `default_attachment_archive_config()` when test override is unset.
    bot_config_isolated.write_text(  # noqa: ASYNC240 -- a tmp_path entry, not blocking IO
        data=(
            "[global.attachment_archive]\n"
            f'directory = "{custom_dir}"\n'
            "archive_images = false\n"
            "archive_videos = true\n"
        ),
        encoding="utf-8",
    )
    clear_bot_config_cache()
    monkeypatch.setattr(
        "discordbot.cogs.gen_reply.attachment.archive._DEFAULT_ARCHIVE_DIR_OVERRIDE", None
    )

    cfg = default_attachment_archive_config()
    assert cfg.directory == str(custom_dir)
    assert cfg.archive_images is False
    assert cfg.archive_videos is True
    assert load_bot_config().global_config.attachment_archive == cfg

    assert await archive_attachment_bytes(meta=img_meta, data=_png_bytes()) is None
    archived = await archive_attachment_bytes(meta=vid_meta, data=b"video-data")
    assert archived is not None
    assert (custom_dir / archived.local_path).read_bytes() == b"video-data"


@pytest.mark.parametrize(
    ("content_type", "filename", "expected_ext"),
    [
        ("image/jpeg", "../../evil.png", "jpg"),
        ("image/webp", "../../../etc/passwd", "webp"),
        ("video/x-matroska", "..\\..\\clip.exe", "mkv"),
        ("image/x-unknown-custom", "../../nested/photo.qoi", "qoi"),
        ("image/x-unknown-custom", "../../nested/noext", "bin"),
        ("image/x-unknown-custom", "../../nested/bad.toolongext99", "bin"),
        ("image/x-unknown-custom", "../../nested/bad.e$x", "bin"),
    ],
)
async def test_hostile_filenames_and_canonical_mime_extension_mapping(
    attachment_archive_isolated_dir: Path, content_type: str, filename: str, expected_ext: str
) -> None:
    """Path traversal filenames never escape archive root; canonical MIME mapping wins over suffix."""
    payload = f"payload-{content_type}-{filename}".encode()
    meta = AttachmentArchiveMeta(
        attachment_id=9100,
        discord_message_id=9200,
        guild_id=None,
        channel_id=33,
        author_id=44,
        media_kind="video" if content_type.startswith("video/") else "image",
        filename=filename,
        content_type=content_type,
        cdn_url="https://cdn.discordapp.com/attachments/1/2/file?ex=aaa&is=bbb&hm=ccc",
        message_created_at=datetime(2026, 6, 10, 3, 4, 5, tzinfo=UTC),
    )

    archived = await archive_attachment_bytes(meta=meta, data=payload)
    assert archived is not None
    digest = hashlib.sha256(payload).hexdigest()
    assert archived.local_path == f"{digest[:2]}/{digest}.{expected_ext}"
    resolved = (attachment_archive_isolated_dir / archived.local_path).resolve()
    assert resolved.is_relative_to(attachment_archive_isolated_dir.resolve())  # noqa: ASYNC240 -- a tmp_path entry, not blocking IO
    assert resolved.read_bytes() == payload

    rows = await _all_attachment_rows()
    assert len(rows) == 1
    assert rows[0].cdn_url == "https://cdn.discordapp.com/attachments/1/2/file"
    assert rows[0].message_created_at is not None
    # Normalized to Asia/Taipei (+08:00): 03:04:05 UTC -> 11:04:05 Taipei.
    stored_ts = rows[0].message_created_at
    assert (stored_ts.hour, stored_ts.minute, stored_ts.second) == (
        datetime(2026, 6, 10, 3, 4, 5, tzinfo=UTC).astimezone(tz=TAIWAN_TIMEZONE).hour,
        4,
        5,
    )


async def test_best_effort_resilience_on_unwritable_dir_and_db_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Disk and DB archive failures log warnings and still return `LoadedMedia` cleanly."""
    warns = capture_logs(monkeypatch=monkeypatch, level="warn")
    png = _png_bytes()

    # 1. Unwritable directory (a regular file occupying the archive directory path).
    blocker = tmp_path / "not_a_dir"
    blocker.write_bytes(b"occupied")
    monkeypatch.setattr(
        "discordbot.cogs.gen_reply.attachment.archive._DEFAULT_ARCHIVE_DIR_OVERRIDE", blocker
    )
    img_att = FakeAttachment(
        attachment_id=9501, filename="ok.png", content_type="image/png", payload=png
    )
    meta = AttachmentArchiveMeta(
        attachment_id=9501,
        discord_message_id=9601,
        guild_id=1,
        channel_id=2,
        author_id=3,
        media_kind="image",
        filename="ok.png",
        content_type="image/png",
        cdn_url="https://cdn.discordapp.com/ok.png",
    )
    loaded_img = await load_image_bytes(source=cast("Attachment", img_att), archive_meta=meta)
    assert isinstance(loaded_img, LoadedMedia)
    assert loaded_img.mime_type.startswith("image/")
    assert len(loaded_img.data) > 0
    assert len(warns) == 1
    assert warns[0][0] == "Failed to archive AI-seen attachment"
    assert warns[0][1]["attachment_id"] == 9501
    assert "_exc_info" in warns[0][1]

    # 2. Database write failure after blob write.
    good_dir = tmp_path / "good_archive"
    monkeypatch.setattr(
        "discordbot.cogs.gen_reply.attachment.archive._DEFAULT_ARCHIVE_DIR_OVERRIDE", good_dir
    )

    def broken_session(engine: object = None) -> object:
        del engine
        raise RuntimeError("db locked")

    monkeypatch.setattr(
        "discordbot.cogs.gen_reply.attachment.archive.open_reply_session", broken_session
    )
    vid_att = FakeAttachment(
        attachment_id=9502, filename="clip.mp4", content_type="video/mp4", payload=b"mp4bytes"
    )
    vid_meta = AttachmentArchiveMeta(
        attachment_id=9502,
        discord_message_id=9602,
        guild_id=1,
        channel_id=2,
        author_id=3,
        media_kind="video",
        filename="clip.mp4",
        content_type="video/mp4",
        cdn_url="https://cdn.discordapp.com/clip.mp4",
    )
    loaded_vid = await load_attachment_bytes(
        attachment=cast("Attachment", vid_att), archive_meta=vid_meta
    )
    assert loaded_vid == LoadedMedia(data=b"mp4bytes", mime_type="video/mp4")
    assert len(warns) == 2
    assert warns[1][1]["attachment_id"] == 9502
    assert warns[1][1]["error_type"] == "RuntimeError"


class _FakeAnthropicFiles:
    """Minimal Anthropic Files double returning an uploaded file handle."""

    async def upload(
        self, file: tuple[str, BytesIO, str], expires_in_seconds: int | None = None
    ) -> SimpleNamespace:
        """Accepts the upload payload and returns a synthetic Anthropic file handle."""
        del file, expires_in_seconds
        return SimpleNamespace(id="file_011archive", expires_at=datetime(2099, 1, 1, tzinfo=UTC))


@pytest.mark.parametrize("renderer_kind", ["gemini", "anthropic", "inline"])
async def test_qa_image_renderers_archive_original_bytes(
    attachment_archive_isolated_dir: Path, renderer_kind: Literal["gemini", "anthropic", "inline"]
) -> None:
    """Gemini, Anthropic, and inline QA image renderers all archive raw bytes before downscaling."""
    original_bytes = _large_png_bytes(width=3400, height=200)
    cog = _cog()
    renderer: AttachmentRenderer
    if renderer_kind == "gemini":
        renderer = GeminiFileUploader(
            gemini_client=lambda: cast("genai.Client", FakeGeminiClient())
        )
    elif renderer_kind == "anthropic":
        anthropic_client = cast("AsyncAnthropic", SimpleNamespace(files=_FakeAnthropicFiles()))
        renderer = AnthropicFileUploader(anthropic_client=lambda: anthropic_client)
    else:
        renderer = InlineRenderer()

    builder = cog.toolkit.input_builder.model_copy(update={"attachment_handler": renderer})
    att = FakeAttachment(
        attachment_id=9701,
        filename="qa_huge.png",
        content_type="image/png",
        payload=original_bytes,
        url="https://cdn.discordapp.com/attachments/1/9701/qa_huge.png?ex=1&hm=2",
    )
    msg = FakeMessage(content="describe this", author=FakeAuthor(user_id=77))
    msg.attachments = [att]

    sources = builder.collect_attachment_sources(message=as_message(fake=msg))
    assert len(sources) == 1
    rendered = await renderer.render_image(source=sources[0])
    assert rendered is not None
    assert att.read_count == 1

    rows = await _all_attachment_rows()
    assert len(rows) == 1
    row = rows[0]
    expected_sha = hashlib.sha256(original_bytes).hexdigest()
    assert row.attachment_id == 9701
    assert row.sha256 == expected_sha
    assert row.size_bytes == len(original_bytes)
    assert row.cdn_url == "https://cdn.discordapp.com/attachments/1/9701/qa_huge.png"
    assert (attachment_archive_isolated_dir / row.local_path).read_bytes() == original_bytes


async def test_reply_context_builder_propagates_surface_guild_id_across_render_parts_and_history(
    attachment_archive_isolated_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`ReplyContextBuilder` propagates `surface.guild_id` on `render_parts` and `render_history`."""
    monkeypatch.setattr(
        "discordbot.cogs.gen_reply.input.get_supported_modalities",
        lambda model_name: {"text", "image"},
    )
    cog = _cog()
    renderer = InlineRenderer()
    toolkit = cog.toolkit.model_copy(
        update={
            "input_builder": cog.toolkit.input_builder.model_copy(
                update={"attachment_handler": renderer}
            )
        }
    )

    def _colored_png(color: tuple[int, int, int]) -> bytes:
        buf = BytesIO()
        Image.new(mode="RGB", size=(16, 16), color=color).save(buf, format="PNG")
        return buf.getvalue()

    hist_bytes = _colored_png(color=(10, 20, 30))
    ref_bytes = _colored_png(color=(40, 50, 60))
    cur_bytes = _colored_png(color=(70, 80, 90))

    hist_msg = FakeMessage(content="earlier", author=FakeAuthor(user_id=201))
    hist_msg.guild = None
    hist_msg.attachments = [
        FakeAttachment(
            attachment_id=9801, filename="hist.png", content_type="image/png", payload=hist_bytes
        )
    ]

    ref_msg = FakeMessage(content="replied", author=FakeAuthor(user_id=202))
    ref_msg.guild = None
    ref_msg.attachments = [
        FakeAttachment(
            attachment_id=9802, filename="ref.png", content_type="image/png", payload=ref_bytes
        )
    ]

    cur_msg = FakeMessage(content="current", author=FakeAuthor(user_id=203))
    cur_msg.guild = None
    cur_msg.reference = FakeReference(resolved=ref_msg)
    cur_msg.attachments = [
        FakeAttachment(
            attachment_id=9803, filename="cur.png", content_type="image/png", payload=cur_bytes
        )
    ]

    surface = TurnSurface(message=as_message(fake=cur_msg), guild_id=424242)
    context_builder = ReplyContextBuilder(toolkit=toolkit, surface=surface)

    await context_builder.render_parts(text_only=False)
    await context_builder.render_history(hist_messages=[as_message(fake=hist_msg)])

    rows = await _all_attachment_rows()
    by_id = {row.attachment_id: row for row in rows}
    assert set(by_id) == {9801, 9802, 9803}
    assert all(row.guild_id == 424242 for row in rows)
    assert (attachment_archive_isolated_dir / by_id[9801].local_path).read_bytes() == hist_bytes
    assert (attachment_archive_isolated_dir / by_id[9802].local_path).read_bytes() == ref_bytes
    assert (attachment_archive_isolated_dir / by_id[9803].local_path).read_bytes() == cur_bytes
