"""Local content-addressed archiving and `reply.db` index for AI-seen Discord attachments.

Owns its own `Base` metadata on `reply.db` and omits `from __future__ import annotations` so
SQLAlchemy resolves `Mapped[datetime]` at class-build time without ruff's `TC` rules hiding
`datetime` under `TYPE_CHECKING`.
"""

import os
from uuid import uuid4
from typing import Final, Literal
import asyncio
import hashlib
from pathlib import Path, PurePosixPath
from datetime import datetime
import mimetypes
import contextlib

import logfire
from pydantic import Field, BaseModel, ConfigDict
from sqlalchemy import Text, Index, Boolean, Integer, DateTime, UniqueConstraint
from sqlalchemy.orm import Mapped, DeclarativeBase, mapped_column
from sqlalchemy.ext.asyncio import AsyncEngine
from sqlalchemy.dialects.sqlite import insert as sqlite_insert

from discordbot.typings.config import AttachmentArchiveConfig, load_bot_config
from discordbot.utils.timezone import as_taipei
from discordbot.utils.timezone import database_now as _database_now
from discordbot.utils.sqlite_config import open_reply_session

# Canonical MIME-to-extension table so archived blob paths never trust raw Discord filenames.
_MIME_EXTENSIONS: Final[dict[str, str]] = {
    "image/jpeg": "jpg",
    "image/png": "png",
    "image/gif": "gif",
    "image/webp": "webp",
    "image/bmp": "bmp",
    "image/avif": "avif",
    "image/heic": "heic",
    "image/heif": "heif",
    "video/mp4": "mp4",
    "video/quicktime": "mov",
    "video/webm": "webm",
    "video/x-matroska": "mkv",
    "video/x-msvideo": "avi",
    "video/3gpp": "3gp",
    "video/mpeg": "mpeg",
}

# Seam patched by tests to isolate default archive writes even when a test rewrites local config.toml.
_DEFAULT_ARCHIVE_DIR_OVERRIDE: Path | None = None


def default_attachment_archive_config() -> AttachmentArchiveConfig:
    """Returns `[global.attachment_archive]` from `config.toml`, applying any test directory override."""
    archive = load_bot_config().global_config.attachment_archive
    if _DEFAULT_ARCHIVE_DIR_OVERRIDE is not None:
        return archive.model_copy(update={"directory": str(_DEFAULT_ARCHIVE_DIR_OVERRIDE)})
    return archive


class Base(DeclarativeBase):
    """Base class for the `reply_attachment` table stored in `reply.db`."""


class ReplyAttachmentRow(Base):
    """Index row for one AI-seen Discord image or video attachment archived on disk."""

    __tablename__ = "reply_attachment"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    attachment_id: Mapped[int] = mapped_column(Integer, nullable=False)
    discord_message_id: Mapped[int] = mapped_column(Integer, nullable=False)
    guild_id: Mapped[int | None] = mapped_column(Integer, nullable=True)
    channel_id: Mapped[int] = mapped_column(Integer, nullable=False)
    author_id: Mapped[int] = mapped_column(Integer, nullable=False)
    is_forwarded: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    media_kind: Mapped[str] = mapped_column(Text, nullable=False)
    filename: Mapped[str] = mapped_column(Text, nullable=False)
    content_type: Mapped[str] = mapped_column(Text, nullable=False)
    size_bytes: Mapped[int] = mapped_column(Integer, nullable=False)
    sha256: Mapped[str] = mapped_column(Text, nullable=False)
    local_path: Mapped[str] = mapped_column(Text, nullable=False)
    cdn_url: Mapped[str] = mapped_column(Text, nullable=False)
    message_created_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True), nullable=True
    )
    archived_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=_database_now
    )

    __table_args__ = (
        UniqueConstraint(
            "discord_message_id", "attachment_id", name="uq_reply_attachment_message_attachment"
        ),
        Index("ix_reply_attachment_attachment_id", "attachment_id"),
        Index("ix_reply_attachment_author_archived", "author_id", "archived_at"),
        Index("ix_reply_attachment_channel_archived", "channel_id", "archived_at"),
        Index("ix_reply_attachment_archived_at", "archived_at"),
        Index("ix_reply_attachment_sha256", "sha256"),
    )


class AttachmentArchiveMeta(BaseModel):
    """Metadata needed to archive one Discord image or video attachment alongside its message."""

    model_config = ConfigDict(frozen=True)

    attachment_id: int = Field(..., description="Discord Snowflake ID of the attachment.")
    discord_message_id: int = Field(
        ..., description="Discord Snowflake ID of the message carrying this attachment."
    )
    guild_id: int | None = Field(
        default=None, description="Discord guild ID, or None for direct messages."
    )
    channel_id: int = Field(..., description="Discord channel ID where the message was observed.")
    author_id: int = Field(..., description="Discord user ID who posted or forwarded the message.")
    is_forwarded: bool = Field(
        default=False,
        description="Whether this attachment came from a forwarded `MessageSnapshot`.",
    )
    media_kind: Literal["image", "video"] = Field(
        ..., description="Normalized media category (`image` or `video`)."
    )
    filename: str = Field(..., description="Original Discord attachment filename.")
    content_type: str = Field(..., description="Normalized bare lowercase MIME type.")
    cdn_url: str = Field(..., description="Discord CDN URL with signed query parameters stripped.")
    message_created_at: datetime | None = Field(
        default=None, description="Creation timestamp of the Discord message, if available."
    )


class ArchivedAttachment(BaseModel):
    """Result returned after archiving one attachment blob and indexing it in `reply.db`."""

    model_config = ConfigDict(frozen=True)

    local_path: str = Field(
        ..., description="Relative POSIX path under the archive root, e.g. `ab/<sha256>.png`."
    )
    sha256: str = Field(..., description="Lowercase hexadecimal SHA-256 digest of the raw bytes.")
    size_bytes: int = Field(..., description="Byte length of the archived original payload.")
    media_kind: Literal["image", "video"] = Field(
        ..., description="Normalized media category (`image` or `video`)."
    )


def _safe_extension_token(raw: str) -> str | None:
    """Returns a lowercase ASCII-alphanumeric extension token of length 1..8, or None."""
    cleaned = raw.lstrip(".").strip().lower()
    if cleaned and cleaned.isascii() and cleaned.isalnum() and 1 <= len(cleaned) <= 8:
        return cleaned
    return None


def _choose_extension(content_type: str, filename: str) -> str:
    """Picks a safe file extension from canonical MIME mapping, `mimetypes`, or sanitized basename."""
    mime = content_type.split(";", 1)[0].strip().lower()
    if mime in _MIME_EXTENSIONS:
        return _MIME_EXTENSIONS[mime]
    if mime:
        guessed = mimetypes.guess_extension(type=mime, strict=False)
        if guessed and (token := _safe_extension_token(raw=guessed)):
            return token
    basename = PurePosixPath(filename.replace("\\", "/")).name
    if "." in basename and not basename.startswith("."):
        suffix = basename.rsplit(".", 1)[-1]
        if token := _safe_extension_token(raw=suffix):
            return token
    return "bin"


def _write_blob_sync(root: Path, data: bytes, ext: str) -> tuple[str, str]:
    """Hashes `data` and atomically persists it under `root`, returning `(sha256, local_path)`."""
    digest = hashlib.sha256(data).hexdigest()
    local_path = f"{digest[:2]}/{digest}.{ext}"
    target = root / local_path
    if target.exists():
        return digest, local_path
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target.parent / f".{digest}.{uuid4().hex}.tmp"
    try:
        tmp_path.write_bytes(data)
        os.replace(src=tmp_path, dst=target)
    except Exception:
        with contextlib.suppress(OSError):
            tmp_path.unlink(missing_ok=True)
        raise
    return digest, local_path


async def archive_attachment_bytes(
    meta: AttachmentArchiveMeta,
    data: bytes,
    config: AttachmentArchiveConfig | None = None,
    engine: AsyncEngine | None = None,
) -> ArchivedAttachment | None:
    """Archives raw attachment bytes to disk and records an idempotent index row in `reply.db`.

    Persists the content-addressed blob before inserting the database row so no row points to a
    missing file. Best-effort: logs and returns None on any disk or database failure so archiving
    never breaks an AI reply.

    Args:
        meta (AttachmentArchiveMeta): Discord message and attachment metadata.
        data (bytes): Raw original attachment bytes before any image downscaling.
        config (AttachmentArchiveConfig | None): Optional config override; defaults to TOML config.
        engine (AsyncEngine | None): Optional SQLAlchemy async engine; defaults to shared `reply.db`.
    """
    cfg = config if config is not None else default_attachment_archive_config()
    if not cfg.enabled or not data:
        return None
    if meta.media_kind == "image" and not cfg.archive_images:
        return None
    if meta.media_kind == "video" and not cfg.archive_videos:
        return None

    ext = _choose_extension(content_type=meta.content_type, filename=meta.filename)
    size_bytes = len(data)
    cdn_url = meta.cdn_url.split("?", 1)[0]
    message_created_at = (
        as_taipei(dt=meta.message_created_at) if meta.message_created_at is not None else None
    )

    try:
        digest, local_path = await asyncio.to_thread(
            _write_blob_sync, root=Path(cfg.directory), data=data, ext=ext
        )
        stmt = (
            sqlite_insert(table=ReplyAttachmentRow)
            .values(
                attachment_id=meta.attachment_id,
                discord_message_id=meta.discord_message_id,
                guild_id=meta.guild_id,
                channel_id=meta.channel_id,
                author_id=meta.author_id,
                is_forwarded=meta.is_forwarded,
                media_kind=meta.media_kind,
                filename=meta.filename,
                content_type=meta.content_type,
                size_bytes=size_bytes,
                sha256=digest,
                local_path=local_path,
                cdn_url=cdn_url,
                message_created_at=message_created_at,
                archived_at=_database_now(),
            )
            .on_conflict_do_nothing(index_elements=["discord_message_id", "attachment_id"])
        )
        async with open_reply_session(engine=engine) as session, session.begin():
            await session.execute(statement=stmt)
    except Exception as exc:
        # Broad on purpose: best-effort local archiving must never interrupt an AI reply turn.
        logfire.warn(
            "Failed to archive AI-seen attachment",
            attachment_id=meta.attachment_id,
            message_id=meta.discord_message_id,
            media_kind=meta.media_kind,
            filename=meta.filename,
            error_type=type(exc).__name__,
            _exc_info=exc,
        )
        return None

    return ArchivedAttachment(
        local_path=local_path, sha256=digest, size_bytes=size_bytes, media_kind=meta.media_kind
    )
