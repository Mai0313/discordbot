"""add reply_attachment table

Revision ID: 2d0e5f9a7c34
Revises: 1c9d4e8f6b23
Create Date: 2026-12-14 18:00:00.000000
"""

from alembic import op
import sqlalchemy as sa

revision = "2d0e5f9a7c34"
down_revision = "1c9d4e8f6b23"
branch_labels = None
depends_on = None


def upgrade() -> None:
    """Applies this revision."""
    op.create_table(
        "reply_attachment",
        sa.Column("id", sa.Integer(), autoincrement=True, nullable=False),
        sa.Column("attachment_id", sa.Integer(), nullable=False),
        sa.Column("discord_message_id", sa.Integer(), nullable=False),
        sa.Column("guild_id", sa.Integer(), nullable=True),
        sa.Column("channel_id", sa.Integer(), nullable=False),
        sa.Column("author_id", sa.Integer(), nullable=False),
        sa.Column("is_forwarded", sa.Boolean(), nullable=False),
        sa.Column("media_kind", sa.Text(), nullable=False),
        sa.Column("filename", sa.Text(), nullable=False),
        sa.Column("content_type", sa.Text(), nullable=False),
        sa.Column("size_bytes", sa.Integer(), nullable=False),
        sa.Column("sha256", sa.Text(), nullable=False),
        sa.Column("local_path", sa.Text(), nullable=False),
        sa.Column("cdn_url", sa.Text(), nullable=False),
        sa.Column("message_created_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("archived_at", sa.DateTime(timezone=True), nullable=False),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint(
            "discord_message_id", "attachment_id", name="uq_reply_attachment_message_attachment"
        ),
    )
    op.create_index(
        "ix_reply_attachment_attachment_id", "reply_attachment", ["attachment_id"], unique=False
    )
    op.create_index(
        "ix_reply_attachment_author_archived",
        "reply_attachment",
        ["author_id", "archived_at"],
        unique=False,
    )
    op.create_index(
        "ix_reply_attachment_channel_archived",
        "reply_attachment",
        ["channel_id", "archived_at"],
        unique=False,
    )
    op.create_index(
        "ix_reply_attachment_archived_at", "reply_attachment", ["archived_at"], unique=False
    )
    op.create_index("ix_reply_attachment_sha256", "reply_attachment", ["sha256"], unique=False)
