"""add access_denial table

Revision ID: d5e9f3a20c41
Revises: c4d8e2f19b30
Create Date: 2026-12-02 02:10:00.000000
"""

from alembic import op
import sqlalchemy as sa

revision = "d5e9f3a20c41"
down_revision = "c4d8e2f19b30"
branch_labels = None
depends_on = None


def upgrade() -> None:
    """Applies this revision."""
    op.create_table(
        "access_denial",
        sa.Column("id", sa.Integer(), autoincrement=True, nullable=False),
        sa.Column("restriction", sa.Text(), nullable=False),
        sa.Column("surface", sa.Text(), nullable=False),
        sa.Column("user_id", sa.Integer(), nullable=False),
        sa.Column("user_name", sa.Text(), nullable=True),
        sa.Column("user_display_name", sa.Text(), nullable=True),
        sa.Column("guild_id", sa.Integer(), nullable=True),
        sa.Column("channel_id", sa.Integer(), nullable=False),
        sa.Column("source_message_id", sa.Integer(), nullable=True),
        sa.Column("content", sa.Text(), nullable=True),
        sa.Column("notice_sent", sa.Text(), nullable=False),
        sa.Column("remaining_seconds", sa.Integer(), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index(
        "ix_access_denial_user_created_at",
        "access_denial",
        ["user_id", "created_at"],
        unique=False,
    )
    op.create_index("ix_access_denial_created_at", "access_denial", ["created_at"], unique=False)
