"""add user_cooldown table

Revision ID: c4d8e2f19b30
Revises: b8f2d4e61a90
Create Date: 2026-12-02 01:00:00.000000
"""

from alembic import op
import sqlalchemy as sa

revision = "c4d8e2f19b30"
down_revision = "b8f2d4e61a90"
branch_labels = None
depends_on = None


def upgrade() -> None:
    """Applies this revision."""
    op.create_table(
        "user_cooldown",
        sa.Column("id", sa.Integer(), autoincrement=True, nullable=False),
        sa.Column("target_user_id", sa.Integer(), nullable=False),
        sa.Column("triggered_by_user_id", sa.Integer(), nullable=False),
        sa.Column("guild_id", sa.Integer(), nullable=True),
        sa.Column("channel_id", sa.Integer(), nullable=False),
        sa.Column("source_message_id", sa.Integer(), nullable=False),
        sa.Column("reply_message_id", sa.Integer(), nullable=True),
        sa.Column("model", sa.Text(), nullable=False),
        sa.Column("reason", sa.Text(), nullable=False),
        sa.Column("expires_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index(
        "ix_user_cooldown_target_expires",
        "user_cooldown",
        ["target_user_id", "expires_at"],
        unique=False,
    )
