"""replace user_cooldown with user_restriction table

Revision ID: e6f1a4b38d52
Revises: d5e9f3a20c41
Create Date: 2026-12-02 16:00:00.000000
"""

from alembic import op
import sqlalchemy as sa

revision = "e6f1a4b38d52"
down_revision = "d5e9f3a20c41"
branch_labels = None
depends_on = None


def upgrade() -> None:
    """Applies this revision."""
    op.drop_index("ix_user_cooldown_target_expires", table_name="user_cooldown")
    op.drop_table("user_cooldown")
    op.create_table(
        "user_restriction",
        sa.Column("id", sa.Integer(), autoincrement=True, nullable=False),
        sa.Column("target_user_id", sa.Integer(), nullable=False),
        sa.Column("kind", sa.Text(), nullable=False),
        sa.Column("source", sa.Text(), nullable=False),
        sa.Column("reason", sa.Text(), nullable=True),
        sa.Column("comment", sa.Text(), nullable=True),
        sa.Column("triggered_by_user_id", sa.Integer(), nullable=True),
        sa.Column("guild_id", sa.Integer(), nullable=True),
        sa.Column("channel_id", sa.Integer(), nullable=True),
        sa.Column("source_message_id", sa.Integer(), nullable=True),
        sa.Column("reply_message_id", sa.Integer(), nullable=True),
        sa.Column("model", sa.Text(), nullable=True),
        sa.Column("expires_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("revoked_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index(
        "ix_user_restriction_target_active",
        "user_restriction",
        ["target_user_id", "revoked_at", "expires_at"],
        unique=False,
    )
    op.create_index(
        "ix_user_restriction_kind_active",
        "user_restriction",
        ["kind", "revoked_at", "expires_at"],
        unique=False,
    )
