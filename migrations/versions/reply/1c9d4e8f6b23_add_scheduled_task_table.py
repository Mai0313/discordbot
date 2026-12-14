"""add scheduled_task table

Revision ID: 1c9d4e8f6b23
Revises: 0b8c3d7e5a12
Create Date: 2026-12-14 14:20:00.000000
"""

from alembic import op
import sqlalchemy as sa

revision = "1c9d4e8f6b23"
down_revision = "0b8c3d7e5a12"
branch_labels = None
depends_on = None


def upgrade() -> None:
    """Applies this revision."""
    op.create_table(
        "scheduled_task",
        sa.Column("id", sa.Integer(), autoincrement=True, nullable=False),
        sa.Column("user_id", sa.Integer(), nullable=False),
        sa.Column("guild_id", sa.Integer(), nullable=True),
        sa.Column("channel_id", sa.Integer(), nullable=False),
        sa.Column("source_message_id", sa.Integer(), nullable=False),
        sa.Column("status", sa.Text(), nullable=False),
        sa.Column("schedule_json", sa.Text(), nullable=False),
        sa.Column("prompt", sa.Text(), nullable=False),
        sa.Column("next_run_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("last_run_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("run_count", sa.Integer(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index(
        "ix_scheduled_task_status_next_run",
        "scheduled_task",
        ["status", "next_run_at"],
        unique=False,
    )
    op.create_index(
        "ix_scheduled_task_user_status", "scheduled_task", ["user_id", "status"], unique=False
    )
