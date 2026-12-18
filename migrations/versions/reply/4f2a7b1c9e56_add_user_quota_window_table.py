"""add user_quota_window table

Revision ID: 4f2a7b1c9e56
Revises: 3e1f6a0b8d45
Create Date: 2026-12-18 14:45:00.000000
"""

from alembic import op
import sqlalchemy as sa

revision = "4f2a7b1c9e56"
down_revision = "3e1f6a0b8d45"
branch_labels = None
depends_on = None


def upgrade() -> None:
    """Applies this revision."""
    op.create_table(
        "user_quota_window",
        sa.Column("user_id", sa.Integer(), nullable=False),
        sa.Column("window_started_at", sa.DateTime(timezone=True), nullable=False),
        sa.PrimaryKeyConstraint("user_id"),
    )
