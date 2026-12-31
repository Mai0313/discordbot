"""add interrupted_turn table

Revision ID: 8d5a1c7e3f92
Revises: 6b4c9d3e1a78
Create Date: 2026-12-31 23:20:00.000000
"""

from alembic import op
import sqlalchemy as sa

revision = "8d5a1c7e3f92"
down_revision = "6b4c9d3e1a78"
branch_labels = None
depends_on = None


def upgrade() -> None:
    """Applies this revision."""
    op.create_table(
        "interrupted_turn",
        sa.Column("source_message_id", sa.Integer(), nullable=False),
        sa.Column("channel_id", sa.Integer(), nullable=False),
        sa.Column("is_rerun", sa.Boolean(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.PrimaryKeyConstraint("source_message_id"),
    )
