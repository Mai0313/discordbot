"""add feature_usage table

Revision ID: 3e1f6a0b8d45
Revises: 2d0e5f9a7c34
Create Date: 2026-12-15 15:30:00.000000
"""

from alembic import op
import sqlalchemy as sa

revision = "3e1f6a0b8d45"
down_revision = "2d0e5f9a7c34"
branch_labels = None
depends_on = None


def upgrade() -> None:
    """Applies this revision."""
    op.create_table(
        "feature_usage",
        sa.Column("id", sa.Integer(), autoincrement=True, nullable=False),
        sa.Column("at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("kind", sa.Text(), nullable=False),
        sa.Column("name", sa.Text(), nullable=False),
        sa.Column("user_id", sa.Integer(), nullable=False),
        sa.Column("user_name", sa.Text(), server_default=sa.text(text="''"), nullable=False),
        sa.Column("guild_id", sa.Integer(), nullable=True),
        sa.Column("channel_id", sa.Integer(), nullable=True),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index("ix_feature_usage_at", "feature_usage", ["at"], unique=False)
    op.create_index(
        "ix_feature_usage_kind_name_at", "feature_usage", ["kind", "name", "at"], unique=False
    )
    op.create_index("ix_feature_usage_user_at", "feature_usage", ["user_id", "at"], unique=False)
