"""Add auto_expand_xiaohongshu column to guild_settings

Revision ID: f9c3a8d14b20
Revises: e4b7d2c19a05
Create Date: 2026-12-21 23:20:00.000000
"""

from alembic import op
import sqlalchemy as sa

revision = "f9c3a8d14b20"
down_revision = "e4b7d2c19a05"
branch_labels = None
depends_on = None


def upgrade() -> None:
    """Applies this revision."""
    op.add_column(
        "guild_settings", sa.Column("auto_expand_xiaohongshu", sa.Boolean(), nullable=True)
    )
