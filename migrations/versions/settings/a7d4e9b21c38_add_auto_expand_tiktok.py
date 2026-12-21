"""Add auto_expand_tiktok column to guild_settings

Revision ID: a7d4e9b21c38
Revises: f9c3a8d14b20
Create Date: 2026-12-22 00:30:00.000000
"""

from alembic import op
import sqlalchemy as sa

revision = "a7d4e9b21c38"
down_revision = "f9c3a8d14b20"
branch_labels = None
depends_on = None


def upgrade() -> None:
    """Applies this revision."""
    op.add_column("guild_settings", sa.Column("auto_expand_tiktok", sa.Boolean(), nullable=True))
