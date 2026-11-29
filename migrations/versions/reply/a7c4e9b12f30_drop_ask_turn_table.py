"""drop ask_turn table

Revision ID: a7c4e9b12f30
Revises: 22fcb3ef8eab
Create Date: 2026-11-29 19:15:00.000000
"""

from alembic import op

revision = "a7c4e9b12f30"
down_revision = "22fcb3ef8eab"
branch_labels = None
depends_on = None


def upgrade() -> None:
    """Applies this revision."""
    op.drop_table("ask_turn")
