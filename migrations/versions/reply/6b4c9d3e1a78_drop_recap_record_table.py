"""drop recap_record table

Revision ID: 6b4c9d3e1a78
Revises: 5a3b8c2d0f67
Create Date: 2026-12-24 16:30:00.000000
"""

from alembic import op

revision = "6b4c9d3e1a78"
down_revision = "5a3b8c2d0f67"
branch_labels = None
depends_on = None


def upgrade() -> None:
    """Applies this revision."""
    op.drop_index(index_name="ix_recap_record_status_year", table_name="recap_record")
    op.drop_table(table_name="recap_record")
