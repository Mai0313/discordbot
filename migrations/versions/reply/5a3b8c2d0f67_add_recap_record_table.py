"""add recap_record table

Revision ID: 5a3b8c2d0f67
Revises: 4f2a7b1c9e56
Create Date: 2026-12-24 14:35:00.000000
"""

from alembic import op
import sqlalchemy as sa

revision = "5a3b8c2d0f67"
down_revision = "4f2a7b1c9e56"
branch_labels = None
depends_on = None


def upgrade() -> None:
    """Applies this revision."""
    op.create_table(
        "recap_record",
        sa.Column("id", sa.Integer(), autoincrement=True, nullable=False),
        sa.Column("scope_type", sa.String(length=16), nullable=False),
        sa.Column("scope_id", sa.BigInteger(), nullable=False),
        sa.Column("year", sa.Integer(), nullable=False),
        sa.Column("status", sa.String(length=16), nullable=False),
        sa.Column("attempts", sa.Integer(), nullable=False),
        sa.Column("last_error", sa.Text(), nullable=True),
        sa.Column("title", sa.Text(), nullable=True),
        sa.Column("card_count", sa.Integer(), nullable=False),
        sa.Column("prompt_shown_count", sa.Integer(), nullable=False),
        sa.Column("viewed_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("notify_on_ready", sa.Boolean(), nullable=False),
        sa.Column("notified_dm_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("cost_usd", sa.Float(), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("completed_at", sa.DateTime(timezone=True), nullable=True),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint("scope_type", "scope_id", "year", name="uq_recap_record_scope_year"),
    )
    op.create_index(
        "ix_recap_record_status_year", "recap_record", ["status", "year"], unique=False
    )
