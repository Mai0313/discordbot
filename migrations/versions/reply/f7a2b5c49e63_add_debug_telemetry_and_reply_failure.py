"""add debug telemetry columns to reply_turn and reply_failure table

Revision ID: f7a2b5c49e63
Revises: e6f1a4b38d52
Create Date: 2026-12-08 18:00:00.000000
"""

from alembic import op
import sqlalchemy as sa

revision = "f7a2b5c49e63"
down_revision = "e6f1a4b38d52"
branch_labels = None
depends_on = None


def upgrade() -> None:
    """Applies this revision."""
    with op.batch_alter_table("reply_turn", schema=None) as batch_op:
        batch_op.add_column(sa.Column("selected_tools", sa.Text(), nullable=True))
        batch_op.add_column(sa.Column("triage_model", sa.Text(), nullable=True))
        batch_op.add_column(sa.Column("triage_seconds", sa.Float(), nullable=True))
        batch_op.add_column(sa.Column("triage_fallback", sa.Boolean(), nullable=True))
        batch_op.add_column(sa.Column("watch_video", sa.Boolean(), nullable=True))
        batch_op.add_column(sa.Column("link_context_sources", sa.Text(), nullable=True))
        batch_op.add_column(sa.Column("recall_user_ids", sa.Text(), nullable=True))
        batch_op.add_column(sa.Column("pre_answer_seconds", sa.Float(), nullable=True))
        batch_op.add_column(sa.Column("cited_domains", sa.Text(), nullable=True))
        batch_op.add_column(sa.Column("inline_memory_writes", sa.Integer(), nullable=True))
        batch_op.add_column(sa.Column("inline_memory_forgets", sa.Integer(), nullable=True))
        batch_op.add_column(sa.Column("inline_cooldown", sa.Boolean(), nullable=True))

    op.create_table(
        "reply_failure",
        sa.Column("id", sa.Integer(), autoincrement=True, nullable=False),
        sa.Column("source_message_id", sa.Integer(), nullable=False),
        sa.Column("guild_id", sa.Integer(), nullable=True),
        sa.Column("channel_id", sa.Integer(), nullable=False),
        sa.Column("author_id", sa.Integer(), nullable=False),
        sa.Column("author_name", sa.Text(), nullable=True),
        sa.Column("author_display_name", sa.Text(), nullable=True),
        sa.Column("surface", sa.Text(), nullable=False),
        sa.Column("route", sa.Text(), nullable=True),
        sa.Column("model", sa.Text(), nullable=True),
        sa.Column("effort", sa.Text(), nullable=True),
        sa.Column("backend", sa.Text(), nullable=True),
        sa.Column("streaming", sa.Boolean(), nullable=False),
        sa.Column("selected_tools", sa.Text(), nullable=True),
        sa.Column("error_type", sa.Text(), nullable=False),
        sa.Column("status_code", sa.Integer(), nullable=True),
        sa.Column("error_message", sa.Text(), nullable=False),
        sa.Column("elapsed_seconds", sa.Float(), nullable=False),
        sa.Column("had_reasoning", sa.Boolean(), nullable=False),
        sa.Column("had_content", sa.Boolean(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index("ix_reply_failure_created_at", "reply_failure", ["created_at"], unique=False)
    op.create_index(
        "ix_reply_failure_source_message_id", "reply_failure", ["source_message_id"], unique=False
    )
    op.create_index(
        "ix_reply_failure_author_created_at",
        "reply_failure",
        ["author_id", "created_at"],
        unique=False,
    )
