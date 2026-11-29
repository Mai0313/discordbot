"""add telemetry columns to reply_turn and research

Revision ID: b8f2d4e61a90
Revises: a7c4e9b12f30
Create Date: 2026-11-29 20:15:00.000000
"""

from alembic import op
import sqlalchemy as sa

revision = "b8f2d4e61a90"
down_revision = "a7c4e9b12f30"
branch_labels = None
depends_on = None


def upgrade() -> None:
    """Applies this revision."""
    with op.batch_alter_table("reply_turn", schema=None) as batch_op:
        batch_op.add_column(sa.Column("requested_model", sa.Text(), nullable=True))
        batch_op.add_column(sa.Column("streaming", sa.Boolean(), nullable=True))
        batch_op.add_column(sa.Column("input_tokens", sa.Integer(), nullable=True))
        batch_op.add_column(sa.Column("output_tokens", sa.Integer(), nullable=True))
        batch_op.add_column(sa.Column("cached_tokens", sa.Integer(), nullable=True))
        batch_op.add_column(sa.Column("cache_write_tokens", sa.Integer(), nullable=True))
        batch_op.add_column(sa.Column("cost_usd", sa.Float(), nullable=True))
        batch_op.add_column(sa.Column("first_reasoning_seconds", sa.Float(), nullable=True))
        batch_op.add_column(sa.Column("first_token_seconds", sa.Float(), nullable=True))
        batch_op.add_column(sa.Column("reasoning_chars", sa.Integer(), nullable=True))
        batch_op.add_column(sa.Column("history_count", sa.Integer(), nullable=True))
        batch_op.add_column(sa.Column("anchor_reused", sa.Boolean(), nullable=True))
        batch_op.add_column(sa.Column("media_parts", sa.Integer(), nullable=True))
        batch_op.add_column(sa.Column("link_blocks", sa.Integer(), nullable=True))
        batch_op.add_column(sa.Column("has_server_memory", sa.Boolean(), nullable=True))
        batch_op.add_column(sa.Column("has_user_memory", sa.Boolean(), nullable=True))
        batch_op.add_column(sa.Column("has_tone", sa.Boolean(), nullable=True))
        batch_op.add_column(sa.Column("memory_users_count", sa.Integer(), nullable=True))
        batch_op.add_column(sa.Column("web_search_queries", sa.Integer(), nullable=True))
        batch_op.add_column(sa.Column("url_fetches", sa.Integer(), nullable=True))
        batch_op.add_column(sa.Column("url_citations", sa.Integer(), nullable=True))
        batch_op.add_column(sa.Column("inline_voice", sa.Boolean(), nullable=True))
        batch_op.add_column(sa.Column("inline_images", sa.Integer(), nullable=True))
        batch_op.add_column(sa.Column("inline_music", sa.Boolean(), nullable=True))
        batch_op.add_column(sa.Column("inline_video", sa.Boolean(), nullable=True))
        batch_op.add_column(sa.Column("inline_research", sa.Boolean(), nullable=True))
        batch_op.create_index(
            "ix_reply_turn_author_created_at", ["author_id", "created_at"], unique=False
        )
        batch_op.create_index(
            "ix_reply_turn_channel_created_at", ["channel_id", "created_at"], unique=False
        )

    with op.batch_alter_table("research", schema=None) as batch_op:
        batch_op.add_column(sa.Column("input_tokens", sa.Integer(), nullable=True))
        batch_op.add_column(sa.Column("output_tokens", sa.Integer(), nullable=True))
        batch_op.add_column(sa.Column("cached_tokens", sa.Integer(), nullable=True))
        batch_op.add_column(sa.Column("cost_usd", sa.Float(), nullable=True))
