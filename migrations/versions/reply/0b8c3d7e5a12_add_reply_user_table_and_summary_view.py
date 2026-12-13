"""add reply_user table and reply_user_summary view

Revision ID: 0b8c3d7e5a12
Revises: f7a2b5c49e63
Create Date: 2026-12-14 02:00:00.000000
"""

from alembic import op
import sqlalchemy as sa

revision = "0b8c3d7e5a12"
down_revision = "f7a2b5c49e63"
branch_labels = None
depends_on = None


def upgrade() -> None:
    """Applies this revision."""
    op.create_table(
        "reply_user",
        sa.Column("user_id", sa.Integer(), nullable=False),
        sa.Column("username", sa.Text(), nullable=True),
        sa.Column("global_name", sa.Text(), nullable=True),
        sa.Column("avatar_url", sa.Text(), nullable=True),
        sa.Column("first_seen_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("last_seen_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
        sa.PrimaryKeyConstraint("user_id"),
    )
    op.create_index("ix_reply_user_last_seen_at", "reply_user", ["last_seen_at"], unique=False)

    op.execute(
        """
        WITH user_events AS (
            SELECT author_id AS user_id, created_at AS first_at, created_at AS last_at
            FROM reply_turn
            UNION ALL
            SELECT author_id AS user_id, created_at AS first_at, created_at AS last_at
            FROM reply_failure
            UNION ALL
            SELECT
                user_id AS user_id,
                created_at AS first_at,
                MAX(created_at, COALESCE(updated_at, created_at)) AS last_at
            FROM reply_feedback
            UNION ALL
            SELECT user_id AS user_id, created_at AS first_at, created_at AS last_at
            FROM access_denial
            UNION ALL
            SELECT
                owner_id AS user_id,
                created_at AS first_at,
                MAX(created_at, COALESCE(updated_at, created_at)) AS last_at
            FROM research
        ),
        user_bounds AS (
            SELECT
                user_id,
                MIN(first_at) AS first_seen_at,
                MAX(last_at) AS last_seen_at
            FROM user_events
            GROUP BY user_id
        ),
        username_events AS (
            SELECT
                author_id AS user_id,
                NULLIF(TRIM(author_name), '') AS username,
                created_at AS seen_at,
                1 AS source_rank
            FROM reply_turn
            WHERE NULLIF(TRIM(author_name), '') IS NOT NULL
            UNION ALL
            SELECT
                author_id AS user_id,
                NULLIF(TRIM(author_name), '') AS username,
                created_at AS seen_at,
                2 AS source_rank
            FROM reply_failure
            WHERE NULLIF(TRIM(author_name), '') IS NOT NULL
            UNION ALL
            SELECT
                user_id AS user_id,
                NULLIF(TRIM(user_name), '') AS username,
                MAX(created_at, COALESCE(updated_at, created_at)) AS seen_at,
                3 AS source_rank
            FROM reply_feedback
            WHERE NULLIF(TRIM(user_name), '') IS NOT NULL
            UNION ALL
            SELECT
                user_id AS user_id,
                NULLIF(TRIM(user_name), '') AS username,
                created_at AS seen_at,
                4 AS source_rank
            FROM access_denial
            WHERE NULLIF(TRIM(user_name), '') IS NOT NULL
        ),
        latest_usernames AS (
            SELECT
                user_id,
                username,
                ROW_NUMBER() OVER (
                    PARTITION BY user_id
                    ORDER BY seen_at DESC, source_rank ASC, username ASC
                ) AS rn
            FROM username_events
        )
        INSERT INTO reply_user (
            user_id,
            username,
            global_name,
            avatar_url,
            first_seen_at,
            last_seen_at,
            updated_at
        )
        SELECT
            b.user_id,
            u.username,
            NULL AS global_name,
            NULL AS avatar_url,
            b.first_seen_at,
            b.last_seen_at,
            b.last_seen_at AS updated_at
        FROM user_bounds AS b
        LEFT JOIN latest_usernames AS u
            ON u.user_id = b.user_id AND u.rn = 1
        """
    )

    # SQLite 3.25+ validates and rewrites VIEW definitions during `ALTER TABLE ... RENAME TO ...`,
    # which breaks Alembic's `batch_alter_table` rebuilds on tables referenced below. Any future
    # table-rebuilding migration on `reply.db` must `DROP VIEW IF EXISTS reply_user_summary`
    # before the batch rebuild and recreate this view afterward.
    op.execute(
        """
        CREATE VIEW reply_user_summary AS
        WITH turn_agg AS (
            SELECT
                author_id AS user_id,
                COUNT(*) AS turn_count,
                SUM(CASE WHEN route = 'QA' THEN 1 ELSE 0 END) AS qa_turn_count,
                SUM(CASE WHEN route = 'IMAGE' THEN 1 ELSE 0 END) AS image_turn_count,
                SUM(CASE WHEN route = 'VIDEO' THEN 1 ELSE 0 END) AS video_turn_count,
                COALESCE(SUM(COALESCE(input_tokens, 0)), 0) AS input_tokens,
                COALESCE(SUM(COALESCE(output_tokens, 0)), 0) AS output_tokens,
                COALESCE(
                    SUM(
                        CASE
                            WHEN cached_tokens IS NULL
                                OR cached_tokens <= 0
                                OR input_tokens IS NULL
                                OR input_tokens <= 0 THEN 0
                            WHEN cached_tokens > input_tokens THEN input_tokens
                            ELSE cached_tokens
                        END
                    ),
                    0
                ) AS cached_tokens,
                COALESCE(SUM(COALESCE(cache_write_tokens, 0)), 0) AS cache_write_tokens,
                COALESCE(SUM(COALESCE(cost_usd, 0.0)), 0.0) AS cost_usd,
                MAX(created_at) AS last_turn_at
            FROM reply_turn
            GROUP BY author_id
        ),
        research_agg AS (
            SELECT
                owner_id AS user_id,
                COUNT(*) AS research_count,
                COALESCE(SUM(COALESCE(input_tokens, 0)), 0) AS input_tokens,
                COALESCE(SUM(COALESCE(output_tokens, 0)), 0) AS output_tokens,
                COALESCE(
                    SUM(
                        CASE
                            WHEN cached_tokens IS NULL
                                OR cached_tokens <= 0
                                OR input_tokens IS NULL
                                OR input_tokens <= 0 THEN 0
                            WHEN cached_tokens > input_tokens THEN input_tokens
                            ELSE cached_tokens
                        END
                    ),
                    0
                ) AS cached_tokens,
                COALESCE(SUM(COALESCE(cost_usd, 0.0)), 0.0) AS cost_usd,
                MAX(created_at) AS last_research_at
            FROM research
            GROUP BY owner_id
        ),
        failure_agg AS (
            SELECT
                author_id AS user_id,
                COUNT(*) AS failure_count
            FROM reply_failure
            GROUP BY author_id
        ),
        feedback_agg AS (
            SELECT
                user_id,
                SUM(CASE WHEN vote = 'up' THEN 1 ELSE 0 END) AS upvotes,
                SUM(
                    CASE
                        WHEN vote = 'down' AND COALESCE(reason_tag, '') != 'regen' THEN 1
                        ELSE 0
                    END
                ) AS downvotes,
                SUM(
                    CASE
                        WHEN vote = 'down' AND reason_tag = 'regen' THEN 1
                        ELSE 0
                    END
                ) AS regens
            FROM reply_feedback
            GROUP BY user_id
        ),
        denial_agg AS (
            SELECT
                user_id,
                COUNT(*) AS denial_count
            FROM access_denial
            GROUP BY user_id
        )
        SELECT
            u.user_id,
            u.username,
            u.global_name,
            u.avatar_url,
            u.first_seen_at,
            u.last_seen_at,
            u.updated_at,
            COALESCE(t.turn_count, 0) AS turn_count,
            COALESCE(t.qa_turn_count, 0) AS qa_turn_count,
            COALESCE(t.image_turn_count, 0) AS image_turn_count,
            COALESCE(t.video_turn_count, 0) AS video_turn_count,
            COALESCE(r.research_count, 0) AS research_count,
            COALESCE(fl.failure_count, 0) AS failure_count,
            COALESCE(fb.upvotes, 0) AS upvotes,
            COALESCE(fb.downvotes, 0) AS downvotes,
            COALESCE(fb.regens, 0) AS regens,
            COALESCE(d.denial_count, 0) AS denial_count,
            COALESCE(t.input_tokens, 0) + COALESCE(r.input_tokens, 0) AS total_input_tokens,
            COALESCE(t.output_tokens, 0) + COALESCE(r.output_tokens, 0) AS total_output_tokens,
            COALESCE(t.cached_tokens, 0) + COALESCE(r.cached_tokens, 0) AS total_cached_tokens,
            COALESCE(t.cache_write_tokens, 0) AS total_cache_write_tokens,
            COALESCE(t.cost_usd, 0.0) + COALESCE(r.cost_usd, 0.0) AS total_cost_usd,
            t.last_turn_at,
            r.last_research_at
        FROM reply_user AS u
        LEFT JOIN turn_agg AS t ON t.user_id = u.user_id
        LEFT JOIN research_agg AS r ON r.user_id = u.user_id
        LEFT JOIN failure_agg AS fl ON fl.user_id = u.user_id
        LEFT JOIN feedback_agg AS fb ON fb.user_id = u.user_id
        LEFT JOIN denial_agg AS d ON d.user_id = u.user_id
        """
    )
