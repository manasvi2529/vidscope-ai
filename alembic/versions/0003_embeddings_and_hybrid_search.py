"""Add pgvector embedding and simple-FTS columns and indexes to transcript_segments.

Revision ID: 0003_embeddings_and_hybrid
Revises: 0002_workspaces_and_jobs
Create Date: 2026-12-10
"""

from __future__ import annotations

from alembic import op
import pgvector.sqlalchemy
import sqlalchemy as sa

revision = "0003_embeddings_and_hybrid"
down_revision = "0002_workspaces_and_jobs"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column(
        "transcript_segments",
        sa.Column("embedding", pgvector.sqlalchemy.Vector(1536), nullable=True),
    )
    op.add_column(
        "transcript_segments",
        sa.Column("embedding_model", sa.String(length=128), nullable=True),
    )
    op.add_column(
        "transcript_segments",
        sa.Column("embedding_dim", sa.Integer(), nullable=True),
    )
    op.add_column(
        "transcript_segments",
        sa.Column("embedded_at", sa.DateTime(timezone=True), nullable=True),
    )
    op.add_column(
        "transcript_segments",
        sa.Column(
            "embedding_status",
            sa.String(length=32),
            server_default=sa.text("'pending'"),
            nullable=False,
        ),
    )
    op.add_column(
        "transcript_segments",
        sa.Column("embedding_error", sa.Text(), nullable=True),
    )
    op.execute(
        """
        ALTER TABLE transcript_segments
        ADD COLUMN search_tsv tsvector
        GENERATED ALWAYS AS (to_tsvector('simple', coalesce(cleaned_text, ''))) STORED
        """
    )

    op.execute(
        """
        CREATE INDEX ix_transcript_segments_embedding_hnsw
        ON transcript_segments
        USING hnsw (embedding vector_cosine_ops)
        """
    )
    op.execute(
        """
        CREATE INDEX ix_transcript_segments_search_tsv_gin
        ON transcript_segments
        USING gin (search_tsv)
        """
    )
    op.create_index(
        "ix_transcript_segments_embedding_status",
        "transcript_segments",
        ["video_id", "embedding_status"],
        unique=False,
    )
    op.create_index(
        "ix_videos_workspace_id_id",
        "videos",
        ["workspace_id", "id"],
        unique=False,
    )


def downgrade() -> None:
    op.drop_index("ix_videos_workspace_id_id", table_name="videos")
    op.drop_index(
        "ix_transcript_segments_embedding_status",
        table_name="transcript_segments",
    )
    op.execute("DROP INDEX IF EXISTS ix_transcript_segments_search_tsv_gin")
    op.execute("DROP INDEX IF EXISTS ix_transcript_segments_embedding_hnsw")
    op.drop_column("transcript_segments", "search_tsv")
    op.drop_column("transcript_segments", "embedding_error")
    op.drop_column("transcript_segments", "embedding_status")
    op.drop_column("transcript_segments", "embedded_at")
    op.drop_column("transcript_segments", "embedding_dim")
    op.drop_column("transcript_segments", "embedding_model")
    op.drop_column("transcript_segments", "embedding")
