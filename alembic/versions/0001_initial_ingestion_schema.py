"""Initial Day 1 ingestion schema (videos, transcript_segments, pgvector extension).

Revision ID: 0001_initial_ingestion
Revises:
Create Date: 2026-12-10
"""

from __future__ import annotations

from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects import postgresql

revision = "0001_initial_ingestion"
down_revision = None
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.execute("CREATE EXTENSION IF NOT EXISTS vector")

    op.create_table(
        "videos",
        sa.Column("id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("source_key", sa.String(length=128), nullable=False),
        sa.Column("youtube_id", sa.String(length=16), nullable=True),
        sa.Column("source_type", sa.String(length=32), nullable=False),
        sa.Column("url", sa.Text(), nullable=True),
        sa.Column("canonical_url", sa.Text(), nullable=True),
        sa.Column("title", sa.String(length=512), nullable=False),
        sa.Column("channel", sa.String(length=256), nullable=True),
        sa.Column("duration_sec", sa.Integer(), nullable=True),
        sa.Column("thumbnail_url", sa.Text(), nullable=True),
        sa.Column("metadata_source", sa.String(length=64), nullable=True),
        sa.Column("language", sa.String(length=32), nullable=True),
        sa.Column("transcript_type", sa.String(length=32), nullable=False),
        sa.Column("has_timestamps", sa.Boolean(), nullable=False),
        sa.Column("content_hash", sa.String(length=64), nullable=False),
        sa.Column("status", sa.String(length=32), nullable=False),
        sa.Column("error_message", sa.Text(), nullable=True),
        sa.Column("segment_count", sa.Integer(), nullable=False),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.Column(
            "updated_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint("source_key"),
    )
    op.create_index("ix_videos_source_key", "videos", ["source_key"], unique=True)
    op.create_index("ix_videos_youtube_id", "videos", ["youtube_id"], unique=False)

    op.create_table(
        "transcript_segments",
        sa.Column("id", sa.BigInteger(), autoincrement=True, nullable=False),
        sa.Column("video_id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("seq_idx", sa.Integer(), nullable=False),
        sa.Column("start_sec", sa.Double(), nullable=True),
        sa.Column("duration_sec", sa.Double(), nullable=True),
        sa.Column("end_sec", sa.Double(), nullable=True),
        sa.Column("raw_text", sa.Text(), nullable=False),
        sa.Column("cleaned_text", sa.Text(), nullable=False),
        sa.ForeignKeyConstraint(["video_id"], ["videos.id"], ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint("video_id", "seq_idx", name="uq_transcript_segments_video_seq"),
    )
    op.create_index(
        "ix_transcript_segments_video_id",
        "transcript_segments",
        ["video_id"],
        unique=False,
    )


def downgrade() -> None:
    op.drop_index("ix_transcript_segments_video_id", table_name="transcript_segments")
    op.drop_table("transcript_segments")
    op.drop_index("ix_videos_youtube_id", table_name="videos")
    op.drop_index("ix_videos_source_key", table_name="videos")
    op.drop_table("videos")
