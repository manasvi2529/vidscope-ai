"""Add workspaces and ingestion_jobs tables, foreign keys, timestamps, and indexes.

Revision ID: 0002_workspaces_and_jobs
Revises: 0001_initial_ingestion
Create Date: 2026-12-10
"""

from __future__ import annotations

from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects import postgresql

revision = "0002_workspaces_and_jobs"
down_revision = "0001_initial_ingestion"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "workspaces",
        sa.Column(
            "id",
            postgresql.UUID(as_uuid=True),
            server_default=sa.text("gen_random_uuid()"),
            nullable=False,
        ),
        sa.Column("name", sa.String(length=256), nullable=False),
        sa.Column("slug", sa.String(length=128), nullable=False),
        sa.Column("description", sa.Text(), nullable=True),
        sa.Column(
            "is_default",
            sa.Boolean(),
            server_default=sa.text("false"),
            nullable=False,
        ),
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
        sa.UniqueConstraint("slug", name="uq_workspaces_slug"),
    )
    op.create_index("ix_workspaces_slug", "workspaces", ["slug"], unique=True)

    # Seed the default workspace so any existing videos remain valid under FK constraint.
    op.execute(
        """
        INSERT INTO workspaces (name, slug, description, is_default)
        VALUES ('Default Workspace', 'default', 'Default VIDSCOPE AI workspace', true)
        ON CONFLICT (slug) DO NOTHING
        """
    )

    op.add_column(
        "videos",
        sa.Column("workspace_id", postgresql.UUID(as_uuid=True), nullable=True),
    )
    op.execute(
        """
        UPDATE videos
        SET workspace_id = (SELECT id FROM workspaces WHERE slug = 'default' LIMIT 1)
        WHERE workspace_id IS NULL
        """
    )
    op.alter_column("videos", "workspace_id", nullable=False)
    op.create_foreign_key(
        "fk_videos_workspace_id",
        "videos",
        "workspaces",
        ["workspace_id"],
        ["id"],
        ondelete="CASCADE",
    )

    # Scope source_key uniqueness per workspace while keeping lookup index.
    op.drop_index("ix_videos_source_key", table_name="videos")
    op.drop_constraint("videos_source_key_key", "videos", type_="unique")
    op.create_index("ix_videos_source_key", "videos", ["source_key"], unique=False)
    op.create_unique_constraint(
        "uq_videos_workspace_source_key", "videos", ["workspace_id", "source_key"]
    )
    op.create_index("ix_videos_workspace_id", "videos", ["workspace_id"], unique=False)
    op.create_index("ix_videos_status", "videos", ["status"], unique=False)
    op.create_index("ix_videos_created_at", "videos", ["created_at"], unique=False)

    op.add_column(
        "transcript_segments",
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
    )
    op.create_index(
        "ix_transcript_segments_video_start",
        "transcript_segments",
        ["video_id", "start_sec"],
        unique=False,
    )

    op.create_table(
        "ingestion_jobs",
        sa.Column(
            "id",
            postgresql.UUID(as_uuid=True),
            server_default=sa.text("gen_random_uuid()"),
            nullable=False,
        ),
        sa.Column("workspace_id", postgresql.UUID(as_uuid=True), nullable=True),
        sa.Column("video_id", postgresql.UUID(as_uuid=True), nullable=True),
        sa.Column("source_type", sa.String(length=32), nullable=False),
        sa.Column("source_input", sa.Text(), nullable=False),
        sa.Column("youtube_id", sa.String(length=16), nullable=True),
        sa.Column("status", sa.String(length=32), nullable=False),
        sa.Column("stage_message", sa.Text(), nullable=True),
        sa.Column(
            "progress_percent",
            sa.Integer(),
            server_default=sa.text("0"),
            nullable=False,
        ),
        sa.Column("error_code", sa.String(length=64), nullable=True),
        sa.Column("error_message", sa.Text(), nullable=True),
        sa.Column(
            "started_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.Column("completed_at", sa.DateTime(timezone=True), nullable=True),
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
        sa.ForeignKeyConstraint(
            ["workspace_id"], ["workspaces.id"], ondelete="SET NULL"
        ),
        sa.ForeignKeyConstraint(["video_id"], ["videos.id"], ondelete="SET NULL"),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index(
        "ix_ingestion_jobs_workspace_id",
        "ingestion_jobs",
        ["workspace_id"],
        unique=False,
    )
    op.create_index(
        "ix_ingestion_jobs_video_id", "ingestion_jobs", ["video_id"], unique=False
    )
    op.create_index(
        "ix_ingestion_jobs_youtube_id", "ingestion_jobs", ["youtube_id"], unique=False
    )
    op.create_index(
        "ix_ingestion_jobs_status", "ingestion_jobs", ["status"], unique=False
    )
    op.create_index(
        "ix_ingestion_jobs_created_at", "ingestion_jobs", ["created_at"], unique=False
    )


def downgrade() -> None:
    op.drop_index("ix_ingestion_jobs_created_at", table_name="ingestion_jobs")
    op.drop_index("ix_ingestion_jobs_status", table_name="ingestion_jobs")
    op.drop_index("ix_ingestion_jobs_youtube_id", table_name="ingestion_jobs")
    op.drop_index("ix_ingestion_jobs_video_id", table_name="ingestion_jobs")
    op.drop_index("ix_ingestion_jobs_workspace_id", table_name="ingestion_jobs")
    op.drop_table("ingestion_jobs")

    op.drop_index("ix_transcript_segments_video_start", table_name="transcript_segments")
    op.drop_column("transcript_segments", "created_at")

    op.drop_index("ix_videos_created_at", table_name="videos")
    op.drop_index("ix_videos_status", table_name="videos")
    op.drop_index("ix_videos_workspace_id", table_name="videos")
    op.drop_constraint("uq_videos_workspace_source_key", "videos", type_="unique")
    op.drop_index("ix_videos_source_key", table_name="videos")
    op.create_unique_constraint("videos_source_key_key", "videos", ["source_key"])
    op.create_index("ix_videos_source_key", "videos", ["source_key"], unique=True)
    op.drop_constraint("fk_videos_workspace_id", "videos", type_="foreignkey")
    op.drop_column("videos", "workspace_id")

    op.drop_index("ix_workspaces_slug", table_name="workspaces")
    op.drop_table("workspaces")
