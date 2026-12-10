"""Add workspace-scoped knowledge graph, extraction checkpoint, and research report tables.

Revision ID: 0004_knowledge_graph_reports
Revises: 0003_embeddings_and_hybrid
Create Date: 2026-12-10
"""

from __future__ import annotations

from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects import postgresql

revision = "0004_knowledge_graph_reports"
down_revision = "0003_embeddings_and_hybrid"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_unique_constraint(
        "uq_videos_id_workspace",
        "videos",
        ["id", "workspace_id"],
    )
    op.create_unique_constraint(
        "uq_transcript_segments_id_video",
        "transcript_segments",
        ["id", "video_id"],
    )

    op.create_table(
        "knowledge_nodes",
        sa.Column(
            "id",
            postgresql.UUID(as_uuid=True),
            server_default=sa.text("gen_random_uuid()"),
            nullable=False,
        ),
        sa.Column("workspace_id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("canonical_key", sa.String(length=256), nullable=False),
        sa.Column("canonical_name", sa.String(length=256), nullable=False),
        sa.Column("node_type", sa.String(length=64), nullable=False),
        sa.Column("description", sa.Text(), nullable=True),
        sa.Column(
            "surface_forms_json",
            sa.Text(),
            server_default=sa.text("'[]'"),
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
        sa.ForeignKeyConstraint(["workspace_id"], ["workspaces.id"], ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint("id", "workspace_id", name="uq_knowledge_nodes_id_ws"),
        sa.UniqueConstraint(
            "workspace_id",
            "canonical_key",
            "node_type",
            name="uq_knowledge_nodes_ws_key_type",
        ),
    )
    op.create_index(
        "ix_knowledge_nodes_workspace_id", "knowledge_nodes", ["workspace_id"], unique=False
    )
    op.create_index(
        "ix_knowledge_nodes_ws_name",
        "knowledge_nodes",
        ["workspace_id", "canonical_name"],
        unique=False,
    )
    op.create_index(
        "ix_knowledge_nodes_ws_type",
        "knowledge_nodes",
        ["workspace_id", "node_type"],
        unique=False,
    )

    op.create_table(
        "knowledge_edges",
        sa.Column(
            "id",
            postgresql.UUID(as_uuid=True),
            server_default=sa.text("gen_random_uuid()"),
            nullable=False,
        ),
        sa.Column("workspace_id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("source_node_id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("target_node_id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("relationship_type", sa.String(length=128), nullable=False),
        sa.Column("relationship_description", sa.Text(), nullable=False),
        sa.Column("confidence_label", sa.String(length=32), nullable=False),
        sa.Column("extraction_method", sa.String(length=64), nullable=False),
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
        sa.CheckConstraint(
            "source_node_id <> target_node_id",
            name="ck_knowledge_edges_no_self_loop",
        ),
        sa.ForeignKeyConstraint(
            ["workspace_id"],
            ["workspaces.id"],
            ondelete="CASCADE",
            name="fk_knowledge_edges_workspace",
        ),
        sa.ForeignKeyConstraint(
            ["source_node_id", "workspace_id"],
            ["knowledge_nodes.id", "knowledge_nodes.workspace_id"],
            ondelete="CASCADE",
            name="fk_knowledge_edges_source_ws",
        ),
        sa.ForeignKeyConstraint(
            ["target_node_id", "workspace_id"],
            ["knowledge_nodes.id", "knowledge_nodes.workspace_id"],
            ondelete="CASCADE",
            name="fk_knowledge_edges_target_ws",
        ),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint("id", "workspace_id", name="uq_knowledge_edges_id_ws"),
        sa.UniqueConstraint(
            "workspace_id",
            "source_node_id",
            "target_node_id",
            "relationship_type",
            "extraction_method",
            name="uq_knowledge_edges_ws_src_tgt_rel_method",
        ),
    )
    op.create_index(
        "ix_knowledge_edges_workspace_id", "knowledge_edges", ["workspace_id"], unique=False
    )
    op.create_index(
        "ix_knowledge_edges_ws_source",
        "knowledge_edges",
        ["workspace_id", "source_node_id"],
        unique=False,
    )
    op.create_index(
        "ix_knowledge_edges_ws_target",
        "knowledge_edges",
        ["workspace_id", "target_node_id"],
        unique=False,
    )
    op.create_index(
        "ix_knowledge_edges_ws_type",
        "knowledge_edges",
        ["workspace_id", "relationship_type"],
        unique=False,
    )

    op.create_table(
        "knowledge_evidence",
        sa.Column(
            "id",
            postgresql.UUID(as_uuid=True),
            server_default=sa.text("gen_random_uuid()"),
            nullable=False,
        ),
        sa.Column("workspace_id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("node_id", postgresql.UUID(as_uuid=True), nullable=True),
        sa.Column("edge_id", postgresql.UUID(as_uuid=True), nullable=True),
        sa.Column("video_id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("segment_id", sa.BigInteger(), nullable=False),
        sa.Column("evidence_text", sa.Text(), nullable=True),
        sa.Column("evidence_type", sa.String(length=32), nullable=False),
        sa.Column("start_sec", sa.Double(), nullable=True),
        sa.Column("end_sec", sa.Double(), nullable=True),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.CheckConstraint(
            "(node_id IS NOT NULL AND edge_id IS NULL) OR (node_id IS NULL AND edge_id IS NOT NULL)",
            name="ck_knowledge_evidence_target",
        ),
        sa.ForeignKeyConstraint(
            ["workspace_id"],
            ["workspaces.id"],
            ondelete="CASCADE",
            name="fk_knowledge_evidence_workspace",
        ),
        sa.ForeignKeyConstraint(
            ["node_id", "workspace_id"],
            ["knowledge_nodes.id", "knowledge_nodes.workspace_id"],
            ondelete="CASCADE",
            name="fk_knowledge_evidence_node_ws",
        ),
        sa.ForeignKeyConstraint(
            ["edge_id", "workspace_id"],
            ["knowledge_edges.id", "knowledge_edges.workspace_id"],
            ondelete="CASCADE",
            name="fk_knowledge_evidence_edge_ws",
        ),
        sa.ForeignKeyConstraint(
            ["video_id", "workspace_id"],
            ["videos.id", "videos.workspace_id"],
            ondelete="CASCADE",
            name="fk_knowledge_evidence_video_ws",
        ),
        sa.ForeignKeyConstraint(
            ["segment_id", "video_id"],
            ["transcript_segments.id", "transcript_segments.video_id"],
            ondelete="CASCADE",
            name="fk_knowledge_evidence_segment_video",
        ),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index(
        "ix_knowledge_evidence_workspace_id",
        "knowledge_evidence",
        ["workspace_id"],
        unique=False,
    )
    op.create_index(
        "ix_knowledge_evidence_ws_video",
        "knowledge_evidence",
        ["workspace_id", "video_id"],
        unique=False,
    )
    op.create_index(
        "ix_knowledge_evidence_ws_node",
        "knowledge_evidence",
        ["workspace_id", "node_id"],
        unique=False,
    )
    op.create_index(
        "ix_knowledge_evidence_ws_edge",
        "knowledge_evidence",
        ["workspace_id", "edge_id"],
        unique=False,
    )
    op.create_index(
        "uq_knowledge_evidence_node_seg_type",
        "knowledge_evidence",
        ["node_id", "segment_id", "evidence_type"],
        unique=True,
        postgresql_where=sa.text("node_id IS NOT NULL"),
    )
    op.create_index(
        "uq_knowledge_evidence_edge_seg_type",
        "knowledge_evidence",
        ["edge_id", "segment_id", "evidence_type"],
        unique=True,
        postgresql_where=sa.text("edge_id IS NOT NULL"),
    )

    op.create_table(
        "knowledge_extraction_checkpoints",
        sa.Column(
            "id",
            postgresql.UUID(as_uuid=True),
            server_default=sa.text("gen_random_uuid()"),
            nullable=False,
        ),
        sa.Column("workspace_id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("video_id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("segment_id", sa.BigInteger(), nullable=False),
        sa.Column("content_hash", sa.String(length=64), nullable=False),
        sa.Column("status", sa.String(length=32), nullable=False),
        sa.Column("error_message", sa.Text(), nullable=True),
        sa.Column(
            "processed_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.ForeignKeyConstraint(
            ["workspace_id"],
            ["workspaces.id"],
            ondelete="CASCADE",
            name="fk_kcheckpoints_workspace",
        ),
        sa.ForeignKeyConstraint(
            ["video_id", "workspace_id"],
            ["videos.id", "videos.workspace_id"],
            ondelete="CASCADE",
            name="fk_kcheckpoints_video_ws",
        ),
        sa.ForeignKeyConstraint(
            ["segment_id", "video_id"],
            ["transcript_segments.id", "transcript_segments.video_id"],
            ondelete="CASCADE",
            name="fk_kcheckpoints_segment_video",
        ),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint("segment_id", name="uq_kcheckpoints_segment_id"),
    )
    op.create_index(
        "ix_kcheckpoints_ws_video_status",
        "knowledge_extraction_checkpoints",
        ["workspace_id", "video_id", "status"],
        unique=False,
    )

    op.create_table(
        "research_reports",
        sa.Column(
            "id",
            postgresql.UUID(as_uuid=True),
            server_default=sa.text("gen_random_uuid()"),
            nullable=False,
        ),
        sa.Column("workspace_id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("report_type", sa.String(length=64), nullable=False),
        sa.Column("title", sa.String(length=512), nullable=False),
        sa.Column("research_question", sa.Text(), nullable=False),
        sa.Column("selected_video_ids_json", sa.Text(), nullable=False),
        sa.Column("report_payload_json", sa.Text(), nullable=False),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.ForeignKeyConstraint(["workspace_id"], ["workspaces.id"], ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index(
        "ix_research_reports_workspace_id",
        "research_reports",
        ["workspace_id"],
        unique=False,
    )
    op.create_index(
        "ix_research_reports_ws_created",
        "research_reports",
        ["workspace_id", "created_at"],
        unique=False,
    )


def downgrade() -> None:
    op.drop_index("ix_research_reports_ws_created", table_name="research_reports")
    op.drop_index("ix_research_reports_workspace_id", table_name="research_reports")
    op.drop_table("research_reports")

    op.drop_index(
        "ix_kcheckpoints_ws_video_status",
        table_name="knowledge_extraction_checkpoints",
    )
    op.drop_table("knowledge_extraction_checkpoints")

    op.drop_index("uq_knowledge_evidence_edge_seg_type", table_name="knowledge_evidence")
    op.drop_index("uq_knowledge_evidence_node_seg_type", table_name="knowledge_evidence")
    op.drop_index("ix_knowledge_evidence_ws_edge", table_name="knowledge_evidence")
    op.drop_index("ix_knowledge_evidence_ws_node", table_name="knowledge_evidence")
    op.drop_index("ix_knowledge_evidence_ws_video", table_name="knowledge_evidence")
    op.drop_index("ix_knowledge_evidence_workspace_id", table_name="knowledge_evidence")
    op.drop_table("knowledge_evidence")

    op.drop_index("ix_knowledge_edges_ws_type", table_name="knowledge_edges")
    op.drop_index("ix_knowledge_edges_ws_target", table_name="knowledge_edges")
    op.drop_index("ix_knowledge_edges_ws_source", table_name="knowledge_edges")
    op.drop_index("ix_knowledge_edges_workspace_id", table_name="knowledge_edges")
    op.drop_table("knowledge_edges")

    op.drop_index("ix_knowledge_nodes_ws_type", table_name="knowledge_nodes")
    op.drop_index("ix_knowledge_nodes_ws_name", table_name="knowledge_nodes")
    op.drop_index("ix_knowledge_nodes_workspace_id", table_name="knowledge_nodes")
    op.drop_table("knowledge_nodes")

    op.drop_constraint(
        "uq_transcript_segments_id_video", "transcript_segments", type_="unique"
    )
    op.drop_constraint("uq_videos_id_workspace", "videos", type_="unique")
