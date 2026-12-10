"""SQLAlchemy ORM models for workspaces, videos, transcript segments, and ingestion jobs."""

from __future__ import annotations

import uuid
from datetime import datetime

from pgvector.sqlalchemy import Vector
from sqlalchemy import (
    BigInteger,
    Boolean,
    CheckConstraint,
    Computed,
    DateTime,
    Double,
    ForeignKey,
    ForeignKeyConstraint,
    Index,
    Integer,
    String,
    Text,
    UniqueConstraint,
    func,
    text,
)
from sqlalchemy.dialects.postgresql import TSVECTOR, UUID
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship


class Base(DeclarativeBase):
    """Base ORM declarative class."""


class Workspace(Base):
    """Logical workspace grouping multi-video collections and ingestion history."""

    __tablename__ = "workspaces"

    id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        primary_key=True,
        default=uuid.uuid4,
        server_default=text("gen_random_uuid()"),
    )
    name: Mapped[str] = mapped_column(String(256), nullable=False)
    slug: Mapped[str] = mapped_column(
        String(128), unique=True, nullable=False, index=True
    )
    description: Mapped[str | None] = mapped_column(Text, nullable=True)
    is_default: Mapped[bool] = mapped_column(
        Boolean, nullable=False, default=False, server_default=text("false")
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        server_default=func.now(),
        onupdate=func.now(),
        nullable=False,
    )

    videos: Mapped[list[Video]] = relationship(
        back_populates="workspace",
        cascade="all, delete-orphan",
    )
    ingestion_jobs: Mapped[list[IngestionJob]] = relationship(back_populates="workspace")


class Video(Base):
    """Ingested video metadata and transcript provenance."""

    __tablename__ = "videos"
    __table_args__ = (
        UniqueConstraint(
            "workspace_id", "source_key", name="uq_videos_workspace_source_key"
        ),
        UniqueConstraint("id", "workspace_id", name="uq_videos_id_workspace"),
        Index("ix_videos_status", "status"),
        Index("ix_videos_created_at", "created_at"),
    )

    id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), primary_key=True, default=uuid.uuid4
    )
    workspace_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("workspaces.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    source_key: Mapped[str] = mapped_column(
        String(128), nullable=False, index=True
    )
    youtube_id: Mapped[str | None] = mapped_column(
        String(16), nullable=True, index=True
    )
    source_type: Mapped[str] = mapped_column(String(32), nullable=False)
    url: Mapped[str | None] = mapped_column(Text, nullable=True)
    canonical_url: Mapped[str | None] = mapped_column(Text, nullable=True)
    title: Mapped[str] = mapped_column(String(512), nullable=False)
    channel: Mapped[str | None] = mapped_column(String(256), nullable=True)
    duration_sec: Mapped[int | None] = mapped_column(Integer, nullable=True)
    thumbnail_url: Mapped[str | None] = mapped_column(Text, nullable=True)
    metadata_source: Mapped[str | None] = mapped_column(String(64), nullable=True)
    language: Mapped[str | None] = mapped_column(String(32), nullable=True)
    transcript_type: Mapped[str] = mapped_column(String(32), nullable=False)
    has_timestamps: Mapped[bool] = mapped_column(Boolean, nullable=False, default=True)
    content_hash: Mapped[str] = mapped_column(String(64), nullable=False)
    status: Mapped[str] = mapped_column(String(32), nullable=False, default="completed")
    error_message: Mapped[str | None] = mapped_column(Text, nullable=True)
    segment_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        server_default=func.now(),
        onupdate=func.now(),
        nullable=False,
    )

    workspace: Mapped[Workspace] = relationship(back_populates="videos")
    segments: Mapped[list[TranscriptSegment]] = relationship(
        back_populates="video",
        cascade="all, delete-orphan",
        order_by="TranscriptSegment.seq_idx",
    )
    ingestion_jobs: Mapped[list[IngestionJob]] = relationship(back_populates="video")


class TranscriptSegment(Base):
    """Lossless, timestamp-preserved transcript segment with vector and FTS columns."""

    __tablename__ = "transcript_segments"
    __table_args__ = (
        UniqueConstraint("video_id", "seq_idx", name="uq_transcript_segments_video_seq"),
        UniqueConstraint("id", "video_id", name="uq_transcript_segments_id_video"),
        Index("ix_transcript_segments_video_start", "video_id", "start_sec"),
        Index(
            "ix_transcript_segments_embedding_status",
            "video_id",
            "embedding_status",
        ),
    )

    id: Mapped[int] = mapped_column(BigInteger, primary_key=True, autoincrement=True)
    video_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("videos.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    seq_idx: Mapped[int] = mapped_column(Integer, nullable=False)
    start_sec: Mapped[float | None] = mapped_column(Double, nullable=True)
    duration_sec: Mapped[float | None] = mapped_column(Double, nullable=True)
    end_sec: Mapped[float | None] = mapped_column(Double, nullable=True)
    raw_text: Mapped[str] = mapped_column(Text, nullable=False)
    cleaned_text: Mapped[str] = mapped_column(Text, nullable=False)
    embedding: Mapped[list[float] | None] = mapped_column(Vector(1536), nullable=True)
    embedding_model: Mapped[str | None] = mapped_column(String(128), nullable=True)
    embedding_dim: Mapped[int | None] = mapped_column(Integer, nullable=True)
    embedded_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True), nullable=True
    )
    embedding_status: Mapped[str] = mapped_column(
        String(32), nullable=False, default="pending", server_default=text("'pending'")
    )
    embedding_error: Mapped[str | None] = mapped_column(Text, nullable=True)
    search_tsv: Mapped[str | None] = mapped_column(
        TSVECTOR,
        Computed(
            "to_tsvector('simple', coalesce(cleaned_text, ''))",
            persisted=True,
        ),
        nullable=True,
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )

    video: Mapped[Video] = relationship(back_populates="segments")


class IngestionJob(Base):
    """Audit and progress tracking record for every ingestion attempt."""

    __tablename__ = "ingestion_jobs"
    __table_args__ = (
        Index("ix_ingestion_jobs_status", "status"),
        Index("ix_ingestion_jobs_created_at", "created_at"),
    )

    id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        primary_key=True,
        default=uuid.uuid4,
        server_default=text("gen_random_uuid()"),
    )
    workspace_id: Mapped[uuid.UUID | None] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("workspaces.id", ondelete="SET NULL"),
        nullable=True,
        index=True,
    )
    video_id: Mapped[uuid.UUID | None] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("videos.id", ondelete="SET NULL"),
        nullable=True,
        index=True,
    )
    source_type: Mapped[str] = mapped_column(String(32), nullable=False)
    source_input: Mapped[str] = mapped_column(Text, nullable=False)
    youtube_id: Mapped[str | None] = mapped_column(
        String(16), nullable=True, index=True
    )
    status: Mapped[str] = mapped_column(String(32), nullable=False, default="pending")
    stage_message: Mapped[str | None] = mapped_column(Text, nullable=True)
    progress_percent: Mapped[int] = mapped_column(
        Integer, nullable=False, default=0, server_default=text("0")
    )
    error_code: Mapped[str | None] = mapped_column(String(64), nullable=True)
    error_message: Mapped[str | None] = mapped_column(Text, nullable=True)
    started_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )
    completed_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True), nullable=True
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        server_default=func.now(),
        onupdate=func.now(),
        nullable=False,
    )

    workspace: Mapped[Workspace | None] = relationship(back_populates="ingestion_jobs")
    video: Mapped[Video | None] = relationship(back_populates="ingestion_jobs")


class KnowledgeNode(Base):
    """Canonical entity, concept, claim, process, method, or definition scoped to a workspace."""

    __tablename__ = "knowledge_nodes"
    __table_args__ = (
        UniqueConstraint(
            "workspace_id",
            "canonical_key",
            "node_type",
            name="uq_knowledge_nodes_ws_key_type",
        ),
        UniqueConstraint("id", "workspace_id", name="uq_knowledge_nodes_id_ws"),
        Index("ix_knowledge_nodes_ws_name", "workspace_id", "canonical_name"),
        Index("ix_knowledge_nodes_ws_type", "workspace_id", "node_type"),
    )

    id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        primary_key=True,
        default=uuid.uuid4,
        server_default=text("gen_random_uuid()"),
    )
    workspace_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("workspaces.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    canonical_key: Mapped[str] = mapped_column(String(256), nullable=False)
    canonical_name: Mapped[str] = mapped_column(String(256), nullable=False)
    node_type: Mapped[str] = mapped_column(String(64), nullable=False)
    description: Mapped[str | None] = mapped_column(Text, nullable=True)
    surface_forms_json: Mapped[str] = mapped_column(
        Text, nullable=False, default="[]", server_default=text("'[]'")
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        server_default=func.now(),
        onupdate=func.now(),
        nullable=False,
    )


class KnowledgeEdge(Base):
    """Directed typed relationship connecting two knowledge nodes within the same workspace."""

    __tablename__ = "knowledge_edges"
    __table_args__ = (
        ForeignKeyConstraint(
            ["workspace_id"],
            ["workspaces.id"],
            ondelete="CASCADE",
            name="fk_knowledge_edges_workspace",
        ),
        ForeignKeyConstraint(
            ["source_node_id", "workspace_id"],
            ["knowledge_nodes.id", "knowledge_nodes.workspace_id"],
            ondelete="CASCADE",
            name="fk_knowledge_edges_source_ws",
        ),
        ForeignKeyConstraint(
            ["target_node_id", "workspace_id"],
            ["knowledge_nodes.id", "knowledge_nodes.workspace_id"],
            ondelete="CASCADE",
            name="fk_knowledge_edges_target_ws",
        ),
        CheckConstraint(
            "source_node_id <> target_node_id",
            name="ck_knowledge_edges_no_self_loop",
        ),
        UniqueConstraint(
            "workspace_id",
            "source_node_id",
            "target_node_id",
            "relationship_type",
            "extraction_method",
            name="uq_knowledge_edges_ws_src_tgt_rel_method",
        ),
        UniqueConstraint("id", "workspace_id", name="uq_knowledge_edges_id_ws"),
        Index("ix_knowledge_edges_ws_source", "workspace_id", "source_node_id"),
        Index("ix_knowledge_edges_ws_target", "workspace_id", "target_node_id"),
        Index("ix_knowledge_edges_ws_type", "workspace_id", "relationship_type"),
    )

    id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        primary_key=True,
        default=uuid.uuid4,
        server_default=text("gen_random_uuid()"),
    )
    workspace_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), nullable=False, index=True
    )
    source_node_id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), nullable=False)
    target_node_id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), nullable=False)
    relationship_type: Mapped[str] = mapped_column(String(128), nullable=False)
    relationship_description: Mapped[str] = mapped_column(Text, nullable=False)
    confidence_label: Mapped[str] = mapped_column(String(32), nullable=False)
    extraction_method: Mapped[str] = mapped_column(String(64), nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        server_default=func.now(),
        onupdate=func.now(),
        nullable=False,
    )


class KnowledgeEvidence(Base):
    """Strict provenance link binding a node or edge to a workspace transcript segment."""

    __tablename__ = "knowledge_evidence"
    __table_args__ = (
        ForeignKeyConstraint(
            ["workspace_id"],
            ["workspaces.id"],
            ondelete="CASCADE",
            name="fk_knowledge_evidence_workspace",
        ),
        ForeignKeyConstraint(
            ["node_id", "workspace_id"],
            ["knowledge_nodes.id", "knowledge_nodes.workspace_id"],
            ondelete="CASCADE",
            name="fk_knowledge_evidence_node_ws",
        ),
        ForeignKeyConstraint(
            ["edge_id", "workspace_id"],
            ["knowledge_edges.id", "knowledge_edges.workspace_id"],
            ondelete="CASCADE",
            name="fk_knowledge_evidence_edge_ws",
        ),
        ForeignKeyConstraint(
            ["video_id", "workspace_id"],
            ["videos.id", "videos.workspace_id"],
            ondelete="CASCADE",
            name="fk_knowledge_evidence_video_ws",
        ),
        ForeignKeyConstraint(
            ["segment_id", "video_id"],
            ["transcript_segments.id", "transcript_segments.video_id"],
            ondelete="CASCADE",
            name="fk_knowledge_evidence_segment_video",
        ),
        CheckConstraint(
            "(node_id IS NOT NULL AND edge_id IS NULL) OR (node_id IS NULL AND edge_id IS NOT NULL)",
            name="ck_knowledge_evidence_target",
        ),
        Index(
            "uq_knowledge_evidence_node_seg_type",
            "node_id",
            "segment_id",
            "evidence_type",
            unique=True,
            postgresql_where=text("node_id IS NOT NULL"),
        ),
        Index(
            "uq_knowledge_evidence_edge_seg_type",
            "edge_id",
            "segment_id",
            "evidence_type",
            unique=True,
            postgresql_where=text("edge_id IS NOT NULL"),
        ),
        Index("ix_knowledge_evidence_ws_video", "workspace_id", "video_id"),
        Index("ix_knowledge_evidence_ws_node", "workspace_id", "node_id"),
        Index("ix_knowledge_evidence_ws_edge", "workspace_id", "edge_id"),
    )

    id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        primary_key=True,
        default=uuid.uuid4,
        server_default=text("gen_random_uuid()"),
    )
    workspace_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), nullable=False, index=True
    )
    node_id: Mapped[uuid.UUID | None] = mapped_column(UUID(as_uuid=True), nullable=True)
    edge_id: Mapped[uuid.UUID | None] = mapped_column(UUID(as_uuid=True), nullable=True)
    video_id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), nullable=False)
    segment_id: Mapped[int] = mapped_column(BigInteger, nullable=False)
    evidence_text: Mapped[str | None] = mapped_column(Text, nullable=True)
    evidence_type: Mapped[str] = mapped_column(String(32), nullable=False)
    start_sec: Mapped[float | None] = mapped_column(Double, nullable=True)
    end_sec: Mapped[float | None] = mapped_column(Double, nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )


class KnowledgeExtractionCheckpoint(Base):
    """Per-segment hash checkpoint making knowledge graph extraction incremental and resumable."""

    __tablename__ = "knowledge_extraction_checkpoints"
    __table_args__ = (
        ForeignKeyConstraint(
            ["workspace_id"],
            ["workspaces.id"],
            ondelete="CASCADE",
            name="fk_kcheckpoints_workspace",
        ),
        ForeignKeyConstraint(
            ["video_id", "workspace_id"],
            ["videos.id", "videos.workspace_id"],
            ondelete="CASCADE",
            name="fk_kcheckpoints_video_ws",
        ),
        ForeignKeyConstraint(
            ["segment_id", "video_id"],
            ["transcript_segments.id", "transcript_segments.video_id"],
            ondelete="CASCADE",
            name="fk_kcheckpoints_segment_video",
        ),
        UniqueConstraint("segment_id", name="uq_kcheckpoints_segment_id"),
        Index("ix_kcheckpoints_ws_video_status", "workspace_id", "video_id", "status"),
    )

    id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        primary_key=True,
        default=uuid.uuid4,
        server_default=text("gen_random_uuid()"),
    )
    workspace_id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), nullable=False)
    video_id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), nullable=False)
    segment_id: Mapped[int] = mapped_column(BigInteger, nullable=False)
    content_hash: Mapped[str] = mapped_column(String(64), nullable=False)
    status: Mapped[str] = mapped_column(String(32), nullable=False)
    error_message: Mapped[str | None] = mapped_column(Text, nullable=True)
    processed_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )


class ResearchReportRecord(Base):
    """Persisted citation-validated research reports for offline inspection and export."""

    __tablename__ = "research_reports"
    __table_args__ = (
        Index("ix_research_reports_ws_created", "workspace_id", "created_at"),
    )

    id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        primary_key=True,
        default=uuid.uuid4,
        server_default=text("gen_random_uuid()"),
    )
    workspace_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("workspaces.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    report_type: Mapped[str] = mapped_column(String(64), nullable=False)
    title: Mapped[str] = mapped_column(String(512), nullable=False)
    research_question: Mapped[str] = mapped_column(Text, nullable=False)
    selected_video_ids_json: Mapped[str] = mapped_column(Text, nullable=False)
    report_payload_json: Mapped[str] = mapped_column(Text, nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )
