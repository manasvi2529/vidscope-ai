"""Database integration tests verifying migration 0003 schema, indexes, and embedding persistence."""

from __future__ import annotations

from datetime import datetime, timezone
import uuid

import pytest
from sqlalchemy import text

from vidscope.core.config import Settings
from vidscope.db.repository import SegmentEmbeddingUpdate, VideoRepository
from vidscope.db.session import create_db_engine, create_session_factory
from vidscope.ingestion.models import TranscriptSegmentData


def _require_db_settings() -> Settings:
    settings = Settings()
    if settings.database_url is None and settings.database_url_unpooled is None:
        pytest.skip("DATABASE_URL not configured in .env or environment")
    return settings


@pytest.mark.integration
def test_migration_0003_columns_and_indexes_exist() -> None:
    settings = _require_db_settings()
    engine = create_db_engine(settings, unpooled=False)
    try:
        with engine.connect() as conn:
            rev = conn.execute(text("SELECT version_num FROM alembic_version")).scalar_one()
            assert rev in ("0003_embeddings_and_hybrid", "0004_knowledge_graph_reports")

            cols = {
                row[0]
                for row in conn.execute(
                    text(
                        """
                        SELECT column_name
                        FROM information_schema.columns
                        WHERE table_schema = 'public' AND table_name = 'transcript_segments'
                        """
                    )
                ).all()
            }
            for required in (
                "embedding",
                "embedding_model",
                "embedding_dim",
                "embedded_at",
                "embedding_status",
                "embedding_error",
                "search_tsv",
            ):
                assert required in cols

            indexes = {
                row[0]
                for row in conn.execute(
                    text(
                        """
                        SELECT indexname
                        FROM pg_indexes
                        WHERE schemaname = 'public'
                          AND tablename IN ('videos', 'transcript_segments')
                        """
                    )
                ).all()
            }
            for idx in (
                "ix_transcript_segments_embedding_hnsw",
                "ix_transcript_segments_search_tsv_gin",
                "ix_transcript_segments_embedding_status",
                "ix_videos_workspace_id_id",
            ):
                assert idx in indexes
    finally:
        engine.dispose()


@pytest.mark.integration
def test_embedding_persistence_retrieval_and_failed_tracking_in_neon() -> None:
    settings = _require_db_settings()
    engine = create_db_engine(settings, unpooled=False)
    repo = VideoRepository(create_session_factory(engine))

    slug = f"test-ws-{uuid.uuid4().hex[:8]}"
    ws = repo.create_workspace(name="Temp Retrieval Test WS", slug=slug)
    try:
        segments = [
            TranscriptSegmentData(
                seq_idx=0,
                start_sec=0.0,
                duration_sec=4.0,
                end_sec=4.0,
                raw_text="Gradient descent minimizes loss.",
                cleaned_text="Gradient descent minimizes loss.",
            ),
            TranscriptSegmentData(
                seq_idx=1,
                start_sec=4.0,
                duration_sec=5.0,
                end_sec=9.0,
                raw_text="Backpropagation computes parameter gradients.",
                cleaned_text="Backpropagation computes parameter gradients.",
            ),
        ]
        video, _ = repo.upsert_video_with_segments(
            workspace_id=ws.id,
            source_key=f"upload:test-{slug}",
            youtube_id=None,
            source_type="uploaded_transcript",
            url=None,
            canonical_url=None,
            title="Temp Embedding DB Test",
            channel="Test",
            duration_sec=9,
            thumbnail_url=None,
            metadata_source="test",
            language="en",
            transcript_type="uploaded_txt",
            has_timestamps=True,
            content_hash="abc123",
            segments=segments,
            overwrite=True,
        )

        pending = repo.fetch_segments_needing_embeddings(workspace_id=ws.id)
        assert len(pending) == 2

        vec = [1.0] + [0.0] * 1535
        repo.save_segment_embeddings(
            [
                SegmentEmbeddingUpdate(
                    segment_id=pending[0].id,
                    embedding=vec,
                    model="gemini-embedding-001",
                    dimension=1536,
                    embedded_at=datetime.now(timezone.utc),
                )
            ]
        )
        repo.mark_segment_embeddings_failed(
            [pending[1].id],
            error_message="Simulated API timeout",
            model="gemini-embedding-001",
        )

        stats = repo.get_embedding_stats(workspace_id=ws.id, video_id=str(video.id))
        assert stats.total_segments == 2
        assert stats.completed_segments == 1
        assert stats.failed_segments == 1
        assert stats.pending_segments == 0

        still_pending_or_failed = repo.fetch_segments_needing_embeddings(
            workspace_id=ws.id, include_failed=True
        )
        assert [s.id for s in still_pending_or_failed] == [pending[1].id]

        skip_failed = repo.fetch_segments_needing_embeddings(
            workspace_id=ws.id, include_failed=False
        )
        assert skip_failed == []

        # Original cleaned_text must stay untouched
        persisted = repo.get_segments(str(video.id))
        assert persisted[0].cleaned_text == "Gradient descent minimizes loss."
    finally:
        repo.delete_workspace(ws.id)
        engine.dispose()
