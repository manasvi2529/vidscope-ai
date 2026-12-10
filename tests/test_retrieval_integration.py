"""Integration tests for DB search isolation (Neon pgvector + FTS) and real Gemini retrieval."""

from __future__ import annotations

from datetime import datetime, timezone
import math
import uuid

import pytest

from vidscope.core.config import Settings
from vidscope.db.repository import SegmentEmbeddingUpdate, VideoRepository
from vidscope.db.session import create_db_engine, create_session_factory
from vidscope.ingestion.models import TranscriptSegmentData
from vidscope.retrieval.embedding_pipeline import TranscriptEmbeddingPipeline
from vidscope.retrieval.embeddings import GeminiEmbeddingService
from vidscope.retrieval.hybrid_search import HybridSearchService
from vidscope.retrieval.keyword_search import KeywordSearchService
from vidscope.retrieval.models import SearchMode
from vidscope.retrieval.semantic_search import SemanticSearchService


def _require_db_settings() -> Settings:
    settings = Settings()
    if settings.database_url is None and settings.database_url_unpooled is None:
        pytest.skip("DATABASE_URL not configured in .env or environment")
    return settings


def _basis_vector(primary_idx: int, secondary_idx: int | None = None, weight: float = 0.2) -> list[float]:
    vec = [0.0] * 1536
    vec[primary_idx] = 1.0
    if secondary_idx is not None:
        vec[secondary_idx] = weight
    norm = math.sqrt(sum(v * v for v in vec))
    return [v / norm for v in vec]


@pytest.mark.integration
def test_neon_semantic_keyword_hybrid_workspace_isolation_and_video_filter() -> None:
    """Verify pgvector + simple FTS + RRF + workspace & video isolation in isolated Neon workspaces."""
    settings = _require_db_settings()
    engine = create_db_engine(settings, unpooled=False)
    session_factory = create_session_factory(engine)
    repo = VideoRepository(session_factory)

    ws1 = repo.create_workspace(name="Test Search WS1", slug=f"ws1-{uuid.uuid4().hex[:8]}")
    ws2 = repo.create_workspace(name="Test Search WS2", slug=f"ws2-{uuid.uuid4().hex[:8]}")

    try:
        v1, _ = repo.upsert_video_with_segments(
            workspace_id=ws1.id,
            source_key=f"upload:v1-{ws1.slug}",
            youtube_id="dQw4w9WgXcQ",
            source_type="uploaded_transcript",
            url=None,
            canonical_url="https://www.youtube.com/watch?v=dQw4w9WgXcQ",
            title="WS1 Video One - Transformers",
            channel="AI Lab",
            duration_sec=120,
            thumbnail_url=None,
            metadata_source="test",
            language="en",
            transcript_type="uploaded_txt",
            has_timestamps=True,
            content_hash="h1",
            segments=[
                TranscriptSegmentData(
                    seq_idx=0,
                    start_sec=10.0,
                    duration_sec=5.0,
                    end_sec=15.0,
                    raw_text="Self-attention layers compute token weights.",
                    cleaned_text="Self-attention layers compute token weights.",
                ),
                TranscriptSegmentData(
                    seq_idx=1,
                    start_sec=20.0,
                    duration_sec=5.0,
                    end_sec=25.0,
                    raw_text="Unembedded segment should not crash semantic search.",
                    cleaned_text="Unembedded segment should not crash semantic search.",
                ),
            ],
            overwrite=True,
        )
        v2, _ = repo.upsert_video_with_segments(
            workspace_id=ws1.id,
            source_key=f"upload:v2-{ws1.slug}",
            youtube_id="aircAruvnKk",
            source_type="uploaded_transcript",
            url=None,
            canonical_url="https://www.youtube.com/watch?v=aircAruvnKk",
            title="WS1 Video Two - Cooking",
            channel="Chef",
            duration_sec=60,
            thumbnail_url=None,
            metadata_source="test",
            language="en",
            transcript_type="uploaded_txt",
            has_timestamps=True,
            content_hash="h2",
            segments=[
                TranscriptSegmentData(
                    seq_idx=0,
                    start_sec=5.0,
                    duration_sec=4.0,
                    end_sec=9.0,
                    raw_text="Simmer tomato sauce with basil.",
                    cleaned_text="Simmer tomato sauce with basil.",
                )
            ],
            overwrite=True,
        )
        # Other workspace contains the exact same topic to test strict isolation
        repo.upsert_video_with_segments(
            workspace_id=ws2.id,
            source_key=f"upload:v3-{ws2.slug}",
            youtube_id="5qap5aO4i9A",
            source_type="uploaded_transcript",
            url=None,
            canonical_url="https://www.youtube.com/watch?v=5qap5aO4i9A",
            title="WS2 Secret Video - Attention",
            channel="Other Org",
            duration_sec=90,
            thumbnail_url=None,
            metadata_source="test",
            language="en",
            transcript_type="uploaded_txt",
            has_timestamps=True,
            content_hash="h3",
            segments=[
                TranscriptSegmentData(
                    seq_idx=0,
                    start_sec=1.0,
                    duration_sec=3.0,
                    end_sec=4.0,
                    raw_text="Self-attention weights in another workspace.",
                    cleaned_text="Self-attention weights in another workspace.",
                )
            ],
            overwrite=True,
        )

        ws1_segs = repo.fetch_segments_needing_embeddings(workspace_id=ws1.id)
        ws2_segs = repo.fetch_segments_needing_embeddings(workspace_id=ws2.id)

        # Embed WS1 v1 seg0 (axis 0), WS1 v2 seg0 (axis 1), leave WS1 v1 seg1 unembedded!
        v1_seg0 = next(s for s in ws1_segs if s.video_id == str(v1.id) and s.seq_idx == 0)
        v2_seg0 = next(s for s in ws1_segs if s.video_id == str(v2.id))
        ws2_seg0 = ws2_segs[0]

        now = datetime.now(timezone.utc)
        repo.save_segment_embeddings(
            [
                SegmentEmbeddingUpdate(
                    segment_id=v1_seg0.id,
                    embedding=_basis_vector(0),
                    model="test-deterministic",
                    dimension=1536,
                    embedded_at=now,
                ),
                SegmentEmbeddingUpdate(
                    segment_id=v2_seg0.id,
                    embedding=_basis_vector(1),
                    model="test-deterministic",
                    dimension=1536,
                    embedded_at=now,
                ),
                SegmentEmbeddingUpdate(
                    segment_id=ws2_seg0.id,
                    embedding=_basis_vector(0),
                    model="test-deterministic",
                    dimension=1536,
                    embedded_at=now,
                ),
            ]
        )

        class _StubQueryEmbedder:
            def embed_query(self, query_text: str) -> list[float]:
                return _basis_vector(0)

        sem_svc = SemanticSearchService(session_factory, _StubQueryEmbedder(), settings)
        kw_svc = KeywordSearchService(session_factory, settings)
        hybrid_svc = HybridSearchService(sem_svc, kw_svc, settings)

        # 1. Semantic search: strictly workspace 1, preserves timestamps
        sem_hits = sem_svc.search("attention weights", workspace_id=ws1.id, limit=5)
        assert all(h.workspace_id == ws1.id for h in sem_hits)
        assert sem_hits[0].segment_id == v1_seg0.id
        assert sem_hits[0].start_sec == 10.0
        assert sem_hits[0].end_sec == 15.0

        # 2. Video filter restricts results strictly to chosen video
        sem_v2_only = sem_svc.search(
            "attention weights", workspace_id=ws1.id, video_id=str(v2.id), limit=5
        )
        assert [h.video_id for h in sem_v2_only] == [str(v2.id)]

        # 3. Keyword search with 'simple' dictionary & workspace isolation
        kw_hits = kw_svc.search("Self-attention weights", workspace_id=ws1.id, limit=5)
        assert len(kw_hits) == 1
        assert kw_hits[0].segment_id == v1_seg0.id
        assert kw_hits[0].workspace_id == ws1.id

        # Punctuation-only & empty queries return [] cleanly without SQL error
        assert kw_svc.search("???", workspace_id=ws1.id) == []
        assert kw_svc.search("   ", workspace_id=ws1.id) == []
        assert sem_svc.search("   ", workspace_id=ws1.id) == []

        # 4. Hybrid search merges both and isolates workspace 1
        hybrid_hits = hybrid_svc.search(
            "Self-attention weights", workspace_id=ws1.id, mode=SearchMode.HYBRID, limit=5
        )
        assert hybrid_hits[0].segment_id == v1_seg0.id
        assert hybrid_hits[0].match_source == "hybrid"
        assert all(h.workspace_id == ws1.id for h in hybrid_hits)
    finally:
        repo.delete_workspace(ws1.id)
        repo.delete_workspace(ws2.id)
        engine.dispose()


@pytest.mark.integration
def test_real_gemini_embedding_and_hybrid_search_on_stored_video() -> None:
    """Real end-to-end test using live Gemini API + Neon pgvector + FTS on stored 3Blue1Brown video."""
    settings = _require_db_settings()
    if settings.google_api_key is None or not settings.google_api_key.get_secret_value().strip():
        pytest.fail("GOOGLE_API_KEY is missing; cannot execute real Gemini API integration test.")

    engine = create_db_engine(settings, unpooled=False)
    session_factory = create_session_factory(engine)
    repo = VideoRepository(session_factory)
    try:
        default_ws = repo.get_or_create_default_workspace()
        videos = repo.list_videos(workspace_id=default_ws.id, limit=10)
        target = next((v for v in videos if v.youtube_id == "aircAruvnKk"), None)
        assert target is not None, "Expected Day 1 video aircAruvnKk in Default Workspace"

        embed_svc = GeminiEmbeddingService(settings=settings)
        embed_pipeline = TranscriptEmbeddingPipeline(
            repository=repo, embedding_service=embed_svc, settings=settings
        )
        backfill = embed_pipeline.run(workspace_id=default_ws.id, video_id=target.id)
        assert backfill.failed_count == 0

        stats = repo.get_embedding_stats(workspace_id=default_ws.id, video_id=target.id)
        assert stats.total_segments >= 200
        assert stats.completed_segments == stats.total_segments
        assert stats.pending_segments == 0

        # Confirm second backfill call makes zero duplicate API work
        noop = embed_pipeline.run(workspace_id=default_ws.id, video_id=target.id)
        assert noop.total_candidates == 0

        sem_svc = SemanticSearchService(session_factory, embed_svc, settings)
        kw_svc = KeywordSearchService(session_factory, settings)
        hybrid_svc = HybridSearchService(sem_svc, kw_svc, settings)

        query = "weights and biases in a neural network"
        sem_hits = hybrid_svc.search(
            query, workspace_id=default_ws.id, mode=SearchMode.SEMANTIC, limit=5
        )
        kw_hits = hybrid_svc.search(
            "weights biases", workspace_id=default_ws.id, mode=SearchMode.KEYWORD, limit=5
        )
        hyb_hits = hybrid_svc.search(
            query, workspace_id=default_ws.id, mode=SearchMode.HYBRID, limit=5
        )

        assert len(sem_hits) == 5
        assert len(kw_hits) >= 1
        assert len(hyb_hits) == 5
        assert all(h.workspace_id == default_ws.id for h in hyb_hits)
        assert all(h.start_sec is not None for h in hyb_hits)
    finally:
        engine.dispose()
