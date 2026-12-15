"""Day 6 tests for query relaxation, LRU query cache, multi-video batching, timing, and reliability."""

from __future__ import annotations

import math
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from google.genai import errors as genai_errors
from sqlalchemy.exc import OperationalError

from vidscope.answering.evidence_retriever import (
    MultiVideoEvidenceRetriever,
    RetrievalTimingBreakdown,
)
from vidscope.core.config import Settings
from vidscope.core.exceptions import (
    CitationValidationError,
    EmbeddingQuotaExhaustedError,
    SearchError,
    StorageError,
)
from vidscope.db.repository import VideoSummary
from vidscope.retrieval.embeddings import GeminiEmbeddingService
from vidscope.retrieval.hybrid_search import HybridSearchService
from vidscope.retrieval.keyword_search import KeywordSearchService
from vidscope.retrieval.models import SearchMode, SearchResult
from vidscope.retrieval.query_builder import (
    build_keyword_query_plan,
    score_and_rank_candidates,
)
from vidscope.retrieval.semantic_search import SemanticSearchService


def _settings() -> Settings:
    return Settings(
        _env_file=None,
        GOOGLE_API_KEY="AIzaDummyKeyDay6Secret123456789012345",
        EMBEDDING_DIMENSION=1536,
    )


def _video(vid: str, *, ws: str = "ws-1", title: str = "Video") -> VideoSummary:
    return VideoSummary(
        id=vid,
        workspace_id=ws,
        source_key=f"youtube:{vid}",
        youtube_id="aircAruvnKk",
        source_type="youtube",
        canonical_url="https://www.youtube.com/watch?v=aircAruvnKk",
        title=title,
        channel="3Blue1Brown",
        duration_sec=600,
        language="en",
        transcript_type="youtube",
        has_timestamps=True,
        status="completed",
        segment_count=100,
        created_at_iso="2026-12-10T00:00:00Z",
    )


def _hit(
    seg_id: int,
    *,
    video_id: str = "vid-1",
    workspace_id: str = "ws-1",
    score: float = 0.85,
    match_source: str = "hybrid",
) -> SearchResult:
    return SearchResult(
        segment_id=seg_id,
        video_id=video_id,
        workspace_id=workspace_id,
        youtube_id="aircAruvnKk",
        video_title=f"Title {video_id}",
        channel="3Blue1Brown",
        cleaned_text=f"Segment {seg_id} transcript text.",
        start_sec=float(seg_id),
        end_sec=float(seg_id + 4),
        score=score,
        semantic_score=score if match_source != "keyword" else None,
        keyword_score=score if match_source == "keyword" else None,
        match_source=match_source,
    )


# ---------------------------------------------------------------------------
# Phase 6.2: Parameterized Query Builder & Quorum Ranking Tests
# ---------------------------------------------------------------------------


def test_query_builder_natural_language_stopwords_inflections_and_sql_injection_safety() -> None:
    plan = build_keyword_query_plan(
        "How many input neurons correspond to a 28x28 pixel image, and what numeric range represents grayscale pixel values?"
    )
    assert plan.use_explicit_websearch is False
    stems = [c.stem for c in plan.concepts]
    assert "how" not in stems
    assert "many" not in stems
    assert "neuron" in stems
    assert "28x28" in stems
    assert "grayscale" in stems
    neuron_concept = next(c for c in plan.concepts if c.stem == "neuron")
    assert "neuron" in neuron_concept.variants and "neurons" in neuron_concept.variants
    dim_concept = next(c for c in plan.concepts if c.stem == "28x28")
    assert "28" in dim_concept.variants
    assert plan.min_concept_quorum >= 2

    # Short technical query & explicit WebSearch operator detection
    short_plan = build_keyword_query_plan("ReLU")
    assert [c.stem for c in short_plan.concepts] == ["relu"]
    assert short_plan.min_concept_quorum == 1

    explicit_plan = build_keyword_query_plan('"gradient descent" OR sigmoid -dropout')
    assert explicit_plan.use_explicit_websearch is True

    # SQL injection attempt yields strictly sanitized alphanumeric tsquery tokens
    inj_plan = build_keyword_query_plan("neurons'); DROP TABLE transcript_segments; --")
    assert ";" not in inj_plan.or_tsquery
    assert "'" not in inj_plan.or_tsquery
    assert all(part.replace("_", "").isalnum() for part in inj_plan.or_tsquery.split(" | "))

    # Very long question is safely bounded to <= 14 concepts without hanging
    long_q = " ".join([f"concept{i}" for i in range(250)])
    long_plan = build_keyword_query_plan(long_q)
    assert len(long_plan.concepts) == 14


def test_quorum_scoring_filters_single_generic_word_on_absent_topics_and_uses_neighbors() -> None:
    absent_plan = build_keyword_query_plan(
        "What Adam optimizer beta hyperparameters, learning-rate warmup steps, or PyTorch code snippet does the speaker recommend?"
    )
    # Candidate shares only ONE weak word ("learning") out of 11 concepts -> must NOT pass quorum
    noise_candidates = [
        (1720, "vid-1", 0, "Welcome to this episode on deep learning.", 0.1),
        (1721, "vid-1", 1, "Take one step back and look at the network.", 0.1),
    ]
    ranked_absent = score_and_rank_candidates(absent_plan, noise_candidates, limit=10)
    assert ranked_absent == []

    # Real matching segments with multi-concept overlap & split-caption neighbor support pass cleanly
    vg01_plan = build_keyword_query_plan(
        "How many input neurons correspond to a 28x28 pixel image, and what numeric range represents grayscale pixel values?"
    )
    candidates = [
        (1772, "vid-1", 50, "Every 28x28 pixel image feeds into the network.", 0.35),
        (1773, "vid-1", 51, "That makes 784 neurons in the first layer.", 0.15),
        (1774, "vid-1", 52, "Each grayscale pixel value lies between 0 and 1.", 0.42),
        (1900, "vid-1", 120, "Only mentions the word value once.", 0.05),
    ]
    neighbors = {
        ("vid-1", 50): "Every 28x28 pixel image feeds into the network.",
        ("vid-1", 51): "That makes 784 neurons in the first layer.",
        ("vid-1", 52): "Each grayscale pixel value lies between 0 and 1.",
    }
    ranked_pos = score_and_rank_candidates(vg01_plan, candidates, neighbor_texts=neighbors, limit=10)
    top_ids = [r.segment_id for r in ranked_pos]
    assert 1774 in top_ids
    assert 1772 in top_ids
    assert 1900 not in top_ids  # single weak generic hit pruned by quorum


# ---------------------------------------------------------------------------
# Phase 6.3 & 6.4: Query Embedding Cache & Batched Multi-Video Retrieval Tests
# ---------------------------------------------------------------------------


def test_embedding_service_query_cache_hits_eviction_and_defensive_copy() -> None:
    calls = 0

    def _handler(*, model, contents, config):
        nonlocal calls
        calls += 1
        vec = [0.0] * 1536
        vec[calls] = 1.0
        return SimpleNamespace(embeddings=[SimpleNamespace(values=vec)])

    client = SimpleNamespace(models=SimpleNamespace(embed_content=_handler))
    svc = GeminiEmbeddingService(settings=_settings(), client=client, query_cache_maxsize=2)

    v1_a = svc.embed_query("  gradient descent  ")
    v1_b = svc.embed_query("gradient descent")
    assert calls == 1
    assert v1_a == v1_b
    # Mutating returned list must not corrupt cached tuple
    v1_a[0] = 999.0
    assert svc.embed_query("gradient descent")[0] != 999.0

    # Cache hit bypass; use_cache=False hits client again; LRU evicts oldest when maxsize=2
    svc.embed_query("query two")
    svc.embed_query("query three")
    assert calls == 3
    stats = svc.query_cache_stats()
    assert stats["size"] == 2
    assert stats["hits"] == 2
    assert stats["misses"] == 3

    svc.embed_query("query three", use_cache=False)
    assert calls == 4
    svc.clear_query_cache()
    assert svc.query_cache_stats()["size"] == 0


def test_multi_video_batched_retrieval_and_timing_breakdown() -> None:
    class _BatchedHybridStub:
        def __init__(self) -> None:
            self.single_calls = 0
            self.multi_calls: list[dict] = []

        def search(self, query, *, workspace_id, mode=SearchMode.HYBRID, video_id=None, limit=None):
            self.single_calls += 1
            return []

        def search_multi_video(self, query, *, workspace_id, mode=SearchMode.HYBRID, video_ids=None, per_video_limit=None, limit=None):
            self.multi_calls.append(
                {
                    "workspace_id": workspace_id,
                    "mode": mode,
                    "video_ids": list(video_ids or []),
                    "per_video_limit": per_video_limit,
                    "limit": limit,
                }
            )
            return [
                _hit(10, video_id="vid-1", workspace_id=workspace_id, score=0.9),
                _hit(20, video_id="vid-2", workspace_id=workspace_id, score=0.8),
            ]

    repo = SimpleNamespace(
        list_videos=lambda *, workspace_id, limit=200: [
            _video("vid-1", ws=workspace_id, title="Ch 1"),
            _video("vid-2", ws=workspace_id, title="Ch 2"),
        ]
    )
    hybrid = _BatchedHybridStub()
    retriever = MultiVideoEvidenceRetriever(search_service=hybrid, repository=repo, settings=_settings())  # type: ignore[arg-type]

    bundle = retriever.retrieve(
        "Compare layers and gradient descent",
        workspace_id="ws-1",
        selected_video_ids=["vid-1", "vid-2"],
        max_segments=6,
        mode=SearchMode.HYBRID,
    )
    assert hybrid.single_calls == 0
    assert len(hybrid.multi_calls) == 1
    assert bundle.contributing_video_ids == ["vid-1", "vid-2"]
    assert isinstance(bundle.timing_breakdown, RetrievalTimingBreakdown)
    assert bundle.timing_breakdown.batched_multi_video is True
    assert bundle.timing_breakdown.total_ms >= 0.0

    # Workspace-wide query (selected_video_ids=None) also uses batched multi-video diversity
    ws_bundle = retriever.retrieve("neural network", workspace_id="ws-1", mode=SearchMode.KEYWORD)
    assert len(hybrid.multi_calls) == 2
    assert len(ws_bundle.evidence_items) == 2


# ---------------------------------------------------------------------------
# Phase 6.5: Reliability, Timeouts, Quota Exhaustion & Isolation Edge Cases
# ---------------------------------------------------------------------------


def test_reliability_empty_workspace_invalid_ids_db_timeout_and_quota_exhaustion() -> None:
    empty_repo = SimpleNamespace(list_videos=lambda *, workspace_id, limit=200: [])
    retriever = MultiVideoEvidenceRetriever(
        search_service=SimpleNamespace(search=lambda *a, **kw: []),  # type: ignore[arg-type]
        repository=empty_repo,  # type: ignore[arg-type]
        settings=_settings(),
    )
    empty_bundle = retriever.retrieve("test question", workspace_id="ws-empty")
    assert empty_bundle.evidence_items == []
    assert "no ingested videos" in empty_bundle.notes[0].lower()
    assert empty_bundle.timing_breakdown is not None

    with pytest.raises(SearchError, match="cannot be empty"):
        retriever.retrieve("   ", workspace_id="ws-empty")

    populated_repo = SimpleNamespace(list_videos=lambda *, workspace_id, limit=200: [_video("v1")])
    pop_retriever = MultiVideoEvidenceRetriever(
        search_service=SimpleNamespace(search=lambda *a, **kw: [_hit(1, video_id="v1", workspace_id="ws-other")]),  # type: ignore[arg-type]
        repository=populated_repo,  # type: ignore[arg-type]
        settings=_settings(),
    )
    with pytest.raises(CitationValidationError, match="do not belong to the active workspace"):
        pop_retriever.retrieve("q", workspace_id="ws-1", selected_video_ids=["v-foreign"])

    with pytest.raises(CitationValidationError, match="Workspace isolation breach"):
        pop_retriever.retrieve("q", workspace_id="ws-1", selected_video_ids=["v1"])

    # Invalid UUID and SQL operational timeout translate cleanly to SearchError without secret leakage
    def _failing_session():
        ctx = MagicMock()
        session = MagicMock()
        session.execute.side_effect = OperationalError(
            "SELECT 1", {}, Exception("timeout postgresql://user:supersecret@db.neon.tech/vidscope")
        )
        ctx.__enter__.return_value = session
        ctx.__exit__.return_value = False
        return ctx

    kw_svc = KeywordSearchService(_failing_session, _settings())
    with pytest.raises(SearchError, match="Invalid workspace or video UUID"):
        kw_svc.search("relu", workspace_id="not-a-uuid")
    with pytest.raises(SearchError, match="Keyword full-text search failed"):
        kw_svc.search("relu", workspace_id="1ab862ed-1527-4bb1-aa27-ba978024a0b8")

    sem_svc = SemanticSearchService(
        _failing_session,
        SimpleNamespace(embed_query=lambda q: [0.0] * 1536),  # type: ignore[arg-type]
        _settings(),
    )
    with pytest.raises(SearchError, match="Invalid workspace or video UUID"):
        sem_svc.search("relu", workspace_id="bad-uuid")
    with pytest.raises(SearchError, match="Semantic vector search failed"):
        sem_svc.search("relu", workspace_id="1ab862ed-1527-4bb1-aa27-ba978024a0b8")

    # Daily/hard Gemini embedding quota fails immediately in 1 call (never retries)
    quota_calls = 0

    def _quota_handler(**_):
        nonlocal quota_calls
        quota_calls += 1
        raise genai_errors.ClientError(
            429,
            {
                "error": {
                    "message": "Quota exceeded for quota metric 'EmbedContent' limit: 0 AIzaDummyKeyDay6Secret123456789012345",
                    "status": "RESOURCE_EXHAUSTED",
                }
            },
        )

    embed_svc = GeminiEmbeddingService(
        settings=_settings(),
        client=SimpleNamespace(models=SimpleNamespace(embed_content=_quota_handler)),
    )
    with pytest.raises(EmbeddingQuotaExhaustedError) as q_exc:
        embed_svc.embed_query("trigger quota")
    assert quota_calls == 1
    assert "AIzaDummyKeyDay6Secret" not in str(q_exc.value)
