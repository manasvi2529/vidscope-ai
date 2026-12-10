"""Unit tests for RRF fusion, hybrid search orchestration, and edge-case query handling."""

from __future__ import annotations

import math

import pytest

from vidscope.core.config import Settings
from vidscope.core.exceptions import SearchError
from vidscope.retrieval.hybrid_search import HybridSearchService, fuse_rrf
from vidscope.retrieval.models import SearchMode, SearchResult


def _hit(
    segment_id: int,
    *,
    video_id: str = "vid-1",
    workspace_id: str = "ws-1",
    text: str = "sample text",
    score: float = 0.8,
    match_source: str = "semantic",
) -> SearchResult:
    return SearchResult(
        segment_id=segment_id,
        video_id=video_id,
        workspace_id=workspace_id,
        youtube_id="aircAruvnKk",
        video_title="Neural Networks",
        channel="3Blue1Brown",
        cleaned_text=text,
        start_sec=float(segment_id * 5),
        end_sec=float(segment_id * 5 + 4),
        score=score,
        semantic_score=score if match_source == "semantic" else None,
        keyword_score=score if match_source == "keyword" else None,
        match_source=match_source,
    )


def test_fuse_rrf_calculates_exact_scores_and_deduplicates() -> None:
    sem = [
        _hit(10, score=0.95, match_source="semantic"),  # sem rank 1 -> 1/(60+1)
        _hit(20, score=0.80, match_source="semantic"),  # sem rank 2 -> 1/(60+2)
    ]
    kw = [
        _hit(30, score=0.90, match_source="keyword"),   # kw rank 1 -> 1/(60+1)
        _hit(10, score=0.50, match_source="keyword"),   # kw rank 2 -> 1/(60+2)
    ]

    fused = fuse_rrf(sem, kw, k=60, limit=10)
    assert [r.segment_id for r in fused] == [10, 20, 30] or [r.segment_id for r in fused] == [10, 30, 20]
    assert len(fused) == 3

    # Segment 10 appears in both -> combined score 1/61 + 1/62
    seg10 = fused[0]
    assert seg10.segment_id == 10
    assert seg10.match_source == "hybrid"
    assert seg10.semantic_rank == 1
    assert seg10.keyword_rank == 2
    assert math.isclose(seg10.rrf_score or 0.0, (1 / 61) + (1 / 62), rel_tol=1e-7)

    # Segment 30 (kw rank 1, score 0.90) vs Segment 20 (sem rank 2, score 0.80):
    # 1/61 > 1/62 -> 30 comes before 20
    assert [r.segment_id for r in fused] == [10, 30, 20]
    assert fused[1].match_source == "keyword"
    assert fused[1].semantic_rank is None
    assert fused[1].keyword_rank == 1
    assert fused[2].match_source == "semantic"
    assert fused[2].keyword_rank is None


def test_fuse_rrf_handles_semantic_only_keyword_only_and_invalid_params() -> None:
    sem = [_hit(1, score=0.7, match_source="semantic")]
    kw = [_hit(2, score=0.4, match_source="keyword")]

    assert [r.segment_id for r in fuse_rrf(sem, [], k=60, limit=5)] == [1]
    assert [r.segment_id for r in fuse_rrf([], kw, k=60, limit=5)] == [2]
    assert fuse_rrf([], [], k=60, limit=5) == []

    with pytest.raises(SearchError):
        fuse_rrf(sem, kw, k=0, limit=5)
    with pytest.raises(SearchError):
        fuse_rrf(sem, kw, k=60, limit=0)


def test_hybrid_search_service_forwards_filters_and_handles_empty_query() -> None:
    calls: list[tuple[str, str, str | None, int]] = []

    class _StubSemantic:
        def search(self, query, *, workspace_id, video_id=None, limit=None):
            calls.append(("semantic", workspace_id, video_id, limit))
            return [_hit(101, workspace_id=workspace_id, video_id=video_id or "v1", score=0.9)]

    class _StubKeyword:
        def search(self, query, *, workspace_id, video_id=None, limit=None):
            calls.append(("keyword", workspace_id, video_id, limit))
            return [
                _hit(101, workspace_id=workspace_id, video_id=video_id or "v1", score=0.5, match_source="keyword"),
                _hit(102, workspace_id=workspace_id, video_id=video_id or "v1", score=0.4, match_source="keyword"),
            ]

    svc = HybridSearchService(_StubSemantic(), _StubKeyword(), Settings(_env_file=None))

    assert svc.search("   ", workspace_id="ws-1") == []
    assert calls == []

    sem_only = svc.search("neural", workspace_id="ws-a", video_id="vid-a", mode=SearchMode.SEMANTIC, limit=5)
    assert len(sem_only) == 1
    assert calls[-1] == ("semantic", "ws-a", "vid-a", 5)

    kw_only = svc.search("neural", workspace_id="ws-a", video_id="vid-a", mode=SearchMode.KEYWORD, limit=5)
    assert len(kw_only) == 2
    assert calls[-1] == ("keyword", "ws-a", "vid-a", 5)

    calls.clear()
    hyb = svc.search("neural", workspace_id="ws-b", video_id="vid-b", mode=SearchMode.HYBRID, limit=4)
    assert [r.segment_id for r in hyb] == [101, 102]
    assert calls == [
        ("semantic", "ws-b", "vid-b", 30),
        ("keyword", "ws-b", "vid-b", 30),
    ]
