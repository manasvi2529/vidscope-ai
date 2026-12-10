"""Hybrid retrieval combining semantic and keyword search via Reciprocal Rank Fusion."""

from __future__ import annotations

from collections.abc import Sequence

from vidscope.core.config import Settings, get_settings
from vidscope.core.exceptions import SearchError
from vidscope.retrieval.keyword_search import KeywordSearchService
from vidscope.retrieval.models import SearchMode, SearchResult
from vidscope.retrieval.semantic_search import SemanticSearchService


def fuse_rrf(
    semantic_results: Sequence[SearchResult],
    keyword_results: Sequence[SearchResult],
    *,
    k: int = 60,
    limit: int = 10,
) -> list[SearchResult]:
    """Merge ranked semantic and keyword matches using Reciprocal Rank Fusion (RRF).

    Formula: `RRF_score = sum(1 / (k + rank))` with 1-based list ranks.
    """
    if k < 1:
        raise SearchError("RRF smoothing constant 'k' must be >= 1.")
    if limit < 1:
        raise SearchError("Result limit must be >= 1.")

    merged: dict[int, dict[str, object]] = {}

    for rank, item in enumerate(semantic_results, start=1):
        sem_rank = item.semantic_rank or rank
        entry = merged.setdefault(
            item.segment_id,
            {
                "base": item,
                "semantic_rank": None,
                "semantic_score": None,
                "keyword_rank": None,
                "keyword_score": None,
                "rrf_score": 0.0,
            },
        )
        if entry["semantic_rank"] is None:
            entry["semantic_rank"] = sem_rank
            entry["semantic_score"] = item.semantic_score if item.semantic_score is not None else item.score
            entry["rrf_score"] = float(entry["rrf_score"]) + (1.0 / (k + sem_rank))

    for rank, item in enumerate(keyword_results, start=1):
        kw_rank = item.keyword_rank or rank
        entry = merged.setdefault(
            item.segment_id,
            {
                "base": item,
                "semantic_rank": None,
                "semantic_score": None,
                "keyword_rank": None,
                "keyword_score": None,
                "rrf_score": 0.0,
            },
        )
        if entry["keyword_rank"] is None:
            entry["keyword_rank"] = kw_rank
            entry["keyword_score"] = item.keyword_score if item.keyword_score is not None else item.score
            entry["rrf_score"] = float(entry["rrf_score"]) + (1.0 / (k + kw_rank))

    fused: list[SearchResult] = []
    for seg_id, entry in merged.items():
        base: SearchResult = entry["base"]  # type: ignore[assignment]
        sem_rank = entry["semantic_rank"]  # type: ignore[assignment]
        kw_rank = entry["keyword_rank"]  # type: ignore[assignment]
        sem_score = entry["semantic_score"]  # type: ignore[assignment]
        kw_score = entry["keyword_score"]  # type: ignore[assignment]
        rrf = float(entry["rrf_score"])

        if sem_rank is not None and kw_rank is not None:
            match_source = "hybrid"
        elif sem_rank is not None:
            match_source = "semantic"
        else:
            match_source = "keyword"

        fused.append(
            SearchResult(
                segment_id=seg_id,
                video_id=base.video_id,
                workspace_id=base.workspace_id,
                youtube_id=base.youtube_id,
                video_title=base.video_title,
                channel=base.channel,
                cleaned_text=base.cleaned_text,
                start_sec=base.start_sec,
                end_sec=base.end_sec,
                score=rrf,
                semantic_score=sem_score,
                keyword_score=kw_score,
                semantic_rank=sem_rank,
                keyword_rank=kw_rank,
                rrf_score=rrf,
                match_source=match_source,
            )
        )

    fused.sort(
        key=lambda r: (
            -(r.rrf_score or 0.0),
            -(r.semantic_score or 0.0),
            -(r.keyword_score or 0.0),
            r.segment_id,
        )
    )
    return fused[:limit]


class HybridSearchService:
    """Unified retrieval facade supporting Semantic, Keyword, and Hybrid RRF search."""

    def __init__(
        self,
        semantic_service: SemanticSearchService,
        keyword_service: KeywordSearchService,
        settings: Settings | None = None,
    ) -> None:
        self._semantic = semantic_service
        self._keyword = keyword_service
        self._settings = settings or get_settings()

    def search(
        self,
        query: str,
        *,
        workspace_id: str,
        mode: SearchMode = SearchMode.HYBRID,
        video_id: str | None = None,
        limit: int | None = None,
        candidate_limit: int | None = None,
        rrf_k: int | None = None,
    ) -> list[SearchResult]:
        """Execute search in the requested mode strictly scoped to workspace/video."""
        if not isinstance(query, str) or not query.strip():
            return []

        resolved_limit = max(1, limit or self._settings.search_default_limit)
        if mode == SearchMode.SEMANTIC:
            return self._semantic.search(
                query,
                workspace_id=workspace_id,
                video_id=video_id,
                limit=resolved_limit,
            )
        if mode == SearchMode.KEYWORD:
            return self._keyword.search(
                query,
                workspace_id=workspace_id,
                video_id=video_id,
                limit=resolved_limit,
            )

        pool_limit = max(resolved_limit, candidate_limit or max(resolved_limit * 3, 30))
        semantic_hits = self._semantic.search(
            query,
            workspace_id=workspace_id,
            video_id=video_id,
            limit=pool_limit,
        )
        keyword_hits = self._keyword.search(
            query,
            workspace_id=workspace_id,
            video_id=video_id,
            limit=pool_limit,
        )
        return fuse_rrf(
            semantic_hits,
            keyword_hits,
            k=rrf_k or self._settings.search_rrf_k,
            limit=resolved_limit,
        )
