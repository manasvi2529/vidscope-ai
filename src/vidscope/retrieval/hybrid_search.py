"""Hybrid retrieval combining semantic and keyword search via Reciprocal Rank Fusion."""

from __future__ import annotations

import math
from collections.abc import Sequence
from contextlib import nullcontext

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

    Formula: ``RRF_score = sum(1 / (k + rank))`` with 1-based list ranks.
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
            entry["semantic_score"] = (
                item.semantic_score if item.semantic_score is not None else item.score
            )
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
            entry["keyword_score"] = (
                item.keyword_score if item.keyword_score is not None else item.score
            )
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


def _interleave_by_video(
    results: Sequence[SearchResult],
    *,
    video_ids: Sequence[str] | None,
    limit: int,
) -> list[SearchResult]:
    """Round-robin interleave ranked matches across videos while preserving within-video rank."""
    if len(results) <= 1:
        return list(results[:limit])

    buckets: dict[str, list[SearchResult]] = {}
    if video_ids:
        for vid in video_ids:
            if vid:
                buckets.setdefault(vid, [])
    for item in results:
        buckets.setdefault(item.video_id, []).append(item)

    active_lists = [lst for lst in buckets.values() if lst]
    if len(active_lists) <= 1:
        return list(results[:limit])

    ordered: list[SearchResult] = []
    seen_segs: set[int] = set()
    max_bucket_len = max(len(lst) for lst in active_lists)
    for idx in range(max_bucket_len):
        for lst in active_lists:
            if idx < len(lst):
                hit = lst[idx]
                if hit.segment_id not in seen_segs:
                    seen_segs.add(hit.segment_id)
                    ordered.append(hit)
                    if len(ordered) >= limit:
                        return ordered
    return ordered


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

    def _shared_session_context(self):
        sem_sf = getattr(self._semantic, "_session_factory", None)
        kw_sf = getattr(self._keyword, "_session_factory", None)
        if sem_sf is not None and sem_sf is kw_sf:
            return sem_sf()
        return nullcontext(None)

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
        with self._shared_session_context() as shared_session:
            if shared_session is not None:
                semantic_hits = self._semantic.search(
                    query,
                    workspace_id=workspace_id,
                    video_id=video_id,
                    limit=pool_limit,
                    session=shared_session,
                )
                keyword_hits = self._keyword.search(
                    query,
                    workspace_id=workspace_id,
                    video_id=video_id,
                    limit=pool_limit,
                    session=shared_session,
                )
            else:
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

    def search_multi_video(
        self,
        query: str,
        *,
        workspace_id: str,
        mode: SearchMode = SearchMode.HYBRID,
        video_ids: Sequence[str] | None = None,
        per_video_limit: int | None = None,
        limit: int | None = None,
        candidate_limit: int | None = None,
        rrf_k: int | None = None,
    ) -> list[SearchResult]:
        """Execute workspace-scoped multi-video retrieval in a shared session without N+1 queries."""
        if not isinstance(query, str) or not query.strip():
            return []

        resolved_limit = max(1, limit or self._settings.search_default_limit)
        cleaned_vids = (
            [v for v in dict.fromkeys(video_ids) if v and v.strip()]
            if video_ids is not None
            else None
        )
        if cleaned_vids is not None and len(cleaned_vids) == 1:
            return self.search(
                query,
                workspace_id=workspace_id,
                mode=mode,
                video_id=cleaned_vids[0],
                limit=resolved_limit,
                candidate_limit=candidate_limit,
                rrf_k=rrf_k,
            )

        n_videos = len(cleaned_vids) if cleaned_vids else 2
        resolved_per_video = per_video_limit or max(3, math.ceil(resolved_limit / max(1, n_videos)) + 1)
        batch_limit = max(resolved_limit, resolved_per_video * max(1, n_videos))

        with self._shared_session_context() as shared_session:
            sem_fn = getattr(self._semantic, "search_multi_video", None)
            kw_fn = getattr(self._keyword, "search_multi_video", None)

            if mode == SearchMode.SEMANTIC:
                if callable(sem_fn):
                    return sem_fn(
                        query,
                        workspace_id=workspace_id,
                        video_ids=cleaned_vids,
                        per_video_limit=resolved_per_video,
                        limit=resolved_limit,
                        session=shared_session,
                    )
                return self._semantic.search(
                    query, workspace_id=workspace_id, limit=resolved_limit
                )

            if mode == SearchMode.KEYWORD:
                if callable(kw_fn):
                    return kw_fn(
                        query,
                        workspace_id=workspace_id,
                        video_ids=cleaned_vids,
                        per_video_limit=resolved_per_video,
                        limit=resolved_limit,
                        session=shared_session,
                    )
                return self._keyword.search(
                    query, workspace_id=workspace_id, limit=resolved_limit
                )

            pool_limit = max(batch_limit, candidate_limit or max(batch_limit * 2, 30))
            if callable(sem_fn):
                semantic_hits = sem_fn(
                    query,
                    workspace_id=workspace_id,
                    video_ids=cleaned_vids,
                    per_video_limit=max(resolved_per_video * 2, 6),
                    limit=pool_limit,
                    session=shared_session,
                )
            else:
                semantic_hits = self._semantic.search(
                    query, workspace_id=workspace_id, limit=pool_limit
                )

            if callable(kw_fn):
                keyword_hits = kw_fn(
                    query,
                    workspace_id=workspace_id,
                    video_ids=cleaned_vids,
                    per_video_limit=max(resolved_per_video * 2, 6),
                    limit=pool_limit,
                    session=shared_session,
                )
            else:
                keyword_hits = self._keyword.search(
                    query, workspace_id=workspace_id, limit=pool_limit
                )

        fused = fuse_rrf(
            semantic_hits,
            keyword_hits,
            k=rrf_k or self._settings.search_rrf_k,
            limit=max(pool_limit, resolved_limit),
        )
        return _interleave_by_video(fused, video_ids=cleaned_vids, limit=resolved_limit)
