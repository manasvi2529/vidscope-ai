"""Multi-video, workspace-isolated hybrid evidence retrieval helper."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field

from vidscope.answering.models import EvidenceItem
from vidscope.core.config import Settings, get_settings
from vidscope.core.exceptions import CitationValidationError, SearchError
from vidscope.db.repository import VideoRepository, VideoSummary
from vidscope.ingestion.validator import build_timestamp_url, format_timestamp
from vidscope.retrieval.hybrid_search import HybridSearchService
from vidscope.retrieval.models import SearchMode, SearchResult


def _build_inclusion_reason(result: SearchResult) -> str:
    """Create a transparent explanation of why a transcript segment was retrieved."""
    parts: list[str] = []
    if result.semantic_rank is not None and result.semantic_score is not None:
        parts.append(f"semantic #{result.semantic_rank} (cosine {result.semantic_score:.3f})")
    if result.keyword_rank is not None and result.keyword_score is not None:
        parts.append(f"keyword #{result.keyword_rank} (FTS {result.keyword_score:.3f})")
    if result.rrf_score is not None:
        parts.append(f"RRF {result.rrf_score:.4f}")
    if parts:
        return "Hybrid retrieval: " + ", ".join(parts)
    return f"Retrieved via {result.match_source} search (score {result.score:.4f})"


def _format_video_display_names(videos: Sequence[VideoSummary]) -> dict[str, str]:
    """Return human-readable video labels, disambiguating identical titles if needed."""
    title_counts: dict[str, int] = {}
    for video in videos:
        title = (video.title or "Untitled Video").strip() or "Untitled Video"
        title_counts[title] = title_counts.get(title, 0) + 1

    labels: dict[str, str] = {}
    for video in videos:
        title = (video.title or "Untitled Video").strip() or "Untitled Video"
        if title_counts[title] > 1:
            suffix = video.youtube_id or video.id[:8]
            labels[video.id] = f"{title} ({suffix})"
        else:
            labels[video.id] = title
    return labels


@dataclass(frozen=True, slots=True)
class ScopedEvidenceBundle:
    """Scoped retrieval bundle with provenance and video-level contribution tracking."""

    workspace_id: str
    selected_videos: list[VideoSummary]
    video_labels: dict[str, str]
    evidence_items: list[EvidenceItem]
    contributing_video_ids: list[str] = field(default_factory=list)
    non_contributing_video_ids: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)


class MultiVideoEvidenceRetriever:
    """Retrieves deduplicated, workspace-isolated transcript evidence across one or more videos."""

    def __init__(
        self,
        *,
        search_service: HybridSearchService,
        repository: VideoRepository,
        settings: Settings | None = None,
    ) -> None:
        self._search_service = search_service
        self._repository = repository
        self._settings = settings or get_settings()

    def retrieve(
        self,
        query: str,
        *,
        workspace_id: str,
        selected_video_ids: Sequence[str] | None = None,
        max_segments: int | None = None,
        mode: SearchMode = SearchMode.HYBRID,
    ) -> ScopedEvidenceBundle:
        """Retrieve hybrid evidence scoped strictly to `workspace_id` and `selected_video_ids`."""
        cleaned_query = (query or "").strip()
        if not cleaned_query:
            raise SearchError("Question or topic cannot be empty.")
        if not workspace_id or not workspace_id.strip():
            raise SearchError("A valid workspace_id is required for retrieval.")

        max_total = max_segments or self._settings.qa_max_evidence_segments
        workspace_videos = self._repository.list_videos(workspace_id=workspace_id, limit=200)
        video_by_id = {v.id: v for v in workspace_videos}

        requested_ids: list[str] = []
        if selected_video_ids:
            seen_req: set[str] = set()
            for vid in selected_video_ids:
                if vid and vid not in seen_req:
                    seen_req.add(vid)
                    requested_ids.append(vid)

            foreign_or_missing = [vid for vid in requested_ids if vid not in video_by_id]
            if foreign_or_missing:
                raise CitationValidationError(
                    "One or more selected videos do not belong to the active workspace."
                )
            target_videos = [video_by_id[vid] for vid in requested_ids]
        else:
            target_videos = list(workspace_videos)

        video_labels = _format_video_display_names(target_videos)
        target_video_id_set = {v.id for v in target_videos}

        if not target_videos:
            return ScopedEvidenceBundle(
                workspace_id=workspace_id,
                selected_videos=[],
                video_labels={},
                evidence_items=[],
                contributing_video_ids=[],
                non_contributing_video_ids=[],
                notes=["The selected workspace currently contains no ingested videos."],
            )

        raw_results: list[SearchResult] = []
        if requested_ids and len(requested_ids) == 1:
            raw_results = self._search_service.search(
                cleaned_query,
                workspace_id=workspace_id,
                mode=mode,
                video_id=requested_ids[0],
                limit=max_total,
            )
        elif requested_ids and len(requested_ids) > 1:
            per_video_limit = max(3, math.ceil(max_total / len(requested_ids)) + 1)
            per_video_buckets: list[list[SearchResult]] = []
            for vid in requested_ids:
                hits = self._search_service.search(
                    cleaned_query,
                    workspace_id=workspace_id,
                    mode=mode,
                    video_id=vid,
                    limit=per_video_limit,
                )
                per_video_buckets.append(hits)

            # Round-robin interleave so every selected video stays represented before truncation.
            max_bucket_len = max((len(b) for b in per_video_buckets), default=0)
            for idx in range(max_bucket_len):
                for bucket in per_video_buckets:
                    if idx < len(bucket):
                        raw_results.append(bucket[idx])
        else:
            raw_results = self._search_service.search(
                cleaned_query,
                workspace_id=workspace_id,
                mode=mode,
                video_id=None,
                limit=max_total,
            )

        deduped: list[SearchResult] = []
        seen_segments: set[int] = set()
        for result in raw_results:
            if result.workspace_id != workspace_id:
                raise CitationValidationError(
                    "Workspace isolation breach detected in retrieval results."
                )
            if requested_ids and result.video_id not in target_video_id_set:
                continue
            if result.segment_id in seen_segments:
                continue
            seen_segments.add(result.segment_id)
            deduped.append(result)
            if len(deduped) >= max_total:
                break

        evidence_items: list[EvidenceItem] = []
        contributing_set: set[str] = set()
        for idx, result in enumerate(deduped, start=1):
            contributing_set.add(result.video_id)
            ts_label = format_timestamp(result.start_sec)
            ts_url = (
                build_timestamp_url(result.youtube_id, result.start_sec)
                if result.youtube_id
                else None
            )
            evidence_items.append(
                EvidenceItem(
                    evidence_id=f"E{idx}",
                    segment_id=result.segment_id,
                    video_id=result.video_id,
                    workspace_id=result.workspace_id,
                    youtube_id=result.youtube_id,
                    video_title=result.video_title,
                    channel=result.channel,
                    cleaned_text=result.cleaned_text,
                    start_sec=result.start_sec,
                    end_sec=result.end_sec,
                    score=result.score,
                    semantic_score=result.semantic_score,
                    keyword_score=result.keyword_score,
                    semantic_rank=result.semantic_rank,
                    keyword_rank=result.keyword_rank,
                    rrf_score=result.rrf_score,
                    match_source=result.match_source,
                    inclusion_reason=_build_inclusion_reason(result),
                    timestamp_label=ts_label,
                    timestamp_url=ts_url,
                )
            )

        contributing_video_ids = [v.id for v in target_videos if v.id in contributing_set]
        non_contributing_video_ids = [v.id for v in target_videos if v.id not in contributing_set]

        return ScopedEvidenceBundle(
            workspace_id=workspace_id,
            selected_videos=target_videos,
            video_labels=video_labels,
            evidence_items=evidence_items,
            contributing_video_ids=contributing_video_ids,
            non_contributing_video_ids=non_contributing_video_ids,
        )
