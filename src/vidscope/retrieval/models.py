"""Typed domain models for embeddings and semantic/keyword/hybrid retrieval."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum


class EmbeddingStatus(str, Enum):
    """Per-segment embedding lifecycle state persisted in PostgreSQL."""

    PENDING = "pending"
    COMPLETED = "completed"
    FAILED = "failed"


class SearchMode(str, Enum):
    """Supported retrieval modes exposed to services and UI."""

    SEMANTIC = "semantic"
    KEYWORD = "keyword"
    HYBRID = "hybrid"


@dataclass(frozen=True, slots=True)
class EmbeddingBatchResult:
    """Validated L2-normalized embedding batch output."""

    vectors: list[list[float]]
    model: str
    dimension: int


@dataclass(frozen=True, slots=True)
class EmbeddingBackfillSummary:
    """Summary of a resumable transcript segment embedding run."""

    total_candidates: int
    succeeded_count: int
    failed_count: int
    skipped_count: int
    model: str
    dimension: int
    errors: list[tuple[int, str]] = field(default_factory=list)


@dataclass(frozen=True, slots=True)
class SearchResult:
    """Ranked transcript segment match with provenance, timestamps, and scores."""

    segment_id: int
    video_id: str
    workspace_id: str
    youtube_id: str | None
    video_title: str
    channel: str | None
    cleaned_text: str
    start_sec: float | None
    end_sec: float | None
    score: float
    semantic_score: float | None = None
    keyword_score: float | None = None
    semantic_rank: int | None = None
    keyword_rank: int | None = None
    rrf_score: float | None = None
    match_source: str = "semantic"
