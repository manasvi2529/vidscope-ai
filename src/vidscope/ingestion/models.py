"""Typed domain data structures for video ingestion."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum


class IngestionStage(str, Enum):
    """Deterministic stages emitted during video or fallback transcript ingestion."""

    VALIDATING = "validating"
    FETCHING_METADATA = "fetching_metadata"
    EXTRACTING_TRANSCRIPT = "extracting_transcript"
    CLEANING_SEGMENTS = "cleaning_segments"
    PERSISTING_DATABASE = "persisting_database"
    COMPLETED = "completed"
    FAILED = "failed"


@dataclass(frozen=True, slots=True)
class IngestionProgress:
    """Progress payload passed to UI or CLI callbacks."""

    stage: IngestionStage
    percent: int
    message: str


@dataclass(frozen=True, slots=True)
class ParsedYouTubeURL:
    """Validated and canonicalized YouTube video URL components."""

    video_id: str
    source_variant: str
    canonical_url: str
    start_offset_sec: int | None = None


@dataclass(frozen=True, slots=True)
class VideoMetadata:
    """Public metadata retrieved for a YouTube video."""

    video_id: str
    canonical_url: str
    title: str
    channel: str | None = None
    duration_sec: int | None = None
    thumbnail_url: str | None = None
    metadata_source: str = "youtube_oembed"


@dataclass(frozen=True, slots=True)
class TranscriptSegmentData:
    """Single cleaned transcript segment with optional lossless timing."""

    seq_idx: int
    start_sec: float | None
    duration_sec: float | None
    end_sec: float | None
    raw_text: str
    cleaned_text: str


@dataclass(frozen=True, slots=True)
class TranscriptExtractionResult:
    """Normalized transcript payload returned by extractors or fallback parsers."""

    segments: list[TranscriptSegmentData]
    language: str | None
    is_generated: bool
    transcript_type: str
    has_timestamps: bool


@dataclass(frozen=True, slots=True)
class IngestionOutcome:
    """Final persisted result returned by the ingestion pipeline."""

    video_db_id: str
    source_key: str
    youtube_id: str | None
    canonical_url: str | None
    title: str
    channel: str | None
    duration_sec: int | None
    source_type: str
    transcript_type: str
    language: str | None
    has_timestamps: bool
    segment_count: int
    already_existed: bool
    segments: list[TranscriptSegmentData] = field(default_factory=list)
