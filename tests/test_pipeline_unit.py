"""Unit tests for IngestionPipeline orchestration, deduplication, job tracking, and fallback."""

from __future__ import annotations

from dataclasses import dataclass

import pytest

from vidscope.core.config import Settings
from vidscope.core.exceptions import InvalidYouTubeURLError
from vidscope.ingestion.models import (
    IngestionStage,
    TranscriptExtractionResult,
    TranscriptSegmentData,
    VideoMetadata,
)
from vidscope.ingestion.pipeline import IngestionPipeline


class _InMemoryRepo:
    def __init__(self) -> None:
        self.videos: dict[str, dict] = {}
        self.segments_by_id: dict[str, list[TranscriptSegmentData]] = {}
        self.jobs: dict[str, dict] = {}
        self.counter = 0

    def create_ingestion_job(self, **kwargs) -> str:
        self.counter += 1
        job_id = f"00000000-0000-0000-0001-{self.counter:012d}"
        self.jobs[job_id] = {"id": job_id, "status": "pending", **kwargs}
        return job_id

    def update_ingestion_job(self, job_id: str, **kwargs) -> None:
        if job_id in self.jobs:
            self.jobs[job_id].update(kwargs)

    def get_by_source_key(self, source_key: str, *, workspace_id=None):
        return self.videos.get(source_key)

    def get_segments(self, video_db_id: str) -> list[TranscriptSegmentData]:
        return self.segments_by_id.get(video_db_id, [])

    def upsert_video_with_segments(self, **kwargs):
        source_key = kwargs["source_key"]
        existing = self.videos.get(source_key)
        already_existed = existing is not None
        if already_existed and not kwargs.get("overwrite", False):
            return existing, True

        self.counter += 1
        vid_id = existing.id if existing else f"00000000-0000-0000-0000-{self.counter:012d}"

        @dataclass
        class _Row:
            id: str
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

        row = _Row(
            id=vid_id,
            source_key=source_key,
            youtube_id=kwargs["youtube_id"],
            canonical_url=kwargs["canonical_url"],
            title=kwargs["title"],
            channel=kwargs["channel"],
            duration_sec=kwargs["duration_sec"],
            source_type=kwargs["source_type"],
            transcript_type=kwargs["transcript_type"],
            language=kwargs["language"],
            has_timestamps=kwargs["has_timestamps"],
            segment_count=len(kwargs["segments"]),
        )
        self.videos[source_key] = row
        self.segments_by_id[vid_id] = list(kwargs["segments"])
        return row, already_existed


def test_youtube_pipeline_emits_progress_tracks_job_and_deduplicates(monkeypatch) -> None:
    repo = _InMemoryRepo()
    pipeline = IngestionPipeline(repository=repo, settings=Settings(_env_file=None))

    monkeypatch.setattr(
        "vidscope.ingestion.pipeline.fetch_video_metadata",
        lambda parsed, **_: VideoMetadata(
            video_id=parsed.video_id,
            canonical_url=parsed.canonical_url,
            title="Neural Networks Intro",
            channel="3Blue1Brown",
            duration_sec=1140,
            metadata_source="youtube_oembed+yt_dlp_metadata",
        ),
    )
    monkeypatch.setattr(
        "vidscope.ingestion.pipeline.extract_youtube_transcript",
        lambda video_id, **_: TranscriptExtractionResult(
            segments=[
                TranscriptSegmentData(
                    seq_idx=0,
                    start_sec=0.0,
                    duration_sec=3.0,
                    end_sec=3.0,
                    raw_text="Welcome!",
                    cleaned_text="Welcome!",
                )
            ],
            language="en",
            is_generated=False,
            transcript_type="manual_captions",
            has_timestamps=True,
        ),
    )

    stages: list[IngestionStage] = []
    outcome1 = pipeline.ingest_youtube_url(
        "https://youtu.be/aircAruvnKk",
        on_progress=lambda evt: stages.append(evt.stage),
    )
    assert outcome1.already_existed is False
    assert outcome1.title == "Neural Networks Intro"
    assert outcome1.segment_count == 1
    assert stages[0] == IngestionStage.VALIDATING
    assert stages[-1] == IngestionStage.COMPLETED
    assert any(j["status"] == "completed" for j in repo.jobs.values())

    outcome2 = pipeline.ingest_youtube_url("https://www.youtube.com/watch?v=aircAruvnKk")
    assert outcome2.already_existed is True
    assert outcome2.video_db_id == outcome1.video_db_id


def test_pipeline_records_failed_job_on_invalid_url() -> None:
    repo = _InMemoryRepo()
    pipeline = IngestionPipeline(repository=repo, settings=Settings(_env_file=None))

    with pytest.raises(InvalidYouTubeURLError):
        pipeline.ingest_youtube_url("https://vimeo.com/12345")

    failed = list(repo.jobs.values())[-1]
    assert failed["status"] == "failed"
    assert failed["error_code"] == "InvalidYouTubeURLError"


def test_fallback_upload_pipeline_without_youtube_url() -> None:
    repo = _InMemoryRepo()
    pipeline = IngestionPipeline(repository=repo, settings=Settings(_env_file=None))

    outcome = pipeline.ingest_uploaded_transcript(
        filename="lecture.srt",
        raw_bytes=b"1\n00:00:02,000 --> 00:00:05,000\nUploaded cue text.\n",
        title="Custom Lecture",
        channel="Prof Demo",
        language="en",
    )
    assert outcome.source_type == "uploaded_transcript"
    assert outcome.transcript_type == "uploaded_srt"
    assert outcome.title == "Custom Lecture"
    assert outcome.has_timestamps is True
    assert outcome.segment_count == 1
