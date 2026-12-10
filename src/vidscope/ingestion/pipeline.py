"""End-to-end video ingestion orchestrator coordinating validation, extraction, and storage."""

from __future__ import annotations

import hashlib
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import TYPE_CHECKING

from vidscope.core.config import Settings, get_settings
from vidscope.core.exceptions import VidScopeError
from vidscope.core.logging import get_logger
from vidscope.ingestion.fallback import parse_uploaded_transcript
from vidscope.ingestion.metadata import fetch_video_metadata
from vidscope.ingestion.models import (
    IngestionOutcome,
    IngestionProgress,
    IngestionStage,
    TranscriptSegmentData,
)
from vidscope.ingestion.transcriber import extract_youtube_transcript
from vidscope.ingestion.validator import parse_youtube_url

if TYPE_CHECKING:
    from vidscope.db.repository import VideoRepository

logger = get_logger("ingestion.pipeline")

ProgressCallback = Callable[[IngestionProgress], None]


def _compute_content_hash(segments: Sequence[TranscriptSegmentData]) -> str:
    """Compute a stable SHA-256 digest of cleaned transcript segments."""
    hasher = hashlib.sha256()
    for seg in segments:
        hasher.update(f"{seg.seq_idx}|{seg.start_sec}|{seg.cleaned_text}\n".encode("utf-8"))
    return hasher.hexdigest()


def _emit(
    callback: ProgressCallback | None,
    stage: IngestionStage,
    percent: int,
    message: str,
) -> None:
    """Safely invoke optional progress callback."""
    if callback is not None:
        callback(IngestionProgress(stage=stage, percent=percent, message=message))


def _build_outcome(
    video: object,
    segments: list[TranscriptSegmentData],
    *,
    already_existed: bool,
) -> IngestionOutcome:
    """Map a persisted Video row and cleaned segments into IngestionOutcome."""
    return IngestionOutcome(
        video_db_id=str(video.id),
        source_key=video.source_key,
        youtube_id=video.youtube_id,
        canonical_url=video.canonical_url,
        title=video.title,
        channel=video.channel,
        duration_sec=video.duration_sec,
        source_type=video.source_type,
        transcript_type=video.transcript_type,
        language=video.language,
        has_timestamps=video.has_timestamps,
        segment_count=video.segment_count,
        already_existed=already_existed,
        segments=segments,
    )


class IngestionPipeline:
    """Coordinates YouTube URL ingestion and manual transcript fallback ingestion."""

    def __init__(
        self,
        repository: VideoRepository,
        settings: Settings | None = None,
    ) -> None:
        self._repository = repository
        self._settings = settings or get_settings()

    def _start_job(
        self,
        *,
        source_type: str,
        source_input: str,
        workspace_id: str | None,
    ) -> str | None:
        try:
            return self._repository.create_ingestion_job(
                source_type=source_type,
                source_input=source_input,
                workspace_id=workspace_id,
            )
        except Exception as exc:  # pragma: no cover - non-fatal job tracking guard
            logger.warning("Could not create ingestion_job record: %s", exc)
            return None

    def _update_job(self, job_id: str | None, **kwargs: object) -> None:
        if job_id is None:
            return
        try:
            self._repository.update_ingestion_job(job_id, **kwargs)
        except Exception as exc:  # pragma: no cover - non-fatal job tracking guard
            logger.warning("Could not update ingestion_job %s: %s", job_id, exc)

    def ingest_youtube_url(
        self,
        raw_url: str,
        *,
        workspace_id: str | None = None,
        preferred_languages: Sequence[str] | None = None,
        overwrite: bool = False,
        on_progress: ProgressCallback | None = None,
    ) -> IngestionOutcome:
        """Validate URL, retrieve metadata and captions, and persist to Neon Postgres."""
        job_id = self._start_job(
            source_type="youtube_url",
            source_input=raw_url.strip() if isinstance(raw_url, str) else "",
            workspace_id=workspace_id,
        )
        try:
            _emit(on_progress, IngestionStage.VALIDATING, 10, "Validating YouTube URL...")
            parsed = parse_youtube_url(raw_url)
            self._update_job(
                job_id,
                status=IngestionStage.VALIDATING.value,
                progress_percent=10,
                youtube_id=parsed.video_id,
                stage_message=f"Validated YouTube ID {parsed.video_id}",
            )
            source_key = f"yt:{parsed.video_id}"

            if not overwrite:
                existing = self._repository.get_by_source_key(
                    source_key, workspace_id=workspace_id
                )
                if existing is not None:
                    segments = self._repository.get_segments(str(existing.id))
                    msg = f"Loaded existing ingested video '{existing.title}' ({existing.segment_count} segments)."
                    self._update_job(
                        job_id,
                        status=IngestionStage.COMPLETED.value,
                        progress_percent=100,
                        video_id=str(existing.id),
                        stage_message=msg,
                        mark_completed=True,
                    )
                    _emit(on_progress, IngestionStage.COMPLETED, 100, msg)
                    return _build_outcome(existing, segments, already_existed=True)

            _emit(
                on_progress,
                IngestionStage.FETCHING_METADATA,
                30,
                f"Retrieving video metadata for '{parsed.video_id}'...",
            )
            self._update_job(
                job_id,
                status=IngestionStage.FETCHING_METADATA.value,
                progress_percent=30,
                stage_message="Fetching video metadata",
            )
            metadata = fetch_video_metadata(
                parsed,
                http_timeout_seconds=self._settings.http_timeout_seconds,
                ytdlp_timeout_seconds=self._settings.ytdlp_timeout_seconds,
            )

            _emit(
                on_progress,
                IngestionStage.EXTRACTING_TRANSCRIPT,
                60,
                f"Extracting accessible transcript for '{metadata.title}'...",
            )
            self._update_job(
                job_id,
                status=IngestionStage.EXTRACTING_TRANSCRIPT.value,
                progress_percent=60,
                stage_message="Extracting captions",
            )
            langs = preferred_languages or self._settings.preferred_language_list
            extraction = extract_youtube_transcript(
                parsed.video_id, preferred_languages=langs
            )

            _emit(
                on_progress,
                IngestionStage.CLEANING_SEGMENTS,
                80,
                f"Verified {len(extraction.segments)} timestamped segments...",
            )
            content_hash = _compute_content_hash(extraction.segments)

            _emit(
                on_progress,
                IngestionStage.PERSISTING_DATABASE,
                90,
                "Storing metadata and transcript segments in Neon PostgreSQL...",
            )
            video, already_existed = self._repository.upsert_video_with_segments(
                workspace_id=workspace_id,
                source_key=source_key,
                youtube_id=parsed.video_id,
                source_type="youtube_url",
                url=raw_url.strip(),
                canonical_url=parsed.canonical_url,
                title=metadata.title,
                channel=metadata.channel,
                duration_sec=metadata.duration_sec,
                thumbnail_url=metadata.thumbnail_url,
                metadata_source=metadata.metadata_source,
                language=extraction.language,
                transcript_type=extraction.transcript_type,
                has_timestamps=extraction.has_timestamps,
                content_hash=content_hash,
                segments=extraction.segments,
                overwrite=overwrite,
            )

            msg = f"Successfully ingested '{video.title}' ({video.segment_count} segments)."
            self._update_job(
                job_id,
                status=IngestionStage.COMPLETED.value,
                progress_percent=100,
                video_id=str(video.id),
                stage_message=msg,
                mark_completed=True,
            )
            _emit(on_progress, IngestionStage.COMPLETED, 100, msg)
            return _build_outcome(
                video, extraction.segments, already_existed=already_existed
            )
        except VidScopeError as exc:
            self._update_job(
                job_id,
                status=IngestionStage.FAILED.value,
                progress_percent=100,
                stage_message="Ingestion failed",
                error_code=type(exc).__name__,
                error_message=str(exc),
                mark_completed=True,
            )
            _emit(on_progress, IngestionStage.FAILED, 100, str(exc))
            raise

    def ingest_uploaded_transcript(
        self,
        *,
        filename: str,
        raw_bytes: bytes,
        workspace_id: str | None = None,
        title: str | None = None,
        channel: str | None = None,
        youtube_url: str | None = None,
        language: str | None = None,
        overwrite: bool = False,
        on_progress: ProgressCallback | None = None,
    ) -> IngestionOutcome:
        """Ingest a fallback transcript file (.srt, .vtt, .txt, .json) into Neon Postgres."""
        job_id = self._start_job(
            source_type="uploaded_transcript",
            source_input=filename,
            workspace_id=workspace_id,
        )
        try:
            _emit(on_progress, IngestionStage.VALIDATING, 15, f"Parsing uploaded file '{filename}'...")
            parsed_url = (
                parse_youtube_url(youtube_url)
                if youtube_url and youtube_url.strip()
                else None
            )
            extraction = parse_uploaded_transcript(filename, raw_bytes)

            _emit(
                on_progress,
                IngestionStage.CLEANING_SEGMENTS,
                55,
                f"Cleaned {len(extraction.segments)} transcript segments...",
            )
            content_hash = _compute_content_hash(extraction.segments)

            resolved_title = (title or "").strip()
            resolved_channel = (channel or "").strip() or None
            resolved_duration: int | None = None
            thumbnail_url: str | None = None
            metadata_source = "manual_upload"

            if parsed_url is not None:
                source_key = f"yt:{parsed_url.video_id}"
                if not resolved_title or not resolved_channel:
                    _emit(
                        on_progress,
                        IngestionStage.FETCHING_METADATA,
                        70,
                        f"Retrieving optional metadata for linked YouTube ID '{parsed_url.video_id}'...",
                    )
                    try:
                        meta = fetch_video_metadata(
                            parsed_url,
                            http_timeout_seconds=self._settings.http_timeout_seconds,
                            ytdlp_timeout_seconds=self._settings.ytdlp_timeout_seconds,
                        )
                        resolved_title = resolved_title or meta.title
                        resolved_channel = resolved_channel or meta.channel
                        resolved_duration = meta.duration_sec
                        thumbnail_url = meta.thumbnail_url
                        metadata_source = f"manual_upload+{meta.metadata_source}"
                    except VidScopeError as exc:
                        logger.info(
                            "Linked URL metadata unavailable during fallback upload: %s",
                            exc,
                        )
            else:
                source_key = f"upload:{content_hash[:24]}"

            if not resolved_title:
                resolved_title = Path(filename).stem or "Uploaded Transcript"

            _emit(
                on_progress,
                IngestionStage.PERSISTING_DATABASE,
                90,
                "Storing fallback transcript in Neon PostgreSQL...",
            )
            video, already_existed = self._repository.upsert_video_with_segments(
                workspace_id=workspace_id,
                source_key=source_key,
                youtube_id=parsed_url.video_id if parsed_url else None,
                source_type="uploaded_transcript",
                url=youtube_url.strip() if youtube_url and youtube_url.strip() else None,
                canonical_url=parsed_url.canonical_url if parsed_url else None,
                title=resolved_title,
                channel=resolved_channel,
                duration_sec=resolved_duration,
                thumbnail_url=thumbnail_url,
                metadata_source=metadata_source,
                language=(language or "").strip() or extraction.language,
                transcript_type=extraction.transcript_type,
                has_timestamps=extraction.has_timestamps,
                content_hash=content_hash,
                segments=extraction.segments,
                overwrite=overwrite,
            )

            msg = f"Stored fallback transcript '{video.title}' ({video.segment_count} segments)."
            self._update_job(
                job_id,
                status=IngestionStage.COMPLETED.value,
                progress_percent=100,
                video_id=str(video.id),
                youtube_id=video.youtube_id,
                stage_message=msg,
                mark_completed=True,
            )
            _emit(on_progress, IngestionStage.COMPLETED, 100, msg)
            return _build_outcome(
                video, extraction.segments, already_existed=already_existed
            )
        except VidScopeError as exc:
            self._update_job(
                job_id,
                status=IngestionStage.FAILED.value,
                progress_percent=100,
                stage_message="Fallback ingestion failed",
                error_code=type(exc).__name__,
                error_message=str(exc),
                mark_completed=True,
            )
            _emit(on_progress, IngestionStage.FAILED, 100, str(exc))
            raise
