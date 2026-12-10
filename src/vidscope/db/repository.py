"""Repository layer for workspaces, videos, transcript segments, and ingestion jobs."""

from __future__ import annotations

import uuid
from dataclasses import dataclass
from datetime import datetime, timezone

from sqlalchemy import delete, select, text
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session, sessionmaker

from vidscope.core.exceptions import StorageError
from vidscope.db.models import IngestionJob, TranscriptSegment, Video, Workspace
from vidscope.db.session import session_scope
from vidscope.ingestion.models import TranscriptSegmentData


@dataclass(frozen=True, slots=True)
class DatabaseHealth:
    """Credential-free PostgreSQL and pgvector health summary."""

    connected: bool
    database_name: str | None
    postgres_version: str | None
    pgvector_installed: bool
    pgvector_version: str | None
    error: str | None = None


@dataclass(frozen=True, slots=True)
class WorkspaceSummary:
    """Lightweight workspace representation."""

    id: str
    name: str
    slug: str
    is_default: bool


@dataclass(frozen=True, slots=True)
class VideoSummary:
    """Lightweight video summary returned for library listing."""

    id: str
    workspace_id: str
    source_key: str
    youtube_id: str | None
    source_type: str
    canonical_url: str | None
    title: str
    channel: str | None
    duration_sec: int | None
    language: str | None
    transcript_type: str
    has_timestamps: bool
    status: str
    segment_count: int
    created_at_iso: str


@dataclass(frozen=True, slots=True)
class IngestionJobSummary:
    """Lightweight ingestion job record for UI and diagnostics."""

    id: str
    source_type: str
    source_input: str
    youtube_id: str | None
    status: str
    progress_percent: int
    stage_message: str | None
    error_code: str | None
    error_message: str | None
    started_at_iso: str
    completed_at_iso: str | None


class VideoRepository:
    """Encapsulates all relational persistence operations for VIDSCOPE AI."""

    def __init__(self, session_factory: sessionmaker[Session]) -> None:
        self._session_factory = session_factory

    def verify_health(self) -> DatabaseHealth:
        """Verify live PostgreSQL connectivity and `pgvector` extension availability."""
        try:
            with self._session_factory() as session:
                row = session.execute(
                    text(
                        """
                        SELECT
                            current_database() AS db_name,
                            version() AS pg_version,
                            (SELECT extversion FROM pg_extension WHERE extname = 'vector' LIMIT 1) AS vector_version
                        """
                    )
                ).mappings().one()
            vec_ver = row["vector_version"]
            return DatabaseHealth(
                connected=True,
                database_name=row["db_name"],
                postgres_version=row["pg_version"],
                pgvector_installed=vec_ver is not None,
                pgvector_version=vec_ver,
            )
        except SQLAlchemyError as exc:
            return DatabaseHealth(
                connected=False,
                database_name=None,
                postgres_version=None,
                pgvector_installed=False,
                pgvector_version=None,
                error=type(exc).__name__,
            )

    def get_or_create_default_workspace(self) -> WorkspaceSummary:
        """Return the default workspace, creating it if absent."""
        try:
            with session_scope(self._session_factory) as session:
                ws = session.execute(
                    select(Workspace).where(Workspace.slug == "default")
                ).scalar_one_or_none()
                if ws is None:
                    ws = Workspace(
                        name="Default Workspace",
                        slug="default",
                        description="Default VIDSCOPE AI workspace",
                        is_default=True,
                    )
                    session.add(ws)
                    session.flush()
                return WorkspaceSummary(
                    id=str(ws.id),
                    name=ws.name,
                    slug=ws.slug,
                    is_default=ws.is_default,
                )
        except SQLAlchemyError as exc:
            raise StorageError(
                f"Failed to resolve default workspace: {type(exc).__name__}"
            ) from exc

    def _resolve_workspace_uuid(self, workspace_id: str | None) -> uuid.UUID:
        if workspace_id is not None:
            return uuid.UUID(workspace_id)
        return uuid.UUID(self.get_or_create_default_workspace().id)

    def list_workspaces(self) -> list[WorkspaceSummary]:
        """List all workspaces ordered with default first."""
        try:
            with self._session_factory() as session:
                rows = session.execute(
                    select(Workspace).order_by(
                        Workspace.is_default.desc(), Workspace.created_at.asc()
                    )
                ).scalars().all()
                return [
                    WorkspaceSummary(
                        id=str(ws.id),
                        name=ws.name,
                        slug=ws.slug,
                        is_default=ws.is_default,
                    )
                    for ws in rows
                ]
        except SQLAlchemyError as exc:
            raise StorageError(f"Failed to list workspaces: {type(exc).__name__}") from exc

    def create_ingestion_job(
        self,
        *,
        source_type: str,
        source_input: str,
        workspace_id: str | None = None,
        youtube_id: str | None = None,
    ) -> str:
        """Create a pending ingestion job row and return its UUID string."""
        try:
            ws_uuid = self._resolve_workspace_uuid(workspace_id)
            with session_scope(self._session_factory) as session:
                job = IngestionJob(
                    workspace_id=ws_uuid,
                    source_type=source_type,
                    source_input=source_input,
                    youtube_id=youtube_id,
                    status="pending",
                    progress_percent=0,
                )
                session.add(job)
                session.flush()
                return str(job.id)
        except (ValueError, SQLAlchemyError) as exc:
            raise StorageError(
                f"Failed to create ingestion job: {type(exc).__name__}"
            ) from exc

    def update_ingestion_job(
        self,
        job_id: str,
        *,
        status: str,
        progress_percent: int,
        stage_message: str | None = None,
        video_id: str | None = None,
        youtube_id: str | None = None,
        error_code: str | None = None,
        error_message: str | None = None,
        mark_completed: bool = False,
    ) -> None:
        """Update status and progress metadata on an existing ingestion job."""
        try:
            job_uuid = uuid.UUID(job_id)
            with session_scope(self._session_factory) as session:
                job = session.get(IngestionJob, job_uuid)
                if job is None:
                    return
                job.status = status
                job.progress_percent = progress_percent
                if stage_message is not None:
                    job.stage_message = stage_message
                if video_id is not None:
                    job.video_id = uuid.UUID(video_id)
                if youtube_id is not None:
                    job.youtube_id = youtube_id
                if error_code is not None:
                    job.error_code = error_code
                if error_message is not None:
                    job.error_message = error_message
                if mark_completed:
                    job.completed_at = datetime.now(timezone.utc)
        except (ValueError, SQLAlchemyError) as exc:
            raise StorageError(
                f"Failed to update ingestion job '{job_id}': {type(exc).__name__}"
            ) from exc

    def list_ingestion_jobs(self, *, limit: int = 30) -> list[IngestionJobSummary]:
        """List recent ingestion job audit entries ordered newest first."""
        try:
            with self._session_factory() as session:
                stmt = (
                    select(IngestionJob)
                    .order_by(IngestionJob.created_at.desc())
                    .limit(limit)
                )
                rows = session.execute(stmt).scalars().all()
                return [
                    IngestionJobSummary(
                        id=str(job.id),
                        source_type=job.source_type,
                        source_input=job.source_input,
                        youtube_id=job.youtube_id,
                        status=job.status,
                        progress_percent=job.progress_percent,
                        stage_message=job.stage_message,
                        error_code=job.error_code,
                        error_message=job.error_message,
                        started_at_iso=job.started_at.isoformat(),
                        completed_at_iso=(
                            job.completed_at.isoformat() if job.completed_at else None
                        ),
                    )
                    for job in rows
                ]
        except SQLAlchemyError as exc:
            raise StorageError(
                f"Failed to list ingestion jobs: {type(exc).__name__}"
            ) from exc

    def get_by_source_key(
        self, source_key: str, *, workspace_id: str | None = None
    ) -> Video | None:
        """Look up an existing ingested video by workspace and unique source_key."""
        try:
            ws_uuid = self._resolve_workspace_uuid(workspace_id)
            with self._session_factory() as session:
                stmt = select(Video).where(
                    Video.workspace_id == ws_uuid,
                    Video.source_key == source_key,
                )
                return session.execute(stmt).scalar_one_or_none()
        except (ValueError, SQLAlchemyError) as exc:
            raise StorageError(
                f"Failed to query video '{source_key}': {type(exc).__name__}"
            ) from exc

    def upsert_video_with_segments(
        self,
        *,
        source_key: str,
        youtube_id: str | None,
        source_type: str,
        url: str | None,
        canonical_url: str | None,
        title: str,
        channel: str | None,
        duration_sec: int | None,
        thumbnail_url: str | None,
        metadata_source: str | None,
        language: str | None,
        transcript_type: str,
        has_timestamps: bool,
        content_hash: str,
        segments: list[TranscriptSegmentData],
        workspace_id: str | None = None,
        overwrite: bool = False,
    ) -> tuple[Video, bool]:
        """Insert or update a Video and its TranscriptSegments transactionally."""
        try:
            ws_uuid = self._resolve_workspace_uuid(workspace_id)
            with session_scope(self._session_factory) as session:
                existing = session.execute(
                    select(Video).where(
                        Video.workspace_id == ws_uuid,
                        Video.source_key == source_key,
                    )
                ).scalar_one_or_none()

                if existing is not None and not overwrite:
                    _ = existing.id
                    return existing, True

                if existing is not None:
                    session.execute(
                        delete(TranscriptSegment).where(
                            TranscriptSegment.video_id == existing.id
                        )
                    )
                    video = existing
                    video.youtube_id = youtube_id
                    video.source_type = source_type
                    video.url = url
                    video.canonical_url = canonical_url
                    video.title = title
                    video.channel = channel
                    video.duration_sec = duration_sec
                    video.thumbnail_url = thumbnail_url
                    video.metadata_source = metadata_source
                    video.language = language
                    video.transcript_type = transcript_type
                    video.has_timestamps = has_timestamps
                    video.content_hash = content_hash
                    video.status = "completed"
                    video.error_message = None
                    video.segment_count = len(segments)
                    already_existed = True
                else:
                    video = Video(
                        workspace_id=ws_uuid,
                        source_key=source_key,
                        youtube_id=youtube_id,
                        source_type=source_type,
                        url=url,
                        canonical_url=canonical_url,
                        title=title,
                        channel=channel,
                        duration_sec=duration_sec,
                        thumbnail_url=thumbnail_url,
                        metadata_source=metadata_source,
                        language=language,
                        transcript_type=transcript_type,
                        has_timestamps=has_timestamps,
                        content_hash=content_hash,
                        status="completed",
                        error_message=None,
                        segment_count=len(segments),
                    )
                    session.add(video)
                    session.flush()
                    already_existed = False

                segment_rows = [
                    TranscriptSegment(
                        video_id=video.id,
                        seq_idx=seg.seq_idx,
                        start_sec=seg.start_sec,
                        duration_sec=seg.duration_sec,
                        end_sec=seg.end_sec,
                        raw_text=seg.raw_text,
                        cleaned_text=seg.cleaned_text,
                    )
                    for seg in segments
                ]
                session.add_all(segment_rows)
                session.flush()
                return video, already_existed
        except (ValueError, SQLAlchemyError) as exc:
            raise StorageError(
                f"Failed to store video '{title}' in PostgreSQL: {type(exc).__name__}"
            ) from exc

    def list_videos(
        self, *, workspace_id: str | None = None, limit: int = 50
    ) -> list[VideoSummary]:
        """List stored videos ordered newest first."""
        try:
            with self._session_factory() as session:
                stmt = select(Video).order_by(Video.created_at.desc()).limit(limit)
                if workspace_id is not None:
                    stmt = stmt.where(Video.workspace_id == uuid.UUID(workspace_id))
                rows = session.execute(stmt).scalars().all()
                return [
                    VideoSummary(
                        id=str(row.id),
                        workspace_id=str(row.workspace_id),
                        source_key=row.source_key,
                        youtube_id=row.youtube_id,
                        source_type=row.source_type,
                        canonical_url=row.canonical_url,
                        title=row.title,
                        channel=row.channel,
                        duration_sec=row.duration_sec,
                        language=row.language,
                        transcript_type=row.transcript_type,
                        has_timestamps=row.has_timestamps,
                        status=row.status,
                        segment_count=row.segment_count,
                        created_at_iso=row.created_at.isoformat(),
                    )
                    for row in rows
                ]
        except (ValueError, SQLAlchemyError) as exc:
            raise StorageError(f"Failed to list videos: {type(exc).__name__}") from exc

    def get_segments(self, video_db_id: str) -> list[TranscriptSegmentData]:
        """Fetch ordered timestamped transcript segments for a stored video UUID."""
        try:
            parsed_uuid = uuid.UUID(video_db_id)
            with self._session_factory() as session:
                stmt = (
                    select(TranscriptSegment)
                    .where(TranscriptSegment.video_id == parsed_uuid)
                    .order_by(TranscriptSegment.seq_idx.asc())
                )
                rows = session.execute(stmt).scalars().all()
                return [
                    TranscriptSegmentData(
                        seq_idx=row.seq_idx,
                        start_sec=row.start_sec,
                        duration_sec=row.duration_sec,
                        end_sec=row.end_sec,
                        raw_text=row.raw_text,
                        cleaned_text=row.cleaned_text,
                    )
                    for row in rows
                ]
        except (ValueError, SQLAlchemyError) as exc:
            raise StorageError(
                f"Failed to fetch segments for video '{video_db_id}': {type(exc).__name__}"
            ) from exc

    def delete_video(self, video_db_id: str) -> bool:
        """Delete a video and cascade-delete all its transcript segments."""
        try:
            parsed_uuid = uuid.UUID(video_db_id)
            with session_scope(self._session_factory) as session:
                result = session.execute(delete(Video).where(Video.id == parsed_uuid))
                return (result.rowcount or 0) > 0
        except (ValueError, SQLAlchemyError) as exc:
            raise StorageError(
                f"Failed to delete video '{video_db_id}': {type(exc).__name__}"
            ) from exc
