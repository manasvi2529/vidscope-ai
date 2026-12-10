"""Live integration tests against Neon PostgreSQL + pgvector and a real accessible YouTube video."""

from __future__ import annotations

import uuid

import pytest

from vidscope.core.config import Settings
from vidscope.db.repository import VideoRepository
from vidscope.db.session import create_db_engine, create_session_factory
from vidscope.ingestion.pipeline import IngestionPipeline

# Public educational video ("But what is a neural network? | Deep learning chapter 1" - 3Blue1Brown)
REAL_ACCESSIBLE_TEST_VIDEO = "https://www.youtube.com/watch?v=aircAruvnKk"


def _require_db_settings() -> Settings:
    settings = Settings()
    if settings.database_url is None and settings.database_url_unpooled is None:
        pytest.skip("DATABASE_URL not configured in .env or environment")
    return settings


@pytest.mark.integration
def test_neon_postgres_and_pgvector_health() -> None:
    settings = _require_db_settings()
    engine = create_db_engine(settings, unpooled=False)
    try:
        repo = VideoRepository(create_session_factory(engine))
        health = repo.verify_health()

        assert health.connected is True
        assert health.pgvector_installed is True
        assert health.pgvector_version is not None
        default_ws = repo.get_or_create_default_workspace()
        assert default_ws.slug == "default"
    finally:
        engine.dispose()


@pytest.mark.integration
def test_real_youtube_video_ingestion_and_roundtrip_storage() -> None:
    settings = _require_db_settings()
    engine = create_db_engine(settings, unpooled=False)
    repo = VideoRepository(create_session_factory(engine))
    pipeline = IngestionPipeline(repository=repo, settings=settings)

    ws = repo.create_workspace(
        name="Temp Day1 Live Ingest",
        slug=f"day1-live-{uuid.uuid4().hex[:8]}",
    )
    try:
        outcome = pipeline.ingest_youtube_url(
            REAL_ACCESSIBLE_TEST_VIDEO,
            workspace_id=ws.id,
            overwrite=True,
        )
        assert outcome.youtube_id == "aircAruvnKk"
        assert outcome.title
        assert outcome.channel
        assert outcome.segment_count > 10
        assert outcome.has_timestamps is True
        assert outcome.segments[0].start_sec is not None
        assert outcome.segments[0].cleaned_text

        persisted_segments = repo.get_segments(outcome.video_db_id)
        assert len(persisted_segments) == outcome.segment_count
        assert persisted_segments[0].cleaned_text == outcome.segments[0].cleaned_text

        jobs = repo.list_ingestion_jobs(limit=5)
        assert any(j.youtube_id == "aircAruvnKk" and j.status == "completed" for j in jobs)

        # Duplicate video test against real Neon DB (overwrite=False returns existing row)
        dup_outcome = pipeline.ingest_youtube_url(
            "https://youtu.be/aircAruvnKk",
            workspace_id=ws.id,
            overwrite=False,
        )
        assert dup_outcome.already_existed is True
        assert dup_outcome.video_db_id == outcome.video_db_id
        assert dup_outcome.segment_count == outcome.segment_count
    finally:
        repo.delete_workspace(ws.id)
        engine.dispose()


@pytest.mark.integration
def test_fallback_srt_upload_persistence_roundtrip() -> None:
    settings = _require_db_settings()
    engine = create_db_engine(settings, unpooled=False)
    repo = VideoRepository(create_session_factory(engine))
    pipeline = IngestionPipeline(repository=repo, settings=settings)

    srt_bytes = (
        "1\n00:00:01,500 --> 00:00:04,000\nDay 1 integration test cue.\n"
    ).encode("utf-8")
    created_id: str | None = None
    try:
        outcome = pipeline.ingest_uploaded_transcript(
            filename="integration_check.srt",
            raw_bytes=srt_bytes,
            title="Integration SRT Test",
            language="en",
            overwrite=True,
        )
        created_id = outcome.video_db_id
        segments = repo.get_segments(created_id)
        assert len(segments) == 1
        assert segments[0].start_sec == 1.5
        assert segments[0].end_sec == 4.0
        assert segments[0].cleaned_text == "Day 1 integration test cue."
    finally:
        if created_id:
            repo.delete_video(created_id)
        engine.dispose()
