"""Day 8 production-readiness, upload bounds, readiness probe, and Streamlit Evaluation tab tests."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest
from streamlit.testing.v1 import AppTest

from vidscope.core.config import Settings
from vidscope.core.exceptions import TranscriptParseError
from vidscope.core.health import check_runtime_readiness
from vidscope.db.repository import DatabaseHealth
from vidscope.ingestion.fallback import MAX_UPLOAD_BYTES, parse_uploaded_transcript


def test_parse_uploaded_transcript_rejects_oversized_and_sanitizes_paths() -> None:
    oversized = b"a" * (MAX_UPLOAD_BYTES + 1)
    with pytest.raises(TranscriptParseError, match="exceeds maximum allowed size"):
        parse_uploaded_transcript("../../secret/transcript.txt", oversized)

    with pytest.raises(TranscriptParseError, match="filename is missing"):
        parse_uploaded_transcript("   ", b"hello")

    # Traversal prefix stripped safely while valid extension parses
    parsed = parse_uploaded_transcript("../../nested/sample.txt", b"[00:05] Hello from segment one.")
    assert len(parsed.segments) == 1
    assert parsed.segments[0].start_sec == pytest.approx(5.0)


def test_runtime_readiness_check_offline_never_leaks_secrets() -> None:
    fake_settings = Settings(
        _env_file=None,
        database_url="postgresql://user:UltraSecretPass999@ep-test.neon.tech/neondb?sslmode=require",
        google_api_key="AIzaFakeKeyDoNotLeak1234567890",
    )
    status = check_runtime_readiness(fake_settings, verify_db=False)
    assert status.ready is True
    assert status.database_url_configured is True
    assert status.google_api_key_configured is True
    assert status.database_connected is None
    assert "vidscope_gold_v2.json" in status.datasets_present

    serialized = str(status)
    assert "UltraSecretPass999" not in serialized
    assert "AIzaFakeKeyDoNotLeak" not in serialized


def test_streamlit_app_renders_evaluation_tab_offline(monkeypatch) -> None:
    import streamlit as st

    class _MinRepo:
        def __init__(self, session_factory=None) -> None:
            self._ws = SimpleNamespace(id="ws-1", name="Default Workspace", slug="default", is_default=True)

        def verify_health(self):
            return DatabaseHealth(
                connected=True,
                database_name="vidscope_test",
                postgres_version="PostgreSQL 18.7",
                pgvector_installed=True,
                pgvector_version="0.8.7",
            )

        def list_workspaces(self):
            return [self._ws]

        def get_or_create_default_workspace(self):
            return self._ws

        def list_videos(self, *, workspace_id=None, limit=50):
            return []

        def list_ingestion_jobs(self, *, limit: int = 20):
            return []

        def get_segments(self, video_id: str):
            return []

        def get_embedding_stats(self, *, workspace_id=None, video_id=None):
            return SimpleNamespace(total_segments=0, completed_segments=0, pending_segments=0, failed_segments=0)

    class _MinKGRepo:
        def __init__(self, session_factory=None) -> None:
            pass

        def get_checkpoint_stats(self, workspace_id: str, *, video_id=None):
            return {"total_segments": 0, "completed_segments": 0, "failed_segments": 0, "pending_segments": 0}

        def search_nodes(self, **kwargs):
            return []

        def get_shared_nodes(self, **kwargs):
            return []

        def list_reports(self, **kwargs):
            return []

    st.cache_resource.clear()
    monkeypatch.setattr(
        "vidscope.core.config.get_settings",
        lambda: Settings(_env_file=None, database_url="postgresql://u:p@localhost/db", google_api_key="test"),
    )
    monkeypatch.setattr("vidscope.db.session.create_db_engine", lambda settings=None, **kwargs: object())
    monkeypatch.setattr("vidscope.db.session.create_session_factory", lambda engine=None, **kwargs: lambda: None)
    monkeypatch.setattr("vidscope.db.repository.VideoRepository", _MinRepo)
    monkeypatch.setattr("vidscope.ui.knowledge_graph_view.KnowledgeGraphRepository", _MinKGRepo)
    monkeypatch.setattr("vidscope.ui.reports_view.KnowledgeGraphRepository", _MinKGRepo)

    try:
        app_path = Path(__file__).resolve().parent.parent / "app.py"
        at = AppTest.from_file(str(app_path), default_timeout=15)
        at.run()
        assert not at.exception
        # Landing page renders first; navigate via Open Full Evaluation Center CTA
        at.button(key="landing_bench_open").click().run()
        assert not at.exception
        subheaders = "\n".join(s.value for s in at.subheader)
        assert "Evaluation & Benchmarks" in subheaders
        # Evaluation Benchmarks tab selectbox renders saved Day 6/Day 7 summaries cleanly
        select_labels = [sb.label for sb in at.selectbox]
        assert "Benchmark Summary" in select_labels
    finally:
        st.cache_resource.clear()
