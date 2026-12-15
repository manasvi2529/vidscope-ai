"""Comprehensive Streamlit AppTest tests for VIDSCOPE AI's SaaS landing page, workspace shell, Evidence Trail, and upgraded views."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest
from streamlit.testing.v1 import AppTest

from vidscope.answering.models import (
    AnswerResponse,
    AnswerStatus,
    Citation,
    ComparisonPoint,
    EvidenceItem,
    EvidenceStrength,
    SufficiencyAssessment,
    SufficiencyState,
)
from vidscope.core.config import Settings
from vidscope.core.exceptions import ConfigurationError
from vidscope.db.repository import DatabaseHealth


class _MultiWorkspaceRepo:
    def __init__(self, session_factory=None) -> None:
        self._workspaces = [
            SimpleNamespace(id="ws-1", name="Default Workspace", slug="default", is_default=True),
            SimpleNamespace(id="ws-2", name="ML Lectures", slug="ml-lectures", is_default=False),
        ]
        self._videos = {
            "ws-1": [
                SimpleNamespace(
                    id="v1",
                    workspace_id="ws-1",
                    source_key="youtube:aircAruvnKk",
                    youtube_id="aircAruvnKk",
                    source_type="youtube_url",
                    canonical_url="https://www.youtube.com/watch?v=aircAruvnKk",
                    title="But what is a neural network?",
                    channel="3Blue1Brown",
                    duration_sec=1153,
                    language="en",
                    transcript_type="youtube",
                    has_timestamps=True,
                    status="completed",
                    segment_count=286,
                    created_at_iso="2026-12-10T00:00:00Z",
                    thumbnail_url=None,
                    error_message=None,
                ),
            ],
            "ws-2": [
                SimpleNamespace(
                    id="v2",
                    workspace_id="ws-2",
                    source_key="upload:lecture.srt",
                    youtube_id=None,
                    source_type="uploaded_srt",
                    canonical_url=None,
                    title="StatQuest Gradient Descent",
                    channel="StatQuest",
                    duration_sec=620,
                    language="en",
                    transcript_type="uploaded_srt",
                    has_timestamps=True,
                    status="failed",
                    segment_count=0,
                    created_at_iso="2026-12-11T00:00:00Z",
                    thumbnail_url=None,
                    error_message="Captions missing in upstream file.",
                ),
            ],
        }

    def verify_health(self):
        return DatabaseHealth(
            connected=True,
            database_name="vidscope_test",
            postgres_version="PostgreSQL 18.7",
            pgvector_installed=True,
            pgvector_version="0.8.7",
        )

    def list_workspaces(self):
        return list(self._workspaces)

    def get_or_create_default_workspace(self):
        return self._workspaces[0]

    def list_videos(self, *, workspace_id=None, limit=50):
        return list(self._videos.get(workspace_id or "ws-1", []))

    def list_ingestion_jobs(self, *, limit: int = 20):
        return []

    def get_segments(self, video_id: str):
        return []

    def get_embedding_stats(self, *, workspace_id=None, video_id=None):
        if workspace_id == "ws-2":
            return SimpleNamespace(total_segments=10, completed_segments=0, pending_segments=0, failed_segments=10)
        return SimpleNamespace(total_segments=286, completed_segments=286, pending_segments=0, failed_segments=0)


class _EmptyKGRepo:
    def __init__(self, session_factory=None) -> None:
        pass

    def get_checkpoint_stats(self, workspace_id: str, *, video_id=None):
        return {"total_segments": 286, "completed_segments": 0, "failed_segments": 0, "pending_segments": 286}

    def search_nodes(self, **kwargs):
        return []

    def get_shared_nodes(self, **kwargs):
        return []

    def list_reports(self, **kwargs):
        return []


def _patch_app(monkeypatch, repo_cls=_MultiWorkspaceRepo) -> None:
    import streamlit as st

    st.cache_resource.clear()
    monkeypatch.setattr(
        "vidscope.core.config.get_settings",
        lambda: Settings(_env_file=None, database_url="postgresql://u:p@localhost/db", google_api_key="AIzaFakeKey1234567890"),
    )
    monkeypatch.setattr("vidscope.db.session.create_db_engine", lambda settings=None, **kwargs: object())
    monkeypatch.setattr("vidscope.db.session.create_session_factory", lambda engine=None, **kwargs: lambda: None)
    monkeypatch.setattr("vidscope.db.repository.VideoRepository", repo_cls)
    monkeypatch.setattr("vidscope.ui.knowledge_graph_view.KnowledgeGraphRepository", _EmptyKGRepo)
    monkeypatch.setattr("vidscope.ui.reports_view.KnowledgeGraphRepository", _EmptyKGRepo)
    monkeypatch.setattr("app.KnowledgeGraphRepository", _EmptyKGRepo)


def test_landing_website_renders_hero_capabilities_saved_benchmarks_and_footer(monkeypatch) -> None:
    import streamlit as st

    _patch_app(monkeypatch)
    try:
        app_path = Path(__file__).resolve().parent.parent / "app.py"
        at = AppTest.from_file(str(app_path), default_timeout=15)
        at.run()
        assert not at.exception
        html_all = "\n".join(m.value for m in at.markdown)
        assert "Every video has a story." in html_all
        assert "Every claim has evidence." in html_all
        assert "ILLUSTRATIVE SAMPLE OUTPUT" in html_all
        assert "manasvi2529/vidscope-ai" in html_all
        assert "0.8039" in html_all  # Real saved Hybrid v2.0.0 MRR from eval/reports/day7_semantic_hybrid_summary.json
        assert "AIzaFakeKey1234567890" not in html_all

        # Switch interactive product preview scenario
        at.radio(key="landing_preview_mode").set_value("Insufficient-Evidence Abstention").run()
        assert not at.exception
        assert "ABSTENTION GUARDRAIL" in "\n".join(m.value for m in at.markdown)
    finally:
        st.cache_resource.clear()


def test_workspace_shell_home_library_isolation_explorer_and_evidence_trail(monkeypatch) -> None:
    import streamlit as st

    _patch_app(monkeypatch)
    ev1 = EvidenceItem(
        evidence_id="E1",
        segment_id=148,
        video_id="v1",
        workspace_id="ws-1",
        youtube_id="aircAruvnKk",
        video_title="But what is a neural network?",
        channel="3Blue1Brown",
        cleaned_text="Weights scale input neuron activations across layers.",
        start_sec=342.0,
        end_sec=350.0,
        score=0.0333,
        semantic_score=0.84,
        keyword_score=0.62,
        semantic_rank=1,
        keyword_rank=1,
        rrf_score=0.0333,
        match_source="hybrid",
        inclusion_reason="Hybrid retrieval",
        timestamp_label="05:42",
        timestamp_url="https://youtu.be/aircAruvnKk?t=342",
    )
    cit1 = Citation(
        citation_id="E1",
        video_id="v1",
        video_title="But what is a neural network?",
        youtube_video_id="aircAruvnKk",
        segment_id=148,
        start_sec=342.0,
        end_sec=350.0,
        cited_text=ev1.cleaned_text,
        timestamp_url=ev1.timestamp_url,
        display_label="[But what is a neural network? \u2014 05:42]",
    )

    class _FakeAnswerEngine:
        def __init__(self) -> None:
            self.modes_seen = []

        def answer(self, question: str, *, workspace_id: str, selected_video_ids=None, max_segments=None, mode=None):
            self.modes_seen.append(mode)
            return AnswerResponse(
                question=question,
                answer_text="Weights scale layer activations before bias addition [E1].",
                answer_status=AnswerStatus.ANSWERED,
                evidence_strength=EvidenceStrength.STRONG,
                sufficiency=SufficiencyAssessment(
                    strength=EvidenceStrength.STRONG,
                    qualifying_segment_count=1,
                    total_retrieved_count=1,
                    contributing_video_count=1,
                    selected_video_count=1,
                    top_semantic_score=0.84,
                    top_keyword_score=0.62,
                    top_rrf_score=0.0333,
                    is_sufficient=True,
                    sufficiency_state=SufficiencyState.SUFFICIENT,
                    rationale="Direct transcript support in 1/1 video.",
                ),
                key_points=[
                    ComparisonPoint(
                        statement="Layer activations depend on weight scaling [E1].",
                        citation_ids=["E1"],
                        citations=[cit1],
                        video_ids=["v1"],
                    )
                ],
                citations=[cit1],
                contributing_videos=["But what is a neural network?"],
                non_contributing_videos=[],
                limitations=[],
                evidence_count=1,
                evidence_items=[ev1],
            )

    fake_engine = _FakeAnswerEngine()
    monkeypatch.setattr(
        "vidscope.ui.research_view._build_services",
        lambda **kwargs: (fake_engine, SimpleNamespace(), SimpleNamespace()),
    )

    try:
        app_path = Path(__file__).resolve().parent.parent / "app.py"
        at = AppTest.from_file(str(app_path), default_timeout=15)
        at.run()
        # Launch to Intelligence Home
        at.button(key="landing_nav_launch").click().run()
        assert not at.exception
        home_md = "\n".join(m.value for m in at.markdown)
        assert "Intelligence Home" in home_md
        assert any(m.value == "286 / 286" for m in at.metric)

        # Navigate to Video Library and verify ws-1 video renders, then switch workspace to ws-2 (isolation check)
        at.button(key="nav_btn_library").click().run()
        assert not at.exception
        lib_md = "\n".join(m.value for m in at.markdown)
        assert "But what is a neural network?" in lib_md
        assert "StatQuest Gradient Descent" not in lib_md

        at.selectbox(key="shell_workspace_select").set_value("ws-2").run()
        assert not at.exception
        lib_ws2_md = "\n".join(m.value for m in at.markdown)
        assert "StatQuest Gradient Descent" in lib_ws2_md
        assert any("Captions missing in upstream file." in err.value for err in at.error)

        # Switch back to ws-1, investigate via Evidence Explorer, verify mode selection & Evidence Trail
        at.selectbox(key="shell_workspace_select").set_value("ws-1").run()
        at.button(key="nav_btn_explorer").click().run()
        at.selectbox(key="explorer_retrieval_mode").set_value("Semantic (pgvector)").run()
        at.text_area(key="research_question_input").set_value("How do weights work?")
        at.button(key="research_ask_button").click().run()
        assert not at.exception
        assert fake_engine.modes_seen[-1].value == "semantic"
        exp_md = "\n".join(m.value for m in at.markdown)
        assert "Layer activations depend on weight scaling" in exp_md
        assert "seg #148" in exp_md

        # Navigate to dedicated Evidence Trail page and verify finding & timestamp traceability persist
        at.button(key="nav_btn_trail").click().run()
        assert not at.exception
        trail_md = "\n".join(m.value for m in at.markdown)
        assert "How do weights work?" in trail_md
        assert "Human-Review Requirements" in trail_md
    finally:
        st.cache_resource.clear()


def test_workspace_handles_configuration_error_gracefully_with_back_to_website(monkeypatch) -> None:
    import streamlit as st

    def _missing_cfg():
        raise ConfigurationError("Database connection string is not configured.", hint="Set DATABASE_URL.")

    st.cache_resource.clear()
    monkeypatch.setattr("vidscope.core.config.get_settings", _missing_cfg)
    try:
        app_path = Path(__file__).resolve().parent.parent / "app.py"
        at = AppTest.from_file(str(app_path), default_timeout=15)
        at.run()
        assert not at.exception
        # Landing page still loads cleanly even when DB env is unconfigured
        assert "Every video has a story." in "\n".join(m.value for m in at.markdown)
        # Clicking Launch Workspace surfaces actionable error without traceback
        at.button(key="landing_nav_launch").click().run()
        assert not at.exception
        assert any("Database connection string is not configured." in e.value for e in at.error)
    finally:
        st.cache_resource.clear()
