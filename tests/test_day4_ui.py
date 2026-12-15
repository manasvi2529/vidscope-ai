"""Streamlit AppTest tests for Day 4 Knowledge Graph and Research Reports tabs."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

from streamlit.testing.v1 import AppTest

from vidscope.answering.models import AnswerStatus, Citation, EvidenceStrength, SufficiencyState
from vidscope.core.config import Settings
from vidscope.db.repository import DatabaseHealth
from vidscope.knowledge.models import (
    ConfidenceLabel,
    GraphBuildSummary,
    GraphExplorationResult,
    KnowledgeEdgeDTO,
    KnowledgeEvidenceRecord,
    KnowledgeNodeDTO,
    NodeType,
    ProvenanceType,
)
from vidscope.reports.models import (
    BibliographyEntry,
    ReportClaim,
    ReportProvenance,
    ReportType,
    ResearchReport,
)


class FakeVideoRepo:
    def __init__(self, session_factory=None) -> None:
        self._ws = SimpleNamespace(id="ws-ui", name="Default Workspace", slug="default", is_default=True)
        self._videos = [
            SimpleNamespace(
                id="v1",
                workspace_id="ws-ui",
                source_key="youtube:aircAruvnKk",
                youtube_id="aircAruvnKk",
                source_type="youtube_url",
                canonical_url="https://www.youtube.com/watch?v=aircAruvnKk",
                title="Neural Networks Ch1",
                channel="3Blue1Brown",
                duration_sec=1140.0,
                language="en",
                transcript_type="manual",
                has_timestamps=True,
                status="completed",
                segment_count=20,
                created_at_iso="2026-12-10T00:00:00Z",
            ),
            SimpleNamespace(
                id="v2",
                workspace_id="ws-ui",
                source_key="youtube:IHZwWFHWa-w",
                youtube_id="IHZwWFHWa-w",
                source_type="youtube_url",
                canonical_url="https://www.youtube.com/watch?v=IHZwWFHWa-w",
                title="Gradient Descent Ch2",
                channel="3Blue1Brown",
                duration_sec=1233.0,
                language="en",
                transcript_type="manual",
                has_timestamps=True,
                status="completed",
                segment_count=25,
                created_at_iso="2026-12-10T00:00:00Z",
            ),
        ]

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
        return list(self._videos)

    def list_ingestion_jobs(self, *, limit: int = 20):
        return []

    def get_segments(self, video_id: str):
        return []

    def get_embedding_stats(self, *, workspace_id=None, video_id=None):
        return SimpleNamespace(total_segments=45, completed_segments=45, pending_segments=0, failed_segments=0)


class FakeKGRepository:
    def __init__(self, session_factory=None) -> None:
        ev = KnowledgeEvidenceRecord(
            workspace_id="ws-ui",
            video_id="v1",
            video_title="Neural Networks Ch1",
            segment_id=101,
            start_sec=45.0,
            end_sec=52.0,
            excerpt="Gradient descent updates weights to minimize cost.",
            evidence_type=ProvenanceType.EXPLICIT,
            youtube_id="aircAruvnKk",
            timestamp_url="https://youtu.be/aircAruvnKk?t=45",
            timestamp_label="00:45",
        )
        self._node_a = KnowledgeNodeDTO(
            id="n-1",
            workspace_id="ws-ui",
            canonical_key="gradient descent",
            canonical_name="Gradient Descent",
            node_type=NodeType.METHOD,
            description="Optimization algorithm minimizing the cost function.",
            surface_forms=["Gradient Descent"],
            supporting_video_ids=["v1"],
            supporting_video_titles=["Neural Networks Ch1"],
            evidence_count=1,
            evidence=[ev],
        )
        self._node_b = KnowledgeNodeDTO(
            id="n-2",
            workspace_id="ws-ui",
            canonical_key="cost function",
            canonical_name="Cost Function",
            node_type=NodeType.CONCEPT,
            description="Measures prediction error across weights.",
            surface_forms=["Cost Function"],
            supporting_video_ids=["v2"],
            supporting_video_titles=["Gradient Descent Ch2"],
            evidence_count=1,
            evidence=[ev],
        )
        self._edge = KnowledgeEdgeDTO(
            id="edge-1",
            workspace_id="ws-ui",
            source_node_id="n-1",
            source_name="Gradient Descent",
            source_type=NodeType.METHOD,
            target_node_id="n-2",
            target_name="Cost Function",
            target_type=NodeType.CONCEPT,
            relationship_type="minimizes",
            relationship_description="Gradient descent iteratively minimizes the cost function.",
            confidence_label=ConfidenceLabel.HIGH,
            extraction_method=ProvenanceType.EXPLICIT,
            evidence_count=1,
            evidence=[ev],
        )
        cit = Citation(
            citation_id="E1",
            video_id="v1",
            video_title="Neural Networks Ch1",
            youtube_video_id="aircAruvnKk",
            segment_id=101,
            start_sec=45.0,
            end_sec=52.0,
            cited_text="Gradient descent updates weights to minimize cost.",
            timestamp_url="https://youtu.be/aircAruvnKk?t=45",
            display_label="[Neural Networks Ch1 \u2014 00:45]",
        )
        self._saved_report = ResearchReport(
            report_id="rep-1",
            workspace_id="ws-ui",
            report_type=ReportType.MULTI_VIDEO_COMPARATIVE,
            title="Offline Cached Report",
            research_question="How does gradient descent work?",
            generated_at_iso="2026-12-10T10:00:00Z",
            selected_video_ids=["v1", "v2"],
            selected_video_titles=["Neural Networks Ch1", "Gradient Descent Ch2"],
            answer_status=AnswerStatus.ANSWERED,
            evidence_strength=EvidenceStrength.STRONG,
            sufficiency_state=SufficiencyState.SUFFICIENT,
            executive_summary="Explains cost minimization via negative gradient steps.",
            main_findings=[
                ReportClaim(
                    statement="Gradient descent lowers cost by adjusting weights.",
                    provenance=ReportProvenance.DIRECT,
                    citation_ids=["E1"],
                    citations=[cit],
                )
            ],
            bibliography=[
                BibliographyEntry(
                    citation_id="E1",
                    video_id="v1",
                    video_title="Neural Networks Ch1",
                    segment_id=101,
                    timestamp_label="00:45",
                    timestamp_url="https://youtu.be/aircAruvnKk?t=45",
                    excerpt="Gradient descent updates weights to minimize cost.",
                )
            ],
        )

    def get_checkpoint_stats(self, workspace_id: str, *, video_id=None):
        return {"total_segments": 45, "completed_segments": 45, "failed_segments": 0, "pending_segments": 0}

    def search_nodes(self, *, workspace_id: str, query="", node_type=None, video_id=None, limit=100):
        return [self._node_a, self._node_b]

    def get_shared_nodes(self, *, workspace_id: str, video_ids=None, min_videos=2):
        return [self._node_a]

    def get_unique_nodes_for_video(self, *, workspace_id: str, video_id: str):
        return [self._node_b]

    def get_node(self, *, workspace_id: str, node_id_or_name: str):
        return self._node_b if node_id_or_name == "n-2" else self._node_a

    def get_incident_edges(self, *, workspace_id: str, node_ids):
        return [self._edge]

    def get_nodes_by_ids(self, *, workspace_id: str, node_ids):
        return [n for n in (self._node_a, self._node_b) if n.id in set(node_ids)]

    def get_edge(self, *, workspace_id: str, edge_id: str):
        return self._edge

    def list_reports(self, *, workspace_id: str, limit: int = 25):
        return [
            {
                "id": "rep-1",
                "workspace_id": workspace_id,
                "report_type": "multi_video_comparative",
                "title": "Offline Cached Report",
                "research_question": "How does gradient descent work?",
                "report_payload_json": self._saved_report.to_json(),
                "created_at_iso": "2026-12-10T10:00:00Z",
            }
        ]


def test_streamlit_knowledge_graph_and_offline_report_tabs(monkeypatch) -> None:
    import streamlit as st

    st.cache_resource.clear()
    monkeypatch.setattr(
        "vidscope.core.config.get_settings",
        lambda: Settings(_env_file=None, database_url="postgresql://user:pass@localhost/db", google_api_key="test-key"),
    )
    monkeypatch.setattr("vidscope.db.session.create_db_engine", lambda settings=None, **kwargs: object())
    monkeypatch.setattr("vidscope.db.session.create_session_factory", lambda engine=None, **kwargs: lambda: None)
    monkeypatch.setattr("vidscope.db.repository.VideoRepository", FakeVideoRepo)
    monkeypatch.setattr("vidscope.ui.knowledge_graph_view.KnowledgeGraphRepository", FakeKGRepository)
    monkeypatch.setattr("vidscope.ui.reports_view.KnowledgeGraphRepository", FakeKGRepository)
    monkeypatch.setattr(
        "vidscope.ui.knowledge_graph_view._build_kg_builder",
        lambda **kwargs: SimpleNamespace(
            build=lambda **bkwargs: GraphBuildSummary(
                workspace_id="ws-ui",
                total_candidate_segments=0,
                processed_segments=0,
                skipped_cached_segments=45,
                failed_segments=0,
                nodes_created_or_updated=0,
                edges_created_or_updated=0,
                evidence_attached=0,
            )
        ),
    )

    try:
        app_path = Path(__file__).resolve().parent.parent / "app.py"
        at = AppTest.from_file(str(app_path), default_timeout=15)
        at.run()
        assert not at.exception

        # Launch Workspace and navigate to Knowledge Map
        at.button(key="landing_nav_launch").click().run()
        assert not at.exception
        at.button(key="nav_btn_knowledge").click().run()
        assert not at.exception

        # Trigger Knowledge Graph incremental build action (cached) & check subgraph rendering
        at.button(key="kg_build_button").click().run()
        assert not at.exception
        md_all = "\n".join(m.value for m in at.markdown)
        assert "Gradient Descent" in md_all
        assert "minimizes" in md_all

        # Navigate to Research Studio, load cached Research Report offline & confirm preview + download buttons render
        at.button(key="nav_btn_reports").click().run()
        assert not at.exception
        at.button(key="report_load_saved_button").click().run()
        assert not at.exception
        md_all = "\n".join(m.value for m in at.markdown)
        assert "Offline Cached Report" in md_all
        assert "Gradient descent lowers cost by adjusting weights." in md_all
    finally:
        st.cache_resource.clear()
