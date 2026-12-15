"""Streamlit AppTest tests for the Day 3 Research Intelligence interface."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

from streamlit.testing.v1 import AppTest

from vidscope.answering.models import (
    AnswerResponse,
    AnswerStatus,
    Citation,
    ComparisonPoint,
    ComparisonResponse,
    ContradictionCandidate,
    ContradictionLabel,
    ContradictionReport,
    EvidenceItem,
    EvidenceStrength,
    ReviewStatus,
    SufficiencyAssessment,
)
from vidscope.core.config import Settings
from vidscope.db.repository import DatabaseHealth


class MockResearchRepository:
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
        return SimpleNamespace(
            total_segments=45,
            completed_segments=45,
            pending_segments=0,
            failed_segments=0,
        )


def _sample_evidence(ev_id: str, vid: str, title: str, yt: str, seg_id: int, sec: float, text: str) -> EvidenceItem:
    return EvidenceItem(
        evidence_id=ev_id,
        segment_id=seg_id,
        video_id=vid,
        workspace_id="ws-ui",
        youtube_id=yt,
        video_title=title,
        channel="3Blue1Brown",
        cleaned_text=text,
        start_sec=sec,
        end_sec=sec + 8.0,
        score=0.032,
        semantic_score=0.81,
        keyword_score=0.40,
        semantic_rank=1,
        keyword_rank=1,
        rrf_score=0.032,
        match_source="hybrid",
        inclusion_reason="Hybrid retrieval: semantic #1 (cosine 0.810), keyword #1 (FTS 0.400)",
        timestamp_label=f"00:{int(sec):02d}",
        timestamp_url=f"https://youtu.be/{yt}?t={int(sec)}",
    )


def _sample_citation(ev: EvidenceItem) -> Citation:
    return Citation(
        citation_id=ev.evidence_id,
        video_id=ev.video_id,
        video_title=ev.video_title,
        youtube_video_id=ev.youtube_id,
        segment_id=ev.segment_id,
        start_sec=ev.start_sec,
        end_sec=ev.end_sec,
        cited_text=ev.cleaned_text,
        timestamp_url=ev.timestamp_url,
        display_label=f"[{ev.video_title} \u2014 {ev.timestamp_label}]",
    )


class FakeAnswerEngine:
    def answer(self, question: str, *, workspace_id: str, selected_video_ids=None, max_segments=None):
        ev1 = _sample_evidence("E1", "v1", "Neural Networks Ch1", "aircAruvnKk", 10, 15.0, "Weights scale input activations.")
        cit1 = _sample_citation(ev1)
        return AnswerResponse(
            question=question,
            answer_text="Weights scale neuron activations across connected layers [E1].",
            answer_status=AnswerStatus.ANSWERED,
            evidence_strength=EvidenceStrength.STRONG,
            sufficiency=SufficiencyAssessment(
                strength=EvidenceStrength.STRONG,
                qualifying_segment_count=3,
                total_retrieved_count=3,
                contributing_video_count=1,
                selected_video_count=2,
                top_semantic_score=0.81,
                top_keyword_score=0.40,
                top_rrf_score=0.032,
                is_sufficient=True,
            ),
            key_points=[
                ComparisonPoint(
                    statement="Neuron activations depend on weighted layer sums.",
                    citation_ids=["E1"],
                    citations=[cit1],
                    video_ids=["v1"],
                )
            ],
            citations=[cit1],
            citations_by_video={"v1": [cit1]},
            contributing_videos=["Neural Networks Ch1"],
            non_contributing_videos=["Gradient Descent Ch2"],
            limitations=[],
            evidence_count=1,
            evidence_items=[ev1],
        )


class FakeComparisonService:
    def compare(self, topic_or_question: str, *, workspace_id: str, selected_video_ids=None, max_segments=None):
        ev1 = _sample_evidence("E1", "v1", "Neural Networks Ch1", "aircAruvnKk", 10, 15.0, "Activations depend on weighted sums.")
        ev2 = _sample_evidence("E2", "v2", "Gradient Descent Ch2", "IHZwWFHWa-w", 20, 42.0, "Negative gradient lowers the cost.")
        c1, c2 = _sample_citation(ev1), _sample_citation(ev2)
        return ComparisonResponse(
            topic_or_question=topic_or_question,
            answer_status=AnswerStatus.ANSWERED,
            evidence_strength=EvidenceStrength.STRONG,
            common_points=[
                ComparisonPoint(
                    statement="Both focus on parameterized weights driving network behavior.",
                    citation_ids=["E1", "E2"],
                    citations=[c1, c2],
                    video_ids=["v1", "v2"],
                )
            ],
            differences=[
                ComparisonPoint(
                    statement="Chapter 1 covers layer architecture while Chapter 2 focuses on optimization.",
                    citation_ids=["E1", "E2"],
                    citations=[c1, c2],
                    video_ids=["v1", "v2"],
                )
            ],
            unique_claims={
                "Gradient Descent Ch2": [
                    ComparisonPoint(
                        statement="Stepping down the negative gradient reduces cost.",
                        citation_ids=["E2"],
                        citations=[c2],
                        video_ids=["v2"],
                    )
                ]
            },
            unresolved_questions=[],
            contributing_videos=["Neural Networks Ch1", "Gradient Descent Ch2"],
            non_contributing_videos=[],
            limitations=[],
            evidence_items=[ev1, ev2],
        )


class FakeContradictionDetector:
    def detect(self, topic_or_question: str, *, workspace_id: str, selected_video_ids=None, max_segments=None):
        ev1 = _sample_evidence("E1", "v1", "Neural Networks Ch1", "aircAruvnKk", 10, 15.0, "Random weights initially perform poorly.")
        ev2 = _sample_evidence("E2", "v2", "Gradient Descent Ch2", "IHZwWFHWa-w", 20, 42.0, "Gradient updates gradually improve performance.")
        c1, c2 = _sample_citation(ev1), _sample_citation(ev2)
        return ContradictionReport(
            topic_or_question=topic_or_question,
            status=AnswerStatus.ANSWERED,
            evidence_strength=EvidenceStrength.MODERATE,
            candidates=[
                ContradictionCandidate(
                    candidate_id="cand_10_20",
                    claim_a="Initial random weights yield poor accuracy.",
                    claim_b="Trained gradient updates improve accuracy over iterations.",
                    video_id_a="v1",
                    video_id_b="v2",
                    source_video_a="Neural Networks Ch1",
                    source_video_b="Gradient Descent Ch2",
                    start_sec_a=15.0,
                    end_sec_a=23.0,
                    start_sec_b=42.0,
                    end_sec_b=50.0,
                    timestamp_url_a=ev1.timestamp_url,
                    timestamp_url_b=ev2.timestamp_url,
                    excerpt_a=ev1.cleaned_text,
                    excerpt_b=ev2.cleaned_text,
                    citation_a=c1,
                    citation_b=c2,
                    conflict_explanation="Describes before-training vs after-training stages, not an actual conflict.",
                    label=ContradictionLabel.DIFFERENT_CONTEXT,
                    review_status=ReviewStatus.PENDING_REVIEW,
                )
            ],
            summary_notes=["Candidate items require human review."],
            limitations=[],
            evidence_items=[ev1, ev2],
        )


def _empty_kg_repo_cls():
    class _EmptyKGRepo:
        def __init__(self, session_factory=None) -> None:
            pass

        def get_checkpoint_stats(self, workspace_id: str, *, video_id=None):
            return {"total_segments": 0, "completed_segments": 0, "failed_segments": 0, "pending_segments": 0}

        def search_nodes(self, **kwargs):
            return []

        def list_reports(self, **kwargs):
            return []

    return _EmptyKGRepo


def test_streamlit_research_tab_ask_compare_contradictions_and_review_state(monkeypatch) -> None:
    import streamlit as st

    st.cache_resource.clear()
    monkeypatch.setattr(
        "vidscope.core.config.get_settings",
        lambda: Settings(_env_file=None, database_url="postgresql://user:pass@localhost/db", google_api_key="test-key"),
    )
    monkeypatch.setattr("vidscope.db.session.create_db_engine", lambda settings=None, **kwargs: object())
    monkeypatch.setattr("vidscope.db.session.create_session_factory", lambda engine=None, **kwargs: lambda: None)
    monkeypatch.setattr("vidscope.db.repository.VideoRepository", MockResearchRepository)
    monkeypatch.setattr("vidscope.ui.knowledge_graph_view.KnowledgeGraphRepository", _empty_kg_repo_cls())
    monkeypatch.setattr("vidscope.ui.reports_view.KnowledgeGraphRepository", _empty_kg_repo_cls())
    monkeypatch.setattr(
        "vidscope.ui.research_view._build_services",
        lambda **kwargs: (FakeAnswerEngine(), FakeComparisonService(), FakeContradictionDetector()),
    )

    try:
        app_path = Path(__file__).resolve().parent.parent / "app.py"
        at = AppTest.from_file(str(app_path), default_timeout=15)
        at.run()
        assert not at.exception

        # Launch directly into Evidence Explorer via Start Investigating CTA
        at.button(key="landing_hero_start").click().run()
        assert not at.exception

        # 1. Ask Across Videos (Evidence Explorer)
        at.text_area(key="research_question_input").set_value("How do weights work?")
        at.button(key="research_ask_button").click().run()
        assert not at.exception
        markdown_text = "\n".join(m.value for m in at.markdown)
        assert "Neural Networks Ch1" in markdown_text
        assert "Neuron activations depend on weighted layer sums." in markdown_text
        assert "https://youtu.be/aircAruvnKk?t=15" in markdown_text
        assert any("Strong evidence" == m.value for m in at.metric)

        # Navigate to Claim & Contradiction Lab for Compare & Contradictions
        at.button(key="nav_btn_contradictions").click().run()
        assert not at.exception

        # 2. Compare Videos
        at.text_input(key="compare_topic_input").set_value("Weights vs optimization")
        at.button(key="compare_run_button").click().run()
        assert not at.exception
        markdown_text = "\n".join(m.value for m in at.markdown)
        assert "Both focus on parameterized weights driving network behavior." in markdown_text
        assert "Unique to Gradient Descent Ch2" in markdown_text

        # 3. Potential Contradictions + Review Toggle
        at.text_input(key="contradiction_topic_input").set_value("Random initialization vs training")
        at.button(key="contradiction_run_button").click().run()
        assert not at.exception
        review_select = at.selectbox(key="contradiction_review_cand_10_20")
        review_select.set_value(ReviewStatus.CONFIRMED).run()
        assert not at.exception
        assert at.session_state["research_review_statuses"]["cand_10_20"] == ReviewStatus.CONFIRMED
    finally:
        st.cache_resource.clear()


def test_streamlit_research_tab_renders_actionable_quota_failure_with_preserved_evidence(monkeypatch) -> None:
    import streamlit as st

    class QuotaFailedAnswerEngine:
        def answer(self, question: str, *, workspace_id: str, selected_video_ids=None, max_segments=None):
            ev1 = _sample_evidence("E1", "v1", "Neural Networks Ch1", "aircAruvnKk", 10, 15.0, "Weights scale input activations.")
            return AnswerResponse(
                question=question,
                answer_text=(
                    "Daily or account Gemini generation quota is exhausted (GenerationQuotaExhaustedError). "
                    "Retrying was skipped immediately. All 1 retrieved transcript segment(s) are preserved below in the Evidence Inspector."
                ),
                answer_status=AnswerStatus.GENERATION_FAILED,
                evidence_strength=EvidenceStrength.MODERATE,
                sufficiency=SufficiencyAssessment(
                    strength=EvidenceStrength.MODERATE,
                    qualifying_segment_count=1,
                    total_retrieved_count=1,
                    contributing_video_count=1,
                    selected_video_count=2,
                    top_semantic_score=0.81,
                    top_keyword_score=0.40,
                    top_rrf_score=0.032,
                    is_sufficient=True,
                ),
                limitations=["Daily or account quota is exhausted. Expected quota reset window: ~21h 44m."],
                error_category="GenerationQuotaExhaustedError",
                evidence_count=1,
                evidence_items=[ev1],
            )

    st.cache_resource.clear()
    monkeypatch.setattr(
        "vidscope.core.config.get_settings",
        lambda: Settings(_env_file=None, database_url="postgresql://user:pass@localhost/db", google_api_key="test-key"),
    )
    monkeypatch.setattr("vidscope.db.session.create_db_engine", lambda settings=None, **kwargs: object())
    monkeypatch.setattr("vidscope.db.session.create_session_factory", lambda engine=None, **kwargs: lambda: None)
    monkeypatch.setattr("vidscope.db.repository.VideoRepository", MockResearchRepository)
    monkeypatch.setattr("vidscope.ui.knowledge_graph_view.KnowledgeGraphRepository", _empty_kg_repo_cls())
    monkeypatch.setattr("vidscope.ui.reports_view.KnowledgeGraphRepository", _empty_kg_repo_cls())
    monkeypatch.setattr(
        "vidscope.ui.research_view._build_services",
        lambda **kwargs: (QuotaFailedAnswerEngine(), FakeComparisonService(), FakeContradictionDetector()),
    )

    try:
        app_path = Path(__file__).resolve().parent.parent / "app.py"
        at = AppTest.from_file(str(app_path), default_timeout=15)
        at.run()
        at.button(key="landing_hero_start").click().run()
        at.text_area(key="research_question_input").set_value("How do weights work?")
        at.button(key="research_ask_button").click().run()
        assert not at.exception
        error_text = "\n".join(e.value for e in at.error)
        info_text = "\n".join(i.value for i in at.info)
        assert "GenerationQuotaExhaustedError" in error_text
        assert "1 retrieved transcript segment(s) are preserved below in Section D" in info_text
    finally:
        st.cache_resource.clear()
