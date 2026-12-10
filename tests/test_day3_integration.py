"""Live Neon PostgreSQL + Gemini integration tests for Day 3 Q&A, comparison, contradictions, and workspace isolation."""

from __future__ import annotations

import uuid

import pytest

from vidscope.answering.answer_engine import AnswerEngine, INSUFFICIENT_EVIDENCE_MESSAGE
from vidscope.answering.comparison import CrossVideoComparisonService
from vidscope.answering.contradictions import ContradictionDetector
from vidscope.answering.models import AnswerStatus, ReviewStatus
from vidscope.core.config import get_settings
from vidscope.core.exceptions import CitationValidationError
from vidscope.db.repository import VideoRepository
from vidscope.db.session import create_db_engine, create_session_factory
from vidscope.retrieval.embeddings import GeminiEmbeddingService
from vidscope.retrieval.hybrid_search import HybridSearchService
from vidscope.retrieval.keyword_search import KeywordSearchService
from vidscope.retrieval.semantic_search import SemanticSearchService

pytestmark = pytest.mark.integration


def _live_stack():
    settings = get_settings()
    if not settings.database_url or not settings.google_api_key:
        pytest.skip("Neon DATABASE_URL or GOOGLE_API_KEY is not configured for live integration tests.")

    engine = create_db_engine(settings)
    session_factory = create_session_factory(engine)
    repository = VideoRepository(session_factory)
    embedding_service = GeminiEmbeddingService(settings=settings)
    semantic_search = SemanticSearchService(
        session_factory=session_factory,
        embedding_service=embedding_service,
    )
    keyword_search = KeywordSearchService(session_factory=session_factory)
    hybrid_search = HybridSearchService(
        semantic_service=semantic_search,
        keyword_service=keyword_search,
        settings=settings,
    )
    return settings, engine, repository, hybrid_search


def test_day3_live_workspace_isolation_and_multi_video_qa() -> None:
    settings, db_engine, repository, hybrid_search = _live_stack()
    try:
        default_ws = repository.get_or_create_default_workspace()
        videos = repository.list_videos(workspace_id=default_ws.id, limit=20)
        if len(videos) < 2:
            pytest.skip("Expected at least 2 ingested videos in Default Workspace for multi-video Day 3 test.")

        answer_engine = AnswerEngine(
            search_service=hybrid_search,
            repository=repository,
            settings=settings,
        )

        # 1. Create an isolated empty workspace and verify zero cross-workspace leakage
        iso_slug = f"day3-iso-{uuid.uuid4().hex[:8]}"
        iso_ws = repository.create_workspace(name=f"Day 3 Isolation {iso_slug}", slug=iso_slug)
        try:
            iso_res = answer_engine.answer(
                "How do weights and biases work in a neural network?",
                workspace_id=iso_ws.id,
            )
            assert iso_res.answer_status == AnswerStatus.INSUFFICIENT_EVIDENCE
            assert iso_res.answer_text == INSUFFICIENT_EVIDENCE_MESSAGE
            assert iso_res.citations == []

            # Explicit attempt to query Default Workspace video from isolated workspace must be blocked
            with pytest.raises(CitationValidationError):
                answer_engine.answer(
                    "How do weights work?",
                    workspace_id=iso_ws.id,
                    selected_video_ids=[videos[0].id],
                )
        finally:
            repository.delete_workspace(iso_ws.id)

        # 2. Multi-video grounded research question
        selected_ids = [videos[0].id, videos[1].id]
        qa_res = answer_engine.answer(
            "How do weights, cost functions, and gradient descent work together for neural network learning?",
            workspace_id=default_ws.id,
            selected_video_ids=selected_ids,
        )
        assert qa_res.answer_status in {AnswerStatus.ANSWERED, AnswerStatus.PARTIALLY_ANSWERED}
        assert qa_res.citations, "Expected at least one DB-verified citation."
        for cit in qa_res.citations:
            assert cit.video_id in set(selected_ids)
            assert cit.cited_text
            assert cit.timestamp_url and cit.timestamp_url.startswith("https://youtu.be/")

        # 3. Video-level filtering to video[0] only
        single_res = answer_engine.answer(
            "How are handwritten digits represented in the first layer?",
            workspace_id=default_ws.id,
            selected_video_ids=[videos[0].id],
        )
        assert single_res.answer_status in {AnswerStatus.ANSWERED, AnswerStatus.PARTIALLY_ANSWERED}
        assert all(c.video_id == videos[0].id for c in single_res.citations)

        # 4. Unsupported off-topic question -> must refuse to fabricate evidence
        off_topic = answer_engine.answer(
            "What internal oven temperature bakes sourdough bread best?",
            workspace_id=default_ws.id,
            selected_video_ids=selected_ids,
        )
        assert off_topic.answer_status == AnswerStatus.INSUFFICIENT_EVIDENCE
        assert off_topic.answer_text == INSUFFICIENT_EVIDENCE_MESSAGE
    finally:
        db_engine.dispose()


def test_day3_live_cross_video_comparison_and_contradictions() -> None:
    settings, db_engine, repository, hybrid_search = _live_stack()
    try:
        default_ws = repository.get_or_create_default_workspace()
        videos = repository.list_videos(workspace_id=default_ws.id, limit=20)
        if len(videos) < 2:
            pytest.skip("Expected at least 2 ingested videos in Default Workspace for multi-video Day 3 test.")

        selected_ids = [videos[0].id, videos[1].id]

        comparison_svc = CrossVideoComparisonService(
            search_service=hybrid_search,
            repository=repository,
            settings=settings,
        )
        comp = comparison_svc.compare(
            "Compare how these two videos explain neural network weights, cost, and learning.",
            workspace_id=default_ws.id,
            selected_video_ids=selected_ids,
        )
        assert comp.answer_status in {AnswerStatus.ANSWERED, AnswerStatus.PARTIALLY_ANSWERED}
        assert comp.common_points or comp.differences or comp.unique_claims
        for point in comp.common_points + comp.differences:
            assert point.citations
            assert all(c.video_id in set(selected_ids) for c in point.citations)

        detector = ContradictionDetector(
            search_service=hybrid_search,
            repository=repository,
            settings=settings,
        )
        report = detector.detect(
            "How weights and hidden layers behave during neural network design and training",
            workspace_id=default_ws.id,
            selected_video_ids=selected_ids,
        )
        assert report.status != AnswerStatus.GENERATION_FAILED
        for cand in report.candidates:
            assert cand.citation_a.segment_id != cand.citation_b.segment_id
            assert cand.citation_a.video_id != cand.citation_b.video_id
            assert cand.review_status == ReviewStatus.PENDING_REVIEW
            assert cand.timestamp_url_a and cand.timestamp_url_b
    finally:
        db_engine.dispose()
