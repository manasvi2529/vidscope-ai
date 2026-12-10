"""Live Neon PostgreSQL DDL, FK isolation, builder idempotency, query, and report DB integration tests."""

from __future__ import annotations

import uuid

import pytest
from sqlalchemy.exc import IntegrityError

from vidscope.answering.models import AnswerStatus, EvidenceItem
from vidscope.core.config import Settings
from vidscope.core.exceptions import CitationValidationError, GenerationQuotaExhaustedError
from vidscope.db.models import KnowledgeEdge, KnowledgeEvidence
from vidscope.db.repository import VideoRepository
from vidscope.db.session import create_db_engine, create_session_factory, session_scope
from vidscope.ingestion.models import TranscriptSegmentData
from vidscope.knowledge.extractor import KnowledgeExtractionService
from vidscope.knowledge.graph_builder import KnowledgeGraphBuilder
from vidscope.knowledge.models import ConfidenceLabel, NodeType, ProvenanceType
from vidscope.knowledge.prompts import (
    LLMExtractedEdgePayload,
    LLMExtractedNodePayload,
    LLMKnowledgeExtractionPayload,
)
from vidscope.knowledge.queries import KnowledgeGraphQueryService
from vidscope.knowledge.repository import KnowledgeGraphRepository
from vidscope.reports.exporter import export_report_html, export_report_markdown
from vidscope.reports.models import ReportType, ResearchReport
from vidscope.reports.prompts import (
    LLMReportClaimPayload,
    LLMResearchReportPayload,
)
from vidscope.reports.report_generator import ResearchReportService
from vidscope.retrieval.models import SearchResult

pytestmark = pytest.mark.integration


def _require_db_settings() -> Settings:
    settings = Settings()
    if settings.database_url is None and settings.database_url_unpooled is None:
        pytest.skip("DATABASE_URL not configured in .env or environment")
    return settings


@pytest.mark.integration
def test_neon_kg_ddl_constraints_block_cross_workspace_and_orphan_evidence() -> None:
    """Verify PostgreSQL composite FKs and CHECK constraints prevent cross-workspace/orphan data."""
    settings = _require_db_settings()
    engine = create_db_engine(settings, unpooled=False)
    sf = create_session_factory(engine)
    video_repo = VideoRepository(sf)
    kg_repo = KnowledgeGraphRepository(sf)

    ws1 = video_repo.create_workspace(name="KG Iso 1", slug=f"kg-iso1-{uuid.uuid4().hex[:8]}")
    ws2 = video_repo.create_workspace(name="KG Iso 2", slug=f"kg-iso2-{uuid.uuid4().hex[:8]}")
    try:
        v1, _ = video_repo.upsert_video_with_segments(
            workspace_id=ws1.id,
            source_key=f"manual:{ws1.slug}",
            youtube_id="aircAruvnKk",
            source_type="fallback_txt",
            url=None,
            canonical_url=None,
            title="Video in WS1",
            channel="3Blue1Brown",
            duration_sec=10,
            thumbnail_url=None,
            metadata_source="test",
            language="en",
            transcript_type="uploaded",
            has_timestamps=True,
            content_hash=uuid.uuid4().hex,
            segments=[
                TranscriptSegmentData(
                    seq_idx=0,
                    start_sec=0.0,
                    duration_sec=5.0,
                    end_sec=5.0,
                    raw_text="WS1 concept text.",
                    cleaned_text="WS1 concept text.",
                )
            ],
        )
        v2, _ = video_repo.upsert_video_with_segments(
            workspace_id=ws2.id,
            source_key=f"manual:{ws2.slug}",
            youtube_id="IHZwWFHWa-w",
            source_type="fallback_txt",
            url=None,
            canonical_url=None,
            title="Video in WS2",
            channel="3Blue1Brown",
            duration_sec=10,
            thumbnail_url=None,
            metadata_source="test",
            language="en",
            transcript_type="uploaded",
            has_timestamps=True,
            content_hash=uuid.uuid4().hex,
            segments=[
                TranscriptSegmentData(
                    seq_idx=0,
                    start_sec=0.0,
                    duration_sec=5.0,
                    end_sec=5.0,
                    raw_text="WS2 concept text.",
                    cleaned_text="WS2 concept text.",
                )
            ],
        )
        segs1, _ = kg_repo.fetch_segments_for_extraction(workspace_id=ws1.id, limit=5)
        segs2, _ = kg_repo.fetch_segments_for_extraction(workspace_id=ws2.id, limit=5)
        seg1_id = segs1[0][0].segment_id
        seg2_id = segs2[0][0].segment_id

        n1 = kg_repo.upsert_node(
            workspace_id=ws1.id,
            canonical_key="backpropagation",
            canonical_name="Backpropagation",
            node_type=NodeType.METHOD,
            surface_form="Backpropagation",
        )
        n2 = kg_repo.upsert_node(
            workspace_id=ws2.id,
            canonical_key="foreign node",
            canonical_name="Foreign Node",
            node_type=NodeType.CONCEPT,
            surface_form="Foreign Node",
        )

        # 1. Cross-workspace edge (source in ws1, target in ws2) MUST fail at PostgreSQL FK level
        with pytest.raises(IntegrityError):
            with session_scope(sf) as session:
                session.add(
                    KnowledgeEdge(
                        workspace_id=uuid.UUID(ws1.id),
                        source_node_id=uuid.UUID(n1),
                        target_node_id=uuid.UUID(n2),
                        relationship_type="cross_leak",
                        relationship_description="Illegal cross workspace edge",
                        confidence_label="low",
                        extraction_method="explicit",
                    )
                )

        # 2. Orphan evidence (both node_id and edge_id NULL) MUST fail CHECK constraint
        with pytest.raises(IntegrityError):
            with session_scope(sf) as session:
                session.add(
                    KnowledgeEvidence(
                        workspace_id=uuid.UUID(ws1.id),
                        node_id=None,
                        edge_id=None,
                        video_id=v1.id,
                        segment_id=seg1_id,
                        evidence_type="explicit",
                    )
                )

        # 3. Cross-video segment binding (v1 video_id with v2's segment_id) MUST fail composite FK
        with pytest.raises(IntegrityError):
            with session_scope(sf) as session:
                session.add(
                    KnowledgeEvidence(
                        workspace_id=uuid.UUID(ws1.id),
                        node_id=uuid.UUID(n1),
                        edge_id=None,
                        video_id=v1.id,
                        segment_id=seg2_id,
                        evidence_type="explicit",
                    )
                )
    finally:
        video_repo.delete_workspace(ws1.id)
        video_repo.delete_workspace(ws2.id)
        engine.dispose()


@pytest.mark.integration
def test_neon_real_stored_transcript_kg_build_queries_and_report_persistence() -> None:
    """Test real Neon stored segments -> builder -> queries -> report DB save/export (with mocked LLM to respect daily quota)."""
    settings = _require_db_settings()
    engine = create_db_engine(settings, unpooled=False)
    sf = create_session_factory(engine)
    video_repo = VideoRepository(sf)
    kg_repo = KnowledgeGraphRepository(sf)

    # Read 2 real stored segments from Default Workspace (aircAruvnKk and IHZwWFHWa-w) to verify provenance
    default_ws = video_repo.get_or_create_default_workspace()
    real_videos = video_repo.list_videos(workspace_id=default_ws.id, limit=10)
    if len(real_videos) < 2:
        pytest.skip("Expected 2 stored videos in Default Workspace.")

    real_segs_v1 = video_repo.get_segments(real_videos[0].id)
    real_segs_v2 = video_repo.get_segments(real_videos[1].id)

    # Stage an isolated workspace containing copies of 2 real transcripts so Default Workspace stays unpolluted
    iso_ws = video_repo.create_workspace(
        name="Day 4 Graph & Report Test WS",
        slug=f"day4-e2e-{uuid.uuid4().hex[:8]}",
    )
    try:
        vid_a, _ = video_repo.upsert_video_with_segments(
            workspace_id=iso_ws.id,
            source_key=f"yt:{real_videos[0].youtube_id}",
            youtube_id=real_videos[0].youtube_id,
            source_type="youtube_url",
            url=real_videos[0].canonical_url,
            canonical_url=real_videos[0].canonical_url,
            title=real_videos[0].title,
            channel=real_videos[0].channel,
            duration_sec=real_videos[0].duration_sec,
            thumbnail_url=None,
            metadata_source="test-real-copy",
            language="en",
            transcript_type=real_videos[0].transcript_type,
            has_timestamps=True,
            content_hash=uuid.uuid4().hex,
            segments=real_segs_v1[:2],
        )
        vid_b, _ = video_repo.upsert_video_with_segments(
            workspace_id=iso_ws.id,
            source_key=f"yt:{real_videos[1].youtube_id}",
            youtube_id=real_videos[1].youtube_id,
            source_type="youtube_url",
            url=real_videos[1].canonical_url,
            canonical_url=real_videos[1].canonical_url,
            title=real_videos[1].title,
            channel=real_videos[1].channel,
            duration_sec=real_videos[1].duration_sec,
            thumbnail_url=None,
            metadata_source="test-real-copy",
            language="en",
            transcript_type=real_videos[1].transcript_type,
            has_timestamps=True,
            content_hash=uuid.uuid4().hex,
            segments=real_segs_v2[:2],
        )

        # Mocked LLM returning provenance-bound items mapped strictly to real DB segments E1..E4
        class DeterministicKGAndReportLLM:
            def generate_structured(self, prompt: str, *, response_model, system_instruction: str, temperature=None):
                if response_model is LLMResearchReportPayload:
                    return LLMResearchReportPayload(
                        title="Real Transcript Research Synthesis",
                        coverage_status="answered",
                        executive_summary="Synthesizes concepts grounded directly in stored Chapter 1 & 2 transcripts.",
                        main_findings=[
                            LLMReportClaimPayload(
                                statement="Stored video segments establish core neural network intuition.",
                                provenance="direct",
                                cited_evidence_ids=["E1", "E2"],
                            )
                        ],
                        similarities=[
                            LLMReportClaimPayload(
                                statement="Both videos introduce foundational neural network concepts.",
                                provenance="paraphrased",
                                cited_evidence_ids=["E1", "E2"],
                            )
                        ],
                    )
                return LLMKnowledgeExtractionPayload(
                    nodes=[
                        LLMExtractedNodePayload(
                            surface_name="Neural Network",
                            node_type="concept",
                            description="Core topic across videos.",
                            evidence_id="E1",
                            evidence_type="explicit",
                        ),
                        LLMExtractedNodePayload(
                            surface_name="neural network",
                            node_type="concept",
                            description="Same concept mentioned in second video.",
                            evidence_id="E3",
                            evidence_type="explicit",
                        ),
                        LLMExtractedNodePayload(
                            surface_name="Cost Function",
                            node_type="technical_term",
                            description="Unique concept attached only to E1's video.",
                            evidence_id="E1",
                            evidence_type="paraphrased",
                        ),
                    ],
                    relationships=[
                        LLMExtractedEdgePayload(
                            source_name="Neural Network",
                            source_type="concept",
                            target_name="Cost Function",
                            target_type="technical_term",
                            relationship_type="uses",
                            relationship_description="Neural network learning relies on the cost function.",
                            confidence_label="medium",
                            extraction_method="model_inferred",
                            evidence_id="E1",
                        )
                    ],
                )

        ordered_segs, _ = kg_repo.fetch_segments_for_extraction(workspace_id=iso_ws.id, limit=4)
        e1_video_id = ordered_segs[0][0].video_id
        e1_excerpt = ordered_segs[0][0].cleaned_text

        extractor = KnowledgeExtractionService(llm_client=DeterministicKGAndReportLLM(), settings=settings)
        builder = KnowledgeGraphBuilder(repository=kg_repo, extractor=extractor, settings=settings)

        # Build once over the 4 real transcript segments
        summary1 = builder.build(workspace_id=iso_ws.id, max_segments=4, batch_size=4)
        assert summary1.processed_segments == 4
        assert summary1.nodes_created_or_updated == 2  # Case variation merged Neural Network!
        assert summary1.edges_created_or_updated == 1
        assert summary1.evidence_attached == 4  # 3 nodes/mentions (E1+E3+E1) + 1 edge (E1)

        # Idempotent rebuild skips all 4 cached segments cleanly and adds 0 duplicates
        summary2 = builder.build(workspace_id=iso_ws.id, max_segments=4, batch_size=4)
        assert summary2.skipped_cached_segments == 4
        assert summary2.evidence_attached == 0

        # Query shared vs unique vs relationship provenance
        qsvc = KnowledgeGraphQueryService(kg_repo, settings=settings)
        shared = qsvc.find_shared_concepts(workspace_id=iso_ws.id)
        assert [n.canonical_name for n in shared] == ["Neural Network"]
        assert len(shared[0].supporting_video_ids) == 2

        unique_v1 = qsvc.find_unique_concepts(workspace_id=iso_ws.id, video_id=e1_video_id)
        assert [n.canonical_name for n in unique_v1] == ["Cost Function"]

        related, edges = qsvc.find_related_concepts(workspace_id=iso_ws.id, concept_or_node_id="Neural Network", depth=2)
        assert [r.canonical_name for r in related] == ["Cost Function"]
        assert edges[0].is_inferred is True
        assert edges[0].confidence_label == ConfidenceLabel.INFERRED_ONLY

        edge_dto, edge_evs = qsvc.get_relationship_evidence(workspace_id=iso_ws.id, edge_id=edges[0].id)
        assert edge_evs[0].excerpt == e1_excerpt

        # Persist and reload ResearchReport using Neon research_reports table
        class StubHybridSearch:
            def search(self, query: str, *, workspace_id: str, mode=None, video_id=None, limit=None, **kwargs):
                segs, _ = kg_repo.fetch_segments_for_extraction(
                    workspace_id=workspace_id,
                    video_ids=[video_id] if video_id else None,
                    limit=2,
                    force_reprocess=True,
                )
                return [
                    SearchResult(
                        segment_id=ev.segment_id,
                        video_id=ev.video_id,
                        workspace_id=ev.workspace_id,
                        youtube_id=ev.youtube_id,
                        video_title=ev.video_title,
                        channel=ev.channel,
                        cleaned_text=ev.cleaned_text,
                        start_sec=ev.start_sec,
                        end_sec=ev.end_sec,
                        score=0.032,
                        semantic_score=0.81,
                        keyword_score=0.45,
                        semantic_rank=1,
                        keyword_rank=1,
                        rrf_score=0.032,
                        match_source="hybrid",
                    )
                    for ev, _ in segs
                ]

        report_svc = ResearchReportService(
            search_service=StubHybridSearch(),
            video_repository=video_repo,
            kg_repository=kg_repo,
            kg_query_service=qsvc,
            llm_client=DeterministicKGAndReportLLM(),
            settings=settings,
        )
        saved_report = report_svc.generate(
            "Explain neural networks",
            workspace_id=iso_ws.id,
            report_type=ReportType.MULTI_VIDEO_COMPARATIVE,
            selected_video_ids=[str(vid_a.id), str(vid_b.id)],
            persist=True,
        )
        assert saved_report.report_id is not None
        listed = kg_repo.list_reports(workspace_id=iso_ws.id)
        assert len(listed) == 1
        reloaded = ResearchReport.from_json(listed[0]["report_payload_json"], report_id=listed[0]["id"])
        assert "# Real Transcript Research Synthesis" in export_report_markdown(reloaded)
        assert "Real Transcript Research Synthesis" in export_report_html(reloaded)
    finally:
        video_repo.delete_workspace(iso_ws.id)
        engine.dispose()
