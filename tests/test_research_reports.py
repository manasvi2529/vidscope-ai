"""Unit tests for ResearchReportService citation enforcement, abstention, and MD/HTML export."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from vidscope.answering.models import AnswerStatus, SufficiencyState
from vidscope.core.config import Settings
from vidscope.core.exceptions import CitationValidationError, GenerationQuotaExhaustedError
from vidscope.reports.exporter import export_report_html, export_report_markdown
from vidscope.reports.models import ReportProvenance, ReportType, ResearchReport
from vidscope.reports.prompts import (
    LLMReportClaimPayload,
    LLMReportConceptPayload,
    LLMReportDisagreementPayload,
    LLMResearchReportPayload,
    LLMSourceSummaryPayload,
)
from vidscope.reports.report_generator import ResearchReportService
from vidscope.retrieval.models import SearchResult


class FakeVideoRepo:
    def __init__(self, videos_by_ws: dict[str, list[SimpleNamespace]]) -> None:
        self._videos_by_ws = videos_by_ws

    def list_videos(self, *, workspace_id: str | None = None, limit: int = 50):
        return list(self._videos_by_ws.get(workspace_id or "", []))[:limit]


class FakeHybridSearch:
    def __init__(self, hits_by_video: dict[str, list[SearchResult]]) -> None:
        self._hits_by_video = hits_by_video

    def search(self, query: str, *, workspace_id: str, mode=None, video_id: str | None = None, limit: int | None = None, **kwargs):
        if video_id is not None:
            hits = list(self._hits_by_video.get(video_id, []))
        else:
            hits = [h for bucket in self._hits_by_video.values() for h in bucket]
        return hits[:limit] if limit is not None else hits


class FakeLLM:
    def __init__(self, payload=None, exc: Exception | None = None) -> None:
        self.payload = payload
        self.exc = exc

    def generate_structured(self, prompt: str, *, response_model, system_instruction: str, temperature=None):
        if self.exc is not None:
            raise self.exc
        return self.payload


def _settings() -> Settings:
    return Settings(_env_file=None, google_api_key="AIzaFakeReportTestKey12345")


def _vid(vid_id: str, title: str, yt: str) -> SimpleNamespace:
    return SimpleNamespace(
        id=vid_id,
        workspace_id="ws-1",
        youtube_id=yt,
        title=title,
        channel="3Blue1Brown",
        duration_sec=600.0,
        segment_count=20,
    )


def _hit(seg_id: int, vid_id: str, title: str, yt: str, text: str, *, sec: float = 25.0, sem: float = 0.80) -> SearchResult:
    return SearchResult(
        segment_id=seg_id,
        video_id=vid_id,
        workspace_id="ws-1",
        youtube_id=yt,
        video_title=title,
        channel="3Blue1Brown",
        cleaned_text=text,
        start_sec=sec,
        end_sec=sec + 6.0,
        score=0.032,
        semantic_score=sem,
        keyword_score=0.4 if sem >= 0.64 else None,
        semantic_rank=1,
        keyword_rank=1 if sem >= 0.64 else None,
        rrf_score=0.032,
        match_source="hybrid",
    )


def test_multi_video_report_validates_all_citations_and_exports_md_and_html_with_xss_safety() -> None:
    repo = FakeVideoRepo(
        {
            "ws-1": [
                _vid("v1", "Chapter 1", "aircAruvnKk"),
                _vid("v2", "Chapter 2", "IHZwWFHWa-w"),
            ]
        }
    )
    search = FakeHybridSearch(
        {
            "v1": [
                _hit(10, "v1", "Chapter 1", "aircAruvnKk", "Neurons hold activation numbers <script>alert(1)</script>.", sec=12.0),
                _hit(11, "v1", "Chapter 1", "aircAruvnKk", "Weights connect adjacent layers.", sec=45.0),
            ],
            "v2": [
                _hit(20, "v2", "Chapter 2", "IHZwWFHWa-w", "Gradient descent steps downhill on cost.", sec=75.0),
                _hit(21, "v2", "Chapter 2", "IHZwWFHWa-w", "Negative gradient identifies steepest decrease.", sec=110.0),
            ],
        }
    )
    payload = LLMResearchReportPayload(
        title="Neural Learning Foundations",
        coverage_status="answered",
        executive_summary="Chapters 1 and 2 connect neuron activations with gradient descent.",
        main_findings=[
            LLMReportClaimPayload(
                statement="Weights bridge neuron layers and adjust via gradient descent.",
                provenance="direct",
                cited_evidence_ids=["E1", "E2"],
            ),
            LLMReportClaimPayload(
                statement="Iterative loss minimization complements static layer architecture.",
                provenance="model_inferred",
                cited_evidence_ids=["E2", "E3"],
            ),
        ],
        important_concepts=[
            LLMReportConceptPayload(
                name="Gradient Descent",
                node_type="method",
                description="Optimization stepping opposite the cost gradient.",
                provenance="direct",
                cited_evidence_ids=["E2"],
            )
        ],
        source_findings=[
            LLMSourceSummaryPayload(
                video_title="Chapter 1",
                summary="Covers neuron representations.",
                findings=[
                    LLMReportClaimPayload(
                        statement="Neurons store activations.",
                        provenance="direct",
                        cited_evidence_ids=["E1"],
                    )
                ],
            )
        ],
        similarities=[
            LLMReportClaimPayload(
                statement="Both chapters focus on parameterized weight adjustments.",
                provenance="paraphrased",
                cited_evidence_ids=["E2", "E3"],
            )
        ],
        differences=[
            LLMReportClaimPayload(
                statement="Chapter 2 emphasizes steepest cost descent mechanics.",
                provenance="direct",
                cited_evidence_ids=["E2"],
            )
        ],
        candidate_disagreements=[
            LLMReportDisagreementPayload(
                topic="Activation emphasis",
                claim_a="Static activations define representation.",
                claim_b="Downhill optimization determines convergence.",
                label="direct conflict",
                explanation="Framing tension across learning vs inference focus.",
                cited_evidence_ids=["E1", "E2"],
            )
        ],
        evidence_limitations=["Only two introductory chapters sampled."],
        unanswered_questions=["How are step sizes scheduled?"],
    )

    svc = ResearchReportService(
        search_service=search,
        video_repository=repo,
        llm_client=FakeLLM(payload),
        settings=_settings(),
    )
    report = svc.generate(
        "How do neural networks learn?",
        workspace_id="ws-1",
        report_type=ReportType.MULTI_VIDEO_COMPARATIVE,
        selected_video_ids=["v1", "v2"],
    )

    assert report.answer_status == AnswerStatus.PARTIALLY_ANSWERED
    assert report.sufficiency_state == SufficiencyState.CONFLICTING
    assert len(report.main_findings) == 2
    assert report.main_findings[1].provenance == ReportProvenance.MODEL_INFERRED
    assert len(report.bibliography) >= 2

    # Round-trip offline JSON deserialization works cleanly
    reloaded = ResearchReport.from_json(report.to_json(), report_id="rep-123")
    assert reloaded.report_id == "rep-123"
    assert reloaded.title == "Neural Learning Foundations"

    md = export_report_markdown(reloaded)
    assert "# Neural Learning Foundations" in md
    assert "[Direct Transcript Claim]" in md
    assert "[Model-Inferred Interpretation]" in md
    assert "https://youtu.be/aircAruvnKk?t=12" in md
    assert "https://youtu.be/IHZwWFHWa-w?t=75" in md

    rendered_html = export_report_html(reloaded)
    assert "<script>alert(1)</script>" not in rendered_html
    assert "&lt;script&gt;alert(1)&lt;/script&gt;" in rendered_html
    assert "https://youtu.be/IHZwWFHWa-w?t=75" in rendered_html


def test_report_rejects_invalid_citations_and_blocks_uncited_export() -> None:
    repo = FakeVideoRepo({"ws-1": [_vid("v1", "Chapter 1", "aircAruvnKk")]})
    search = FakeHybridSearch(
        {
            "v1": [
                _hit(1, "v1", "Chapter 1", "aircAruvnKk", "Activations.", sec=10.0),
                _hit(2, "v1", "Chapter 1", "aircAruvnKk", "Weights.", sec=20.0),
                _hit(3, "v1", "Chapter 1", "aircAruvnKk", "Biases.", sec=30.0),
            ]
        }
    )
    bad_payload = LLMResearchReportPayload(
        title="Bad Citation Report",
        coverage_status="answered",
        executive_summary="Summary.",
        main_findings=[
            LLMReportClaimPayload(
                statement="Claim citing nonexistent evidence.",
                provenance="direct",
                cited_evidence_ids=["E99"],
            )
        ],
    )
    svc = ResearchReportService(
        search_service=search,
        video_repository=repo,
        llm_client=FakeLLM(bad_payload),
        settings=_settings(),
    )
    with pytest.raises(CitationValidationError, match="Report citation validation failed"):
        svc.generate(
            "Explain weights",
            workspace_id="ws-1",
            report_type=ReportType.SINGLE_VIDEO,
            selected_video_ids=["v1"],
        )


def test_report_abstains_on_insufficient_evidence_and_preserves_bibliography_on_quota_error() -> None:
    repo = FakeVideoRepo({"ws-1": [_vid("v1", "Chapter 1", "aircAruvnKk")]})
    weak_search = FakeHybridSearch(
        {"v1": [_hit(1, "v1", "Chapter 1", "aircAruvnKk", "Activations.", sem=0.55)]}
    )
    llm_unused = FakeLLM()
    svc_weak = ResearchReportService(
        search_service=weak_search,
        video_repository=repo,
        llm_client=llm_unused,
        settings=_settings(),
    )
    abst = svc_weak.generate(
        "Baking recipes?",
        workspace_id="ws-1",
        report_type=ReportType.TOPIC_RESEARCH,
        selected_video_ids=["v1"],
    )
    assert abst.answer_status == AnswerStatus.INSUFFICIENT_EVIDENCE
    assert abst.sufficiency_state == SufficiencyState.INSUFFICIENT

    strong_search = FakeHybridSearch(
        {
            "v1": [
                _hit(1, "v1", "Chapter 1", "aircAruvnKk", "Activations.", sec=10.0),
                _hit(2, "v1", "Chapter 1", "aircAruvnKk", "Weights.", sec=20.0),
            ]
        }
    )
    svc_quota = ResearchReportService(
        search_service=strong_search,
        video_repository=repo,
        llm_client=FakeLLM(exc=GenerationQuotaExhaustedError("Daily quota exhausted")),
        settings=_settings(),
    )
    failed = svc_quota.generate(
        "Weights?",
        workspace_id="ws-1",
        report_type=ReportType.TOPIC_RESEARCH,
        selected_video_ids=["v1"],
    )
    assert failed.answer_status == AnswerStatus.GENERATION_FAILED
    assert failed.error_category == "GenerationQuotaExhaustedError"
    assert len(failed.bibliography) == 2

    with pytest.raises(CitationValidationError):
        export_report_markdown(failed)
