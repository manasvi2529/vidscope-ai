"""Unit tests for CrossVideoComparisonService and cautious ContradictionDetector."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from vidscope.answering.comparison import CrossVideoComparisonService
from vidscope.answering.contradictions import ContradictionDetector
from vidscope.answering.models import AnswerStatus, ContradictionLabel, ReviewStatus
from vidscope.answering.prompts import (
    LLMComparisonPayload,
    LLMComparisonPointPayload,
    LLMContradictionCandidatePayload,
    LLMContradictionPayload,
    LLMUniqueClaimGroupPayload,
)
from vidscope.core.config import Settings
from vidscope.core.exceptions import SearchError
from vidscope.retrieval.models import SearchResult


class FakeRepo:
    def __init__(self, videos_by_ws: dict[str, list[SimpleNamespace]]) -> None:
        self._videos_by_ws = videos_by_ws

    def list_videos(self, *, workspace_id: str | None = None, limit: int = 50):
        return list(self._videos_by_ws.get(workspace_id or "", []))[:limit]


class FakeSearch:
    def __init__(self, hits_by_video: dict[str, list[SearchResult]]) -> None:
        self._hits_by_video = hits_by_video

    def search(self, query: str, *, workspace_id: str, mode=None, video_id: str | None = None, limit: int | None = None, **kwargs):
        if video_id is not None:
            hits = list(self._hits_by_video.get(video_id, []))
        else:
            hits = [h for bucket in self._hits_by_video.values() for h in bucket]
        return hits[:limit] if limit is not None else hits


class FakeLLM:
    def __init__(self, payload) -> None:
        self._payload = payload

    def generate_structured(self, prompt: str, *, response_model, system_instruction: str, temperature=None):
        return self._payload


def _settings() -> Settings:
    return Settings(_env_file=None, google_api_key="AIzaFakeKeyUnitTest999")


def _vid(vid_id: str, title: str, yt: str) -> SimpleNamespace:
    return SimpleNamespace(
        id=vid_id,
        workspace_id="ws-1",
        youtube_id=yt,
        title=title,
        channel="Channel",
        duration_sec=300.0,
        segment_count=10,
    )


def _hit(seg_id: int, vid_id: str, title: str, yt: str, text: str, start_sec: float = 30.0) -> SearchResult:
    return SearchResult(
        segment_id=seg_id,
        video_id=vid_id,
        workspace_id="ws-1",
        youtube_id=yt,
        video_title=title,
        channel="Channel",
        cleaned_text=text,
        start_sec=start_sec,
        end_sec=start_sec + 8.0,
        score=0.031,
        semantic_score=0.79,
        keyword_score=0.25,
        semantic_rank=1,
        keyword_rank=1,
        rrf_score=0.031,
        match_source="hybrid",
    )


def test_comparison_requires_at_least_two_videos() -> None:
    repo = FakeRepo({"ws-1": [_vid("v1", "Video A", "ytA11111111")]})
    search = FakeSearch({"v1": [_hit(1, "v1", "Video A", "ytA11111111", "Text A")]})
    svc = CrossVideoComparisonService(search_service=search, repository=repo, llm_client=FakeLLM(None), settings=_settings())

    with pytest.raises(SearchError, match="at least two"):
        svc.compare("Compare training", workspace_id="ws-1", selected_video_ids=["v1"])


def test_comparison_builds_cited_common_differences_and_unique_claims() -> None:
    repo = FakeRepo(
        {
            "ws-1": [
                _vid("v1", "Video A", "ytA11111111"),
                _vid("v2", "Video B", "ytB22222222"),
            ]
        }
    )
    # Round-robin retrieval assigns E1=seg1(v1), E2=seg2(v2), E3=seg3(v1), E4=seg4(v2)
    search = FakeSearch(
        {
            "v1": [
                _hit(1, "v1", "Video A", "ytA11111111", "Gradient descent minimizes a cost function.", start_sec=10.0),
                _hit(3, "v1", "Video A", "ytA11111111", "We visualize the valley in two dimensions.", start_sec=45.0),
            ],
            "v2": [
                _hit(2, "v2", "Video B", "ytB22222222", "We minimize the loss by stepping opposite the gradient.", start_sec=20.0),
                _hit(4, "v2", "Video B", "ytB22222222", "Mini-batch SGD adds stochastic noise that helps escape flat saddles.", start_sec=75.0),
            ],
        }
    )
    payload = LLMComparisonPayload(
        coverage_status="answered",
        common_points=[
            LLMComparisonPointPayload(
                statement="Both videos explain minimizing a loss/cost function using gradients.",
                cited_evidence_ids=["E1", "E2"],
            ),
            # Uncited claim should be filtered out cleanly
            LLMComparisonPointPayload(
                statement="Both videos claim Adam is always superior.",
                cited_evidence_ids=["E99"],
            ),
        ],
        differences=[
            LLMComparisonPointPayload(
                statement="Video A uses a 2D valley analogy while Video B emphasizes mini-batch SGD noise.",
                cited_evidence_ids=["E3", "E4"],
            )
        ],
        unique_claims=[
            LLMUniqueClaimGroupPayload(
                video_title="Ignored Hallucinated Title",
                claims=[
                    LLMComparisonPointPayload(
                        statement="Discusses mini-batch stochastic noise.",
                        cited_evidence_ids=["E4"],
                    )
                ],
            )
        ],
        unresolved_questions=["Neither video quantifies optimal batch sizes."],
    )

    svc = CrossVideoComparisonService(
        search_service=search,
        repository=repo,
        llm_client=FakeLLM(payload),
        settings=_settings(),
    )
    res = svc.compare(
        "Compare gradient descent explanations",
        workspace_id="ws-1",
        selected_video_ids=["v1", "v2"],
    )

    assert res.answer_status == AnswerStatus.PARTIALLY_ANSWERED  # 1 unsupported claim omitted -> limitation noted
    assert len(res.common_points) == 1
    assert [c.video_id for c in res.common_points[0].citations] == ["v1", "v2"]
    assert len(res.differences) == 1
    assert "Video B" in res.unique_claims  # Resolved from DB record, NOT Gemini's string
    assert res.unique_claims["Video B"][0].citations[0].timestamp_url == "https://youtu.be/ytB22222222?t=75"
    assert res.unresolved_questions == ["Neither video quantifies optimal batch sizes."]
    assert any("Omitted 1" in note for note in res.limitations)


def test_contradiction_detector_requires_both_sides_and_preserves_cautious_labels() -> None:
    repo = FakeRepo(
        {
            "ws-1": [
                _vid("v1", "Video A", "ytA11111111"),
                _vid("v2", "Video B", "ytB22222222"),
            ]
        }
    )
    # Round-robin assigns E1=seg1(v1), E2=seg2(v2), E3=seg3(v1), E4=seg4(v2)
    search = FakeSearch(
        {
            "v1": [
                _hit(1, "v1", "Video A", "ytA11111111", "Sigmoid saturates quickly in deep networks.", start_sec=12.0),
                _hit(3, "v1", "Video A", "ytA11111111", "For historical intuition we introduce sigmoid first.", start_sec=36.0),
            ],
            "v2": [
                _hit(2, "v2", "Video B", "ytB22222222", "ReLU avoids saturation on positive inputs.", start_sec=18.0),
                _hit(4, "v2", "Video B", "ytB22222222", "Sigmoid should not be avoided inside final binary probability outputs.", start_sec=60.0),
            ],
        }
    )
    payload = LLMContradictionPayload(
        candidates=[
            # 1. Valid Potential contradiction across v1 (E1) and v2 (E4)
            LLMContradictionCandidatePayload(
                claim_a="Video A highlights sigmoid saturation.",
                claim_b="Video B emphasizes retaining sigmoid at binary output heads.",
                evidence_id_a="E1",
                evidence_id_b="E4",
                conflict_explanation="Addresses hidden layers vs output layer, creating apparent tension without context.",
                label="Different context",
            ),
            # 2. Different perspectives across v1 (E3) and v2 (E2)
            LLMContradictionCandidatePayload(
                claim_a="Teaches sigmoid for pedagogical intuition.",
                claim_b="Recommends ReLU in modern hidden layers.",
                evidence_id_a="E3",
                evidence_id_b="E2",
                conflict_explanation="Pedagogical choice rather than factual contradiction.",
                label="Different perspectives",
            ),
            # 3. Missing evidence on side B -> must be rejected!
            LLMContradictionCandidatePayload(
                claim_a="Real claim",
                claim_b="Fabricated side",
                evidence_id_a="E1",
                evidence_id_b="E99",
                conflict_explanation="Missing evidence B.",
                label="Potential contradiction",
            ),
            # 4. Same-segment self-pair -> must be rejected!
            LLMContradictionCandidatePayload(
                claim_a="Self",
                claim_b="Self",
                evidence_id_a="E1",
                evidence_id_b="E1",
                conflict_explanation="Invalid self pair.",
                label="Potential contradiction",
            ),
            # 5. Same-video pair while comparing two videos -> must be rejected when require_cross_video=True!
            LLMContradictionCandidatePayload(
                claim_a="A1",
                claim_b="A2",
                evidence_id_a="E1",
                evidence_id_b="E3",
                conflict_explanation="Same video.",
                label="Potential contradiction",
            ),
        ]
    )

    detector = ContradictionDetector(
        search_service=search,
        repository=repo,
        llm_client=FakeLLM(payload),
        settings=_settings(),
    )
    report = detector.detect(
        "Sigmoid vs ReLU usage",
        workspace_id="ws-1",
        selected_video_ids=["v1", "v2"],
    )

    assert len(report.candidates) == 2
    labels = [c.label for c in report.candidates]
    assert labels == [ContradictionLabel.DIFFERENT_CONTEXT, ContradictionLabel.DIFFERENT_PERSPECTIVES]
    assert ContradictionLabel.POTENTIAL_CONTRADICTION not in labels
    assert all(c.review_status == ReviewStatus.PENDING_REVIEW for c in report.candidates)
    assert report.candidates[0].timestamp_url_a == "https://youtu.be/ytA11111111?t=12"
    assert report.candidates[0].timestamp_url_b == "https://youtu.be/ytB22222222?t=60"
    assert report.candidates[0].classification == "contextual difference"
    assert report.candidates[0].evidence_limitations
    assert any("Filtered out 3" in note for note in report.limitations)


def test_contradiction_detector_false_positive_prevention_and_insufficient_evidence() -> None:
    repo = FakeRepo(
        {
            "ws-1": [
                _vid("v1", "Video A", "ytA11111111"),
                _vid("v2", "Video B", "ytB22222222"),
            ]
        }
    )
    # Only Video A contributed -> insufficient for cross-video conflict detection
    one_side_search = FakeSearch(
        {
            "v1": [_hit(1, "v1", "Video A", "ytA11111111", "Neurons take weighted sums.")],
            "v2": [],
        }
    )
    detector_insufficient = ContradictionDetector(
        search_service=one_side_search,
        repository=repo,
        llm_client=FakeLLM(LLMContradictionPayload(candidates=[])),
        settings=_settings(),
    )
    insufficient_report = detector_insufficient.detect(
        "Weighted sums",
        workspace_id="ws-1",
        selected_video_ids=["v1", "v2"],
    )
    assert insufficient_report.status == AnswerStatus.INSUFFICIENT_EVIDENCE
    assert insufficient_report.candidates == []

    # Agreeing videos with empty candidates -> clean no-false-positive output
    both_sides_search = FakeSearch(
        {
            "v1": [_hit(1, "v1", "Video A", "ytA11111111", "Backpropagation uses the chain rule.")],
            "v2": [_hit(2, "v2", "Video B", "ytB22222222", "Chain rule computes derivatives layer by layer.")],
        }
    )
    detector_clean = ContradictionDetector(
        search_service=both_sides_search,
        repository=repo,
        llm_client=FakeLLM(LLMContradictionPayload(candidates=[])),
        settings=_settings(),
    )
    clean_report = detector_clean.detect(
        "Chain rule",
        workspace_id="ws-1",
        selected_video_ids=["v1", "v2"],
    )
    assert clean_report.status == AnswerStatus.ANSWERED
    assert clean_report.candidates == []


def test_comparison_and_contradiction_preserve_evidence_and_category_on_daily_quota_error() -> None:
    from vidscope.core.exceptions import GenerationQuotaExhaustedError

    repo = FakeRepo(
        {
            "ws-1": [
                _vid("v1", "Video A", "ytA11111111"),
                _vid("v2", "Video B", "ytB22222222"),
            ]
        }
    )
    search = FakeSearch(
        {
            "v1": [_hit(1, "v1", "Video A", "ytA11111111", "Weights determine signal strength.")],
            "v2": [_hit(2, "v2", "Video B", "ytB22222222", "Gradient descent updates weights.")],
        }
    )

    class QuotaFailingLLM:
        def generate_structured(self, prompt: str, *, response_model, system_instruction: str, temperature=None):
            raise GenerationQuotaExhaustedError(
                "Gemini daily/account generation quota exhausted",
                hint="Expected quota reset window: ~21h 44m.",
            )

    comp = CrossVideoComparisonService(
        search_service=search,
        repository=repo,
        llm_client=QuotaFailingLLM(),
        settings=_settings(),
    ).compare("Compare weights", workspace_id="ws-1", selected_video_ids=["v1", "v2"])
    assert comp.answer_status == AnswerStatus.GENERATION_FAILED
    assert comp.error_category == "GenerationQuotaExhaustedError"
    assert "Daily or account Gemini generation quota is exhausted" in (comp.error_message or "")
    assert len(comp.evidence_items) == 2

    contradictions = ContradictionDetector(
        search_service=search,
        repository=repo,
        llm_client=QuotaFailingLLM(),
        settings=_settings(),
    ).detect("Check conflicts", workspace_id="ws-1", selected_video_ids=["v1", "v2"])
    assert contradictions.status == AnswerStatus.GENERATION_FAILED
    assert contradictions.error_category == "GenerationQuotaExhaustedError"
    assert "Daily or account Gemini generation quota is exhausted" in (contradictions.error_message or "")
    assert len(contradictions.evidence_items) == 2
