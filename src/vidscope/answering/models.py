"""Typed response, citation, sufficiency, comparison, and contradiction domain models."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum


class AnswerStatus(str, Enum):
    """Lifecycle outcome of an evidence-grounded generation request."""

    ANSWERED = "answered"
    PARTIALLY_ANSWERED = "partially_answered"
    INSUFFICIENT_EVIDENCE = "insufficient_evidence"
    GENERATION_FAILED = "generation_failed"


class EvidenceStrength(str, Enum):
    """Observable evidence-sufficiency assessment labels."""

    STRONG = "Strong evidence"
    MODERATE = "Moderate evidence"
    LIMITED = "Limited evidence"
    INSUFFICIENT = "Insufficient evidence"


class SufficiencyState(str, Enum):
    """Canonical decision state for evidence-grounded abstention."""

    SUFFICIENT = "sufficient"
    PARTIAL = "partial"
    INSUFFICIENT = "insufficient"
    CONFLICTING = "conflicting"


class ContradictionLabel(str, Enum):
    """Cautious classification labels for candidate inter-claim differences."""

    POTENTIAL_CONTRADICTION = "Potential contradiction"
    DIFFERENT_PERSPECTIVES = "Different perspectives"
    DIFFERENT_CONTEXT = "Different context"
    INSUFFICIENT_CONTEXT = "Insufficient context"
    NOT_A_CONTRADICTION = "Not a contradiction"


class ReviewStatus(str, Enum):
    """Human review status for candidate contradiction items."""

    PENDING_REVIEW = "pending_review"
    CONFIRMED = "confirmed"
    DISMISSED = "dismissed"


@dataclass(frozen=True, slots=True)
class EvidenceItem:
    """Retrieved transcript segment enriched with prompt evidence ID and provenance."""

    evidence_id: str
    segment_id: int
    video_id: str
    workspace_id: str
    youtube_id: str | None
    video_title: str
    channel: str | None
    cleaned_text: str
    start_sec: float | None
    end_sec: float | None
    score: float
    semantic_score: float | None
    keyword_score: float | None
    semantic_rank: int | None
    keyword_rank: int | None
    rrf_score: float | None
    match_source: str
    inclusion_reason: str
    timestamp_label: str
    timestamp_url: str | None


@dataclass(frozen=True, slots=True)
class Citation:
    """Database-verified citation bound strictly to a retrieved transcript segment."""

    citation_id: str
    video_id: str
    video_title: str
    youtube_video_id: str | None
    segment_id: int
    start_sec: float | None
    end_sec: float | None
    cited_text: str
    timestamp_url: str | None
    display_label: str


@dataclass(frozen=True, slots=True)
class SufficiencyAssessment:
    """Observable retrieval sufficiency evaluation independent of LLM self-confidence."""

    strength: EvidenceStrength
    qualifying_segment_count: int
    total_retrieved_count: int
    contributing_video_count: int
    selected_video_count: int
    top_semantic_score: float | None
    top_keyword_score: float | None
    top_rrf_score: float | None
    is_sufficient: bool
    sufficiency_state: SufficiencyState = SufficiencyState.SUFFICIENT
    missing_aspects: list[str] = field(default_factory=list)
    rationale: str = ""


@dataclass(frozen=True, slots=True)
class ComparisonPoint:
    """Single cross-video comparison finding backed by verified citations."""

    statement: str
    citation_ids: list[str]
    citations: list[Citation]
    video_ids: list[str]


@dataclass(frozen=True, slots=True)
class AnswerResponse:
    """Structured, citation-validated Q&A response."""

    question: str
    answer_text: str
    answer_status: AnswerStatus
    evidence_strength: EvidenceStrength
    sufficiency: SufficiencyAssessment
    key_points: list[ComparisonPoint] = field(default_factory=list)
    citations: list[Citation] = field(default_factory=list)
    citations_by_video: dict[str, list[Citation]] = field(default_factory=dict)
    contributing_videos: list[str] = field(default_factory=list)
    non_contributing_videos: list[str] = field(default_factory=list)
    limitations: list[str] = field(default_factory=list)
    confidence_note: str = ""
    error_category: str | None = None
    evidence_count: int = 0
    evidence_items: list[EvidenceItem] = field(default_factory=list)

    @property
    def answer(self) -> str:
        """Alias for generated grounded answer text."""
        return self.answer_text

    @property
    def evidence_sufficiency(self) -> SufficiencyState:
        """Canonical sufficiency state (sufficient, partial, insufficient, conflicting)."""
        return self.sufficiency.sufficiency_state

    @property
    def confidence(self) -> str:
        """Non-probabilistic heuristic evidence rating description."""
        return self.confidence_note or (
            f"Heuristic evidence rating ({self.evidence_strength.value}; non-calibrated)."
        )


@dataclass(frozen=True, slots=True)
class ComparisonResponse:
    """Structured cross-video comparison report with verified per-point citations."""

    topic_or_question: str
    answer_status: AnswerStatus
    evidence_strength: EvidenceStrength
    common_points: list[ComparisonPoint] = field(default_factory=list)
    differences: list[ComparisonPoint] = field(default_factory=list)
    unique_claims: dict[str, list[ComparisonPoint]] = field(default_factory=dict)
    unresolved_questions: list[str] = field(default_factory=list)
    contributing_videos: list[str] = field(default_factory=list)
    non_contributing_videos: list[str] = field(default_factory=list)
    limitations: list[str] = field(default_factory=list)
    error_category: str | None = None
    error_message: str | None = None
    evidence_items: list[EvidenceItem] = field(default_factory=list)


@dataclass(slots=True)
class ContradictionCandidate:
    """Cautiously flagged candidate conflict with verified evidence on both sides."""

    candidate_id: str
    claim_a: str
    claim_b: str
    video_id_a: str
    video_id_b: str
    source_video_a: str
    source_video_b: str
    start_sec_a: float | None
    end_sec_a: float | None
    start_sec_b: float | None
    end_sec_b: float | None
    timestamp_url_a: str | None
    timestamp_url_b: str | None
    excerpt_a: str
    excerpt_b: str
    citation_a: Citation
    citation_b: Citation
    conflict_explanation: str
    label: ContradictionLabel
    review_status: ReviewStatus = ReviewStatus.PENDING_REVIEW
    evidence_limitations: list[str] = field(default_factory=list)

    @property
    def classification(self) -> str:
        """Coarse category mapping to direct conflict, contextual difference, or uncertain."""
        if self.label == ContradictionLabel.POTENTIAL_CONTRADICTION:
            return "direct conflict"
        if self.label in (
            ContradictionLabel.DIFFERENT_CONTEXT,
            ContradictionLabel.DIFFERENT_PERSPECTIVES,
        ):
            return "contextual difference"
        return "uncertain"


@dataclass(frozen=True, slots=True)
class ContradictionReport:
    """Collection of candidate inter-source claim conflicts for human review."""

    topic_or_question: str
    status: AnswerStatus
    evidence_strength: EvidenceStrength
    candidates: list[ContradictionCandidate] = field(default_factory=list)
    summary_notes: list[str] = field(default_factory=list)
    limitations: list[str] = field(default_factory=list)
    error_category: str | None = None
    error_message: str | None = None
    evidence_items: list[EvidenceItem] = field(default_factory=list)
