"""Day 3 evidence-grounded Q&A, citation validation, comparison, and contradiction services."""

from vidscope.answering.answer_engine import AnswerEngine, INSUFFICIENT_EVIDENCE_MESSAGE
from vidscope.answering.citation_validator import (
    CitationReference,
    CitationValidator,
    format_citation_label,
)
from vidscope.answering.comparison import CrossVideoComparisonService
from vidscope.answering.contradictions import ContradictionDetector
from vidscope.answering.evidence_retriever import (
    MultiVideoEvidenceRetriever,
    ScopedEvidenceBundle,
)
from vidscope.answering.llm_client import (
    GeminiStructuredClient,
    describe_generation_failure,
)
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
    SufficiencyState,
)
from vidscope.answering.sufficiency import (
    EvidenceSufficiencyEvaluator,
    THRESHOLDS_DOCUMENTATION,
)

__all__ = [
    "AnswerEngine",
    "AnswerResponse",
    "AnswerStatus",
    "Citation",
    "CitationReference",
    "CitationValidator",
    "ComparisonPoint",
    "ComparisonResponse",
    "ContradictionCandidate",
    "ContradictionDetector",
    "ContradictionLabel",
    "ContradictionReport",
    "CrossVideoComparisonService",
    "EvidenceItem",
    "EvidenceStrength",
    "EvidenceSufficiencyEvaluator",
    "GeminiStructuredClient",
    "INSUFFICIENT_EVIDENCE_MESSAGE",
    "MultiVideoEvidenceRetriever",
    "ReviewStatus",
    "ScopedEvidenceBundle",
    "SufficiencyAssessment",
    "SufficiencyState",
    "THRESHOLDS_DOCUMENTATION",
    "describe_generation_failure",
    "format_citation_label",
]
