"""Typed research report domain models with strict citation provenance and JSON round-trip helpers."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from enum import Enum

from vidscope.answering.models import (
    AnswerStatus,
    Citation,
    EvidenceStrength,
    SufficiencyState,
)


class ReportType(str, Enum):
    """Supported research report formats in VIDSCOPE AI."""

    SINGLE_VIDEO = "single_video"
    MULTI_VIDEO_COMPARATIVE = "multi_video_comparative"
    TOPIC_RESEARCH = "topic_research"
    CONCEPT_EXPLORATION = "concept_exploration"


class ReportProvenance(str, Enum):
    """Distinguishes direct speaker transcript claims from interpretations."""

    DIRECT = "direct"
    PARAPHRASED = "paraphrased"
    MODEL_INFERRED = "model_inferred"


@dataclass(frozen=True, slots=True)
class ReportClaim:
    """Single factual or analytical claim backed by database-verified citations."""

    statement: str
    provenance: ReportProvenance
    citation_ids: list[str]
    citations: list[Citation] = field(default_factory=list)


@dataclass(frozen=True, slots=True)
class ReportConceptItem:
    """Important concept surfaced inside the report with verified citations."""

    name: str
    node_type: str
    description: str
    provenance: ReportProvenance
    citations: list[Citation] = field(default_factory=list)


@dataclass(frozen=True, slots=True)
class SourceVideoFinding:
    """Per-source findings section grounded in a single video's retrieved segments."""

    video_id: str
    video_title: str
    youtube_id: str | None
    summary: str
    findings: list[ReportClaim] = field(default_factory=list)


@dataclass(frozen=True, slots=True)
class ReportDisagreement:
    """Conservative disagreement entry backed by citations from differing statements."""

    topic: str
    claim_a: str
    claim_b: str
    label: str
    explanation: str
    citations: list[Citation] = field(default_factory=list)


@dataclass(frozen=True, slots=True)
class BibliographyEntry:
    """Verified bibliography item with direct clickable YouTube timestamp link."""

    citation_id: str
    video_id: str
    video_title: str
    segment_id: int
    timestamp_label: str
    timestamp_url: str | None
    excerpt: str


@dataclass(frozen=True, slots=True)
class ResearchReport:
    """Complete citation-validated research report exportable to Markdown and HTML."""

    report_id: str | None
    workspace_id: str
    report_type: ReportType
    title: str
    research_question: str
    generated_at_iso: str
    selected_video_ids: list[str]
    selected_video_titles: list[str]
    answer_status: AnswerStatus
    evidence_strength: EvidenceStrength
    sufficiency_state: SufficiencyState
    executive_summary: str
    main_findings: list[ReportClaim] = field(default_factory=list)
    important_concepts: list[ReportConceptItem] = field(default_factory=list)
    source_findings: list[SourceVideoFinding] = field(default_factory=list)
    similarities: list[ReportClaim] = field(default_factory=list)
    differences: list[ReportClaim] = field(default_factory=list)
    candidate_disagreements: list[ReportDisagreement] = field(default_factory=list)
    evidence_limitations: list[str] = field(default_factory=list)
    unanswered_questions: list[str] = field(default_factory=list)
    bibliography: list[BibliographyEntry] = field(default_factory=list)
    error_category: str | None = None
    error_message: str | None = None

    def to_json(self) -> str:
        """Serialize report cleanly for offline persistence and re-export."""
        return json.dumps(asdict(self), ensure_ascii=False)

    @classmethod
    def from_json(cls, payload_json: str, *, report_id: str | None = None) -> ResearchReport:
        """Deserialize a previously saved research report from JSON."""
        raw = json.loads(payload_json)

        def _cit(d: dict) -> Citation:
            return Citation(
                citation_id=d["citation_id"],
                video_id=d["video_id"],
                video_title=d["video_title"],
                youtube_video_id=d.get("youtube_video_id"),
                segment_id=int(d["segment_id"]),
                start_sec=d.get("start_sec"),
                end_sec=d.get("end_sec"),
                cited_text=d["cited_text"],
                timestamp_url=d.get("timestamp_url"),
                display_label=d["display_label"],
            )

        def _claim(d: dict) -> ReportClaim:
            return ReportClaim(
                statement=d["statement"],
                provenance=ReportProvenance(d["provenance"]),
                citation_ids=list(d.get("citation_ids", [])),
                citations=[_cit(c) for c in d.get("citations", [])],
            )

        return cls(
            report_id=report_id or raw.get("report_id"),
            workspace_id=raw["workspace_id"],
            report_type=ReportType(raw["report_type"]),
            title=raw["title"],
            research_question=raw["research_question"],
            generated_at_iso=raw["generated_at_iso"],
            selected_video_ids=list(raw.get("selected_video_ids", [])),
            selected_video_titles=list(raw.get("selected_video_titles", [])),
            answer_status=AnswerStatus(raw["answer_status"]),
            evidence_strength=EvidenceStrength(raw["evidence_strength"]),
            sufficiency_state=SufficiencyState(raw["sufficiency_state"]),
            executive_summary=raw["executive_summary"],
            main_findings=[_claim(c) for c in raw.get("main_findings", [])],
            important_concepts=[
                ReportConceptItem(
                    name=ic["name"],
                    node_type=ic["node_type"],
                    description=ic["description"],
                    provenance=ReportProvenance(ic["provenance"]),
                    citations=[_cit(c) for c in ic.get("citations", [])],
                )
                for ic in raw.get("important_concepts", [])
            ],
            source_findings=[
                SourceVideoFinding(
                    video_id=sf["video_id"],
                    video_title=sf["video_title"],
                    youtube_id=sf.get("youtube_id"),
                    summary=sf["summary"],
                    findings=[_claim(c) for c in sf.get("findings", [])],
                )
                for sf in raw.get("source_findings", [])
            ],
            similarities=[_claim(c) for c in raw.get("similarities", [])],
            differences=[_claim(c) for c in raw.get("differences", [])],
            candidate_disagreements=[
                ReportDisagreement(
                    topic=dis["topic"],
                    claim_a=dis["claim_a"],
                    claim_b=dis["claim_b"],
                    label=dis["label"],
                    explanation=dis["explanation"],
                    citations=[_cit(c) for c in dis.get("citations", [])],
                )
                for dis in raw.get("candidate_disagreements", [])
            ],
            evidence_limitations=list(raw.get("evidence_limitations", [])),
            unanswered_questions=list(raw.get("unanswered_questions", [])),
            bibliography=[
                BibliographyEntry(
                    citation_id=b["citation_id"],
                    video_id=b["video_id"],
                    video_title=b["video_title"],
                    segment_id=int(b["segment_id"]),
                    timestamp_label=b["timestamp_label"],
                    timestamp_url=b.get("timestamp_url"),
                    excerpt=b["excerpt"],
                )
                for b in raw.get("bibliography", [])
            ],
            error_category=raw.get("error_category"),
            error_message=raw.get("error_message"),
        )
