"""Cautious candidate contradiction detection grounded in paired verified evidence."""

from __future__ import annotations

from collections.abc import Sequence

from vidscope.answering.citation_validator import CitationValidator
from vidscope.answering.evidence_retriever import MultiVideoEvidenceRetriever
from vidscope.answering.llm_client import (
    GeminiStructuredClient,
    describe_generation_failure,
)
from vidscope.answering.models import (
    AnswerStatus,
    ContradictionCandidate,
    ContradictionLabel,
    ContradictionReport,
    EvidenceStrength,
    ReviewStatus,
)
from vidscope.answering.prompts import (
    CONTRADICTION_SYSTEM_INSTRUCTION,
    LLMContradictionPayload,
    build_contradiction_prompt,
    build_evidence_context,
)
from vidscope.answering.sufficiency import EvidenceSufficiencyEvaluator
from vidscope.core.config import Settings, get_settings
from vidscope.core.exceptions import CitationValidationError, GenerationError, SearchError
from vidscope.core.logging import get_logger
from vidscope.db.repository import VideoRepository
from vidscope.retrieval.hybrid_search import HybridSearchService

logger = get_logger("answering.contradictions")

_LABEL_BY_VALUE: dict[str, ContradictionLabel] = {
    label.value: label for label in ContradictionLabel
}


def _dedupe_str(values: Sequence[str]) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for val in values:
        cleaned = (val or "").strip()
        if cleaned and cleaned not in seen:
            seen.add(cleaned)
            out.append(cleaned)
    return out


class ContradictionDetector:
    """Identifies cautious candidate claim conflicts requiring verified evidence on both sides."""

    def __init__(
        self,
        *,
        search_service: HybridSearchService,
        repository: VideoRepository,
        llm_client: GeminiStructuredClient | None = None,
        citation_validator: CitationValidator | None = None,
        sufficiency_evaluator: EvidenceSufficiencyEvaluator | None = None,
        retriever: MultiVideoEvidenceRetriever | None = None,
        settings: Settings | None = None,
    ) -> None:
        self._settings = settings or get_settings()
        self._retriever = retriever or MultiVideoEvidenceRetriever(
            search_service=search_service,
            repository=repository,
            settings=self._settings,
        )
        self._llm_client = llm_client or GeminiStructuredClient(settings=self._settings)
        self._citation_validator = citation_validator or CitationValidator()
        self._sufficiency = sufficiency_evaluator or EvidenceSufficiencyEvaluator(
            settings=self._settings
        )

    def detect(
        self,
        topic_or_question: str,
        *,
        workspace_id: str,
        selected_video_ids: Sequence[str] | None = None,
        max_segments: int | None = None,
        require_cross_video: bool = True,
    ) -> ContradictionReport:
        """Analyze retrieved segments for cautious candidate conflicts with human review state."""
        cleaned_topic = (topic_or_question or "").strip()
        if not cleaned_topic:
            raise SearchError("Please provide a topic or claim focus for contradiction analysis.")

        default_limit = max(self._settings.qa_max_evidence_segments, 14)
        bundle = self._retriever.retrieve(
            cleaned_topic,
            workspace_id=workspace_id,
            selected_video_ids=selected_video_ids,
            max_segments=max_segments or default_limit,
        )

        target_video_ids = [v.id for v in bundle.selected_videos]
        sufficiency = self._sufficiency.evaluate(
            bundle.evidence_items,
            selected_video_ids=target_video_ids,
        )

        baseline_note = (
            "Candidate findings compare statements across retrieved transcript excerpts; "
            "they are intended for human review and do not establish external factual truth."
        )

        if not sufficiency.is_sufficient:
            limitations = list(bundle.notes) + list(sufficiency.missing_aspects)
            limitations.append(
                "Insufficient qualifying transcript evidence was found to assess candidate contradictions."
            )
            return ContradictionReport(
                topic_or_question=cleaned_topic,
                status=AnswerStatus.INSUFFICIENT_EVIDENCE,
                evidence_strength=sufficiency.strength,
                candidates=[],
                summary_notes=[baseline_note],
                limitations=_dedupe_str(limitations),
                evidence_items=list(bundle.evidence_items),
            )

        distinct_contributing_videos = len(
            self._sufficiency.qualifying_video_ids(bundle.evidence_items)
        )
        if require_cross_video and len(bundle.selected_videos) >= 2 and distinct_contributing_videos < 2:
            limitations = list(bundle.notes) + list(sufficiency.missing_aspects)
            limitations.append(
                "Fewer than two videos contributed qualifying evidence on this topic, so cross-video contradiction comparison is limited."
            )
            return ContradictionReport(
                topic_or_question=cleaned_topic,
                status=AnswerStatus.INSUFFICIENT_EVIDENCE,
                evidence_strength=EvidenceStrength.INSUFFICIENT,
                candidates=[],
                summary_notes=[baseline_note],
                limitations=_dedupe_str(limitations),
                evidence_items=list(bundle.evidence_items),
            )

        evidence_context, prompt_items = build_evidence_context(
            bundle.evidence_items,
            max_chars=self._settings.qa_max_context_chars,
        )
        prompt = build_contradiction_prompt(cleaned_topic, evidence_context)

        try:
            payload = self._llm_client.generate_structured(
                prompt,
                response_model=LLMContradictionPayload,
                system_instruction=CONTRADICTION_SYSTEM_INSTRUCTION,
            )
        except GenerationError as exc:
            error_category, user_message, failure_notes = describe_generation_failure(
                exc, retrieved_count=len(bundle.evidence_items)
            )
            logger.warning("Contradiction detection generation failed (%s): %s", error_category, exc)
            limitations = list(sufficiency.missing_aspects) + failure_notes
            return ContradictionReport(
                topic_or_question=cleaned_topic,
                status=AnswerStatus.GENERATION_FAILED,
                evidence_strength=sufficiency.strength,
                candidates=[],
                summary_notes=[baseline_note],
                limitations=_dedupe_str(limitations),
                error_category=error_category,
                error_message=user_message,
                evidence_items=list(bundle.evidence_items),
            )

        evidence_index = self._citation_validator.build_evidence_index(prompt_items)
        allowed_ids = {v.id for v in bundle.selected_videos} if selected_video_ids else None

        candidates: list[ContradictionCandidate] = []
        seen_pairs: set[frozenset[int]] = set()
        rejected_count = 0
        limitations = list(bundle.notes) + list(sufficiency.missing_aspects)

        for raw in payload.candidates:
            claim_a = (raw.claim_a or "").strip()
            claim_b = (raw.claim_b or "").strip()
            explanation = (raw.conflict_explanation or "").strip()
            if not claim_a or not claim_b or not explanation:
                rejected_count += 1
                continue

            try:
                citation_a = self._citation_validator.validate_citation(
                    raw.evidence_id_a,
                    evidence_index,
                    workspace_id=workspace_id,
                    allowed_video_ids=allowed_ids,
                )
                citation_b = self._citation_validator.validate_citation(
                    raw.evidence_id_b,
                    evidence_index,
                    workspace_id=workspace_id,
                    allowed_video_ids=allowed_ids,
                )
            except CitationValidationError:
                rejected_count += 1
                continue

            if citation_a.segment_id == citation_b.segment_id:
                rejected_count += 1
                continue

            if require_cross_video and len(bundle.selected_videos) >= 2 and citation_a.video_id == citation_b.video_id:
                rejected_count += 1
                continue

            pair_key = frozenset({citation_a.segment_id, citation_b.segment_id})
            if pair_key in seen_pairs:
                continue
            seen_pairs.add(pair_key)

            label = _LABEL_BY_VALUE.get(raw.label, ContradictionLabel.INSUFFICIENT_CONTEXT)
            low_seg = min(citation_a.segment_id, citation_b.segment_id)
            high_seg = max(citation_a.segment_id, citation_b.segment_id)
            candidate_id = f"cand_{low_seg}_{high_seg}"

            candidates.append(
                ContradictionCandidate(
                    candidate_id=candidate_id,
                    claim_a=claim_a,
                    claim_b=claim_b,
                    video_id_a=citation_a.video_id,
                    video_id_b=citation_b.video_id,
                    source_video_a=bundle.video_labels.get(citation_a.video_id, citation_a.video_title),
                    source_video_b=bundle.video_labels.get(citation_b.video_id, citation_b.video_title),
                    start_sec_a=citation_a.start_sec,
                    end_sec_a=citation_a.end_sec,
                    start_sec_b=citation_b.start_sec,
                    end_sec_b=citation_b.end_sec,
                    timestamp_url_a=citation_a.timestamp_url,
                    timestamp_url_b=citation_b.timestamp_url,
                    excerpt_a=citation_a.cited_text,
                    excerpt_b=citation_b.cited_text,
                    citation_a=citation_a,
                    citation_b=citation_b,
                    conflict_explanation=explanation,
                    label=label,
                    review_status=ReviewStatus.PENDING_REVIEW,
                    evidence_limitations=[
                        f"Comparison relies strictly on excerpts {citation_a.citation_id} and {citation_b.citation_id}; does not establish external factual truth.",
                        f"Cautious classification: {label.value}. Verify context, definitions, and scope in the linked timestamps.",
                    ],
                )
            )

        if rejected_count > 0:
            limitations.append(
                f"Filtered out {rejected_count} incomplete or unverified contradiction candidate(s)."
            )

        has_potential_conflict = any(
            c.label == ContradictionLabel.POTENTIAL_CONTRADICTION for c in candidates
        )
        if has_potential_conflict:
            sufficiency = self._sufficiency.evaluate(
                bundle.evidence_items,
                selected_video_ids=target_video_ids,
                has_contradiction=True,
            )

        summary_notes = _dedupe_str([baseline_note] + list(payload.summary_notes))
        status = (
            AnswerStatus.PARTIALLY_ANSWERED
            if (limitations and candidates) or sufficiency.strength == EvidenceStrength.LIMITED
            else AnswerStatus.ANSWERED
        )

        return ContradictionReport(
            topic_or_question=cleaned_topic,
            status=status,
            evidence_strength=sufficiency.strength,
            candidates=candidates,
            summary_notes=summary_notes,
            limitations=_dedupe_str(limitations),
            evidence_items=list(bundle.evidence_items),
        )
