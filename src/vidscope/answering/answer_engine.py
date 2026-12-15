"""Evidence-grounded question answering service with deterministic sufficiency and citation gating."""

from __future__ import annotations

import re
from collections.abc import Sequence

from vidscope.answering.citation_validator import (
    CitationValidator,
    extract_inline_evidence_ids,
)
from vidscope.answering.evidence_retriever import MultiVideoEvidenceRetriever, ScopedEvidenceBundle
from vidscope.answering.llm_client import (
    GeminiStructuredClient,
    describe_generation_failure,
)
from vidscope.answering.models import (
    AnswerResponse,
    AnswerStatus,
    Citation,
    ComparisonPoint,
    EvidenceStrength,
)
from vidscope.answering.prompts import (
    EVIDENCE_GROUNDED_SYSTEM_INSTRUCTION,
    LLMAnswerPayload,
    build_answer_prompt,
    build_evidence_context,
)
from vidscope.answering.sufficiency import EvidenceSufficiencyEvaluator
from vidscope.core.config import Settings, get_settings
from vidscope.core.exceptions import GenerationError, SearchError
from vidscope.core.logging import get_logger
from vidscope.db.repository import VideoRepository
from vidscope.retrieval.hybrid_search import HybridSearchService
from vidscope.retrieval.models import SearchMode

logger = get_logger("answering.answer_engine")

INSUFFICIENT_EVIDENCE_MESSAGE = "I could not find sufficient evidence in the selected videos."


def _group_citations_by_video(citations: Sequence[Citation]) -> dict[str, list[Citation]]:
    grouped: dict[str, list[Citation]] = {}
    for citation in citations:
        grouped.setdefault(citation.video_id, []).append(citation)
    return grouped


def _dedupe_preserve_order(values: Sequence[str]) -> list[str]:
    seen: set[str] = set()
    ordered: list[str] = []
    for val in values:
        cleaned = (val or "").strip()
        if cleaned and cleaned not in seen:
            seen.add(cleaned)
            ordered.append(cleaned)
    return ordered


def _scrub_rejected_references(answer_text: str, rejected_ids: Sequence[str]) -> str:
    cleaned = answer_text
    for rejected_id in rejected_ids:
        pattern = re.compile(rf"\[?\b{re.escape(rejected_id)}\b\]?", re.IGNORECASE)
        cleaned = pattern.sub("[unverified citation removed]", cleaned)
    return cleaned


class AnswerEngine:
    """Orchestrates workspace-scoped retrieval, sufficiency assessment, Gemini generation, and citation verification."""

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

    def _video_contribution_labels(
        self,
        bundle: ScopedEvidenceBundle,
        *,
        qualifying_only: bool = True,
    ) -> tuple[list[str], list[str]]:
        if not bundle.selected_videos:
            return [], []

        if qualifying_only:
            qualifying_ids = self._sufficiency.qualifying_video_ids(bundle.evidence_items)
        else:
            qualifying_ids = set(bundle.contributing_video_ids)

        contributing = [
            bundle.video_labels[v.id]
            for v in bundle.selected_videos
            if v.id in qualifying_ids
        ]
        non_contributing = [
            bundle.video_labels[v.id]
            for v in bundle.selected_videos
            if v.id not in qualifying_ids
        ]
        return contributing, non_contributing

    def answer(
        self,
        question: str,
        *,
        workspace_id: str,
        selected_video_ids: Sequence[str] | None = None,
        max_segments: int | None = None,
        mode: SearchMode = SearchMode.HYBRID,
    ) -> AnswerResponse:
        """Answer a research question strictly from retrieved evidence in the selected workspace/videos."""
        cleaned_question = (question or "").strip()
        if not cleaned_question:
            raise SearchError("Please provide a non-empty research question.")

        bundle = self._retriever.retrieve(
            cleaned_question,
            workspace_id=workspace_id,
            selected_video_ids=selected_video_ids,
            max_segments=max_segments or self._settings.qa_max_evidence_segments,
            mode=mode,
        )

        target_video_ids = [v.id for v in bundle.selected_videos]
        initial_sufficiency = self._sufficiency.evaluate(
            bundle.evidence_items,
            selected_video_ids=target_video_ids,
        )

        contributing_labels, non_contributing_labels = self._video_contribution_labels(
            bundle,
            qualifying_only=True,
        )

        if not initial_sufficiency.is_sufficient:
            limitations = list(bundle.notes) + list(initial_sufficiency.missing_aspects)
            limitations.append(
                "Try narrowing your question, selecting more relevant videos, or checking the Evidence Inspector below."
            )
            return AnswerResponse(
                question=cleaned_question,
                answer_text=INSUFFICIENT_EVIDENCE_MESSAGE,
                answer_status=AnswerStatus.INSUFFICIENT_EVIDENCE,
                evidence_strength=initial_sufficiency.strength,
                sufficiency=initial_sufficiency,
                key_points=[],
                citations=[],
                citations_by_video={},
                contributing_videos=contributing_labels,
                non_contributing_videos=non_contributing_labels,
                limitations=_dedupe_preserve_order(limitations),
                confidence_note=(
                    "Heuristic rating (Insufficient evidence; non-calibrated retrieval threshold)."
                ),
                evidence_count=len(bundle.evidence_items),
                evidence_items=list(bundle.evidence_items),
            )

        evidence_context, prompt_items = build_evidence_context(
            bundle.evidence_items,
            max_chars=self._settings.qa_max_context_chars,
        )
        prompt = build_answer_prompt(cleaned_question, evidence_context)

        try:
            payload = self._llm_client.generate_structured(
                prompt,
                response_model=LLMAnswerPayload,
                system_instruction=EVIDENCE_GROUNDED_SYSTEM_INSTRUCTION,
            )
        except GenerationError as exc:
            error_category, user_message, failure_notes = describe_generation_failure(
                exc, retrieved_count=len(bundle.evidence_items)
            )
            logger.warning("Structured answer generation failed (%s): %s", error_category, exc)
            limitations = list(initial_sufficiency.missing_aspects) + failure_notes
            return AnswerResponse(
                question=cleaned_question,
                answer_text=user_message,
                answer_status=AnswerStatus.GENERATION_FAILED,
                evidence_strength=initial_sufficiency.strength,
                sufficiency=initial_sufficiency,
                key_points=[],
                citations=[],
                citations_by_video={},
                contributing_videos=contributing_labels,
                non_contributing_videos=non_contributing_labels,
                limitations=_dedupe_preserve_order(limitations),
                error_category=error_category,
                evidence_count=len(bundle.evidence_items),
                evidence_items=list(bundle.evidence_items),
            )

        inline_ids = extract_inline_evidence_ids(payload.answer_text)
        key_point_raw_ids = [
            ref
            for kp in payload.key_points
            for ref in (list(kp.cited_evidence_ids) + extract_inline_evidence_ids(kp.statement))
        ]
        requested_ids = _dedupe_preserve_order(
            list(payload.cited_evidence_ids) + inline_ids + key_point_raw_ids
        )
        allowed_ids = {v.id for v in bundle.selected_videos} if selected_video_ids else None

        valid_citations, rejected_ids = self._citation_validator.validate_evidence_ids(
            requested_ids,
            prompt_items,
            workspace_id=workspace_id,
            allowed_video_ids=allowed_ids,
            strict=False,
        )

        validated_key_points: list[ComparisonPoint] = []
        omitted_key_points = 0
        for kp in payload.key_points:
            kp_text = (kp.statement or "").strip()
            if not kp_text:
                continue
            kp_refs = _dedupe_preserve_order(
                list(kp.cited_evidence_ids) + extract_inline_evidence_ids(kp_text)
            )
            kp_valid, _ = self._citation_validator.validate_evidence_ids(
                kp_refs,
                prompt_items,
                workspace_id=workspace_id,
                allowed_video_ids=allowed_ids,
                strict=False,
            )
            if not kp_valid:
                omitted_key_points += 1
                continue
            validated_key_points.append(
                ComparisonPoint(
                    statement=_scrub_rejected_references(kp_text, rejected_ids),
                    citation_ids=[c.citation_id for c in kp_valid],
                    citations=kp_valid,
                    video_ids=list(dict.fromkeys(c.video_id for c in kp_valid)),
                )
            )

        final_sufficiency = self._sufficiency.evaluate(
            bundle.evidence_items,
            selected_video_ids=target_video_ids,
            uncovered_aspects=payload.uncovered_aspects,
            llm_declared_insufficient=(payload.coverage_status == "insufficient_evidence"),
        )

        limitations = list(bundle.notes) + list(final_sufficiency.missing_aspects) + list(payload.limitations)

        if rejected_ids:
            limitations.append(
                f"Rejected unverified or out-of-context citation reference(s): {', '.join(rejected_ids)}."
            )
        if omitted_key_points > 0:
            limitations.append(
                f"Omitted {omitted_key_points} key point(s) lacking verified transcript citations."
            )

        confidence_note = (
            f"Heuristic rating ({final_sufficiency.strength.value} / "
            f"{final_sufficiency.sufficiency_state.value}) from observable retrieval signals; "
            "not a statistically calibrated probability."
        )

        # Case 1: Model declared insufficient evidence, or sufficiency downgraded to insufficient.
        if payload.coverage_status == "insufficient_evidence" or not final_sufficiency.is_sufficient:
            model_note = (payload.answer_text or "").strip()
            answer_text = INSUFFICIENT_EVIDENCE_MESSAGE
            if model_note and INSUFFICIENT_EVIDENCE_MESSAGE.lower() not in model_note.lower():
                limitations.append(f"Model assessment: {_scrub_rejected_references(model_note, rejected_ids)}")
            return AnswerResponse(
                question=cleaned_question,
                answer_text=answer_text,
                answer_status=AnswerStatus.INSUFFICIENT_EVIDENCE,
                evidence_strength=EvidenceStrength.INSUFFICIENT,
                sufficiency=final_sufficiency,
                key_points=[],
                citations=valid_citations,
                citations_by_video=_group_citations_by_video(valid_citations),
                contributing_videos=contributing_labels,
                non_contributing_videos=non_contributing_labels,
                limitations=_dedupe_preserve_order(limitations),
                confidence_note=confidence_note,
                evidence_count=len(bundle.evidence_items),
                evidence_items=list(bundle.evidence_items),
            )

        # Case 2: Model claimed an answer, yet produced zero DB-verified citations -> refuse unsupported claims.
        if not valid_citations:
            limitations.append(
                "Withheld answer because no database-verified evidence citations backed the generated claims."
            )
            withheld_sufficiency = self._sufficiency.evaluate(
                bundle.evidence_items,
                selected_video_ids=target_video_ids,
                uncovered_aspects=payload.uncovered_aspects,
                llm_declared_insufficient=True,
            )
            return AnswerResponse(
                question=cleaned_question,
                answer_text=INSUFFICIENT_EVIDENCE_MESSAGE,
                answer_status=AnswerStatus.INSUFFICIENT_EVIDENCE,
                evidence_strength=EvidenceStrength.INSUFFICIENT,
                sufficiency=withheld_sufficiency,
                key_points=[],
                citations=[],
                citations_by_video={},
                contributing_videos=contributing_labels,
                non_contributing_videos=non_contributing_labels,
                limitations=_dedupe_preserve_order(limitations),
                confidence_note=(
                    "Heuristic rating (Insufficient evidence; answer withheld without verified citations)."
                ),
                evidence_count=len(bundle.evidence_items),
                evidence_items=list(bundle.evidence_items),
            )

        cleaned_answer_text = _scrub_rejected_references(payload.answer_text.strip(), rejected_ids)
        if not cleaned_answer_text:
            cleaned_answer_text = INSUFFICIENT_EVIDENCE_MESSAGE

        if (
            payload.coverage_status == "partially_answered"
            or final_sufficiency.strength == EvidenceStrength.LIMITED
            or bool(final_sufficiency.missing_aspects)
            or bool(rejected_ids)
            or omitted_key_points > 0
        ):
            status = AnswerStatus.PARTIALLY_ANSWERED
        else:
            status = AnswerStatus.ANSWERED

        return AnswerResponse(
            question=cleaned_question,
            answer_text=cleaned_answer_text,
            answer_status=status,
            evidence_strength=final_sufficiency.strength,
            sufficiency=final_sufficiency,
            key_points=validated_key_points,
            citations=valid_citations,
            citations_by_video=_group_citations_by_video(valid_citations),
            contributing_videos=contributing_labels,
            non_contributing_videos=non_contributing_labels,
            limitations=_dedupe_preserve_order(limitations),
            confidence_note=confidence_note,
            evidence_count=len(bundle.evidence_items),
            evidence_items=list(bundle.evidence_items),
        )
