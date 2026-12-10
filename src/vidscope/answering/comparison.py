"""Cross-video comparison service grounded strictly in cited transcript segments."""

from __future__ import annotations

from collections.abc import Sequence

from vidscope.answering.citation_validator import (
    CitationValidator,
    extract_inline_evidence_ids,
)
from vidscope.answering.evidence_retriever import MultiVideoEvidenceRetriever
from vidscope.answering.llm_client import (
    GeminiStructuredClient,
    describe_generation_failure,
)
from vidscope.answering.models import (
    AnswerStatus,
    ComparisonPoint,
    ComparisonResponse,
    EvidenceStrength,
)
from vidscope.answering.prompts import (
    COMPARISON_SYSTEM_INSTRUCTION,
    LLMComparisonPayload,
    LLMComparisonPointPayload,
    build_comparison_prompt,
    build_evidence_context,
)
from vidscope.answering.sufficiency import EvidenceSufficiencyEvaluator
from vidscope.core.config import Settings, get_settings
from vidscope.core.exceptions import GenerationError, SearchError
from vidscope.core.logging import get_logger
from vidscope.db.repository import VideoRepository
from vidscope.retrieval.hybrid_search import HybridSearchService

logger = get_logger("answering.comparison")


def _dedupe_str(values: Sequence[str]) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for val in values:
        cleaned = (val or "").strip()
        if cleaned and cleaned not in seen:
            seen.add(cleaned)
            out.append(cleaned)
    return out


class CrossVideoComparisonService:
    """Compares explanations, arguments, and unique claims across two or more videos."""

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

    def _validate_point(
        self,
        point: LLMComparisonPointPayload,
        prompt_items,
        *,
        workspace_id: str,
        allowed_video_ids: set[str],
        rejected_bucket: list[str],
    ) -> ComparisonPoint | None:
        statement = (point.statement or "").strip()
        if not statement:
            return None

        raw_ids = list(point.cited_evidence_ids) + extract_inline_evidence_ids(statement)
        valid_citations, rejected_ids = self._citation_validator.validate_evidence_ids(
            raw_ids,
            prompt_items,
            workspace_id=workspace_id,
            allowed_video_ids=allowed_video_ids,
            strict=False,
        )
        rejected_bucket.extend(rejected_ids)
        if not valid_citations:
            return None

        citation_ids = [c.citation_id for c in valid_citations]
        video_ids = list(dict.fromkeys(c.video_id for c in valid_citations))
        return ComparisonPoint(
            statement=statement,
            citation_ids=citation_ids,
            citations=valid_citations,
            video_ids=video_ids,
        )

    def compare(
        self,
        topic_or_question: str,
        *,
        workspace_id: str,
        selected_video_ids: Sequence[str] | None = None,
        max_segments: int | None = None,
    ) -> ComparisonResponse:
        """Compare multiple videos on a topic, verifying every point's transcript citations."""
        cleaned_topic = (topic_or_question or "").strip()
        if not cleaned_topic:
            raise SearchError("Please provide a comparison topic or question.")

        if selected_video_ids is not None and len(set(selected_video_ids)) < 2:
            raise SearchError("Cross-video comparison requires at least two distinct videos.")

        # Allocate slightly more evidence segments when comparing across videos.
        default_limit = max(self._settings.qa_max_evidence_segments, 14)
        bundle = self._retriever.retrieve(
            cleaned_topic,
            workspace_id=workspace_id,
            selected_video_ids=selected_video_ids,
            max_segments=max_segments or default_limit,
        )

        if len(bundle.selected_videos) < 2:
            raise SearchError("Cross-video comparison requires at least two videos in the workspace.")

        target_video_ids = [v.id for v in bundle.selected_videos]
        qualifying_ids = self._sufficiency.qualifying_video_ids(bundle.evidence_items)
        contributing_labels = [
            bundle.video_labels[v.id] for v in bundle.selected_videos if v.id in qualifying_ids
        ]
        non_contributing_labels = [
            bundle.video_labels[v.id] for v in bundle.selected_videos if v.id not in qualifying_ids
        ]

        initial_sufficiency = self._sufficiency.evaluate(
            bundle.evidence_items,
            selected_video_ids=target_video_ids,
        )

        if not initial_sufficiency.is_sufficient:
            limitations = list(bundle.notes) + list(initial_sufficiency.missing_aspects)
            limitations.append(
                "Insufficient relevant evidence was retrieved across the selected videos to perform a reliable comparison."
            )
            return ComparisonResponse(
                topic_or_question=cleaned_topic,
                answer_status=AnswerStatus.INSUFFICIENT_EVIDENCE,
                evidence_strength=initial_sufficiency.strength,
                unresolved_questions=[
                    f"Could not compare '{cleaned_topic}' because qualifying evidence was not found."
                ],
                contributing_videos=contributing_labels,
                non_contributing_videos=non_contributing_labels,
                limitations=_dedupe_str(limitations),
                evidence_items=list(bundle.evidence_items),
            )

        evidence_context, prompt_items = build_evidence_context(
            bundle.evidence_items,
            max_chars=self._settings.qa_max_context_chars,
        )
        prompt = build_comparison_prompt(cleaned_topic, evidence_context)

        try:
            payload = self._llm_client.generate_structured(
                prompt,
                response_model=LLMComparisonPayload,
                system_instruction=COMPARISON_SYSTEM_INSTRUCTION,
            )
        except GenerationError as exc:
            error_category, user_message, failure_notes = describe_generation_failure(
                exc, retrieved_count=len(bundle.evidence_items)
            )
            logger.warning("Cross-video comparison generation failed (%s): %s", error_category, exc)
            limitations = list(initial_sufficiency.missing_aspects) + failure_notes
            return ComparisonResponse(
                topic_or_question=cleaned_topic,
                answer_status=AnswerStatus.GENERATION_FAILED,
                evidence_strength=initial_sufficiency.strength,
                contributing_videos=contributing_labels,
                non_contributing_videos=non_contributing_labels,
                limitations=_dedupe_str(limitations),
                error_category=error_category,
                error_message=user_message,
                evidence_items=list(bundle.evidence_items),
            )

        allowed_ids = {v.id for v in bundle.selected_videos}
        rejected_refs: list[str] = []
        omitted_uncited = 0

        common_points: list[ComparisonPoint] = []
        for point in payload.common_points:
            validated = self._validate_point(
                point,
                prompt_items,
                workspace_id=workspace_id,
                allowed_video_ids=allowed_ids,
                rejected_bucket=rejected_refs,
            )
            if validated is not None:
                common_points.append(validated)
            else:
                omitted_uncited += 1

        differences: list[ComparisonPoint] = []
        for point in payload.differences:
            validated = self._validate_point(
                point,
                prompt_items,
                workspace_id=workspace_id,
                allowed_video_ids=allowed_ids,
                rejected_bucket=rejected_refs,
            )
            if validated is not None:
                differences.append(validated)
            else:
                omitted_uncited += 1

        unique_claims: dict[str, list[ComparisonPoint]] = {}
        for group in payload.unique_claims:
            for claim in group.claims:
                validated = self._validate_point(
                    claim,
                    prompt_items,
                    workspace_id=workspace_id,
                    allowed_video_ids=allowed_ids,
                    rejected_bucket=rejected_refs,
                )
                if validated is None:
                    omitted_uncited += 1
                    continue
                if len(validated.video_ids) != 1:
                    omitted_uncited += 1
                    continue
                resolved_label = bundle.video_labels.get(
                    validated.video_ids[0],
                    validated.citations[0].video_title,
                )
                unique_claims.setdefault(resolved_label, []).append(validated)

        limitations = list(bundle.notes) + list(initial_sufficiency.missing_aspects) + list(payload.limitations)
        if rejected_refs:
            limitations.append(
                f"Rejected unverified evidence reference(s) during comparison: {', '.join(_dedupe_str(rejected_refs))}."
            )
        if omitted_uncited > 0:
            limitations.append(
                f"Omitted {omitted_uncited} comparison claim(s) lacking valid database-verified citations."
            )

        has_any_findings = bool(common_points or differences or any(unique_claims.values()))
        if payload.coverage_status == "insufficient_evidence" or not has_any_findings:
            status = AnswerStatus.INSUFFICIENT_EVIDENCE
            strength = EvidenceStrength.INSUFFICIENT
        elif (
            payload.coverage_status == "partially_answered"
            or len(contributing_labels) < len(bundle.selected_videos)
            or initial_sufficiency.strength == EvidenceStrength.LIMITED
            or omitted_uncited > 0
        ):
            status = AnswerStatus.PARTIALLY_ANSWERED
            strength = initial_sufficiency.strength
        else:
            status = AnswerStatus.ANSWERED
            strength = initial_sufficiency.strength

        return ComparisonResponse(
            topic_or_question=cleaned_topic,
            answer_status=status,
            evidence_strength=strength,
            common_points=common_points,
            differences=differences,
            unique_claims=unique_claims,
            unresolved_questions=_dedupe_str(payload.unresolved_questions),
            contributing_videos=contributing_labels,
            non_contributing_videos=non_contributing_labels,
            limitations=_dedupe_str(limitations),
            evidence_items=list(bundle.evidence_items),
        )
