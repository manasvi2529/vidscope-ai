"""Evidence-backed research report generator reusing Day 3 retrieval and citation validation."""

from __future__ import annotations

from collections.abc import Sequence
from datetime import datetime, timezone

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
    Citation,
    EvidenceStrength,
    SufficiencyState,
)
from vidscope.answering.prompts import build_evidence_context, sanitize_untrusted_transcript
from vidscope.answering.sufficiency import EvidenceSufficiencyEvaluator
from vidscope.core.config import Settings, get_settings
from vidscope.core.exceptions import (
    CitationValidationError,
    GenerationError,
    SearchError,
)
from vidscope.core.logging import get_logger
from vidscope.db.repository import VideoRepository
from vidscope.ingestion.validator import format_timestamp
from vidscope.knowledge.queries import KnowledgeGraphQueryService
from vidscope.knowledge.repository import KnowledgeGraphRepository
from vidscope.reports.models import (
    BibliographyEntry,
    ReportClaim,
    ReportConceptItem,
    ReportDisagreement,
    ReportProvenance,
    ReportType,
    ResearchReport,
    SourceVideoFinding,
)
from vidscope.reports.prompts import (
    LLMResearchReportPayload,
    RESEARCH_REPORT_SYSTEM_INSTRUCTION,
    build_research_report_prompt,
)
from vidscope.retrieval.hybrid_search import HybridSearchService

logger = get_logger("reports.report_generator")

_PROV_MAP = {p.value: p for p in ReportProvenance}


def _dedupe_str(values: Sequence[str]) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for v in values:
        cleaned = (v or "").strip()
        if cleaned and cleaned not in seen:
            seen.add(cleaned)
            out.append(cleaned)
    return out


class ResearchReportService:
    """Generates, citation-validates, and persists traceable multi-video research reports."""

    def __init__(
        self,
        *,
        search_service: HybridSearchService,
        video_repository: VideoRepository,
        kg_repository: KnowledgeGraphRepository | None = None,
        kg_query_service: KnowledgeGraphQueryService | None = None,
        llm_client: GeminiStructuredClient | None = None,
        citation_validator: CitationValidator | None = None,
        sufficiency_evaluator: EvidenceSufficiencyEvaluator | None = None,
        retriever: MultiVideoEvidenceRetriever | None = None,
        settings: Settings | None = None,
    ) -> None:
        self._settings = settings or get_settings()
        self._video_repo = video_repository
        self._kg_repo = kg_repository
        self._kg_query = kg_query_service or (
            KnowledgeGraphQueryService(kg_repository, settings=self._settings)
            if kg_repository is not None
            else None
        )
        self._retriever = retriever or MultiVideoEvidenceRetriever(
            search_service=search_service,
            repository=video_repository,
            settings=self._settings,
        )
        self._llm_client = llm_client or GeminiStructuredClient(settings=self._settings)
        self._citation_validator = citation_validator or CitationValidator()
        self._sufficiency = sufficiency_evaluator or EvidenceSufficiencyEvaluator(
            settings=self._settings
        )

    def _validate_claim_citations(
        self,
        *,
        raw_ids: Sequence[str],
        statement_text: str,
        prompt_items,
        workspace_id: str,
        allowed_video_ids: set[str],
        context_label: str,
    ) -> list[Citation]:
        combined = _dedupe_str(
            list(raw_ids) + extract_inline_evidence_ids(statement_text)
        )
        valid_citations, rejected_ids = self._citation_validator.validate_evidence_ids(
            combined,
            prompt_items,
            workspace_id=workspace_id,
            allowed_video_ids=allowed_video_ids,
            strict=False,
        )
        if rejected_ids:
            raise CitationValidationError(
                f"Report citation validation failed in {context_label}: unverified reference(s) {', '.join(rejected_ids)}."
            )
        if not valid_citations:
            raise CitationValidationError(
                f"Report citation validation failed in {context_label}: factual statement has no verified transcript citations."
            )
        return valid_citations

    def _build_optional_graph_context(
        self,
        *,
        workspace_id: str,
        research_question: str,
    ) -> str:
        if self._kg_query is None:
            return ""
        nodes = self._kg_query.search_concepts(
            workspace_id=workspace_id,
            query="",
            limit=12,
        )
        if not nodes:
            return ""
        q_tokens = {tok.lower() for tok in research_question.split() if len(tok) > 2}
        relevant = [
            n
            for n in nodes
            if not q_tokens
            or any(tok in n.canonical_name.lower() for tok in q_tokens)
        ][:6]
        if not relevant:
            relevant = nodes[:5]

        lines: list[str] = []
        for node in relevant:
            safe_name = sanitize_untrusted_transcript(node.canonical_name)
            safe_desc = sanitize_untrusted_transcript(node.description or "")
            lines.append(f"- Concept ({node.node_type.value}): {safe_name} — {safe_desc}")
        return "\n".join(lines)

    def generate(
        self,
        research_question: str,
        *,
        workspace_id: str,
        report_type: ReportType = ReportType.TOPIC_RESEARCH,
        selected_video_ids: Sequence[str] | None = None,
        max_segments: int | None = None,
        persist: bool = True,
    ) -> ResearchReport:
        """Generate and strictly validate a structured research report."""
        cleaned_q = (research_question or "").strip()
        if not cleaned_q:
            raise SearchError("Research question or topic cannot be empty.")

        if report_type == ReportType.SINGLE_VIDEO:
            if not selected_video_ids or len(set(selected_video_ids)) != 1:
                raise SearchError("Single-video report requires exactly one selected video.")
        elif report_type == ReportType.MULTI_VIDEO_COMPARATIVE:
            if selected_video_ids is not None and len(set(selected_video_ids)) < 2:
                raise SearchError("Multi-video comparative report requires at least two selected videos.")

        limit = max_segments or self._settings.report_max_evidence_segments
        bundle = self._retriever.retrieve(
            cleaned_q,
            workspace_id=workspace_id,
            selected_video_ids=selected_video_ids,
            max_segments=limit,
        )

        if report_type == ReportType.MULTI_VIDEO_COMPARATIVE and len(bundle.selected_videos) < 2:
            raise SearchError(
                "Multi-video comparative report requires at least two videos in the workspace."
            )

        selected_ids = [v.id for v in bundle.selected_videos]
        selected_titles = [bundle.video_labels[v.id] for v in bundle.selected_videos]
        now_iso = datetime.now(timezone.utc).isoformat()
        sufficiency = self._sufficiency.evaluate(
            bundle.evidence_items,
            selected_video_ids=selected_ids,
        )

        if not sufficiency.is_sufficient:
            limitations = _dedupe_str(
                list(bundle.notes)
                + list(sufficiency.missing_aspects)
                + ["Insufficient transcript evidence was found in the selected videos to author this report."]
            )
            return ResearchReport(
                report_id=None,
                workspace_id=workspace_id,
                report_type=report_type,
                title=f"Insufficient Evidence: {cleaned_q[:80]}",
                research_question=cleaned_q,
                generated_at_iso=now_iso,
                selected_video_ids=selected_ids,
                selected_video_titles=selected_titles,
                answer_status=AnswerStatus.INSUFFICIENT_EVIDENCE,
                evidence_strength=sufficiency.strength,
                sufficiency_state=sufficiency.sufficiency_state,
                executive_summary=(
                    "I could not find sufficient evidence in the selected videos to compile a citation-backed report."
                ),
                evidence_limitations=limitations,
                unanswered_questions=[cleaned_q],
                bibliography=[
                    BibliographyEntry(
                        citation_id=ev.evidence_id,
                        video_id=ev.video_id,
                        video_title=ev.video_title,
                        segment_id=ev.segment_id,
                        timestamp_label=ev.timestamp_label,
                        timestamp_url=ev.timestamp_url,
                        excerpt=ev.cleaned_text,
                    )
                    for ev in bundle.evidence_items
                ],
            )

        evidence_context, prompt_items = build_evidence_context(
            bundle.evidence_items,
            max_chars=self._settings.qa_max_context_chars,
        )
        graph_context = self._build_optional_graph_context(
            workspace_id=workspace_id,
            research_question=cleaned_q,
        )
        prompt = build_research_report_prompt(
            report_type=report_type.value,
            research_question=cleaned_q,
            evidence_context=evidence_context,
            graph_context=graph_context,
        )

        try:
            payload = self._llm_client.generate_structured(
                prompt,
                response_model=LLMResearchReportPayload,
                system_instruction=RESEARCH_REPORT_SYSTEM_INSTRUCTION,
            )
        except GenerationError as exc:
            error_category, user_message, failure_notes = describe_generation_failure(
                exc, retrieved_count=len(bundle.evidence_items)
            )
            logger.warning("Research report generation failed (%s): %s", error_category, exc)
            return ResearchReport(
                report_id=None,
                workspace_id=workspace_id,
                report_type=report_type,
                title=f"Report Generation Incomplete: {cleaned_q[:80]}",
                research_question=cleaned_q,
                generated_at_iso=now_iso,
                selected_video_ids=selected_ids,
                selected_video_titles=selected_titles,
                answer_status=AnswerStatus.GENERATION_FAILED,
                evidence_strength=sufficiency.strength,
                sufficiency_state=sufficiency.sufficiency_state,
                executive_summary=user_message,
                evidence_limitations=_dedupe_str(list(sufficiency.missing_aspects) + failure_notes),
                bibliography=[
                    BibliographyEntry(
                        citation_id=ev.evidence_id,
                        video_id=ev.video_id,
                        video_title=ev.video_title,
                        segment_id=ev.segment_id,
                        timestamp_label=ev.timestamp_label,
                        timestamp_url=ev.timestamp_url,
                        excerpt=ev.cleaned_text,
                    )
                    for ev in bundle.evidence_items
                ],
                error_category=error_category,
                error_message=user_message,
            )

        if payload.coverage_status == "insufficient_evidence":
            return ResearchReport(
                report_id=None,
                workspace_id=workspace_id,
                report_type=report_type,
                title=(payload.title or f"Insufficient Evidence: {cleaned_q[:80]}").strip(),
                research_question=cleaned_q,
                generated_at_iso=now_iso,
                selected_video_ids=selected_ids,
                selected_video_titles=selected_titles,
                answer_status=AnswerStatus.INSUFFICIENT_EVIDENCE,
                evidence_strength=EvidenceStrength.INSUFFICIENT,
                sufficiency_state=SufficiencyState.INSUFFICIENT,
                executive_summary=payload.executive_summary.strip()
                or "The supplied transcript excerpts do not provide sufficient evidence to support a report.",
                evidence_limitations=_dedupe_str(
                    list(bundle.notes)
                    + list(sufficiency.missing_aspects)
                    + list(payload.evidence_limitations)
                ),
                unanswered_questions=_dedupe_str(payload.unanswered_questions or [cleaned_q]),
            )

        allowed_ids = set(selected_ids)
        all_valid_citations: dict[int, tuple[Citation, str]] = {}

        def _register_citations(cits: Sequence[Citation]) -> None:
            for c in cits:
                all_valid_citations.setdefault(c.segment_id, (c, c.citation_id))

        main_findings: list[ReportClaim] = []
        for raw_claim in payload.main_findings:
            stmt = (raw_claim.statement or "").strip()
            if not stmt:
                continue
            cits = self._validate_claim_citations(
                raw_ids=raw_claim.cited_evidence_ids,
                statement_text=stmt,
                prompt_items=prompt_items,
                workspace_id=workspace_id,
                allowed_video_ids=allowed_ids,
                context_label="main_findings",
            )
            _register_citations(cits)
            main_findings.append(
                ReportClaim(
                    statement=stmt,
                    provenance=_PROV_MAP.get(raw_claim.provenance, ReportProvenance.DIRECT),
                    citation_ids=[c.citation_id for c in cits],
                    citations=cits,
                )
            )

        important_concepts: list[ReportConceptItem] = []
        for raw_concept in payload.important_concepts:
            name = (raw_concept.name or "").strip()
            desc = (raw_concept.description or "").strip()
            if not name or not desc:
                continue
            cits = self._validate_claim_citations(
                raw_ids=raw_concept.cited_evidence_ids,
                statement_text=desc,
                prompt_items=prompt_items,
                workspace_id=workspace_id,
                allowed_video_ids=allowed_ids,
                context_label=f"important_concepts ({name})",
            )
            _register_citations(cits)
            important_concepts.append(
                ReportConceptItem(
                    name=name,
                    node_type=raw_concept.node_type,
                    description=desc,
                    provenance=_PROV_MAP.get(raw_concept.provenance, ReportProvenance.DIRECT),
                    citations=cits,
                )
            )

        video_meta_by_id = {v.id: v for v in bundle.selected_videos}
        source_findings: list[SourceVideoFinding] = []
        for raw_src in payload.source_findings:
            src_claims: list[ReportClaim] = []
            for rf in raw_src.findings:
                stmt = (rf.statement or "").strip()
                if not stmt:
                    continue
                cits = self._validate_claim_citations(
                    raw_ids=rf.cited_evidence_ids,
                    statement_text=stmt,
                    prompt_items=prompt_items,
                    workspace_id=workspace_id,
                    allowed_video_ids=allowed_ids,
                    context_label=f"source_findings ({raw_src.video_title})",
                )
                _register_citations(cits)
                src_claims.append(
                    ReportClaim(
                        statement=stmt,
                        provenance=_PROV_MAP.get(rf.provenance, ReportProvenance.DIRECT),
                        citation_ids=[c.citation_id for c in cits],
                        citations=cits,
                    )
                )
            if not src_claims:
                continue
            primary_vid = src_claims[0].citations[0].video_id
            vid_meta = video_meta_by_id.get(primary_vid)
            source_findings.append(
                SourceVideoFinding(
                    video_id=primary_vid,
                    video_title=(vid_meta.title if vid_meta else src_claims[0].citations[0].video_title),
                    youtube_id=(vid_meta.youtube_id if vid_meta else src_claims[0].citations[0].youtube_video_id),
                    summary=(raw_src.summary or "").strip(),
                    findings=src_claims,
                )
            )

        similarities: list[ReportClaim] = []
        for sim in payload.similarities:
            stmt = (sim.statement or "").strip()
            if not stmt:
                continue
            cits = self._validate_claim_citations(
                raw_ids=sim.cited_evidence_ids,
                statement_text=stmt,
                prompt_items=prompt_items,
                workspace_id=workspace_id,
                allowed_video_ids=allowed_ids,
                context_label="similarities",
            )
            _register_citations(cits)
            similarities.append(
                ReportClaim(
                    statement=stmt,
                    provenance=_PROV_MAP.get(sim.provenance, ReportProvenance.PARAPHRASED),
                    citation_ids=[c.citation_id for c in cits],
                    citations=cits,
                )
            )

        differences: list[ReportClaim] = []
        for diff in payload.differences:
            stmt = (diff.statement or "").strip()
            if not stmt:
                continue
            cits = self._validate_claim_citations(
                raw_ids=diff.cited_evidence_ids,
                statement_text=stmt,
                prompt_items=prompt_items,
                workspace_id=workspace_id,
                allowed_video_ids=allowed_ids,
                context_label="differences",
            )
            _register_citations(cits)
            differences.append(
                ReportClaim(
                    statement=stmt,
                    provenance=_PROV_MAP.get(diff.provenance, ReportProvenance.PARAPHRASED),
                    citation_ids=[c.citation_id for c in cits],
                    citations=cits,
                )
            )

        disagreements: list[ReportDisagreement] = []
        has_conflict = False
        for dis in payload.candidate_disagreements:
            topic = (dis.topic or "").strip()
            claim_a = (dis.claim_a or "").strip()
            claim_b = (dis.claim_b or "").strip()
            expl = (dis.explanation or "").strip()
            if not topic or not claim_a or not claim_b or not expl:
                continue
            cits = self._validate_claim_citations(
                raw_ids=dis.cited_evidence_ids,
                statement_text=f"{claim_a} {claim_b} {expl}",
                prompt_items=prompt_items,
                workspace_id=workspace_id,
                allowed_video_ids=allowed_ids,
                context_label=f"candidate_disagreements ({topic})",
            )
            _register_citations(cits)
            if dis.label == "direct conflict":
                has_conflict = True
            disagreements.append(
                ReportDisagreement(
                    topic=topic,
                    claim_a=claim_a,
                    claim_b=claim_b,
                    label=dis.label,
                    explanation=expl,
                    citations=cits,
                )
            )

        if not main_findings and not source_findings and not similarities and not differences:
            raise CitationValidationError(
                "Report citation validation failed: no citation-verified findings were produced."
            )

        final_sufficiency = self._sufficiency.evaluate(
            bundle.evidence_items,
            selected_video_ids=selected_ids,
            has_contradiction=has_conflict,
            uncovered_aspects=payload.unanswered_questions,
        )

        bibliography = [
            BibliographyEntry(
                citation_id=cid,
                video_id=cit.video_id,
                video_title=cit.video_title,
                segment_id=cit.segment_id,
                timestamp_label=format_timestamp(cit.start_sec),
                timestamp_url=cit.timestamp_url,
                excerpt=cit.cited_text,
            )
            for _, (cit, cid) in sorted(
                all_valid_citations.items(),
                key=lambda item: (item[1][0].video_title, item[1][0].start_sec or 0.0),
            )
        ]

        answer_status = (
            AnswerStatus.PARTIALLY_ANSWERED
            if (
                payload.coverage_status == "partially_answered"
                or final_sufficiency.sufficiency_state in (SufficiencyState.PARTIAL, SufficiencyState.CONFLICTING)
            )
            else AnswerStatus.ANSWERED
        )

        report = ResearchReport(
            report_id=None,
            workspace_id=workspace_id,
            report_type=report_type,
            title=(payload.title or f"Research Report: {cleaned_q[:80]}").strip(),
            research_question=cleaned_q,
            generated_at_iso=now_iso,
            selected_video_ids=selected_ids,
            selected_video_titles=selected_titles,
            answer_status=answer_status,
            evidence_strength=final_sufficiency.strength,
            sufficiency_state=final_sufficiency.sufficiency_state,
            executive_summary=payload.executive_summary.strip(),
            main_findings=main_findings,
            important_concepts=important_concepts,
            source_findings=source_findings,
            similarities=similarities,
            differences=differences,
            candidate_disagreements=disagreements,
            evidence_limitations=_dedupe_str(
                list(bundle.notes)
                + list(final_sufficiency.missing_aspects)
                + list(payload.evidence_limitations)
            ),
            unanswered_questions=_dedupe_str(payload.unanswered_questions),
            bibliography=bibliography,
        )

        if persist and self._kg_repo is not None:
            saved_id = self._kg_repo.save_report(
                workspace_id=workspace_id,
                report_type=report.report_type.value,
                title=report.title,
                research_question=report.research_question,
                selected_video_ids=report.selected_video_ids,
                report_payload_json=report.to_json(),
            )
            report = ResearchReport.from_json(report.to_json(), report_id=saved_id)

        return report
