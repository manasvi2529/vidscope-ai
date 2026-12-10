"""Grounded knowledge extraction service converting transcript segments into validated graph candidates."""

from __future__ import annotations

from collections.abc import Sequence

from vidscope.answering.citation_validator import normalize_evidence_id
from vidscope.answering.llm_client import (
    GeminiStructuredClient,
    describe_generation_failure,
)
from vidscope.answering.models import EvidenceItem
from vidscope.answering.prompts import build_evidence_context
from vidscope.core.config import Settings, get_settings
from vidscope.core.exceptions import CitationValidationError, GenerationError
from vidscope.core.logging import get_logger
from vidscope.knowledge.entity_resolution import normalize_surface_name
from vidscope.knowledge.models import (
    ConfidenceLabel,
    ExtractedEdgeCandidate,
    ExtractedNodeCandidate,
    ExtractionBatchResult,
    KnowledgeEvidenceRecord,
    NodeType,
    ProvenanceType,
)
from vidscope.knowledge.prompts import (
    KNOWLEDGE_EXTRACTION_SYSTEM_INSTRUCTION,
    LLMKnowledgeExtractionPayload,
    build_knowledge_extraction_prompt,
)

logger = get_logger("knowledge.extractor")

_NODE_TYPE_MAP = {t.value: t for t in NodeType}
_PROVENANCE_MAP = {p.value: p for p in ProvenanceType}
_CONFIDENCE_MAP = {c.value: c for c in ConfidenceLabel}


class KnowledgeExtractionService:
    """Extracts entities, concepts, claims, and relationships strictly bound to supplied segments."""

    def __init__(
        self,
        *,
        llm_client: GeminiStructuredClient | None = None,
        settings: Settings | None = None,
    ) -> None:
        self._settings = settings or get_settings()
        self._llm_client = llm_client or GeminiStructuredClient(settings=self._settings)

    def _build_evidence_record(
        self,
        item: EvidenceItem,
        evidence_type: ProvenanceType,
    ) -> KnowledgeEvidenceRecord:
        return KnowledgeEvidenceRecord(
            workspace_id=item.workspace_id,
            video_id=item.video_id,
            video_title=item.video_title,
            segment_id=item.segment_id,
            start_sec=item.start_sec,
            end_sec=item.end_sec,
            excerpt=item.cleaned_text,
            evidence_type=evidence_type,
            youtube_id=item.youtube_id,
            timestamp_url=item.timestamp_url,
            timestamp_label=item.timestamp_label,
        )

    def extract_from_evidence(
        self,
        evidence_items: Sequence[EvidenceItem],
        *,
        workspace_id: str,
        max_context_chars: int | None = None,
    ) -> ExtractionBatchResult:
        """Extract provenance-verified nodes and relationships from supplied evidence items."""
        if not evidence_items:
            return ExtractionBatchResult()

        for item in evidence_items:
            if item.workspace_id != workspace_id:
                raise CitationValidationError(
                    "Knowledge extraction cannot combine transcript segments from another workspace."
                )

        budget = max_context_chars or self._settings.qa_max_context_chars
        evidence_context, prompt_items = build_evidence_context(
            evidence_items,
            max_chars=budget,
        )
        if not prompt_items:
            return ExtractionBatchResult()

        prompt_index = {
            normalize_evidence_id(item.evidence_id): item for item in prompt_items
        }
        processed_ids = [item.segment_id for item in prompt_items]
        prompt = build_knowledge_extraction_prompt(evidence_context)

        try:
            payload = self._llm_client.generate_structured(
                prompt,
                response_model=LLMKnowledgeExtractionPayload,
                system_instruction=KNOWLEDGE_EXTRACTION_SYSTEM_INSTRUCTION,
            )
        except GenerationError as exc:
            error_category, user_message, _ = describe_generation_failure(
                exc, retrieved_count=len(prompt_items)
            )
            logger.warning("Knowledge extraction generation stopped (%s): %s", error_category, exc)
            return ExtractionBatchResult(
                nodes=[],
                edges=[],
                rejected_references=[],
                processed_segment_ids=[],
                error_category=error_category,
                error_message=user_message,
            )

        valid_nodes: list[ExtractedNodeCandidate] = []
        valid_edges: list[ExtractedEdgeCandidate] = []
        rejected_refs: list[str] = []

        for raw_node in payload.nodes:
            name = (raw_node.surface_name or "").strip()
            if not name:
                continue
            ev_key = normalize_evidence_id(raw_node.evidence_id)
            item = prompt_index.get(ev_key)
            if item is None or item.workspace_id != workspace_id:
                rejected_refs.append(raw_node.evidence_id)
                continue

            node_type = _NODE_TYPE_MAP.get(raw_node.node_type, NodeType.CONCEPT)
            prov_type = _PROVENANCE_MAP.get(raw_node.evidence_type, ProvenanceType.PARAPHRASED)
            valid_nodes.append(
                ExtractedNodeCandidate(
                    surface_name=name,
                    node_type=node_type,
                    description=(raw_node.description or "").strip(),
                    evidence=self._build_evidence_record(item, prov_type),
                    context_hint=(raw_node.context_hint or "").strip(),
                )
            )

        for raw_edge in payload.relationships:
            src_name = (raw_edge.source_name or "").strip()
            tgt_name = (raw_edge.target_name or "").strip()
            rel_type = (raw_edge.relationship_type or "").strip().lower().replace(" ", "_")
            rel_desc = (raw_edge.relationship_description or "").strip()
            if not src_name or not tgt_name or not rel_type or not rel_desc:
                continue

            src_type = _NODE_TYPE_MAP.get(raw_edge.source_type, NodeType.CONCEPT)
            tgt_type = _NODE_TYPE_MAP.get(raw_edge.target_type, NodeType.CONCEPT)
            if normalize_surface_name(src_name) == normalize_surface_name(tgt_name) and src_type == tgt_type:
                continue

            ev_key = normalize_evidence_id(raw_edge.evidence_id)
            item = prompt_index.get(ev_key)
            if item is None or item.workspace_id != workspace_id:
                rejected_refs.append(raw_edge.evidence_id)
                continue

            method = _PROVENANCE_MAP.get(raw_edge.extraction_method, ProvenanceType.MODEL_INFERRED)
            confidence = _CONFIDENCE_MAP.get(raw_edge.confidence_label, ConfidenceLabel.MEDIUM)
            if method == ProvenanceType.MODEL_INFERRED:
                # Never present model-inferred links with direct factual certainty labels.
                confidence = ConfidenceLabel.INFERRED_ONLY

            valid_edges.append(
                ExtractedEdgeCandidate(
                    source_name=src_name,
                    source_type=src_type,
                    target_name=tgt_name,
                    target_type=tgt_type,
                    relationship_type=rel_type,
                    relationship_description=rel_desc,
                    confidence_label=confidence,
                    extraction_method=method,
                    evidence=self._build_evidence_record(item, method),
                )
            )

        return ExtractionBatchResult(
            nodes=valid_nodes,
            edges=valid_edges,
            rejected_references=rejected_refs,
            processed_segment_ids=processed_ids,
        )
