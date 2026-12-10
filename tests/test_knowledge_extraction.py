"""Unit tests for grounded KnowledgeExtractionService provenance validation and safety."""

from __future__ import annotations

import pytest

from vidscope.answering.models import EvidenceItem
from vidscope.core.config import Settings
from vidscope.core.exceptions import (
    CitationValidationError,
    GenerationQuotaExhaustedError,
    GenerationSchemaError,
)
from vidscope.knowledge.extractor import KnowledgeExtractionService
from vidscope.knowledge.models import ConfidenceLabel, NodeType, ProvenanceType
from vidscope.knowledge.prompts import (
    LLMExtractedEdgePayload,
    LLMExtractedNodePayload,
    LLMKnowledgeExtractionPayload,
)


def _settings() -> Settings:
    return Settings(_env_file=None, google_api_key="AIzaFakeKeyUnitTestDay4", qa_max_context_chars=12000)


def _ev(
    ev_id: str,
    seg_id: int,
    *,
    ws_id: str = "ws-1",
    vid_id: str = "vid-1",
    title: str = "Chapter 1",
    text: str = "Neural networks adjust weights and biases during training.",
    start_sec: float = 30.0,
) -> EvidenceItem:
    return EvidenceItem(
        evidence_id=ev_id,
        segment_id=seg_id,
        video_id=vid_id,
        workspace_id=ws_id,
        youtube_id="aircAruvnKk",
        video_title=title,
        channel="3Blue1Brown",
        cleaned_text=text,
        start_sec=start_sec,
        end_sec=start_sec + 6.0,
        score=0.9,
        semantic_score=0.82,
        keyword_score=0.5,
        semantic_rank=1,
        keyword_rank=1,
        rrf_score=0.032,
        match_source="hybrid",
        inclusion_reason="test",
        timestamp_label="00:30",
        timestamp_url="https://youtu.be/aircAruvnKk?t=30",
    )


class FakeLLM:
    def __init__(self, payload=None, exc: Exception | None = None) -> None:
        self.payload = payload
        self.exc = exc
        self.prompts: list[str] = []

    def generate_structured(self, prompt: str, *, response_model, system_instruction: str, temperature=None):
        self.prompts.append(prompt)
        if self.exc is not None:
            raise self.exc
        return self.payload


def test_valid_entity_and_relationship_extraction_preserves_db_excerpt_and_provenance() -> None:
    db_text = "Weights determine the strength of each neuron connection."
    ev1 = _ev("E1", 501, text=db_text, start_sec=45.0)
    payload = LLMKnowledgeExtractionPayload(
        nodes=[
            LLMExtractedNodePayload(
                surface_name="Weight",
                node_type="technical_term",
                description="Parameter scaling connection strength.",
                evidence_id="E1",
                evidence_type="explicit",
                context_hint="neural networks",
            ),
            LLMExtractedNodePayload(
                surface_name="Neuron Connection",
                node_type="concept",
                description="Link carrying weighted activations.",
                evidence_id="E1",
                evidence_type="paraphrased",
            ),
        ],
        relationships=[
            LLMExtractedEdgePayload(
                source_name="Weight",
                source_type="technical_term",
                target_name="Neuron Connection",
                target_type="concept",
                relationship_type="scales_strength_of",
                relationship_description="Weights determine connection strength.",
                confidence_label="high",
                extraction_method="explicit",
                evidence_id="E1",
            ),
            LLMExtractedEdgePayload(
                source_name="Weight",
                source_type="technical_term",
                target_name="Training Stability",
                target_type="concept",
                relationship_type="influences",
                relationship_description="Inferred connection between weight scaling and learning.",
                confidence_label="high",  # Must be downgraded cleanly to inferred_only!
                extraction_method="model_inferred",
                evidence_id="E1",
            ),
        ],
    )

    svc = KnowledgeExtractionService(llm_client=FakeLLM(payload), settings=_settings())
    res = svc.extract_from_evidence([ev1], workspace_id="ws-1")

    assert res.error_category is None
    assert len(res.nodes) == 2
    assert res.nodes[0].node_type == NodeType.TECHNICAL_TERM
    assert res.nodes[0].evidence.segment_id == 501
    assert res.nodes[0].evidence.excerpt == db_text
    assert res.nodes[0].evidence.timestamp_url == "https://youtu.be/aircAruvnKk?t=30"

    assert len(res.edges) == 2
    assert res.edges[0].extraction_method == ProvenanceType.EXPLICIT
    assert res.edges[0].confidence_label == ConfidenceLabel.HIGH
    # Inferred relationships are strictly labeled INFERRED_ONLY regardless of LLM confidence claim
    assert res.edges[1].extraction_method == ProvenanceType.MODEL_INFERRED
    assert res.edges[1].confidence_label == ConfidenceLabel.INFERRED_ONLY


def test_invalid_evidence_references_are_rejected_and_cross_workspace_blocked() -> None:
    ev1 = _ev("E1", 501)
    payload = LLMKnowledgeExtractionPayload(
        nodes=[
            LLMExtractedNodePayload(
                surface_name="Valid Term",
                node_type="concept",
                description="Backed by E1.",
                evidence_id="E1",
                evidence_type="explicit",
            ),
            LLMExtractedNodePayload(
                surface_name="Hallucinated Term",
                node_type="concept",
                description="Fake reference.",
                evidence_id="E99",
                evidence_type="explicit",
            ),
        ],
        relationships=[
            LLMExtractedEdgePayload(
                source_name="Valid Term",
                source_type="concept",
                target_name="Other",
                target_type="concept",
                relationship_type="relates_to",
                relationship_description="Unsupported.",
                confidence_label="medium",
                extraction_method="explicit",
                evidence_id="E404",
            )
        ],
    )

    svc = KnowledgeExtractionService(llm_client=FakeLLM(payload), settings=_settings())
    res = svc.extract_from_evidence([ev1], workspace_id="ws-1")

    assert [n.surface_name for n in res.nodes] == ["Valid Term"]
    assert res.edges == []
    assert set(res.rejected_references) == {"E99", "E404"}

    foreign_ev = _ev("E1", 999, ws_id="ws-other")
    with pytest.raises(CitationValidationError, match="another workspace"):
        svc.extract_from_evidence([foreign_ev], workspace_id="ws-1")


def test_empty_evidence_malformed_schema_and_quota_exhaustion_handle_safely() -> None:
    llm_empty = FakeLLM()
    svc_empty = KnowledgeExtractionService(llm_client=llm_empty, settings=_settings())
    assert svc_empty.extract_from_evidence([], workspace_id="ws-1").processed_segment_ids == []
    assert llm_empty.prompts == []

    ev1 = _ev("E1", 501)
    svc_schema = KnowledgeExtractionService(
        llm_client=FakeLLM(exc=GenerationSchemaError("Malformed JSON")),
        settings=_settings(),
    )
    res_schema = svc_schema.extract_from_evidence([ev1], workspace_id="ws-1")
    assert res_schema.error_category == "GenerationSchemaError"
    assert res_schema.nodes == []

    svc_quota = KnowledgeExtractionService(
        llm_client=FakeLLM(exc=GenerationQuotaExhaustedError("Daily quota exhausted")),
        settings=_settings(),
    )
    res_quota = svc_quota.extract_from_evidence([ev1], workspace_id="ws-1")
    assert res_quota.error_category == "GenerationQuotaExhaustedError"
    assert "Daily or account Gemini generation quota is exhausted" in (res_quota.error_message or "")
