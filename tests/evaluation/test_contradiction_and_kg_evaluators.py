"""Deterministic offline tests for Phase 3D ContradictionEvaluator and KGEvaluator."""

from __future__ import annotations

from pathlib import Path

import pytest

from vidscope.answering.models import (
    AnswerStatus,
    Citation,
    ContradictionCandidate,
    ContradictionLabel,
    ContradictionReport,
    EvidenceItem,
    EvidenceStrength,
    ReviewStatus,
)
from vidscope.evaluation.contradiction_evaluator import (
    ContradictionEvaluationReport,
    ContradictionEvaluator,
    ContradictionPairPrediction,
    ContradictionPrediction,
    ContradictionSkipReason,
    contradiction_prediction_from_report,
)
from vidscope.evaluation.dataset_loader import load_dataset
from vidscope.evaluation.kg_evaluator import (
    KGEvaluationReport,
    KGEvaluator,
    KGPredictedEntity,
    KGPredictedRelationship,
    KGPrediction,
    KGSkipReason,
    kg_prediction_from_extraction_batch,
    kg_prediction_from_graph_dtos,
)
from vidscope.evaluation.models import (
    AnnotationStatus,
    EvaluationError,
)
from vidscope.knowledge.models import (
    ConfidenceLabel,
    ExtractedEdgeCandidate,
    ExtractedNodeCandidate,
    ExtractionBatchResult,
    KnowledgeEdgeDTO,
    KnowledgeEvidenceRecord,
    KnowledgeNodeDTO,
    NodeType,
    ProvenanceType,
    ResolutionMergeRecord,
)

_REPO_ROOT = Path(__file__).resolve().parents[2]
_DATASETS_DIR = _REPO_ROOT / "eval" / "datasets"
_CONTRA_PATH = _DATASETS_DIR / "vidscope_contradictions_v1.json"
_KG_PATH = _DATASETS_DIR / "vidscope_kg_gold_v1.json"
_GOLD_PATH = _DATASETS_DIR / "vidscope_gold_v1.json"


# ---------------------------------------------------------------------------
# ContradictionEvaluator tests
# ---------------------------------------------------------------------------


def test_contradiction_correct_context_perspective_and_abstention_with_zero_support_handling() -> None:
    ds = load_dataset(_CONTRA_PATH)
    evaluator = ContradictionEvaluator()

    preds = []
    for ex in ds.examples:
        if ex.annotation_status == AnnotationStatus.NEEDS_ANNOTATION:
            continue
        assert ex.contradiction_spec is not None
        spec = ex.contradiction_spec
        preds.append(
            ContradictionPrediction(
                example_id=ex.example_id,
                predicted_label=spec.expected_label,
                report_status=(
                    AnswerStatus.INSUFFICIENT_EVIDENCE
                    if spec.expected_label == ContradictionLabel.INSUFFICIENT_CONTEXT
                    else AnswerStatus.ANSWERED
                ),
                segment_ids_a=list(spec.segment_ids_a),
                segment_ids_b=list(spec.segment_ids_b),
                video_ids_a=list(spec.video_ids_a),
                video_ids_b=list(spec.video_ids_b),
            )
        )

    rep_1 = evaluator.evaluate_dataset(ds, preds)
    rep_2 = evaluator.evaluate_dataset(ds, preds)
    assert rep_1.model_dump() == rep_2.model_dump()
    assert ContradictionEvaluationReport.model_validate_json(rep_1.model_dump_json()) == rep_1

    assert rep_1.evaluated_count == 5
    assert rep_1.skipped_count == 1  # CONTRA-06 pending
    assert rep_1.skipped_by_reason == {"pending_annotation": 1}
    assert rep_1.aggregate_metrics["label_accuracy"].value == pytest.approx(1.0)
    assert rep_1.aggregate_metrics["abstention_accuracy"].value == pytest.approx(1.0)
    assert rep_1.aggregate_metrics["false_contradiction_rate"].value == 0.0
    assert rep_1.aggregate_metrics["evidence_pair_validity_rate"].value == pytest.approx(1.0)
    assert rep_1.aggregate_metrics["different_context_accuracy"].value == pytest.approx(1.0)
    assert rep_1.aggregate_metrics["different_perspectives_accuracy"].value == pytest.approx(1.0)
    assert rep_1.aggregate_metrics["macro_f1_supported_classes"].value == pytest.approx(1.0)

    # Zero-support class ('Potential contradiction') must stay None rather than fabricated
    assert ContradictionLabel.POTENTIAL_CONTRADICTION.value in rep_1.unsupported_classes
    pot_metrics = rep_1.per_label_metrics[ContradictionLabel.POTENTIAL_CONTRADICTION.value]
    assert pot_metrics.support == 0
    assert pot_metrics.precision is None
    assert pot_metrics.recall is None
    assert pot_metrics.f1 is None
    assert rep_1.confusion_matrix["Different context"]["Different context"] == 2


def test_false_contradiction_invalid_evidence_and_cross_video_failures() -> None:
    ds = load_dataset(_CONTRA_PATH)
    evaluator = ContradictionEvaluator()

    # CONTRA-01 expects Different context across 2 videos; predict false contradiction + same-video + bad seg ID
    ex1 = ds.examples[0]
    bad_pred = ContradictionPrediction(
        example_id="CONTRA-01",
        predicted_label=ContradictionLabel.POTENTIAL_CONTRADICTION,
        segment_ids_a=[1990],
        segment_ids_b=[999999],
        video_ids_a=[ex1.selected_video_ids[0]],
        video_ids_b=[ex1.selected_video_ids[0]],
    )
    res1 = evaluator.evaluate_example(
        ex1, bad_pred, valid_segment_universe=ex1.relevant_segment_ids
    )
    assert res1.exact_label_match is False
    assert res1.false_contradiction_error is True
    assert res1.non_contradiction_distinction_correct is False
    assert res1.cross_video_pair_satisfied is False
    assert res1.evidence_pair_valid is False
    assert res1.invalid_segment_ids == [999999]

    # CONTRA-05 expects Insufficient context; predicting Potential contradiction fails abstention too
    ex5 = next(ex for ex in ds.examples if ex.example_id == "CONTRA-05")
    hallucinated_conflict = ContradictionPrediction(
        example_id="CONTRA-05",
        predicted_label=ContradictionLabel.POTENTIAL_CONTRADICTION,
        segment_ids_a=[1772],
        segment_ids_b=[2330],
        video_ids_a=[ex5.selected_video_ids[0]],
        video_ids_b=[ex5.selected_video_ids[1]],
    )
    res5 = evaluator.evaluate_example(ex5, hallucinated_conflict)
    assert res5.abstention_correct is False
    assert res5.false_contradiction_error is True
    assert res5.exact_label_match is False

    # Production ContradictionReport adapter & generation_failed exclusion from confusion matrix
    ex3 = next(ex for ex in ds.examples if ex.example_id == "CONTRA-03")
    cit_a = Citation(
        citation_id="E1",
        video_id=ex3.selected_video_ids[0],
        video_title="Ch 1",
        youtube_video_id="aircAruvnKk",
        segment_id=1914,
        start_sec=738.34,
        end_sec=742.0,
        cited_text="almost 13,000 knobs and dials",
        timestamp_url=None,
        display_label="[Ch 1]",
    )
    cit_b = Citation(
        citation_id="E2",
        video_id=ex3.selected_video_ids[1],
        video_title="Ch 2",
        youtube_video_id="IHZwWFHWa-w",
        segment_id=2446,
        start_sec=513.4,
        end_sec=518.0,
        cited_text="column vector",
        timestamp_url=None,
        display_label="[Ch 2]",
    )
    prod_report = ContradictionReport(
        topic_or_question=ex3.question,
        status=AnswerStatus.ANSWERED,
        evidence_strength=EvidenceStrength.STRONG,
        candidates=[
            ContradictionCandidate(
                candidate_id="cand_1914_2446",
                claim_a="13000 knobs",
                claim_b="column vector",
                video_id_a=cit_a.video_id,
                video_id_b=cit_b.video_id,
                source_video_a="Ch 1",
                source_video_b="Ch 2",
                start_sec_a=738.34,
                end_sec_a=742.0,
                start_sec_b=513.4,
                end_sec_b=518.0,
                timestamp_url_a=None,
                timestamp_url_b=None,
                excerpt_a=cit_a.cited_text,
                excerpt_b=cit_b.cited_text,
                citation_a=cit_a,
                citation_b=cit_b,
                conflict_explanation="Compatible metaphors.",
                label=ContradictionLabel.NOT_A_CONTRADICTION,
                review_status=ReviewStatus.PENDING_REVIEW,
            )
        ],
        evidence_items=[
            EvidenceItem(
                evidence_id="E1",
                segment_id=1914,
                video_id=cit_a.video_id,
                workspace_id="ws-1",
                youtube_id="aircAruvnKk",
                video_title="Ch 1",
                channel="3B1B",
                cleaned_text=cit_a.cited_text,
                start_sec=738.34,
                end_sec=742.0,
                score=0.9,
                semantic_score=0.9,
                keyword_score=0.5,
                semantic_rank=1,
                keyword_rank=1,
                rrf_score=0.03,
                match_source="hybrid",
                inclusion_reason="hybrid",
                timestamp_label="12:18",
                timestamp_url=None,
            ),
            EvidenceItem(
                evidence_id="E2",
                segment_id=2446,
                video_id=cit_b.video_id,
                workspace_id="ws-1",
                youtube_id="IHZwWFHWa-w",
                video_title="Ch 2",
                channel="3B1B",
                cleaned_text=cit_b.cited_text,
                start_sec=513.4,
                end_sec=518.0,
                score=0.9,
                semantic_score=0.9,
                keyword_score=0.5,
                semantic_rank=2,
                keyword_rank=2,
                rrf_score=0.02,
                match_source="hybrid",
                inclusion_reason="hybrid",
                timestamp_label="08:33",
                timestamp_url=None,
            ),
        ],
    )
    adapted_res = evaluator.evaluate_example(
        ex3, contradiction_prediction_from_report("CONTRA-03", prod_report, workspace_id="ws-1")
    )
    assert adapted_res.exact_label_match is True
    assert adapted_res.evidence_pair_valid is True


def test_contradiction_pending_missing_spec_scope_and_malformed_handling() -> None:
    contra_ds = load_dataset(_CONTRA_PATH)
    gold_ds = load_dataset(_GOLD_PATH)
    evaluator = ContradictionEvaluator()

    # Running ContradictionEvaluator against non-spec gold_v1 skips missing_contradiction_spec + pending honestly
    missing_spec_report = evaluator.evaluate_dataset(gold_ds, [], missing_prediction_policy="skip")
    assert missing_spec_report.evaluated_count == 0
    assert missing_spec_report.skipped_by_reason["missing_contradiction_spec"] == 13
    assert missing_spec_report.skipped_by_reason["pending_annotation"] == 1

    # Missing prediction raises vs skips explicitly
    with pytest.raises(EvaluationError, match="Missing contradiction prediction"):
        evaluator.evaluate_dataset(contra_ds, [], missing_prediction_policy="raise")
    skipped = evaluator.evaluate_dataset(contra_ds, [], missing_prediction_policy="skip")
    assert skipped.evaluated_count == 0
    assert skipped.skipped_by_reason == {"missing_prediction": 5, "pending_annotation": 1}

    # Pending example rejected on evaluate_example
    pending_ex = next(ex for ex in contra_ds.examples if ex.annotation_status == AnnotationStatus.NEEDS_ANNOTATION)
    with pytest.raises(EvaluationError, match="needs_annotation"):
        evaluator.evaluate_example(
            pending_ex,
            ContradictionPrediction(
                example_id="CONTRA-06",
                predicted_label=ContradictionLabel.INSUFFICIENT_CONTEXT,
            ),
        )

    # Scope & malformed rejections
    ex1 = contra_ds.examples[0]
    with pytest.raises(EvaluationError, match="Video filter violation"):
        evaluator.evaluate_example(
            ex1,
            ContradictionPrediction(
                example_id="CONTRA-01",
                predicted_label=ContradictionLabel.DIFFERENT_CONTEXT,
                video_ids_a=["vid-foreign"],
                video_ids_b=[ex1.selected_video_ids[1]],
            ),
        )
    with pytest.raises(ValueError, match="must be >= 1"):
        ContradictionPairPrediction(label=ContradictionLabel.NOT_A_CONTRADICTION, segment_ids_a=[True])  # type: ignore[list-item]
    with pytest.raises(ValueError, match="latency_ms"):
        ContradictionPrediction(
            example_id="CONTRA-01",
            predicted_label=ContradictionLabel.DIFFERENT_CONTEXT,
            latency_ms=-5.0,
        )


# ---------------------------------------------------------------------------
# KGEvaluator tests
# ---------------------------------------------------------------------------


def test_kg_evaluator_entities_aliases_relationships_provenance_and_determinism() -> None:
    ds = load_dataset(_KG_PATH)
    evaluator = KGEvaluator()

    # Construct grounded predictions using accepted aliases (on KG-02) to verify alias matching
    preds: list[KGPrediction] = []
    for ex in ds.examples:
        if ex.annotation_status == AnnotationStatus.NEEDS_ANNOTATION:
            continue
        assert ex.kg_spec is not None
        entities = [
            KGPredictedEntity(
                canonical_name=(
                    ent.accepted_aliases[0]
                    if ex.example_id == "KG-02" and ent.accepted_aliases
                    else ent.canonical_name
                ),
                node_type=ent.node_type,
                surface_forms=[ent.canonical_name] + list(ent.accepted_aliases),
                provenance_type=ent.provenance_type,
                supporting_segment_ids=list(ent.supporting_segment_ids),
                video_ids=list(ex.selected_video_ids[:1]),
            )
            for ent in ex.kg_spec.expected_entities
        ]
        relationships = [
            KGPredictedRelationship(
                source_canonical_name=rel.source_canonical_name,
                source_type=rel.source_type,
                relationship_type=rel.relationship_type,
                target_canonical_name=rel.target_canonical_name,
                target_type=rel.target_type,
                provenance_type=rel.provenance_type,
                confidence_label=(
                    ConfidenceLabel.INFERRED_ONLY
                    if rel.provenance_type == ProvenanceType.MODEL_INFERRED
                    else (rel.allowed_confidence_labels[0] if rel.allowed_confidence_labels else ConfidenceLabel.HIGH)
                ),
                supporting_segment_ids=list(rel.supporting_segment_ids),
                video_ids=list(ex.selected_video_ids[:1]),
            )
            for rel in ex.kg_spec.expected_relationships
        ]
        preds.append(
            KGPrediction(
                example_id=ex.example_id,
                entities=entities,
                relationships=relationships,
                valid_segment_ids=list(ex.relevant_segment_ids),
            )
        )

    rep_1 = evaluator.evaluate_dataset(ds, preds)
    rep_2 = evaluator.evaluate_dataset(ds, preds)
    assert rep_1.model_dump() == rep_2.model_dump()
    assert KGEvaluationReport.model_validate_json(rep_1.model_dump_json()) == rep_1

    assert rep_1.evaluated_count == 5
    assert rep_1.skipped_count == 1  # KG-06 pending
    assert rep_1.skipped_by_reason == {"pending_annotation": 1}
    assert rep_1.aggregate_metrics["entity_f1"].value == pytest.approx(1.0)
    assert rep_1.aggregate_metrics["relationship_f1"].value == pytest.approx(1.0)
    assert rep_1.aggregate_metrics["provenance_accuracy"].value == pytest.approx(1.0)
    assert rep_1.aggregate_metrics["forbidden_merge_free_rate"].value == pytest.approx(1.0)
    assert rep_1.aggregate_metrics["forbidden_relationship_free_rate"].value == pytest.approx(1.0)
    assert rep_1.aggregate_metrics["inferred_confidence_compliance_rate"].value == pytest.approx(1.0)

    kg02_res = next(r for r in rep_1.example_results if r.example_id == "KG-02")
    assert kg02_res.alias_matched_entity_count == 2


def test_kg_evaluator_direction_type_merge_provenance_and_confidence_violations() -> None:
    ds = load_dataset(_KG_PATH)
    evaluator = KGEvaluator()

    # KG-04 tests direction reversal, type mismatch, inferred-as-explicit, invalid confidence, and invalid segment
    ex4 = next(ex for ex in ds.examples if ex.example_id == "KG-04")
    bad_kg4 = KGPrediction(
        example_id="KG-04",
        entities=[
            # Wrong NodeType (DEFINITION instead of CONCEPT) must NOT match Cost Function!
            KGPredictedEntity(
                canonical_name="Cost Function",
                node_type=NodeType.DEFINITION,
                supporting_segment_ids=[2371],
            ),
            # Forbidden merge: Gradient Descent + Backpropagation collapsed
            KGPredictedEntity(
                canonical_name="Gradient Descent",
                node_type=NodeType.METHOD,
                surface_forms=["Gradient Descent", "Backpropagation"],
                supporting_segment_ids=[2476],
            ),
        ],
        relationships=[
            # Reversed direction (Negative Gradient -> uses -> Gradient Descent)
            KGPredictedRelationship(
                source_canonical_name="Negative Gradient",
                source_type=NodeType.TECHNICAL_TERM,
                relationship_type="uses",
                target_canonical_name="Gradient Descent",
                target_type=NodeType.METHOD,
                provenance_type=ProvenanceType.EXPLICIT,
                confidence_label=ConfidenceLabel.HIGH,
                supporting_segment_ids=[2476],
            ),
            # Wrong relationship type (maximizes instead of converges_to)
            KGPredictedRelationship(
                source_canonical_name="Gradient Descent",
                source_type=NodeType.METHOD,
                relationship_type="maximizes",
                target_canonical_name="Cost Function",
                target_type=NodeType.CONCEPT,
                provenance_type=ProvenanceType.PARAPHRASED,
                confidence_label=ConfidenceLabel.MEDIUM,
                supporting_segment_ids=[2476],
            ),
            # Forbidden relationship
            KGPredictedRelationship(
                source_canonical_name="Gradient Descent",
                source_type=NodeType.METHOD,
                relationship_type="guarantees",
                target_canonical_name="Global Minimum",
                target_type=NodeType.CONCEPT,
                provenance_type=ProvenanceType.EXPLICIT,
                confidence_label=ConfidenceLabel.HIGH,
                supporting_segment_ids=[],  # also ungrounded!
            ),
            # model_inferred with HIGH confidence violates inferred_only rule + invalid segment 999999
            KGPredictedRelationship(
                source_canonical_name="Backpropagation",
                source_type=NodeType.METHOD,
                relationship_type="computes",
                target_canonical_name="Negative Gradient",
                target_type=NodeType.TECHNICAL_TERM,
                provenance_type=ProvenanceType.MODEL_INFERRED,
                confidence_label=ConfidenceLabel.HIGH,
                supporting_segment_ids=[999999],
            ),
        ],
    )
    res4 = evaluator.evaluate_example(
        ex4, bad_kg4, valid_segment_universe=ex4.relevant_segment_ids
    )
    assert res4.matched_entity_count == 1  # Gradient Descent only; Cost Function wrong NodeType missed
    assert res4.direction_error_count == 1
    assert res4.type_mismatch_count == 1
    assert len(res4.forbidden_merge_violations) == 1
    assert len(res4.forbidden_relationship_violations) == 1
    assert len(res4.inferred_confidence_violations) >= 1
    assert res4.invalid_segment_ids == [999999]
    assert res4.ungrounded_prediction_count == 1

    # Inferred-as-explicit check: claiming Backpropagation->computes->Negative Gradient is EXPLICIT
    ex4_explicit_err = evaluator.evaluate_example(
        ex4,
        KGPrediction(
            example_id="KG-04",
            entities=[],
            relationships=[
                KGPredictedRelationship(
                    source_canonical_name="Backpropagation",
                    source_type=NodeType.METHOD,
                    relationship_type="computes",
                    target_canonical_name="Negative Gradient",
                    target_type=NodeType.TECHNICAL_TERM,
                    provenance_type=ProvenanceType.EXPLICIT,
                    confidence_label=ConfidenceLabel.HIGH,
                    supporting_segment_ids=[2448, 2459, 2461],
                )
            ],
        ),
    )
    assert len(ex4_explicit_err.inferred_as_explicit_errors) == 1
    assert len(ex4_explicit_err.inferred_confidence_violations) == 1


def test_kg_production_adapters_empty_pending_missing_and_malformed_handling() -> None:
    kg_ds = load_dataset(_KG_PATH)
    gold_ds = load_dataset(_GOLD_PATH)
    evaluator = KGEvaluator()

    # Adapters: ExtractionBatchResult + KnowledgeNodeDTO/KnowledgeEdgeDTO/ResolutionMergeRecord
    ex1 = kg_ds.examples[0]
    ev = KnowledgeEvidenceRecord(
        workspace_id="ws-1",
        video_id=ex1.selected_video_ids[0],
        video_title="Ch 1",
        segment_id=1768,
        start_sec=172.5,
        end_sec=175.0,
        excerpt="A neuron holds a number.",
        evidence_type=ProvenanceType.EXPLICIT,
    )
    batch = ExtractionBatchResult(
        nodes=[
            ExtractedNodeCandidate(
                surface_name="Neuron",
                node_type=NodeType.CONCEPT,
                description="Holds a number",
                evidence=ev,
            )
        ],
        edges=[],
        processed_segment_ids=list(ex1.relevant_segment_ids),
    )
    batch_res = evaluator.evaluate_example(
        ex1, kg_prediction_from_extraction_batch("KG-01", batch, workspace_id="ws-1"), workspace_id="ws-1"
    )
    assert batch_res.matched_entity_count == 1
    assert batch_res.entity_precision == pytest.approx(1.0)
    assert batch_res.entity_recall == pytest.approx(1.0 / 3.0)

    dto_pred = kg_prediction_from_graph_dtos(
        "KG-01",
        nodes=[
            KnowledgeNodeDTO(
                id="n1",
                workspace_id="ws-1",
                canonical_key="neuron",
                canonical_name="Neuron",
                node_type=NodeType.CONCEPT,
                description="Neuron",
                surface_forms=["Neuron"],
                supporting_video_ids=[ex1.selected_video_ids[0]],
                evidence=[ev],
            )
        ],
        edges=[
            KnowledgeEdgeDTO(
                id="e1",
                workspace_id="ws-1",
                source_node_id="n1",
                source_name="Neuron",
                source_type=NodeType.CONCEPT,
                target_node_id="n2",
                target_name="Rectified Linear Unit",
                target_type=NodeType.METHOD,
                relationship_type="runs",
                relationship_description="false edge",
                confidence_label=ConfidenceLabel.HIGH,
                extraction_method=ProvenanceType.EXPLICIT,
                evidence=[ev],
            )
        ],
        merge_decisions=[
            ResolutionMergeRecord(
                surface_name="Brain Synapse",
                canonical_key="neuron",
                canonical_name="Neuron",
                node_type=NodeType.CONCEPT,
                merged_into_existing=True,
                reason="bad merge",
            )
        ],
        workspace_id="ws-1",
    )
    dto_res = evaluator.evaluate_example(ex1, dto_pred, workspace_id="ws-1")
    assert len(dto_res.forbidden_merge_violations) == 1
    assert len(dto_res.forbidden_relationship_violations) == 1

    # Missing KG spec on non-KG dataset, missing prediction policy, empty predictions, pending rejection, malformed inputs
    no_spec_report = evaluator.evaluate_dataset(gold_ds, [], missing_prediction_policy="skip")
    assert no_spec_report.evaluated_count == 0
    assert no_spec_report.skipped_by_reason["missing_kg_spec"] == 13
    assert no_spec_report.skipped_by_reason["pending_annotation"] == 1

    with pytest.raises(EvaluationError, match="Missing KG prediction"):
        evaluator.evaluate_dataset(kg_ds, [], missing_prediction_policy="raise")

    empty_pred_res = evaluator.evaluate_example(ex1, KGPrediction(example_id="KG-01"))
    assert empty_pred_res.matched_entity_count == 0
    assert empty_pred_res.entity_f1 == 0.0

    with pytest.raises(EvaluationError, match="needs_annotation"):
        evaluator.evaluate_example(kg_ds.examples[-1], KGPrediction(example_id="KG-06"))
    with pytest.raises(ValueError, match="must be >= 1"):
        KGPredictedEntity(canonical_name="Neuron", node_type=NodeType.CONCEPT, supporting_segment_ids=[0])
    with pytest.raises(EvaluationError, match="Workspace isolation violation"):
        evaluator.evaluate_example(
            ex1,
            KGPrediction(example_id="KG-01", workspace_id="ws-evil"),
            workspace_id="ws-1",
        )


def test_contradiction_candidate_priority_filtering_and_kg_hardening_fixes() -> None:
    contra_ds = load_dataset(_CONTRA_PATH)
    ex3 = next(ex for ex in contra_ds.examples if ex.example_id == "CONTRA-03")
    cit_a = Citation(
        citation_id="E1",
        video_id=ex3.selected_video_ids[0],
        video_title="Ch 1",
        youtube_video_id="aircAruvnKk",
        segment_id=1914,
        start_sec=738.34,
        end_sec=742.0,
        cited_text="almost 13,000 knobs and dials",
        timestamp_url=None,
        display_label="[Ch 1]",
    )
    cit_b = Citation(
        citation_id="E2",
        video_id=ex3.selected_video_ids[1],
        video_title="Ch 2",
        youtube_video_id="IHZwWFHWa-w",
        segment_id=2446,
        start_sec=513.4,
        end_sec=518.0,
        cited_text="column vector",
        timestamp_url=None,
        display_label="[Ch 2]",
    )
    cit_noise = Citation(
        citation_id="E3",
        video_id=ex3.selected_video_ids[0],
        video_title="Ch 1",
        youtube_video_id="aircAruvnKk",
        segment_id=9999,
        start_sec=10.0,
        end_sec=12.0,
        cited_text="unrelated segment",
        timestamp_url=None,
        display_label="[Ch 1]",
    )
    mixed_report = ContradictionReport(
        topic_or_question=ex3.question,
        status=AnswerStatus.ANSWERED,
        evidence_strength=EvidenceStrength.STRONG,
        candidates=[
            ContradictionCandidate(
                candidate_id="rejected_noise",
                claim_a="Noise claim",
                claim_b="Noise claim B",
                video_id_a=cit_noise.video_id,
                video_id_b=cit_b.video_id,
                source_video_a="Ch 1",
                source_video_b="Ch 2",
                start_sec_a=10.0,
                end_sec_a=12.0,
                start_sec_b=513.4,
                end_sec_b=518.0,
                timestamp_url_a=None,
                timestamp_url_b=None,
                excerpt_a=cit_noise.cited_text,
                excerpt_b=cit_b.cited_text,
                citation_a=cit_noise,
                citation_b=cit_b,
                conflict_explanation="Unrelated rejected candidate.",
                label=ContradictionLabel.NOT_A_CONTRADICTION,
                review_status=ReviewStatus.PENDING_REVIEW,
            ),
            ContradictionCandidate(
                candidate_id="winning_candidate",
                claim_a="Visualizes network weights as 13,000 knobs and dials.",
                claim_b="Organizes all weights and biases into a single column vector.",
                video_id_a=cit_a.video_id,
                video_id_b=cit_b.video_id,
                source_video_a="Ch 1",
                source_video_b="Ch 2",
                start_sec_a=738.34,
                end_sec_a=742.0,
                start_sec_b=513.4,
                end_sec_b=518.0,
                timestamp_url_a=None,
                timestamp_url_b=None,
                excerpt_a=cit_a.cited_text,
                excerpt_b=cit_b.cited_text,
                citation_a=cit_a,
                citation_b=cit_b,
                conflict_explanation="Different pedagogical framing.",
                label=ContradictionLabel.DIFFERENT_PERSPECTIVES,
                review_status=ReviewStatus.PENDING_REVIEW,
            ),
        ],
    )
    pred = contradiction_prediction_from_report("CONTRA-03", mixed_report)
    assert pred.predicted_label == ContradictionLabel.DIFFERENT_PERSPECTIVES
    assert pred.segment_ids_a == [1914]
    assert pred.segment_ids_b == [2446]
    assert 9999 not in pred.segment_ids_a

    # KG provenance precedence (EXPLICIT beats MODEL_INFERRED regardless of evidence order)
    kg_ds = load_dataset(_KG_PATH)
    kg_eval = KGEvaluator()
    ex1 = kg_ds.examples[0]
    ev_inferred = KnowledgeEvidenceRecord(
        workspace_id="ws-1",
        video_id=ex1.selected_video_ids[0],
        video_title="Ch 1",
        segment_id=1768,
        start_sec=172.5,
        end_sec=175.0,
        excerpt="Inferred summary.",
        evidence_type=ProvenanceType.MODEL_INFERRED,
    )
    ev_explicit = KnowledgeEvidenceRecord(
        workspace_id="ws-1",
        video_id=ex1.selected_video_ids[0],
        video_title="Ch 1",
        segment_id=1768,
        start_sec=172.5,
        end_sec=175.0,
        excerpt="Think of a neuron as a thing that holds a number.",
        evidence_type=ProvenanceType.EXPLICIT,
    )
    dto_mixed = kg_prediction_from_graph_dtos(
        "KG-01",
        nodes=[
            KnowledgeNodeDTO(
                id="n1",
                workspace_id="ws-1",
                canonical_key="neuron",
                canonical_name="Neuron",
                node_type=NodeType.CONCEPT,
                description="Neuron",
                surface_forms=["Neuron"],
                supporting_video_ids=[ex1.selected_video_ids[0]],
                evidence=[ev_inferred, ev_explicit],
            )
        ],
        edges=[],
        workspace_id="ws-1",
    )
    assert dto_mixed.entities[0].provenance_type == ProvenanceType.EXPLICIT

    # KG multi-edge type-mismatch fix on KG-04 (must not false-flag when exact edge follows later)
    ex4 = next(ex for ex in kg_ds.examples if ex.example_id == "KG-04")
    # Forbidden merge check ignores unrelated NodeType.PROCESS
    unrelated_type_pred = KGPrediction(
        example_id="KG-04",
        entities=[
            KGPredictedEntity(
                canonical_name="Gradient Descent",
                node_type=NodeType.PROCESS,  # Neither METHOD nor CONCEPT
                surface_forms=["Gradient Descent", "Backpropagation"],
                supporting_segment_ids=[2476],
            )
        ],
        relationships=[
            KGPredictedRelationship(
                source_canonical_name="Gradient Descent",
                source_type=NodeType.METHOD,
                relationship_type="maximizes",  # Wrong type on one edge -> counted once
                target_canonical_name="Cost Function",
                target_type=NodeType.CONCEPT,
                provenance_type=ProvenanceType.PARAPHRASED,
                confidence_label=ConfidenceLabel.MEDIUM,
                supporting_segment_ids=[2476],
            ),
            KGPredictedRelationship(
                source_canonical_name="Backpropagation",
                source_type=NodeType.METHOD,
                relationship_type="computes",
                target_canonical_name="Negative Gradient",
                target_type=NodeType.TECHNICAL_TERM,
                provenance_type=ProvenanceType.MODEL_INFERRED,
                confidence_label=ConfidenceLabel.INFERRED_ONLY,
                supporting_segment_ids=[2448, 2459, 2461],
            ),
        ],
    )
    res_fixed = kg_eval.evaluate_example(ex4, unrelated_type_pred)
    assert res_fixed.forbidden_merge_violations == []
    assert res_fixed.type_mismatch_count == 1
    assert res_fixed.matched_relationship_count == 1
