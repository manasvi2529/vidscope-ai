"""Strict validation and backward-compatibility tests for Phase 3A.1 typed schemas."""

from __future__ import annotations

import copy
import json
import subprocess
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

from vidscope.answering.models import ContradictionLabel
from vidscope.evaluation.dataset_loader import load_dataset
from vidscope.evaluation.models import (
    AnnotationStatus,
    ContradictionAnnotationSpec,
    DatasetValidationError,
    DifficultyLevel,
    EvaluationCategory,
    EvaluationDataset,
    EvaluationExample,
    ExpectedCitationRequirements,
    KGAnnotationSpec,
    KGEntityAnnotation,
    KGForbiddenMergeSpec,
    KGRelationshipAnnotation,
)
from vidscope.knowledge.models import ConfidenceLabel, NodeType, ProvenanceType

_REPO_ROOT = Path(__file__).resolve().parents[2]


def _v1_0_example_payload() -> dict[str, Any]:
    return {
        "example_id": "LEGACY-01",
        "question": "Legacy question without typed contradiction, kg, or timestamp specs.",
        "category": "single_video_factual",
        "difficulty": "easy",
        "dataset_version": "1.0.0",
        "selected_video_ids": ["vid-1"],
        "relevant_segment_ids": [101, 102],
        "relevance_grades": {"101": 2, "102": 1},
        "expected_answer_characteristics": {
            "required_facts": ["Fact one"],
            "forbidden_claims": [],
        },
        "expected_abstention": False,
        "expected_citation_requirements": {
            "min_citations": 1,
            "required_video_ids": ["vid-1"],
            "required_citation_ids": [],
            "allow_empty_when_abstained": True,
        },
        "annotation_status": "verified_neon_evidence",
    }


def _valid_contradiction_example(**overrides: Any) -> dict[str, Any]:
    base: dict[str, Any] = {
        "example_id": "C-TEST",
        "question": "Compare Video 1 and Video 2 claims.",
        "category": "different_perspectives",
        "difficulty": "medium",
        "dataset_version": "1.1.0",
        "selected_video_ids": ["vid-1", "vid-2"],
        "relevant_segment_ids": [101, 202],
        "relevance_grades": {"101": 2, "202": 2},
        "expected_answer_characteristics": {"required_facts": [], "forbidden_claims": []},
        "expected_abstention": False,
        "expected_citation_requirements": {
            "min_citations": 2,
            "required_video_ids": ["vid-1", "vid-2"],
            "required_citation_ids": [],
            "allow_empty_when_abstained": True,
        },
        "annotation_status": "verified_neon_evidence",
        "contradiction_spec": {
            "expected_label": "Different context",
            "claim_a_summary": "Claim in video 1.",
            "claim_b_summary": "Claim in video 2.",
            "segment_ids_a": [101],
            "segment_ids_b": [202],
            "video_ids_a": ["vid-1"],
            "video_ids_b": ["vid-2"],
            "require_cross_video": True,
            "notes": "Context distinction.",
        },
    }
    base.update(overrides)
    return base


def _valid_kg_example(**overrides: Any) -> dict[str, Any]:
    base: dict[str, Any] = {
        "example_id": "KG-TEST",
        "question": "Verify KG entities and edges.",
        "category": "single_video_factual",
        "difficulty": "medium",
        "dataset_version": "1.1.0",
        "selected_video_ids": ["vid-1"],
        "relevant_segment_ids": [101, 102],
        "relevance_grades": {"101": 2, "102": 2},
        "expected_answer_characteristics": {"required_facts": [], "forbidden_claims": []},
        "expected_abstention": False,
        "expected_citation_requirements": {
            "min_citations": 1,
            "required_video_ids": ["vid-1"],
            "required_citation_ids": [],
            "allow_empty_when_abstained": True,
        },
        "annotation_status": "verified_neon_evidence",
        "kg_spec": {
            "expected_entities": [
                {
                    "canonical_name": "Gradient Descent",
                    "node_type": "method",
                    "accepted_aliases": ["GD"],
                    "provenance_type": "explicit",
                    "supporting_segment_ids": [101],
                },
                {
                    "canonical_name": "Cost Function",
                    "node_type": "concept",
                    "accepted_aliases": [],
                    "provenance_type": "explicit",
                    "supporting_segment_ids": [102],
                },
            ],
            "expected_relationships": [
                {
                    "source_canonical_name": "Gradient Descent",
                    "source_type": "method",
                    "relationship_type": "minimizes",
                    "target_canonical_name": "Cost Function",
                    "target_type": "concept",
                    "provenance_type": "explicit",
                    "allowed_confidence_labels": ["high", "medium"],
                    "supporting_segment_ids": [101, 102],
                }
            ],
            "forbidden_relationships": [],
            "forbidden_merges": [
                {
                    "name_a": "Gradient Descent",
                    "node_type_a": "method",
                    "name_b": "Cost Function",
                    "node_type_b": "concept",
                }
            ],
        },
    }
    base.update(overrides)
    return base


def test_v1_0_0_datasets_and_historical_commit_snapshots_still_load(tmp_path: Path) -> None:
    # Inline v1.0.0 payload loads and defaults all new optional fields to None
    legacy_payload = {
        "dataset_id": "legacy_v1_0",
        "version": "1.0.0",
        "description": "Legacy v1.0.0 schema payload.",
        "created_at": "2026-12-10T21:00:00Z",
        "examples": [_v1_0_example_payload()],
    }
    legacy_path = tmp_path / "legacy_v1_0.json"
    legacy_path.write_text(json.dumps(legacy_payload), encoding="utf-8")

    ds = load_dataset(legacy_path)
    ex = ds.examples[0]
    assert ex.contradiction_spec is None
    assert ex.kg_spec is None
    assert ex.expected_citation_requirements.expected_timestamp_range_sec is None

    # Exact Phase 2 commit (8924f52) v1.0.0 datasets also still validate cleanly
    for rel_path in (
        "eval/datasets/vidscope_gold_v1.json",
        "eval/datasets/vidscope_contradictions_v1.json",
        "eval/datasets/vidscope_kg_gold_v1.json",
    ):
        raw_text = subprocess.check_output(
            ["git", "show", f"8924f52:{rel_path}"],
            cwd=str(_REPO_ROOT),
            text=True,
            encoding="utf-8",
        )
        parsed = EvaluationDataset.model_validate_json(raw_text)
        assert parsed.version == "1.0.0"
        assert all(item.contradiction_spec is None and item.kg_spec is None for item in parsed.examples)


def test_optional_fields_default_to_none() -> None:
    ex = EvaluationExample(
        example_id="MIN-1",
        question="Sample question?",
        category=EvaluationCategory.SINGLE_VIDEO_FACTUAL,
        difficulty=DifficultyLevel.EASY,
        dataset_version="1.1.0",
        expected_abstention=False,
        annotation_status=AnnotationStatus.VERIFIED_NEON_EVIDENCE,
    )
    assert ex.contradiction_spec is None
    assert ex.kg_spec is None
    assert ex.expected_citation_requirements.expected_timestamp_range_sec is None


def test_strict_enum_validation_rejects_invalid_values() -> None:
    with pytest.raises(ValidationError):
        ContradictionAnnotationSpec(
            expected_label="True contradiction",  # type: ignore[arg-type]
            claim_a_summary="A",
            claim_b_summary="B",
            segment_ids_a=[1],
            segment_ids_b=[2],
            video_ids_a=["v1"],
            video_ids_b=["v2"],
        )

    with pytest.raises(ValidationError):
        KGEntityAnnotation(
            canonical_name="Neuron",
            node_type="unknown_type",  # type: ignore[arg-type]
            provenance_type=ProvenanceType.EXPLICIT,
            supporting_segment_ids=[1],
        )

    with pytest.raises(ValidationError):
        KGRelationshipAnnotation(
            source_canonical_name="A",
            source_type=NodeType.CONCEPT,
            relationship_type="uses",
            target_canonical_name="B",
            target_type=NodeType.CONCEPT,
            provenance_type="guessed",  # type: ignore[arg-type]
            allowed_confidence_labels=[ConfidenceLabel.HIGH],
            supporting_segment_ids=[1],
        )

    # model_inferred edges must only permit ConfidenceLabel.INFERRED_ONLY
    with pytest.raises(ValidationError, match="INFERRED_ONLY"):
        KGRelationshipAnnotation(
            source_canonical_name="A",
            source_type=NodeType.CONCEPT,
            relationship_type="uses",
            target_canonical_name="B",
            target_type=NodeType.CONCEPT,
            provenance_type=ProvenanceType.MODEL_INFERRED,
            allowed_confidence_labels=[ConfidenceLabel.HIGH],
            supporting_segment_ids=[1],
        )


@pytest.mark.parametrize("bad_id", [True, False, 0, -5, "abc"])
def test_invalid_ids_and_booleans_rejected(bad_id: Any) -> None:
    with pytest.raises(ValidationError):
        ContradictionAnnotationSpec(
            expected_label=ContradictionLabel.DIFFERENT_CONTEXT,
            claim_a_summary="A",
            claim_b_summary="B",
            segment_ids_a=[bad_id],
            segment_ids_b=[2],
            video_ids_a=["v1"],
            video_ids_b=["v2"],
        )

    with pytest.raises(ValidationError):
        KGEntityAnnotation(
            canonical_name="Neuron",
            node_type=NodeType.CONCEPT,
            provenance_type=ProvenanceType.EXPLICIT,
            supporting_segment_ids=[bad_id],
        )


def test_duplicate_ids_and_aliases_rejected() -> None:
    with pytest.raises(ValidationError, match="duplicate segment ID"):
        ContradictionAnnotationSpec(
            expected_label=ContradictionLabel.DIFFERENT_CONTEXT,
            claim_a_summary="A",
            claim_b_summary="B",
            segment_ids_a=[10, 10],
            segment_ids_b=[20],
            video_ids_a=["v1"],
            video_ids_b=["v2"],
        )

    with pytest.raises(ValidationError, match="duplicate entry"):
        ContradictionAnnotationSpec(
            expected_label=ContradictionLabel.DIFFERENT_CONTEXT,
            claim_a_summary="A",
            claim_b_summary="B",
            segment_ids_a=[10],
            segment_ids_b=[20],
            video_ids_a=["v1", "v1"],
            video_ids_b=["v2"],
        )

    with pytest.raises(ValidationError, match="duplicate"):
        KGEntityAnnotation(
            canonical_name="Rectified Linear Unit",
            node_type=NodeType.METHOD,
            accepted_aliases=["ReLU", "relu"],
            provenance_type=ProvenanceType.EXPLICIT,
            supporting_segment_ids=[10],
        )


def test_claim_segment_ownership_and_subset_validation() -> None:
    # segment_ids_b=[999] is not inside relevant_segment_ids=[101, 202]
    bad_subset = _valid_contradiction_example()
    bad_subset["contradiction_spec"]["segment_ids_b"] = [999]
    with pytest.raises(ValidationError, match="included in relevant_segment_ids"):
        EvaluationExample.model_validate(bad_subset)

    # video_ids_b=['vid-other'] is outside selected_video_ids=['vid-1', 'vid-2']
    bad_video = _valid_contradiction_example()
    bad_video["contradiction_spec"]["video_ids_b"] = ["vid-other"]
    with pytest.raises(ValidationError, match="belong to selected_video_ids"):
        EvaluationExample.model_validate(bad_video)

    # require_cross_video=True rejects single-video claim pairs
    same_video = _valid_contradiction_example()
    same_video["contradiction_spec"]["video_ids_b"] = ["vid-1"]
    with pytest.raises(ValidationError, match="require_cross_video=True"):
        EvaluationExample.model_validate(same_video)


def test_insufficient_context_and_abstention_consistency_rules() -> None:
    # Insufficient context MAY keep explanatory evidence in relevant_segment_ids
    partial_insufficient = _valid_contradiction_example(
        relevant_segment_ids=[2459, 2461],
        relevance_grades={"2459": 1, "2461": 2},
        expected_abstention=True,
        contradiction_spec={
            "expected_label": "Insufficient context",
            "claim_a_summary": "",
            "claim_b_summary": "",
            "segment_ids_a": [],
            "segment_ids_b": [],
            "video_ids_a": [],
            "video_ids_b": [],
            "require_cross_video": False,
            "notes": "Segments explain why backpropagation derivation is deferred.",
        },
    )
    validated = EvaluationExample.model_validate(partial_insufficient)
    assert validated.relevant_segment_ids == [2459, 2461]

    # expected_abstention=True cannot coexist with Potential contradiction
    bad_abstain_label = _valid_contradiction_example(expected_abstention=True)
    with pytest.raises(ValidationError, match="expected_label='Insufficient context'"):
        EvaluationExample.model_validate(bad_abstain_label)

    # expected_abstention=True cannot fabricate paired claims even if label is Insufficient context
    bad_abstain_claims = copy.deepcopy(partial_insufficient)
    bad_abstain_claims["contradiction_spec"]["claim_a_summary"] = "Fabricated claim A"
    with pytest.raises(ValidationError, match="must not coexist"):
        EvaluationExample.model_validate(bad_abstain_claims)

    # Insufficient context with paired claims A & B must be rejected
    with pytest.raises(ValidationError, match="Insufficient context"):
        ContradictionAnnotationSpec(
            expected_label=ContradictionLabel.INSUFFICIENT_CONTEXT,
            claim_a_summary="Claim A",
            claim_b_summary="Claim B",
            segment_ids_a=[1],
            segment_ids_b=[2],
            video_ids_a=["v1"],
            video_ids_b=["v2"],
            require_cross_video=True,
        )

    # expected_abstention=True cannot coexist with positive KG entities
    bad_kg_abstain = _valid_kg_example(expected_abstention=True)
    with pytest.raises(ValidationError, match="expected KG entities"):
        EvaluationExample.model_validate(bad_kg_abstain)


def test_kg_endpoint_consistency_and_supporting_segment_subset() -> None:
    valid_kg = EvaluationExample.model_validate(_valid_kg_example())
    assert valid_kg.kg_spec is not None

    # Relationship referencing an undeclared endpoint must fail
    missing_endpoint = _valid_kg_example()
    missing_endpoint["kg_spec"]["expected_relationships"][0]["target_canonical_name"] = "Undeclared"
    with pytest.raises(ValidationError, match="not declared in expected_entities"):
        EvaluationExample.model_validate(missing_endpoint)

    # Self-loop edge must fail
    with pytest.raises(ValidationError, match="self-loop"):
        KGRelationshipAnnotation(
            source_canonical_name="Neuron",
            source_type=NodeType.CONCEPT,
            relationship_type="uses",
            target_canonical_name="neuron",
            target_type=NodeType.CONCEPT,
            provenance_type=ProvenanceType.EXPLICIT,
            allowed_confidence_labels=[ConfidenceLabel.HIGH],
            supporting_segment_ids=[101],
        )

    # Supporting segment outside relevant_segment_ids must fail
    outside_seg = _valid_kg_example()
    outside_seg["kg_spec"]["expected_entities"][0]["supporting_segment_ids"] = [999]
    with pytest.raises(ValidationError, match="outside relevant_segment_ids"):
        EvaluationExample.model_validate(outside_seg)


@pytest.mark.parametrize(
    "bad_rel_type",
    [
        "",
        "   ",
        "Uses",
        "maps into",
        "maps-into",
        "123_rel",
        "_leading",
        "double__underscore",
        "a" * 129,
        "uses/defines",
    ],
)
def test_unsupported_relationship_types_rejected(bad_rel_type: str) -> None:
    with pytest.raises(ValidationError, match="relationship_type"):
        KGRelationshipAnnotation(
            source_canonical_name="Gradient Descent",
            source_type=NodeType.METHOD,
            relationship_type=bad_rel_type,
            target_canonical_name="Cost Function",
            target_type=NodeType.CONCEPT,
            provenance_type=ProvenanceType.EXPLICIT,
            allowed_confidence_labels=[ConfidenceLabel.HIGH],
            supporting_segment_ids=[101],
        )


def test_forbidden_merge_validation() -> None:
    valid = KGForbiddenMergeSpec(
        name_a="Weight",
        node_type_a=NodeType.CONCEPT,
        name_b="Bias",
        node_type_b=NodeType.CONCEPT,
    )
    assert valid.name_a == "Weight"

    with pytest.raises(ValidationError, match="identical"):
        KGForbiddenMergeSpec(
            name_a="Weight",
            node_type_a=NodeType.CONCEPT,
            name_b="weight",
            node_type_b=NodeType.CONCEPT,
        )


@pytest.mark.parametrize(
    "bad_range",
    [
        [True, 10.0],
        [0.0, False],
        [-1.0, 5.0],
        [10.0, 10.0],
        [10.0, 5.0],
        [0.0, float("inf")],
        [float("nan"), 1.0],
        [1.0],
        [1.0, 2.0, 3.0],
    ],
)
def test_timestamp_range_validation_rejects_invalid_bounds(bad_range: Any) -> None:
    with pytest.raises(ValidationError):
        ExpectedCitationRequirements(expected_timestamp_range_sec=bad_range)


def test_timestamp_range_valid_bounds_and_loader_rejection(tmp_path: Path) -> None:
    req = ExpectedCitationRequirements(expected_timestamp_range_sec=(0, 12.5))
    assert req.expected_timestamp_range_sec == (0.0, 12.5)

    bad_ds = {
        "dataset_id": "bad_typed_ds",
        "version": "1.1.0",
        "description": "Invalid timestamp range test.",
        "created_at": "2026-12-10T21:00:00Z",
        "examples": [
            {
                **_v1_0_example_payload(),
                "dataset_version": "1.1.0",
                "expected_citation_requirements": {
                    "min_citations": 1,
                    "required_video_ids": ["vid-1"],
                    "required_citation_ids": [],
                    "allow_empty_when_abstained": True,
                    "expected_timestamp_range_sec": [20.0, 10.0],
                },
            }
        ],
    }
    bad_path = tmp_path / "bad_ts.json"
    bad_path.write_text(json.dumps(bad_ds), encoding="utf-8")
    with pytest.raises(DatasetValidationError, match="expected_timestamp_range_sec"):
        load_dataset(bad_path)
