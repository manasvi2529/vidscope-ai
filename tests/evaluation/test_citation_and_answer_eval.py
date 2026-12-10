"""Deterministic unit tests for citation evaluation and Phase 1 isolation invariants."""

from __future__ import annotations

import copy

import pytest

from vidscope.evaluation.citation_evaluator import (
    aggregate_citation_metrics,
    evaluate_citations,
)
from vidscope.evaluation.models import CitationEvaluationResult


def test_perfect_citation_precision_recall_and_validity() -> None:
    result = evaluate_citations(
        example_id="VS-01",
        expected_citation_ids=["E1", "E2"],
        predicted_citation_ids=["[e1]", "E2"],
        valid_evidence_ids={"E1", "E2", "E3"},
    )

    assert isinstance(result, CitationEvaluationResult)
    assert result.predicted_citation_ids == ["E1", "E2"]
    assert result.valid_citation_ids == ["E1", "E2"]
    assert result.invalid_citation_ids == []
    assert result.missing_citation_ids == []
    assert result.duplicate_citation_ids == []
    assert result.citation_precision == pytest.approx(1.0)
    assert result.citation_recall == pytest.approx(1.0)
    assert result.citation_validity == pytest.approx(1.0)


def test_missing_expected_citations_reduces_recall_only() -> None:
    # Predicted 1 valid expected citation out of 2 expected -> Precision = 1/1 = 1.0, Recall = 1/2 = 0.5
    result = evaluate_citations(
        example_id="VS-02",
        expected_citation_ids=["E1", "E3"],
        predicted_citation_ids=["E1"],
        valid_evidence_ids={"E1", "E2", "E3"},
    )

    assert result.valid_citation_ids == ["E1"]
    assert result.invalid_citation_ids == []
    assert result.missing_citation_ids == ["E3"]
    assert result.citation_precision == pytest.approx(1.0)
    assert result.citation_recall == pytest.approx(0.5)
    assert result.citation_validity == pytest.approx(1.0)


def test_invalid_citation_ids_rejected_and_tracked() -> None:
    # Predicted E1 (valid & expected) and E99 (fabricated/invalid)
    # Deduped predicted = 2 -> Correct = 1 -> Precision = 0.5, Recall = 1.0, Validity = 0.5
    result = evaluate_citations(
        example_id="VS-03",
        expected_citation_ids=["E1"],
        predicted_citation_ids=["E1", "E99"],
        valid_evidence_ids={"E1", "E2"},
    )

    assert result.valid_citation_ids == ["E1"]
    assert result.invalid_citation_ids == ["E99"]
    assert result.missing_citation_ids == []
    assert result.citation_precision == pytest.approx(0.5)
    assert result.citation_recall == pytest.approx(1.0)
    assert result.citation_validity == pytest.approx(0.5)


def test_duplicate_predicted_citations_reported_and_deduplicated() -> None:
    # Without deduplication, ["E1", "E1"] vs expected ["E1", "E2"] could distort recall to 2/2 = 1.0.
    # Correct calculation: deduped predicted = ["E1"], duplicate = ["E1"],
    # Precision = 1/1 = 1.0, Recall = 1/2 = 0.5, Validity = 1/1 = 1.0.
    result = evaluate_citations(
        example_id="VS-04",
        expected_citation_ids=["E1", "E2"],
        predicted_citation_ids=["E1", "[e1]", "E1"],
        valid_evidence_ids={"E1", "E2"},
    )

    assert result.predicted_citation_ids == ["E1"]
    assert result.duplicate_citation_ids == ["E1", "E1"]
    assert result.missing_citation_ids == ["E2"]
    assert result.citation_precision == pytest.approx(1.0)
    assert result.citation_recall == pytest.approx(0.5)
    assert result.citation_validity == pytest.approx(1.0)


def test_empty_predictions_behavior() -> None:
    # Case 1: Citations expected, none predicted -> all 0.0
    no_pred_expected = evaluate_citations(
        example_id="VS-05A",
        expected_citation_ids=["E1", "E2"],
        predicted_citation_ids=[],
        valid_evidence_ids={"E1", "E2"},
    )
    assert no_pred_expected.missing_citation_ids == ["E1", "E2"]
    assert no_pred_expected.citation_precision == 0.0
    assert no_pred_expected.citation_recall == 0.0
    assert no_pred_expected.citation_validity == 0.0

    # Case 2: Neither expected nor predicted (e.g. abstention) -> all 1.0
    both_empty = evaluate_citations(
        example_id="VS-05B",
        expected_citation_ids=[],
        predicted_citation_ids=[],
        valid_evidence_ids={"E1"},
    )
    assert both_empty.citation_precision == 1.0
    assert both_empty.citation_recall == 1.0
    assert both_empty.citation_validity == 1.0


def test_no_expected_citations_with_predictions() -> None:
    # Spurious citations emitted when none expected: precision=0, recall=0, validity checks evidence universe
    result = evaluate_citations(
        example_id="VS-06",
        expected_citation_ids=[],
        predicted_citation_ids=["E1", "E99"],
        valid_evidence_ids={"E1"},
    )

    assert result.valid_citation_ids == ["E1"]
    assert result.invalid_citation_ids == ["E99"]
    assert result.missing_citation_ids == []
    assert result.citation_precision == 0.0
    assert result.citation_recall == 0.0
    assert result.citation_validity == pytest.approx(0.5)


def test_empty_evidence_universe_marks_all_predictions_invalid() -> None:
    # Even if predicted matches expected string ID, nothing can be valid without retrieved evidence!
    result = evaluate_citations(
        example_id="VS-07",
        expected_citation_ids=["E1"],
        predicted_citation_ids=["E1"],
        valid_evidence_ids=set(),
    )

    assert result.valid_citation_ids == []
    assert result.invalid_citation_ids == ["E1"]
    assert result.missing_citation_ids == ["E1"]
    assert result.citation_precision == 0.0
    assert result.citation_recall == 0.0
    assert result.citation_validity == 0.0


def test_mixed_valid_invalid_expected_and_unexpected_citations() -> None:
    # Expected: {E1, E2} (2)
    # Predicted: [E1, E3, E99] (3) where Valid = {E1, E2, E3}
    # Valid predicted: [E1, E3] (2) -> Validity = 2/3
    # Invalid predicted: [E99] (1)
    # Correct (in both Valid & Expected): {E1} (1)
    # Precision = 1/3, Recall = 1/2
    # Missing: [E2]
    result = evaluate_citations(
        example_id="VS-08",
        expected_citation_ids=["E1", "E2"],
        predicted_citation_ids=["E1", "E3", "E99"],
        valid_evidence_ids={"E1", "E2", "E3"},
    )

    assert result.valid_citation_ids == ["E1", "E3"]
    assert result.invalid_citation_ids == ["E99"]
    assert result.missing_citation_ids == ["E2"]
    assert result.citation_precision == pytest.approx(1.0 / 3.0)
    assert result.citation_recall == pytest.approx(0.5)
    assert result.citation_validity == pytest.approx(2.0 / 3.0)


def test_citation_inputs_not_mutated_and_blank_ids_rejected() -> None:
    expected = ["E1", "E2"]
    predicted = ["[e1]", "E1"]
    valid = {"E1", "E2"}
    exp_copy, pred_copy, valid_copy = copy.deepcopy(expected), copy.deepcopy(predicted), copy.deepcopy(valid)

    _ = evaluate_citations("VS-09", expected, predicted, valid)
    assert expected == exp_copy
    assert predicted == pred_copy
    assert valid == valid_copy

    with pytest.raises(ValueError, match="example_id"):
        evaluate_citations("   ", ["E1"], ["E1"], {"E1"})

    with pytest.raises(ValueError, match="predicted_citation_ids"):
        evaluate_citations("VS-10", ["E1"], ["  "], {"E1"})


def test_aggregate_citation_metrics_summary() -> None:
    r1 = evaluate_citations("VS-1", ["E1"], ["E1"], {"E1"})  # 1.0, 1.0, 1.0
    r2 = evaluate_citations("VS-2", ["E1", "E2"], ["E1", "E9"], {"E1", "E2"})  # 0.5, 0.5, 0.5
    summary = aggregate_citation_metrics([r1, r2])

    assert summary["citation_precision"].value == pytest.approx(0.75)
    assert summary["citation_recall"].value == pytest.approx(0.75)
    assert summary["citation_validity"].value == pytest.approx(0.75)
    assert summary["citation_precision"].evaluated_count == 2
    assert summary["citation_precision"].skipped_count == 0
    assert summary["citation_precision"].metadata["total_invalid_citations"] == 1
    assert summary["citation_precision"].metadata["total_missing_citations"] == 1

    empty_summary = aggregate_citation_metrics([])
    assert empty_summary["citation_precision"].evaluated_count == 0
    assert empty_summary["citation_precision"].value == 0.0
