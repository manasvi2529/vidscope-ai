"""Deterministic unit tests for retrieval metrics with hand-calculated ground truth."""

from __future__ import annotations

import copy
import math

import pytest

from vidscope.evaluation.models import (
    AnnotationStatus,
    DifficultyLevel,
    EvaluationCategory,
    EvaluationExample,
    MetricResult,
    RetrievalMethod,
    RetrievalResult,
)
from vidscope.evaluation.retrieval_metrics import (
    capped_recall_at_k,
    deduplicate_preserving_order,
    evaluate_capped_recall_at_k,
    evaluate_mrr,
    evaluate_ndcg_at_k,
    evaluate_precision_at_k,
    evaluate_recall_at_k,
    evaluate_retrieval_metrics,
    mean_reciprocal_rank,
    ndcg_at_k,
    precision_at_k,
    recall_at_k,
    reciprocal_rank,
)


def _make_example(
    example_id: str,
    relevant_segment_ids: list[int],
    *,
    relevance_grades: dict[int, int] | None = None,
) -> EvaluationExample:
    return EvaluationExample(
        example_id=example_id,
        question=f"Question for {example_id}",
        category=EvaluationCategory.SINGLE_VIDEO_FACTUAL,
        difficulty=DifficultyLevel.EASY,
        dataset_version="1.0.0",
        selected_video_ids=["vid-1"],
        relevant_segment_ids=relevant_segment_ids,
        relevance_grades=relevance_grades or {},
        expected_abstention=not relevant_segment_ids,
        annotation_status=AnnotationStatus.VERIFIED_NEON_EVIDENCE,
    )


def _make_result(example_id: str, retrieved_segment_ids: list[int]) -> RetrievalResult:
    return RetrievalResult(
        example_id=example_id,
        retrieval_method=RetrievalMethod.HYBRID,
        retrieved_segment_ids=retrieved_segment_ids,
    )


def test_perfect_ranking_metrics() -> None:
    retrieved = [10, 20, 30]
    relevant = [10, 20, 30]

    assert recall_at_k(retrieved, relevant, k=3) == pytest.approx(1.0)
    assert capped_recall_at_k(retrieved, relevant, k=3) == pytest.approx(1.0)
    assert precision_at_k(retrieved, relevant, k=3) == pytest.approx(1.0)
    assert reciprocal_rank(retrieved, relevant) == pytest.approx(1.0)
    assert ndcg_at_k(retrieved, {10: 2, 20: 1, 30: 1}, k=3) == pytest.approx(1.0)


def test_recall_vs_capped_recall_distinct_when_relevant_exceeds_k() -> None:
    # 5 relevant segments total, K = 2, top-2 retrieved are both relevant:
    # Recall@2 = 2 / 5 = 0.4; CappedRecall@2 = 2 / min(2, 5) = 2 / 2 = 1.0
    retrieved = [101, 102, 103]
    relevant = [101, 102, 103, 104, 105]

    assert recall_at_k(retrieved, relevant, k=2) == pytest.approx(0.4)
    assert capped_recall_at_k(retrieved, relevant, k=2) == pytest.approx(1.0)


def test_no_relevant_results_and_empty_results() -> None:
    relevant = [10, 20]
    assert recall_at_k([91, 92, 93], relevant, k=3) == 0.0
    assert capped_recall_at_k([91, 92, 93], relevant, k=3) == 0.0
    assert precision_at_k([91, 92, 93], relevant, k=3) == 0.0
    assert reciprocal_rank([91, 92, 93], relevant) == 0.0
    assert ndcg_at_k([91, 92, 93], {10: 2, 20: 1}, k=3) == 0.0

    # Empty retrieved list
    assert recall_at_k([], relevant, k=5) == 0.0
    assert capped_recall_at_k([], relevant, k=5) == 0.0
    assert precision_at_k([], relevant, k=5) == 0.0
    assert reciprocal_rank([], relevant) == 0.0
    assert ndcg_at_k([], {10: 2, 20: 1}, k=5) == 0.0


def test_rank_positions_one_k_and_beyond_k() -> None:
    relevant = [500]
    # Relevant item at rank 1
    assert reciprocal_rank([500, 1, 2], relevant) == pytest.approx(1.0)
    assert recall_at_k([500, 1, 2], relevant, k=3) == pytest.approx(1.0)
    assert precision_at_k([500, 1, 2], relevant, k=3) == pytest.approx(1.0 / 3.0)

    # Relevant item at rank K (=3)
    assert reciprocal_rank([1, 2, 500, 4], relevant) == pytest.approx(1.0 / 3.0)
    assert recall_at_k([1, 2, 500, 4], relevant, k=3) == pytest.approx(1.0)
    assert precision_at_k([1, 2, 500, 4], relevant, k=3) == pytest.approx(1.0 / 3.0)

    # Relevant item beyond K (=3) at rank 4
    assert recall_at_k([1, 2, 3, 500], relevant, k=3) == 0.0
    assert capped_recall_at_k([1, 2, 3, 500], relevant, k=3) == 0.0
    assert precision_at_k([1, 2, 3, 500], relevant, k=3) == 0.0
    # Full ranking still gets 1 / 4 = 0.25 reciprocal rank
    assert reciprocal_rank([1, 2, 3, 500], relevant) == pytest.approx(0.25)


def test_fewer_results_than_k_counts_missing_slots_as_non_relevant() -> None:
    # Only 2 retrieved items for K=5, 1 of which is relevant:
    # Precision@5 = 1 / 5 = 0.20 (NOT 1 / 2)
    # Recall@5 = 1 / 2 = 0.50
    assert precision_at_k([10, 99], [10, 20], k=5) == pytest.approx(0.20)
    assert recall_at_k([10, 99], [10, 20], k=5) == pytest.approx(0.50)

    # nDCG@3 when 2 ideal grade=1 items exist and only 1 is retrieved:
    # DCG = 1 / log2(2) = 1.0
    # IDCG = 1 / log2(2) + 1 / log2(3) = 1.0 + 0.6309297535714575 = 1.6309297535714575
    expected_ndcg = 1.0 / (1.0 + (1.0 / math.log2(3)))
    assert ndcg_at_k([10], {10: 1, 20: 1}, k=3) == pytest.approx(expected_ndcg)


def test_duplicate_retrieved_ids_deduplicated_preserving_first_occurrence() -> None:
    raw = [99, 99, 10, 99, 20, 10]
    assert deduplicate_preserving_order(raw) == [99, 10, 20]

    # Deduped sequence is [99, 10, 20]:
    # - 10 moves from raw index 3 to deduped rank 2 -> RR = 0.5 (not 1/3)
    # - 10 appears twice in top 3 if un-deduped, but deduped top 2 is [99, 10] -> Recall@2 = 1/2 = 0.5
    assert reciprocal_rank(raw, [10, 20]) == pytest.approx(0.5)
    assert recall_at_k(raw, [10, 20], k=2) == pytest.approx(0.5)
    assert recall_at_k(raw, [10, 20], k=3) == pytest.approx(1.0)
    assert precision_at_k(raw, [10, 20], k=3) == pytest.approx(2.0 / 3.0)
    assert ndcg_at_k([10, 10, 20], {10: 2, 20: 1}, k=3) == pytest.approx(1.0)


def test_empty_relevant_set_handled_explicitly_single_and_batch() -> None:
    assert recall_at_k([1, 2, 3], [], k=3) == 0.0
    assert capped_recall_at_k([1, 2, 3], [], k=3) == 0.0
    assert precision_at_k([1, 2, 3], [], k=3) == 0.0
    assert reciprocal_rank([1, 2, 3], []) == 0.0
    assert ndcg_at_k([1, 2, 3], {}, k=3) == 0.0
    assert ndcg_at_k([1, 2, 3], {1: 0, 2: 0}, k=3) == 0.0

    # Batch evaluation excludes empty-relevance examples cleanly and tracks skipped_count
    examples = [
        _make_example("Q1", [10]),
        _make_example("Q2", []),
    ]
    results = [
        _make_result("Q1", [99, 10]),
        _make_result("Q2", [99, 100]),
    ]
    res_recall = evaluate_recall_at_k(examples, results, k=2)
    assert res_recall.evaluated_count == 1
    assert res_recall.skipped_count == 1
    assert res_recall.value == pytest.approx(1.0)
    assert res_recall.metadata["skipped_example_ids"] == ["Q2"]

    # All skipped batch returns 0.0 safely
    res_all_skipped = evaluate_mrr([_make_example("Q2", [])], [_make_result("Q2", [1])])
    assert res_all_skipped.evaluated_count == 0
    assert res_all_skipped.skipped_count == 1
    assert res_all_skipped.value == 0.0


def test_mean_reciprocal_rank_across_multiple_examples() -> None:
    # Q1: first hit at rank 1 -> 1.0
    # Q2: first hit at rank 2 -> 0.5
    # Q3: no hit -> 0.0
    # Mean = (1.0 + 0.5 + 0.0) / 3 = 0.5
    pairs = [
        ([10, 20], [10]),
        ([99, 30, 40], [30]),
        ([1, 2, 3], [500]),
    ]
    assert mean_reciprocal_rank(pairs) == pytest.approx(0.5)

    examples = [
        _make_example("Q1", [10]),
        _make_example("Q2", [30]),
        _make_example("Q3", [500]),
    ]
    results = [
        _make_result("Q1", [10, 20]),
        _make_result("Q2", [99, 30, 40]),
        _make_result("Q3", [1, 2, 3]),
    ]
    mrr_result = evaluate_mrr(examples, results)
    assert mrr_result.metric_name == "mrr"
    assert mrr_result.k is None
    assert mrr_result.evaluated_count == 3
    assert mrr_result.skipped_count == 0
    assert mrr_result.value == pytest.approx(0.5)


def test_ndcg_at_k_hand_calculated_graded_relevance() -> None:
    # Grades: seg 101 -> 2, seg 102 -> 1, seg 103 -> 0
    # Retrieved order: [102 (rel=1), 103 (rel=0), 101 (rel=2)]
    # Hand calculation for K = 3:
    #   DCG@3  = (2^1 - 1)/log2(2) + (2^0 - 1)/log2(3) + (2^2 - 1)/log2(4)
    #          = 1 / 1.0 + 0 + 3 / 2.0 = 2.5
    #   Ideal order: [101 (rel=2), 102 (rel=1)]
    #   IDCG@3 = (2^2 - 1)/log2(2) + (2^1 - 1)/log2(3)
    #          = 3.0 + 1 / log2(3)
    #   nDCG@3 = 2.5 / (3.0 + 1 / math.log2(3))
    grades = {101: 2, 102: 1, 103: 0}
    retrieved = [102, 103, 101]
    expected = 2.5 / (3.0 + (1.0 / math.log2(3)))

    assert ndcg_at_k(retrieved, grades, k=3) == pytest.approx(expected, rel=1e-12)

    # K = 2 drops 101 from retrieved while ideal top-2 keeps [101, 102]
    expected_k2 = 1.0 / (3.0 + (1.0 / math.log2(3)))
    assert ndcg_at_k(retrieved, grades, k=2) == pytest.approx(expected_k2, rel=1e-12)

    # Batch evaluate_ndcg_at_k uses graded map from EvaluationExample
    ex = _make_example("G1", [101, 102], relevance_grades=grades)
    batch_res = evaluate_ndcg_at_k([ex], [_make_result("G1", retrieved)], k=3)
    assert batch_res.value == pytest.approx(expected, rel=1e-12)


@pytest.mark.parametrize("bad_k", [0, -1, -100, True, False, 2.5, "3", None])
def test_invalid_k_rejected(bad_k: object) -> None:
    with pytest.raises(ValueError, match="Cutoff k"):
        recall_at_k([1, 2], [1], k=bad_k)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="Cutoff k"):
        capped_recall_at_k([1, 2], [1], k=bad_k)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="Cutoff k"):
        precision_at_k([1, 2], [1], k=bad_k)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="Cutoff k"):
        ndcg_at_k([1, 2], {1: 1}, k=bad_k)  # type: ignore[arg-type]
    if bad_k is not None:
        with pytest.raises((ValueError, Exception)):
            MetricResult(metric_name="recall", value=0.5, k=bad_k, evaluated_count=1)  # type: ignore[arg-type]
    else:
        mrr_metric = MetricResult(metric_name="mrr", value=0.5, k=None, evaluated_count=1)
        assert mrr_metric.k is None


@pytest.mark.parametrize("bad_grade", [-1, True, False, 1.5, "high", None])
def test_invalid_relevance_grades_rejected(bad_grade: object) -> None:
    with pytest.raises(ValueError, match="Relevance grade"):
        ndcg_at_k([1, 2], {1: bad_grade}, k=2)  # type: ignore[dict-item]


def test_retrieval_result_rejects_negative_or_non_finite_latency() -> None:
    with pytest.raises(ValueError, match="latency_ms"):
        RetrievalResult(
            example_id="Q1",
            retrieval_method=RetrievalMethod.SEMANTIC,
            retrieved_segment_ids=[1, 2],
            latency_ms=-0.01,
        )
    with pytest.raises(ValueError, match="latency_ms"):
        RetrievalResult(
            example_id="Q1",
            retrieval_method=RetrievalMethod.SEMANTIC,
            retrieved_segment_ids=[1, 2],
            latency_ms=float("nan"),
        )


def test_input_immutability_guaranteed() -> None:
    retrieved = [30, 10, 30, 20]
    relevant = [10, 20, 40]
    grades = {10: 2, 20: 1, 40: 1}
    examples = [_make_example("Q1", [10, 20, 40], relevance_grades=grades)]
    results = [_make_result("Q1", retrieved)]

    retrieved_snap = copy.deepcopy(retrieved)
    relevant_snap = copy.deepcopy(relevant)
    grades_snap = copy.deepcopy(grades)
    examples_snap = copy.deepcopy(examples)
    results_snap = copy.deepcopy(results)

    _ = recall_at_k(retrieved, relevant, k=3)
    _ = capped_recall_at_k(retrieved, relevant, k=2)
    _ = precision_at_k(retrieved, relevant, k=5)
    _ = reciprocal_rank(retrieved, relevant)
    _ = ndcg_at_k(retrieved, grades, k=3)
    suite = evaluate_retrieval_metrics(examples, results, k_values=(2, 3))

    assert retrieved == retrieved_snap
    assert relevant == relevant_snap
    assert grades == grades_snap
    assert examples == examples_snap
    assert results == results_snap
    assert suite["recall@2"].value == pytest.approx(1.0 / 3.0)
    assert suite["capped_recall@2"].value == pytest.approx(0.5)
    assert suite["mrr"].value == pytest.approx(0.5)
