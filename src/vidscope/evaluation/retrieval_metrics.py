"""Deterministic pure-Python retrieval evaluation metrics.

Public API Convention
---------------------
- Single-example scoring functions (``recall_at_k``, ``capped_recall_at_k``,
  ``precision_at_k``, ``reciprocal_rank``, ``ndcg_at_k``) return ``float`` in
  ``[0.0, 1.0]`` without mutating caller inputs.
- Pair/batch aggregators (``evaluate_recall_at_k``, ``evaluate_capped_recall_at_k``,
  ``evaluate_precision_at_k``, ``evaluate_mrr``, ``evaluate_ndcg_at_k``, and
  ``evaluate_retrieval_metrics``) return structured ``MetricResult`` summaries.
- Empty-relevance convention: single-example metrics return ``0.0`` when the
  ground-truth relevance set (or positive relevance grade map) is empty, while
  batch ``MetricResult`` evaluators exclude empty-relevance examples from
  ``evaluated_count`` and record them in ``skipped_count``.
"""

from __future__ import annotations

import math
from collections.abc import Collection, Hashable, Mapping, Sequence
from typing import TypeVar

from vidscope.evaluation.models import (
    EvaluationExample,
    MetricResult,
    RetrievalResult,
)

T = TypeVar("T", bound=Hashable)


def validate_k(k: int) -> int:
    """Validate retrieval cutoff ``k`` as a positive non-boolean integer."""
    if isinstance(k, bool) or not isinstance(k, int) or k <= 0:
        raise ValueError(f"Cutoff k must be a positive integer, got {k!r}.")
    return k


def deduplicate_preserving_order(items: Sequence[T]) -> list[T]:
    """Return a new list removing duplicate IDs while preserving first-seen order."""
    seen: set[T] = set()
    deduped: list[T] = []
    for item in items:
        if item not in seen:
            seen.add(item)
            deduped.append(item)
    return deduped


def validate_relevance_grades(relevance_grades: Mapping[T, int]) -> dict[T, int]:
    """Validate graded relevance mapping, rejecting booleans, floats, and negatives."""
    validated: dict[T, int] = {}
    for item_id, grade in relevance_grades.items():
        if isinstance(grade, bool) or not isinstance(grade, int) or grade < 0:
            raise ValueError(
                f"Relevance grade for '{item_id}' must be a non-negative integer, got {grade!r}."
            )
        validated[item_id] = grade
    return validated


def recall_at_k(
    retrieved_ids: Sequence[T],
    relevant_ids: Collection[T],
    *,
    k: int,
) -> float:
    """Compute Recall@K: |deduped(retrieved[:K]) ∩ relevant| / |relevant|.

    Returns ``0.0`` explicitly when ``relevant_ids`` is empty.
    """
    cutoff = validate_k(k)
    rel_set = set(relevant_ids)
    if not rel_set:
        return 0.0
    top_k = deduplicate_preserving_order(retrieved_ids)[:cutoff]
    hits = sum(1 for item_id in top_k if item_id in rel_set)
    return hits / len(rel_set)


def capped_recall_at_k(
    retrieved_ids: Sequence[T],
    relevant_ids: Collection[T],
    *,
    k: int,
) -> float:
    """Compute CappedRecall@K: |deduped(retrieved[:K]) ∩ relevant| / min(K, |relevant|).

    Keeps cutoff capacity separate from conventional Recall@K when ``|relevant| > K``.
    Returns ``0.0`` explicitly when ``relevant_ids`` is empty.
    """
    cutoff = validate_k(k)
    rel_set = set(relevant_ids)
    if not rel_set:
        return 0.0
    top_k = deduplicate_preserving_order(retrieved_ids)[:cutoff]
    hits = sum(1 for item_id in top_k if item_id in rel_set)
    return hits / min(cutoff, len(rel_set))


def precision_at_k(
    retrieved_ids: Sequence[T],
    relevant_ids: Collection[T],
    *,
    k: int,
) -> float:
    """Compute Precision@K: |deduped(retrieved[:K]) ∩ relevant| / K.

    When fewer than ``k`` unique results are returned, missing slots are treated as
    non-relevant (denominator remains ``k``). Returns ``0.0`` if ``relevant_ids`` is empty.
    """
    cutoff = validate_k(k)
    rel_set = set(relevant_ids)
    if not rel_set:
        return 0.0
    top_k = deduplicate_preserving_order(retrieved_ids)[:cutoff]
    hits = sum(1 for item_id in top_k if item_id in rel_set)
    return hits / cutoff


def reciprocal_rank(
    retrieved_ids: Sequence[T],
    relevant_ids: Collection[T],
) -> float:
    """Compute Reciprocal Rank of the first relevant item in ``deduped(retrieved_ids)``.

    Returns ``0.0`` if ``relevant_ids`` is empty or no relevant item is retrieved.
    """
    rel_set = set(relevant_ids)
    if not rel_set:
        return 0.0
    for rank, item_id in enumerate(deduplicate_preserving_order(retrieved_ids), start=1):
        if item_id in rel_set:
            return 1.0 / rank
    return 0.0


def mean_reciprocal_rank(
    queries: Sequence[tuple[Sequence[T], Collection[T]]],
) -> float:
    """Compute Mean Reciprocal Rank across ``(retrieved_ids, relevant_ids)`` pairs.

    Pairs with non-empty ``relevant_ids`` and zero retrieved hits contribute ``0.0``.
    Pairs with empty ``relevant_ids`` are excluded from the denominator; returns ``0.0``
    if no evaluable pairs exist.
    """
    scores = [
        reciprocal_rank(retrieved_ids, relevant_ids)
        for retrieved_ids, relevant_ids in queries
        if len(set(relevant_ids)) > 0
    ]
    if not scores:
        return 0.0
    return sum(scores) / len(scores)


def ndcg_at_k(
    retrieved_ids: Sequence[T],
    relevance_grades: Mapping[T, int],
    *,
    k: int,
) -> float:
    """Compute nDCG@K with graded relevance using DCG = sum((2^rel_i - 1) / log2(i + 2)).

    Returns ``0.0`` explicitly when no positive relevance grades exist.
    """
    cutoff = validate_k(k)
    grades = validate_relevance_grades(relevance_grades)

    ideal_grades = sorted((g for g in grades.values() if g > 0), reverse=True)[:cutoff]
    if not ideal_grades:
        return 0.0

    idcg = sum(((2**rel) - 1) / math.log2(idx + 2) for idx, rel in enumerate(ideal_grades))
    if idcg <= 0.0:
        return 0.0

    top_k = deduplicate_preserving_order(retrieved_ids)[:cutoff]
    dcg = 0.0
    for idx, item_id in enumerate(top_k):
        rel = grades.get(item_id, 0)
        if rel > 0:
            dcg += ((2**rel) - 1) / math.log2(idx + 2)
    return dcg / idcg


def _align_examples_and_results(
    examples: Sequence[EvaluationExample],
    results: Sequence[RetrievalResult],
) -> tuple[list[tuple[EvaluationExample, RetrievalResult]], dict[str, object]]:
    """Pair examples with retrieval results deterministically without mutating inputs."""
    example_seen: set[str] = set()
    for ex in examples:
        if ex.example_id in example_seen:
            raise ValueError(f"Duplicate EvaluationExample example_id '{ex.example_id}'.")
        example_seen.add(ex.example_id)

    result_by_id: dict[str, RetrievalResult] = {}
    methods: set[str] = set()
    for res in results:
        if res.example_id in result_by_id:
            raise ValueError(
                f"Duplicate RetrievalResult for example_id '{res.example_id}'. "
                "Evaluate one retrieval_method per batch."
            )
        result_by_id[res.example_id] = res
        methods.add(res.retrieval_method.value)

    aligned: list[tuple[EvaluationExample, RetrievalResult]] = []
    for ex in examples:
        res = result_by_id.get(ex.example_id)
        if res is None:
            raise ValueError(f"Missing RetrievalResult for example_id '{ex.example_id}'.")
        aligned.append((ex, res))

    meta: dict[str, object] = {}
    if len(methods) == 1:
        meta["retrieval_method"] = next(iter(methods))
    elif len(methods) > 1:
        meta["retrieval_methods"] = sorted(methods)
    return aligned, meta


def _example_grade_map(example: EvaluationExample) -> dict[int, int]:
    """Return validated grade mapping for an EvaluationExample (binary 1 if ungraded)."""
    if example.relevance_grades:
        return validate_relevance_grades(example.relevance_grades)
    return {seg_id: 1 for seg_id in example.relevant_segment_ids}


def _evaluate_k_metric(
    *,
    metric_name: str,
    examples: Sequence[EvaluationExample],
    results: Sequence[RetrievalResult],
    k: int,
    scorer_kind: str,
) -> MetricResult:
    cutoff = validate_k(k)
    aligned, meta = _align_examples_and_results(examples, results)

    per_example_scores: dict[str, float] = {}
    skipped_ids: list[str] = []

    for ex, res in aligned:
        if scorer_kind == "ndcg":
            grade_map = _example_grade_map(ex)
            has_positive = any(g > 0 for g in grade_map.values())
            if not has_positive:
                skipped_ids.append(ex.example_id)
                continue
            score = ndcg_at_k(res.retrieved_segment_ids, grade_map, k=cutoff)
        else:
            if not ex.relevant_segment_ids:
                skipped_ids.append(ex.example_id)
                continue
            if scorer_kind == "recall":
                score = recall_at_k(res.retrieved_segment_ids, ex.relevant_segment_ids, k=cutoff)
            elif scorer_kind == "capped_recall":
                score = capped_recall_at_k(
                    res.retrieved_segment_ids, ex.relevant_segment_ids, k=cutoff
                )
            elif scorer_kind == "precision":
                score = precision_at_k(
                    res.retrieved_segment_ids, ex.relevant_segment_ids, k=cutoff
                )
            else:
                raise ValueError(f"Unknown scorer_kind '{scorer_kind}'.")
        per_example_scores[ex.example_id] = score

    evaluated_count = len(per_example_scores)
    mean_value = (
        sum(per_example_scores.values()) / evaluated_count if evaluated_count > 0 else 0.0
    )
    meta.update(
        {
            "skipped_example_ids": skipped_ids,
            "per_example_scores": per_example_scores,
        }
    )
    return MetricResult(
        metric_name=metric_name,
        value=mean_value,
        k=cutoff,
        evaluated_count=evaluated_count,
        skipped_count=len(skipped_ids),
        metadata=meta,
    )


def evaluate_recall_at_k(
    examples: Sequence[EvaluationExample],
    results: Sequence[RetrievalResult],
    *,
    k: int,
) -> MetricResult:
    """Compute macro-averaged Recall@K across evaluable benchmark examples."""
    return _evaluate_k_metric(
        metric_name="recall_at_k",
        examples=examples,
        results=results,
        k=k,
        scorer_kind="recall",
    )


def evaluate_capped_recall_at_k(
    examples: Sequence[EvaluationExample],
    results: Sequence[RetrievalResult],
    *,
    k: int,
) -> MetricResult:
    """Compute macro-averaged CappedRecall@K across evaluable benchmark examples."""
    return _evaluate_k_metric(
        metric_name="capped_recall_at_k",
        examples=examples,
        results=results,
        k=k,
        scorer_kind="capped_recall",
    )


def evaluate_precision_at_k(
    examples: Sequence[EvaluationExample],
    results: Sequence[RetrievalResult],
    *,
    k: int,
) -> MetricResult:
    """Compute macro-averaged Precision@K across evaluable benchmark examples."""
    return _evaluate_k_metric(
        metric_name="precision_at_k",
        examples=examples,
        results=results,
        k=k,
        scorer_kind="precision",
    )


def evaluate_ndcg_at_k(
    examples: Sequence[EvaluationExample],
    results: Sequence[RetrievalResult],
    *,
    k: int,
) -> MetricResult:
    """Compute macro-averaged nDCG@K across evaluable benchmark examples."""
    return _evaluate_k_metric(
        metric_name="ndcg_at_k",
        examples=examples,
        results=results,
        k=k,
        scorer_kind="ndcg",
    )


def evaluate_mrr(
    examples: Sequence[EvaluationExample],
    results: Sequence[RetrievalResult],
) -> MetricResult:
    """Compute Mean Reciprocal Rank across evaluable benchmark examples."""
    aligned, meta = _align_examples_and_results(examples, results)
    per_example_scores: dict[str, float] = {}
    skipped_ids: list[str] = []

    for ex, res in aligned:
        if not ex.relevant_segment_ids:
            skipped_ids.append(ex.example_id)
            continue
        per_example_scores[ex.example_id] = reciprocal_rank(
            res.retrieved_segment_ids, ex.relevant_segment_ids
        )

    evaluated_count = len(per_example_scores)
    mean_value = (
        sum(per_example_scores.values()) / evaluated_count if evaluated_count > 0 else 0.0
    )
    meta.update(
        {
            "skipped_example_ids": skipped_ids,
            "per_example_scores": per_example_scores,
        }
    )
    return MetricResult(
        metric_name="mrr",
        value=mean_value,
        k=None,
        evaluated_count=evaluated_count,
        skipped_count=len(skipped_ids),
        metadata=meta,
    )


def evaluate_retrieval_metrics(
    examples: Sequence[EvaluationExample],
    results: Sequence[RetrievalResult],
    *,
    k_values: Sequence[int] = (1, 3, 5, 10),
) -> dict[str, MetricResult]:
    """Compute the full deterministic retrieval metric suite across cutoff values."""
    if not k_values:
        raise ValueError("k_values must contain at least one positive integer cutoff.")
    validated_ks = [validate_k(k) for k in k_values]

    suite: dict[str, MetricResult] = {
        "mrr": evaluate_mrr(examples, results),
    }
    for k in validated_ks:
        suite[f"recall@{k}"] = evaluate_recall_at_k(examples, results, k=k)
        suite[f"capped_recall@{k}"] = evaluate_capped_recall_at_k(examples, results, k=k)
        suite[f"precision@{k}"] = evaluate_precision_at_k(examples, results, k=k)
        suite[f"ndcg@{k}"] = evaluate_ndcg_at_k(examples, results, k=k)
    return suite


__all__ = [
    "capped_recall_at_k",
    "deduplicate_preserving_order",
    "evaluate_capped_recall_at_k",
    "evaluate_mrr",
    "evaluate_ndcg_at_k",
    "evaluate_precision_at_k",
    "evaluate_recall_at_k",
    "evaluate_retrieval_metrics",
    "mean_reciprocal_rank",
    "ndcg_at_k",
    "precision_at_k",
    "recall_at_k",
    "reciprocal_rank",
    "validate_k",
    "validate_relevance_grades",
]
