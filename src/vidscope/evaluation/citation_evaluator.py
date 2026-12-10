"""Deterministic citation precision, recall, and validity evaluation.

This evaluator operates strictly on normalized citation/evidence identifiers
independently of Gemini and without altering production Day 3 ``CitationValidator``.

Empty-Input Convention
----------------------
1. Both ``expected_citation_ids`` and ``predicted_citation_ids`` empty:
   ``precision = 1.0``, ``recall = 1.0``, ``validity = 1.0`` (exact abstention match).
2. Non-empty ``expected_citation_ids`` and empty ``predicted_citation_ids``:
   ``precision = 0.0``, ``recall = 0.0``, ``validity = 0.0``.
3. Empty ``expected_citation_ids`` and non-empty ``predicted_citation_ids``:
   ``precision = 0.0``, ``recall = 0.0``, ``validity = |valid| / |deduped_predicted|``.
4. Both non-empty:
   - ``precision = |correct| / |deduped_predicted|``
   - ``recall = |correct| / |deduped_expected|``
   - ``validity = |valid| / |deduped_predicted|``
   where a predicted citation is ``correct`` iff it belongs to BOTH
   ``valid_evidence_ids`` and ``expected_citation_ids``.
"""

from __future__ import annotations

import re
from collections.abc import Collection, Sequence

from vidscope.evaluation.models import CitationEvaluationResult, MetricResult

_PROMPT_EVIDENCE_ID_RE = re.compile(r"^\[?(E\d+)\]?$", re.IGNORECASE)


def normalize_citation_identifier(raw_id: str, *, field_name: str = "citation_id") -> str:
    """Normalize prompt evidence tokens ('[e1]', 'e1' -> 'E1') while preserving general IDs."""
    if not isinstance(raw_id, str):
        raise ValueError(f"{field_name} entries must be strings, got {type(raw_id).__name__}.")
    cleaned = raw_id.strip()
    if not cleaned:
        raise ValueError(f"{field_name} entries must not be empty or whitespace.")
    match = _PROMPT_EVIDENCE_ID_RE.match(cleaned)
    if match:
        return match.group(1).upper()
    return cleaned


def _dedupe_normalized(
    raw_ids: Sequence[str],
    *,
    field_name: str,
) -> tuple[list[str], list[str]]:
    unique: list[str] = []
    duplicates: list[str] = []
    seen: set[str] = set()
    for raw_id in raw_ids:
        cid = normalize_citation_identifier(raw_id, field_name=field_name)
        if cid in seen:
            duplicates.append(cid)
            continue
        seen.add(cid)
        unique.append(cid)
    return unique, duplicates


def evaluate_citations(
    example_id: str,
    expected_citation_ids: Sequence[str],
    predicted_citation_ids: Sequence[str],
    valid_evidence_ids: Collection[str],
) -> CitationEvaluationResult:
    """Evaluate predicted evidence IDs deterministically against expected and valid ID sets."""
    if not isinstance(example_id, str) or not example_id.strip():
        raise ValueError("example_id must be a non-empty string.")
    cleaned_example_id = example_id.strip()

    expected_unique, _ = _dedupe_normalized(
        expected_citation_ids, field_name="expected_citation_ids"
    )
    predicted_unique, duplicate_predicted = _dedupe_normalized(
        predicted_citation_ids, field_name="predicted_citation_ids"
    )
    valid_set = {
        normalize_citation_identifier(raw_id, field_name="valid_evidence_ids")
        for raw_id in valid_evidence_ids
    }

    expected_set = set(expected_unique)
    valid_citations = [cid for cid in predicted_unique if cid in valid_set]
    invalid_citations = [cid for cid in predicted_unique if cid not in valid_set]

    # Security invariant: predicted IDs outside the valid evidence universe never count as correct.
    correct_citations = [cid for cid in valid_citations if cid in expected_set]
    correct_set = set(correct_citations)
    missing_citations = [cid for cid in expected_unique if cid not in correct_set]

    if not predicted_unique and not expected_unique:
        precision = 1.0
        recall = 1.0
        validity = 1.0
    elif not predicted_unique:
        precision = 0.0
        recall = 0.0
        validity = 0.0
    elif not expected_unique:
        precision = 0.0
        recall = 0.0
        validity = len(valid_citations) / len(predicted_unique)
    else:
        precision = len(correct_citations) / len(predicted_unique)
        recall = len(correct_citations) / len(expected_unique)
        validity = len(valid_citations) / len(predicted_unique)

    return CitationEvaluationResult(
        example_id=cleaned_example_id,
        expected_citation_ids=expected_unique,
        predicted_citation_ids=predicted_unique,
        valid_citation_ids=valid_citations,
        invalid_citation_ids=invalid_citations,
        missing_citation_ids=missing_citations,
        duplicate_citation_ids=duplicate_predicted,
        citation_precision=precision,
        citation_recall=recall,
        citation_validity=validity,
    )


def aggregate_citation_metrics(
    results: Sequence[CitationEvaluationResult],
) -> dict[str, MetricResult]:
    """Compute macro-averaged citation precision, recall, and validity MetricResults."""
    count = len(results)
    if count == 0:
        empty_meta = {
            "total_invalid_citations": 0,
            "total_missing_citations": 0,
            "total_duplicate_citations": 0,
            "per_example_ids": [],
        }
        return {
            "citation_precision": MetricResult(
                metric_name="citation_precision",
                value=0.0,
                evaluated_count=0,
                skipped_count=0,
                metadata=dict(empty_meta),
            ),
            "citation_recall": MetricResult(
                metric_name="citation_recall",
                value=0.0,
                evaluated_count=0,
                skipped_count=0,
                metadata=dict(empty_meta),
            ),
            "citation_validity": MetricResult(
                metric_name="citation_validity",
                value=0.0,
                evaluated_count=0,
                skipped_count=0,
                metadata=dict(empty_meta),
            ),
        }

    shared_meta = {
        "total_invalid_citations": sum(len(r.invalid_citation_ids) for r in results),
        "total_missing_citations": sum(len(r.missing_citation_ids) for r in results),
        "total_duplicate_citations": sum(len(r.duplicate_citation_ids) for r in results),
        "per_example_ids": [r.example_id for r in results],
    }

    return {
        "citation_precision": MetricResult(
            metric_name="citation_precision",
            value=sum(r.citation_precision for r in results) / count,
            evaluated_count=count,
            skipped_count=0,
            metadata=dict(shared_meta),
        ),
        "citation_recall": MetricResult(
            metric_name="citation_recall",
            value=sum(r.citation_recall for r in results) / count,
            evaluated_count=count,
            skipped_count=0,
            metadata=dict(shared_meta),
        ),
        "citation_validity": MetricResult(
            metric_name="citation_validity",
            value=sum(r.citation_validity for r in results) / count,
            evaluated_count=count,
            skipped_count=0,
            metadata=dict(shared_meta),
        ),
    }


__all__ = [
    "aggregate_citation_metrics",
    "evaluate_citations",
    "normalize_citation_identifier",
]
