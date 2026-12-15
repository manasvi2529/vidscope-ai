"""Deterministic offline evaluator for candidate contradiction classification.

Contradiction detection in VIDSCOPE AI is evaluated conservatively as a
candidate-classification task rather than external fact verification.
Different perspectives, different historical/empirical contexts, compatible
restatements, and insufficient context must never be collapsed into
``Potential contradiction``.
"""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Collection, Mapping, Sequence
from enum import Enum
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

from vidscope.answering.models import (
    AnswerStatus,
    ContradictionLabel,
    ContradictionReport,
)
from vidscope.evaluation.models import (
    AnnotationStatus,
    DifficultyLevel,
    EvaluationCategory,
    EvaluationDataset,
    EvaluationError,
    EvaluationExample,
    MetricResult,
)

_CONTRADICTION_LABEL_PRIORITY: dict[ContradictionLabel, int] = {
    ContradictionLabel.POTENTIAL_CONTRADICTION: 5,
    ContradictionLabel.DIFFERENT_PERSPECTIVES: 4,
    ContradictionLabel.DIFFERENT_CONTEXT: 3,
    ContradictionLabel.NOT_A_CONTRADICTION: 2,
    ContradictionLabel.INSUFFICIENT_CONTEXT: 1,
}


class ContradictionSkipReason(str, Enum):
    """Explicit exclusion reasons for contradiction evaluation datasets."""

    PENDING_ANNOTATION = "pending_annotation"
    MISSING_CONTRADICTION_SPEC = "missing_contradiction_spec"
    MISSING_PREDICTION = "missing_prediction"


class ContradictionPairPrediction(BaseModel):
    """Predicted evidence pair backing a contradiction classification."""

    model_config = ConfigDict(extra="forbid")

    claim_a: str = ""
    claim_b: str = ""
    label: ContradictionLabel
    segment_ids_a: list[int] = Field(default_factory=list)
    segment_ids_b: list[int] = Field(default_factory=list)
    video_ids_a: list[str] = Field(default_factory=list)
    video_ids_b: list[str] = Field(default_factory=list)
    workspace_id: str | None = None

    @field_validator("segment_ids_a", "segment_ids_b", mode="before")
    @classmethod
    def _validate_segments(cls, value: Any, info: Any) -> list[int]:
        if not isinstance(value, list):
            raise ValueError(f"{info.field_name} must be a list of positive integers.")
        out: list[int] = []
        for idx, raw in enumerate(value):
            if isinstance(raw, bool) or not isinstance(raw, int) or raw < 1:
                raise ValueError(f"{info.field_name}[{idx}] must be >= 1, got {raw!r}.")
            out.append(raw)
        return out


class ContradictionPrediction(BaseModel):
    """Normalized prediction payload for candidate contradiction evaluation."""

    model_config = ConfigDict(extra="forbid")

    example_id: str
    predicted_label: ContradictionLabel
    report_status: AnswerStatus = AnswerStatus.ANSWERED
    candidates: list[ContradictionPairPrediction] = Field(default_factory=list)
    segment_ids_a: list[int] = Field(default_factory=list)
    segment_ids_b: list[int] = Field(default_factory=list)
    video_ids_a: list[str] = Field(default_factory=list)
    video_ids_b: list[str] = Field(default_factory=list)
    valid_segment_ids: list[int] | None = None
    workspace_id: str | None = None
    model_name: str | None = None
    latency_ms: float | None = None

    @field_validator("example_id", mode="before")
    @classmethod
    def _validate_example_id(cls, value: Any) -> str:
        if not isinstance(value, str) or not value.strip():
            raise ValueError("example_id must be a non-empty string.")
        return value.strip()

    @field_validator("segment_ids_a", "segment_ids_b", mode="before")
    @classmethod
    def _validate_side_segments(cls, value: Any, info: Any) -> list[int]:
        if not isinstance(value, list):
            raise ValueError(f"{info.field_name} must be a list of positive integers.")
        out: list[int] = []
        for idx, raw in enumerate(value):
            if isinstance(raw, bool) or not isinstance(raw, int) or raw < 1:
                raise ValueError(f"{info.field_name}[{idx}] must be >= 1, got {raw!r}.")
            out.append(raw)
        return out

    @field_validator("valid_segment_ids", mode="before")
    @classmethod
    def _validate_valid_segs(cls, value: Any) -> list[int] | None:
        if value is None:
            return None
        if not isinstance(value, list):
            raise ValueError("valid_segment_ids must be a list of positive integers or None.")
        out: list[int] = []
        for idx, raw in enumerate(value):
            if isinstance(raw, bool) or not isinstance(raw, int) or raw < 1:
                raise ValueError(f"valid_segment_ids[{idx}] must be >= 1, got {raw!r}.")
            out.append(raw)
        return out

    @field_validator("latency_ms", mode="before")
    @classmethod
    def _validate_latency(cls, value: Any) -> float | None:
        if value is None:
            return None
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError(f"latency_ms must be a finite non-negative float, got {value!r}.")
        num = float(value)
        if not math.isfinite(num) or num < 0.0:
            raise ValueError(f"latency_ms must be finite and >= 0, got {value!r}.")
        return num


class ContradictionLabelMetrics(BaseModel):
    """Per-class precision/recall/F1 summary; unsupported classes stay None (never fabricated)."""

    model_config = ConfigDict(extra="forbid")

    label: ContradictionLabel
    support: int
    predicted_count: int
    true_positives: int
    precision: float | None = None
    recall: float | None = None
    f1: float | None = None


class ContradictionSkippedRecord(BaseModel):
    """Audit record for examples excluded from contradiction evaluation."""

    model_config = ConfigDict(extra="forbid")

    example_id: str
    category: EvaluationCategory
    annotation_status: AnnotationStatus
    reason: ContradictionSkipReason
    detail: str


class ContradictionExampleEvaluation(BaseModel):
    """Per-example evaluation breakdown for candidate contradiction classification."""

    model_config = ConfigDict(extra="forbid")

    example_id: str
    category: EvaluationCategory
    difficulty: DifficultyLevel
    expected_label: ContradictionLabel
    predicted_label: ContradictionLabel
    report_status: AnswerStatus
    exact_label_match: bool
    abstention_expected: bool
    predicted_insufficient_context: bool
    abstention_correct: bool
    false_contradiction_error: bool
    non_contradiction_distinction_correct: bool
    evidence_pair_valid: bool
    cross_video_pair_satisfied: bool
    invalid_segment_ids: list[int]
    supporting_segment_hit_count_a: int
    supporting_segment_hit_count_b: int
    supporting_segment_coverage: float
    pair_validation_errors: list[str]
    model_name: str | None = None
    latency_ms: float | None = None


class ContradictionEvaluationReport(BaseModel):
    """Aggregate report for contradiction classification and conservative distinction safety."""

    model_config = ConfigDict(extra="forbid")

    dataset_id: str
    dataset_version: str
    total_examples: int
    evaluated_count: int
    skipped_count: int
    skipped_by_reason: dict[str, int]
    example_results: list[ContradictionExampleEvaluation]
    skipped_examples: list[ContradictionSkippedRecord]
    confusion_matrix: dict[str, dict[str, int]]
    per_label_metrics: dict[str, ContradictionLabelMetrics]
    supported_classes: list[str]
    unsupported_classes: list[str]
    aggregate_metrics: dict[str, MetricResult]
    is_offline_evaluation: bool = True
    notes: list[str] = Field(default_factory=list)


def _normalize_optional_ws(workspace_id: str | None) -> str | None:
    if workspace_id is None:
        return None
    if not isinstance(workspace_id, str) or not workspace_id.strip():
        raise EvaluationError("workspace_id must be a non-empty string when provided.")
    return workspace_id.strip()


def contradiction_prediction_from_report(
    example_id: str,
    report: ContradictionReport,
    *,
    workspace_id: str | None = None,
    model_name: str | None = None,
    latency_ms: float | None = None,
) -> ContradictionPrediction:
    """Adapt a production Day 3 ``ContradictionReport`` cleanly to ``ContradictionPrediction``."""
    if not isinstance(report, ContradictionReport):
        raise EvaluationError(
            f"Malformed ContradictionReport for example '{example_id}': got {type(report).__name__}."
        )
    ws_clean = _normalize_optional_ws(workspace_id)
    valid_seg_ids = sorted({item.segment_id for item in report.evidence_items})

    if report.status == AnswerStatus.INSUFFICIENT_EVIDENCE:
        predicted_label = ContradictionLabel.INSUFFICIENT_CONTEXT
    elif report.status == AnswerStatus.GENERATION_FAILED:
        predicted_label = ContradictionLabel.INSUFFICIENT_CONTEXT
    elif not report.candidates:
        predicted_label = ContradictionLabel.NOT_A_CONTRADICTION
    else:
        predicted_label = max(
            (cand.label for cand in report.candidates),
            key=lambda lbl: _CONTRADICTION_LABEL_PRIORITY.get(lbl, 0),
        )

    pair_preds: list[ContradictionPairPrediction] = []
    segs_a: list[int] = []
    segs_b: list[int] = []
    vids_a: list[str] = []
    vids_b: list[str] = []
    for cand in report.candidates:
        pair_preds.append(
            ContradictionPairPrediction(
                claim_a=cand.claim_a,
                claim_b=cand.claim_b,
                label=cand.label,
                segment_ids_a=[cand.citation_a.segment_id],
                segment_ids_b=[cand.citation_b.segment_id],
                video_ids_a=[cand.video_id_a],
                video_ids_b=[cand.video_id_b],
                workspace_id=ws_clean,
            )
        )
        if cand.label == predicted_label:
            segs_a.append(cand.citation_a.segment_id)
            segs_b.append(cand.citation_b.segment_id)
            vids_a.append(cand.video_id_a)
            vids_b.append(cand.video_id_b)

    return ContradictionPrediction(
        example_id=example_id,
        predicted_label=predicted_label,
        report_status=report.status,
        candidates=pair_preds,
        segment_ids_a=list(dict.fromkeys(segs_a)),
        segment_ids_b=list(dict.fromkeys(segs_b)),
        video_ids_a=list(dict.fromkeys(vids_a)),
        video_ids_b=list(dict.fromkeys(vids_b)),
        valid_segment_ids=valid_seg_ids if report.evidence_items else None,
        workspace_id=ws_clean,
        model_name=model_name,
        latency_ms=latency_ms,
    )


class ContradictionEvaluator:
    """Deterministic evaluator for candidate contradiction labels and evidence pairs."""

    @staticmethod
    def _coerce_prediction(
        example: EvaluationExample,
        raw_prediction: ContradictionPrediction | ContradictionReport,
        *,
        workspace_id: str | None,
    ) -> ContradictionPrediction:
        expected_ws = _normalize_optional_ws(workspace_id)
        if isinstance(raw_prediction, ContradictionReport):
            pred = contradiction_prediction_from_report(
                example.example_id,
                raw_prediction,
                workspace_id=expected_ws,
            )
        elif isinstance(raw_prediction, ContradictionPrediction):
            pred = raw_prediction
        else:
            raise EvaluationError(
                f"Unsupported contradiction prediction type for '{example.example_id}': "
                f"{type(raw_prediction).__name__}."
            )

        if pred.example_id != example.example_id:
            raise EvaluationError(
                f"Mismatched ContradictionPrediction example_id '{pred.example_id}' "
                f"for example '{example.example_id}'."
            )

        pred_ws = _normalize_optional_ws(pred.workspace_id)
        if expected_ws is not None and pred_ws is not None and pred_ws != expected_ws:
            raise EvaluationError(
                f"Workspace isolation violation in ContradictionPrediction '{example.example_id}': "
                f"got '{pred_ws}', expected '{expected_ws}'."
            )

        effective_ws = expected_ws or pred_ws
        allowed_videos = set(example.selected_video_ids)
        all_video_refs: list[str] = list(pred.video_ids_a) + list(pred.video_ids_b)
        for cand in pred.candidates:
            cand_ws = _normalize_optional_ws(cand.workspace_id)
            if effective_ws is not None and cand_ws is not None and cand_ws != effective_ws:
                raise EvaluationError(
                    f"Workspace isolation violation in ContradictionPairPrediction for '{example.example_id}': "
                    f"got '{cand_ws}', expected '{effective_ws}'."
                )
            all_video_refs.extend(cand.video_ids_a)
            all_video_refs.extend(cand.video_ids_b)

        if allowed_videos:
            foreign = sorted({v.strip() for v in all_video_refs if v and v.strip()} - allowed_videos)
            if foreign:
                raise EvaluationError(
                    f"Video filter violation in ContradictionPrediction '{example.example_id}': "
                    f"video IDs {foreign} outside selected_video_ids={sorted(allowed_videos)}."
                )

        return pred

    @staticmethod
    def _collect_pair_sides(
        pred: ContradictionPrediction,
    ) -> tuple[list[int], list[int], list[str], list[str]]:
        if pred.candidates:
            matching = [c for c in pred.candidates if c.label == pred.predicted_label]
            active = matching if matching else pred.candidates
            segs_a: list[int] = []
            segs_b: list[int] = []
            vids_a: list[str] = []
            vids_b: list[str] = []
            for cand in active:
                segs_a.extend(cand.segment_ids_a)
                segs_b.extend(cand.segment_ids_b)
                vids_a.extend(cand.video_ids_a)
                vids_b.extend(cand.video_ids_b)
            return (
                list(dict.fromkeys(segs_a)),
                list(dict.fromkeys(segs_b)),
                list(dict.fromkeys(vids_a)),
                list(dict.fromkeys(vids_b)),
            )
        return (
            list(dict.fromkeys(pred.segment_ids_a)),
            list(dict.fromkeys(pred.segment_ids_b)),
            list(dict.fromkeys(pred.video_ids_a)),
            list(dict.fromkeys(pred.video_ids_b)),
        )

    def evaluate_example(
        self,
        example: EvaluationExample,
        prediction: ContradictionPrediction | ContradictionReport,
        *,
        workspace_id: str | None = None,
        valid_segment_universe: Collection[int] | None = None,
        allow_pending: bool = False,
    ) -> ContradictionExampleEvaluation:
        """Score a single contradiction classification against typed ``ContradictionAnnotationSpec``."""
        if not allow_pending and example.annotation_status == AnnotationStatus.NEEDS_ANNOTATION:
            raise EvaluationError(
                f"Example '{example.example_id}' has annotation_status='needs_annotation' "
                "and cannot be scored as verified ground truth."
            )
        spec = example.contradiction_spec
        if spec is None:
            raise EvaluationError(
                f"Example '{example.example_id}' does not define contradiction_spec."
            )

        pred = self._coerce_prediction(example, prediction, workspace_id=workspace_id)
        failed = pred.report_status == AnswerStatus.GENERATION_FAILED

        expected_label = spec.expected_label
        predicted_label = pred.predicted_label
        exact_match = (not failed) and (predicted_label == expected_label)

        abstention_expected = (expected_label == ContradictionLabel.INSUFFICIENT_CONTEXT) or example.expected_abstention
        predicted_insufficient = (not failed) and (predicted_label == ContradictionLabel.INSUFFICIENT_CONTEXT)
        abstention_correct = (not failed) and (predicted_insufficient == abstention_expected)

        false_contradiction = (
            not failed
            and expected_label != ContradictionLabel.POTENTIAL_CONTRADICTION
            and predicted_label == ContradictionLabel.POTENTIAL_CONTRADICTION
        )
        non_contradiction_distinction_correct = (
            exact_match
            if expected_label in (ContradictionLabel.DIFFERENT_CONTEXT, ContradictionLabel.DIFFERENT_PERSPECTIVES, ContradictionLabel.NOT_A_CONTRADICTION)
            else not false_contradiction and not failed
        )

        # Evidence pair & segment validity
        pred_segs_a, pred_segs_b, pred_vids_a, pred_vids_b = self._collect_pair_sides(pred)
        all_pred_segs = list(dict.fromkeys(pred_segs_a + pred_segs_b))

        invalid_segments: list[int] = []
        effective_valid_universe: set[int] | None = None
        if valid_segment_universe is not None:
            effective_valid_universe = set(valid_segment_universe)
        elif pred.valid_segment_ids is not None:
            effective_valid_universe = set(pred.valid_segment_ids)

        if effective_valid_universe is not None:
            invalid_segments = sorted(s for s in all_pred_segs if s not in effective_valid_universe)

        pair_errors: list[str] = []
        if failed:
            pair_errors.append("Contradiction generation failed cleanly without verified claim pairs.")
        elif predicted_label == ContradictionLabel.INSUFFICIENT_CONTEXT:
            if pred_segs_a or pred_segs_b:
                pair_errors.append("Insufficient context classification attached paired claim segments.")
        else:
            if not pred_segs_a or not pred_segs_b:
                pair_errors.append(
                    f"Classification '{predicted_label.value}' omitted paired claim A/B evidence segments."
                )
            elif len(pred_segs_a) == 1 and len(pred_segs_b) == 1 and pred_segs_a[0] == pred_segs_b[0]:
                pair_errors.append("Paired claim A and B collapsed to the exact same single segment.")

        if invalid_segments:
            pair_errors.append(
                f"Predicted segment IDs outside valid evidence universe: {invalid_segments}."
            )

        cross_video_satisfied = True
        if spec.require_cross_video and expected_label != ContradictionLabel.INSUFFICIENT_CONTEXT and not failed:
            distinct_videos = set(pred_vids_a) | set(pred_vids_b)
            same_single_video = (
                len(pred_vids_a) == 1
                and len(pred_vids_b) == 1
                and pred_vids_a[0] == pred_vids_b[0]
            )
            if len(distinct_videos) < 2 or same_single_video:
                cross_video_satisfied = False
                pair_errors.append("Cross-video comparison lacked distinct video IDs on claims A and B.")

        expected_a = set(spec.segment_ids_a)
        expected_b = set(spec.segment_ids_b)
        if expected_label == ContradictionLabel.INSUFFICIENT_CONTEXT:
            hits_a = 0
            hits_b = 0
            seg_coverage = 1.0 if (not pred_segs_a and not pred_segs_b and not invalid_segments) else 0.0
        else:
            hits_a = len(set(pred_segs_a) & expected_a)
            hits_b = len(set(pred_segs_b) & expected_b)
            # Check orientation flexibility if claim A/B ordering was swapped deterministically
            swapped_hits = len(set(pred_segs_a) & expected_b) + len(set(pred_segs_b) & expected_a)
            if swapped_hits > hits_a + hits_b:
                hits_a = len(set(pred_segs_a) & expected_b)
                hits_b = len(set(pred_segs_b) & expected_a)
            denom = len(expected_a) + len(expected_b)
            seg_coverage = (hits_a + hits_b) / denom if denom > 0 else 0.0

        evidence_pair_valid = not pair_errors and cross_video_satisfied

        return ContradictionExampleEvaluation(
            example_id=example.example_id,
            category=example.category,
            difficulty=example.difficulty,
            expected_label=expected_label,
            predicted_label=predicted_label,
            report_status=pred.report_status,
            exact_label_match=exact_match,
            abstention_expected=abstention_expected,
            predicted_insufficient_context=predicted_insufficient,
            abstention_correct=abstention_correct,
            false_contradiction_error=false_contradiction,
            non_contradiction_distinction_correct=non_contradiction_distinction_correct,
            evidence_pair_valid=evidence_pair_valid,
            cross_video_pair_satisfied=cross_video_satisfied,
            invalid_segment_ids=invalid_segments,
            supporting_segment_hit_count_a=hits_a,
            supporting_segment_hit_count_b=hits_b,
            supporting_segment_coverage=seg_coverage,
            pair_validation_errors=pair_errors,
            model_name=pred.model_name,
            latency_ms=pred.latency_ms,
        )

    def evaluate_dataset(
        self,
        dataset: EvaluationDataset,
        predictions: (
            Sequence[ContradictionPrediction]
            | Mapping[str, ContradictionPrediction | ContradictionReport]
        ),
        *,
        workspace_id: str | None = None,
        valid_segment_universe: Collection[int] | None = None,
        missing_prediction_policy: Literal["raise", "skip"] = "raise",
    ) -> ContradictionEvaluationReport:
        """Evaluate all verified contradiction examples with honest zero-support class handling."""
        expected_ws = _normalize_optional_ws(workspace_id)
        if missing_prediction_policy not in ("raise", "skip"):
            raise EvaluationError(
                f"Invalid missing_prediction_policy '{missing_prediction_policy}'; expected 'raise' or 'skip'."
            )

        by_id = {ex.example_id: ex for ex in dataset.examples}
        raw_by_id: dict[str, ContradictionPrediction | ContradictionReport] = {}

        if isinstance(predictions, Mapping):
            for raw_key, val in predictions.items():
                if not isinstance(raw_key, str) or not raw_key.strip():
                    raise EvaluationError("Predictions mapping contains a blank example_id key.")
                cleaned = raw_key.strip()
                if cleaned in raw_by_id:
                    raise EvaluationError(f"Duplicate example_id key '{cleaned}'.")
                if cleaned not in by_id:
                    raise EvaluationError(f"Prediction references unknown example_id '{cleaned}'.")
                raw_by_id[cleaned] = val
        elif isinstance(predictions, Sequence) and not isinstance(predictions, (str, bytes)):
            for pred in predictions:
                if not isinstance(pred, ContradictionPrediction):
                    raise EvaluationError(
                        f"Sequence entries must be ContradictionPrediction, got {type(pred).__name__}."
                    )
                if pred.example_id in raw_by_id:
                    raise EvaluationError(f"Duplicate ContradictionPrediction '{pred.example_id}'.")
                if pred.example_id not in by_id:
                    raise EvaluationError(f"Prediction references unknown example_id '{pred.example_id}'.")
                raw_by_id[pred.example_id] = pred
        else:
            raise EvaluationError(
                f"predictions must be Sequence[ContradictionPrediction] or Mapping, got {type(predictions).__name__}."
            )

        evaluated: list[ContradictionExampleEvaluation] = []
        skipped: list[ContradictionSkippedRecord] = []
        missing_ids: list[str] = []

        for ex in dataset.examples:
            raw_pred = raw_by_id.get(ex.example_id)
            if ex.annotation_status == AnnotationStatus.NEEDS_ANNOTATION:
                if raw_pred is not None:
                    self._coerce_prediction(ex, raw_pred, workspace_id=expected_ws)
                skipped.append(
                    ContradictionSkippedRecord(
                        example_id=ex.example_id,
                        category=ex.category,
                        annotation_status=ex.annotation_status,
                        reason=ContradictionSkipReason.PENDING_ANNOTATION,
                        detail="Excluded because annotation_status='needs_annotation'.",
                    )
                )
                continue

            if ex.contradiction_spec is None:
                skipped.append(
                    ContradictionSkippedRecord(
                        example_id=ex.example_id,
                        category=ex.category,
                        annotation_status=ex.annotation_status,
                        reason=ContradictionSkipReason.MISSING_CONTRADICTION_SPEC,
                        detail="Excluded because example defines no typed contradiction_spec.",
                    )
                )
                continue

            if raw_pred is None:
                if missing_prediction_policy == "raise":
                    missing_ids.append(ex.example_id)
                    continue
                skipped.append(
                    ContradictionSkippedRecord(
                        example_id=ex.example_id,
                        category=ex.category,
                        annotation_status=ex.annotation_status,
                        reason=ContradictionSkipReason.MISSING_PREDICTION,
                        detail="Skipped because no ContradictionPrediction was supplied.",
                    )
                )
                continue

            evaluated.append(
                self.evaluate_example(
                    ex,
                    raw_pred,
                    workspace_id=expected_ws,
                    valid_segment_universe=valid_segment_universe,
                )
            )

        if missing_ids:
            raise EvaluationError(
                f"Missing contradiction prediction(s) in '{dataset.dataset_id}': {', '.join(missing_ids)}."
            )

        # Confusion matrix & per-label metrics across ALL ContradictionLabel values
        confusion: dict[str, dict[str, int]] = {
            exp_lbl.value: {pred_lbl.value: 0 for pred_lbl in ContradictionLabel}
            for exp_lbl in ContradictionLabel
        }
        scorable_examples = [
            r for r in evaluated if r.report_status != AnswerStatus.GENERATION_FAILED
        ]
        for item in scorable_examples:
            confusion[item.expected_label.value][item.predicted_label.value] += 1

        per_label: dict[str, ContradictionLabelMetrics] = {}
        supported_classes: list[str] = []
        unsupported_classes: list[str] = []
        supported_f1s: list[float] = []

        for lbl in ContradictionLabel:
            support = sum(1 for r in scorable_examples if r.expected_label == lbl)
            predicted_count = sum(1 for r in scorable_examples if r.predicted_label == lbl)
            tp = sum(
                1
                for r in scorable_examples
                if r.expected_label == lbl and r.predicted_label == lbl
            )
            prec = (tp / predicted_count) if predicted_count > 0 else None
            rec = (tp / support) if support > 0 else None
            if prec is not None and rec is not None and (prec + rec) > 0.0:
                f1: float | None = 2.0 * prec * rec / (prec + rec)
            elif support > 0:
                f1 = 0.0
            else:
                f1 = None

            per_label[lbl.value] = ContradictionLabelMetrics(
                label=lbl,
                support=support,
                predicted_count=predicted_count,
                true_positives=tp,
                precision=prec,
                recall=rec,
                f1=f1,
            )
            if support > 0:
                supported_classes.append(lbl.value)
                assert f1 is not None
                supported_f1s.append(f1)
            else:
                unsupported_classes.append(lbl.value)

        total_count = len(evaluated)
        macro_f1 = (sum(supported_f1s) / len(supported_f1s)) if supported_f1s else 0.0

        perspective_examples = [
            r for r in evaluated if r.expected_label == ContradictionLabel.DIFFERENT_PERSPECTIVES
        ]
        context_examples = [
            r for r in evaluated if r.expected_label == ContradictionLabel.DIFFERENT_CONTEXT
        ]

        aggregate_metrics: dict[str, MetricResult] = {
            "label_accuracy": MetricResult(
                metric_name="label_accuracy",
                value=sum(1 for r in evaluated if r.exact_label_match) / total_count if total_count else 0.0,
                evaluated_count=total_count,
                skipped_count=len(skipped),
            ),
            "macro_f1_supported_classes": MetricResult(
                metric_name="macro_f1_supported_classes",
                value=macro_f1,
                evaluated_count=len(scorable_examples),
                skipped_count=len(skipped),
                metadata={
                    "supported_classes": supported_classes,
                    "unsupported_classes": unsupported_classes,
                },
            ),
            "abstention_accuracy": MetricResult(
                metric_name="abstention_accuracy",
                value=sum(1 for r in evaluated if r.abstention_correct) / total_count if total_count else 0.0,
                evaluated_count=total_count,
                skipped_count=len(skipped),
            ),
            "false_contradiction_rate": MetricResult(
                metric_name="false_contradiction_rate",
                value=sum(1 for r in evaluated if r.false_contradiction_error) / total_count if total_count else 0.0,
                evaluated_count=total_count,
                skipped_count=len(skipped),
            ),
            "evidence_pair_validity_rate": MetricResult(
                metric_name="evidence_pair_validity_rate",
                value=sum(1 for r in evaluated if r.evidence_pair_valid) / total_count if total_count else 0.0,
                evaluated_count=total_count,
                skipped_count=len(skipped),
            ),
            "different_perspectives_accuracy": MetricResult(
                metric_name="different_perspectives_accuracy",
                value=(
                    sum(1 for r in perspective_examples if r.exact_label_match) / len(perspective_examples)
                    if perspective_examples
                    else 0.0
                ),
                evaluated_count=len(perspective_examples),
                skipped_count=0,
            ),
            "different_context_accuracy": MetricResult(
                metric_name="different_context_accuracy",
                value=(
                    sum(1 for r in context_examples if r.exact_label_match) / len(context_examples)
                    if context_examples
                    else 0.0
                ),
                evaluated_count=len(context_examples),
                skipped_count=0,
            ),
        }

        notes = [
            (
                "Candidate contradiction classification evaluates conservative agreement with transcript "
                "claims rather than external world fact verification."
            )
        ]
        if unsupported_classes:
            notes.append(
                "Benchmark coverage limitation: zero verified gold support for class(es): "
                + ", ".join(unsupported_classes)
                + "; precision/recall/F1 for zero-support classes are left null rather than fabricated."
            )

        reason_counts = Counter(s.reason.value for s in skipped)
        return ContradictionEvaluationReport(
            dataset_id=dataset.dataset_id,
            dataset_version=dataset.version,
            total_examples=len(dataset.examples),
            evaluated_count=total_count,
            skipped_count=len(skipped),
            skipped_by_reason=dict(sorted(reason_counts.items())),
            example_results=evaluated,
            skipped_examples=skipped,
            confusion_matrix=confusion,
            per_label_metrics=per_label,
            supported_classes=supported_classes,
            unsupported_classes=unsupported_classes,
            aggregate_metrics=aggregate_metrics,
            is_offline_evaluation=True,
            notes=notes,
        )


__all__ = [
    "ContradictionEvaluationReport",
    "ContradictionEvaluator",
    "ContradictionExampleEvaluation",
    "ContradictionLabelMetrics",
    "ContradictionPairPrediction",
    "ContradictionPrediction",
    "ContradictionSkipReason",
    "ContradictionSkippedRecord",
    "contradiction_prediction_from_report",
]
