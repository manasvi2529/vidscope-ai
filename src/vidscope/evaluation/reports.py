"""Reproducible evaluation report schemas, Markdown/JSON exporters, and run comparisons."""

from __future__ import annotations

import hashlib
import json
from collections import defaultdict
from collections.abc import Mapping
from enum import Enum
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from vidscope.evaluation.answer_evaluator import AnswerEvaluationReport
from vidscope.evaluation.contradiction_evaluator import ContradictionEvaluationReport
from vidscope.evaluation.kg_evaluator import KGEvaluationReport
from vidscope.evaluation.models import EvaluationDataset, EvaluationError, RetrievalMethod
from vidscope.evaluation.retrieval_evaluator import RetrievalEvaluationReport
from vidscope.evaluation.telemetry import TelemetrySnapshot, disabled_telemetry_snapshot

EVALUATOR_VERSION = "0.5.0"
REPORT_SCHEMA_VERSION = "1.0.0"

# Metrics where lower numeric value indicates better quality.
_LOWER_IS_BETTER_PREFIXES = (
    "answer.forbidden_claim_rate",
    "answer.unsupported_claim_example_rate",
    "contradiction.false_contradiction_rate",
)


class InputProvenanceType(str, Enum):
    """Explicit classification of evaluated input origin to prevent conflating fixtures with live outputs."""

    ACTUAL_APPLICATION_OUTPUT = "actual_application_output"
    CAPTURED_REAL_MODEL_OUTPUT = "captured_real_model_output"
    SYNTHETIC_TEST_FIXTURE = "synthetic_test_fixture"
    MOCKED_MODEL_OUTPUT = "mocked_model_output"
    UNAVAILABLE = "unavailable"


class WorkspaceScopeProvenance(BaseModel):
    """Workspace and video isolation verification summary for an evaluation run."""

    model_config = ConfigDict(extra="forbid")

    scope_validated: bool = False
    requested_workspace_id: str | None = None
    verified_workspace_id: str | None = None
    verified_example_count: int = 0
    unverified_example_count: int = 0


class EvaluationRunMetadata(BaseModel):
    """Run-level reproducibility metadata; nondeterministic fields live cleanly here."""

    model_config = ConfigDict(extra="forbid")

    run_id: str
    schema_version: str = REPORT_SCHEMA_VERSION
    evaluator_version: str = EVALUATOR_VERSION
    code_revision: str | None = None
    run_timestamp: str
    evaluation_mode: Literal["offline", "live"] = "offline"
    dataset_id: str
    dataset_version: str
    dataset_checksum_sha256: str
    input_provenance: InputProvenanceType
    retrieval_method: RetrievalMethod | None = None
    k_values: list[int] = Field(default_factory=list)
    model_provider: str | None = None
    model_version: str | None = None
    workspace_scope_provenance: WorkspaceScopeProvenance = Field(
        default_factory=WorkspaceScopeProvenance
    )


class UnifiedEvaluationPayload(BaseModel):
    """Deterministic benchmark metrics and breakdowns independent of timestamps or run_id."""

    model_config = ConfigDict(extra="forbid")

    dataset_id: str
    dataset_version: str
    dataset_checksum_sha256: str
    evaluator_version: str = EVALUATOR_VERSION
    evaluation_mode: Literal["offline", "live"] = "offline"
    input_provenance: InputProvenanceType
    selected_example_ids: list[str]
    components_executed: list[str]
    total_dataset_examples: int
    evaluated_examples_count: int
    skipped_examples_count: int
    skip_reasons: dict[str, int] = Field(default_factory=dict)
    retrieval_report: RetrievalEvaluationReport | None = None
    answer_report: AnswerEvaluationReport | None = None
    contradiction_report: ContradictionEvaluationReport | None = None
    kg_report: KGEvaluationReport | None = None
    category_breakdown: dict[str, dict[str, float]] = Field(default_factory=dict)
    difficulty_breakdown: dict[str, dict[str, float]] = Field(default_factory=dict)
    warnings: list[str] = Field(default_factory=list)
    errors: list[str] = Field(default_factory=list)
    limitations: list[str] = Field(default_factory=list)


class UnifiedEvaluationReport(BaseModel):
    """Complete serialized report separating metadata/telemetry from deterministic results."""

    model_config = ConfigDict(extra="forbid")

    metadata: EvaluationRunMetadata
    results: UnifiedEvaluationPayload
    telemetry: TelemetrySnapshot = Field(default_factory=disabled_telemetry_snapshot)

    def deterministic_digest(self) -> str:
        """Compute canonical SHA-256 digest over ``results`` (ignoring timestamps/run_id)."""
        canonical = json.dumps(
            self.results.model_dump(mode="json"),
            sort_keys=True,
            separators=(",", ":"),
        )
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


class MetricDeltaRecord(BaseModel):
    """Single comparable metric delta and direction-aware regression signal."""

    model_config = ConfigDict(extra="forbid")

    metric_key: str
    baseline_value: float
    candidate_value: float
    delta: float
    higher_is_better: bool
    status: Literal["improved", "regressed", "unchanged"]


class EvaluationComparisonReport(BaseModel):
    """Structured run-to-run metric delta and regression report."""

    model_config = ConfigDict(extra="forbid")

    baseline_run_id: str
    candidate_run_id: str
    dataset_id: str
    dataset_version: str
    dataset_checksum_sha256: str
    baseline_digest: str
    candidate_digest: str
    identical_deterministic_results: bool
    regression_count: int
    improvement_count: int
    unchanged_count: int
    deltas: list[MetricDeltaRecord]
    notes: list[str] = Field(default_factory=list)


def compute_file_sha256(path: Path) -> str:
    """Compute SHA-256 hex digest over exact raw file bytes."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def compute_dataset_checksum(
    dataset: EvaluationDataset,
    *,
    source_path: Path | None = None,
) -> str:
    """Return raw file SHA-256 if file is provided, else canonical serialized JSON SHA-256."""
    if source_path is not None and source_path.is_file():
        return compute_file_sha256(source_path)
    canonical = json.dumps(
        dataset.model_dump(mode="json"),
        sort_keys=True,
        separators=(",", ":"),
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def build_category_and_difficulty_breakdowns(
    *,
    retrieval_report: RetrievalEvaluationReport | None = None,
    answer_report: AnswerEvaluationReport | None = None,
    contradiction_report: ContradictionEvaluationReport | None = None,
    kg_report: KGEvaluationReport | None = None,
) -> tuple[dict[str, dict[str, float]], dict[str, dict[str, float]]]:
    """Aggregate per-example metrics cleanly across EvaluationCategory and DifficultyLevel."""
    cat_buckets: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    diff_buckets: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))

    def _add(cat: str, diff: str, metric: str, val: float) -> None:
        cat_buckets[cat][metric].append(val)
        diff_buckets[diff][metric].append(val)

    if retrieval_report is not None:
        first_k = retrieval_report.k_values[0] if retrieval_report.k_values else None
        for r in retrieval_report.example_results:
            _add(r.category.value, r.difficulty.value, "retrieval.mrr", r.mrr)
            if first_k is not None:
                _add(
                    r.category.value,
                    r.difficulty.value,
                    f"retrieval.recall@{first_k}",
                    r.recall_at_k[first_k],
                )
                _add(
                    r.category.value,
                    r.difficulty.value,
                    f"retrieval.ndcg@{first_k}",
                    r.ndcg_at_k[first_k],
                )

    if answer_report is not None:
        for r in answer_report.example_results:
            _add(
                r.category.value,
                r.difficulty.value,
                "answer.lexical_fact_coverage",
                r.lexical_fact_coverage,
            )
            _add(
                r.category.value,
                r.difficulty.value,
                "answer.abstention_accuracy",
                1.0 if r.abstention_correct else 0.0,
            )
            _add(
                r.category.value,
                r.difficulty.value,
                "answer.grounded_pass_rate",
                1.0 if r.grounded_answer_passed else 0.0,
            )

    if contradiction_report is not None:
        for r in contradiction_report.example_results:
            _add(
                r.category.value,
                r.difficulty.value,
                "contradiction.label_accuracy",
                1.0 if r.exact_label_match else 0.0,
            )
            _add(
                r.category.value,
                r.difficulty.value,
                "contradiction.false_contradiction_rate",
                1.0 if r.false_contradiction_error else 0.0,
            )

    if kg_report is not None:
        for r in kg_report.example_results:
            _add(r.category.value, r.difficulty.value, "kg.entity_f1", r.entity_f1)
            if r.relationship_f1 is not None:
                _add(r.category.value, r.difficulty.value, "kg.relationship_f1", r.relationship_f1)
            _add(
                r.category.value,
                r.difficulty.value,
                "kg.provenance_accuracy",
                r.provenance_accuracy,
            )

    cat_summary = {
        cat: {m: round(sum(vals) / len(vals), 6) for m, vals in sorted(metrics.items()) if vals}
        for cat, metrics in sorted(cat_buckets.items())
    }
    diff_summary = {
        diff: {m: round(sum(vals) / len(vals), 6) for m, vals in sorted(metrics.items()) if vals}
        for diff, metrics in sorted(diff_buckets.items())
    }
    return cat_summary, diff_summary


def _flatten_report_metrics(report: UnifiedEvaluationReport) -> dict[str, float]:
    flat: dict[str, float] = {}
    if report.results.retrieval_report is not None:
        for k, metric in report.results.retrieval_report.aggregate_metrics.items():
            flat[f"retrieval.{k}"] = float(metric.value)
    if report.results.answer_report is not None:
        for k, metric in report.results.answer_report.aggregate_metrics.items():
            flat[f"answer.{k}"] = float(metric.value)
    if report.results.contradiction_report is not None:
        for k, metric in report.results.contradiction_report.aggregate_metrics.items():
            flat[f"contradiction.{k}"] = float(metric.value)
    if report.results.kg_report is not None:
        for k, metric in report.results.kg_report.aggregate_metrics.items():
            flat[f"kg.{k}"] = float(metric.value)
    return flat


def compare_evaluation_reports(
    baseline: UnifiedEvaluationReport,
    candidate: UnifiedEvaluationReport,
    *,
    regression_threshold: float = 1e-6,
    allow_subset_change: bool = False,
) -> EvaluationComparisonReport:
    """Compare two compatible unified evaluation reports deterministically."""
    if baseline.results.dataset_id != candidate.results.dataset_id:
        raise EvaluationError(
            f"Incompatible comparison: dataset_id mismatch "
            f"('{baseline.results.dataset_id}' vs '{candidate.results.dataset_id}')."
        )
    if baseline.results.dataset_version != candidate.results.dataset_version:
        raise EvaluationError(
            f"Incompatible comparison: dataset_version mismatch "
            f"('{baseline.results.dataset_version}' vs '{candidate.results.dataset_version}')."
        )
    if baseline.results.dataset_checksum_sha256 != candidate.results.dataset_checksum_sha256:
        raise EvaluationError(
            "Incompatible comparison: dataset checksum mismatch between baseline and candidate runs."
        )

    base_major = baseline.metadata.evaluator_version.split(".")[0]
    cand_major = candidate.metadata.evaluator_version.split(".")[0]
    if base_major != cand_major:
        raise EvaluationError(
            f"Incompatible evaluator major version: '{baseline.metadata.evaluator_version}' "
            f"vs '{candidate.metadata.evaluator_version}'."
        )

    if not allow_subset_change and (
        baseline.results.selected_example_ids != candidate.results.selected_example_ids
    ):
        raise EvaluationError(
            "Incompatible comparison: selected_example_ids differ between runs "
            "(pass allow_subset_change=True to override)."
        )

    if (
        baseline.results.retrieval_report is not None
        and candidate.results.retrieval_report is not None
        and baseline.results.retrieval_report.k_values != candidate.results.retrieval_report.k_values
    ):
        raise EvaluationError(
            f"Incompatible comparison: retrieval k_values differ "
            f"({baseline.results.retrieval_report.k_values} vs {candidate.results.retrieval_report.k_values})."
        )

    base_metrics = _flatten_report_metrics(baseline)
    cand_metrics = _flatten_report_metrics(candidate)
    shared_keys = sorted(set(base_metrics) & set(cand_metrics))
    if not shared_keys:
        raise EvaluationError(
            "Incompatible comparison: baseline and candidate share no comparable metric keys."
        )

    deltas: list[MetricDeltaRecord] = []
    improved = 0
    regressed = 0
    unchanged = 0
    tol = abs(regression_threshold)

    for key in shared_keys:
        b_val = base_metrics[key]
        c_val = cand_metrics[key]
        delta = c_val - b_val
        lower_is_better = key.startswith(_LOWER_IS_BETTER_PREFIXES)
        higher_is_better = not lower_is_better

        if abs(delta) <= tol:
            status: Literal["improved", "regressed", "unchanged"] = "unchanged"
            unchanged += 1
        elif (higher_is_better and delta > tol) or (lower_is_better and delta < -tol):
            status = "improved"
            improved += 1
        else:
            status = "regressed"
            regressed += 1

        deltas.append(
            MetricDeltaRecord(
                metric_key=key,
                baseline_value=b_val,
                candidate_value=c_val,
                delta=round(delta, 8),
                higher_is_better=higher_is_better,
                status=status,
            )
        )

    notes: list[str] = []
    missing_in_cand = sorted(set(base_metrics) - set(cand_metrics))
    missing_in_base = sorted(set(cand_metrics) - set(base_metrics))
    if missing_in_cand:
        notes.append(f"Baseline-only metrics omitted from comparison: {', '.join(missing_in_cand)}.")
    if missing_in_base:
        notes.append(f"Candidate-only metrics omitted from comparison: {', '.join(missing_in_base)}.")

    base_dig = baseline.deterministic_digest()
    cand_dig = candidate.deterministic_digest()

    return EvaluationComparisonReport(
        baseline_run_id=baseline.metadata.run_id,
        candidate_run_id=candidate.metadata.run_id,
        dataset_id=baseline.results.dataset_id,
        dataset_version=baseline.results.dataset_version,
        dataset_checksum_sha256=baseline.results.dataset_checksum_sha256,
        baseline_digest=base_dig,
        candidate_digest=cand_dig,
        identical_deterministic_results=(base_dig == cand_dig),
        regression_count=regressed,
        improvement_count=improved,
        unchanged_count=unchanged,
        deltas=deltas,
        notes=notes,
    )


def render_markdown_report(report: UnifiedEvaluationReport) -> str:
    """Render a clean human-readable Markdown summary from a UnifiedEvaluationReport."""
    meta = report.metadata
    res = report.results
    lines: list[str] = [
        f"# VIDSCOPE AI Evaluation Report — `{meta.dataset_id}` v{meta.dataset_version}",
        "",
        "## Run Metadata & Reproducibility",
        "",
        f"- **Run ID**: `{meta.run_id}`",
        f"- **Timestamp (UTC)**: `{meta.run_timestamp}`",
        f"- **Evaluation Mode**: `{meta.evaluation_mode}`",
        f"- **Input Provenance**: `{meta.input_provenance.value}`",
        f"- **Dataset SHA-256**: `{meta.dataset_checksum_sha256}`",
        f"- **Evaluator Version**: `{meta.evaluator_version}` (Schema `{meta.schema_version}`)",
        f"- **Code Revision**: `{meta.code_revision or 'unavailable'}`",
        f"- **Deterministic Results SHA-256**: `{report.deterministic_digest()}`",
        f"- **Workspace Scope Validated**: `{meta.workspace_scope_provenance.scope_validated}` "
        f"(verified=`{meta.workspace_scope_provenance.verified_example_count}`, "
        f"unverified=`{meta.workspace_scope_provenance.unverified_example_count}`)",
        "",
        "## Execution Summary",
        "",
        f"- **Components Executed**: `{', '.join(res.components_executed) if res.components_executed else 'none'}`",
        f"- **Total Examples**: `{res.total_dataset_examples}`",
        f"- **Evaluated Examples**: `{res.evaluated_examples_count}`",
        f"- **Skipped Examples**: `{res.skipped_examples_count}` (`{json.dumps(res.skip_reasons, sort_keys=True)}`)",
        "",
    ]

    def _add_metric_table(title: str, metrics: Mapping[str, object]) -> None:
        lines.extend([f"### {title}", "", "| Metric | Value | Evaluated | Skipped |", "|---|---:|---:|---:|"])
        for key, metric in metrics.items():
            val = getattr(metric, "value")
            ev_c = getattr(metric, "evaluated_count")
            sk_c = getattr(metric, "skipped_count")
            lines.append(f"| `{key}` | {val:.4f} | {ev_c} | {sk_c} |")
        lines.append("")

    if res.retrieval_report is not None:
        _add_metric_table(
            f"Retrieval Metrics (`{res.retrieval_report.retrieval_method.value if res.retrieval_report.retrieval_method else 'mixed'}`)",
            res.retrieval_report.aggregate_metrics,
        )
    if res.answer_report is not None:
        _add_metric_table("Answer & Citation Metrics", res.answer_report.aggregate_metrics)
    if res.contradiction_report is not None:
        _add_metric_table(
            "Contradiction Classification Metrics", res.contradiction_report.aggregate_metrics
        )
    if res.kg_report is not None:
        _add_metric_table("Knowledge Graph Metrics", res.kg_report.aggregate_metrics)

    if res.category_breakdown:
        lines.extend(["## Per-Category Breakdown", ""])
        for cat, metrics in res.category_breakdown.items():
            formatted = ", ".join(f"`{k}={v:.4f}`" for k, v in metrics.items())
            lines.append(f"- **{cat}**: {formatted}")
        lines.append("")

    if res.difficulty_breakdown:
        lines.extend(["## Per-Difficulty Breakdown", ""])
        for diff, metrics in res.difficulty_breakdown.items():
            formatted = ", ".join(f"`{k}={v:.4f}`" for k, v in metrics.items())
            lines.append(f"- **{diff}**: {formatted}")
        lines.append("")

    lines.extend(["## Telemetry", ""])
    lines.append(f"- **Telemetry Enabled**: `{report.telemetry.enabled}`")
    if report.telemetry.enabled:
        lines.append(
            f"- **Evaluation Latency (ms)**: `{report.telemetry.evaluation_latency_ms}` | "
            f"**Total Duration (ms)**: `{report.telemetry.total_run_duration_ms}`"
        )
        lines.append(
            f"- **Retrieval Latency Available**: `{report.telemetry.retrieval_latency.available}` "
            f"(samples=`{report.telemetry.retrieval_latency.sample_count}`, unavailable=`{report.telemetry.retrieval_latency.unavailable_count}`)"
        )
    else:
        lines.append("- **Timings**: Omitted (`telemetry.enabled=False`).")
    lines.append("")

    if res.warnings or res.errors:
        lines.extend(["## Warnings & Errors", ""])
        for w in res.warnings:
            lines.append(f"- **Warning**: {w}")
        for err in res.errors:
            lines.append(f"- **Error**: {err}")
        lines.append("")

    if res.limitations:
        lines.extend(["## Limitations", ""])
        for lim in res.limitations:
            lines.append(f"- {lim}")
        lines.append("")

    return "\n".join(lines).rstrip() + "\n"


def save_json_report(report: UnifiedEvaluationReport, output_path: Path) -> Path:
    """Persist report JSON deterministically with UTF-8 encoding."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    serialized = json.dumps(report.model_dump(mode="json"), indent=2, sort_keys=True) + "\n"
    output_path.write_text(serialized, encoding="utf-8")
    return output_path


def save_markdown_report(report: UnifiedEvaluationReport, output_path: Path) -> Path:
    """Persist rendered Markdown summary with UTF-8 encoding."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(render_markdown_report(report), encoding="utf-8")
    return output_path


def load_json_report(report_path: Path) -> UnifiedEvaluationReport:
    """Load and validate a serialized UnifiedEvaluationReport JSON file."""
    if not report_path.exists():
        raise EvaluationError(f"Report file not found: {report_path}")
    return UnifiedEvaluationReport.model_validate_json(report_path.read_text(encoding="utf-8"))


__all__ = [
    "EVALUATOR_VERSION",
    "REPORT_SCHEMA_VERSION",
    "EvaluationComparisonReport",
    "EvaluationRunMetadata",
    "InputProvenanceType",
    "MetricDeltaRecord",
    "UnifiedEvaluationPayload",
    "UnifiedEvaluationReport",
    "WorkspaceScopeProvenance",
    "build_category_and_difficulty_breakdowns",
    "compare_evaluation_reports",
    "compute_dataset_checksum",
    "compute_file_sha256",
    "load_json_report",
    "render_markdown_report",
    "save_json_report",
    "save_markdown_report",
]
