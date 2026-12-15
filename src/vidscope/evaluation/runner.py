"""Unified offline-first evaluation runner and CLI for VIDSCOPE AI."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
import uuid
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from datetime import datetime, timezone
from enum import Enum
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from vidscope.answering.evidence_retriever import ScopedEvidenceBundle
from vidscope.answering.models import AnswerResponse, ContradictionReport
from vidscope.evaluation.answer_evaluator import (
    AnswerEvaluationReport,
    AnswerEvaluator,
    AnswerPrediction,
    OptionalLLMAnswerJudge,
)
from vidscope.evaluation.contradiction_evaluator import (
    ContradictionEvaluationReport,
    ContradictionEvaluator,
    ContradictionPrediction,
)
from vidscope.evaluation.dataset_loader import load_dataset
from vidscope.evaluation.kg_evaluator import (
    KGEvaluationReport,
    KGEvaluator,
    KGPrediction,
)
from vidscope.evaluation.models import (
    EvaluationCategory,
    EvaluationDataset,
    EvaluationError,
    RetrievalMethod,
    RetrievalResult,
)
from vidscope.evaluation.reports import (
    EVALUATOR_VERSION,
    EvaluationComparisonReport,
    EvaluationRunMetadata,
    InputProvenanceType,
    UnifiedEvaluationPayload,
    UnifiedEvaluationReport,
    WorkspaceScopeProvenance,
    build_category_and_difficulty_breakdowns,
    compare_evaluation_reports,
    compute_dataset_checksum,
    load_json_report,
    render_markdown_report,
    save_json_report,
    save_markdown_report,
)
from vidscope.evaluation.retrieval_evaluator import (
    RetrievalEvaluationReport,
    RetrievalEvaluator,
    _normalize_k_values,
    _normalize_retrieval_method,
)
from vidscope.evaluation.telemetry import (
    EvaluationTelemetryConfig,
    build_telemetry_snapshot,
    sanitize_telemetry_text,
)
from vidscope.knowledge.models import ExtractionBatchResult
from vidscope.retrieval.models import SearchMode, SearchResult


class EvaluationComponent(str, Enum):
    """Supported evaluation engine modules inside UnifiedEvaluationRunner."""

    RETRIEVAL = "retrieval"
    ANSWER = "answer"
    CONTRADICTION = "contradiction"
    KNOWLEDGE_GRAPH = "knowledge_graph"


class EvaluationPredictionBundle(BaseModel):
    """Serializable prediction bundle consumed by UnifiedEvaluationRunner & CLI."""

    model_config = ConfigDict(extra="forbid")

    input_provenance: InputProvenanceType = InputProvenanceType.SYNTHETIC_TEST_FIXTURE
    model_provider: str | None = None
    model_version: str | None = None
    retrieval_method: RetrievalMethod | None = None
    workspace_id: str | None = None
    retrieval_results: list[RetrievalResult] = Field(default_factory=list)
    answer_predictions: list[AnswerPrediction] = Field(default_factory=list)
    contradiction_predictions: list[ContradictionPrediction] = Field(default_factory=list)
    kg_predictions: list[KGPrediction] = Field(default_factory=list)


def load_prediction_bundle(path: str | Path) -> EvaluationPredictionBundle:
    """Load and strictly validate a JSON prediction bundle from disk."""
    target = Path(path)
    if not target.exists():
        raise EvaluationError(f"Predictions bundle file not found: {target}")
    if not target.is_file():
        raise EvaluationError(f"Predictions bundle path is not a file: {target}")
    try:
        raw_text = target.read_text(encoding="utf-8")
        return EvaluationPredictionBundle.model_validate_json(raw_text)
    except Exception as exc:
        raise EvaluationError(
            f"Invalid predictions bundle JSON at '{target}': {sanitize_telemetry_text(str(exc))}"
        ) from exc


def _detect_git_revision(cwd: Path | None = None) -> str | None:
    try:
        proc = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=str(cwd or Path.cwd()),
            capture_output=True,
            text=True,
            timeout=3,
            check=False,
        )
        if proc.returncode == 0:
            rev = proc.stdout.strip()
            return rev or None
    except Exception:
        return None
    return None


class UnifiedEvaluationRunner:
    """Orchestrates deterministic multi-component evaluation over versioned gold datasets."""

    def __init__(
        self,
        *,
        retrieval_evaluator: RetrievalEvaluator | None = None,
        answer_evaluator: AnswerEvaluator | None = None,
        contradiction_evaluator: ContradictionEvaluator | None = None,
        kg_evaluator: KGEvaluator | None = None,
    ) -> None:
        self._retrieval = retrieval_evaluator or RetrievalEvaluator()
        self._answer = answer_evaluator or AnswerEvaluator()
        self._contradiction = contradiction_evaluator or ContradictionEvaluator()
        self._kg = kg_evaluator or KGEvaluator()

    @staticmethod
    def _select_subset(
        dataset: EvaluationDataset,
        *,
        example_ids: Sequence[str] | None,
        categories: Sequence[EvaluationCategory | str] | None,
    ) -> EvaluationDataset:
        examples = list(dataset.examples)

        if example_ids is not None:
            requested_order: list[str] = []
            seen: set[str] = set()
            for raw_id in example_ids:
                cleaned = raw_id.strip() if isinstance(raw_id, str) else ""
                if not cleaned:
                    raise EvaluationError("Subset filter contains an empty example_id.")
                if cleaned not in seen:
                    seen.add(cleaned)
                    requested_order.append(cleaned)
            by_id = {ex.example_id: ex for ex in examples}
            unknown = [eid for eid in requested_order if eid not in by_id]
            if unknown:
                raise EvaluationError(
                    f"Subset filter references unknown example_id(s) not in '{dataset.dataset_id}': "
                    f"{', '.join(unknown)}."
                )
            examples = [by_id[eid] for eid in requested_order]

        if categories is not None:
            allowed_cats: set[EvaluationCategory] = set()
            for raw_cat in categories:
                if isinstance(raw_cat, EvaluationCategory):
                    allowed_cats.add(raw_cat)
                elif isinstance(raw_cat, str):
                    try:
                        allowed_cats.add(EvaluationCategory(raw_cat.strip().lower()))
                    except ValueError as exc:
                        raise EvaluationError(f"Unsupported EvaluationCategory '{raw_cat}'.") from exc
                else:
                    raise EvaluationError(f"Invalid category filter type: {type(raw_cat).__name__}.")
            examples = [ex for ex in examples if ex.category in allowed_cats]

        if not examples:
            raise EvaluationError(
                f"Filtered evaluation subset is empty for dataset '{dataset.dataset_id}'."
            )

        return EvaluationDataset(
            dataset_id=dataset.dataset_id,
            version=dataset.version,
            description=dataset.description,
            created_at=dataset.created_at,
            examples=examples,
        )

    @staticmethod
    def _filter_predictions_for_subset(
        raw_preds: Any,
        *,
        full_dataset_ids: set[str],
        subset_ids: set[str],
        dataset_id: str,
    ) -> Any:
        if raw_preds is None or full_dataset_ids == subset_ids:
            return raw_preds
        if isinstance(raw_preds, Mapping):
            filtered_map: dict[str, Any] = {}
            seen_keys: set[str] = set()
            for raw_k, val in raw_preds.items():
                if not isinstance(raw_k, str) or not raw_k.strip():
                    raise EvaluationError("Predictions mapping contains a blank example_id key.")
                cleaned = raw_k.strip()
                if cleaned in seen_keys:
                    raise EvaluationError(f"Duplicate example_id key '{cleaned}'.")
                seen_keys.add(cleaned)
                if cleaned not in full_dataset_ids:
                    raise EvaluationError(
                        f"Prediction references unknown example_id '{cleaned}' not present in '{dataset_id}'."
                    )
                if cleaned in subset_ids:
                    filtered_map[cleaned] = val
            return filtered_map
        if isinstance(raw_preds, Sequence) and not isinstance(raw_preds, (str, bytes)):
            filtered_list: list[Any] = []
            seen_ids: set[str] = set()
            for item in raw_preds:
                ex_id = getattr(item, "example_id", None)
                if not isinstance(ex_id, str) or not ex_id.strip():
                    # Let component evaluator raise its exact typed error on non-prediction elements
                    filtered_list.append(item)
                    continue
                if ex_id in seen_ids:
                    raise EvaluationError(f"Duplicate prediction for example_id '{ex_id}'.")
                seen_ids.add(ex_id)
                if ex_id not in full_dataset_ids:
                    raise EvaluationError(
                        f"Prediction references unknown example_id '{ex_id}' not present in '{dataset_id}'."
                    )
                if ex_id in subset_ids:
                    filtered_list.append(item)
            return filtered_list
        return raw_preds

    @staticmethod
    def _default_components_for_dataset(dataset: EvaluationDataset) -> list[EvaluationComponent]:
        components = [EvaluationComponent.RETRIEVAL, EvaluationComponent.ANSWER]
        if any(ex.contradiction_spec is not None for ex in dataset.examples):
            components.append(EvaluationComponent.CONTRADICTION)
        if any(ex.kg_spec is not None for ex in dataset.examples):
            components.append(EvaluationComponent.KNOWLEDGE_GRAPH)
        return components

    def evaluate(
        self,
        dataset: EvaluationDataset | str | Path,
        *,
        bundle: EvaluationPredictionBundle | None = None,
        retrieval_results: (
            Sequence[RetrievalResult]
            | Mapping[str, RetrievalResult | Sequence[SearchResult] | ScopedEvidenceBundle]
            | None
        ) = None,
        answer_predictions: Sequence[AnswerPrediction] | Mapping[str, AnswerPrediction | AnswerResponse] | None = None,
        contradiction_predictions: (
            Sequence[ContradictionPrediction]
            | Mapping[str, ContradictionPrediction | ContradictionReport]
            | None
        ) = None,
        kg_predictions: (
            Sequence[KGPrediction]
            | Mapping[str, KGPrediction | ExtractionBatchResult]
            | None
        ) = None,
        components: Sequence[EvaluationComponent | str] | None = None,
        example_ids: Sequence[str] | None = None,
        categories: Sequence[EvaluationCategory | str] | None = None,
        k_values: Sequence[int] = (1, 3, 5, 10),
        retrieval_method: RetrievalMethod | SearchMode | str | None = None,
        workspace_id: str | None = None,
        require_verified_scope: bool = False,
        missing_prediction_policy: Literal["raise", "skip"] = "raise",
        allow_mixed_retrieval_methods: bool = False,
        valid_segment_universe: Sequence[int] | None = None,
        llm_judge: OptionalLLMAnswerJudge | None = None,
        evaluation_mode: Literal["offline", "live"] = "offline",
        opt_in_live: bool = False,
        live_provider: Callable[[EvaluationDataset], EvaluationPredictionBundle] | None = None,
        input_provenance: InputProvenanceType | None = None,
        model_provider: str | None = None,
        model_version: str | None = None,
        telemetry_config: EvaluationTelemetryConfig | None = None,
        continue_on_component_error: bool = False,
        run_id: str | None = None,
    ) -> UnifiedEvaluationReport:
        """Execute selected evaluators deterministically and return a UnifiedEvaluationReport."""
        telemetry_cfg = telemetry_config or EvaluationTelemetryConfig()
        wall_start = time.perf_counter()

        source_path: Path | None = None
        if isinstance(dataset, (str, Path)):
            source_path = Path(dataset)
            loaded_dataset = load_dataset(source_path)
        elif isinstance(dataset, EvaluationDataset):
            loaded_dataset = dataset
        else:
            raise EvaluationError(f"dataset must be EvaluationDataset or path, got {type(dataset).__name__}.")

        dataset_checksum = compute_dataset_checksum(loaded_dataset, source_path=source_path)
        eval_dataset = self._select_subset(
            loaded_dataset,
            example_ids=example_ids,
            categories=categories,
        )
        normalized_ks = _normalize_k_values(k_values)

        if evaluation_mode == "live":
            if not opt_in_live:
                raise EvaluationError(
                    "Live evaluation requires explicit opt-in (opt_in_live=True / --opt-in-live). "
                    "Offline evaluation makes zero API calls."
                )
            if live_provider is None:
                raise EvaluationError(
                    "Live evaluation mode was enabled without an explicit live_provider; "
                    "offline runner never invokes Gemini or Neon automatically."
                )
            bundle = live_provider(eval_dataset)

        effective_ws = workspace_id or (bundle.workspace_id if bundle is not None else None)
        raw_method = (
            retrieval_method
            if retrieval_method is not None
            else (bundle.retrieval_method if bundle is not None else None)
        )
        effective_method = (
            _normalize_retrieval_method(raw_method) if raw_method is not None else None
        )

        full_ids = {ex.example_id for ex in loaded_dataset.examples}
        subset_ids = {ex.example_id for ex in eval_dataset.examples}

        ret_in = retrieval_results if retrieval_results is not None else (
            bundle.retrieval_results if bundle is not None and bundle.retrieval_results else None
        )
        ans_in = answer_predictions if answer_predictions is not None else (
            bundle.answer_predictions if bundle is not None and bundle.answer_predictions else None
        )
        contra_in = contradiction_predictions if contradiction_predictions is not None else (
            bundle.contradiction_predictions
            if bundle is not None and bundle.contradiction_predictions
            else None
        )
        kg_in = kg_predictions if kg_predictions is not None else (
            bundle.kg_predictions if bundle is not None and bundle.kg_predictions else None
        )

        ret_in = self._filter_predictions_for_subset(
            ret_in, full_dataset_ids=full_ids, subset_ids=subset_ids, dataset_id=loaded_dataset.dataset_id
        )
        ans_in = self._filter_predictions_for_subset(
            ans_in, full_dataset_ids=full_ids, subset_ids=subset_ids, dataset_id=loaded_dataset.dataset_id
        )
        contra_in = self._filter_predictions_for_subset(
            contra_in, full_dataset_ids=full_ids, subset_ids=subset_ids, dataset_id=loaded_dataset.dataset_id
        )
        kg_in = self._filter_predictions_for_subset(
            kg_in, full_dataset_ids=full_ids, subset_ids=subset_ids, dataset_id=loaded_dataset.dataset_id
        )

        # Resolve target components cleanly
        requested_components: list[EvaluationComponent] = []
        if components is not None:
            for raw_c in components:
                comp = (
                    raw_c
                    if isinstance(raw_c, EvaluationComponent)
                    else EvaluationComponent(str(raw_c).strip().lower())
                )
                if comp not in requested_components:
                    requested_components.append(comp)
        else:
            if ret_in is not None:
                requested_components.append(EvaluationComponent.RETRIEVAL)
            if ans_in is not None:
                requested_components.append(EvaluationComponent.ANSWER)
            if contra_in is not None:
                requested_components.append(EvaluationComponent.CONTRADICTION)
            if kg_in is not None:
                requested_components.append(EvaluationComponent.KNOWLEDGE_GRAPH)
            if not requested_components:
                requested_components = self._default_components_for_dataset(eval_dataset)

        if not requested_components:
            raise EvaluationError("At least one evaluation component must be selected.")

        has_any_input = any(x is not None for x in (ret_in, ans_in, contra_in, kg_in))
        resolved_provenance = (
            input_provenance
            or (bundle.input_provenance if bundle is not None else None)
            or (
                InputProvenanceType.SYNTHETIC_TEST_FIXTURE
                if has_any_input
                else InputProvenanceType.UNAVAILABLE
            )
        )
        resolved_provider = model_provider or (bundle.model_provider if bundle is not None else None)
        resolved_model_ver = model_version or (bundle.model_version if bundle is not None else None)

        retrieval_report: RetrievalEvaluationReport | None = None
        answer_report: AnswerEvaluationReport | None = None
        contradiction_report: ContradictionEvaluationReport | None = None
        kg_report: KGEvaluationReport | None = None

        executed_components: list[str] = []
        warnings: list[str] = []
        errors: list[str] = []
        limitations: list[str] = []
        failure_counts: dict[str, int] = {}
        per_component_ms: dict[str, float] = {}

        eval_timer_start = time.perf_counter()

        for comp in requested_components:
            comp_start = time.perf_counter()
            try:
                if comp == EvaluationComponent.RETRIEVAL:
                    if ret_in is None:
                        if missing_prediction_policy == "raise":
                            raise EvaluationError(
                                "Missing retrieval results for retrieval evaluation component."
                            )
                        ret_payload: Any = []
                    else:
                        ret_payload = ret_in
                    retrieval_report = self._retrieval.evaluate_dataset(
                        eval_dataset,
                        ret_payload,
                        k_values=normalized_ks,
                        retrieval_method=effective_method,
                        workspace_id=effective_ws,
                        missing_result_policy=missing_prediction_policy,
                        allow_mixed_methods=allow_mixed_retrieval_methods,
                        require_verified_scope=require_verified_scope,
                    )
                    executed_components.append(comp.value)

                elif comp == EvaluationComponent.ANSWER:
                    if ans_in is None:
                        if missing_prediction_policy == "raise":
                            raise EvaluationError(
                                "Missing answer predictions for answer/citation evaluation component."
                            )
                        ans_payload: Any = []
                    else:
                        ans_payload = ans_in
                    answer_report = self._answer.evaluate_dataset(
                        eval_dataset,
                        ans_payload,
                        workspace_id=effective_ws,
                        missing_prediction_policy=missing_prediction_policy,
                        llm_judge=llm_judge,
                    )
                    executed_components.append(comp.value)

                elif comp == EvaluationComponent.CONTRADICTION:
                    if contra_in is None:
                        if missing_prediction_policy == "raise":
                            raise EvaluationError(
                                "Missing contradiction predictions for contradiction evaluation component."
                            )
                        contra_payload: Any = []
                    else:
                        contra_payload = contra_in
                    contradiction_report = self._contradiction.evaluate_dataset(
                        eval_dataset,
                        contra_payload,
                        workspace_id=effective_ws,
                        valid_segment_universe=valid_segment_universe,
                        missing_prediction_policy=missing_prediction_policy,
                    )
                    executed_components.append(comp.value)

                elif comp == EvaluationComponent.KNOWLEDGE_GRAPH:
                    if kg_in is None:
                        if missing_prediction_policy == "raise":
                            raise EvaluationError(
                                "Missing knowledge-graph predictions for knowledge_graph evaluation component."
                            )
                        kg_payload: Any = []
                    else:
                        kg_payload = kg_in
                    kg_report = self._kg.evaluate_dataset(
                        eval_dataset,
                        kg_payload,
                        workspace_id=effective_ws,
                        valid_segment_universe=valid_segment_universe,
                        missing_prediction_policy=missing_prediction_policy,
                    )
                    executed_components.append(comp.value)
            except Exception as exc:
                failure_counts[comp.value] = failure_counts.get(comp.value, 0) + 1
                if not continue_on_component_error:
                    raise
                errors.append(
                    f"Component '{comp.value}' failed: {sanitize_telemetry_text(str(exc))}"
                )
            finally:
                if telemetry_cfg.enabled:
                    per_component_ms[comp.value] = (time.perf_counter() - comp_start) * 1000.0

        eval_elapsed_ms = (time.perf_counter() - eval_timer_start) * 1000.0

        # Aggregate evaluated / skipped counts conservatively across executed components
        skip_reason_counter: Counter[str] = Counter()
        evaluated_ids: set[str] = set()
        skipped_ids: set[str] = set()
        for sub_report in (retrieval_report, answer_report, contradiction_report, kg_report):
            if sub_report is None:
                continue
            for item in sub_report.example_results:
                evaluated_ids.add(item.example_id)
            for sk in sub_report.skipped_examples:
                skipped_ids.add(sk.example_id)
            for reason_key, cnt in sub_report.skipped_by_reason.items():
                skip_reason_counter[reason_key] += cnt

        # Only examples never evaluated in ANY component are counted as dataset-level skipped
        purely_skipped_ids = skipped_ids - evaluated_ids

        # Scope provenance derived strictly from retrieval evaluation + workspace context
        if retrieval_report is not None:
            scope_prov = WorkspaceScopeProvenance(
                scope_validated=retrieval_report.scope_validated,
                requested_workspace_id=retrieval_report.requested_workspace_id,
                verified_workspace_id=retrieval_report.verified_workspace_id,
                verified_example_count=retrieval_report.verified_scope_count,
                unverified_example_count=retrieval_report.unverified_scope_count,
            )
            if retrieval_report.unverified_scope_count > 0:
                warnings.append(
                    f"Retrieval scope unverified for {retrieval_report.unverified_scope_count} example(s)."
                )
        else:
            scope_prov = WorkspaceScopeProvenance(
                scope_validated=False,
                requested_workspace_id=effective_ws,
                verified_workspace_id=None,
                verified_example_count=0,
                unverified_example_count=len(evaluated_ids),
            )

        for sub_report in (retrieval_report, answer_report, contradiction_report, kg_report):
            if sub_report is None:
                continue
            for note in sub_report.notes:
                cleaned_note = sanitize_telemetry_text(note)
                if cleaned_note not in limitations:
                    limitations.append(cleaned_note)

        if resolved_provenance in (
            InputProvenanceType.SYNTHETIC_TEST_FIXTURE,
            InputProvenanceType.MOCKED_MODEL_OUTPUT,
            InputProvenanceType.UNAVAILABLE,
        ):
            warnings.append(
                f"Input provenance is '{resolved_provenance.value}'; metrics measure evaluator behavior on non-live inputs."
            )

        cat_breakdown, diff_breakdown = build_category_and_difficulty_breakdowns(
            retrieval_report=retrieval_report,
            answer_report=answer_report,
            contradiction_report=contradiction_report,
            kg_report=kg_report,
        )

        # Gather measured input latencies only (never fabricated)
        def _extract_item_latency(item: Any) -> float | None:
            direct = getattr(item, "latency_ms", None)
            if direct is not None:
                return direct
            breakdown = getattr(item, "timing_breakdown", None)
            if breakdown is not None:
                return getattr(breakdown, "total_ms", None)
            return None

        def _extract_latencies(obj: Any) -> list[float | None]:
            if obj is None:
                return []
            if isinstance(obj, Mapping):
                vals = list(obj.values())
            elif isinstance(obj, Sequence):
                vals = list(obj)
            else:
                return []
            return [_extract_item_latency(v) for v in vals]

        total_elapsed_ms = (time.perf_counter() - wall_start) * 1000.0
        telemetry = build_telemetry_snapshot(
            config=telemetry_cfg,
            retrieval_latencies_ms=_extract_latencies(ret_in),
            answer_latencies_ms=_extract_latencies(ans_in),
            contradiction_latencies_ms=_extract_latencies(contra_in),
            kg_latencies_ms=_extract_latencies(kg_in),
            evaluation_latency_ms=eval_elapsed_ms,
            total_run_duration_ms=total_elapsed_ms,
            per_example_processing_ms=per_component_ms,
            failure_counts=failure_counts,
        )

        metadata = EvaluationRunMetadata(
            run_id=run_id or f"eval_{uuid.uuid4().hex[:12]}",
            evaluator_version=EVALUATOR_VERSION,
            code_revision=_detect_git_revision(source_path.parent if source_path else None),
            run_timestamp=datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
            evaluation_mode=evaluation_mode,
            dataset_id=eval_dataset.dataset_id,
            dataset_version=eval_dataset.version,
            dataset_checksum_sha256=dataset_checksum,
            input_provenance=resolved_provenance,
            retrieval_method=(
                retrieval_report.retrieval_method
                if retrieval_report is not None
                else effective_method
            ),
            k_values=normalized_ks,
            model_provider=resolved_provider,
            model_version=resolved_model_ver,
            workspace_scope_provenance=scope_prov,
        )

        payload = UnifiedEvaluationPayload(
            dataset_id=eval_dataset.dataset_id,
            dataset_version=eval_dataset.version,
            dataset_checksum_sha256=dataset_checksum,
            evaluator_version=EVALUATOR_VERSION,
            evaluation_mode=evaluation_mode,
            input_provenance=resolved_provenance,
            selected_example_ids=[ex.example_id for ex in eval_dataset.examples],
            components_executed=executed_components,
            total_dataset_examples=len(eval_dataset.examples),
            evaluated_examples_count=len(evaluated_ids),
            skipped_examples_count=len(purely_skipped_ids),
            skip_reasons=dict(sorted(skip_reason_counter.items())),
            retrieval_report=retrieval_report,
            answer_report=answer_report,
            contradiction_report=contradiction_report,
            kg_report=kg_report,
            category_breakdown=cat_breakdown,
            difficulty_breakdown=diff_breakdown,
            warnings=[sanitize_telemetry_text(w) for w in warnings],
            errors=[sanitize_telemetry_text(e) for e in errors],
            limitations=limitations,
        )

        return UnifiedEvaluationReport(
            metadata=metadata,
            results=payload,
            telemetry=telemetry,
        )


def _parse_csv(raw: str | None) -> list[str] | None:
    if raw is None:
        return None
    parts = [p.strip() for p in raw.split(",") if p.strip()]
    return parts or None


def build_cli_parser() -> argparse.ArgumentParser:
    """Create the Windows-friendly CLI parser for VIDSCOPE AI evaluation."""
    parser = argparse.ArgumentParser(
        prog="python -m vidscope.evaluation.runner",
        description="Run deterministic VIDSCOPE AI offline evaluation benchmarks and generate reports.",
    )
    parser.add_argument(
        "--dataset",
        required=True,
        help="Path to versioned evaluation dataset JSON (e.g. eval/datasets/vidscope_gold_v1.json).",
    )
    parser.add_argument(
        "--mode",
        choices=["offline", "live"],
        default="offline",
        help="Execution mode (default: offline, requiring zero Gemini/Neon calls).",
    )
    parser.add_argument(
        "--opt-in-live",
        action="store_true",
        help="Explicit safeguard required before running in --mode live.",
    )
    parser.add_argument(
        "--predictions",
        default=None,
        help="Optional path to EvaluationPredictionBundle JSON.",
    )
    parser.add_argument(
        "--components",
        default="auto",
        help="Comma-separated components (retrieval,answer,contradiction,knowledge_graph) or 'auto'.",
    )
    parser.add_argument(
        "--k-values",
        default="1,3,5,10",
        help="Comma-separated positive integer K cutoffs for retrieval evaluation.",
    )
    parser.add_argument(
        "--retrieval-method",
        choices=["semantic", "keyword", "hybrid"],
        default=None,
        help="Optional expected retrieval method filter.",
    )
    parser.add_argument(
        "--workspace-id",
        default=None,
        help="Optional workspace ID for retrieval/prediction ownership checks.",
    )
    parser.add_argument(
        "--example-ids",
        default=None,
        help="Optional comma-separated example IDs to evaluate as a subset.",
    )
    parser.add_argument(
        "--categories",
        default=None,
        help="Optional comma-separated EvaluationCategory values.",
    )
    parser.add_argument(
        "--missing-policy",
        choices=["raise", "skip"],
        default="raise",
        help="Policy when predictions are missing for verified examples (default: raise).",
    )
    parser.add_argument(
        "--strict-scope",
        action="store_true",
        help="Enforce strict scope validation (rejects raw RetrievalResult inputs).",
    )
    parser.add_argument(
        "--telemetry",
        action="store_true",
        help="Enable opt-in evaluation timing telemetry.",
    )
    parser.add_argument(
        "--output-json",
        default=None,
        help="Optional output path to write machine-readable UnifiedEvaluationReport JSON.",
    )
    parser.add_argument(
        "--output-md",
        default=None,
        help="Optional output path to write Markdown summary report.",
    )
    parser.add_argument(
        "--compare-to",
        default=None,
        help="Optional baseline report JSON path to compare deltas and detect regressions.",
    )
    parser.add_argument(
        "--fail-on-regression",
        action="store_true",
        help="Return exit code 1 if --compare-to detects any metric regressions.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint returning explicit exit codes (0=ok, 1=regression, 2=error)."""
    parser = build_cli_parser()
    try:
        args = parser.parse_args(list(argv) if argv is not None else None)
    except SystemExit as exc:
        code = exc.code if isinstance(exc.code, int) else 2
        return 0 if code == 0 else 2

    try:
        raw_ks = _parse_csv(args.k_values)
        if not raw_ks:
            raise EvaluationError("--k-values must contain at least one positive integer.")
        k_values = [int(k) for k in raw_ks]
    except ValueError as exc:
        print(f"CLI error: invalid --k-values ({exc})", file=sys.stderr)
        return 2
    except EvaluationError as exc:
        print(f"CLI error: {exc}", file=sys.stderr)
        return 2

    try:
        bundle = load_prediction_bundle(args.predictions) if args.predictions else None
        comp_arg = _parse_csv(args.components)
        selected_components = (
            None
            if comp_arg is None or (len(comp_arg) == 1 and comp_arg[0].lower() == "auto")
            else comp_arg
        )

        runner = UnifiedEvaluationRunner()
        report = runner.evaluate(
            Path(args.dataset),
            bundle=bundle,
            components=selected_components,
            example_ids=_parse_csv(args.example_ids),
            categories=_parse_csv(args.categories),
            k_values=k_values,
            retrieval_method=args.retrieval_method,
            workspace_id=args.workspace_id,
            require_verified_scope=bool(args.strict_scope),
            missing_prediction_policy=args.missing_policy,
            evaluation_mode=args.mode,
            opt_in_live=bool(args.opt_in_live),
            telemetry_config=EvaluationTelemetryConfig(enabled=bool(args.telemetry)),
        )

        if args.output_json:
            save_json_report(report, Path(args.output_json))
        if args.output_md:
            save_markdown_report(report, Path(args.output_md))

        comparison: EvaluationComparisonReport | None = None
        if args.compare_to:
            baseline = load_json_report(Path(args.compare_to))
            comparison = compare_evaluation_reports(baseline, report)

        print(render_markdown_report(report))
        if comparison is not None:
            print(
                f"Comparison vs {comparison.baseline_run_id}: "
                f"improved={comparison.improvement_count}, "
                f"regressed={comparison.regression_count}, "
                f"unchanged={comparison.unchanged_count}, "
                f"identical_digest={comparison.identical_deterministic_results}"
            )
            if args.fail_on_regression and comparison.regression_count > 0:
                return 1
        return 0
    except Exception as exc:
        print(f"Evaluation failed: {sanitize_telemetry_text(str(exc))}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = [
    "EvaluationComponent",
    "EvaluationPredictionBundle",
    "UnifiedEvaluationRunner",
    "build_cli_parser",
    "load_prediction_bundle",
    "main",
]
