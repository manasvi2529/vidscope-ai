"""Deterministic retrieval evaluator reusing Phase 1 metric functions."""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from enum import Enum
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

from vidscope.answering.evidence_retriever import ScopedEvidenceBundle
from vidscope.answering.models import EvidenceItem
from vidscope.db.repository import VideoSummary
from vidscope.evaluation.models import (
    AnnotationStatus,
    DifficultyLevel,
    EvaluationCategory,
    EvaluationDataset,
    EvaluationError,
    EvaluationExample,
    MetricResult,
    RetrievalMethod,
    RetrievalResult,
)
from vidscope.evaluation.retrieval_metrics import (
    capped_recall_at_k,
    deduplicate_preserving_order,
    evaluate_retrieval_metrics,
    ndcg_at_k,
    precision_at_k,
    recall_at_k,
    reciprocal_rank,
    validate_k,
    validate_relevance_grades,
)
from vidscope.retrieval.models import SearchMode, SearchResult


class RetrievalSkipReason(str, Enum):
    """Explicit reasons an example was excluded from aggregate retrieval scoring."""

    PENDING_ANNOTATION = "pending_annotation"
    EMPTY_RELEVANCE_SET = "empty_relevance_set"
    MISSING_RETRIEVAL_RESULT = "missing_retrieval_result"


class SkippedExampleRecord(BaseModel):
    """Audit record describing an excluded benchmark example and exact cause."""

    model_config = ConfigDict(extra="forbid")

    example_id: str
    category: EvaluationCategory
    annotation_status: AnnotationStatus
    reason: RetrievalSkipReason
    detail: str
    retrieved_segment_count: int | None = None


class RetrievalExampleEvaluation(BaseModel):
    """Per-example deterministic retrieval evaluation output across configurable K.

    Scope Attribution
    -----------------
    - ``scope_validated`` is ``True`` only when retrieved items passed complete
      expected-workspace and selected-video validation via production adapters
      (``Sequence[SearchResult]`` or ``ScopedEvidenceBundle``).
    - Raw ``RetrievalResult`` inputs carry no workspace or video ownership metadata
      and are therefore always marked ``scope_validated=False`` with
      ``verified_workspace_id=None`` even if the caller supplied ``workspace_id``.
    - ``requested_workspace_id`` records caller context; ``verified_workspace_id``
      (and ``workspace_id``) stays ``None`` unless workspace validation actually ran.
    """

    model_config = ConfigDict(extra="forbid")

    example_id: str
    category: EvaluationCategory
    difficulty: DifficultyLevel
    retrieval_method: RetrievalMethod
    workspace_id: str | None = None
    requested_workspace_id: str | None = None
    verified_workspace_id: str | None = None
    scope_validated: bool = False
    selected_video_ids: list[str]
    raw_retrieved_count: int
    unique_retrieved_count: int
    relevant_count: int
    matched_relevant_count: int
    matched_segment_ids: list[int]
    deduplicated_retrieved_segment_ids: list[int]
    relevant_segment_ids: list[int]
    has_relevance_grades: bool
    mrr: float
    recall_at_k: dict[int, float]
    capped_recall_at_k: dict[int, float]
    precision_at_k: dict[int, float]
    ndcg_at_k: dict[int, float]
    latency_ms: float | None = None


class RetrievalEvaluationReport(BaseModel):
    """Unified deterministic report across an entire versioned dataset.

    Scope Attribution
    -----------------
    - ``verified_scope_count`` and ``unverified_scope_count`` count evaluated
      examples whose workspace and selected-video ownership was or was not verified.
    - ``scope_validated`` is ``True`` only when ``evaluated_count > 0`` and every
      evaluated example underwent complete expected-workspace and selected-video
      validation (``unverified_scope_count == 0``).
    - ``requested_workspace_id`` preserves caller-supplied context; ``verified_workspace_id``
      (and ``workspace_id``) is populated only when ``scope_validated`` is ``True``,
      never for unverified raw ``RetrievalResult`` runs.
    """

    model_config = ConfigDict(extra="forbid")

    dataset_id: str
    dataset_version: str
    retrieval_method: RetrievalMethod | None
    k_values: list[int]
    workspace_id: str | None = None
    requested_workspace_id: str | None = None
    verified_workspace_id: str | None = None
    scope_validated: bool = False
    verified_scope_count: int = 0
    unverified_scope_count: int = 0
    total_examples: int
    evaluated_count: int
    skipped_count: int
    skipped_by_reason: dict[str, int]
    example_results: list[RetrievalExampleEvaluation]
    skipped_examples: list[SkippedExampleRecord]
    aggregate_metrics: dict[str, MetricResult]
    is_offline_evaluation: bool = True
    notes: list[str] = Field(default_factory=list)

    @field_validator("k_values", mode="after")
    @classmethod
    def _validate_k_list(cls, value: list[int]) -> list[int]:
        if not value:
            raise ValueError("k_values must contain at least one cutoff.")
        return [validate_k(k) for k in value]


@dataclass(frozen=True, slots=True)
class _CoercedRetrieval:
    result: RetrievalResult
    scope_validated: bool
    verified_workspace_id: str | None


def _normalize_optional_workspace_id(workspace_id: str | None) -> str | None:
    if workspace_id is None:
        return None
    if not isinstance(workspace_id, str) or not workspace_id.strip():
        raise EvaluationError("workspace_id must be a non-empty string when provided.")
    return workspace_id.strip()


def _normalize_retrieval_method(method: RetrievalMethod | SearchMode | str) -> RetrievalMethod:
    if isinstance(method, RetrievalMethod):
        return method
    if isinstance(method, SearchMode):
        return RetrievalMethod(method.value)
    if isinstance(method, str):
        try:
            return RetrievalMethod(method.strip().lower())
        except ValueError as exc:
            raise EvaluationError(f"Unsupported retrieval_method '{method}'.") from exc
    raise EvaluationError(
        f"retrieval_method must be RetrievalMethod, SearchMode, or string, got {type(method).__name__}."
    )


def _normalize_k_values(k_values: Sequence[int]) -> list[int]:
    if not k_values:
        raise EvaluationError("k_values must contain at least one positive integer cutoff.")
    validated = [validate_k(k) for k in k_values]
    return deduplicate_preserving_order(validated)


def _validate_retrieved_scope(
    *,
    example_id: str,
    records: Sequence[SearchResult] | Sequence[EvidenceItem],
    expected_workspace_id: str | None,
    allowed_video_ids: Sequence[str],
    source_label: str = "SearchResult",
) -> None:
    expected_ws = _normalize_optional_workspace_id(expected_workspace_id)
    allowed_set = {
        vid.strip() for vid in allowed_video_ids if isinstance(vid, str) and vid.strip()
    }
    observed_workspaces: set[str] = set()

    for rec in records:
        if not isinstance(rec.workspace_id, str) or not rec.workspace_id.strip():
            raise EvaluationError(
                f"Malformed {source_label} payload for example '{example_id}': "
                f"retrieved segment {rec.segment_id!r} is missing a non-empty workspace_id."
            )
        rec_ws = rec.workspace_id.strip()
        observed_workspaces.add(rec_ws)

        if not isinstance(rec.video_id, str) or not rec.video_id.strip():
            raise EvaluationError(
                f"Malformed {source_label} payload for example '{example_id}': "
                f"retrieved segment {rec.segment_id!r} is missing a non-empty video_id."
            )
        rec_vid = rec.video_id.strip()

        if expected_ws is not None and rec_ws != expected_ws:
            raise EvaluationError(
                f"Workspace isolation violation for example '{example_id}': retrieved segment "
                f"{rec.segment_id} belongs to workspace '{rec_ws}', expected '{expected_ws}'."
            )
        if allowed_set and rec_vid not in allowed_set:
            raise EvaluationError(
                f"Video filter violation for example '{example_id}': retrieved segment "
                f"{rec.segment_id} belongs to video '{rec_vid}', outside selected_video_ids={sorted(allowed_set)}."
            )

    if expected_ws is None and len(observed_workspaces) > 1:
        raise EvaluationError(
            f"Workspace isolation violation for example '{example_id}': mixed workspace_id values "
            f"{sorted(observed_workspaces)} in {source_label} records when no expected workspace_id was supplied."
        )


def retrieval_result_from_search_results(
    example_id: str,
    results: Sequence[SearchResult],
    *,
    retrieval_method: RetrievalMethod | SearchMode | str | None = None,
    latency_ms: float | None = None,
    expected_workspace_id: str | None = None,
    allowed_video_ids: Sequence[str] = (),
) -> RetrievalResult:
    """Adapt production ``SearchResult`` items to ``RetrievalResult`` with provenance checks."""
    if not isinstance(results, Sequence) or isinstance(results, (str, bytes)):
        raise EvaluationError(
            f"Malformed SearchResult payload for example '{example_id}': "
            f"expected Sequence[SearchResult], got {type(results).__name__}."
        )
    for idx, item in enumerate(results):
        if not isinstance(item, SearchResult):
            raise EvaluationError(
                f"Malformed SearchResult payload for example '{example_id}': "
                f"element at index {idx} is {type(item).__name__}, expected SearchResult."
            )

    expected_ws = _normalize_optional_workspace_id(expected_workspace_id)
    _validate_retrieved_scope(
        example_id=example_id,
        records=results,
        expected_workspace_id=expected_ws,
        allowed_video_ids=allowed_video_ids,
        source_label="SearchResult",
    )
    resolved_method: RetrievalMethod | SearchMode | str
    if retrieval_method is not None:
        resolved_method = retrieval_method
    elif results:
        resolved_method = results[0].match_source
    else:
        resolved_method = RetrievalMethod.HYBRID

    try:
        return RetrievalResult(
            example_id=example_id,
            retrieval_method=_normalize_retrieval_method(resolved_method),
            retrieved_segment_ids=[r.segment_id for r in results],
            relevance_scores=[float(r.score) for r in results] if results else None,
            latency_ms=latency_ms,
        )
    except Exception as exc:
        raise EvaluationError(
            f"Malformed SearchResult payload for example '{example_id}': {exc}"
        ) from exc


def retrieval_result_from_evidence_bundle(
    example_id: str,
    bundle: ScopedEvidenceBundle,
    *,
    retrieval_method: RetrievalMethod | SearchMode | str = RetrievalMethod.HYBRID,
    latency_ms: float | None = None,
    expected_workspace_id: str | None = None,
    allowed_video_ids: Sequence[str] = (),
) -> RetrievalResult:
    """Adapt production ``ScopedEvidenceBundle`` to ``RetrievalResult`` safely."""
    if not isinstance(bundle, ScopedEvidenceBundle):
        raise EvaluationError(
            f"Malformed ScopedEvidenceBundle payload for example '{example_id}': "
            f"expected ScopedEvidenceBundle, got {type(bundle).__name__}."
        )
    if not isinstance(bundle.workspace_id, str) or not bundle.workspace_id.strip():
        raise EvaluationError(
            f"Malformed ScopedEvidenceBundle payload for example '{example_id}': "
            "bundle.workspace_id must be a non-empty string."
        )
    bundle_ws = bundle.workspace_id.strip()
    expected_ws = _normalize_optional_workspace_id(expected_workspace_id)

    if expected_ws is not None and bundle_ws != expected_ws:
        raise EvaluationError(
            f"Workspace isolation violation on ScopedEvidenceBundle for '{example_id}': "
            f"got '{bundle_ws}', expected '{expected_ws}'."
        )

    allowed_set = {
        vid.strip() for vid in allowed_video_ids if isinstance(vid, str) and vid.strip()
    }
    if not isinstance(bundle.selected_videos, Sequence) or isinstance(
        bundle.selected_videos, (str, bytes)
    ):
        raise EvaluationError(
            f"Malformed ScopedEvidenceBundle payload for example '{example_id}': "
            "selected_videos must be a Sequence[VideoSummary]."
        )

    bundle_selected_ids: set[str] = set()
    for idx, video in enumerate(bundle.selected_videos):
        if not isinstance(video, VideoSummary):
            raise EvaluationError(
                f"Malformed ScopedEvidenceBundle payload for example '{example_id}': "
                f"selected_videos[{idx}] is {type(video).__name__}, expected VideoSummary."
            )
        if not isinstance(video.id, str) or not video.id.strip():
            raise EvaluationError(
                f"Malformed ScopedEvidenceBundle payload for example '{example_id}': "
                f"selected_videos[{idx}] is missing a non-empty id."
            )
        if not isinstance(video.workspace_id, str) or not video.workspace_id.strip():
            raise EvaluationError(
                f"Malformed ScopedEvidenceBundle payload for example '{example_id}': "
                f"selected_videos[{idx}] is missing a non-empty workspace_id."
            )
        vid_id = video.id.strip()
        vid_ws = video.workspace_id.strip()
        if vid_ws != bundle_ws or (expected_ws is not None and vid_ws != expected_ws):
            raise EvaluationError(
                f"Workspace isolation violation on ScopedEvidenceBundle.selected_videos for '{example_id}': "
                f"video '{vid_id}' belongs to workspace '{vid_ws}', expected '{expected_ws or bundle_ws}'."
            )
        if allowed_set and vid_id not in allowed_set:
            raise EvaluationError(
                f"Video filter violation on ScopedEvidenceBundle.selected_videos for '{example_id}': "
                f"video '{vid_id}' is outside selected_video_ids={sorted(allowed_set)}."
            )
        bundle_selected_ids.add(vid_id)

    for field_name, id_list in (
        ("contributing_video_ids", bundle.contributing_video_ids),
        ("non_contributing_video_ids", bundle.non_contributing_video_ids),
    ):
        if not isinstance(id_list, Sequence) or isinstance(id_list, (str, bytes)):
            raise EvaluationError(
                f"Malformed ScopedEvidenceBundle payload for example '{example_id}': "
                f"{field_name} must be a sequence of video IDs."
            )
        for raw_vid in id_list:
            if not isinstance(raw_vid, str) or not raw_vid.strip():
                raise EvaluationError(
                    f"Malformed ScopedEvidenceBundle payload for example '{example_id}': "
                    f"{field_name} contains blank video ID."
                )
            vid_clean = raw_vid.strip()
            if allowed_set and vid_clean not in allowed_set:
                raise EvaluationError(
                    f"Video filter violation on ScopedEvidenceBundle.{field_name} for '{example_id}': "
                    f"video '{vid_clean}' is outside selected_video_ids={sorted(allowed_set)}."
                )
            if bundle_selected_ids and vid_clean not in bundle_selected_ids:
                raise EvaluationError(
                    f"Video filter violation on ScopedEvidenceBundle.{field_name} for '{example_id}': "
                    f"video '{vid_clean}' is not present in bundle.selected_videos."
                )

    if not isinstance(bundle.evidence_items, Sequence) or isinstance(
        bundle.evidence_items, (str, bytes)
    ):
        raise EvaluationError(
            f"Malformed ScopedEvidenceBundle payload for example '{example_id}': "
            "evidence_items must be a Sequence[EvidenceItem]."
        )
    for idx, item in enumerate(bundle.evidence_items):
        if not isinstance(item, EvidenceItem):
            raise EvaluationError(
                f"Malformed ScopedEvidenceBundle payload for example '{example_id}': "
                f"evidence_items[{idx}] is {type(item).__name__}, expected EvidenceItem."
            )

    _validate_retrieved_scope(
        example_id=example_id,
        records=bundle.evidence_items,
        expected_workspace_id=expected_ws or bundle_ws,
        allowed_video_ids=allowed_video_ids,
        source_label="EvidenceItem",
    )
    if bundle_selected_ids:
        for item in bundle.evidence_items:
            if item.video_id.strip() not in bundle_selected_ids:
                raise EvaluationError(
                    f"Video filter violation on EvidenceItem for '{example_id}': "
                    f"segment {item.segment_id} belongs to video '{item.video_id.strip()}', "
                    "which is absent from bundle.selected_videos."
                )

    try:
        return RetrievalResult(
            example_id=example_id,
            retrieval_method=_normalize_retrieval_method(retrieval_method),
            retrieved_segment_ids=[item.segment_id for item in bundle.evidence_items],
            relevance_scores=[float(item.score) for item in bundle.evidence_items]
            if bundle.evidence_items
            else None,
            latency_ms=latency_ms,
        )
    except Exception as exc:
        raise EvaluationError(
            f"Malformed ScopedEvidenceBundle payload for example '{example_id}': {exc}"
        ) from exc


class RetrievalEvaluator:
    """Evaluates supplied retrieval outputs deterministically via Phase 1 metrics.

    Scope Contract
    --------------
    - Supplying non-empty ``Sequence[SearchResult]`` or a ``ScopedEvidenceBundle``
      with verifiable workspace and selected-video metadata alongside a non-empty
      ``workspace_id`` sets ``scope_validated=True``.
    - Raw ``RetrievalResult`` inputs lack workspace and video ownership metadata,
      so they are always marked ``scope_validated=False`` with
      ``verified_workspace_id=None`` even when ``workspace_id`` is passed.
    - An empty ``Sequence[SearchResult]`` (``[]``) contains zero records to verify
      workspace or video provenance; in permissive mode it evaluates with
      ``scope_validated=False`` and ``verified_workspace_id=None``, while in
      strict mode (``require_verified_scope=True``) it is rejected. Use a
      ``ScopedEvidenceBundle`` with valid ``workspace_id`` and ``selected_videos``
      metadata when representing a strictly scoped zero-evidence query.
    - Duplicate positive cutoffs in ``k_values`` (such as ``(1, 1, 3)``) are
      deduplicated while preserving first-seen order.
    """

    @staticmethod
    def _coerce_result(
        example: EvaluationExample,
        raw_result: RetrievalResult | Sequence[SearchResult] | ScopedEvidenceBundle,
        *,
        default_method: RetrievalMethod | SearchMode | str | None,
        workspace_id: str | None,
        require_verified_scope: bool = False,
    ) -> _CoercedRetrieval:
        expected_ws = _normalize_optional_workspace_id(workspace_id)

        if isinstance(raw_result, RetrievalResult):
            if require_verified_scope:
                raise EvaluationError(
                    f"Strict scope validation rejected raw RetrievalResult for example "
                    f"'{example.example_id}': raw RetrievalResult contains no workspace or "
                    "video ownership metadata; supply Sequence[SearchResult] or ScopedEvidenceBundle."
                )
            if raw_result.example_id != example.example_id:
                raise EvaluationError(
                    f"Mismatched RetrievalResult example_id '{raw_result.example_id}' "
                    f"for example '{example.example_id}'."
                )
            if default_method is not None:
                expected_method = _normalize_retrieval_method(default_method)
                if raw_result.retrieval_method != expected_method:
                    raise EvaluationError(
                        f"RetrievalResult '{example.example_id}' uses method "
                        f"'{raw_result.retrieval_method.value}', expected '{expected_method.value}'."
                    )
            return _CoercedRetrieval(
                result=raw_result,
                scope_validated=False,
                verified_workspace_id=None,
            )

        if isinstance(raw_result, ScopedEvidenceBundle):
            adapted = retrieval_result_from_evidence_bundle(
                example.example_id,
                raw_result,
                retrieval_method=default_method or RetrievalMethod.HYBRID,
                expected_workspace_id=expected_ws,
                allowed_video_ids=example.selected_video_ids,
            )
            has_selected_video_envelope = bool(
                raw_result.evidence_items
                or raw_result.selected_videos
                or not example.selected_video_ids
            )
            if require_verified_scope and not has_selected_video_envelope:
                raise EvaluationError(
                    f"Strict scope validation rejected zero-evidence ScopedEvidenceBundle for example "
                    f"'{example.example_id}': bundle has empty selected_videos and empty evidence_items, "
                    "so selected-video scope cannot be established."
                )
            is_verified = expected_ws is not None and has_selected_video_envelope
            return _CoercedRetrieval(
                result=adapted,
                scope_validated=is_verified,
                verified_workspace_id=expected_ws if is_verified else None,
            )

        if isinstance(raw_result, Sequence) and not isinstance(raw_result, (str, bytes)):
            if all(isinstance(item, SearchResult) for item in raw_result):
                if require_verified_scope and not raw_result:
                    raise EvaluationError(
                        f"Strict scope validation rejected empty SearchResult sequence for example "
                        f"'{example.example_id}': an empty result sequence contains no records to "
                        "establish workspace or selected-video ownership provenance; use "
                        "ScopedEvidenceBundle when representing a scoped zero-evidence query."
                    )
                adapted = retrieval_result_from_search_results(
                    example.example_id,
                    raw_result,
                    retrieval_method=default_method,
                    expected_workspace_id=expected_ws,
                    allowed_video_ids=example.selected_video_ids,
                )
                is_verified = expected_ws is not None and len(raw_result) > 0
                return _CoercedRetrieval(
                    result=adapted,
                    scope_validated=is_verified,
                    verified_workspace_id=expected_ws if is_verified else None,
                )

        raise EvaluationError(
            f"Unsupported retrieval result type for example '{example.example_id}': "
            f"{type(raw_result).__name__}."
        )

    @staticmethod
    def _resolve_grade_map(example: EvaluationExample) -> tuple[dict[int, int], bool]:
        if example.relevance_grades:
            return validate_relevance_grades(example.relevance_grades), True
        return {seg_id: 1 for seg_id in example.relevant_segment_ids}, False

    def _score_coerced_example(
        self,
        example: EvaluationExample,
        coerced: _CoercedRetrieval,
        *,
        ks: list[int],
        requested_workspace_id: str | None,
    ) -> RetrievalExampleEvaluation:
        res = coerced.result
        for idx, seg_id in enumerate(res.retrieved_segment_ids):
            if isinstance(seg_id, bool) or not isinstance(seg_id, int) or seg_id < 1:
                raise EvaluationError(
                    f"Malformed retrieved segment ID at retrieved_segment_ids[{idx}] for example "
                    f"'{example.example_id}': {seg_id!r}."
                )

        deduped_retrieved = deduplicate_preserving_order(res.retrieved_segment_ids)
        relevant_set = set(example.relevant_segment_ids)
        matched_ids = [seg_id for seg_id in deduped_retrieved if seg_id in relevant_set]
        grade_map, has_grades = self._resolve_grade_map(example)

        mrr_val = reciprocal_rank(res.retrieved_segment_ids, example.relevant_segment_ids)
        recall_scores = {
            k: recall_at_k(res.retrieved_segment_ids, example.relevant_segment_ids, k=k)
            for k in ks
        }
        capped_recall_scores = {
            k: capped_recall_at_k(res.retrieved_segment_ids, example.relevant_segment_ids, k=k)
            for k in ks
        }
        precision_scores = {
            k: precision_at_k(res.retrieved_segment_ids, example.relevant_segment_ids, k=k)
            for k in ks
        }
        ndcg_scores = {
            k: ndcg_at_k(res.retrieved_segment_ids, grade_map, k=k)
            for k in ks
        }

        return RetrievalExampleEvaluation(
            example_id=example.example_id,
            category=example.category,
            difficulty=example.difficulty,
            retrieval_method=res.retrieval_method,
            workspace_id=coerced.verified_workspace_id,
            requested_workspace_id=requested_workspace_id,
            verified_workspace_id=coerced.verified_workspace_id,
            scope_validated=coerced.scope_validated,
            selected_video_ids=list(example.selected_video_ids),
            raw_retrieved_count=len(res.retrieved_segment_ids),
            unique_retrieved_count=len(deduped_retrieved),
            relevant_count=len(example.relevant_segment_ids),
            matched_relevant_count=len(matched_ids),
            matched_segment_ids=matched_ids,
            deduplicated_retrieved_segment_ids=deduped_retrieved,
            relevant_segment_ids=list(example.relevant_segment_ids),
            has_relevance_grades=has_grades,
            mrr=mrr_val,
            recall_at_k=recall_scores,
            capped_recall_at_k=capped_recall_scores,
            precision_at_k=precision_scores,
            ndcg_at_k=ndcg_scores,
            latency_ms=res.latency_ms,
        )

    def evaluate_example(
        self,
        example: EvaluationExample,
        result: RetrievalResult | Sequence[SearchResult] | ScopedEvidenceBundle,
        *,
        k_values: Sequence[int] = (1, 3, 5, 10),
        retrieval_method: RetrievalMethod | SearchMode | str | None = None,
        workspace_id: str | None = None,
        allow_pending: bool = False,
        require_verified_scope: bool = False,
    ) -> RetrievalExampleEvaluation:
        """Score a single gold example deterministically using Phase 1 retrieval functions.

        Duplicate positive cutoffs in ``k_values`` are deduplicated preserving first-seen order.
        When ``require_verified_scope=True``, a non-empty ``workspace_id`` and adapter-validated
        ``Sequence[SearchResult]`` or ``ScopedEvidenceBundle`` are required.
        """
        requested_ws = _normalize_optional_workspace_id(workspace_id)
        if require_verified_scope and requested_ws is None:
            raise EvaluationError(
                "Strict scope validation (require_verified_scope=True) requires a non-empty workspace_id."
            )

        if not allow_pending and example.annotation_status == AnnotationStatus.NEEDS_ANNOTATION:
            raise EvaluationError(
                f"Example '{example.example_id}' has annotation_status='needs_annotation' "
                "and cannot be scored as a verified benchmark example."
            )
        if not example.relevant_segment_ids:
            raise EvaluationError(
                f"Example '{example.example_id}' has an empty relevant_segment_ids ground-truth set; "
                "use evaluate_dataset() to account for empty ground truth explicitly."
            )

        ks = _normalize_k_values(k_values)
        coerced = self._coerce_result(
            example,
            result,
            default_method=retrieval_method,
            workspace_id=requested_ws,
            require_verified_scope=require_verified_scope,
        )
        if require_verified_scope and not coerced.scope_validated:
            raise EvaluationError(
                f"Strict scope validation failed for example '{example.example_id}': "
                "retrieved result did not undergo complete workspace and selected-video validation."
            )
        return self._score_coerced_example(
            example,
            coerced,
            ks=ks,
            requested_workspace_id=requested_ws,
        )

    def evaluate_dataset(
        self,
        dataset: EvaluationDataset,
        results: (
            Sequence[RetrievalResult]
            | Mapping[str, RetrievalResult | Sequence[SearchResult] | ScopedEvidenceBundle]
        ),
        *,
        k_values: Sequence[int] = (1, 3, 5, 10),
        retrieval_method: RetrievalMethod | SearchMode | str | None = None,
        workspace_id: str | None = None,
        missing_result_policy: Literal["raise", "skip"] = "raise",
        allow_mixed_methods: bool = False,
        require_verified_scope: bool = False,
    ) -> RetrievalEvaluationReport:
        """Evaluate all eligible examples in a versioned dataset and summarize skips cleanly.

        Duplicate positive cutoffs in ``k_values`` are deduplicated preserving first-seen order.
        When ``require_verified_scope=True``, a non-empty ``workspace_id`` is required and raw
        ``RetrievalResult`` inputs are rejected so every scored item is verified via production adapters.
        """
        requested_ws = _normalize_optional_workspace_id(workspace_id)
        if require_verified_scope and requested_ws is None:
            raise EvaluationError(
                "Strict scope validation (require_verified_scope=True) requires a non-empty workspace_id."
            )

        ks = _normalize_k_values(k_values)
        if missing_result_policy not in ("raise", "skip"):
            raise EvaluationError(
                f"Invalid missing_result_policy '{missing_result_policy}'; expected 'raise' or 'skip'."
            )

        dataset_examples_by_id = {ex.example_id: ex for ex in dataset.examples}
        raw_by_id: dict[str, Any] = {}

        if isinstance(results, Mapping):
            for ex_id, raw_val in results.items():
                if not isinstance(ex_id, str) or not ex_id.strip():
                    raise EvaluationError("Results mapping contains a blank example_id key.")
                cleaned_id = ex_id.strip()
                if cleaned_id in raw_by_id:
                    raise EvaluationError(
                        f"Duplicate example_id key '{cleaned_id}' after whitespace normalization."
                    )
                if cleaned_id not in dataset_examples_by_id:
                    raise EvaluationError(
                        f"Retrieval result references unknown example_id '{cleaned_id}' "
                        f"not present in dataset '{dataset.dataset_id}'."
                    )
                raw_by_id[cleaned_id] = raw_val
        elif isinstance(results, Sequence) and not isinstance(results, (str, bytes)):
            for res in results:
                if not isinstance(res, RetrievalResult):
                    raise EvaluationError(
                        f"Sequence entries in results must be RetrievalResult, got {type(res).__name__}."
                    )
                if res.example_id in raw_by_id:
                    raise EvaluationError(
                        f"Duplicate RetrievalResult for example_id '{res.example_id}'."
                    )
                if res.example_id not in dataset_examples_by_id:
                    raise EvaluationError(
                        f"RetrievalResult references unknown example_id '{res.example_id}' "
                        f"not present in dataset '{dataset.dataset_id}'."
                    )
                raw_by_id[res.example_id] = res
        else:
            raise EvaluationError(
                f"results must be a Sequence[RetrievalResult] or Mapping[str, ...], got {type(results).__name__}."
            )

        matched_examples: list[EvaluationExample] = []
        matched_results: list[RetrievalResult] = []
        example_evaluations: list[RetrievalExampleEvaluation] = []
        skipped_examples: list[SkippedExampleRecord] = []
        missing_eligible_ids: list[str] = []
        observed_methods: set[RetrievalMethod] = set()

        for ex in dataset.examples:
            raw_res = raw_by_id.get(ex.example_id)

            if ex.annotation_status == AnnotationStatus.NEEDS_ANNOTATION:
                skipped_count_hint: int | None = None
                if raw_res is not None:
                    coerced_pending = self._coerce_result(
                        ex,
                        raw_res,
                        default_method=retrieval_method,
                        workspace_id=requested_ws,
                        require_verified_scope=require_verified_scope,
                    )
                    skipped_count_hint = len(
                        deduplicate_preserving_order(coerced_pending.result.retrieved_segment_ids)
                    )
                skipped_examples.append(
                    SkippedExampleRecord(
                        example_id=ex.example_id,
                        category=ex.category,
                        annotation_status=ex.annotation_status,
                        reason=RetrievalSkipReason.PENDING_ANNOTATION,
                        detail=(
                            "Excluded because annotation_status='needs_annotation'; "
                            "pending examples are never scored as gold ground truth."
                        ),
                        retrieved_segment_count=skipped_count_hint,
                    )
                )
                continue

            if not ex.relevant_segment_ids:
                unique_ret_count: int | None = None
                if raw_res is not None:
                    coerced_empty = self._coerce_result(
                        ex,
                        raw_res,
                        default_method=retrieval_method,
                        workspace_id=requested_ws,
                        require_verified_scope=require_verified_scope,
                    )
                    observed_methods.add(coerced_empty.result.retrieval_method)
                    unique_ret_count = len(
                        deduplicate_preserving_order(coerced_empty.result.retrieved_segment_ids)
                    )
                skipped_examples.append(
                    SkippedExampleRecord(
                        example_id=ex.example_id,
                        category=ex.category,
                        annotation_status=ex.annotation_status,
                        reason=RetrievalSkipReason.EMPTY_RELEVANCE_SET,
                        detail=(
                            "Excluded from retrieval scoring because relevant_segment_ids is empty; "
                            "not treated as a retrieval failure."
                        ),
                        retrieved_segment_count=unique_ret_count,
                    )
                )
                continue

            if raw_res is None:
                if missing_result_policy == "raise":
                    missing_eligible_ids.append(ex.example_id)
                    continue
                skipped_examples.append(
                    SkippedExampleRecord(
                        example_id=ex.example_id,
                        category=ex.category,
                        annotation_status=ex.annotation_status,
                        reason=RetrievalSkipReason.MISSING_RETRIEVAL_RESULT,
                        detail=(
                            "Skipped because no RetrievalResult was supplied for this eligible example."
                        ),
                        retrieved_segment_count=None,
                    )
                )
                continue

            coerced = self._coerce_result(
                ex,
                raw_res,
                default_method=retrieval_method,
                workspace_id=requested_ws,
                require_verified_scope=require_verified_scope,
            )
            if require_verified_scope and not coerced.scope_validated:
                raise EvaluationError(
                    f"Strict scope validation failed for example '{ex.example_id}': "
                    "retrieved result did not undergo complete workspace and selected-video validation."
                )
            observed_methods.add(coerced.result.retrieval_method)
            matched_examples.append(ex)
            matched_results.append(coerced.result)
            example_evaluations.append(
                self._score_coerced_example(
                    ex,
                    coerced,
                    ks=ks,
                    requested_workspace_id=requested_ws,
                )
            )

        if missing_eligible_ids:
            raise EvaluationError(
                f"Missing retrieval result(s) for eligible gold example(s) in '{dataset.dataset_id}': "
                f"{', '.join(missing_eligible_ids)}."
            )

        if not allow_mixed_methods and len(observed_methods) > 1:
            raise EvaluationError(
                "Mixed retrieval_method values encountered in a single batch evaluation: "
                f"{sorted(m.value for m in observed_methods)}. Pass allow_mixed_methods=True to override."
            )

        resolved_report_method: RetrievalMethod | None
        if retrieval_method is not None:
            resolved_report_method = _normalize_retrieval_method(retrieval_method)
        elif len(observed_methods) == 1:
            resolved_report_method = next(iter(observed_methods))
        else:
            resolved_report_method = None

        aggregate_metrics = evaluate_retrieval_metrics(
            matched_examples,
            matched_results,
            k_values=ks,
        )

        verified_scope_count = sum(1 for item in example_evaluations if item.scope_validated)
        unverified_scope_count = len(example_evaluations) - verified_scope_count
        report_scope_validated = bool(example_evaluations and unverified_scope_count == 0)
        report_verified_ws = requested_ws if report_scope_validated else None

        reason_counts = Counter(item.reason.value for item in skipped_examples)
        notes = [
            (
                "Offline deterministic evaluation over supplied retrieval results; "
                "metrics do not demonstrate live database/Gemini retrieval performance."
            ),
            f"Dataset relevance evaluated against '{dataset.dataset_id}' v{dataset.version}.",
        ]
        if any(item.reason == RetrievalSkipReason.EMPTY_RELEVANCE_SET for item in skipped_examples):
            notes.append(
                "Examples with empty relevant_segment_ids are accounted under skipped_examples "
                "and excluded from recall/MRR/nDCG denominators."
            )
        if unverified_scope_count > 0:
            notes.append(
                f"Unverified scope warning: {unverified_scope_count} of {len(example_evaluations)} "
                "evaluated example(s) did not undergo complete expected-workspace and selected-video "
                "validation (raw RetrievalResult inputs or empty SearchResult sequences lack ownership "
                "records, bundle lacked a selected-video envelope, and/or workspace_id was omitted); "
                "verified_workspace_id remains None for unverified items."
            )
        elif report_scope_validated and report_verified_ws is not None:
            notes.append(
                f"All {verified_scope_count} evaluated example(s) passed expected-workspace "
                f"('{report_verified_ws}') and selected-video scope validation via production adapters."
            )
        else:
            notes.append(
                "No eligible examples were evaluated; verified_workspace_id remains None and scope_validated=False."
            )

        return RetrievalEvaluationReport(
            dataset_id=dataset.dataset_id,
            dataset_version=dataset.version,
            retrieval_method=resolved_report_method,
            k_values=ks,
            workspace_id=report_verified_ws,
            requested_workspace_id=requested_ws,
            verified_workspace_id=report_verified_ws,
            scope_validated=report_scope_validated,
            verified_scope_count=verified_scope_count,
            unverified_scope_count=unverified_scope_count,
            total_examples=len(dataset.examples),
            evaluated_count=len(example_evaluations),
            skipped_count=len(skipped_examples),
            skipped_by_reason=dict(sorted(reason_counts.items())),
            example_results=example_evaluations,
            skipped_examples=skipped_examples,
            aggregate_metrics=aggregate_metrics,
            is_offline_evaluation=True,
            notes=notes,
        )


__all__ = [
    "RetrievalEvaluationReport",
    "RetrievalEvaluator",
    "RetrievalExampleEvaluation",
    "RetrievalSkipReason",
    "SkippedExampleRecord",
    "retrieval_result_from_evidence_bundle",
    "retrieval_result_from_search_results",
]
