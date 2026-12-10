"""Typed Pydantic v2 domain models for deterministic evaluation of VIDSCOPE AI."""

from __future__ import annotations

import math
import re
from datetime import datetime
from enum import Enum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from vidscope.core.exceptions import VidScopeError

_SEMVER_RE = re.compile(
    r"^(0|[1-9]\d*)\.(0|[1-9]\d*)\.(0|[1-9]\d*)"
    r"(?:-[0-9A-Za-z-]+(?:\.[0-9A-Za-z-]+)*)?"
    r"(?:\+[0-9A-Za-z-]+(?:\.[0-9A-Za-z-]+)*)?$"
)


class EvaluationError(VidScopeError):
    """Base error raised during evaluation model validation, loading, or scoring."""


class DatasetLoadError(EvaluationError):
    """Raised when reading or parsing an evaluation dataset file fails."""


class DatasetValidationError(DatasetLoadError):
    """Raised when an evaluation dataset violates schema or integrity rules."""


class EvaluationCategory(str, Enum):
    """Benchmark evaluation categories across single-video and multi-video tasks."""

    SINGLE_VIDEO_FACTUAL = "single_video_factual"
    MULTI_VIDEO_FACTUAL = "multi_video_factual"
    CROSS_VIDEO_CONCEPT = "cross_video_concept"
    MULTI_SEGMENT_SYNTHESIS = "multi_segment_synthesis"
    INSUFFICIENT_EVIDENCE = "insufficient_evidence"
    MISLEADING_ASSUMPTION = "misleading_assumption"
    ABSENT_INFORMATION = "absent_information"
    DIFFERENT_PERSPECTIVES = "different_perspectives"
    CANDIDATE_CONTRADICTION = "candidate_contradiction"
    TIMESTAMP_AND_CITATION = "timestamp_and_citation"


class DifficultyLevel(str, Enum):
    """Curated difficulty tier for benchmark examples."""

    EASY = "easy"
    MEDIUM = "medium"
    HARD = "hard"


class AnnotationStatus(str, Enum):
    """Human curation and ground-truth readiness state."""

    VERIFIED_NEON_EVIDENCE = "verified_neon_evidence"
    NEEDS_ANNOTATION = "needs_annotation"
    HUMAN_REVIEWED = "human_reviewed"


class RetrievalMethod(str, Enum):
    """Retrieval mode under evaluation."""

    SEMANTIC = "semantic"
    KEYWORD = "keyword"
    HYBRID = "hybrid"


def _require_non_empty_str(value: Any, *, field_name: str) -> str:
    if not isinstance(value, str):
        raise ValueError(f"{field_name} must be a string.")
    cleaned = value.strip()
    if not cleaned:
        raise ValueError(f"{field_name} must not be empty or whitespace.")
    return cleaned


def _require_semver(value: Any, *, field_name: str) -> str:
    cleaned = _require_non_empty_str(value, field_name=field_name)
    if not _SEMVER_RE.match(cleaned):
        raise ValueError(
            f"{field_name} must be a semantic version string (e.g. '1.0.0'), got {value!r}."
        )
    return cleaned


def _require_strict_bool(value: Any, *, field_name: str) -> bool:
    if not isinstance(value, bool):
        raise ValueError(f"{field_name} must be a boolean, got {type(value).__name__}.")
    return value


def _require_strict_int(
    value: Any,
    *,
    field_name: str,
    minimum: int | None = None,
) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{field_name} must be an integer, got {value!r}.")
    if minimum is not None and value < minimum:
        raise ValueError(f"{field_name} must be >= {minimum}, got {value}.")
    return value


def _require_finite_float(
    value: Any,
    *,
    field_name: str,
    minimum: float | None = None,
    maximum: float | None = None,
) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{field_name} must be a real number, got {value!r}.")
    numeric = float(value)
    if not math.isfinite(numeric):
        raise ValueError(f"{field_name} must be finite, got {value!r}.")
    if minimum is not None and numeric < minimum:
        raise ValueError(f"{field_name} must be >= {minimum}, got {numeric}.")
    if maximum is not None and numeric > maximum:
        raise ValueError(f"{field_name} must be <= {maximum}, got {numeric}.")
    return numeric


def _validate_unique_str_list(
    values: Any,
    *,
    field_name: str,
    allow_duplicates: bool = False,
) -> list[str]:
    if not isinstance(values, list):
        raise ValueError(f"{field_name} must be a list of strings.")
    cleaned_items: list[str] = []
    seen: set[str] = set()
    for idx, raw in enumerate(values):
        item = _require_non_empty_str(raw, field_name=f"{field_name}[{idx}]")
        if not allow_duplicates and item in seen:
            raise ValueError(f"{field_name} contains duplicate entry '{item}'.")
        seen.add(item)
        cleaned_items.append(item)
    return cleaned_items


class ExpectedAnswerCharacteristics(BaseModel):
    """Structured expectations describing required facts and prohibited claims."""

    model_config = ConfigDict(extra="forbid")

    required_facts: list[str] = Field(default_factory=list)
    forbidden_claims: list[str] = Field(default_factory=list)
    notes: str | None = None

    @field_validator("required_facts", "forbidden_claims", mode="before")
    @classmethod
    def _validate_fact_lists(cls, value: Any, info: Any) -> list[str]:
        if value is None:
            raise ValueError(f"{info.field_name} must be a list of strings, not null.")
        return _validate_unique_str_list(value, field_name=info.field_name, allow_duplicates=False)

    @field_validator("notes", mode="before")
    @classmethod
    def _validate_notes(cls, value: Any) -> str | None:
        if value is None:
            return None
        return _require_non_empty_str(value, field_name="notes")


class ExpectedCitationRequirements(BaseModel):
    """Citation coverage expectations for a benchmark question."""

    model_config = ConfigDict(extra="forbid")

    min_citations: int = Field(default=0)
    required_video_ids: list[str] = Field(default_factory=list)
    required_citation_ids: list[str] = Field(default_factory=list)
    allow_empty_when_abstained: bool = True

    @field_validator("min_citations", mode="before")
    @classmethod
    def _validate_min_citations(cls, value: Any) -> int:
        return _require_strict_int(value, field_name="min_citations", minimum=0)

    @field_validator("required_video_ids", "required_citation_ids", mode="before")
    @classmethod
    def _validate_id_lists(cls, value: Any, info: Any) -> list[str]:
        if value is None:
            raise ValueError(f"{info.field_name} must be a list of strings, not null.")
        return _validate_unique_str_list(value, field_name=info.field_name, allow_duplicates=False)

    @field_validator("allow_empty_when_abstained", mode="before")
    @classmethod
    def _validate_allow_empty(cls, value: Any) -> bool:
        return _require_strict_bool(value, field_name="allow_empty_when_abstained")


class EvaluationExample(BaseModel):
    """Single reproducible benchmark example grounded in VIDSCOPE domain identifiers."""

    model_config = ConfigDict(extra="forbid")

    example_id: str
    question: str
    category: EvaluationCategory
    difficulty: DifficultyLevel
    dataset_version: str
    selected_video_ids: list[str] = Field(default_factory=list)
    relevant_segment_ids: list[int] = Field(default_factory=list)
    relevance_grades: dict[int, int] = Field(default_factory=dict)
    expected_answer_characteristics: ExpectedAnswerCharacteristics = Field(
        default_factory=ExpectedAnswerCharacteristics
    )
    expected_abstention: bool
    expected_citation_requirements: ExpectedCitationRequirements = Field(
        default_factory=ExpectedCitationRequirements
    )
    annotation_status: AnnotationStatus

    @field_validator("example_id", "question", mode="before")
    @classmethod
    def _validate_required_strings(cls, value: Any, info: Any) -> str:
        return _require_non_empty_str(value, field_name=info.field_name)

    @field_validator("dataset_version", mode="before")
    @classmethod
    def _validate_semver_version(cls, value: Any) -> str:
        return _require_semver(value, field_name="dataset_version")

    @field_validator("selected_video_ids", mode="before")
    @classmethod
    def _validate_selected_videos(cls, value: Any) -> list[str]:
        if value is None:
            raise ValueError("selected_video_ids must be a list of strings, not null.")
        return _validate_unique_str_list(
            value, field_name="selected_video_ids", allow_duplicates=False
        )

    @field_validator("relevant_segment_ids", mode="before")
    @classmethod
    def _validate_relevant_segments(cls, value: Any) -> list[int]:
        if not isinstance(value, list):
            raise ValueError("relevant_segment_ids must be a list of positive integers.")
        out: list[int] = []
        seen: set[int] = set()
        for idx, raw in enumerate(value):
            seg_id = _require_strict_int(
                raw, field_name=f"relevant_segment_ids[{idx}]", minimum=1
            )
            if seg_id in seen:
                raise ValueError(
                    f"relevant_segment_ids contains duplicate segment ID {seg_id}."
                )
            seen.add(seg_id)
            out.append(seg_id)
        return out

    @field_validator("relevance_grades", mode="before")
    @classmethod
    def _validate_relevance_grades(cls, value: Any) -> dict[int, int]:
        if not isinstance(value, dict):
            raise ValueError("relevance_grades must be a mapping of segment_id -> integer grade.")
        parsed: dict[int, int] = {}
        for raw_key, raw_grade in value.items():
            if isinstance(raw_key, str) and raw_key.strip().isdigit():
                seg_id = int(raw_key.strip())
                if seg_id < 1:
                    raise ValueError(
                        f"relevance_grades segment ID must be >= 1, got {raw_key!r}."
                    )
            else:
                seg_id = _require_strict_int(
                    raw_key, field_name="relevance_grades key", minimum=1
                )
            grade = _require_strict_int(
                raw_grade, field_name=f"relevance_grades[{seg_id}]", minimum=0
            )
            if seg_id in parsed:
                raise ValueError(f"Duplicate segment ID {seg_id} in relevance_grades.")
            parsed[seg_id] = grade
        return parsed

    @field_validator("expected_abstention", mode="before")
    @classmethod
    def _validate_expected_abstention(cls, value: Any) -> bool:
        return _require_strict_bool(value, field_name="expected_abstention")

    @model_validator(mode="after")
    def _validate_cross_field_consistency(self) -> "EvaluationExample":
        if self.relevance_grades:
            positive_graded = {seg_id for seg_id, grade in self.relevance_grades.items() if grade > 0}
            relevant_set = set(self.relevant_segment_ids)
            missing_from_relevant = sorted(positive_graded - relevant_set)
            if missing_from_relevant:
                raise ValueError(
                    "Segments with positive relevance_grades must appear in relevant_segment_ids; "
                    f"missing: {missing_from_relevant}."
                )
        return self


class EvaluationDataset(BaseModel):
    """Version-controlled evaluation dataset container."""

    model_config = ConfigDict(extra="forbid")

    dataset_id: str
    version: str
    description: str
    created_at: datetime
    examples: list[EvaluationExample]

    @field_validator("dataset_id", "description", mode="before")
    @classmethod
    def _validate_strings(cls, value: Any, info: Any) -> str:
        return _require_non_empty_str(value, field_name=info.field_name)

    @field_validator("version", mode="before")
    @classmethod
    def _validate_version(cls, value: Any) -> str:
        return _require_semver(value, field_name="version")

    @field_validator("created_at", mode="before")
    @classmethod
    def _validate_created_at(cls, value: Any) -> Any:
        if isinstance(value, (int, float, bool)):
            raise ValueError("created_at must be an ISO-8601 datetime string or datetime object.")
        if isinstance(value, str) and not value.strip():
            raise ValueError("created_at must not be empty.")
        return value

    @model_validator(mode="after")
    def _validate_examples_integrity(self) -> "EvaluationDataset":
        if not self.examples:
            raise ValueError("EvaluationDataset must contain at least one example.")

        seen_ids: set[str] = set()
        for ex in self.examples:
            if ex.example_id in seen_ids:
                raise ValueError(
                    f"Duplicate example_id '{ex.example_id}' in dataset '{self.dataset_id}'."
                )
            seen_ids.add(ex.example_id)
            if ex.dataset_version != self.version:
                raise ValueError(
                    f"Example '{ex.example_id}' has dataset_version '{ex.dataset_version}' "
                    f"which does not match dataset version '{self.version}'."
                )
        return self


class RetrievalResult(BaseModel):
    """Observed ordered retrieval output for one evaluation example."""

    model_config = ConfigDict(extra="forbid")

    example_id: str
    retrieval_method: RetrievalMethod
    retrieved_segment_ids: list[int] = Field(default_factory=list)
    relevance_scores: list[float] | dict[int, float] | None = None
    latency_ms: float | None = None

    @field_validator("example_id", mode="before")
    @classmethod
    def _validate_example_id(cls, value: Any) -> str:
        return _require_non_empty_str(value, field_name="example_id")

    @field_validator("retrieved_segment_ids", mode="before")
    @classmethod
    def _validate_retrieved_ids(cls, value: Any) -> list[int]:
        if not isinstance(value, list):
            raise ValueError("retrieved_segment_ids must be a list of positive integers.")
        return [
            _require_strict_int(raw, field_name=f"retrieved_segment_ids[{idx}]", minimum=1)
            for idx, raw in enumerate(value)
        ]

    @field_validator("relevance_scores", mode="before")
    @classmethod
    def _validate_relevance_scores(
        cls, value: Any
    ) -> list[float] | dict[int, float] | None:
        if value is None:
            return None
        if isinstance(value, list):
            return [
                _require_finite_float(item, field_name=f"relevance_scores[{idx}]")
                for idx, item in enumerate(value)
            ]
        if isinstance(value, dict):
            parsed: dict[int, float] = {}
            for raw_k, raw_v in value.items():
                if isinstance(raw_k, str) and raw_k.strip().isdigit():
                    seg_id = int(raw_k.strip())
                    if seg_id < 1:
                        raise ValueError("relevance_scores segment IDs must be >= 1.")
                else:
                    seg_id = _require_strict_int(
                        raw_k, field_name="relevance_scores key", minimum=1
                    )
                parsed[seg_id] = _require_finite_float(
                    raw_v, field_name=f"relevance_scores[{seg_id}]"
                )
            return parsed
        raise ValueError("relevance_scores must be a list of floats, dict[int, float], or None.")

    @field_validator("latency_ms", mode="before")
    @classmethod
    def _validate_latency_ms(cls, value: Any) -> float | None:
        if value is None:
            return None
        return _require_finite_float(value, field_name="latency_ms", minimum=0.0)

    @model_validator(mode="after")
    def _validate_score_alignment(self) -> "RetrievalResult":
        if isinstance(self.relevance_scores, list):
            if len(self.relevance_scores) != len(self.retrieved_segment_ids):
                raise ValueError(
                    "List relevance_scores length must match retrieved_segment_ids length."
                )
        return self


class MetricResult(BaseModel):
    """Structured summary of an evaluated metric across a benchmark subset."""

    model_config = ConfigDict(extra="forbid")

    metric_name: str
    value: float
    k: int | None = None
    evaluated_count: int
    skipped_count: int = 0
    metadata: dict[str, Any] = Field(default_factory=dict)

    @field_validator("metric_name", mode="before")
    @classmethod
    def _validate_metric_name(cls, value: Any) -> str:
        return _require_non_empty_str(value, field_name="metric_name")

    @field_validator("value", mode="before")
    @classmethod
    def _validate_value(cls, value: Any) -> float:
        return _require_finite_float(value, field_name="value")

    @field_validator("k", mode="before")
    @classmethod
    def _validate_k(cls, value: Any) -> int | None:
        if value is None:
            return None
        return _require_strict_int(value, field_name="k", minimum=1)

    @field_validator("evaluated_count", "skipped_count", mode="before")
    @classmethod
    def _validate_counts(cls, value: Any, info: Any) -> int:
        return _require_strict_int(value, field_name=info.field_name, minimum=0)


class CitationEvaluationResult(BaseModel):
    """Deterministic provenance and precision/recall/validity scores for predicted citations."""

    model_config = ConfigDict(extra="forbid")

    example_id: str
    expected_citation_ids: list[str]
    predicted_citation_ids: list[str]
    valid_citation_ids: list[str]
    invalid_citation_ids: list[str]
    missing_citation_ids: list[str]
    duplicate_citation_ids: list[str] = Field(default_factory=list)
    citation_precision: float
    citation_recall: float
    citation_validity: float

    @field_validator("example_id", mode="before")
    @classmethod
    def _validate_example_id(cls, value: Any) -> str:
        return _require_non_empty_str(value, field_name="example_id")

    @field_validator(
        "expected_citation_ids",
        "predicted_citation_ids",
        "valid_citation_ids",
        "invalid_citation_ids",
        "missing_citation_ids",
        "duplicate_citation_ids",
        mode="before",
    )
    @classmethod
    def _validate_citation_id_lists(cls, value: Any, info: Any) -> list[str]:
        if value is None:
            raise ValueError(f"{info.field_name} must be a list of strings, not null.")
        allow_dupes = info.field_name == "duplicate_citation_ids"
        return _validate_unique_str_list(
            value, field_name=info.field_name, allow_duplicates=allow_dupes
        )

    @field_validator(
        "citation_precision",
        "citation_recall",
        "citation_validity",
        mode="before",
    )
    @classmethod
    def _validate_unit_scores(cls, value: Any, info: Any) -> float:
        return _require_finite_float(
            value, field_name=info.field_name, minimum=0.0, maximum=1.0
        )


__all__ = [
    "AnnotationStatus",
    "CitationEvaluationResult",
    "DatasetLoadError",
    "DatasetValidationError",
    "DifficultyLevel",
    "EvaluationCategory",
    "EvaluationDataset",
    "EvaluationError",
    "EvaluationExample",
    "ExpectedAnswerCharacteristics",
    "ExpectedCitationRequirements",
    "MetricResult",
    "RetrievalMethod",
    "RetrievalResult",
]
