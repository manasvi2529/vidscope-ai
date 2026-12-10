"""Typed Pydantic v2 domain models for deterministic evaluation of VIDSCOPE AI."""

from __future__ import annotations

import math
import re
from datetime import datetime
from enum import Enum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from vidscope.answering.models import ContradictionLabel
from vidscope.core.exceptions import VidScopeError
from vidscope.knowledge.entity_resolution import normalize_surface_name
from vidscope.knowledge.models import ConfidenceLabel, NodeType, ProvenanceType

_SEMVER_RE = re.compile(
    r"^(0|[1-9]\d*)\.(0|[1-9]\d*)\.(0|[1-9]\d*)"
    r"(?:-[0-9A-Za-z-]+(?:\.[0-9A-Za-z-]+)*)?"
    r"(?:\+[0-9A-Za-z-]+(?:\.[0-9A-Za-z-]+)*)?$"
)
_RELATIONSHIP_TYPE_RE = re.compile(r"^[a-z][a-z0-9]*(?:_[a-z0-9]+)*$")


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


def _validate_unique_segment_ids(
    values: Any,
    *,
    field_name: str,
    require_non_empty: bool = False,
) -> list[int]:
    if not isinstance(values, list):
        raise ValueError(f"{field_name} must be a list of positive integers.")
    out: list[int] = []
    seen: set[int] = set()
    for idx, raw in enumerate(values):
        seg_id = _require_strict_int(raw, field_name=f"{field_name}[{idx}]", minimum=1)
        if seg_id in seen:
            raise ValueError(f"{field_name} contains duplicate segment ID {seg_id}.")
        seen.add(seg_id)
        out.append(seg_id)
    if require_non_empty and not out:
        raise ValueError(f"{field_name} must contain at least one positive integer segment ID.")
    return out


def _validate_relationship_type(value: Any) -> str:
    if not isinstance(value, str):
        raise ValueError("relationship_type must be a string.")
    if value != value.strip():
        raise ValueError(
            f"relationship_type must not contain leading/trailing whitespace, got {value!r}."
        )
    if not value:
        raise ValueError("relationship_type must not be empty.")
    if len(value) > 128:
        raise ValueError(
            f"relationship_type exceeds maximum length of 128 characters, got {len(value)}."
        )
    if not _RELATIONSHIP_TYPE_RE.match(value):
        raise ValueError(
            "relationship_type must use normalized production lowercase snake_case vocabulary "
            f"(e.g., 'uses', 'minimizes', 'defines', 'contrasts_with'), got {value!r}."
        )
    return value


def _validate_timestamp_range(value: Any) -> tuple[float, float] | None:
    if value is None:
        return None
    if not isinstance(value, (list, tuple)) or len(value) != 2:
        raise ValueError(
            "expected_timestamp_range_sec must be a 2-element [start_sec, end_sec] tuple or null."
        )
    start_sec = _require_finite_float(
        value[0], field_name="expected_timestamp_range_sec[0]", minimum=0.0
    )
    end_sec = _require_finite_float(
        value[1], field_name="expected_timestamp_range_sec[1]", minimum=0.0
    )
    if end_sec <= start_sec:
        raise ValueError(
            f"expected_timestamp_range_sec end ({end_sec}) must be strictly greater than start ({start_sec})."
        )
    return (start_sec, end_sec)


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
    expected_timestamp_range_sec: tuple[float, float] | None = None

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

    @field_validator("expected_timestamp_range_sec", mode="before")
    @classmethod
    def _validate_expected_timestamp_range(cls, value: Any) -> tuple[float, float] | None:
        return _validate_timestamp_range(value)


class ContradictionAnnotationSpec(BaseModel):
    """Strict typed ground-truth specification for candidate contradiction evaluation."""

    model_config = ConfigDict(extra="forbid")

    expected_label: ContradictionLabel
    claim_a_summary: str = ""
    claim_b_summary: str = ""
    segment_ids_a: list[int] = Field(default_factory=list)
    segment_ids_b: list[int] = Field(default_factory=list)
    video_ids_a: list[str] = Field(default_factory=list)
    video_ids_b: list[str] = Field(default_factory=list)
    require_cross_video: bool = True
    notes: str | None = None

    @field_validator("claim_a_summary", "claim_b_summary", mode="before")
    @classmethod
    def _validate_claim_summary_type(cls, value: Any, info: Any) -> str:
        if not isinstance(value, str):
            raise ValueError(f"{info.field_name} must be a string.")
        return value.strip()

    @field_validator("segment_ids_a", "segment_ids_b", mode="before")
    @classmethod
    def _validate_claim_segment_lists(cls, value: Any, info: Any) -> list[int]:
        return _validate_unique_segment_ids(value, field_name=info.field_name)

    @field_validator("video_ids_a", "video_ids_b", mode="before")
    @classmethod
    def _validate_claim_video_lists(cls, value: Any, info: Any) -> list[str]:
        if value is None:
            raise ValueError(f"{info.field_name} must be a list of strings, not null.")
        return _validate_unique_str_list(value, field_name=info.field_name, allow_duplicates=False)

    @field_validator("require_cross_video", mode="before")
    @classmethod
    def _validate_require_cross_video(cls, value: Any) -> bool:
        return _require_strict_bool(value, field_name="require_cross_video")

    @field_validator("notes", mode="before")
    @classmethod
    def _validate_notes(cls, value: Any) -> str | None:
        if value is None:
            return None
        return _require_non_empty_str(value, field_name="notes")

    @model_validator(mode="after")
    def _validate_pair_integrity(self) -> "ContradictionAnnotationSpec":
        if self.segment_ids_a and not self.video_ids_a:
            raise ValueError("video_ids_a must be provided when segment_ids_a is non-empty.")
        if self.segment_ids_b and not self.video_ids_b:
            raise ValueError("video_ids_b must be provided when segment_ids_b is non-empty.")
        if self.video_ids_a and not self.segment_ids_a:
            raise ValueError("segment_ids_a must be provided when video_ids_a is non-empty.")
        if self.video_ids_b and not self.segment_ids_b:
            raise ValueError("segment_ids_b must be provided when video_ids_b is non-empty.")

        if self.expected_label != ContradictionLabel.INSUFFICIENT_CONTEXT:
            if not self.claim_a_summary or not self.claim_b_summary:
                raise ValueError(
                    "claim_a_summary and claim_b_summary must be non-blank for "
                    f"label '{self.expected_label.value}'."
                )
            if not self.segment_ids_a or not self.segment_ids_b:
                raise ValueError(
                    "segment_ids_a and segment_ids_b must each reference at least one segment "
                    f"for label '{self.expected_label.value}'."
                )
            if set(self.segment_ids_a) == set(self.segment_ids_b) and len(self.segment_ids_a) == 1:
                raise ValueError(
                    "segment_ids_a and segment_ids_b must not reference only the exact same single segment."
                )
            if self.require_cross_video:
                combined_videos = set(self.video_ids_a) | set(self.video_ids_b)
                if len(combined_videos) < 2 or (
                    len(self.video_ids_a) == 1
                    and len(self.video_ids_b) == 1
                    and self.video_ids_a[0] == self.video_ids_b[0]
                ):
                    raise ValueError(
                        "require_cross_video=True requires distinct source video coverage between A and B."
                    )
        else:
            # Insufficient-context specs must not pose as contradictory paired assertions.
            if self.segment_ids_a and self.segment_ids_b and self.claim_a_summary and self.claim_b_summary:
                raise ValueError(
                    "Insufficient context labels must not encode complete two-sided paired claims."
                )
        return self


class KGEntityAnnotation(BaseModel):
    """Typed entity/concept expectation bound to production NodeType and ProvenanceType."""

    model_config = ConfigDict(extra="forbid")

    canonical_name: str
    node_type: NodeType
    accepted_aliases: list[str] = Field(default_factory=list)
    provenance_type: ProvenanceType
    supporting_segment_ids: list[int]

    @field_validator("canonical_name", mode="before")
    @classmethod
    def _validate_canonical_name(cls, value: Any) -> str:
        return _require_non_empty_str(value, field_name="canonical_name")

    @field_validator("accepted_aliases", mode="before")
    @classmethod
    def _validate_aliases(cls, value: Any) -> list[str]:
        if value is None:
            raise ValueError("accepted_aliases must be a list of strings, not null.")
        raw_list = _validate_unique_str_list(value, field_name="accepted_aliases", allow_duplicates=False)
        seen_norm: set[str] = set()
        for alias in raw_list:
            norm = normalize_surface_name(alias)
            if not norm or norm in seen_norm:
                raise ValueError(f"accepted_aliases contains duplicate normalized alias '{alias}'.")
            seen_norm.add(norm)
        return raw_list

    @field_validator("supporting_segment_ids", mode="before")
    @classmethod
    def _validate_supporting_segments(cls, value: Any) -> list[int]:
        return _validate_unique_segment_ids(
            value, field_name="supporting_segment_ids", require_non_empty=True
        )

    @model_validator(mode="after")
    def _validate_alias_distinct_from_canonical(self) -> "KGEntityAnnotation":
        canonical_key = normalize_surface_name(self.canonical_name)
        if not canonical_key:
            raise ValueError("canonical_name must contain alphanumeric characters.")
        for alias in self.accepted_aliases:
            if normalize_surface_name(alias) == canonical_key:
                raise ValueError(
                    f"accepted_aliases entry '{alias}' normalizes identically to canonical_name '{self.canonical_name}'."
                )
        return self


class KGRelationshipAnnotation(BaseModel):
    """Typed directed relationship specification aligned with ExtractedEdgeCandidate."""

    model_config = ConfigDict(extra="forbid")

    source_canonical_name: str
    source_type: NodeType
    relationship_type: str
    target_canonical_name: str
    target_type: NodeType
    provenance_type: ProvenanceType
    allowed_confidence_labels: list[ConfidenceLabel] = Field(default_factory=list)
    supporting_segment_ids: list[int] = Field(default_factory=list)

    @field_validator("source_canonical_name", "target_canonical_name", mode="before")
    @classmethod
    def _validate_endpoint_names(cls, value: Any, info: Any) -> str:
        return _require_non_empty_str(value, field_name=info.field_name)

    @field_validator("relationship_type", mode="before")
    @classmethod
    def _validate_rel_type(cls, value: Any) -> str:
        return _validate_relationship_type(value)

    @field_validator("allowed_confidence_labels", mode="after")
    @classmethod
    def _dedupe_validate_conf(cls, value: list[ConfidenceLabel]) -> list[ConfidenceLabel]:
        if len(set(value)) != len(value):
            raise ValueError("allowed_confidence_labels must not contain duplicates.")
        return value

    @field_validator("supporting_segment_ids", mode="before")
    @classmethod
    def _validate_supporting_segments(cls, value: Any) -> list[int]:
        return _validate_unique_segment_ids(value, field_name="supporting_segment_ids")

    @model_validator(mode="after")
    def _validate_relationship_integrity(self) -> "KGRelationshipAnnotation":
        src_key = normalize_surface_name(self.source_canonical_name)
        tgt_key = normalize_surface_name(self.target_canonical_name)
        if not src_key or not tgt_key:
            raise ValueError("source_canonical_name and target_canonical_name must normalize non-empty.")
        if src_key == tgt_key and self.source_type == self.target_type:
            raise ValueError("KGRelationshipAnnotation cannot represent a self-loop edge.")
        if self.provenance_type == ProvenanceType.MODEL_INFERRED and self.allowed_confidence_labels:
            if set(self.allowed_confidence_labels) != {ConfidenceLabel.INFERRED_ONLY}:
                raise ValueError(
                    "model_inferred relationships may only permit ConfidenceLabel.INFERRED_ONLY."
                )
        return self


class KGForbiddenMergeSpec(BaseModel):
    """Typed prohibition preventing unsafe canonical merging of distinct concepts."""

    model_config = ConfigDict(extra="forbid")

    name_a: str
    node_type_a: NodeType
    name_b: str
    node_type_b: NodeType

    @field_validator("name_a", "name_b", mode="before")
    @classmethod
    def _validate_names(cls, value: Any, info: Any) -> str:
        return _require_non_empty_str(value, field_name=info.field_name)

    @model_validator(mode="after")
    def _validate_distinct_endpoints(self) -> "KGForbiddenMergeSpec":
        key_a = normalize_surface_name(self.name_a)
        key_b = normalize_surface_name(self.name_b)
        if not key_a or not key_b:
            raise ValueError("Forbidden merge names must normalize to non-empty keys.")
        if key_a == key_b and self.node_type_a == self.node_type_b:
            raise ValueError("Forbidden merge cannot compare identical canonical key and node type.")
        return self


class KGAnnotationSpec(BaseModel):
    """Structured knowledge-graph gold annotations scoped to an evaluation example."""

    model_config = ConfigDict(extra="forbid")

    expected_entities: list[KGEntityAnnotation] = Field(default_factory=list)
    expected_relationships: list[KGRelationshipAnnotation] = Field(default_factory=list)
    forbidden_relationships: list[KGRelationshipAnnotation] = Field(default_factory=list)
    forbidden_merges: list[KGForbiddenMergeSpec] = Field(default_factory=list)

    @model_validator(mode="after")
    def _validate_kg_consistency(self) -> "KGAnnotationSpec":
        entity_keys: set[tuple[str, NodeType]] = set()
        for ent in self.expected_entities:
            key = (normalize_surface_name(ent.canonical_name), ent.node_type)
            if key in entity_keys:
                raise ValueError(
                    f"Duplicate entity '{ent.canonical_name}' ({ent.node_type.value}) in expected_entities."
                )
            entity_keys.add(key)

        seen_edges: set[tuple[str, NodeType, str, str, NodeType, ProvenanceType]] = set()
        for rel in self.expected_relationships:
            if not rel.supporting_segment_ids:
                raise ValueError(
                    f"expected_relationships entry '{rel.source_canonical_name} -> {rel.target_canonical_name}' "
                    "must reference at least one supporting_segment_id."
                )
            if not rel.allowed_confidence_labels:
                raise ValueError(
                    f"expected_relationships entry '{rel.source_canonical_name} -> {rel.target_canonical_name}' "
                    "must specify allowed_confidence_labels."
                )
            src_key = (normalize_surface_name(rel.source_canonical_name), rel.source_type)
            tgt_key = (normalize_surface_name(rel.target_canonical_name), rel.target_type)
            if src_key not in entity_keys:
                raise ValueError(
                    f"Relationship source '{rel.source_canonical_name}' ({rel.source_type.value}) "
                    "is not declared in expected_entities."
                )
            if tgt_key not in entity_keys:
                raise ValueError(
                    f"Relationship target '{rel.target_canonical_name}' ({rel.target_type.value}) "
                    "is not declared in expected_entities."
                )
            edge_sig = (
                src_key[0],
                src_key[1],
                rel.relationship_type,
                tgt_key[0],
                tgt_key[1],
                rel.provenance_type,
            )
            if edge_sig in seen_edges:
                raise ValueError(
                    f"Duplicate expected relationship: {rel.source_canonical_name} "
                    f"-[{rel.relationship_type}]-> {rel.target_canonical_name}."
                )
            seen_edges.add(edge_sig)

        return self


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
    contradiction_spec: ContradictionAnnotationSpec | None = None
    kg_spec: KGAnnotationSpec | None = None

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
        relevant_set = set(self.relevant_segment_ids)

        if self.relevance_grades:
            positive_graded = {seg_id for seg_id, grade in self.relevance_grades.items() if grade > 0}
            missing_from_relevant = sorted(positive_graded - relevant_set)
            if missing_from_relevant:
                raise ValueError(
                    "Segments with positive relevance_grades must appear in relevant_segment_ids; "
                    f"missing: {missing_from_relevant}."
                )

        if self.contradiction_spec is not None:
            spec = self.contradiction_spec
            missing_a = sorted(set(spec.segment_ids_a) - relevant_set)
            missing_b = sorted(set(spec.segment_ids_b) - relevant_set)
            if missing_a or missing_b:
                raise ValueError(
                    "contradiction_spec segment IDs must be included in relevant_segment_ids; "
                    f"missing A={missing_a}, B={missing_b}."
                )

            if self.selected_video_ids:
                selected_set = set(self.selected_video_ids)
                outside_videos = sorted(
                    (set(spec.video_ids_a) | set(spec.video_ids_b)) - selected_set
                )
                if outside_videos:
                    raise ValueError(
                        "contradiction_spec video IDs must belong to selected_video_ids; "
                        f"unexpected: {outside_videos}."
                    )

            if self.expected_abstention:
                if spec.expected_label != ContradictionLabel.INSUFFICIENT_CONTEXT:
                    raise ValueError(
                        "expected_abstention=True requires expected_label='Insufficient context' "
                        f"when contradiction_spec is present, got '{spec.expected_label.value}'."
                    )
                if (
                    spec.segment_ids_a
                    or spec.segment_ids_b
                    or spec.claim_a_summary
                    or spec.claim_b_summary
                ):
                    raise ValueError(
                        "expected_abstention=True must not coexist with paired claim evidence or summaries."
                    )
            elif spec.expected_label == ContradictionLabel.INSUFFICIENT_CONTEXT:
                if spec.segment_ids_a or spec.segment_ids_b:
                    raise ValueError(
                        "Insufficient context contradiction_spec must not attach paired claim_a/claim_b segment IDs."
                    )

        if self.kg_spec is not None:
            kg = self.kg_spec
            if self.expected_abstention and (kg.expected_entities or kg.expected_relationships):
                raise ValueError(
                    "expected_abstention=True must not coexist with expected KG entities or relationships."
                )

            for ent in kg.expected_entities:
                missing_ent = sorted(set(ent.supporting_segment_ids) - relevant_set)
                if missing_ent:
                    raise ValueError(
                        f"KG entity '{ent.canonical_name}' references supporting_segment_ids "
                        f"outside relevant_segment_ids: {missing_ent}."
                    )

            for rel in kg.expected_relationships + kg.forbidden_relationships:
                missing_rel = sorted(set(rel.supporting_segment_ids) - relevant_set)
                if missing_rel:
                    raise ValueError(
                        f"KG relationship '{rel.source_canonical_name} -[{rel.relationship_type}]-> "
                        f"{rel.target_canonical_name}' references supporting_segment_ids "
                        f"outside relevant_segment_ids: {missing_rel}."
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
    "ContradictionAnnotationSpec",
    "DatasetLoadError",
    "DatasetValidationError",
    "DifficultyLevel",
    "EvaluationCategory",
    "EvaluationDataset",
    "EvaluationError",
    "EvaluationExample",
    "ExpectedAnswerCharacteristics",
    "ExpectedCitationRequirements",
    "KGAnnotationSpec",
    "KGEntityAnnotation",
    "KGForbiddenMergeSpec",
    "KGRelationshipAnnotation",
    "MetricResult",
    "RetrievalMethod",
    "RetrievalResult",
]
