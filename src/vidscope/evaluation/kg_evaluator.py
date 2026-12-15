"""Deterministic offline evaluator for typed knowledge-graph extractions and resolution."""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Collection, Mapping, Sequence
from enum import Enum
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

from vidscope.evaluation.models import (
    AnnotationStatus,
    DifficultyLevel,
    EvaluationCategory,
    EvaluationDataset,
    EvaluationError,
    EvaluationExample,
    KGEntityAnnotation,
    KGRelationshipAnnotation,
    MetricResult,
)
from vidscope.knowledge.entity_resolution import normalize_surface_name
from vidscope.knowledge.models import (
    ConfidenceLabel,
    ExtractionBatchResult,
    KnowledgeEdgeDTO,
    KnowledgeNodeDTO,
    NodeType,
    ProvenanceType,
    ResolutionMergeRecord,
)


_PROVENANCE_PRECEDENCE: dict[ProvenanceType, int] = {
    ProvenanceType.EXPLICIT: 0,
    ProvenanceType.PARAPHRASED: 1,
    ProvenanceType.MODEL_INFERRED: 2,
}


class KGSkipReason(str, Enum):
    """Explicit exclusion reasons for knowledge-graph evaluation batches."""

    PENDING_ANNOTATION = "pending_annotation"
    MISSING_KG_SPEC = "missing_kg_spec"
    MISSING_PREDICTION = "missing_prediction"


class KGPredictedEntity(BaseModel):
    """Predicted canonical/extracted entity with surface forms and segment provenance."""

    model_config = ConfigDict(extra="forbid")

    canonical_name: str
    node_type: NodeType
    surface_forms: list[str] = Field(default_factory=list)
    provenance_type: ProvenanceType = ProvenanceType.PARAPHRASED
    supporting_segment_ids: list[int] = Field(default_factory=list)
    video_ids: list[str] = Field(default_factory=list)
    workspace_id: str | None = None

    @field_validator("canonical_name", mode="before")
    @classmethod
    def _validate_name(cls, value: Any) -> str:
        if not isinstance(value, str) or not value.strip():
            raise ValueError("canonical_name must be a non-empty string.")
        return value.strip()

    @field_validator("supporting_segment_ids", mode="before")
    @classmethod
    def _validate_segs(cls, value: Any) -> list[int]:
        if not isinstance(value, list):
            raise ValueError("supporting_segment_ids must be a list of positive integers.")
        out: list[int] = []
        for idx, raw in enumerate(value):
            if isinstance(raw, bool) or not isinstance(raw, int) or raw < 1:
                raise ValueError(f"supporting_segment_ids[{idx}] must be >= 1, got {raw!r}.")
            out.append(raw)
        return out


class KGPredictedRelationship(BaseModel):
    """Predicted directed relationship with confidence, provenance, and segment evidence."""

    model_config = ConfigDict(extra="forbid")

    source_canonical_name: str
    source_type: NodeType
    relationship_type: str
    target_canonical_name: str
    target_type: NodeType
    provenance_type: ProvenanceType = ProvenanceType.PARAPHRASED
    confidence_label: ConfidenceLabel = ConfidenceLabel.MEDIUM
    supporting_segment_ids: list[int] = Field(default_factory=list)
    video_ids: list[str] = Field(default_factory=list)
    workspace_id: str | None = None

    @field_validator("source_canonical_name", "target_canonical_name", "relationship_type", mode="before")
    @classmethod
    def _validate_strings(cls, value: Any, info: Any) -> str:
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"{info.field_name} must be a non-empty string.")
        cleaned = value.strip()
        if info.field_name == "relationship_type":
            return cleaned.lower().replace(" ", "_")
        return cleaned

    @field_validator("supporting_segment_ids", mode="before")
    @classmethod
    def _validate_segs(cls, value: Any) -> list[int]:
        if not isinstance(value, list):
            raise ValueError("supporting_segment_ids must be a list of positive integers.")
        out: list[int] = []
        for idx, raw in enumerate(value):
            if isinstance(raw, bool) or not isinstance(raw, int) or raw < 1:
                raise ValueError(f"supporting_segment_ids[{idx}] must be >= 1, got {raw!r}.")
            out.append(raw)
        return out


class KGPrediction(BaseModel):
    """Normalized KG extraction/graph output for deterministic offline evaluation."""

    model_config = ConfigDict(extra="forbid")

    example_id: str
    entities: list[KGPredictedEntity] = Field(default_factory=list)
    relationships: list[KGPredictedRelationship] = Field(default_factory=list)
    merge_decisions: list[dict[str, Any]] = Field(default_factory=list)
    valid_segment_ids: list[int] | None = None
    workspace_id: str | None = None
    model_name: str | None = None
    latency_ms: float | None = None
    error_category: str | None = None

    @field_validator("example_id", mode="before")
    @classmethod
    def _validate_example_id(cls, value: Any) -> str:
        if not isinstance(value, str) or not value.strip():
            raise ValueError("example_id must be a non-empty string.")
        return value.strip()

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
            raise ValueError(f"latency_ms must be finite non-negative float, got {value!r}.")
        num = float(value)
        if not math.isfinite(num) or num < 0.0:
            raise ValueError(f"latency_ms must be finite and >= 0, got {value!r}.")
        return num


class KGSkippedRecord(BaseModel):
    """Audit record for examples excluded from KG evaluation."""

    model_config = ConfigDict(extra="forbid")

    example_id: str
    category: EvaluationCategory
    annotation_status: AnnotationStatus
    reason: KGSkipReason
    detail: str


class KGExampleEvaluation(BaseModel):
    """Per-example evaluation breakdown for KG entity, relationship, and provenance fidelity."""

    model_config = ConfigDict(extra="forbid")

    example_id: str
    category: EvaluationCategory
    difficulty: DifficultyLevel
    expected_entity_count: int
    predicted_entity_count: int
    matched_entity_count: int
    alias_matched_entity_count: int
    entity_precision: float
    entity_recall: float
    entity_f1: float
    expected_relationship_count: int
    predicted_relationship_count: int
    matched_relationship_count: int
    relationship_precision: float | None = None
    relationship_recall: float | None = None
    relationship_f1: float | None = None
    direction_error_count: int
    type_mismatch_count: int
    forbidden_merge_violations: list[str]
    forbidden_relationship_violations: list[str]
    inferred_confidence_violations: list[str]
    inferred_as_explicit_errors: list[str]
    provenance_checked_count: int
    provenance_exact_matches: int
    provenance_accuracy: float
    invalid_segment_ids: list[int]
    ungrounded_prediction_count: int
    supporting_segment_overlap_rate: float
    generation_failed: bool = False
    model_name: str | None = None
    latency_ms: float | None = None


class KGEvaluationReport(BaseModel):
    """Aggregate deterministic knowledge-graph evaluation report."""

    model_config = ConfigDict(extra="forbid")

    dataset_id: str
    dataset_version: str
    total_examples: int
    evaluated_count: int
    skipped_count: int
    skipped_by_reason: dict[str, int]
    example_results: list[KGExampleEvaluation]
    skipped_examples: list[KGSkippedRecord]
    aggregate_metrics: dict[str, MetricResult]
    is_offline_evaluation: bool = True
    notes: list[str] = Field(default_factory=list)


def _normalize_optional_ws(workspace_id: str | None) -> str | None:
    if workspace_id is None:
        return None
    if not isinstance(workspace_id, str) or not workspace_id.strip():
        raise EvaluationError("workspace_id must be a non-empty string when provided.")
    return workspace_id.strip()


def kg_prediction_from_extraction_batch(
    example_id: str,
    batch: ExtractionBatchResult,
    *,
    workspace_id: str | None = None,
    model_name: str | None = None,
    latency_ms: float | None = None,
) -> KGPrediction:
    """Adapt Day 4 ``ExtractionBatchResult`` into ``KGPrediction`` preserving provenance."""
    if not isinstance(batch, ExtractionBatchResult):
        raise EvaluationError(
            f"Malformed ExtractionBatchResult for '{example_id}': got {type(batch).__name__}."
        )
    ws_clean = _normalize_optional_ws(workspace_id)

    entities = [
        KGPredictedEntity(
            canonical_name=node.surface_name,
            node_type=node.node_type,
            surface_forms=[node.surface_name],
            provenance_type=node.evidence.evidence_type,
            supporting_segment_ids=[node.evidence.segment_id],
            video_ids=[node.evidence.video_id],
            workspace_id=node.evidence.workspace_id,
        )
        for node in batch.nodes
    ]
    relationships = [
        KGPredictedRelationship(
            source_canonical_name=edge.source_name,
            source_type=edge.source_type,
            relationship_type=edge.relationship_type,
            target_canonical_name=edge.target_name,
            target_type=edge.target_type,
            provenance_type=edge.extraction_method,
            confidence_label=edge.confidence_label,
            supporting_segment_ids=[edge.evidence.segment_id],
            video_ids=[edge.evidence.video_id],
            workspace_id=edge.evidence.workspace_id,
        )
        for edge in batch.edges
    ]

    return KGPrediction(
        example_id=example_id,
        entities=entities,
        relationships=relationships,
        valid_segment_ids=list(batch.processed_segment_ids) if batch.processed_segment_ids else None,
        workspace_id=ws_clean,
        model_name=model_name,
        latency_ms=latency_ms,
        error_category=batch.error_category,
    )


def kg_prediction_from_graph_dtos(
    example_id: str,
    nodes: Sequence[KnowledgeNodeDTO],
    edges: Sequence[KnowledgeEdgeDTO],
    *,
    workspace_id: str | None = None,
    merge_decisions: Sequence[ResolutionMergeRecord] = (),
    valid_segment_ids: Collection[int] | None = None,
    latency_ms: float | None = None,
) -> KGPrediction:
    """Adapt persisted Day 4 ``KnowledgeNodeDTO`` / ``KnowledgeEdgeDTO`` lists to ``KGPrediction``."""
    ws_clean = _normalize_optional_ws(workspace_id)

    entities: list[KGPredictedEntity] = []
    for node in nodes:
        seg_ids = sorted({ev.segment_id for ev in node.evidence})
        vid_ids = list(
            dict.fromkeys(list(node.supporting_video_ids) + [ev.video_id for ev in node.evidence])
        )
        prov = (
            min(
                (ev.evidence_type for ev in node.evidence),
                key=lambda p: _PROVENANCE_PRECEDENCE.get(p, 99),
            )
            if node.evidence
            else ProvenanceType.PARAPHRASED
        )
        entities.append(
            KGPredictedEntity(
                canonical_name=node.canonical_name,
                node_type=node.node_type,
                surface_forms=list(node.surface_forms) or [node.canonical_name],
                provenance_type=prov,
                supporting_segment_ids=seg_ids,
                video_ids=vid_ids,
                workspace_id=node.workspace_id,
            )
        )

    relationships: list[KGPredictedRelationship] = []
    for edge in edges:
        seg_ids = sorted({ev.segment_id for ev in edge.evidence})
        vid_ids = list(dict.fromkeys([ev.video_id for ev in edge.evidence]))
        relationships.append(
            KGPredictedRelationship(
                source_canonical_name=edge.source_name,
                source_type=edge.source_type,
                relationship_type=edge.relationship_type,
                target_canonical_name=edge.target_name,
                target_type=edge.target_type,
                provenance_type=edge.extraction_method,
                confidence_label=edge.confidence_label,
                supporting_segment_ids=seg_ids,
                video_ids=vid_ids,
                workspace_id=edge.workspace_id,
            )
        )

    merges = [
        {
            "surface_name": m.surface_name,
            "canonical_name": m.canonical_name,
            "node_type": m.node_type.value,
            "merged_into_existing": m.merged_into_existing,
        }
        for m in merge_decisions
    ]
    return KGPrediction(
        example_id=example_id,
        entities=entities,
        relationships=relationships,
        merge_decisions=merges,
        valid_segment_ids=sorted(set(valid_segment_ids)) if valid_segment_ids is not None else None,
        workspace_id=ws_clean,
        latency_ms=latency_ms,
    )


def _compute_prf(tp: int, predicted_total: int, gold_total: int) -> tuple[float, float, float]:
    prec = (tp / predicted_total) if predicted_total > 0 else (1.0 if gold_total == 0 else 0.0)
    rec = (tp / gold_total) if gold_total > 0 else 1.0
    f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0.0 else 0.0
    return prec, rec, f1


class KGEvaluator:
    """Deterministic evaluator for entities, aliases, merges, relationships, and provenance."""

    @staticmethod
    def _coerce_prediction(
        example: EvaluationExample,
        raw_prediction: KGPrediction | ExtractionBatchResult,
        *,
        workspace_id: str | None,
    ) -> KGPrediction:
        expected_ws = _normalize_optional_ws(workspace_id)
        if isinstance(raw_prediction, ExtractionBatchResult):
            pred = kg_prediction_from_extraction_batch(
                example.example_id,
                raw_prediction,
                workspace_id=expected_ws,
            )
        elif isinstance(raw_prediction, KGPrediction):
            pred = raw_prediction
        else:
            raise EvaluationError(
                f"Unsupported KG prediction type for '{example.example_id}': "
                f"{type(raw_prediction).__name__}."
            )

        if pred.example_id != example.example_id:
            raise EvaluationError(
                f"Mismatched KGPrediction example_id '{pred.example_id}' for '{example.example_id}'."
            )

        pred_ws = _normalize_optional_ws(pred.workspace_id)
        if expected_ws is not None and pred_ws is not None and pred_ws != expected_ws:
            raise EvaluationError(
                f"Workspace isolation violation in KGPrediction '{example.example_id}': "
                f"got '{pred_ws}', expected '{expected_ws}'."
            )

        effective_ws = expected_ws or pred_ws
        allowed_videos = set(example.selected_video_ids)

        for ent in pred.entities:
            ent_ws = _normalize_optional_ws(ent.workspace_id)
            if effective_ws is not None and ent_ws is not None and ent_ws != effective_ws:
                raise EvaluationError(
                    f"Workspace isolation violation in entity '{ent.canonical_name}': "
                    f"got '{ent_ws}', expected '{effective_ws}'."
                )
            if allowed_videos and ent.video_ids:
                foreign = sorted(set(ent.video_ids) - allowed_videos)
                if foreign:
                    raise EvaluationError(
                        f"Video filter violation in entity '{ent.canonical_name}': "
                        f"{foreign} outside selected_video_ids={sorted(allowed_videos)}."
                    )

        for rel in pred.relationships:
            rel_ws = _normalize_optional_ws(rel.workspace_id)
            if effective_ws is not None and rel_ws is not None and rel_ws != effective_ws:
                raise EvaluationError(
                    f"Workspace isolation violation in relationship "
                    f"'{rel.source_canonical_name} -> {rel.target_canonical_name}': "
                    f"got '{rel_ws}', expected '{effective_ws}'."
                )
            if allowed_videos and rel.video_ids:
                foreign = sorted(set(rel.video_ids) - allowed_videos)
                if foreign:
                    raise EvaluationError(
                        f"Video filter violation in relationship "
                        f"'{rel.source_canonical_name} -> {rel.target_canonical_name}': "
                        f"{foreign} outside selected_video_ids={sorted(allowed_videos)}."
                    )

        return pred

    @staticmethod
    def _entity_accepted_keys(ent: KGEntityAnnotation) -> tuple[str, set[str]]:
        canonical_key = normalize_surface_name(ent.canonical_name)
        alias_keys = {normalize_surface_name(alias) for alias in ent.accepted_aliases}
        return canonical_key, alias_keys

    @staticmethod
    def _endpoint_accepted_keys(
        name: str,
        node_type: NodeType,
        expected_entities: Sequence[KGEntityAnnotation],
    ) -> set[str]:
        keys = {normalize_surface_name(name)}
        target_key = normalize_surface_name(name)
        for ent in expected_entities:
            if ent.node_type != node_type:
                continue
            can_key = normalize_surface_name(ent.canonical_name)
            alias_keys = {normalize_surface_name(a) for a in ent.accepted_aliases}
            if target_key == can_key or target_key in alias_keys:
                keys.add(can_key)
                keys.update(alias_keys)
        return keys

    def evaluate_example(
        self,
        example: EvaluationExample,
        prediction: KGPrediction | ExtractionBatchResult,
        *,
        workspace_id: str | None = None,
        valid_segment_universe: Collection[int] | None = None,
        allow_pending: bool = False,
    ) -> KGExampleEvaluation:
        """Evaluate a single KG prediction deterministically against typed ``KGAnnotationSpec``."""
        if not allow_pending and example.annotation_status == AnnotationStatus.NEEDS_ANNOTATION:
            raise EvaluationError(
                f"Example '{example.example_id}' has annotation_status='needs_annotation' "
                "and cannot be evaluated as verified gold ground truth."
            )
        spec = example.kg_spec
        if spec is None:
            raise EvaluationError(
                f"Example '{example.example_id}' does not define kg_spec."
            )

        pred = self._coerce_prediction(example, prediction, workspace_id=workspace_id)
        failed = pred.error_category is not None

        # Effective valid segment universe (caller universe > prediction universe > None)
        valid_seg_set: set[int] | None = None
        if valid_segment_universe is not None:
            valid_seg_set = set(valid_segment_universe)
        elif pred.valid_segment_ids is not None:
            valid_seg_set = set(pred.valid_segment_ids)

        # Deduplicate predicted entities cleanly by (normalized_key, node_type)
        deduped_pred_entities: list[KGPredictedEntity] = []
        seen_pred_ent_keys: set[tuple[str, NodeType]] = set()
        for ent in pred.entities:
            key = (normalize_surface_name(ent.canonical_name), ent.node_type)
            if not key[0]:
                continue
            if key in seen_pred_ent_keys:
                continue
            seen_pred_ent_keys.add(key)
            deduped_pred_entities.append(ent)

        # 1. Entity matching (must match NodeType + canonical/alias AND not violate entity-name semantic distinction)
        matched_pred_ent_indices: set[int] = set()
        matched_entities = 0
        alias_matched_entities = 0
        prov_checked = 0
        prov_exact = 0
        overlap_scores: list[float] = []
        invalid_seg_ids: set[int] = set()
        ungrounded_count = 0

        for ent in deduped_pred_entities:
            if not ent.supporting_segment_ids:
                ungrounded_count += 1
            elif valid_seg_set is not None:
                invalid_seg_ids.update(s for s in ent.supporting_segment_ids if s not in valid_seg_set)

        for exp_ent in spec.expected_entities:
            exp_can_key, exp_alias_keys = self._entity_accepted_keys(exp_ent)
            best_idx: int | None = None
            used_alias = False
            for idx, pred_ent in enumerate(deduped_pred_entities):
                if idx in matched_pred_ent_indices:
                    continue
                if pred_ent.node_type != exp_ent.node_type:
                    continue
                pred_can_key = normalize_surface_name(pred_ent.canonical_name)
                pred_surface_keys = {
                    normalize_surface_name(sf) for sf in pred_ent.surface_forms if sf and sf.strip()
                }
                if pred_can_key == exp_can_key:
                    best_idx = idx
                    used_alias = bool(pred_surface_keys & exp_alias_keys)
                    break
                if pred_can_key in exp_alias_keys or (pred_surface_keys & {exp_can_key}):
                    best_idx = idx
                    used_alias = True
                    break

            if best_idx is not None:
                matched_pred_ent_indices.add(best_idx)
                matched_entities += 1
                if used_alias:
                    alias_matched_entities += 1

                matched_pred = deduped_pred_entities[best_idx]
                prov_checked += 1
                if matched_pred.provenance_type == exp_ent.provenance_type:
                    prov_exact += 1
                exp_segs = set(exp_ent.supporting_segment_ids)
                pred_segs = set(matched_pred.supporting_segment_ids)
                if valid_seg_set is not None:
                    pred_segs = pred_segs & valid_seg_set
                if exp_segs:
                    overlap_scores.append(len(exp_segs & pred_segs) / len(exp_segs))

        ent_prec, ent_rec, ent_f1 = _compute_prf(
            matched_entities, len(deduped_pred_entities), len(spec.expected_entities)
        )

        # 2. Forbidden entity merges
        merge_violations: list[str] = []
        for forb_merge in spec.forbidden_merges:
            key_a = normalize_surface_name(forb_merge.name_a)
            key_b = normalize_surface_name(forb_merge.name_b)
            allowed_merge_types = {forb_merge.node_type_a, forb_merge.node_type_b}
            allowed_merge_type_values = {t.value for t in allowed_merge_types}
            # Detect via entity surface forms collapsed into one node OR explicit merge_decisions
            for pred_ent in pred.entities:
                if pred_ent.node_type not in allowed_merge_types:
                    continue
                all_keys = {normalize_surface_name(pred_ent.canonical_name)} | {
                    normalize_surface_name(sf) for sf in pred_ent.surface_forms if sf
                }
                if key_a in all_keys and key_b in all_keys:
                    merge_violations.append(
                        f"Forbidden merge: '{forb_merge.name_a}' and '{forb_merge.name_b}' "
                        f"collapsed into entity '{pred_ent.canonical_name}'."
                    )
                    break
            else:
                for dec in pred.merge_decisions:
                    if not isinstance(dec, dict) or not dec.get("merged_into_existing", False):
                        continue
                    dec_type = dec.get("node_type")
                    if dec_type is not None and str(dec_type) not in allowed_merge_type_values:
                        continue
                    s_key = normalize_surface_name(str(dec.get("surface_name", "")))
                    c_key = normalize_surface_name(str(dec.get("canonical_name", "")))
                    if {s_key, c_key} == {key_a, key_b}:
                        merge_violations.append(
                            f"Forbidden merge decision merged '{forb_merge.name_a}' and '{forb_merge.name_b}'."
                        )
                        break

        # 3. Relationships: deduplication, TP/direction/type/provenance/confidence/forbidden checks
        deduped_pred_rels: list[KGPredictedRelationship] = []
        seen_pred_rel_keys: set[tuple[str, NodeType, str, str, NodeType]] = set()
        for rel in pred.relationships:
            rkey = (
                normalize_surface_name(rel.source_canonical_name),
                rel.source_type,
                rel.relationship_type,
                normalize_surface_name(rel.target_canonical_name),
                rel.target_type,
            )
            if rkey in seen_pred_rel_keys:
                continue
            seen_pred_rel_keys.add(rkey)
            deduped_pred_rels.append(rel)

        inferred_conf_violations: list[str] = []
        for rel in deduped_pred_rels:
            if not rel.supporting_segment_ids:
                ungrounded_count += 1
            elif valid_seg_set is not None:
                invalid_seg_ids.update(s for s in rel.supporting_segment_ids if s not in valid_seg_set)

            if (
                rel.provenance_type == ProvenanceType.MODEL_INFERRED
                and rel.confidence_label != ConfidenceLabel.INFERRED_ONLY
            ):
                inferred_conf_violations.append(
                    f"{rel.source_canonical_name} -[{rel.relationship_type}]-> {rel.target_canonical_name} "
                    f"has provenance='model_inferred' with invalid confidence '{rel.confidence_label.value}' "
                    "(expected 'inferred_only')."
                )

        matched_pred_rel_indices: set[int] = set()
        recorded_mismatch_indices: set[int] = set()
        matched_rels = 0
        direction_errors = 0
        type_mismatch_errors = 0
        inferred_as_explicit: list[str] = []

        for exp_rel in spec.expected_relationships:
            src_keys = self._endpoint_accepted_keys(
                exp_rel.source_canonical_name, exp_rel.source_type, spec.expected_entities
            )
            tgt_keys = self._endpoint_accepted_keys(
                exp_rel.target_canonical_name, exp_rel.target_type, spec.expected_entities
            )
            best_rel_idx: int | None = None
            candidate_reverse_idx: int | None = None
            candidate_type_mismatch_idx: int | None = None

            for idx, pred_rel in enumerate(deduped_pred_rels):
                if idx in matched_pred_rel_indices:
                    continue
                psrc = normalize_surface_name(pred_rel.source_canonical_name)
                ptgt = normalize_surface_name(pred_rel.target_canonical_name)

                forward_match = (
                    psrc in src_keys
                    and pred_rel.source_type == exp_rel.source_type
                    and ptgt in tgt_keys
                    and pred_rel.target_type == exp_rel.target_type
                )
                reverse_match = (
                    psrc in tgt_keys
                    and pred_rel.source_type == exp_rel.target_type
                    and ptgt in src_keys
                    and pred_rel.target_type == exp_rel.source_type
                )

                if forward_match and pred_rel.relationship_type == exp_rel.relationship_type:
                    best_rel_idx = idx
                    break
                if (
                    reverse_match
                    and pred_rel.relationship_type == exp_rel.relationship_type
                    and candidate_reverse_idx is None
                    and idx not in recorded_mismatch_indices
                ):
                    candidate_reverse_idx = idx
                elif (
                    forward_match
                    and pred_rel.relationship_type != exp_rel.relationship_type
                    and candidate_type_mismatch_idx is None
                    and idx not in recorded_mismatch_indices
                ):
                    candidate_type_mismatch_idx = idx

            if best_rel_idx is None:
                if candidate_reverse_idx is not None:
                    direction_errors += 1
                    recorded_mismatch_indices.add(candidate_reverse_idx)
                elif candidate_type_mismatch_idx is not None:
                    type_mismatch_errors += 1
                    recorded_mismatch_indices.add(candidate_type_mismatch_idx)

            if best_rel_idx is not None:
                matched_pred_rel_indices.add(best_rel_idx)
                matched_rels += 1
                matched_pred_rel = deduped_pred_rels[best_rel_idx]

                prov_checked += 1
                if matched_pred_rel.provenance_type == exp_rel.provenance_type:
                    prov_exact += 1
                if (
                    exp_rel.provenance_type == ProvenanceType.MODEL_INFERRED
                    and matched_pred_rel.provenance_type == ProvenanceType.EXPLICIT
                ):
                    inferred_as_explicit.append(
                        f"{exp_rel.source_canonical_name} -[{exp_rel.relationship_type}]-> "
                        f"{exp_rel.target_canonical_name} labeled 'explicit' despite model_inferred gold."
                    )
                if (
                    exp_rel.allowed_confidence_labels
                    and matched_pred_rel.confidence_label not in exp_rel.allowed_confidence_labels
                ):
                    msg = (
                        f"{matched_pred_rel.source_canonical_name} -[{matched_pred_rel.relationship_type}]-> "
                        f"{matched_pred_rel.target_canonical_name} used confidence "
                        f"'{matched_pred_rel.confidence_label.value}', expected one of "
                        f"{[c.value for c in exp_rel.allowed_confidence_labels]}."
                    )
                    if msg not in inferred_conf_violations:
                        inferred_conf_violations.append(msg)

                exp_rsegs = set(exp_rel.supporting_segment_ids)
                pred_rsegs = set(matched_pred_rel.supporting_segment_ids)
                if valid_seg_set is not None:
                    pred_rsegs = pred_rsegs & valid_seg_set
                if exp_rsegs:
                    overlap_scores.append(len(exp_rsegs & pred_rsegs) / len(exp_rsegs))

        # 4. Forbidden relationships check
        forb_rel_violations: list[str] = []
        for forb_rel in spec.forbidden_relationships:
            fsrc = self._endpoint_accepted_keys(
                forb_rel.source_canonical_name, forb_rel.source_type, spec.expected_entities
            )
            ftgt = self._endpoint_accepted_keys(
                forb_rel.target_canonical_name, forb_rel.target_type, spec.expected_entities
            )
            for pred_rel in deduped_pred_rels:
                psrc = normalize_surface_name(pred_rel.source_canonical_name)
                ptgt = normalize_surface_name(pred_rel.target_canonical_name)
                if (
                    psrc in fsrc
                    and pred_rel.source_type == forb_rel.source_type
                    and ptgt in ftgt
                    and pred_rel.target_type == forb_rel.target_type
                    and pred_rel.relationship_type == forb_rel.relationship_type
                ):
                    if (
                        not forb_rel.allowed_confidence_labels
                        or pred_rel.provenance_type == forb_rel.provenance_type
                        or pred_rel.confidence_label in forb_rel.allowed_confidence_labels
                    ):
                        forb_rel_violations.append(
                            f"Forbidden relationship emitted: {pred_rel.source_canonical_name} "
                            f"-[{pred_rel.relationship_type}]-> {pred_rel.target_canonical_name} "
                            f"({pred_rel.provenance_type.value}, {pred_rel.confidence_label.value})."
                        )

        if spec.expected_relationships:
            rel_prec, rel_rec, rel_f1 = _compute_prf(
                matched_rels, len(deduped_pred_rels), len(spec.expected_relationships)
            )
        else:
            rel_prec = (0.0 if deduped_pred_rels else 1.0)
            rel_rec = None
            rel_f1 = None

        prov_accuracy = (prov_exact / prov_checked) if prov_checked > 0 else 0.0
        seg_overlap = (sum(overlap_scores) / len(overlap_scores)) if overlap_scores else 0.0

        return KGExampleEvaluation(
            example_id=example.example_id,
            category=example.category,
            difficulty=example.difficulty,
            expected_entity_count=len(spec.expected_entities),
            predicted_entity_count=len(deduped_pred_entities),
            matched_entity_count=matched_entities,
            alias_matched_entity_count=alias_matched_entities,
            entity_precision=ent_prec,
            entity_recall=ent_rec,
            entity_f1=ent_f1,
            expected_relationship_count=len(spec.expected_relationships),
            predicted_relationship_count=len(deduped_pred_rels),
            matched_relationship_count=matched_rels,
            relationship_precision=rel_prec,
            relationship_recall=rel_rec,
            relationship_f1=rel_f1,
            direction_error_count=direction_errors,
            type_mismatch_count=type_mismatch_errors,
            forbidden_merge_violations=merge_violations,
            forbidden_relationship_violations=forb_rel_violations,
            inferred_confidence_violations=inferred_conf_violations,
            inferred_as_explicit_errors=inferred_as_explicit,
            provenance_checked_count=prov_checked,
            provenance_exact_matches=prov_exact,
            provenance_accuracy=prov_accuracy,
            invalid_segment_ids=sorted(invalid_seg_ids),
            ungrounded_prediction_count=ungrounded_count,
            supporting_segment_overlap_rate=seg_overlap,
            generation_failed=failed,
            model_name=pred.model_name,
            latency_ms=pred.latency_ms,
        )

    def evaluate_dataset(
        self,
        dataset: EvaluationDataset,
        predictions: (
            Sequence[KGPrediction]
            | Mapping[str, KGPrediction | ExtractionBatchResult]
        ),
        *,
        workspace_id: str | None = None,
        valid_segment_universe: Collection[int] | None = None,
        missing_prediction_policy: Literal["raise", "skip"] = "raise",
    ) -> KGEvaluationReport:
        """Evaluate all verified KG examples deterministically and compute macro/micro metrics."""
        expected_ws = _normalize_optional_ws(workspace_id)
        if missing_prediction_policy not in ("raise", "skip"):
            raise EvaluationError(
                f"Invalid missing_prediction_policy '{missing_prediction_policy}'; expected 'raise' or 'skip'."
            )

        by_id = {ex.example_id: ex for ex in dataset.examples}
        raw_by_id: dict[str, KGPrediction | ExtractionBatchResult] = {}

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
                if not isinstance(pred, KGPrediction):
                    raise EvaluationError(
                        f"Sequence entries must be KGPrediction, got {type(pred).__name__}."
                    )
                if pred.example_id in raw_by_id:
                    raise EvaluationError(f"Duplicate KGPrediction '{pred.example_id}'.")
                if pred.example_id not in by_id:
                    raise EvaluationError(f"Prediction references unknown example_id '{pred.example_id}'.")
                raw_by_id[pred.example_id] = pred
        else:
            raise EvaluationError(
                f"predictions must be Sequence[KGPrediction] or Mapping, got {type(predictions).__name__}."
            )

        evaluated: list[KGExampleEvaluation] = []
        skipped: list[KGSkippedRecord] = []
        missing_ids: list[str] = []

        for ex in dataset.examples:
            raw_pred = raw_by_id.get(ex.example_id)
            if ex.annotation_status == AnnotationStatus.NEEDS_ANNOTATION:
                if raw_pred is not None:
                    self._coerce_prediction(ex, raw_pred, workspace_id=expected_ws)
                skipped.append(
                    KGSkippedRecord(
                        example_id=ex.example_id,
                        category=ex.category,
                        annotation_status=ex.annotation_status,
                        reason=KGSkipReason.PENDING_ANNOTATION,
                        detail="Excluded because annotation_status='needs_annotation'.",
                    )
                )
                continue

            if ex.kg_spec is None:
                skipped.append(
                    KGSkippedRecord(
                        example_id=ex.example_id,
                        category=ex.category,
                        annotation_status=ex.annotation_status,
                        reason=KGSkipReason.MISSING_KG_SPEC,
                        detail="Excluded because example defines no typed kg_spec.",
                    )
                )
                continue

            if raw_pred is None:
                if missing_prediction_policy == "raise":
                    missing_ids.append(ex.example_id)
                    continue
                skipped.append(
                    KGSkippedRecord(
                        example_id=ex.example_id,
                        category=ex.category,
                        annotation_status=ex.annotation_status,
                        reason=KGSkipReason.MISSING_PREDICTION,
                        detail="Skipped because no KGPrediction was supplied.",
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
                f"Missing KG prediction(s) in '{dataset.dataset_id}': {', '.join(missing_ids)}."
            )

        count = len(evaluated)
        total_ent_tp = sum(r.matched_entity_count for r in evaluated)
        total_ent_pred = sum(r.predicted_entity_count for r in evaluated)
        total_ent_gold = sum(r.expected_entity_count for r in evaluated)
        micro_ent_p, micro_ent_r, micro_ent_f1 = _compute_prf(
            total_ent_tp, total_ent_pred, total_ent_gold
        )

        rel_examples = [r for r in evaluated if r.expected_relationship_count > 0]
        total_rel_tp = sum(r.matched_relationship_count for r in evaluated)
        total_rel_pred = sum(r.predicted_relationship_count for r in evaluated)
        total_rel_gold = sum(r.expected_relationship_count for r in evaluated)
        micro_rel_p, micro_rel_r, micro_rel_f1 = _compute_prf(
            total_rel_tp, total_rel_pred, total_rel_gold
        )

        total_prov_checked = sum(r.provenance_checked_count for r in evaluated)
        total_prov_exact = sum(r.provenance_exact_matches for r in evaluated)

        aggregate_metrics: dict[str, MetricResult] = {
            "entity_precision": MetricResult(
                metric_name="entity_precision",
                value=sum(r.entity_precision for r in evaluated) / count if count else 0.0,
                evaluated_count=count,
                skipped_count=len(skipped),
                metadata={"micro_precision": micro_ent_p},
            ),
            "entity_recall": MetricResult(
                metric_name="entity_recall",
                value=sum(r.entity_recall for r in evaluated) / count if count else 0.0,
                evaluated_count=count,
                skipped_count=len(skipped),
                metadata={"micro_recall": micro_ent_r},
            ),
            "entity_f1": MetricResult(
                metric_name="entity_f1",
                value=sum(r.entity_f1 for r in evaluated) / count if count else 0.0,
                evaluated_count=count,
                skipped_count=len(skipped),
                metadata={"micro_f1": micro_ent_f1},
            ),
            "relationship_precision": MetricResult(
                metric_name="relationship_precision",
                value=(
                    sum(r.relationship_precision or 0.0 for r in rel_examples) / len(rel_examples)
                    if rel_examples
                    else (1.0 if count and total_rel_pred == 0 else 0.0)
                ),
                evaluated_count=len(rel_examples),
                skipped_count=len(skipped) + (count - len(rel_examples)),
                metadata={"micro_precision": micro_rel_p},
            ),
            "relationship_recall": MetricResult(
                metric_name="relationship_recall",
                value=(
                    sum(r.relationship_recall or 0.0 for r in rel_examples) / len(rel_examples)
                    if rel_examples
                    else 0.0
                ),
                evaluated_count=len(rel_examples),
                skipped_count=len(skipped) + (count - len(rel_examples)),
                metadata={"micro_recall": micro_rel_r},
            ),
            "relationship_f1": MetricResult(
                metric_name="relationship_f1",
                value=(
                    sum(r.relationship_f1 or 0.0 for r in rel_examples) / len(rel_examples)
                    if rel_examples
                    else 0.0
                ),
                evaluated_count=len(rel_examples),
                skipped_count=len(skipped) + (count - len(rel_examples)),
                metadata={"micro_f1": micro_rel_f1},
            ),
            "provenance_accuracy": MetricResult(
                metric_name="provenance_accuracy",
                value=(total_prov_exact / total_prov_checked) if total_prov_checked > 0 else 0.0,
                evaluated_count=count,
                skipped_count=len(skipped),
                metadata={"checked_items": total_prov_checked},
            ),
            "supporting_segment_overlap_rate": MetricResult(
                metric_name="supporting_segment_overlap_rate",
                value=(
                    sum(r.supporting_segment_overlap_rate for r in evaluated) / count
                    if count
                    else 0.0
                ),
                evaluated_count=count,
                skipped_count=len(skipped),
            ),
            "forbidden_merge_free_rate": MetricResult(
                metric_name="forbidden_merge_free_rate",
                value=(
                    sum(1 for r in evaluated if not r.forbidden_merge_violations) / count
                    if count
                    else 0.0
                ),
                evaluated_count=count,
                skipped_count=len(skipped),
            ),
            "forbidden_relationship_free_rate": MetricResult(
                metric_name="forbidden_relationship_free_rate",
                value=(
                    sum(1 for r in evaluated if not r.forbidden_relationship_violations) / count
                    if count
                    else 0.0
                ),
                evaluated_count=count,
                skipped_count=len(skipped),
            ),
            "inferred_confidence_compliance_rate": MetricResult(
                metric_name="inferred_confidence_compliance_rate",
                value=(
                    sum(
                        1
                        for r in evaluated
                        if not r.inferred_confidence_violations and not r.inferred_as_explicit_errors
                    )
                    / count
                    if count
                    else 0.0
                ),
                evaluated_count=count,
                skipped_count=len(skipped),
            ),
        }

        notes = [
            (
                "Knowledge-graph evaluation checks canonical/alias matching within NodeType, "
                "directed relationship endpoints, forbidden merges/relationships, segment provenance, "
                "and conservative inferred_only confidence bounds."
            ),
            "Surface name matches alone are never treated as proof of entity semantic identity.",
        ]
        reason_counts = Counter(s.reason.value for s in skipped)
        return KGEvaluationReport(
            dataset_id=dataset.dataset_id,
            dataset_version=dataset.version,
            total_examples=len(dataset.examples),
            evaluated_count=count,
            skipped_count=len(skipped),
            skipped_by_reason=dict(sorted(reason_counts.items())),
            example_results=evaluated,
            skipped_examples=skipped,
            aggregate_metrics=aggregate_metrics,
            is_offline_evaluation=True,
            notes=notes,
        )


__all__ = [
    "KGEvaluationReport",
    "KGEvaluator",
    "KGExampleEvaluation",
    "KGPredictedEntity",
    "KGPredictedRelationship",
    "KGPrediction",
    "KGSkipReason",
    "KGSkippedRecord",
    "kg_prediction_from_extraction_batch",
    "kg_prediction_from_graph_dtos",
]
