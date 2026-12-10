"""Typed domain models for workspace-scoped knowledge extraction, resolution, and graph queries."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum


class NodeType(str, Enum):
    """Supported semantic node categories in the VIDSCOPE knowledge graph."""

    ENTITY = "entity"
    CONCEPT = "concept"
    TECHNICAL_TERM = "technical_term"
    CLAIM = "claim"
    PROCESS = "process"
    METHOD = "method"
    DEFINITION = "definition"


class ProvenanceType(str, Enum):
    """Distinguishes direct speaker statements from paraphrases and model inferences."""

    EXPLICIT = "explicit"
    PARAPHRASED = "paraphrased"
    MODEL_INFERRED = "model_inferred"


class ConfidenceLabel(str, Enum):
    """Conservative certainty label for extracted relationships."""

    HIGH = "high"
    MEDIUM = "medium"
    LOW = "low"
    INFERRED_ONLY = "inferred_only"


@dataclass(frozen=True, slots=True)
class KnowledgeEvidenceRecord:
    """Verified transcript provenance attached to a knowledge node or edge."""

    workspace_id: str
    video_id: str
    video_title: str
    segment_id: int
    start_sec: float | None
    end_sec: float | None
    excerpt: str
    evidence_type: ProvenanceType
    youtube_id: str | None = None
    timestamp_url: str | None = None
    timestamp_label: str = "--:--"


@dataclass(frozen=True, slots=True)
class ExtractedNodeCandidate:
    """Validated knowledge node candidate backed by a real transcript segment."""

    surface_name: str
    node_type: NodeType
    description: str
    evidence: KnowledgeEvidenceRecord
    context_hint: str = ""


@dataclass(frozen=True, slots=True)
class ExtractedEdgeCandidate:
    """Validated knowledge edge candidate linking two nodes via verified evidence."""

    source_name: str
    source_type: NodeType
    target_name: str
    target_type: NodeType
    relationship_type: str
    relationship_description: str
    confidence_label: ConfidenceLabel
    extraction_method: ProvenanceType
    evidence: KnowledgeEvidenceRecord


@dataclass(frozen=True, slots=True)
class ExtractionBatchResult:
    """Structured result from knowledge extraction over a batch of transcript segments."""

    nodes: list[ExtractedNodeCandidate] = field(default_factory=list)
    edges: list[ExtractedEdgeCandidate] = field(default_factory=list)
    rejected_references: list[str] = field(default_factory=list)
    processed_segment_ids: list[int] = field(default_factory=list)
    error_category: str | None = None
    error_message: str | None = None


@dataclass(frozen=True, slots=True)
class ResolutionMergeRecord:
    """Auditable record describing how a surface name was resolved or kept separate."""

    surface_name: str
    canonical_key: str
    canonical_name: str
    node_type: NodeType
    merged_into_existing: bool
    reason: str


@dataclass(frozen=True, slots=True)
class KnowledgeNodeDTO:
    """Persisted workspace-scoped knowledge node with surface forms and evidence."""

    id: str
    workspace_id: str
    canonical_key: str
    canonical_name: str
    node_type: NodeType
    description: str | None
    surface_forms: list[str] = field(default_factory=list)
    supporting_video_ids: list[str] = field(default_factory=list)
    supporting_video_titles: list[str] = field(default_factory=list)
    evidence_count: int = 0
    evidence: list[KnowledgeEvidenceRecord] = field(default_factory=list)


@dataclass(frozen=True, slots=True)
class KnowledgeEdgeDTO:
    """Persisted same-workspace directed edge with provenance and inference labeling."""

    id: str
    workspace_id: str
    source_node_id: str
    source_name: str
    source_type: NodeType
    target_node_id: str
    target_name: str
    target_type: NodeType
    relationship_type: str
    relationship_description: str
    confidence_label: ConfidenceLabel
    extraction_method: ProvenanceType
    evidence_count: int = 0
    evidence: list[KnowledgeEvidenceRecord] = field(default_factory=list)

    @property
    def is_inferred(self) -> bool:
        """Return True when relationship relies on model inference rather than explicit speech."""
        return self.extraction_method == ProvenanceType.MODEL_INFERRED


@dataclass(frozen=True, slots=True)
class GraphBuildSummary:
    """Operational summary of incremental, resumable knowledge graph construction."""

    workspace_id: str
    total_candidate_segments: int
    processed_segments: int
    skipped_cached_segments: int
    failed_segments: int
    nodes_created_or_updated: int
    edges_created_or_updated: int
    evidence_attached: int
    rejected_references: int = 0
    merge_decisions: list[ResolutionMergeRecord] = field(default_factory=list)
    error_category: str | None = None
    error_message: str | None = None


@dataclass(frozen=True, slots=True)
class GraphExplorationResult:
    """Bounded subgraph traversal centered on a workspace concept/node."""

    workspace_id: str
    center_node: KnowledgeNodeDTO
    depth_explored: int
    max_depth_limit: int
    nodes: list[KnowledgeNodeDTO] = field(default_factory=list)
    edges: list[KnowledgeEdgeDTO] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
