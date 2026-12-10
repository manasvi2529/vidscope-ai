"""Day 4 workspace-scoped knowledge graph models, extraction, entity resolution, construction, and queries."""

from vidscope.knowledge.entity_resolution import (
    EntityResolver,
    ExistingNodeCandidate,
    normalize_surface_name,
)
from vidscope.knowledge.extractor import KnowledgeExtractionService
from vidscope.knowledge.graph_builder import KnowledgeGraphBuilder
from vidscope.knowledge.models import (
    ConfidenceLabel,
    ExtractedEdgeCandidate,
    ExtractedNodeCandidate,
    ExtractionBatchResult,
    GraphBuildSummary,
    GraphExplorationResult,
    KnowledgeEdgeDTO,
    KnowledgeEvidenceRecord,
    KnowledgeNodeDTO,
    NodeType,
    ProvenanceType,
    ResolutionMergeRecord,
)
from vidscope.knowledge.queries import KnowledgeGraphQueryService
from vidscope.knowledge.repository import (
    EXTRACTION_PIPELINE_VERSION,
    KnowledgeGraphRepository,
    compute_segment_content_hash,
)

__all__ = [
    "ConfidenceLabel",
    "EXTRACTION_PIPELINE_VERSION",
    "EntityResolver",
    "ExistingNodeCandidate",
    "ExtractedEdgeCandidate",
    "ExtractedNodeCandidate",
    "ExtractionBatchResult",
    "GraphBuildSummary",
    "GraphExplorationResult",
    "KnowledgeEdgeDTO",
    "KnowledgeEvidenceRecord",
    "KnowledgeExtractionService",
    "KnowledgeGraphBuilder",
    "KnowledgeGraphQueryService",
    "KnowledgeGraphRepository",
    "KnowledgeNodeDTO",
    "NodeType",
    "ProvenanceType",
    "ResolutionMergeRecord",
    "compute_segment_content_hash",
    "normalize_surface_name",
]
