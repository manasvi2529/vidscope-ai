"""Public exports for VIDSCOPE AI embeddings and hybrid search."""

from vidscope.retrieval.embedding_pipeline import TranscriptEmbeddingPipeline
from vidscope.retrieval.embeddings import GeminiEmbeddingService
from vidscope.retrieval.hybrid_search import HybridSearchService, fuse_rrf
from vidscope.retrieval.keyword_search import KeywordSearchService
from vidscope.retrieval.models import (
    EmbeddingBackfillSummary,
    EmbeddingBatchResult,
    EmbeddingStatus,
    SearchMode,
    SearchResult,
)
from vidscope.retrieval.semantic_search import SemanticSearchService

__all__ = [
    "EmbeddingBackfillSummary",
    "EmbeddingBatchResult",
    "EmbeddingStatus",
    "GeminiEmbeddingService",
    "HybridSearchService",
    "KeywordSearchService",
    "SearchMode",
    "SearchResult",
    "SemanticSearchService",
    "TranscriptEmbeddingPipeline",
    "fuse_rrf",
]
