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
from vidscope.retrieval.query_builder import (
    KeywordQueryPlan,
    QueryConcept,
    ScoredLexicalCandidate,
    build_keyword_query_plan,
    normalize_text_tokens,
    score_and_rank_candidates,
)
from vidscope.retrieval.semantic_search import SemanticSearchService

__all__ = [
    "EmbeddingBackfillSummary",
    "EmbeddingBatchResult",
    "EmbeddingStatus",
    "GeminiEmbeddingService",
    "HybridSearchService",
    "KeywordQueryPlan",
    "KeywordSearchService",
    "QueryConcept",
    "ScoredLexicalCandidate",
    "SearchMode",
    "SearchResult",
    "SemanticSearchService",
    "TranscriptEmbeddingPipeline",
    "build_keyword_query_plan",
    "fuse_rrf",
    "normalize_text_tokens",
    "score_and_rank_candidates",
]
