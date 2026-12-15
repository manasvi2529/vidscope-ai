# VIDSCOPE AI — Day 6 Retrieval Intelligence & Performance Engineering Report

- **Date**: 2026-12-12
- **Baseline Reference**: Day 5 Commit `d991bf8cd61b79a04d436baa507a2f5ad99c1daf` (`0004_knowledge_graph_reports`)
- **Scope**: Phases 6.1–6.5 (zero Gemini calls, zero Neon schema mutations, Day 5 baseline files preserved unchanged)

---

## 1. Phase 6.1 Root-Cause Audit

Inspecting [keyword_search.py](file:///C:/Users/MY%20DELL/Desktop/vidscope-ai/src/vidscope/retrieval/keyword_search.py), [semantic_search.py](file:///C:/Users/MY%20DELL/Desktop/vidscope-ai/src/vidscope/retrieval/semantic_search.py), [hybrid_search.py](file:///C:/Users/MY%20DELL/Desktop/vidscope-ai/src/vidscope/retrieval/hybrid_search.py), [evidence_retriever.py](file:///C:/Users/MY%20DELL/Desktop/vidscope-ai/src/vidscope/answering/evidence_retriever.py), and live Neon `EXPLAIN (ANALYZE, BUFFERS)` confirmed three concrete issues:

1. **Zero-Recall FTS Query Construction**: Passing un-rewritten natural-language questions to `websearch_to_tsquery('simple', cleaned_query)` forced implicit `AND` across 15+ un-stemmed tokens (including stopwords like `how`, `many`, `correspond`) inside short transcript slices (mean length `63–65` characters). On `VG-01`, PostgreSQL filtered out all `592` stored rows (`0.305 ms` execution time), making `HybridSearchService` collapse to semantic-only rankings except when accidental lowercase `"or"` appeared (`CONTRA-01`).
2. **Multi-Video Sequential N+1 DB Round-Trips**: `MultiVideoEvidenceRetriever.retrieve` looped sequentially per video (`for vid in requested_ids`), and `HybridSearchService.search` opened separate sessions for semantic and keyword SQL calls (`O(2N + 1)` Neon TLS round-trips, causing `~960–971 ms` on 2-video queries vs `~640 ms` single-video).
3. **N-Round-Trip Embedding Persistence & Missing Query Cache**: `VideoRepository.save_segment_embeddings` updated embeddings row-by-row inside a loop, and `GeminiEmbeddingService.embed_query` had no bounded in-memory query cache.

---

## 2. Changes Implemented (Phases 6.2–6.4)

- **Domain-Aware FTS Query Builder** ([query_builder.py](file:///C:/Users/MY%20DELL/Desktop/vidscope-ai/src/vidscope/retrieval/query_builder.py)):
  - Strips English and meta-question stopwords cleanly while preserving short queries, numeric dimensions (`28x28` -> `28x28 | 28`), thousands-comma normalization (`13,000` -> `13000`), conservative `'simple'` inflection variants, and quoted/explicit WebSearch operator pass-through.
  - Emits strictly sanitized alphanumeric `|` terms via SQLAlchemy bind parameters (`to_tsquery`), eliminating SQL injection risk.
  - Scores GIN candidates by quorum threshold (`min_concept_quorum` preventing single-word false positives on absent topics), candidate IDF rarity, content bigrams, PostgreSQL `ts_rank_cd`, and adjacent caption window co-occurrence (`seq_idx ± 1`).
- **Single-Round-Trip Batched SQL Retrieval** ([keyword_search.py](file:///C:/Users/MY%20DELL/Desktop/vidscope-ai/src/vidscope/retrieval/keyword_search.py), [semantic_search.py](file:///C:/Users/MY%20DELL/Desktop/vidscope-ai/src/vidscope/retrieval/semantic_search.py), [hybrid_search.py](file:///C:/Users/MY%20DELL/Desktop/vidscope-ai/src/vidscope/retrieval/hybrid_search.py)):
  - Fetches `prev_text` and `next_text` inside the same FTS `SELECT` via correlated scalar subqueries backed by `uq_transcript_segments_video_seq` (avoiding a second Neon round-trip).
  - Adds `search_multi_video` across Keyword, Semantic (`ROW_NUMBER() OVER (PARTITION BY video_id ...)`), and Hybrid (shared SQLAlchemy `Session` + `_interleave_by_video`) while keeping legacy single-`video_id` signatures intact for test stubs.
- **Query Cache, Bulk Persistence & Timing Instrumentation** ([embeddings.py](file:///C:/Users/MY%20DELL/Desktop/vidscope-ai/src/vidscope/retrieval/embeddings.py), [repository.py](file:///C:/Users/MY%20DELL/Desktop/vidscope-ai/src/vidscope/db/repository.py), [evidence_retriever.py](file:///C:/Users/MY%20DELL/Desktop/vidscope-ai/src/vidscope/answering/evidence_retriever.py)):
  - Added thread-safe bounded LRU query embedding cache (`maxsize=128`, defensive copy returns, `clear_query_cache()`, `query_cache_stats()`).
  - Replaced row-by-row SQLAlchemy embedding updates with bulk `session.execute(update(TranscriptSegment), payloads)`.
  - Added `RetrievalTimingBreakdown` to `ScopedEvidenceBundle.timing_breakdown`.

---

## 3. Before-vs-After Benchmark Comparison (Read-Only Neon Keyword Baseline)

Reports generated with `UnifiedEvaluationRunner` (`require_verified_scope=True`, `input_provenance="actual_application_output"`, `0` Gemini calls) and compared against frozen Day 5 artifacts via `compare_evaluation_reports`:

| Dataset (`v1.1.0`) | Metric | Day 5 Baseline | Day 6 Upgraded | Delta |
|---|---|---:|---:|---:|
| `vidscope_gold_v1` (`12` eval, `2` skip) | `MRR` | `0.0000` | **`0.8472`** | `+0.8472` |
| `vidscope_gold_v1` | `Recall@5` | `0.0000` | **`0.3806`** | `+0.3806` |
| `vidscope_gold_v1` | `Recall@10` | `0.0000` | **`0.5008`** | `+0.5008` |
| `vidscope_gold_v1` | `Precision@5` | `0.0000` | **`0.4333`** | `+0.4333` |
| `vidscope_gold_v1` | `nDCG@5` | `0.0000` | **`0.4993`** | `+0.4993` |
| `vidscope_contradictions_v1` (`4` eval, `2` skip) | `MRR` | `0.1250` | **`0.6250`** | `+0.5000` |
| `vidscope_contradictions_v1` | `Recall@5` | `0.0833` | **`0.2538`** | `+0.1705` |
| `vidscope_contradictions_v1` | `Precision@5` | `0.1000` | **`0.3500`** | `+0.2500` |
| `vidscope_contradictions_v1` | `nDCG@5` | `0.1051` | **`0.3622`** | `+0.2571` |
| `vidscope_kg_gold_v1` (`5` eval, `1` skip) | `MRR` | `0.0000` | **`0.7000`** | `+0.7000` |
| `vidscope_kg_gold_v1` | `Recall@5` | `0.0000` | **`0.2250`** | `+0.2250` |
| `vidscope_kg_gold_v1` | `Precision@5` | `0.0000` | **`0.3600`** | `+0.3600` |
| `vidscope_kg_gold_v1` | `nDCG@5` | `0.0000` | **`0.4260`** | `+0.4260` |

**Latency Comparison (Neon `ap-southeast-1`, `Keyword` mode)**:
- **Before (Day 5)**: Single-video queries `~638.6–644.4 ms`; 2-video queries (`VG-04`, `VG-06`, `VG-10`, `VG-11`, `VG-12`, `CONTRA-01/02/03`, `KG-03`) consistently `~959.5–971.0 ms` (2+ sequential search calls).
- **After (Day 6, batched multi-video + correlated neighbor subquery)**: Warm 2-video queries now complete in `~811–862 ms` (`~414–464 ms` search time, eliminating sequential `O(N)` search growth as selected video count increases).
- **Remaining network RTT**: `MultiVideoEvidenceRetriever.retrieve` still performs one initial `list_videos` call (`~396 ms` pooler RTT) before `search_multi_video`.

---

## 4. Phase 6.5 Reliability & Verification

Added [test_day6_retrieval_and_reliability.py](file:///C:/Users/MY%20DELL/Desktop/vidscope-ai/tests/test_day6_retrieval_and_reliability.py) verifying empty workspaces, empty queries, invalid video/workspace IDs, DB timeout translation without secret leaks, SQL injection neutralization, long-question truncation bounds, quorum filtering on absent topics (`VG-11` -> `0` segments), bounded LRU query caching, batched multi-video orchestration, and immediate fail-fast on Gemini `RESOURCE_EXHAUSTED` daily quota errors.
