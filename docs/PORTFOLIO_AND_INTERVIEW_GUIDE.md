# VIDSCOPE AI — Portfolio Walkthrough & Technical Interview Guide

## 1. Pitch Scripts

### 60-Second Explanation
> "VIDSCOPE AI is a workspace-isolated multi-video evidence intelligence platform built with Python, Streamlit, Neon PostgreSQL 18 with `pgvector`, and Gemini. Most demo RAG apps chunk raw text and lose timestamps or fabricate answers. VIDSCOPE AI ingests real YouTube transcripts—or `.srt`/`.vtt`/`.txt`/`.json` uploads—preserving every segment's timestamp in workspace-isolated Postgres tables. Through a dual SaaS website and research workspace featuring its signature **Evidence Trail** (`Video -> Segment -> Claim -> Evidence -> Finding`), it retrieves evidence via relaxed FTS, cosine vector similarity, and Reciprocal Rank Fusion (`0.8039` general / `0.9000` KG MRR on `v2.0.0`), binds every answer and knowledge graph edge strictly to verified database segment IDs, abstains when evidence is missing, and runs `248` deterministic offline regression tests (`132` evaluator tests)."

### 2-Minute Technical Explanation
> "On the storage layer, VIDSCOPE AI uses Neon PostgreSQL 18 managed through SQLAlchemy 2.0 and Alembic (`0001`–`0004`), storing transcript segments with 1536-dimensional L2-normalized `gemini-embedding-001` vectors indexed via HNSW alongside a generated `simple` `tsvector` GIN index (`1,178/1,178` segments embedded in `eval-corpus-v2` and `592/592` in `Default Workspace`).
> A major engineering win came from inspecting our Day 5 `0.000` keyword baseline with `EXPLAIN ANALYZE`: `websearch_to_tsquery` was `AND`-joining ~18 natural-language question words over ~63-character subtitle cues. I built `query_builder.py` to prune question stopwords, execute relaxed `OR` SQL candidate recall, and rank using quorum gating, IDF, bigrams, and correlated neighbor-segment context windows in one SQL roundtrip, raising `vidscope_gold_v1` Keyword MRR from `0.000` to `0.847` and reducing multi-video connection churn via `search_multi_video` partitioning.
> On the product and evaluation side, every citation token (`E1..En`) is mapped and bounds-checked against Neon segment IDs inside `CitationValidator` and visualized along the Evidence Trail; composite workspace foreign keys block cross-workspace leakage in the knowledge graph; and our `evaluation/` package scores Keyword, Semantic, and Hybrid retrieval (`v2.0.0` Hybrid MRR `0.8039`, `KG` MRR `0.9000`, `33` scored queries, `0` errors) across `248` passing offline tests."

### 5-Minute Detailed Walkthrough Structure
1. **Why video intelligence breaks standard chunk RAG (45s):** Ephemeral timestamps, multi-speaker disagreement, short caption granularity, and workspace leakage.
2. **Ingestion & Storage Layer (60s):** YouTube URL normalization, `youtube-transcript-api` + metadata fallback, 5 MiB upload bounds, SHA-256 content dedup, Neon Postgres + `pgvector` HNSW + GIN `tsvector('simple')`.
3. **Hybrid Retrieval & Query Builder Deep-Dive (75s):** Explaining the `EXPLAIN ANALYZE` discovery (`AND` query failure), quorum/IDF/bigram/window scoring, RRF formula, and `ROW_NUMBER()` SQL batching + query LRU caching.
4. **Grounded Q&A, Contradictions & Knowledge Graph (60s):** `E1..En` indirection, `SufficiencyEvaluator` thresholds, distinguishing `Different perspectives` / `Different context` from `Potential contradiction`, and `explicit` vs `paraphrased` vs `model_inferred` graph provenance.
5. **Evaluation Rigor, Quota Resilience & Honest Trade-offs (60s):** `v1.1.0` & `v2.0.0` benchmark progression (`0.847` / `0.765` Keyword MRR), scope-validation guards against fake raw inputs, `900/1,178` quota-safe pause, and deployment readiness.

---

## 2. Twenty Technical Interview Questions & Concise Answers

1. **Why use PostgreSQL + `pgvector` instead of Pinecone or Chroma plus Neo4j?**
   One transactional ACID database handles relational metadata, workspace foreign keys, GIN full-text search, HNSW vector search, and normalized graph tables (`knowledge_nodes`/`knowledge_edges`) with composite workspace keys, avoiding cross-store sync drift.
2. **Why choose `simple` FTS configuration instead of `english`?**
   Technical lectures contain domain identifiers (`ReLU`, `b3`, `0.01`, `L2`) and multilingual terms; `simple` avoids English Porter-stemmer distortions while staying consistent between the generated `tsvector` column and SQL query construction.
3. **Why did naive `websearch_to_tsquery` give 0.000 MRR on Day 5?**
   `EXPLAIN ANALYZE` showed `websearch_to_tsquery` `AND`-joined ~18 tokens from natural-language questions, which almost never co-occur inside single ~63-character subtitle rows. Switching SQL to relaxed `OR` recall + Python quorum/IDF/bigram/neighbor-window scoring solved it cleanly.
4. **Why L2-normalize Gemini embeddings?**
   L2 normalization puts vectors on the unit hypersphere so cosine distance (`1 - cosine_similarity`) behaves monotonically and consistently across both stored document segments and cached query vectors (`1536d`, finite + non-zero norm checked).
5. **How does Reciprocal Rank Fusion (`fuse_rrf`) combine semantic and keyword hits?**
   It sums `1 / (k + rank)` (`k=60` default) over each retriever's 1-based rank, making fusion scale-invariant across unbounded FTS `ts_rank_cd` scores and bounded cosine similarities without fragile score normalization.
6. **What is the difference between MRR, Recall@K, CappedRecall@K, and nDCG@K?**
   MRR measures `1 / rank` of the *first* relevant segment; Recall@K measures fraction of *all* relevant segments retrieved in top K; CappedRecall@K caps denominator at `min(K, |relevant|)` so P@1/R@1 aren't artificially depressed on multi-segment answers; nDCG@K weights graded relevance (`2` vs `1`) by logarithmic position discount.
7. **How do you prevent hallucinated timestamps or cross-video citations?**
   Prompts only expose transient `E1..En` labels from the active scoped `MultiVideoEvidenceRetriever` bundle. `CitationValidator` verifies every `E<n>` exists in that request's retrieved items and resolves timestamps/URLs strictly from PostgreSQL rows.
8. **How do you handle insufficient evidence cleanly?**
   `SufficiencyEvaluator` inspects segment count, score thresholds, and contributing videos before/alongside generation, enabling explicit abstention (*"I could not find sufficient evidence in the selected videos."*) validated by `AnswerAbstentionOutcome`.
9. **How does VIDSCOPE AI avoid calling every disagreement a contradiction?**
   `ContradictionDetector` classifies into five distinct labels (`Potential contradiction`, `Different perspectives`, `Different context`, `Insufficient context`, `Not a contradiction`) and keeps `CONTRA-06` pending rather than inventing positive conflicts where none exist.
10. **How do you prevent cross-workspace leakage at the DB level?**
    Every search query joins `Video` with `Video.workspace_id == ws_uuid`; graph tables use composite `(node_id, workspace_id)` / `(video_id, workspace_id)` foreign keys in migration `0004`; `MultiVideoEvidenceRetriever` rejects mismatched `selected_video_ids`; and `RetrievalEvaluator(require_verified_scope=True)` rejects unverified raw lists.
11. **What bug did `RetrievalEvaluator` hardening catch in Phase 3B?**
    Raw `RetrievalResult` lists and empty `SearchResult` sequences lack workspace/video provenance. Hardening separates `requested_workspace_id` from `verified_workspace_id` and raises `EvaluationError` in strict mode for raw/empty unprovable inputs.
12. **How do you distinguish transient 429 rate limits from daily hard quota exhaustion?**
    `gemini_retry.py` and `GeminiEmbeddingService` inspect API quota error messages/metrics (`PerDay` / daily limit `0`); transient RPM 429s use bounded backoff retries, while daily hard quotas raise `EmbeddingQuotaExhaustedError` / `GenerationQuotaExhaustedError` immediately in 1 call and preserve partial progress (`900/1,178`).
13. **Why does `KeywordSearchService` use correlated subqueries for `prev_text`/`next_text`?**
    Fetching neighboring subtitle context inline within one SQL query avoids N+1 roundtrips over remote Neon TLS connections (~100 ms RTT each) while still evaluating multi-segment answer context windows.
14. **How does `KGEvaluator` handle provenance discipline?**
    It distinguishes `explicit`, `paraphrased`, and `model_inferred`, rejects `model_inferred` claims promoted to `explicit` or given `HIGH` confidence (`INFERRED_ONLY` enforced), and checks `forbidden_merges` with `node_type` awareness.
15. **What is the difference between pooled and unpooled Neon URLs?**
    App runtime uses the `-pooler` PgBouncer endpoint (`DATABASE_URL`) for concurrent queries, while Alembic DDL migrations use the direct endpoint (`DATABASE_URL_UNPOOLED`) to avoid PgBouncer transaction-pooling DDL lock issues.
16. **How is fallback transcript upload secured?**
    `parse_uploaded_transcript` enforces a `5 MiB` `MAX_UPLOAD_BYTES` cap before decoding, strips directory traversal paths via `Path(...).name`, enforces extension/encoding validation, and matches Streamlit `[server] maxUploadSize = 5`.
17. **How does `AnswerEvaluator` evaluate answers offline without an LLM?**
    It checks abstention state alignment, verified citation provenance and timestamp ranges, contraction-expanded lexical fact matching across clauses, and a matched-span negation-inversion guard (never overclaiming semantic understanding).
18. **Why keep `v1.1.0` datasets alongside `v2.0.0`?**
    Keeping `v1.1.0` immutable preserves exact longitudinal comparison against Day 5 and Day 6 baselines on `Default Workspace`, while `v2.0.0` expands evaluation to a 5-video multi-creator corpus in isolated workspace `eval-corpus-v2`.
19. **What breaks or degrades in hosted cloud deployments?**
    Cloud datacenter IPs frequently face YouTube transcript blocking (`RequestBlocked`), making `.srt`/`.vtt`/`.txt`/`.json` upload fallback crucial; free container tiers sleep on idle; and Gemini Free Tier 1,000 RPD caps bulk backfill speed.
20. **What are the biggest real limitations you would tackle next?**
    Completing the remaining `278/1,178` `eval-corpus-v2` embeddings after quota reset to capture live Semantic & Hybrid `v2.0.0` baselines, adding true positive-contradiction pairs for `CONTRA-06`/`VG-14`, and adding semantic cross-encoder reranking or chunk-level hybrid window retrieval.
