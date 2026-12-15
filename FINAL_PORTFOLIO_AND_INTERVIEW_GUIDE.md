# VIDSCOPE AI — Final Portfolio & Interview Guide (`FINAL_PORTFOLIO_AND_INTERVIEW_GUIDE.md`)

---

## 1. Concise Project Explanation (60 Seconds)

> "VIDSCOPE AI is a multi-video intelligence platform built with Python, Streamlit, Neon PostgreSQL 18 (`pgvector`), and Google Gemini. Traditional RAG demos split plain text and drop source timestamps or hallucinate across documents. VIDSCOPE AI ingests real YouTube transcripts—or 5 MiB `.srt`/`.vtt`/`.txt`/`.json` uploads—preserving every segment's timestamp in workspace-isolated Postgres tables. It retrieves evidence via relaxed full-text search, cosine vector similarity, and Reciprocal Rank Fusion, validates every `E1..En` citation against Neon segment IDs, detects candidate contradictions, builds a provenance-locked knowledge graph, and includes an offline-deterministic evaluation harness (`132` evaluation tests, `240` non-integration tests passing)."

---

## 2. Detailed Technical Architecture Explanation (4–5 Minutes)

1. **Problem & Data Model (`src/vidscope/ingestion/`, `src/vidscope/db/`, `alembic/`):**
   Every video is ingested into a named workspace (`workspaces`, `videos`, `transcript_segments`, `ingestion_jobs`) with SHA-256 segment hashing to deduplicate within a workspace without leaking across workspaces.
2. **Indexing & Storage (`0003_embeddings_and_hybrid_search`):**
   `TranscriptEmbeddingPipeline` stores 1536d L2-normalized `gemini-embedding-001` vectors alongside a PostgreSQL generated `tsvector` column (`simple` FTS config) indexed with `pgvector` HNSW and GIN. Batch updates execute via bulk SQLAlchemy payloads and resumable `embedding_status` tracking (`pending` / `completed` / `failed`).
3. **Hybrid Retrieval & Latency Engineering (`src/vidscope/retrieval/`):**
   Day 5 evaluation exposed `0.000` MRR on naive `websearch_to_tsquery` queries because all ~18 question tokens were `AND`-joined against short ~63-character subtitle rows. Day 6 introduced `query_builder.py` (stopword pruning, relaxed `OR` recall, quorum gating, IDF, bigram matching, and correlated `prev_text`/`next_text` window scoring in one SQL roundtrip) plus `search_multi_video` `ROW_NUMBER()` partitioning and an LRU query cache (`128` entries), raising `vidscope_gold_v1` Keyword MRR from `0.0000` to `0.8472` (`0.7647` across 5 videos / 2 creators on `v2.0.0`).
4. **Grounded Synthesis, Contradictions & Knowledge Graph (`src/vidscope/answering/`, `knowledge/`, `reports/`):**
   `MultiVideoEvidenceRetriever` tracks per-stage timing (`RetrievalTimingBreakdown`) and enforces workspace-video ownership. Prompts pass transient `E1..En` labels checked by `CitationValidator` against Neon IDs; `SufficiencyEvaluator` enables honest abstention; `ContradictionDetector` distinguishes `Different perspectives` and `Different context` from `Potential contradiction`; and `0004` composite `(id, workspace_id)` foreign keys structurally prevent cross-workspace knowledge graph edges.
5. **Deterministic Evaluation & Honest Quota Resilience (`src/vidscope/evaluation/`):**
   `RetrievalEvaluator`, `AnswerEvaluator`, `ContradictionEvaluator`, `KGEvaluator`, and `UnifiedEvaluationRunner` measure `MRR`, `Recall@K`, `CappedRecall@K`, `Precision@K`, `nDCG@K`, citation fidelity, and strict workspace provenance offline over checksummed `v1.1.0`/`v2.0.0` datasets. Daily quota errors (`EmbeddingQuotaExhaustedError` / `GenerationQuotaExhaustedError`) halt immediately without retry loops (`950/1,178` preserved cleanly).

---

## 3. 3–5 Minute Live Demonstration Script

- **0:00–0:40 (`docs/assets/01_main_ingestion.png`):** Frame multi-video RAG failure modes; highlight green `Neon PostgreSQL: Connected (neondb)` + `pgvector Extension: Enabled (v0.8.7)` and Target Workspace selector.
- **0:40–1:20 (`02_ingested_library.png`, `02b_transcript_segments.png`):** Switch Ingested Library to `Evaluation Corpus v2` (`5` videos across 3Blue1Brown & StatQuest, `1,178` segments), inspect exact timestamps and jump links, note the 5 MiB fallback uploader.
- **1:20–2:05 (`03_keyword_search_results.png`):** Run live Keyword search (`stochastic gradient descent mini-batches`) across all 5 videos; point out cross-creator ranked hits (`0.9535`) and direct `?t=` timestamp URLs.
- **2:05–2:50 (`04_research_intelligence.png`, `05_knowledge_graph.png`, `06_research_reports.png`):** Walk through Q&A/Comparison/Contradiction sub-tabs, workspace Knowledge Graph explorer (`explicit` / `paraphrased` / `model_inferred` edges), and XSS-safe Markdown/HTML report export.
- **2:50–4:00 (`07_evaluation_datasets.png`, `07b_evaluation_benchmarks_measured.png`):** Present `v1.1.0` and `v2.0.0` datasets and Keyword MRR jump (`0.000 -> 0.847` / `0.765`), closing transparently on Gemini Free Tier quota limits (`950/1,178` embedded, `228` resumable).

---

## 4. Five Resume Bullet Variations (Strictly Verified Claims)

1. **AI / RAG Systems Focus:** *Architected VIDSCOPE AI, a workspace-isolated multi-video RAG platform on Neon PostgreSQL 18 (`pgvector`) and Gemini (`gemini-embedding-001`), combining HNSW semantic search, relaxed quorum FTS retrieval, Reciprocal Rank Fusion, and `E1..En` database citation validation to eliminate ungrounded timestamp claims.*
2. **Search / IR Engineering Focus:** *Diagnosed zero-recall PostgreSQL full-text search via `EXPLAIN ANALYZE` across short ~63-character subtitle segments and designed relaxed `OR` query planning with IDF, bigram, and correlated neighbor-window scoring, raising `vidscope_gold_v1` Keyword MRR from `0.0000` to `0.8472` (`Recall@10 = 0.5008`) and reaching `0.7647` MRR on a 5-video `v2.0.0` corpus.*
3. **Evaluation / ML Quality Focus:** *Built an offline-deterministic RAG evaluation suite (`RetrievalEvaluator`, `AnswerEvaluator`, `ContradictionEvaluator`, `KGEvaluator`, CLI/UI runner) over SHA-256-checksummed `v1.1.0`/`v2.0.0` datasets enforcing strict workspace scope validation, backed by `132` evaluation tests and `240` offline regression tests.*
4. **Backend / Database Architecture Focus:** *Engineered SQLAlchemy 2.0 + Alembic (`0001`–`0004`) data layers featuring composite workspace foreign keys on knowledge graph tables, `ROW_NUMBER()` SQL partitioning for multi-video batch search, bounded LRU query caching, and resumable embedding persistence under API Free Tier `1,000` RPD limits.*
5. **Production Readiness & Security Focus:** *Hardened multi-format transcript ingestion (`.srt`/`.vtt`/`.txt`/`.json` with 5 MiB upload cap and path sanitization), implemented secret-redacting health probes (`vidscope.core.health`) and daily quota circuit-breaking, and packaged CI (`GitHub Actions`), `Dockerfile`, and `render.yaml` deployment manifests.*

---

## 5. Twenty-Five Technical Interview Questions & Accurate Answers

1. **Why PostgreSQL + `pgvector` instead of Pinecone + Neo4j?** Single ACID store with relational workspace foreign keys, GIN FTS, HNSW vectors, and normalized graph tables (`0004`), avoiding cross-DB sync bugs.
2. **Why `simple` PostgreSQL FTS config instead of `english`?** Preserves exact technical tokens (`ReLU`, `b3`, `0.01`, `L2`) without English stemmer distortion, kept identical between generated `tsvector` and query builders.
3. **Why did `websearch_to_tsquery` yield 0.000 MRR on Day 5?** `EXPLAIN ANALYZE` proved it `AND`-joined ~18 question tokens, which rarely coexist in single ~63-character subtitle rows.
4. **How did `query_builder.py` fix Keyword retrieval without hurting abstention (`VG-11`)?** Prunes boilerplate/stopwords, uses `OR` tsquery for candidate recall, then enforces minimum concept quorum + IDF + bigrams + neighbor windows, returning `0` when quorum fails.
5. **Why L2-normalize all 1536d embeddings?** Ensures cosine distance `1 - cosine_similarity` is scale-invariant and monotonic across document vectors and cached queries (`l2_normalize_and_validate` checks finite, dim, non-zero norm).
6. **How does Reciprocal Rank Fusion (`fuse_rrf`) work?** Combines `1 / (k + rank)` (`k=60`) across rank positions rather than raw `ts_rank_cd` vs cosine scales.
7. **Difference between `Recall@K` and `CappedRecall@K`?** `Recall@K` divides by `|relevant|`; `CappedRecall@K` divides by `min(K, |relevant|)` so `@1` metrics aren't capped below `1.0` when answers span multiple segments.
8. **Why does graded `nDCG@K` matter for transcripts?** Central definitional cues carry grade `2` while supporting context carries grade `1`; `nDCG@K` rewards ranking grade `2` segments highest cleanly.
9. **How do you guarantee timestamp accuracy in answers?** Prompts see only `E1..En` labels; `CitationValidator` verifies every ID belongs to that scoped retrieval batch and resolves exact `start_sec`/`end_sec` and `?t=` URLs from Neon DB rows.
10. **How does `SufficiencyEvaluator` prevent forced hallucinations?** Checks retrieved segment counts, score thresholds, and video coverage; when insufficient, the engine abstains explicitly (`"I could not find sufficient evidence in the selected videos."`).
11. **How do you distinguish genuine contradictions from normal speaker differences?** Five labels (`Potential contradiction`, `Different perspectives`, `Different context`, `Insufficient context`, `Not a contradiction`); `CONTRA-06` stays `needs_annotation` because coherent courses showed no true conflict.
12. **How do you enforce multi-tenant/workspace isolation?** `Video.workspace_id == ws_uuid` in search SQL, composite `(id, workspace_id)` FKs in migration `0004`, foreign-video rejection in `MultiVideoEvidenceRetriever`, and strict scope checking in `RetrievalEvaluator`.
13. **Why did `RetrievalEvaluator(require_verified_scope=True)` reject raw lists and empty `SearchResult` sequences?** Neither carries verifiable workspace/video ownership metadata; approving them blindly would let cross-workspace results fake scope-validated scores.
14. **How do you avoid N+1 Neon roundtrips across multi-video queries?** Shared SQLAlchemy sessions (`_shared_session_context`), single-query `search_multi_video` `ROW_NUMBER()` partitioning, and correlated scalar subqueries for `prev_text`/`next_text`.
15. **How does the embedding query cache avoid stale or corrupted vectors?** Thread-safe `OrderedDict` LRU (`maxsize=128`) keyed by `(normalized_query, dimension, model)` returning defensive list copies.
16. **How do you handle transient RPM 429s vs daily quota exhaustion?** `is_hard_quota_exhaustion` differentiates `PerDay`/daily limits (`0` retries -> `EmbeddingQuotaExhaustedError`) from per-minute 429s (bounded `tenacity` backoff reading `retry-after`).
17. **What happens mid-backfill when daily quota runs out?** Completed batches stay committed (`950/1,178`), unprocessed segments are marked `failed` with sanitized messages, and `include_failed=True` resumes cleanly later (`skipped=950`).
18. **Why composite foreign keys on `knowledge_edges` & `knowledge_evidence`?** PostgreSQL structurally forbids linking a node from workspace A to an edge or transcript segment from workspace B.
19. **How is KG extraction provenance validated?** Unknown `segment_id` citations are rejected before resolution, and `KGEvaluator` prevents `model_inferred` edges from claiming `EXPLICIT` or `HIGH` confidence.
20. **How do HTML report exports prevent XSS?** Uses `html.escape(..., quote=True)` across titles, summaries, claims, labels, and URLs, and blocks exporting failed placeholder reports.
21. **Why separate `DATABASE_URL` and `DATABASE_URL_UNPOOLED`?** Runtime queries benefit from Neon PgBouncer pooling, whereas Alembic DDL migrations run safely against direct unpooled Postgres connections.
22. **How are fallback uploads bounded against memory or path attacks?** `parse_uploaded_transcript` enforces `MAX_UPLOAD_BYTES = 5 MiB`, strips directory paths via `Path(...).name`, validates `.srt/.vtt/.txt/.json`, and mirrors `.streamlit/config.toml` `maxUploadSize = 5`.
23. **How does `AnswerEvaluator` work deterministically without an LLM-as-a-judge?** Normalizes contractions (`doesn't` -> `does not`), evaluates required facts and forbidden claims with a matched-span negation-inversion guard, checks abstention alignment, and verifies citation bounds.
24. **Why separate `eval/datasets/*_v1.json` from `*_v2.json`?** `v1.1.0` stays frozen for apples-to-apples longitudinal regression against Day 5/6 baselines in `Default Workspace`, while `v2.0.0` evaluates 5 videos across 2 creators in isolated `eval-corpus-v2`.
25. **What breaks first in production hosting and how would you harden next?** Hosted datacenter IPs trigger YouTube caption blocks (mitigated by fallback uploads), Free Tier embed RPD caps bulk ingestion at `1,000`/day (needs paid billing), and `docker build` needs CI/container runner verification.
