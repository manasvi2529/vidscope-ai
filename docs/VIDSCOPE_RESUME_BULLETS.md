# VIDSCOPE AI — Resume Bullets & Project Summary

## Two-Line Project Description
**VIDSCOPE AI — Multi-Video Intelligence & Evidence Analysis Platform** *(Python, Streamlit, Neon PostgreSQL 18, pgvector, SQLAlchemy, Alembic, Gemini)*
A workspace-isolated multi-video RAG and evaluation platform that ingests timestamped YouTube transcripts into Neon `pgvector`, retrieves cross-video evidence via hybrid FTS + vector fusion, generates citation-verified answers and knowledge graphs, and measures retrieval/citation quality over versioned gold datasets.

---

## Three Strong Technical Resume Bullets

- **Engineered Hybrid Multi-Video Retrieval & Latency Optimization (`PostgreSQL 18` + `pgvector`):** Diagnosed a `0.000` baseline Keyword MRR caused by all-token `AND` full-text queries over ~63-character subtitle cues and implemented relaxed `OR` query planning with quorum, IDF, bigram, and correlated neighbor-window scoring plus SQL `ROW_NUMBER()` batching—raising `vidscope_gold_v1` Keyword MRR from **`0.0000` to `0.8472`** (`Recall@10 = 0.5008`) and achieving **`0.7647` MRR** across a 5-video multi-creator `v2.0.0` corpus.
- **Built Provenance-Locked Q&A, Contradiction Detection & Knowledge Graph Persistence (`SQLAlchemy 2.0` + `Alembic`):** Designed workspace-partitioned relational schemas (`0004_knowledge_graph_reports`) with composite workspace foreign keys, strict `E1..En` database citation resolution rejecting ungrounded claims, quota-aware Gemini backoff/halting (`900/1,178` resumable segment backfill under `1,000` RPD limit), and XSS-safe Markdown/HTML report exporters.
- **Developed Offline-Deterministic RAG Evaluation Framework & CI Readiness (`Pydantic v2` + `pytest`):** Built `RetrievalEvaluator`, `AnswerEvaluator`, `ContradictionEvaluator`, `KGEvaluator`, and a CLI/UI benchmark runner over SHA-256-checksummed `v1.1.0`/`v2.0.0` datasets with scope-provenance enforcement, backed by **`240` offline unit/evaluation tests** (`132` evaluation tests) and Docker/GitHub Actions packaging.

---

## Measured Results Supported by Benchmark Artifacts

- `eval/reports/day5_*` vs `day6_keyword_summary_v1_1_0.json` vs `day7_keyword_summary.json`:
  - `vidscope_gold_v1` (`1.1.0`): Keyword MRR `0.0000` -> `0.8472` (`Recall@10 = 0.5008`, `nDCG@10 = 0.5211`).
  - `vidscope_contradictions_v1` (`1.1.0`): Keyword MRR `0.1250` -> `0.6250`.
  - `vidscope_kg_gold_v1` (`1.1.0`): Keyword MRR `0.0000` -> `0.7000`.
  - `vidscope_gold_v2` (`2.0.0`, 5 videos across 3Blue1Brown & StatQuest): Keyword MRR `0.7647`, `Precision@1 = 0.6471`, `Recall@10 = 0.4728`, mean latency `704.3 ms`.
  - Automated checks: `240` non-integration tests passing (`132` in `tests/evaluation`, `13` live integration tests deselected offline).

---

## Important Engineering Decisions & Honest Limitations

- **PostgreSQL + `pgvector` over separate vector + graph DBs:** Single transactional source of truth with relational workspace foreign keys preventing cross-workspace leakage.
- **`simple` FTS configuration over English-only stemming:** Preserves exact technical tokens (`ReLU`, `b3`, `0.01`) without English morphological distortions.
- **Honest Quota & Unmeasured Gaps:** Live Semantic/Hybrid `v2.0.0` and end-to-end Gemini LLM generation benchmarks remain marked `unavailable` until Free Tier `1,000` RPD embedding limits reset to finish the remaining `278/1,178` embeddings; positive contradiction pairs (`VG-14`, `CONTRA-06`) stay `needs_annotation` rather than fabricated.
