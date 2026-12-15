# VIDSCOPE AI — Final Embedding Backfill & Semantic/Hybrid Benchmark Report

**Date:** 2026-12-15 (`15:09+05:30`)
**Baseline Commit HEAD:** `4c4825d5a433fb8b7eecc103b19af72461beeff4` (`Complete Day 7 embedding quota recovery and reliability hardening`)
**Target Workspace:** `eval-corpus-v2` (`f120db6e-45eb-4943-bb35-aad1a70f69f7`)
**Control Workspace:** `Default Workspace` (`1ab862ed-1527-4bb1-aa27-ba978024a0b8` — untouched)

---

## 1. Executive Summary

- **Embedding Corpus Ready (`1,178 / 1,178`):** All `1,178` transcript segments across the 5 videos in `eval-corpus-v2` are embedded with `gemini-embedding-001` (`1536` dimensions, L2-normalized), `0` missing vectors, `0` wrong dimensions, and `0` duplicate `(video_id, seq_idx)` rows. `Default Workspace` (`592 / 592`) remains untouched.
- **Live Semantic & Hybrid `v2.0.0` Benchmarks Completed (`0` errors):** Executed the full **36-query non-pending benchmark workload** (`19 + 9 + 8 = 36` unique queries; `33` scored with relevant segments + `3` empty-relevance queries, plus `3` `needs_annotation` pending examples skipped via `missing_prediction_policy="skip"`) for **both** `SearchMode.SEMANTIC` and `SearchMode.HYBRID` against live Neon PostgreSQL 18 + pgvector HNSW + PostgreSQL `simple` GIN FTS.
- **API Usage & Quota Discipline:** Using `GeminiEmbeddingService` with its `128`-entry LRU query cache (`query_cache_maxsize=128`), Pass 1 (`semantic`) executed **`36` live Gemini `embed_query` API requests** (`36` cache misses, `0` hits) and Pass 2 (`hybrid`) executed **`36` queries with `0` extra Gemini API requests** (`36` cache hits) — `72` end-to-end live retrieval queries with zero rate-limit or quota errors.
- **Key Comparative Result:** **Hybrid (RRF, `k=60`)** delivered the strongest overall ranking quality on general (`vidscope_gold_v2`: MRR `0.803922`, nDCG@10 `0.529079`) and knowledge-graph (`vidscope_kg_gold_v2`: MRR `0.900000`, P@1 `0.875000`, nDCG@10 `0.506460`) retrieval, while **Keyword** kept higher top-1 MRR on contradiction queries (`0.531250`) and **Hybrid** won contradiction `Recall@10` (`0.395644`) and `Precision@10` (`0.212500`).

---

## 2. Corpus, Dataset Checksums & Retrieval Configuration

### Neon Vector & Scope Verification
- `eval-corpus-v2` (`f120db6e-45eb-4943-bb35-aad1a70f69f7`): `1,178 / 1,178 completed` (`0 failed`, `0 pending`, `0` wrong dims, `0` duplicates).
- `Default Workspace` (`1ab862ed-1527-4bb1-aa27-ba978024a0b8`): `592 / 592 completed` (`0` duplicates; completely untouched).
- Scope & Video Filtering: Every run executed with `UnifiedEvaluationRunner.evaluate(..., require_verified_scope=True, workspace_id="f120db6e-45eb-4943-bb35-aad1a70f69f7")` through `MultiVideoEvidenceRetriever.retrieve(...)` (`max_segments=10`), asserting `bundle.workspace_id`, `item.workspace_id`, and `ex.selected_video_ids` containment on every retrieved evidence item (`verified_scope_count == evaluated_count`, `unverified_scope_count == 0`).

### Dataset Versions, Checksums & Query Counts

| Dataset (`2.0.0`) | SHA-256 Checksum | Total | Evaluated | Empty-Rel Skipped | Pending Skipped | Non-Pending Executed |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| `eval/datasets/vidscope_gold_v2.json` | `1637ecb2e94f26d1b1de6cca795126b3c4d0d6af4451787ee6f8a5962dad7a7b` | `20` | `17` | `2` | `1` | `19` |
| `eval/datasets/vidscope_contradictions_v2.json` | `91b66db64042f73aace1645f2454caa8c358a6a32de8b58bcbb54571095e2abf` | `10` | `8` | `1` | `1` | `9` |
| `eval/datasets/vidscope_kg_gold_v2.json` | `0f01e5376a84581457a08a782ed26de4c12b9d565d41a413a7d4990491c78887` | `9` | `8` | `0` | `1` | `8` |

### Retrieval Configurations
- **Keyword Baseline (preserved Day 7 run):** `postgresql_fts` / `postgres18_fts_simple_v2`, `simple` FTS config + quorum/IDF relaxation + neighbor window, `max_segments=10`.
- **Semantic Live Run:** `google_gemini` / `gemini-embedding-001_d1536`, `RETRIEVAL_QUERY` 1536d L2-normalized cosine search via `pgvector` HNSW, `max_segments=10`.
- **Hybrid Live Run:** `google_gemini+postgresql_fts` / `gemini-embedding-001_d1536_rrf_k60`, RRF fusion (`search_rrf_k=60`) over `SemanticSearchService` + `KeywordSearchService`, `max_segments=10`.

---

## 3. Side-by-Side Comparison: Keyword vs. Semantic vs. Hybrid (`v2.0.0`)

All metrics are computed by `UnifiedEvaluationRunner` (`EVALUATOR_VERSION = 0.5.0`, `k_values = [1, 3, 5, 10]`, `input_provenance = "actual_application_output"`, `scope_validated = True`). Keyword metrics come verbatim from `eval/reports/day7_keyword_summary.json`; Semantic and Hybrid metrics come verbatim from `eval/reports/day7_semantic_hybrid_summary.json`.

### A. `vidscope_gold_v2` (Evaluated: `17`, Skipped: `3` [`empty_relevance_set=2`, `pending_annotation=1`])

| Metric | Keyword | Semantic | Hybrid (RRF k=60) | Best Mode |
| :--- | ---: | ---: | ---: | :---: |
| **MRR** | `0.764706` | `0.745098` | **`0.803922`** | Hybrid |
| **Recall@1** | `0.120472` | `0.111648` | **`0.123833`** | Hybrid |
| **Recall@5** | `0.364846` | `0.426004` | **`0.457470`** | Hybrid |
| **Recall@10** | `0.472829` | **`0.561741`** | `0.543651` | Semantic |
| **Precision@1** | **`0.647059`** | `0.588235` | **`0.647059`** | Tied (KW/HYB) |
| **Precision@5** | `0.400000` | `0.470588` | **`0.482353`** | Hybrid |
| **Precision@10** | `0.258824` | **`0.317647`** | `0.294118` | Semantic |
| **nDCG@5** | `0.459799` | `0.480294` | **`0.506849`** | Hybrid |
| **nDCG@10** | `0.482405` | `0.521625` | **`0.529079`** | Hybrid |
| **Mean Latency (ms)** | `704.29` | `1214.67` *(cold embed)* | `805.16` *(cached vec)* | Keyword |
| **P95 Latency (ms)** | `792.35` | `2751.12` *(cold embed)* | `924.41` *(cached vec)* | Keyword |

### B. `vidscope_contradictions_v2` (Evaluated: `8`, Skipped: `2` [`empty_relevance_set=1`, `pending_annotation=1`])

| Metric | Keyword | Semantic | Hybrid (RRF k=60) | Best Mode |
| :--- | ---: | ---: | ---: | :---: |
| **MRR** | **`0.531250`** | `0.426042` | `0.421875` | Keyword |
| **Recall@1** | **`0.072917`** | `0.052083` | `0.041667` | Keyword |
| **Recall@5** | `0.256061` | `0.170833` | **`0.261364`** | Hybrid |
| **Recall@10** | `0.360227` | `0.296780` | **`0.395644`** | Hybrid |
| **Precision@1** | **`0.375000`** | `0.250000` | `0.250000` | Keyword |
| **Precision@5** | **`0.275000`** | `0.175000` | **`0.275000`** | Tied (KW/HYB) |
| **Precision@10** | `0.175000` | `0.150000` | **`0.212500`** | Hybrid |
| **nDCG@5** | **`0.300768`** | `0.212654` | `0.286232` | Keyword |
| **nDCG@10** | **`0.339713`** | `0.263937` | `0.332982` | Keyword |
| **Mean Latency (ms)** | `697.47` | `1130.95` *(cold embed)* | `804.16` *(cached vec)* | Keyword |
| **P95 Latency (ms)** | `732.30` | `1203.34` *(cold embed)* | `852.58` *(cached vec)* | Keyword |

### C. `vidscope_kg_gold_v2` (Evaluated: `8`, Skipped: `1` [`pending_annotation=1`])

| Metric | Keyword | Semantic | Hybrid (RRF k=60) | Best Mode |
| :--- | ---: | ---: | ---: | :---: |
| **MRR** | `0.729167` | `0.741667` | **`0.900000`** | Hybrid |
| **Recall@1** | `0.091815` | `0.086458` | **`0.119940`** | Hybrid |
| **Recall@5** | **`0.327530`** | `0.270089` | `0.315030` | Keyword |
| **Recall@10** | `0.371280` | `0.419196` | **`0.433780`** | Hybrid |
| **Precision@1** | `0.625000` | `0.625000` | **`0.875000`** | Hybrid |
| **Precision@5** | **`0.450000`** | `0.375000` | **`0.450000`** | Tied (KW/HYB) |
| **Precision@10** | `0.262500` | `0.287500` | **`0.300000`** | Hybrid |
| **nDCG@5** | `0.469023` | `0.398504` | **`0.520844`** | Hybrid |
| **nDCG@10** | `0.434437` | `0.433750` | **`0.506460`** | Hybrid |
| **Mean Latency (ms)** | `684.62` | `1118.87` *(cold embed)* | `786.40` *(cached vec)* | Keyword |
| **P95 Latency (ms)** | `706.90` | `1181.25` *(cold embed)* | `816.92` *(cached vec)* | Keyword |

---

## 4. API Usage, Query Counts, Telemetry & Generated Artifacts

- **API Calls & Errors:** `36` live Gemini `embed_query` requests in Semantic Pass (`19 + 9 + 8`), `36` LRU cache hits (`0` additional API requests) in Hybrid Pass, `0` errors across all `72` retrieval queries.
- **Latency Methodology Note:** Semantic latencies (`1118.87–1214.67 ms` mean, `1181.25–2751.12 ms` p95) reflect cold live Gemini `embed_query` network calls + Neon `pgvector` SQL execution. Hybrid latencies (`786.40–805.16 ms` mean, `816.92–924.41 ms` p95) benefited from warm in-process `GeminiEmbeddingService` LRU query vector caching and measure Neon `pgvector` + GIN FTS + RRF execution; uncached Hybrid calls in production include the Gemini `embed_query` round-trip (~`300–500 ms`).
- **Persisted JSON & Markdown Artifacts:**
  - Summary: `eval/reports/day7_semantic_hybrid_summary.json`
  - Semantic: `eval/reports/day7_semantic_vidscope_gold_v2_2_0_0.{json,md}`, `eval/reports/day7_semantic_vidscope_contradictions_v2_2_0_0.{json,md}`, `eval/reports/day7_semantic_vidscope_kg_gold_v2_2_0_0.{json,md}`
  - Hybrid: `eval/reports/day7_hybrid_vidscope_gold_v2_2_0_0.{json,md}`, `eval/reports/day7_hybrid_vidscope_contradictions_v2_2_0_0.{json,md}`, `eval/reports/day7_hybrid_vidscope_kg_gold_v2_2_0_0.{json,md}`
  - Preserved Keyword & Day 5 artifacts: zero files overwritten or modified (`eval/reports/day7_keyword_*`, `eval/reports/day5_*`, `v1.1.0`/`v2.0.0` datasets, and `alembic/` all untouched).

---

## 5. Known Limitations & Reproduction Commands

- **Hybrid Cache Warmth:** As documented above, executing Semantic first and Hybrid second in the same process saved `36` Free Tier API calls via the production LRU cache, so Hybrid's measured latency excludes redundant Gemini `embed_query` HTTP latency.
- **Pending Positive-Conflict Examples:** `VG-14` (`vidscope_gold_v2`), `CONTRA-06` (`vidscope_contradictions_v2`), and `KG-06` (`vidscope_kg_gold_v2`) remain `needs_annotation` and cleanly skipped (`pending_annotation: 1` per suite).

```powershell
# Verify evaluation framework compatibility against all stored reports & datasets
.\.venv\Scripts\python.exe -m pytest tests/evaluation -q

# Inspect the full machine-readable live benchmark summary
Get-Content eval\reports\day7_semantic_hybrid_summary.json
```
