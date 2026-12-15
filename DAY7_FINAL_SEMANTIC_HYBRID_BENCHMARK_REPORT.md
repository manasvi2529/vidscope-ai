# VIDSCOPE AI — Final Embedding Backfill & Semantic/Hybrid Benchmark Report

**Date:** 2026-12-15 (`13:58+05:30`)
**Committed Release HEAD:** `5588cb79999602e11c20823e541a95141f13a01e`
**Target Workspace:** `eval-corpus-v2` (`f120db6e-45eb-4943-bb35-aad1a70f69f7`)
**Control Workspace:** `Default Workspace` (`1ab862ed-1527-4bb1-aa27-ba978024a0b8` — untouched)

---

## 1. Executive Summary

- **Embedding Backfill SUCCEEDED (`1,178 / 1,178`):**
  - After the Google Gemini Free Tier daily reset passed (`2026-12-15T08:02:21Z` / `13:32:21+05:30`), the hardened `TranscriptEmbeddingPipeline.run(workspace_id='f120db6e-45eb-4943-bb35-aad1a70f69f7', include_failed=True, batch_size=20, inter_batch_delay_seconds=2.5)` completed all remaining **`228 / 228`** segments (`candidates=228, succeeded=228, failed=0, skipped=950`).
  - During the run, the pipeline cleanly absorbed two transient Free Tier 429 RPM throttles (`generativelanguage.googleapis.com/embed_content_free_tier_requests`, `limit: 100`, `4.78s` and `58.73s` server hints) and finished `1,178 / 1,178` (`gemini-embedding-001`, `1536d`, `0` duplicates).
- **Live Semantic & Hybrid Benchmarks (`BLOCKED / NOT EXECUTED`):**
  - Although `eval-corpus-v2` now holds `1,178 / 1,178` embeddings, execution halted cleanly **before** Phase 6 live `SearchMode.SEMANTIC` / `SearchMode.HYBRID` queries per explicit user STOP instruction prohibiting additional Gemini API calls (`13:56–13:57+05:30`).
  - Zero Semantic or Hybrid metrics were generated or fabricated; Day 7 Keyword `v2.0.0` baselines remain preserved cleanly.

---

## 2. Final Neon Database Verification (`eval-corpus-v2` & `Default Workspace`)

| Metric / Check | Observed Value | Notes |
| :--- | :--- | :--- |
| **Control Workspace (`Default`)** | `592 / 592` `completed` | Completely untouched (`0` duplicates, `0` wrong dims) |
| **Total Segments (`eval-corpus-v2`)** | `1,178` | Across 5 videos (3Blue1Brown Ch. 1–3 + StatQuest GD & Backprop Pt. 2) |
| **Completed Embeddings** | **`1,178 / 1,178`** (`100.0%`) | `950` preserved + `228` newly embedded |
| **Failed / Pending Segments** | `0` / `0` | Entire evaluation corpus embedded |
| **Completed Rows Missing Vector** | `0` | Verified `embedding IS NOT NULL` across all `1,178` rows |
| **Wrong Vector Dimensionality** | `0` | Verified `vector_dims(embedding) = 1536` across all `1,178` rows |
| **Duplicate `(video_id, seq_idx)` Rows** | `0` | Zero duplicate segment rows |
| **Model & Dimension** | `gemini-embedding-001` (`1536d`) | `RETRIEVAL_DOCUMENT`, L2-normalized |

---

## 3. Benchmark Results Summary (`v2.0.0`)

### Measured Live Keyword Baselines (`eval/reports/day7_keyword_summary.json`)

| Dataset (`2.0.0`) | Mode | Evaluated / Skipped (Empty / Pending) | Scope Validated | MRR | Recall@1 | Recall@5 | Recall@10 | Precision@1 | Precision@5 | Precision@10 | nDCG@5 | nDCG@10 | Mean / P95 Latency (ms) | Artifact |
| :--- | :--- | :---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| `vidscope_gold_v2` | `keyword` | `17 / 3` (`2` / `1`) | `True` | `0.764706` | `0.120472` | `0.364846` | `0.472829` | `0.647059` | `0.400000` | `0.258824` | `0.459799` | `0.482405` | `704.29` / `792.35` | `eval/reports/day7_keyword_vidscope_gold_v2_0_0.json` |
| `vidscope_contradictions_v2` | `keyword` | `8 / 2` (`1` / `1`) | `True` | `0.531250` | `0.072917` | `0.256061` | `0.360227` | `0.375000` | `0.275000` | `0.175000` | `0.300768` | `0.339713` | `697.47` / `732.30` | `eval/reports/day7_keyword_vidscope_contradictions_v2_0_0.json` |
| `vidscope_kg_gold_v2` | `keyword` | `8 / 1` (`0` / `1`) | `True` | `0.729167` | `0.091815` | `0.327530` | `0.371280` | `0.625000` | `0.450000` | `0.262500` | `0.469023` | `0.434437` | `684.62` / `706.90` | `eval/reports/day7_keyword_vidscope_kg_gold_v2_0_0.json` |

### Live Semantic & Hybrid `v2.0.0` Benchmarks

| Dataset (`2.0.0`) | Mode | Status | Reason |
| :--- | :--- | :---: | :--- |
| `vidscope_gold_v2` | `semantic`, `hybrid` | **BLOCKED / NOT EXECUTED** | Halted before issuing live Gemini query calls per explicit user STOP command (`13:56–13:57+05:30`). Corpus vectors are ready (`1,178/1,178`). |
| `vidscope_contradictions_v2` | `semantic`, `hybrid` | **BLOCKED / NOT EXECUTED** | Same as above |
| `vidscope_kg_gold_v2` | `semantic`, `hybrid` | **BLOCKED / NOT EXECUTED** | Same as above |

---

## 4. Reproducible Commands (Ready When Approved to Issue Live Query Embeddings)

With `1,178 / 1,178` vectors stored in `eval-corpus-v2`, running `SearchMode.SEMANTIC` followed by `SearchMode.HYBRID` across `vidscope_gold_v2.json`, `vidscope_contradictions_v2.json`, and `vidscope_kg_gold_v2.json` via `MultiVideoEvidenceRetriever.retrieve(..., mode=..., max_segments=10)` and `UnifiedEvaluationRunner.evaluate(..., require_verified_scope=True)` requires `36` query embeddings per cold pass (`72` total if cache-cleared between modes). Do **not** execute until user explicitly approves resuming live Gemini calls.

---

## 5. Immutability Verification

Day 5 baseline artifacts (`eval/reports/day5_*`), `v1.1.0` datasets, `v2.0.0` datasets, `eval/reports/day7_keyword_*`, and `alembic/` migrations have zero modifications (`git diff HEAD` empty across all protected paths).
