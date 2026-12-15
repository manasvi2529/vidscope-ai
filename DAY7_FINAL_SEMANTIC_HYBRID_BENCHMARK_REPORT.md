# VIDSCOPE AI — Final Embedding Backfill & Semantic/Hybrid Benchmark Report

**Date:** 2026-12-15 (Last verified at `13:20:32+05:30`)
**Baseline Commit:** `b7c6c7c` (`Complete VIDSCOPE AI Days 6-10: retrieval, evaluation, deployment readiness and portfolio`)
**Target Workspace:** `eval-corpus-v2` (`f120db6e-45eb-4943-bb35-aad1a70f69f7`)
**Control Workspace:** `Default Workspace` (`1ab862ed-1527-4bb1-aa27-ba978024a0b8` — untouched)

---

## 1. Executive Summary & Honest Quota Status

- **Live Batch Quota Check (`13:20:32+05:30`):**
  - Executed `TranscriptEmbeddingPipeline.run(workspace_id="f120db6e-45eb-4943-bb35-aad1a70f69f7", include_failed=True)` directly. It skipped all `950` completed embeddings (`skipped=950`) and submitted batch 1 (`50` of `228` failed segments). Google Gemini returned HTTP 429 on `generativelanguage.googleapis.com/embed_content_free_tier_requests` (`limit: 1000`, exact server retry hint: **`Please retry in 9m29.249830813s.`** — full window clearing after approximately **`13:30:01+05:30`**).
- **Safe Halt Behavior:** `GeminiEmbeddingService` classified the hard quota exhaustion on attempt 1 (`is_hard_quota_exhaustion`) with zero retry loops. `TranscriptEmbeddingPipeline` preserved all `950` existing completed vectors (`succeeded=0, failed=228, skipped=950`) and stopped immediately.
- **Benchmark Gate Honored:** Because `1,178 / 1,178` embeddings are not yet complete (`228` segments remain `failed`, including all `193` segments of `Ilg3gGewQ5U` Deep Learning Chapter 3 and `35` segments of `IHZwWFHWa-w` Chapter 2), live `Semantic` and `Hybrid` `v2.0.0` retrieval benchmarks were **not executed** and remain honestly marked **`BLOCKED / UNAVAILABLE`**.

---

## 2. Backfill & Vector Integrity Verification (`13:15:33+05:30`)

Verified directly against live Neon PostgreSQL 18 (`pgvector 0.8.7`):

| Metric / Check | Observed Value | Notes |
| :--- | :--- | :--- |
| **Control Workspace (`Default`)** | `592 / 592` `completed` | Completely untouched (`0` pending, `0` failed) |
| **Total Segments (`eval-corpus-v2`)** | `1,178` | Across 5 videos (3Blue1Brown Ch. 1–3 + StatQuest GD & Backprop Pt. 2) |
| **Successfully Embedded (`eval-corpus-v2`)** | **`950`** (`skipped=950` in latest run) | Zero existing vectors deleted or overwritten |
| **Remaining Unembedded (`failed`)** | **`228`** | `193` (`Ilg3gGewQ5U`) + `35` (`IHZwWFHWa-w`) eligible via `include_failed=True` |
| **Completed Rows Missing Vector** | `0` | Verified `embedding IS NOT NULL` on all `950` completed rows |
| **Wrong Vector Dimensionality** | `0` | Verified `vector_dims(embedding) = 1536` on all `950` completed rows |
| **Duplicate `(video_id, seq_idx)` Rows** | `0` | Zero duplicates across workspace segments |
| **Model & Dimension** | `gemini-embedding-001` (`1536d`) | L2-normalized vectors |

### Per-Video Breakdown (`eval-corpus-v2`)

| YouTube ID | Video Title | Completed | Failed | Total |
| :--- | :--- | ---: | ---: | ---: |
| `aircAruvnKk` | But what is a neural network? \| Deep learning chapter 1 | `286` | `0` | `286` |
| `IHZwWFHWa-w` | Gradient descent, how neural networks learn \| Deep Learning Chapter 2 | `271` | `35` | `306` |
| `Ilg3gGewQ5U` | Backpropagation, intuitively \| Deep Learning Chapter 3 | `0` | `193` | `193` |
| `sDv4f4s2SB8` | Gradient Descent, Step-by-Step | `242` | `0` | `242` |
| `IN2XmBhILt4` | Neural Networks Pt. 2: Backpropagation Main Ideas | `151` | `0` | `151` |

---

## 3. Benchmark Comparison (`v2.0.0` Keyword Measured vs. Semantic/Hybrid Blocked)

### Already-Measured Live Keyword Benchmarks (`eval/reports/day7_keyword_summary.json`)
All Keyword benchmarks ran with `require_verified_scope=True`, `input_provenance="actual_application_output"`, and `telemetry.retrieval_latency.available=True`:

| Dataset (`2.0.0`) | Mode | Evaluated | Skipped (Empty / Pending) | Scope Validated | MRR | Precision@1 | Recall@10 | nDCG@10 | Mean / P95 Latency (ms) | Artifact |
| :--- | :--- | ---: | :---: | :---: | ---: | ---: | ---: | ---: | ---: | :--- |
| `vidscope_gold_v2` | `keyword` | `17` | `3` (`2` / `1`) | `True` | `0.764706` | `0.647059` | `0.472829` | `0.482405` | `704.29` / `792.35` | `eval/reports/day7_keyword_vidscope_gold_v2_0_0.json` |
| `vidscope_contradictions_v2` | `keyword` | `8` | `2` (`1` / `1`) | `True` | `0.531250` | `0.375000` | `0.360227` | `0.339713` | `697.47` / `732.30` | `eval/reports/day7_keyword_vidscope_contradictions_v2_0_0.json` |
| `vidscope_kg_gold_v2` | `keyword` | `8` | `1` (`0` / `1`) | `True` | `0.729167` | `0.625000` | `0.371280` | `0.434437` | `684.62` / `706.90` | `eval/reports/day7_keyword_vidscope_kg_gold_v2_0_0.json` |

### Semantic & Hybrid Benchmarks (`v2.0.0`)

| Dataset (`2.0.0`) | Mode | Status | Reason |
| :--- | :--- | :---: | :--- |
| `vidscope_gold_v2` | `semantic`, `hybrid` | **BLOCKED / UNAVAILABLE** | Quota cooldown active (`Please retry in 9m29.249830813s.` at `13:20:32+05:30`); `228/1,178` segments remain unembedded; gate requires `1,178/1,178` before live benchmark execution |
| `vidscope_contradictions_v2` | `semantic`, `hybrid` | **BLOCKED / UNAVAILABLE** | Same as above |
| `vidscope_kg_gold_v2` | `semantic`, `hybrid` | **BLOCKED / UNAVAILABLE** | Same as above |

---

## 4. Reproducible Commands (Once Full Quota Clears After ~`13:31+05:30`)

```powershell
# 1. Resume remaining 228 failed segments in eval-corpus-v2 (Default Workspace untouched)
.\.venv\Scripts\python.exe -c "from vidscope.core.config import get_settings; from vidscope.db.repository import VideoRepository; from vidscope.db.session import create_db_engine, create_session_factory; from vidscope.retrieval.embeddings import GeminiEmbeddingService; from vidscope.retrieval.embedding_pipeline import TranscriptEmbeddingPipeline; s=get_settings(); r=VideoRepository(create_session_factory(create_db_engine(s))); print(TranscriptEmbeddingPipeline(r, GeminiEmbeddingService(s), s).run(workspace_id='f120db6e-45eb-4943-bb35-aad1a70f69f7', include_failed=True))"

# 2. Verify 1,178 / 1,178 completed before running benchmarks
.\.venv\Scripts\python.exe -c "from vidscope.core.config import get_settings; from vidscope.db.repository import VideoRepository; from vidscope.db.session import create_db_engine, create_session_factory; print(VideoRepository(create_session_factory(create_db_engine(get_settings()))).get_embedding_stats(workspace_id='f120db6e-45eb-4943-bb35-aad1a70f69f7'))"
```

After `1,178 / 1,178` is verified and after a ~`62s` RPM cooldown, run `SearchMode.SEMANTIC` followed immediately in the same process by `SearchMode.HYBRID` so `GeminiEmbeddingService`'s bounded LRU cache (`128` entries) reuses all `36` verified `v2.0.0` query vectors with zero duplicate Gemini API calls.

---

## 5. Honest Limitations & Immutability Check

- **Rolling Free Tier Quota:** A single-query probe does not confirm full batch capacity (`50` segments/call); batch 1 returned `Please retry in 14m27.61495386s.` at `13:15:33+05:30` (window clearing after `~13:30:01+05:30`). Execution halted cleanly per safety rules.
- **Immutability Preserved:** `b7c6c7c`, Day 5 baselines (`d991bf8`), `v1.1.0` datasets, `eval/reports/day7_keyword_*`, and `alembic/` migrations remain completely unchanged.
