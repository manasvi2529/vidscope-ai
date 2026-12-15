# VIDSCOPE AI — Evaluation Methodology & Benchmarks

## 1. Design Principles

- **Offline-first determinism:** `UnifiedEvaluationRunner` runs entirely offline without Gemini or Neon calls unless explicitly supplied live `ScopedEvidenceBundle`, `AnswerResponse`, `ContradictionReport`, or `ExtractionBatchResult` outputs.
- **Single metric source of truth:** `Recall@K`, `CappedRecall@K`, `Precision@K`, `MRR`, and graded `nDCG@K` live exclusively in `src/vidscope/evaluation/retrieval_metrics.py`.
- **Strict scope attribution:** `RetrievalEvaluationReport` and `UnifiedEvaluationReport` separate `requested_workspace_id` from `verified_workspace_id` and refuse `require_verified_scope=True` on raw `RetrievalResult` lists or empty `Sequence[SearchResult]` sequences.
- **No fabricated ground truth or scores:** Pending contradiction examples (`CONTRA-06`) and missing Gemini-backed components are preserved honestly as `needs_annotation` or `unavailable`.

---

## 2. Versioned Datasets (`eval/datasets/`)

| File | Version | Corpus Workspace | Verified / Total | Key Coverage |
| :--- | :--- | :--- | :---: | :--- |
| `vidscope_gold_v1.json` | `1.1.0` | `Default Workspace` (2 videos) | 13 / 14 | Single-video, multi-video, synthesis, abstention, misleading assumption, absent info, timestamp `[1055.76, 1067.4]` (`VG-13`) |
| `vidscope_contradictions_v1.json` | `1.1.0` | `Default Workspace` (2 videos) | 5 / 6 | Typed `contradiction_spec` pairs distinguishing context/perspectives from conflict; `CONTRA-06` pending |
| `vidscope_kg_gold_v1.json` | `1.1.0` | `Default Workspace` (2 videos) | 5 / 6 | Typed `kg_spec` entities, edges, confidence rules, `forbidden_merges`, `forbidden_relationships` |
| `vidscope_gold_v2.json` | `2.0.0` | `eval-corpus-v2` (5 videos, 2 creators) | 19 / 20 | Expands across 3Blue1Brown Ch. 1–3 + StatQuest Gradient Descent & Backpropagation Pt. 2, adding `VG-15`–`VG-20` |
| `vidscope_contradictions_v2.json` | `2.0.0` | `eval-corpus-v2` (5 videos, 2 creators) | 9 / 10 | Adds cross-creator `Different perspectives`, within-video `Different context`, `Not a contradiction`, multi-video `Insufficient context` |
| `vidscope_kg_gold_v2.json` | `2.0.0` | `eval-corpus-v2` (5 videos, 2 creators) | 8 / 9 | Adds Backpropagation/SGD/Mini-batch, SSR/Learning Rate/Step Size, and Chain Rule/Residual/Derivative |

---

## 3. Running Evaluation via CLI

```powershell
# Inspect options
.\.venv\Scripts\python.exe -m vidscope.evaluation.runner --help

# Run offline evaluation on a prediction bundle JSON
.\.venv\Scripts\python.exe -m vidscope.evaluation.runner `
  --dataset eval/datasets/vidscope_gold_v2.json `
  --predictions path/to/bundle.json `
  --components retrieval answer `
  --output-json eval/reports/custom_run.json `
  --output-md eval/reports/custom_run.md
```

---

## 4. Measured Keyword Benchmark Progression

- **Day 5 Baseline (`v1.1.0` Gold):** MRR `0.0000`, Recall@10 `0.0000` (strict `websearch_to_tsquery` filtered out all rows).
- **Day 6 Query Builder (`v1.1.0` Gold):** MRR `0.8472`, Recall@10 `0.5008`, nDCG@10 `0.5211` (`17/17` metrics improved, `0` regressed).
- **Day 7 Multi-Creator Suite (`v2.0.0`, 5 videos):**
  - `vidscope_gold_v2`: MRR `0.7647`, P@1 `0.6471`, Recall@10 `0.4728`, nDCG@10 `0.4824`, telemetry mean latency `704.29 ms` (`P95 = 792.35 ms`).
  - `vidscope_contradictions_v2`: MRR `0.5313`, Recall@10 `0.3602`, nDCG@10 `0.3397`, mean `697.47 ms`.
  - `vidscope_kg_gold_v2`: MRR `0.7292`, Recall@10 `0.3713`, nDCG@10 `0.4344`, mean `684.62 ms`.
