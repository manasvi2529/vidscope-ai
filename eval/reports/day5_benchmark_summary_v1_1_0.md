# VIDSCOPE AI — Day 5 Phase 3F Benchmark & Baseline Analysis Report

- **Benchmark ID**: `vidscope_day5_phase3f_baseline`
- **Generated (UTC)**: `2026-12-10T17:05:51.280724Z`
- **Evaluator Version**: `0.5.0`
- **Workspace Scoped**: `1ab862ed-1527-4bb1-aa27-ba978024a0b8` (`Default Workspace`, Ch. 1 `aircAruvnKk` + Ch. 2 `IHZwWFHWa-w`)

---

## 1. Dataset Checksums & Inventory

| Dataset | Version | Total | Eligible Gold | Empty Relevance (`abstained`/`absent`) | Pending (`needs_annotation`) | SHA-256 Checksum |
|---|---:|---:|---:|---:|---:|---|
| [`vidscope_gold_v1.json`](../datasets/vidscope_gold_v1.json) | `1.1.0` | 14 | 12 | 1 (`VG-11`) | 1 (`VG-14`) | `7175fef60ed8d0d66f26e518c333644f745a58cfdc3a21b5838c26ad3ca66b1a` |
| [`vidscope_contradictions_v1.json`](../datasets/vidscope_contradictions_v1.json) | `1.1.0` | 6 | 4 | 1 (`CONTRA-05`) | 1 (`CONTRA-06`) | `1dd9852807112a4c48b5b845b1ddd0976114999befd9a6e406c1bf96aceda273` |
| [`vidscope_kg_gold_v1.json`](../datasets/vidscope_kg_gold_v1.json) | `1.1.0` | 6 | 5 | 0 | 1 (`KG-06`) | `b2f9bc6d6896b12d58c0ca3c14e334593899db16a31fb9a04958673260dbe8b0` |

---

## 2. Input Provenance & Execution Status

| Component | Input Provenance | Executed | Notes |
|---|---|---|---|
| **Keyword Retrieval (`SearchMode.KEYWORD`)** | `actual_application_output` | **Yes** | Read-only SQL FTS (`websearch_to_tsquery` + `simple` GIN `tsvector`) via production `MultiVideoEvidenceRetriever` (`ScopedEvidenceBundle`) & `require_verified_scope=True`; **0 Gemini calls, 0 DB writes**. |
| **Semantic Retrieval (`SearchMode.SEMANTIC`)** | `unavailable` | No | Requires live Gemini `gemini-embedding-001` query embeddings; omitted under zero-unnecessary-API rule. |
| **Hybrid RRF Retrieval (`SearchMode.HYBRID`)** | `unavailable` | No | Depends on live semantic retrieval branch; omitted under zero-unnecessary-API rule. |
| **Answer & Citation Engine** | `unavailable` | No | Zero captured `AnswerResponse` outputs on disk; automatic live Gemini generation omitted under quota/no-live-calls policy. Offline evaluator determinism verified via unit tests only. |
| **Contradiction Detector** | `unavailable` | No | Zero captured `ContradictionReport` outputs on disk; automatic live Gemini generation omitted. Offline evaluator verified via unit tests only. |
| **Knowledge Graph Extraction** | `unavailable` | No | Zero captured `ExtractionBatchResult` outputs on disk; automatic live Gemini extraction omitted. Offline evaluator verified via unit tests only. |

---

## 3. Measured Read-Only Keyword Retrieval Baseline (`SearchMode.KEYWORD`)

All results validated with `require_verified_scope=True`, `scope_validated=True` (`100%` verified via `ScopedEvidenceBundle` over workspace `1ab862ed-1527-4bb1-aa27-ba978024a0b8`).

### Aggregate Metrics (`K = 1, 3, 5, 10`)

| Dataset | Evaluated | Skipped | MRR | Recall@3 | Recall@5 | Recall@10 | CappedRecall@5 | Precision@5 | nDCG@5 | nDCG@10 | Deterministic Digest (SHA-256) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `vidscope_gold_v1` | 12 | 2 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | `2c3085665201ddd3c9715757a4cb5ab05e5ebd8c4522cf6e5763b9f28caf44c3` |
| `vidscope_contradictions_v1` | 4 | 2 | 0.1250 | 0.0833 | 0.0833 | 0.0833 | 0.1000 | 0.1000 | 0.1051 | 0.1006 | `0ca809a328ab3a0fdbfe98c0d6c46811d1416131edd4b1197173f927d3858264` |
| `vidscope_kg_gold_v1` | 5 | 1 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | `bd0f9b5b94d32f1a513b0d90b5511ceea115fb136905570336dadae7cb605aaa` |

### Key Per-Example Observation
- Only **`CONTRA-01`** returned matches (`4` segments retrieved, `2/6` relevant hits, `MRR=0.500`, `Recall@10=0.333`, `nDCG@10=0.403`).
- All `12` evaluated examples in `vidscope_gold_v1`, `3/4` evaluated examples in `vidscope_contradictions_v1`, and `5/5` evaluated examples in `vidscope_kg_gold_v1` returned `0` segments under PostgreSQL `websearch_to_tsquery('simple', ex.question)`.
- Verified abstention examples (`VG-11` and `CONTRA-05`) also returned `0` keyword segments cleanly and were excluded from retrieval denominators (`empty_relevance_set`).
- Observed Neon FTS `MultiVideoEvidenceRetriever.retrieve` latencies across `23` read-only queries ranged from `638.6 ms` to `2236.6 ms` (first query cold TLS/pool overhead, single-video queries `~640 ms`, two-video sequential queries `~965 ms`), while deterministic evaluator scoring took `1.9–4.1 ms`.

Per-dataset reports:
- [`keyword_live_vidscope_gold_v1_v1_1_0.json`](keyword_live_vidscope_gold_v1_v1_1_0.json) / [`.md`](keyword_live_vidscope_gold_v1_v1_1_0.md)
- [`keyword_live_vidscope_contradictions_v1_v1_1_0.json`](keyword_live_vidscope_contradictions_v1_v1_1_0.json) / [`.md`](keyword_live_vidscope_contradictions_v1_v1_1_0.md)
- [`keyword_live_vidscope_kg_gold_v1_v1_1_0.json`](keyword_live_vidscope_kg_gold_v1_v1_1_0.json) / [`.md`](keyword_live_vidscope_kg_gold_v1_v1_1_0.md)

---

## 4. Baseline Analysis (1–10)

1. **What works reliably**:
   - Workspace/video isolation enforcement inside `MultiVideoEvidenceRetriever`, `RetrievalEvaluator`, `AnswerEvaluator`, `ContradictionEvaluator`, and `KGEvaluator` strictly blocks cross-workspace and unselected-video leakage.
   - Zero-hit `ScopedEvidenceBundle` outputs preserve verified workspace + selected-video provenance (`scope_validated=True`), whereas untyped `[]` sequences or raw `RetrievalResult` are safely marked unverified (`scope_validated=False`) and rejected in strict mode.
   - Deterministic metric calculation, deduplication, dataset checksums, skip accounting, and digest reproducibility across repeated runs.
2. **What fails**:
   - **Standalone PostgreSQL FTS keyword search (`websearch_to_tsquery('simple', raw_question)`) fails badly on natural-language questions over short caption slices** (`0.0000` MRR on `vidscope_gold_v1` and `vidscope_kg_gold_v1`). Because `'simple'` performs no English stopword removal and `websearch_to_tsquery` joins ordinary terms with `AND` across a single ~1-sentence caption row, a natural-language question like *"How many input neurons correspond to a 28x28 pixel image..."* requires words such as `"how"`, `"many"`, and `"correspond"` inside the same single caption slice (`CONTRA-01` only triggered hits because its phrasing contained `"or"`, which `websearch_to_tsquery` parses as a boolean `OR` operator).
   - Live Semantic/Hybrid/Answer/Contradiction/KG baselines are **unmeasured live** because no real Gemini queries were executed under quota protection.
3. **Which metrics are strongest**:
   - Evaluation determinism, workspace/video boundary verification (`100%`), skip-classification hygiene (`pending_annotation`, `empty_relevance_set`), and abstain/no-match safety on absent-topic keyword queries (`VG-11`, `CONTRA-05` correctly retrieved `0` spurious segments).
4. **Which metrics are weakest**:
   - Live `Keyword` Recall@K, MRR, Precision@K, and nDCG@K across all three datasets (`0.0000` on `vidscope_gold_v1` and `vidscope_kg_gold_v1`; `0.1250` MRR on `vidscope_contradictions_v1`).
5. **Where the system abstains**:
   - Correctly leaves `VG-11` / `CONTRA-05` empty in retrieval (`0` segments) and marks unannotated `VG-14`, `CONTRA-06`, and `KG-06` as `pending_annotation` rather than failing or guessing ground truth.
6. **Where evidence scope can fail**:
   - If a future live runner converts `SearchResult` outputs into bare `RetrievalResult` lists (losing `workspace_id`/`video_id`) before calling permissive `evaluate_dataset`, or omits `workspace_id` when calling `HybridSearchService` directly, scope provenance becomes unverified (`require_verified_scope=True` guards against this by rejecting unverified inputs).
7. **Dataset coverage limitations**:
   - Current Neon corpus holds **only 2 videos from 1 creator** (3Blue1Brown Chapters 1 & 2, 592 segments).
   - `vidscope_contradictions_v1.json` has **zero verified positive `Potential contradiction` examples** (by design, avoiding fabricated conflicts; `CONTRA-06` stays pending).
   - Gold dataset sample sizes (`12`, `4`, `5` evaluable items) are small for high-variance statistical claims.
8. **Potential evaluation bias**:
   - Deterministic answer matching uses normalized lexical phrase/clause matching rather than semantic entailment, so valid paraphrases with altered wording can be penalized lexically unless paired with opt-in human/LLM review.
   - Multi-segment caption slicing splits single spoken sentences across adjacent DB IDs, lowering strict per-segment FTS hit density.
9. **Performance limitations**:
   - Sequential per-video queries in `MultiVideoEvidenceRetriever.retrieve` over remote TLS to Neon (`ap-southeast-1`) add `~640 ms` for 1 video and `~965–1392 ms` for 2+ videos (before adding Gemini embedding/generation latency).
10. **What should be improved before claiming production readiness**:
    - Fix FTS query construction / add keyword term extraction or OR/stemming/sliding-window segment indexing so lexical search complements semantic search in Hybrid RRF instead of returning `0` rows on natural-language questions.
    - When Gemini API quota is active, run and capture a real `SearchMode.SEMANTIC` and `SearchMode.HYBRID` baseline + live `AnswerEngine` / `ContradictionDetector` / `KnowledgeExtractionService` outputs to establish end-to-end latency and quality baselines.
    - Expand Neon corpus beyond one creator to unlock real positive `Potential contradiction` examples (`CONTRA-06`) and non-ML homonym disambiguation (`KG-06`).

---

## 5. Reproducibility Instructions

Run offline CLI validation without calling Gemini or writing to Neon:

```powershell
# Print CLI help
.\.venv\Scripts\python.exe -m vidscope.evaluation.runner --help

# Run offline runner safely reporting unmeasured examples via explicit skip policy
.\.venv\Scripts\python.exe -m vidscope.evaluation.runner --dataset eval\datasets\vidscope_gold_v1.json --mode offline --missing-policy skip

# Compare a captured prediction bundle deterministically
.\.venv\Scripts\python.exe -m vidscope.evaluation.runner --dataset eval\datasets\vidscope_gold_v1.json --mode offline --predictions <bundle.json> --k-values 1,3,5,10 --telemetry --compare-to eval\reports\keyword_live_vidscope_gold_v1_v1_1_0.json
```
