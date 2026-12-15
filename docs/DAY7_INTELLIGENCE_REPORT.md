# VIDSCOPE AI — Day 7 Intelligence, Evaluator Calibration & Benchmark Report

**Date:** 2026-12-15
**Baseline Commit:** `d991bf8` (`Complete Day 5 evaluation and reliability framework`)
**Migration Head:** `0004_knowledge_graph_reports (head)`

---

## 1. Executive Summary

Day 7 expanded VIDSCOPE AI's evaluation corpus from 2 single-creator videos to a 5-video, 2-creator corpus in an isolated Neon workspace (`eval-corpus-v2`, 1,178 transcript segments across 3Blue1Brown Chapters 1–3 and StatQuest Gradient Descent & Backpropagation Pt. 2), authored version `2.0.0` datasets across Q&A/Retrieval, Contradictions, and Knowledge Graph suites, hardened deterministic Answer/Citation/Contradiction/KG evaluators, and fixed `UnifiedEvaluationRunner` telemetry extraction so live `ScopedEvidenceBundle` runs record real measured latency summaries.

All **132** evaluation tests pass offline (`pytest tests/evaluation -q`) with **0** failures and **0** skipped tests in that suite. Live Keyword retrieval benchmarks executed cleanly against Neon PostgreSQL 18 on all three `v1.1.0` (`Default Workspace`) and all three `v2.0.0` (`eval-corpus-v2`) datasets with `scope_validated = true` and `telemetry.retrieval_latency.available = true`.

---

## 2. Corpus Expansion & Workspace Isolation (`eval-corpus-v2`)

To preserve Day 5/6 user data in `Default Workspace` (`1ab862ed-1527-4bb1-aa27-ba978024a0b8`, 2 videos, 592 segments), Day 7 provisioned a dedicated Neon workspace:
- **Workspace ID / Slug:** `f120db6e-45eb-4943-bb35-aad1a70f69f7` (`eval-corpus-v2`)
- **Verified Video Inventory (all real accessible YouTube transcripts with preserved timestamps):**
  1. `aircAruvnKk` (`58b1c940-67d8-4154-ae37-ad17edee98ff`) — *But what is a neural network? | Deep learning chapter 1* (3Blue1Brown, `286` segments)
  2. `IHZwWFHWa-w` (`c7613dd7-7ff9-4dd1-890e-ccead8c08ea9`) — *Gradient descent, how neural networks learn | Deep Learning Chapter 2* (3Blue1Brown, `306` segments)
  3. `Ilg3gGewQ5U` (`c8fb927b-4579-4a7f-922d-8fd00ed87da1`) — *Backpropagation, intuitively | Deep Learning Chapter 3* (3Blue1Brown, `193` segments)
  4. `sDv4f4s2SB8` (`7aae964f-24f8-40c2-bf33-63ed351f9ef8`) — *Gradient Descent, Step-by-Step* (StatQuest with Josh Starmer, `242` segments)
  5. `IN2XmBhILt4` (`68120fbd-984c-4229-906e-2b917c17a428`) — *Neural Networks Pt. 2: Backpropagation Main Ideas* (StatQuest with Josh Starmer, `151` segments)

---

## 3. Version `2.0.0` Gold Datasets Created (`eval/datasets/`)

All `v1.1.0` datasets (`eval/datasets/*_v1.json`) and Day 5 baseline reports remain byte-for-byte unchanged.

| Dataset File | Version | Total | Verified | Pending | Scope Highlights |
| :--- | :--- | ---: | ---: | ---: | :--- |
| `eval/datasets/vidscope_gold_v2.json` | `2.0.0` | 20 | 19 | 1 | Remapped `VG-01`–`VG-14` plus `VG-15`–`VG-20` covering Ch. 3 SGD/mini-batches, StatQuest learning rate & stopping criteria, SSR loss synthesis, cross-creator backpropagation comparison, `VG-19` timestamp range `[1208.0, 1235.0]`, and 5-video `VG-20` abstention control |
| `eval/datasets/vidscope_contradictions_v2.json` | `2.0.0` | 10 | 9 | 1 | Remapped `CONTRA-01`–`CONTRA-06` plus `CONTRA-07`–`CONTRA-10` covering cross-creator `Different perspectives`, within-video `Different context` (1D vs 2D LR sensitivity), `Not a contradiction`, and multi-video `Insufficient context` |
| `eval/datasets/vidscope_kg_gold_v2.json` | `2.0.0` | 9 | 8 | 1 | Remapped `KG-01`–`KG-06` plus `KG-07`–`KG-09` extracting Backpropagation/SGD/Mini-batch, SSR/Learning Rate/Step Size, and Chain Rule/Residual/Derivative entities & typed edges |

---

## 4. Phase 7.3–7.6 Evaluator & Telemetry Calibration

1. **Answer & Citation Calibration (`src/vidscope/answering/citation_validator.py`, `src/vidscope/evaluation/answer_evaluator.py`):**
   - Made `_INLINE_EVIDENCE_RE` case-insensitive (`[e1]` / `e1` -> `E1`).
   - Added contraction normalization (`_CONTRACTION_EXPANSIONS`, e.g., `doesn't` -> `does not`, `can't` -> `cannot`) prior to lexical fact matching.
   - Tightened positive-fact negation-inversion protection across matched token spans within a sentence and excluded negated sentences from multi-sentence fallback token pooling.
   - Added `CitedEvidenceRecord._validate_timestamp_order` rejecting `end_sec < start_sec`.
2. **Contradiction Candidate Priority (`src/vidscope/evaluation/contradiction_evaluator.py`):**
   - Filtered `ContradictionReport` candidate segment and video extraction to candidates matching the winning `predicted_label` when mixed-label candidates exist, preventing rejected noise candidates from polluting predicted evidence pairs.
3. **Knowledge Graph Evaluator Hardening (`src/vidscope/evaluation/kg_evaluator.py`):**
   - Applied deterministic provenance precedence (`EXPLICIT` > `PARAPHRASED` > `MODEL_INFERRED`) in `kg_prediction_from_graph_dtos`.
   - Enforced `node_type` awareness on `forbidden_merges` checks so unrelated node types cannot produce false merge violations.
   - Tracked unmatched mismatch indices across relationship matching so a later exact edge match cannot trigger false type/direction errors and a single unmatched edge is counted at most once.
4. **Runner Latency Telemetry (`src/vidscope/evaluation/runner.py`):**
   - Updated `_extract_latencies` to read `timing_breakdown.total_ms` from `ScopedEvidenceBundle` inputs in addition to direct `latency_ms` attributes.

---

## 5. Live Benchmark Measurements & Gemini Quota Accounting

### Measured Live Keyword Retrieval (`eval/reports/day7_keyword_summary.json`)

| Suite (`mode=keyword`, `require_verified_scope=True`) | Evaluated / Skipped | MRR | Recall@10 | nDCG@10 | Telemetry Mean (ms) | Telemetry P95 (ms) |
| :--- | :---: | ---: | ---: | ---: | ---: | ---: |
| `vidscope_gold_v1` (`v1.1.0`, Default WS) | 12 / 2 | 0.847222 | 0.500794 | 0.521067 | 774.48 | 1377.06 |
| `vidscope_contradictions_v1` (`v1.1.0`, Default WS) | 4 / 2 | 0.625000 | 0.295455 | 0.363936 | 737.40 | 776.12 |
| `vidscope_kg_gold_v1` (`v1.1.0`, Default WS) | 5 / 1 | 0.700000 | 0.295000 | 0.386135 | 679.72 | 699.00 |
| `vidscope_gold_v2` (`v2.0.0`, `eval-corpus-v2`) | 17 / 3 | 0.764706 | 0.472829 | 0.482405 | 704.29 | 792.35 |
| `vidscope_contradictions_v2` (`v2.0.0`, `eval-corpus-v2`) | 8 / 2 | 0.531250 | 0.360227 | 0.339713 | 697.47 | 732.30 |
| `vidscope_kg_gold_v2` (`v2.0.0`, `eval-corpus-v2`) | 8 / 1 | 0.729167 | 0.371280 | 0.434437 | 684.62 | 706.90 |

### Gemini Quota & Unavailable Components (`status = unavailable`)

- A controlled backfill run on `eval-corpus-v2` embedded **900 / 1,178** transcript segments (`dim=1536`, `gemini-embedding-001`) before encountering the Gemini API Free Tier daily embedding quota limit (`embed_content_free_tier_requests`, `limit: 1000` per day).
- `TranscriptEmbeddingPipeline` halted immediately on `EmbeddingQuotaExhaustedError`, marked the remaining `278` segments as resumable failures (`failed_segments=278`), and avoided unnecessary retries.
- Because the embedding daily quota was exhausted, live `Semantic` and `Hybrid` query benchmarks and live LLM-generated Answer/Contradiction/KG benchmarks were explicitly deferred as **`unavailable`** rather than fabricated or polled repeatedly. Offline evaluator correctness remains covered by the deterministic unit test suite (`132` tests).

---

## 6. Known Limitations Remaining After Day 7

1. **Embedding completion on `eval-corpus-v2`:** `278` of `1,178` segments remain unembedded until the Gemini Free Tier daily quota (`1,000` requests/day) resets; resuming requires only re-running the resumable embedding pipeline with `include_failed=True`.
2. **Lexical vs. semantic phrasing gap:** On multi-creator `v2.0.0` cross-video contradiction queries (`MRR = 0.531`), keyword search alone struggles when creators describe shared concepts with different metaphors unless paired with dense pgvector Hybrid RRF retrieval once quota resets.
3. **Deterministic lexical AnswerEvaluator ceiling:** Even with contraction expansion and negation-window guards, offline lexical matching measures surface-token overlap rather than full paraphrase equivalence.
