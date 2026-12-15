# VIDSCOPE AI Evaluation Report — `vidscope_contradictions_v2` v2.0.0

## Run Metadata & Reproducibility

- **Run ID**: `eval_9f3cb0435317`
- **Timestamp (UTC)**: `2026-12-15T09:37:43.306482Z`
- **Evaluation Mode**: `offline`
- **Input Provenance**: `actual_application_output`
- **Dataset SHA-256**: `91b66db64042f73aace1645f2454caa8c358a6a32de8b58bcbb54571095e2abf`
- **Evaluator Version**: `0.5.0` (Schema `1.0.0`)
- **Code Revision**: `4c4825d`
- **Deterministic Results SHA-256**: `d7fab8292721a70a4dbf81d4f71a087753de80857cec2e956c870a6650fae0be`
- **Workspace Scope Validated**: `True` (verified=`8`, unverified=`0`)

## Execution Summary

- **Components Executed**: `retrieval`
- **Total Examples**: `10`
- **Evaluated Examples**: `8`
- **Skipped Examples**: `2` (`{"empty_relevance_set": 1, "pending_annotation": 1}`)

### Retrieval Metrics (`hybrid`)

| Metric | Value | Evaluated | Skipped |
|---|---:|---:|---:|
| `mrr` | 0.4219 | 8 | 0 |
| `recall@1` | 0.0417 | 8 | 0 |
| `capped_recall@1` | 0.2500 | 8 | 0 |
| `precision@1` | 0.2500 | 8 | 0 |
| `ndcg@1` | 0.2500 | 8 | 0 |
| `recall@3` | 0.1259 | 8 | 0 |
| `capped_recall@3` | 0.2500 | 8 | 0 |
| `precision@3` | 0.2500 | 8 | 0 |
| `ndcg@3` | 0.2423 | 8 | 0 |
| `recall@5` | 0.2614 | 8 | 0 |
| `capped_recall@5` | 0.3146 | 8 | 0 |
| `precision@5` | 0.2750 | 8 | 0 |
| `ndcg@5` | 0.2862 | 8 | 0 |
| `recall@10` | 0.3956 | 8 | 0 |
| `capped_recall@10` | 0.4021 | 8 | 0 |
| `precision@10` | 0.2125 | 8 | 0 |
| `ndcg@10` | 0.3330 | 8 | 0 |

## Per-Category Breakdown

- **cross_video_concept**: `retrieval.mrr=0.5625`, `retrieval.ndcg@1=0.5000`, `retrieval.recall@1=0.0833`
- **different_perspectives**: `retrieval.mrr=0.4500`, `retrieval.ndcg@1=0.2000`, `retrieval.recall@1=0.0333`
- **insufficient_evidence**: `retrieval.mrr=0.0000`, `retrieval.ndcg@1=0.0000`, `retrieval.recall@1=0.0000`

## Per-Difficulty Breakdown

- **hard**: `retrieval.mrr=0.5556`, `retrieval.ndcg@1=0.3333`, `retrieval.recall@1=0.0556`
- **medium**: `retrieval.mrr=0.3417`, `retrieval.ndcg@1=0.2000`, `retrieval.recall@1=0.0333`

## Telemetry

- **Telemetry Enabled**: `True`
- **Evaluation Latency (ms)**: `5.5035` | **Total Duration (ms)**: `10.9485`
- **Retrieval Latency Available**: `True` (samples=`9`, unavailable=`0`)

## Limitations

- Offline deterministic evaluation over supplied retrieval results; metrics do not demonstrate live database/Gemini retrieval performance.
- Dataset relevance evaluated against 'vidscope_contradictions_v2' v2.0.0.
- Examples with empty relevant_segment_ids are accounted under skipped_examples and excluded from recall/MRR/nDCG denominators.
- All 8 evaluated example(s) passed expected-workspace ('f120db6e-45eb-4943-bb35-aad1a70f69f7') and selected-video scope validation via production adapters.
