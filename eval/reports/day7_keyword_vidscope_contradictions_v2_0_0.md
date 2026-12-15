# VIDSCOPE AI Evaluation Report — `vidscope_contradictions_v2` v2.0.0

## Run Metadata & Reproducibility

- **Run ID**: `eval_df7ee5e640ec`
- **Timestamp (UTC)**: `2026-12-15T07:07:37.430511Z`
- **Evaluation Mode**: `offline`
- **Input Provenance**: `actual_application_output`
- **Dataset SHA-256**: `91b66db64042f73aace1645f2454caa8c358a6a32de8b58bcbb54571095e2abf`
- **Evaluator Version**: `0.5.0` (Schema `1.0.0`)
- **Code Revision**: `d991bf8`
- **Deterministic Results SHA-256**: `e86c31e9fe638e49c3fd85c49d27d975dfc9da2a8833cc026cf483df603fb42d`
- **Workspace Scope Validated**: `True` (verified=`8`, unverified=`0`)

## Execution Summary

- **Components Executed**: `retrieval`
- **Total Examples**: `10`
- **Evaluated Examples**: `8`
- **Skipped Examples**: `2` (`{"empty_relevance_set": 1, "pending_annotation": 1}`)

### Retrieval Metrics (`keyword`)

| Metric | Value | Evaluated | Skipped |
|---|---:|---:|---:|
| `mrr` | 0.5312 | 8 | 0 |
| `recall@1` | 0.0729 | 8 | 0 |
| `capped_recall@1` | 0.3750 | 8 | 0 |
| `precision@1` | 0.3750 | 8 | 0 |
| `ndcg@1` | 0.3750 | 8 | 0 |
| `recall@3` | 0.1509 | 8 | 0 |
| `capped_recall@3` | 0.2917 | 8 | 0 |
| `precision@3` | 0.2917 | 8 | 0 |
| `ndcg@3` | 0.2917 | 8 | 0 |
| `recall@5` | 0.2561 | 8 | 0 |
| `capped_recall@5` | 0.3042 | 8 | 0 |
| `precision@5` | 0.2750 | 8 | 0 |
| `ndcg@5` | 0.3008 | 8 | 0 |
| `recall@10` | 0.3602 | 8 | 0 |
| `capped_recall@10` | 0.3625 | 8 | 0 |
| `precision@10` | 0.1750 | 8 | 0 |
| `ndcg@10` | 0.3397 | 8 | 0 |

## Per-Category Breakdown

- **cross_video_concept**: `retrieval.mrr=0.7500`, `retrieval.ndcg@1=0.5000`, `retrieval.recall@1=0.0833`
- **different_perspectives**: `retrieval.mrr=0.5500`, `retrieval.ndcg@1=0.4000`, `retrieval.recall@1=0.0833`
- **insufficient_evidence**: `retrieval.mrr=0.0000`, `retrieval.ndcg@1=0.0000`, `retrieval.recall@1=0.0000`

## Per-Difficulty Breakdown

- **hard**: `retrieval.mrr=0.5000`, `retrieval.ndcg@1=0.3333`, `retrieval.recall@1=0.0556`
- **medium**: `retrieval.mrr=0.5500`, `retrieval.ndcg@1=0.4000`, `retrieval.recall@1=0.0833`

## Telemetry

- **Telemetry Enabled**: `True`
- **Evaluation Latency (ms)**: `5.3184` | **Total Duration (ms)**: `10.5758`
- **Retrieval Latency Available**: `True` (samples=`9`, unavailable=`0`)

## Limitations

- Offline deterministic evaluation over supplied retrieval results; metrics do not demonstrate live database/Gemini retrieval performance.
- Dataset relevance evaluated against 'vidscope_contradictions_v2' v2.0.0.
- Examples with empty relevant_segment_ids are accounted under skipped_examples and excluded from recall/MRR/nDCG denominators.
- All 8 evaluated example(s) passed expected-workspace ('f120db6e-45eb-4943-bb35-aad1a70f69f7') and selected-video scope validation via production adapters.
