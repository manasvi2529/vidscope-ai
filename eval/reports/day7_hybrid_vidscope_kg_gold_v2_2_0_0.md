# VIDSCOPE AI Evaluation Report — `vidscope_kg_gold_v2` v2.0.0

## Run Metadata & Reproducibility

- **Run ID**: `eval_aae2c3918a47`
- **Timestamp (UTC)**: `2026-12-15T09:37:49.771109Z`
- **Evaluation Mode**: `offline`
- **Input Provenance**: `actual_application_output`
- **Dataset SHA-256**: `0f01e5376a84581457a08a782ed26de4c12b9d565d41a413a7d4990491c78887`
- **Evaluator Version**: `0.5.0` (Schema `1.0.0`)
- **Code Revision**: `4c4825d`
- **Deterministic Results SHA-256**: `f342b0609eb5c248d6dfca564ce54f456744ed2e3e4cbb107fc291ed3e4e28bd`
- **Workspace Scope Validated**: `True` (verified=`8`, unverified=`0`)

## Execution Summary

- **Components Executed**: `retrieval`
- **Total Examples**: `9`
- **Evaluated Examples**: `8`
- **Skipped Examples**: `1` (`{"pending_annotation": 1}`)

### Retrieval Metrics (`hybrid`)

| Metric | Value | Evaluated | Skipped |
|---|---:|---:|---:|
| `mrr` | 0.9000 | 8 | 0 |
| `recall@1` | 0.1199 | 8 | 0 |
| `capped_recall@1` | 0.8750 | 8 | 0 |
| `precision@1` | 0.8750 | 8 | 0 |
| `ndcg@1` | 0.8750 | 8 | 0 |
| `recall@3` | 0.2357 | 8 | 0 |
| `capped_recall@3` | 0.5833 | 8 | 0 |
| `precision@3` | 0.5833 | 8 | 0 |
| `ndcg@3` | 0.5854 | 8 | 0 |
| `recall@5` | 0.3150 | 8 | 0 |
| `capped_recall@5` | 0.4500 | 8 | 0 |
| `precision@5` | 0.4500 | 8 | 0 |
| `ndcg@5` | 0.5208 | 8 | 0 |
| `recall@10` | 0.4338 | 8 | 0 |
| `capped_recall@10` | 0.4338 | 8 | 0 |
| `precision@10` | 0.3000 | 8 | 0 |
| `ndcg@10` | 0.5065 | 8 | 0 |

## Per-Category Breakdown

- **cross_video_concept**: `retrieval.mrr=1.0000`, `retrieval.ndcg@1=1.0000`, `retrieval.recall@1=0.1250`
- **multi_segment_synthesis**: `retrieval.mrr=1.0000`, `retrieval.ndcg@1=1.0000`, `retrieval.recall@1=0.1214`
- **single_video_factual**: `retrieval.mrr=0.8400`, `retrieval.ndcg@1=0.8000`, `retrieval.recall@1=0.1183`

## Per-Difficulty Breakdown

- **easy**: `retrieval.mrr=0.2000`, `retrieval.ndcg@1=0.0000`, `retrieval.recall@1=0.0000`
- **hard**: `retrieval.mrr=1.0000`, `retrieval.ndcg@1=1.0000`, `retrieval.recall@1=0.1000`
- **medium**: `retrieval.mrr=1.0000`, `retrieval.ndcg@1=1.0000`, `retrieval.recall@1=0.1433`

## Telemetry

- **Telemetry Enabled**: `True`
- **Evaluation Latency (ms)**: `8.1585` | **Total Duration (ms)**: `15.1228`
- **Retrieval Latency Available**: `True` (samples=`8`, unavailable=`0`)

## Limitations

- Offline deterministic evaluation over supplied retrieval results; metrics do not demonstrate live database/Gemini retrieval performance.
- Dataset relevance evaluated against 'vidscope_kg_gold_v2' v2.0.0.
- All 8 evaluated example(s) passed expected-workspace ('f120db6e-45eb-4943-bb35-aad1a70f69f7') and selected-video scope validation via production adapters.
