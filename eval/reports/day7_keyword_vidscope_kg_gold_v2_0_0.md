# VIDSCOPE AI Evaluation Report — `vidscope_kg_gold_v2` v2.0.0

## Run Metadata & Reproducibility

- **Run ID**: `eval_31be09f76e81`
- **Timestamp (UTC)**: `2026-12-15T07:07:43.138386Z`
- **Evaluation Mode**: `offline`
- **Input Provenance**: `actual_application_output`
- **Dataset SHA-256**: `0f01e5376a84581457a08a782ed26de4c12b9d565d41a413a7d4990491c78887`
- **Evaluator Version**: `0.5.0` (Schema `1.0.0`)
- **Code Revision**: `d991bf8`
- **Deterministic Results SHA-256**: `0a8866ac9bb32082744f203fece494b0079cb668491109d33e2f5e92e7ce52d3`
- **Workspace Scope Validated**: `True` (verified=`8`, unverified=`0`)

## Execution Summary

- **Components Executed**: `retrieval`
- **Total Examples**: `9`
- **Evaluated Examples**: `8`
- **Skipped Examples**: `1` (`{"pending_annotation": 1}`)

### Retrieval Metrics (`keyword`)

| Metric | Value | Evaluated | Skipped |
|---|---:|---:|---:|
| `mrr` | 0.7292 | 8 | 0 |
| `recall@1` | 0.0918 | 8 | 0 |
| `capped_recall@1` | 0.6250 | 8 | 0 |
| `precision@1` | 0.6250 | 8 | 0 |
| `ndcg@1` | 0.6250 | 8 | 0 |
| `recall@3` | 0.2482 | 8 | 0 |
| `capped_recall@3` | 0.5833 | 8 | 0 |
| `precision@3` | 0.5833 | 8 | 0 |
| `ndcg@3` | 0.5268 | 8 | 0 |
| `recall@5` | 0.3275 | 8 | 0 |
| `capped_recall@5` | 0.4500 | 8 | 0 |
| `precision@5` | 0.4500 | 8 | 0 |
| `ndcg@5` | 0.4690 | 8 | 0 |
| `recall@10` | 0.3713 | 8 | 0 |
| `capped_recall@10` | 0.3713 | 8 | 0 |
| `precision@10` | 0.2625 | 8 | 0 |
| `ndcg@10` | 0.4344 | 8 | 0 |

## Per-Category Breakdown

- **cross_video_concept**: `retrieval.mrr=0.5000`, `retrieval.ndcg@1=0.0000`, `retrieval.recall@1=0.0000`
- **multi_segment_synthesis**: `retrieval.mrr=1.0000`, `retrieval.ndcg@1=1.0000`, `retrieval.recall@1=0.1214`
- **single_video_factual**: `retrieval.mrr=0.6667`, `retrieval.ndcg@1=0.6000`, `retrieval.recall@1=0.0983`

## Per-Difficulty Breakdown

- **easy**: `retrieval.mrr=1.0000`, `retrieval.ndcg@1=1.0000`, `retrieval.recall@1=0.2000`
- **hard**: `retrieval.mrr=0.0000`, `retrieval.ndcg@1=0.0000`, `retrieval.recall@1=0.0000`
- **medium**: `retrieval.mrr=0.8056`, `retrieval.ndcg@1=0.6667`, `retrieval.recall@1=0.0891`

## Telemetry

- **Telemetry Enabled**: `True`
- **Evaluation Latency (ms)**: `4.0435` | **Total Duration (ms)**: `10.0833`
- **Retrieval Latency Available**: `True` (samples=`8`, unavailable=`0`)

## Limitations

- Offline deterministic evaluation over supplied retrieval results; metrics do not demonstrate live database/Gemini retrieval performance.
- Dataset relevance evaluated against 'vidscope_kg_gold_v2' v2.0.0.
- All 8 evaluated example(s) passed expected-workspace ('f120db6e-45eb-4943-bb35-aad1a70f69f7') and selected-video scope validation via production adapters.
