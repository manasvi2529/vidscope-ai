# VIDSCOPE AI Evaluation Report — `vidscope_kg_gold_v2` v2.0.0

## Run Metadata & Reproducibility

- **Run ID**: `eval_8bca119046d7`
- **Timestamp (UTC)**: `2026-12-15T09:37:20.398994Z`
- **Evaluation Mode**: `offline`
- **Input Provenance**: `actual_application_output`
- **Dataset SHA-256**: `0f01e5376a84581457a08a782ed26de4c12b9d565d41a413a7d4990491c78887`
- **Evaluator Version**: `0.5.0` (Schema `1.0.0`)
- **Code Revision**: `4c4825d`
- **Deterministic Results SHA-256**: `5712b4389e7ec4c232c8087ac91f72667ec7f189d65d637963a8619203037a07`
- **Workspace Scope Validated**: `True` (verified=`8`, unverified=`0`)

## Execution Summary

- **Components Executed**: `retrieval`
- **Total Examples**: `9`
- **Evaluated Examples**: `8`
- **Skipped Examples**: `1` (`{"pending_annotation": 1}`)

### Retrieval Metrics (`semantic`)

| Metric | Value | Evaluated | Skipped |
|---|---:|---:|---:|
| `mrr` | 0.7417 | 8 | 0 |
| `recall@1` | 0.0865 | 8 | 0 |
| `capped_recall@1` | 0.6250 | 8 | 0 |
| `precision@1` | 0.6250 | 8 | 0 |
| `ndcg@1` | 0.5417 | 8 | 0 |
| `recall@3` | 0.1939 | 8 | 0 |
| `capped_recall@3` | 0.4583 | 8 | 0 |
| `precision@3` | 0.4583 | 8 | 0 |
| `ndcg@3` | 0.4413 | 8 | 0 |
| `recall@5` | 0.2701 | 8 | 0 |
| `capped_recall@5` | 0.3750 | 8 | 0 |
| `precision@5` | 0.3750 | 8 | 0 |
| `ndcg@5` | 0.3985 | 8 | 0 |
| `recall@10` | 0.4192 | 8 | 0 |
| `capped_recall@10` | 0.4192 | 8 | 0 |
| `precision@10` | 0.2875 | 8 | 0 |
| `ndcg@10` | 0.4337 | 8 | 0 |

## Per-Category Breakdown

- **cross_video_concept**: `retrieval.mrr=0.1000`, `retrieval.ndcg@1=0.0000`, `retrieval.recall@1=0.0000`
- **multi_segment_synthesis**: `retrieval.mrr=0.6667`, `retrieval.ndcg@1=0.5000`, `retrieval.recall@1=0.0500`
- **single_video_factual**: `retrieval.mrr=0.9000`, `retrieval.ndcg@1=0.6667`, `retrieval.recall@1=0.1183`

## Per-Difficulty Breakdown

- **easy**: `retrieval.mrr=0.5000`, `retrieval.ndcg@1=0.0000`, `retrieval.recall@1=0.0000`
- **hard**: `retrieval.mrr=1.0000`, `retrieval.ndcg@1=1.0000`, `retrieval.recall@1=0.1000`
- **medium**: `retrieval.mrr=0.7389`, `retrieval.ndcg@1=0.5556`, `retrieval.recall@1=0.0986`

## Telemetry

- **Telemetry Enabled**: `True`
- **Evaluation Latency (ms)**: `5.726` | **Total Duration (ms)**: `11.3396`
- **Retrieval Latency Available**: `True` (samples=`8`, unavailable=`0`)

## Limitations

- Offline deterministic evaluation over supplied retrieval results; metrics do not demonstrate live database/Gemini retrieval performance.
- Dataset relevance evaluated against 'vidscope_kg_gold_v2' v2.0.0.
- All 8 evaluated example(s) passed expected-workspace ('f120db6e-45eb-4943-bb35-aad1a70f69f7') and selected-video scope validation via production adapters.
