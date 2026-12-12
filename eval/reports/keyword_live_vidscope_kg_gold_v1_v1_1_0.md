# VIDSCOPE AI Evaluation Report — `vidscope_kg_gold_v1` v1.1.0

## Run Metadata & Reproducibility

- **Run ID**: `eval_e8cd65256b1a`
- **Timestamp (UTC)**: `2026-12-10T17:06:11.947865Z`
- **Evaluation Mode**: `offline`
- **Input Provenance**: `actual_application_output`
- **Dataset SHA-256**: `b2f9bc6d6896b12d58c0ca3c14e334593899db16a31fb9a04958673260dbe8b0`
- **Evaluator Version**: `0.5.0` (Schema `1.0.0`)
- **Code Revision**: `eac60c6`
- **Deterministic Results SHA-256**: `bd0f9b5b94d32f1a513b0d90b5511ceea115fb136905570336dadae7cb605aaa`
- **Workspace Scope Validated**: `True` (verified=`5`, unverified=`0`)

## Execution Summary

- **Components Executed**: `retrieval`
- **Total Examples**: `6`
- **Evaluated Examples**: `5`
- **Skipped Examples**: `1` (`{"pending_annotation": 1}`)

### Retrieval Metrics (`keyword`)

| Metric | Value | Evaluated | Skipped |
|---|---:|---:|---:|
| `mrr` | 0.0000 | 5 | 0 |
| `recall@1` | 0.0000 | 5 | 0 |
| `capped_recall@1` | 0.0000 | 5 | 0 |
| `precision@1` | 0.0000 | 5 | 0 |
| `ndcg@1` | 0.0000 | 5 | 0 |
| `recall@3` | 0.0000 | 5 | 0 |
| `capped_recall@3` | 0.0000 | 5 | 0 |
| `precision@3` | 0.0000 | 5 | 0 |
| `ndcg@3` | 0.0000 | 5 | 0 |
| `recall@5` | 0.0000 | 5 | 0 |
| `capped_recall@5` | 0.0000 | 5 | 0 |
| `precision@5` | 0.0000 | 5 | 0 |
| `ndcg@5` | 0.0000 | 5 | 0 |
| `recall@10` | 0.0000 | 5 | 0 |
| `capped_recall@10` | 0.0000 | 5 | 0 |
| `precision@10` | 0.0000 | 5 | 0 |
| `ndcg@10` | 0.0000 | 5 | 0 |

## Per-Category Breakdown

- **cross_video_concept**: `retrieval.mrr=0.0000`, `retrieval.ndcg@1=0.0000`, `retrieval.recall@1=0.0000`
- **multi_segment_synthesis**: `retrieval.mrr=0.0000`, `retrieval.ndcg@1=0.0000`, `retrieval.recall@1=0.0000`
- **single_video_factual**: `retrieval.mrr=0.0000`, `retrieval.ndcg@1=0.0000`, `retrieval.recall@1=0.0000`

## Per-Difficulty Breakdown

- **easy**: `retrieval.mrr=0.0000`, `retrieval.ndcg@1=0.0000`, `retrieval.recall@1=0.0000`
- **hard**: `retrieval.mrr=0.0000`, `retrieval.ndcg@1=0.0000`, `retrieval.recall@1=0.0000`
- **medium**: `retrieval.mrr=0.0000`, `retrieval.ndcg@1=0.0000`, `retrieval.recall@1=0.0000`

## Telemetry

- **Telemetry Enabled**: `True`
- **Evaluation Latency (ms)**: `1.924` | **Total Duration (ms)**: `5.4013`
- **Retrieval Latency Available**: `False` (samples=`0`, unavailable=`5`)

## Limitations

- Offline deterministic evaluation over supplied retrieval results; metrics do not demonstrate live database/Gemini retrieval performance.
- Dataset relevance evaluated against 'vidscope_kg_gold_v1' v1.1.0.
- All 5 evaluated example(s) passed expected-workspace ('1ab862ed-1527-4bb1-aa27-ba978024a0b8') and selected-video scope validation via production adapters.
