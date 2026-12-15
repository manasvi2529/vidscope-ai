# VIDSCOPE AI Evaluation Report — `vidscope_kg_gold_v1` v1.1.0

## Run Metadata & Reproducibility

- **Run ID**: `eval_b126725b5059`
- **Timestamp (UTC)**: `2026-12-15T07:07:17.378486Z`
- **Evaluation Mode**: `offline`
- **Input Provenance**: `actual_application_output`
- **Dataset SHA-256**: `b2f9bc6d6896b12d58c0ca3c14e334593899db16a31fb9a04958673260dbe8b0`
- **Evaluator Version**: `0.5.0` (Schema `1.0.0`)
- **Code Revision**: `d991bf8`
- **Deterministic Results SHA-256**: `882557e0c0c646068269374e5bff3b2ba8333cbb6348747f491c06076acbea67`
- **Workspace Scope Validated**: `True` (verified=`5`, unverified=`0`)

## Execution Summary

- **Components Executed**: `retrieval`
- **Total Examples**: `6`
- **Evaluated Examples**: `5`
- **Skipped Examples**: `1` (`{"pending_annotation": 1}`)

### Retrieval Metrics (`keyword`)

| Metric | Value | Evaluated | Skipped |
|---|---:|---:|---:|
| `mrr` | 0.7000 | 5 | 0 |
| `recall@1` | 0.0850 | 5 | 0 |
| `capped_recall@1` | 0.6000 | 5 | 0 |
| `precision@1` | 0.6000 | 5 | 0 |
| `ndcg@1` | 0.6000 | 5 | 0 |
| `recall@3` | 0.2000 | 5 | 0 |
| `capped_recall@3` | 0.5333 | 5 | 0 |
| `precision@3` | 0.5333 | 5 | 0 |
| `ndcg@3` | 0.5531 | 5 | 0 |
| `recall@5` | 0.2250 | 5 | 0 |
| `capped_recall@5` | 0.3600 | 5 | 0 |
| `precision@5` | 0.3600 | 5 | 0 |
| `ndcg@5` | 0.4260 | 5 | 0 |
| `recall@10` | 0.2950 | 5 | 0 |
| `capped_recall@10` | 0.2950 | 5 | 0 |
| `precision@10` | 0.2400 | 5 | 0 |
| `ndcg@10` | 0.3861 | 5 | 0 |

## Per-Category Breakdown

- **cross_video_concept**: `retrieval.mrr=0.5000`, `retrieval.ndcg@1=0.0000`, `retrieval.recall@1=0.0000`
- **multi_segment_synthesis**: `retrieval.mrr=1.0000`, `retrieval.ndcg@1=1.0000`, `retrieval.recall@1=0.1000`
- **single_video_factual**: `retrieval.mrr=0.6667`, `retrieval.ndcg@1=0.6667`, `retrieval.recall@1=0.1083`

## Per-Difficulty Breakdown

- **easy**: `retrieval.mrr=1.0000`, `retrieval.ndcg@1=1.0000`, `retrieval.recall@1=0.2000`
- **hard**: `retrieval.mrr=0.0000`, `retrieval.ndcg@1=0.0000`, `retrieval.recall@1=0.0000`
- **medium**: `retrieval.mrr=0.8333`, `retrieval.ndcg@1=0.6667`, `retrieval.recall@1=0.0750`

## Telemetry

- **Telemetry Enabled**: `True`
- **Evaluation Latency (ms)**: `16.4796` | **Total Duration (ms)**: `25.6683`
- **Retrieval Latency Available**: `True` (samples=`5`, unavailable=`0`)

## Limitations

- Offline deterministic evaluation over supplied retrieval results; metrics do not demonstrate live database/Gemini retrieval performance.
- Dataset relevance evaluated against 'vidscope_kg_gold_v1' v1.1.0.
- All 5 evaluated example(s) passed expected-workspace ('1ab862ed-1527-4bb1-aa27-ba978024a0b8') and selected-video scope validation via production adapters.
