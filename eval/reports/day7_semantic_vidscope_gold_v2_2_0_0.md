# VIDSCOPE AI Evaluation Report — `vidscope_gold_v2` v2.0.0

## Run Metadata & Reproducibility

- **Run ID**: `eval_abd025266e83`
- **Timestamp (UTC)**: `2026-12-15T09:37:00.870913Z`
- **Evaluation Mode**: `offline`
- **Input Provenance**: `actual_application_output`
- **Dataset SHA-256**: `1637ecb2e94f26d1b1de6cca795126b3c4d0d6af4451787ee6f8a5962dad7a7b`
- **Evaluator Version**: `0.5.0` (Schema `1.0.0`)
- **Code Revision**: `4c4825d`
- **Deterministic Results SHA-256**: `f756d3ecc33b03a2669399b01540a5a7f8df32c76eaba5c1204669f41d8c7ca3`
- **Workspace Scope Validated**: `True` (verified=`17`, unverified=`0`)

## Execution Summary

- **Components Executed**: `retrieval`
- **Total Examples**: `20`
- **Evaluated Examples**: `17`
- **Skipped Examples**: `3` (`{"empty_relevance_set": 2, "pending_annotation": 1}`)

### Retrieval Metrics (`semantic`)

| Metric | Value | Evaluated | Skipped |
|---|---:|---:|---:|
| `mrr` | 0.7451 | 17 | 0 |
| `recall@1` | 0.1116 | 17 | 0 |
| `capped_recall@1` | 0.5882 | 17 | 0 |
| `precision@1` | 0.5882 | 17 | 0 |
| `ndcg@1` | 0.5098 | 17 | 0 |
| `recall@3` | 0.2716 | 17 | 0 |
| `capped_recall@3` | 0.4902 | 17 | 0 |
| `precision@3` | 0.4902 | 17 | 0 |
| `ndcg@3` | 0.4462 | 17 | 0 |
| `recall@5` | 0.4260 | 17 | 0 |
| `capped_recall@5` | 0.5098 | 17 | 0 |
| `precision@5` | 0.4706 | 17 | 0 |
| `ndcg@5` | 0.4803 | 17 | 0 |
| `recall@10` | 0.5617 | 17 | 0 |
| `capped_recall@10` | 0.5617 | 17 | 0 |
| `precision@10` | 0.3176 | 17 | 0 |
| `ndcg@10` | 0.5216 | 17 | 0 |

## Per-Category Breakdown

- **cross_video_concept**: `retrieval.mrr=0.7500`, `retrieval.ndcg@1=0.6667`, `retrieval.recall@1=0.0952`
- **different_perspectives**: `retrieval.mrr=1.0000`, `retrieval.ndcg@1=1.0000`, `retrieval.recall@1=0.1111`
- **insufficient_evidence**: `retrieval.mrr=1.0000`, `retrieval.ndcg@1=0.3333`, `retrieval.recall@1=0.2000`
- **misleading_assumption**: `retrieval.mrr=1.0000`, `retrieval.ndcg@1=1.0000`, `retrieval.recall@1=0.1429`
- **multi_segment_synthesis**: `retrieval.mrr=0.7500`, `retrieval.ndcg@1=0.5000`, `retrieval.recall@1=0.0625`
- **multi_video_factual**: `retrieval.mrr=0.6250`, `retrieval.ndcg@1=0.5000`, `retrieval.recall@1=0.1250`
- **single_video_factual**: `retrieval.mrr=0.6667`, `retrieval.ndcg@1=0.2667`, `retrieval.recall@1=0.0900`
- **timestamp_and_citation**: `retrieval.mrr=0.6667`, `retrieval.ndcg@1=0.5000`, `retrieval.recall@1=0.1667`

## Per-Difficulty Breakdown

- **easy**: `retrieval.mrr=0.7500`, `retrieval.ndcg@1=0.5000`, `retrieval.recall@1=0.1458`
- **hard**: `retrieval.mrr=0.8125`, `retrieval.ndcg@1=0.7500`, `retrieval.recall@1=0.0992`
- **medium**: `retrieval.mrr=0.7130`, `retrieval.ndcg@1=0.4074`, `retrieval.recall@1=0.1020`

## Telemetry

- **Telemetry Enabled**: `True`
- **Evaluation Latency (ms)**: `15.8485` | **Total Duration (ms)**: `21.3977`
- **Retrieval Latency Available**: `True` (samples=`19`, unavailable=`0`)

## Limitations

- Offline deterministic evaluation over supplied retrieval results; metrics do not demonstrate live database/Gemini retrieval performance.
- Dataset relevance evaluated against 'vidscope_gold_v2' v2.0.0.
- Examples with empty relevant_segment_ids are accounted under skipped_examples and excluded from recall/MRR/nDCG denominators.
- All 17 evaluated example(s) passed expected-workspace ('f120db6e-45eb-4943-bb35-aad1a70f69f7') and selected-video scope validation via production adapters.
