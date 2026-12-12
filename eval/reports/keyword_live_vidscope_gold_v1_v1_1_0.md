# VIDSCOPE AI Evaluation Report — `vidscope_gold_v1` v1.1.0

## Run Metadata & Reproducibility

- **Run ID**: `eval_20721a7f599e`
- **Timestamp (UTC)**: `2026-12-10T17:06:03.710414Z`
- **Evaluation Mode**: `offline`
- **Input Provenance**: `actual_application_output`
- **Dataset SHA-256**: `7175fef60ed8d0d66f26e518c333644f745a58cfdc3a21b5838c26ad3ca66b1a`
- **Evaluator Version**: `0.5.0` (Schema `1.0.0`)
- **Code Revision**: `eac60c6`
- **Deterministic Results SHA-256**: `2c3085665201ddd3c9715757a4cb5ab05e5ebd8c4522cf6e5763b9f28caf44c3`
- **Workspace Scope Validated**: `True` (verified=`12`, unverified=`0`)

## Execution Summary

- **Components Executed**: `retrieval`
- **Total Examples**: `14`
- **Evaluated Examples**: `12`
- **Skipped Examples**: `2` (`{"empty_relevance_set": 1, "pending_annotation": 1}`)

### Retrieval Metrics (`keyword`)

| Metric | Value | Evaluated | Skipped |
|---|---:|---:|---:|
| `mrr` | 0.0000 | 12 | 0 |
| `recall@1` | 0.0000 | 12 | 0 |
| `capped_recall@1` | 0.0000 | 12 | 0 |
| `precision@1` | 0.0000 | 12 | 0 |
| `ndcg@1` | 0.0000 | 12 | 0 |
| `recall@3` | 0.0000 | 12 | 0 |
| `capped_recall@3` | 0.0000 | 12 | 0 |
| `precision@3` | 0.0000 | 12 | 0 |
| `ndcg@3` | 0.0000 | 12 | 0 |
| `recall@5` | 0.0000 | 12 | 0 |
| `capped_recall@5` | 0.0000 | 12 | 0 |
| `precision@5` | 0.0000 | 12 | 0 |
| `ndcg@5` | 0.0000 | 12 | 0 |
| `recall@10` | 0.0000 | 12 | 0 |
| `capped_recall@10` | 0.0000 | 12 | 0 |
| `precision@10` | 0.0000 | 12 | 0 |
| `ndcg@10` | 0.0000 | 12 | 0 |

## Per-Category Breakdown

- **cross_video_concept**: `retrieval.mrr=0.0000`, `retrieval.ndcg@1=0.0000`, `retrieval.recall@1=0.0000`
- **different_perspectives**: `retrieval.mrr=0.0000`, `retrieval.ndcg@1=0.0000`, `retrieval.recall@1=0.0000`
- **insufficient_evidence**: `retrieval.mrr=0.0000`, `retrieval.ndcg@1=0.0000`, `retrieval.recall@1=0.0000`
- **misleading_assumption**: `retrieval.mrr=0.0000`, `retrieval.ndcg@1=0.0000`, `retrieval.recall@1=0.0000`
- **multi_segment_synthesis**: `retrieval.mrr=0.0000`, `retrieval.ndcg@1=0.0000`, `retrieval.recall@1=0.0000`
- **multi_video_factual**: `retrieval.mrr=0.0000`, `retrieval.ndcg@1=0.0000`, `retrieval.recall@1=0.0000`
- **single_video_factual**: `retrieval.mrr=0.0000`, `retrieval.ndcg@1=0.0000`, `retrieval.recall@1=0.0000`
- **timestamp_and_citation**: `retrieval.mrr=0.0000`, `retrieval.ndcg@1=0.0000`, `retrieval.recall@1=0.0000`

## Per-Difficulty Breakdown

- **easy**: `retrieval.mrr=0.0000`, `retrieval.ndcg@1=0.0000`, `retrieval.recall@1=0.0000`
- **hard**: `retrieval.mrr=0.0000`, `retrieval.ndcg@1=0.0000`, `retrieval.recall@1=0.0000`
- **medium**: `retrieval.mrr=0.0000`, `retrieval.ndcg@1=0.0000`, `retrieval.recall@1=0.0000`

## Telemetry

- **Telemetry Enabled**: `True`
- **Evaluation Latency (ms)**: `4.0884` | **Total Duration (ms)**: `7.5802`
- **Retrieval Latency Available**: `False` (samples=`0`, unavailable=`13`)

## Limitations

- Offline deterministic evaluation over supplied retrieval results; metrics do not demonstrate live database/Gemini retrieval performance.
- Dataset relevance evaluated against 'vidscope_gold_v1' v1.1.0.
- Examples with empty relevant_segment_ids are accounted under skipped_examples and excluded from recall/MRR/nDCG denominators.
- All 12 evaluated example(s) passed expected-workspace ('1ab862ed-1527-4bb1-aa27-ba978024a0b8') and selected-video scope validation via production adapters.
