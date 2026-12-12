# VIDSCOPE AI Evaluation Report — `vidscope_contradictions_v1` v1.1.0

## Run Metadata & Reproducibility

- **Run ID**: `eval_72420de3b460`
- **Timestamp (UTC)**: `2026-12-10T17:06:08.309607Z`
- **Evaluation Mode**: `offline`
- **Input Provenance**: `actual_application_output`
- **Dataset SHA-256**: `1dd9852807112a4c48b5b845b1ddd0976114999befd9a6e406c1bf96aceda273`
- **Evaluator Version**: `0.5.0` (Schema `1.0.0`)
- **Code Revision**: `eac60c6`
- **Deterministic Results SHA-256**: `0ca809a328ab3a0fdbfe98c0d6c46811d1416131edd4b1197173f927d3858264`
- **Workspace Scope Validated**: `True` (verified=`4`, unverified=`0`)

## Execution Summary

- **Components Executed**: `retrieval`
- **Total Examples**: `6`
- **Evaluated Examples**: `4`
- **Skipped Examples**: `2` (`{"empty_relevance_set": 1, "pending_annotation": 1}`)

### Retrieval Metrics (`keyword`)

| Metric | Value | Evaluated | Skipped |
|---|---:|---:|---:|
| `mrr` | 0.1250 | 4 | 0 |
| `recall@1` | 0.0000 | 4 | 0 |
| `capped_recall@1` | 0.0000 | 4 | 0 |
| `precision@1` | 0.0000 | 4 | 0 |
| `ndcg@1` | 0.0000 | 4 | 0 |
| `recall@3` | 0.0833 | 4 | 0 |
| `capped_recall@3` | 0.1667 | 4 | 0 |
| `precision@3` | 0.1667 | 4 | 0 |
| `ndcg@3` | 0.1327 | 4 | 0 |
| `recall@5` | 0.0833 | 4 | 0 |
| `capped_recall@5` | 0.1000 | 4 | 0 |
| `precision@5` | 0.1000 | 4 | 0 |
| `ndcg@5` | 0.1051 | 4 | 0 |
| `recall@10` | 0.0833 | 4 | 0 |
| `capped_recall@10` | 0.0833 | 4 | 0 |
| `precision@10` | 0.0500 | 4 | 0 |
| `ndcg@10` | 0.1006 | 4 | 0 |

## Per-Category Breakdown

- **cross_video_concept**: `retrieval.mrr=0.0000`, `retrieval.ndcg@1=0.0000`, `retrieval.recall@1=0.0000`
- **different_perspectives**: `retrieval.mrr=0.1667`, `retrieval.ndcg@1=0.0000`, `retrieval.recall@1=0.0000`

## Per-Difficulty Breakdown

- **hard**: `retrieval.mrr=0.1667`, `retrieval.ndcg@1=0.0000`, `retrieval.recall@1=0.0000`
- **medium**: `retrieval.mrr=0.0000`, `retrieval.ndcg@1=0.0000`, `retrieval.recall@1=0.0000`

## Telemetry

- **Telemetry Enabled**: `True`
- **Evaluation Latency (ms)**: `3.1773` | **Total Duration (ms)**: `6.6614`
- **Retrieval Latency Available**: `False` (samples=`0`, unavailable=`5`)

## Limitations

- Offline deterministic evaluation over supplied retrieval results; metrics do not demonstrate live database/Gemini retrieval performance.
- Dataset relevance evaluated against 'vidscope_contradictions_v1' v1.1.0.
- Examples with empty relevant_segment_ids are accounted under skipped_examples and excluded from recall/MRR/nDCG denominators.
- All 4 evaluated example(s) passed expected-workspace ('1ab862ed-1527-4bb1-aa27-ba978024a0b8') and selected-video scope validation via production adapters.
