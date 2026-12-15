# VIDSCOPE AI Evaluation Report — `vidscope_gold_v2` v2.0.0

## Run Metadata & Reproducibility

- **Run ID**: `eval_455db771f62e`
- **Timestamp (UTC)**: `2026-12-15T09:37:35.895506Z`
- **Evaluation Mode**: `offline`
- **Input Provenance**: `actual_application_output`
- **Dataset SHA-256**: `1637ecb2e94f26d1b1de6cca795126b3c4d0d6af4451787ee6f8a5962dad7a7b`
- **Evaluator Version**: `0.5.0` (Schema `1.0.0`)
- **Code Revision**: `4c4825d`
- **Deterministic Results SHA-256**: `d430288bbc9a8a226a775b2cdfe0f400e9080b143da35ccd3ff6d0e561a3ed24`
- **Workspace Scope Validated**: `True` (verified=`17`, unverified=`0`)

## Execution Summary

- **Components Executed**: `retrieval`
- **Total Examples**: `20`
- **Evaluated Examples**: `17`
- **Skipped Examples**: `3` (`{"empty_relevance_set": 2, "pending_annotation": 1}`)

### Retrieval Metrics (`hybrid`)

| Metric | Value | Evaluated | Skipped |
|---|---:|---:|---:|
| `mrr` | 0.8039 | 17 | 0 |
| `recall@1` | 0.1238 | 17 | 0 |
| `capped_recall@1` | 0.6471 | 17 | 0 |
| `precision@1` | 0.6471 | 17 | 0 |
| `ndcg@1` | 0.5294 | 17 | 0 |
| `recall@3` | 0.3596 | 17 | 0 |
| `capped_recall@3` | 0.6275 | 17 | 0 |
| `precision@3` | 0.6275 | 17 | 0 |
| `ndcg@3` | 0.5303 | 17 | 0 |
| `recall@5` | 0.4575 | 17 | 0 |
| `capped_recall@5` | 0.5333 | 17 | 0 |
| `precision@5` | 0.4824 | 17 | 0 |
| `ndcg@5` | 0.5068 | 17 | 0 |
| `recall@10` | 0.5437 | 17 | 0 |
| `capped_recall@10` | 0.5437 | 17 | 0 |
| `precision@10` | 0.2941 | 17 | 0 |
| `ndcg@10` | 0.5291 | 17 | 0 |

## Per-Category Breakdown

- **cross_video_concept**: `retrieval.mrr=0.6111`, `retrieval.ndcg@1=0.1111`, `retrieval.recall@1=0.0476`
- **different_perspectives**: `retrieval.mrr=1.0000`, `retrieval.ndcg@1=1.0000`, `retrieval.recall@1=0.1111`
- **insufficient_evidence**: `retrieval.mrr=1.0000`, `retrieval.ndcg@1=0.3333`, `retrieval.recall@1=0.2000`
- **misleading_assumption**: `retrieval.mrr=1.0000`, `retrieval.ndcg@1=1.0000`, `retrieval.recall@1=0.1429`
- **multi_segment_synthesis**: `retrieval.mrr=1.0000`, `retrieval.ndcg@1=1.0000`, `retrieval.recall@1=0.1125`
- **multi_video_factual**: `retrieval.mrr=0.6667`, `retrieval.ndcg@1=0.5000`, `retrieval.recall@1=0.1250`
- **single_video_factual**: `retrieval.mrr=0.7000`, `retrieval.ndcg@1=0.2667`, `retrieval.recall@1=0.0900`
- **timestamp_and_citation**: `retrieval.mrr=1.0000`, `retrieval.ndcg@1=1.0000`, `retrieval.recall@1=0.2917`

## Per-Difficulty Breakdown

- **easy**: `retrieval.mrr=0.7500`, `retrieval.ndcg@1=0.5000`, `retrieval.recall@1=0.1458`
- **hard**: `retrieval.mrr=0.8333`, `retrieval.ndcg@1=0.5833`, `retrieval.recall@1=0.0992`
- **medium**: `retrieval.mrr=0.8148`, `retrieval.ndcg@1=0.5185`, `retrieval.recall@1=0.1250`

## Telemetry

- **Telemetry Enabled**: `True`
- **Evaluation Latency (ms)**: `12.0337` | **Total Duration (ms)**: `18.2247`
- **Retrieval Latency Available**: `True` (samples=`19`, unavailable=`0`)

## Limitations

- Offline deterministic evaluation over supplied retrieval results; metrics do not demonstrate live database/Gemini retrieval performance.
- Dataset relevance evaluated against 'vidscope_gold_v2' v2.0.0.
- Examples with empty relevant_segment_ids are accounted under skipped_examples and excluded from recall/MRR/nDCG denominators.
- All 17 evaluated example(s) passed expected-workspace ('f120db6e-45eb-4943-bb35-aad1a70f69f7') and selected-video scope validation via production adapters.
