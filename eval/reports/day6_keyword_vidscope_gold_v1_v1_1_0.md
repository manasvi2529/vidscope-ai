# VIDSCOPE AI Evaluation Report — `vidscope_gold_v1` v1.1.0

## Run Metadata & Reproducibility

- **Run ID**: `eval_7c045c2cce3c`
- **Timestamp (UTC)**: `2026-12-12T10:52:34.172555Z`
- **Evaluation Mode**: `offline`
- **Input Provenance**: `actual_application_output`
- **Dataset SHA-256**: `7175fef60ed8d0d66f26e518c333644f745a58cfdc3a21b5838c26ad3ca66b1a`
- **Evaluator Version**: `0.5.0` (Schema `1.0.0`)
- **Code Revision**: `d991bf8`
- **Deterministic Results SHA-256**: `a80418bcd6532c8246ad036dc9178afe98d8bf29a53907f03832911d2b335f0d`
- **Workspace Scope Validated**: `True` (verified=`12`, unverified=`0`)

## Execution Summary

- **Components Executed**: `retrieval`
- **Total Examples**: `14`
- **Evaluated Examples**: `12`
- **Skipped Examples**: `2` (`{"empty_relevance_set": 1, "pending_annotation": 1}`)

### Retrieval Metrics (`keyword`)

| Metric | Value | Evaluated | Skipped |
|---|---:|---:|---:|
| `mrr` | 0.8472 | 12 | 0 |
| `recall@1` | 0.1379 | 12 | 0 |
| `capped_recall@1` | 0.7500 | 12 | 0 |
| `precision@1` | 0.7500 | 12 | 0 |
| `ndcg@1` | 0.6944 | 12 | 0 |
| `recall@3` | 0.3151 | 12 | 0 |
| `capped_recall@3` | 0.6111 | 12 | 0 |
| `precision@3` | 0.6111 | 12 | 0 |
| `ndcg@3` | 0.5500 | 12 | 0 |
| `recall@5` | 0.3806 | 12 | 0 |
| `capped_recall@5` | 0.4736 | 12 | 0 |
| `precision@5` | 0.4333 | 12 | 0 |
| `ndcg@5` | 0.4993 | 12 | 0 |
| `recall@10` | 0.5008 | 12 | 0 |
| `capped_recall@10` | 0.5008 | 12 | 0 |
| `precision@10` | 0.2833 | 12 | 0 |
| `ndcg@10` | 0.5211 | 12 | 0 |

## Per-Category Breakdown

- **cross_video_concept**: `retrieval.mrr=0.6667`, `retrieval.ndcg@1=0.5000`, `retrieval.recall@1=0.0714`
- **different_perspectives**: `retrieval.mrr=1.0000`, `retrieval.ndcg@1=1.0000`, `retrieval.recall@1=0.1111`
- **insufficient_evidence**: `retrieval.mrr=1.0000`, `retrieval.ndcg@1=0.3333`, `retrieval.recall@1=0.2000`
- **misleading_assumption**: `retrieval.mrr=1.0000`, `retrieval.ndcg@1=1.0000`, `retrieval.recall@1=0.1429`
- **multi_segment_synthesis**: `retrieval.mrr=1.0000`, `retrieval.ndcg@1=1.0000`, `retrieval.recall@1=0.1125`
- **multi_video_factual**: `retrieval.mrr=1.0000`, `retrieval.ndcg@1=1.0000`, `retrieval.recall@1=0.2500`
- **single_video_factual**: `retrieval.mrr=0.6111`, `retrieval.ndcg@1=0.3333`, `retrieval.recall@1=0.0833`
- **timestamp_and_citation**: `retrieval.mrr=1.0000`, `retrieval.ndcg@1=1.0000`, `retrieval.recall@1=0.3333`

## Per-Difficulty Breakdown

- **easy**: `retrieval.mrr=0.7778`, `retrieval.ndcg@1=0.6667`, `retrieval.recall@1=0.1944`
- **hard**: `retrieval.mrr=1.0000`, `retrieval.ndcg@1=1.0000`, `retrieval.recall@1=0.1323`
- **medium**: `retrieval.mrr=0.8056`, `retrieval.ndcg@1=0.5556`, `retrieval.recall@1=0.1125`

## Telemetry

- **Telemetry Enabled**: `True`
- **Evaluation Latency (ms)**: `8.3962` | **Total Duration (ms)**: `13.6813`
- **Retrieval Latency Available**: `False` (samples=`0`, unavailable=`13`)

## Limitations

- Offline deterministic evaluation over supplied retrieval results; metrics do not demonstrate live database/Gemini retrieval performance.
- Dataset relevance evaluated against 'vidscope_gold_v1' v1.1.0.
- Examples with empty relevant_segment_ids are accounted under skipped_examples and excluded from recall/MRR/nDCG denominators.
- All 12 evaluated example(s) passed expected-workspace ('1ab862ed-1527-4bb1-aa27-ba978024a0b8') and selected-video scope validation via production adapters.
