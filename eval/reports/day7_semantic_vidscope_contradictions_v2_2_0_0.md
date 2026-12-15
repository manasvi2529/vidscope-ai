# VIDSCOPE AI Evaluation Report — `vidscope_contradictions_v2` v2.0.0

## Run Metadata & Reproducibility

- **Run ID**: `eval_cc43a6c2952e`
- **Timestamp (UTC)**: `2026-12-15T09:37:11.195995Z`
- **Evaluation Mode**: `offline`
- **Input Provenance**: `actual_application_output`
- **Dataset SHA-256**: `91b66db64042f73aace1645f2454caa8c358a6a32de8b58bcbb54571095e2abf`
- **Evaluator Version**: `0.5.0` (Schema `1.0.0`)
- **Code Revision**: `4c4825d`
- **Deterministic Results SHA-256**: `24e87b09f3b13e9d55039d89d44548c4ff2d33cbe63ccbddd2f820643302d237`
- **Workspace Scope Validated**: `True` (verified=`8`, unverified=`0`)

## Execution Summary

- **Components Executed**: `retrieval`
- **Total Examples**: `10`
- **Evaluated Examples**: `8`
- **Skipped Examples**: `2` (`{"empty_relevance_set": 1, "pending_annotation": 1}`)

### Retrieval Metrics (`semantic`)

| Metric | Value | Evaluated | Skipped |
|---|---:|---:|---:|
| `mrr` | 0.4260 | 8 | 0 |
| `recall@1` | 0.0521 | 8 | 0 |
| `capped_recall@1` | 0.2500 | 8 | 0 |
| `precision@1` | 0.2500 | 8 | 0 |
| `ndcg@1` | 0.2500 | 8 | 0 |
| `recall@3` | 0.1250 | 8 | 0 |
| `capped_recall@3` | 0.2083 | 8 | 0 |
| `precision@3` | 0.2083 | 8 | 0 |
| `ndcg@3` | 0.2130 | 8 | 0 |
| `recall@5` | 0.1708 | 8 | 0 |
| `capped_recall@5` | 0.1979 | 8 | 0 |
| `precision@5` | 0.1750 | 8 | 0 |
| `ndcg@5` | 0.2127 | 8 | 0 |
| `recall@10` | 0.2968 | 8 | 0 |
| `capped_recall@10` | 0.3021 | 8 | 0 |
| `precision@10` | 0.1500 | 8 | 0 |
| `ndcg@10` | 0.2639 | 8 | 0 |

## Per-Category Breakdown

- **cross_video_concept**: `retrieval.mrr=0.2250`, `retrieval.ndcg@1=0.0000`, `retrieval.recall@1=0.0000`
- **different_perspectives**: `retrieval.mrr=0.5917`, `retrieval.ndcg@1=0.4000`, `retrieval.recall@1=0.0833`
- **insufficient_evidence**: `retrieval.mrr=0.0000`, `retrieval.ndcg@1=0.0000`, `retrieval.recall@1=0.0000`

## Per-Difficulty Breakdown

- **hard**: `retrieval.mrr=0.5417`, `retrieval.ndcg@1=0.3333`, `retrieval.recall@1=0.0278`
- **medium**: `retrieval.mrr=0.3567`, `retrieval.ndcg@1=0.2000`, `retrieval.recall@1=0.0667`

## Telemetry

- **Telemetry Enabled**: `True`
- **Evaluation Latency (ms)**: `5.497` | **Total Duration (ms)**: `10.2172`
- **Retrieval Latency Available**: `True` (samples=`9`, unavailable=`0`)

## Limitations

- Offline deterministic evaluation over supplied retrieval results; metrics do not demonstrate live database/Gemini retrieval performance.
- Dataset relevance evaluated against 'vidscope_contradictions_v2' v2.0.0.
- Examples with empty relevant_segment_ids are accounted under skipped_examples and excluded from recall/MRR/nDCG denominators.
- All 8 evaluated example(s) passed expected-workspace ('f120db6e-45eb-4943-bb35-aad1a70f69f7') and selected-video scope validation via production adapters.
