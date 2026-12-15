# VIDSCOPE AI Evaluation Report — `vidscope_contradictions_v1` v1.1.0

## Run Metadata & Reproducibility

- **Run ID**: `eval_0e452bb640db`
- **Timestamp (UTC)**: `2026-12-15T07:07:12.956466Z`
- **Evaluation Mode**: `offline`
- **Input Provenance**: `actual_application_output`
- **Dataset SHA-256**: `1dd9852807112a4c48b5b845b1ddd0976114999befd9a6e406c1bf96aceda273`
- **Evaluator Version**: `0.5.0` (Schema `1.0.0`)
- **Code Revision**: `d991bf8`
- **Deterministic Results SHA-256**: `978a6ec587bef286b6e65fe743609068f15fda95a7a7a89b231c40f7478db28b`
- **Workspace Scope Validated**: `True` (verified=`4`, unverified=`0`)

## Execution Summary

- **Components Executed**: `retrieval`
- **Total Examples**: `6`
- **Evaluated Examples**: `4`
- **Skipped Examples**: `2` (`{"empty_relevance_set": 1, "pending_annotation": 1}`)

### Retrieval Metrics (`keyword`)

| Metric | Value | Evaluated | Skipped |
|---|---:|---:|---:|
| `mrr` | 0.6250 | 4 | 0 |
| `recall@1` | 0.0833 | 4 | 0 |
| `capped_recall@1` | 0.5000 | 4 | 0 |
| `precision@1` | 0.5000 | 4 | 0 |
| `ndcg@1` | 0.5000 | 4 | 0 |
| `recall@3` | 0.1894 | 4 | 0 |
| `capped_recall@3` | 0.4167 | 4 | 0 |
| `precision@3` | 0.4167 | 4 | 0 |
| `ndcg@3` | 0.3920 | 4 | 0 |
| `recall@5` | 0.2538 | 4 | 0 |
| `capped_recall@5` | 0.3500 | 4 | 0 |
| `precision@5` | 0.3500 | 4 | 0 |
| `ndcg@5` | 0.3622 | 4 | 0 |
| `recall@10` | 0.2955 | 4 | 0 |
| `capped_recall@10` | 0.3000 | 4 | 0 |
| `precision@10` | 0.2000 | 4 | 0 |
| `ndcg@10` | 0.3639 | 4 | 0 |

## Per-Category Breakdown

- **cross_video_concept**: `retrieval.mrr=1.0000`, `retrieval.ndcg@1=1.0000`, `retrieval.recall@1=0.1667`
- **different_perspectives**: `retrieval.mrr=0.5000`, `retrieval.ndcg@1=0.3333`, `retrieval.recall@1=0.0556`

## Per-Difficulty Breakdown

- **hard**: `retrieval.mrr=0.5000`, `retrieval.ndcg@1=0.3333`, `retrieval.recall@1=0.0556`
- **medium**: `retrieval.mrr=1.0000`, `retrieval.ndcg@1=1.0000`, `retrieval.recall@1=0.1667`

## Telemetry

- **Telemetry Enabled**: `True`
- **Evaluation Latency (ms)**: `6.5085` | **Total Duration (ms)**: `10.3733`
- **Retrieval Latency Available**: `True` (samples=`5`, unavailable=`0`)

## Limitations

- Offline deterministic evaluation over supplied retrieval results; metrics do not demonstrate live database/Gemini retrieval performance.
- Dataset relevance evaluated against 'vidscope_contradictions_v1' v1.1.0.
- Examples with empty relevant_segment_ids are accounted under skipped_examples and excluded from recall/MRR/nDCG denominators.
- All 4 evaluated example(s) passed expected-workspace ('1ab862ed-1527-4bb1-aa27-ba978024a0b8') and selected-video scope validation via production adapters.
