# VIDSCOPE AI — Final Testing & Reliability Report (`FINAL_TESTING_AND_RELIABILITY_REPORT.md`)

**Date:** 2026-12-15 (`13:21+05:30`)
**Git HEAD:** `b7c6c7c`
**Migration Head:** `0004_knowledge_graph_reports (head)`

---

## 1. Automated Verification Results

| Command / Check | Scope | Result | Timing / Details |
| :--- | :--- | :---: | :--- |
| `python -m compileall -q src tests app.py` | Syntax & bytecode compile | **PASS** | Exit `0` |
| `python -m vidscope.core.health --offline` | Config + `eval/datasets/*.json` | **PASS** | `ready=True`, `6` datasets found |
| `python -m vidscope.core.health` | Live Neon PostgreSQL + `pgvector` | **PASS** | `ready=True`, `database_connected=True`, `pgvector 0.8.7` |
| `alembic current` | Schema revision integrity | **PASS** | `0004_knowledge_graph_reports (head)` |
| `pytest tests/evaluation -q` | Deterministic evaluation suite | **PASS** | **132 passed in 10.06s** (`0` failed, `0` skipped) |
| `pytest -m "not integration" -q` | Full offline unit, UI & eval regression | **PASS** | **240 passed, 13 deselected in 19.02s** |

### Integration Test Accounting (`13` Deselected Tests)
- The `13` tests marked `@pytest.mark.integration` across `test_retrieval_db.py`, `test_retrieval_integration.py`, `test_day3_integration.py`, `test_day4_integration.py`, `test_integration_live.py`, and `test_streamlit_ui.py` require live Gemini embeddings/generation quota or write temporary integration fixtures to Neon; they were cleanly deselected in `-m "not integration"` rather than executed while Gemini embedding quota (`9m29s` remaining cooldown at `13:20:32+05:30`) was exhausted.

---

## 2. Functional & Reliability Coverage Matrix

| Control / Invariant | Verification Evidence |
| :--- | :--- |
| **Workspace Isolation** | Verified via SQL `Video.workspace_id == ws_uuid`, composite `(id, workspace_id)` KG FKs (`0004`), `MultiVideoEvidenceRetriever` cross-workspace rejection smoke test (`Day 9`), and `RetrievalEvaluator(require_verified_scope=True)` unit suites |
| **Citation Validation** | `CitationValidator` (`test_citation_validator.py`), case-insensitive `[e1]` parsing (`test_answer_evaluator.py`), strict `E1..En` DB resolution |
| **Insufficient-Evidence Abstention** | `SufficiencyEvaluator` + `AnswerEvaluator` verified (`VG-09`, `VG-11`, `VG-20`, `CONTRA-05`, `CONTRA-10`) |
| **Knowledge Graph Provenance** | `KGEvaluator` (`test_contradiction_and_kg_evaluators.py`): enforces `EXPLICIT > PARAPHRASED > MODEL_INFERRED`, rejects `HIGH` confidence on inferred edges, enforces `node_type` on forbidden merges |
| **Research Report Export** | `export_report_markdown` and XSS-escaped `export_report_html` verified via `test_research_reports.py`, `test_day4_ui.py`, and Day 9 live export check |
| **Upload Bounds & Path Safety** | `MAX_UPLOAD_BYTES = 5 MiB` and basename traversal stripping verified in `test_day8_production_readiness.py` + `test_fallback.py` |
| **Quota & Error Handling** | Daily quota halts cleanly in 1 attempt (`test_day6_retrieval_and_reliability.py`, `test_gemini_retry.py`, and observed live `950/1,178` backfill halt) |
| **Logging & Secret Redaction** | `sanitize_error_message` and `sanitize_telemetry_text` verified against mock `AIza...` keys and `postgresql://user:pass@...` URIs |
| **UI Rendering (`AppTest` + Browser)** | `test_day4_ui.py`, `test_research_ui.py`, `test_day8_production_readiness.py` (`6 passed`) + live Playwright/Chromium tour (`0` console/UI errors across all tabs at `http://127.0.0.1:8501`) |
| **CI Workflow (`.github/workflows/ci.yml`)** | Static workflow verified; remote GitHub Actions execution awaits push approval |
