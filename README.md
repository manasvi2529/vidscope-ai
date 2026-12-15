# VIDSCOPE AI — Multi-Video Intelligence & Evidence Analysis Platform

**VIDSCOPE AI** is a workspace-isolated multi-video Retrieval-Augmented Generation (RAG), knowledge graph, and deterministic evaluation platform built with **Python**, **Streamlit**, **Neon PostgreSQL 18 (`pgvector`)**, **SQLAlchemy 2.0**, **Alembic**, and **Google Gemini**.

---

## 1. Project Overview

**VIDSCOPE AI** is a workspace-isolated multi-video Retrieval-Augmented Generation (RAG), knowledge graph, and deterministic evaluation platform built with **Python**, **Streamlit**, **Neon PostgreSQL 18 (`pgvector`)**, **SQLAlchemy 2.0**, **Alembic**, and **Google Gemini**.

---

## 2. Problem Statement

Conventional single-document RAG pipelines break down when researching multi-lecture or multi-creator video corpora:
- Plain text chunking strips timestamps and source URLs, preventing frame-accurate verification.
- Cross-video queries frequently mix unrelated workspaces or silently fabricate consensus across distinct speakers.
- Naive PostgreSQL full-text queries fail with zero recall on short subtitle cues when natural-language questions require all tokens via logical `AND`.
- Most student RAG projects lack reproducible ground-truth benchmarks, abstention testing, or quota-safe error handling.

---

## 3. Main Differentiators

- **Auditable Segment-Level Provenance:** Every answer, comparison point, contradiction candidate, knowledge graph edge, and research report claim resolves to persistent PostgreSQL `transcript_segments.id` records and timestamped YouTube URLs (`?t=...`).
- **Workspace Isolation Enforced in SQL & Evaluators:** Composite `(id, workspace_id)` foreign keys protect graph integrity, retrieval queries filter `Video.workspace_id`, and strict evaluation mode rejects unverified raw inputs.
- **Deterministic Offline Evaluation & Abstention Rigor:** Includes checksummed `v1.1.0` and `v2.0.0` datasets (`needs_annotation` preserved where conflicts are absent), quota-safe error handling, and transparent reporting without fabricated metrics.

---

## 3. Key Features

- **YouTube Ingestion & Fallback Uploads:** Parses `youtube.com/watch?v=`, `youtu.be/`, `/shorts/`, `/live/`, and `/embed/` URLs; extracts accessible captions and public metadata; falls back cleanly to `.srt`, `.vtt`, `.txt`, and `.json` uploads (5 MiB limit + path sanitization) when captions are unavailable.
- **Embeddings & Hybrid Retrieval:** `gemini-embedding-001` (1536d L2-normalized vectors, LRU query cache) + `pgvector` cosine HNSW + PostgreSQL 18 GIN full-text search with Day 6 relaxed quorum/IDF/bigram/window scoring + Reciprocal Rank Fusion (`fuse_rrf`) + SQL `ROW_NUMBER()` multi-video batching.
- **Evidence-Grounded Q&A & Contradiction Analysis:** Deduplicated multi-video evidence context, strict `E1..En` citation verification, explicit abstention on missing evidence, and cautious five-way contradiction classification.
- **Workspace Knowledge Graph & Cited Reports:** Normalized PostgreSQL graph (`knowledge_nodes`, `knowledge_edges`, `knowledge_evidence`, `kg_extraction_checkpoints`) with composite workspace foreign keys, SVG subgraph preview, Markdown export, and XSS-escaped standalone HTML export.
- **Evaluation & Benchmark Dashboard:** Reproducible `v1.1.0` and `v2.0.0` datasets, SHA-256 dataset checksums, measured latency telemetry, and read-only Streamlit Evaluation Benchmarks explorer.

---

## 4. Architecture Overview

```text
YouTube / Transcript Upload
  -> Ingestion Pipeline (URL Validation, Metadata, Captions / Upload Fallback)
  -> Transcript Storage (Neon PostgreSQL 18: workspaces, videos, transcript_segments)
  -> Embedding Pipeline (gemini-embedding-001, 1536d L2-normalized, resumable backfill)
  -> Neon PostgreSQL + pgvector (HNSW vector index + GIN tsvector('simple'))
  -> Keyword / Semantic / Hybrid Retrieval (Query Builder + RRF + Multi-Video Batching)
  -> Evidence-grounded Q&A (CitationValidator + SufficiencyEvaluator + ContradictionDetector)
  -> Knowledge Graph and Research Reports (Provenance-locked Entities/Edges + MD/HTML Export)
  -> Evaluation Framework (v1.1.0 / v2.0.0 Datasets, Metrics, Unified Runner & Benchmark UI)
```

See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) for schema migrations (`0001`–`0004`) and module contracts.

---

## 5. Technology Stack

- **Frontend:** Streamlit (`>=1.42.0`)
- **Database & Vector Search:** Neon PostgreSQL 18, `pgvector` (`0.8.7`), SQLAlchemy `2.0`, Alembic (`0004_knowledge_graph_reports`)
- **AI & Transcripts:** `google-genai` (`gemini-embedding-001`, `gemini-3.5-flash`), `youtube-transcript-api`, `yt-dlp`, `httpx`, `tenacity`
- **Validation & Testing:** Pydantic v2, `pydantic-settings`, `pytest`, Streamlit `AppTest`

---

## 6. RAG Pipeline, Hybrid Retrieval & Knowledge Graph

- **RAG Pipeline (`ingestion/` -> `answering/`):** Validates YouTube URLs or `.srt`/`.vtt`/`.txt`/`.json` uploads (<= 5 MiB), deduplicates segments per workspace via SHA-256, retrieves evidence through `MultiVideoEvidenceRetriever`, scores sufficiency (`SufficiencyEvaluator`), prompts Gemini with transient `E1..En` handles, validates every returned ID inside `CitationValidator`, and explicitly abstains when evidence is missing.
- **Hybrid Retrieval (`retrieval/`):** Pairs 1536d L2-normalized `gemini-embedding-001` cosine HNSW search (`SemanticSearchService`) with relaxed quorum/IDF/bigram/window PostgreSQL 18 GIN full-text search (`KeywordSearchService` + `query_builder.py`, `simple` FTS config), merged via scale-invariant Reciprocal Rank Fusion (`fuse_rrf`) and batched SQL `ROW_NUMBER()` multi-video partitioning.
- **Knowledge Graph & Cited Reports (`knowledge/`, `reports/`):** Extracts `explicit`, `paraphrased`, and `model_inferred` nodes and edges into PostgreSQL tables (`0004_knowledge_graph_reports`) protected by composite workspace foreign keys, renders an interactive SVG subgraph preview, and exports Markdown or XSS-escaped HTML briefs.

---

## 7. Installation Instructions (Windows PowerShell)

```powershell
git clone <your-repo-url>
cd vidscope-ai
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install --upgrade pip
pip install -r requirements.txt
pip install -e . --no-deps
```

---

## 8. Environment Configuration

```powershell
Copy-Item .env.example .env
```

Populate `.env` (never commit `.env` or `.streamlit/secrets.toml`):
- `DATABASE_URL` — Neon pooled connection URL (`sslmode=require`)
- `DATABASE_URL_UNPOOLED` — Neon direct connection URL (for Alembic DDL migrations)
- `GOOGLE_API_KEY` — Google Gemini API key (optional when running Keyword-only search or offline tests)

---

## 9. Database Setup & Migrations

```powershell
# Verify runtime environment & Neon pgvector connectivity
.\.venv\Scripts\python.exe -m vidscope.core.health

# Apply schema migrations (0001 -> 0004_knowledge_graph_reports)
.\.venv\Scripts\alembic.exe upgrade head
```

---

## 10. Application Startup Instructions

```powershell
.\.venv\Scripts\streamlit.exe run app.py
```

Open `http://localhost:8501`.

---

## 11. Evaluation Methodology & Benchmarks

### Evaluation Methodology
- Evaluates retrieval (`MRR`, `Recall@K`, `CappedRecall@K`, `Precision@K`, `nDCG@K`), citation fidelity, abstention accuracy, contradiction classification, and knowledge graph extraction deterministically offline (`UnifiedEvaluationRunner`) with SHA-256 dataset checksums and strict workspace-scope provenance validation.
- Keeps frozen `v1.1.0` benchmarks on `Default Workspace` separated from 5-video multi-creator `v2.0.0` datasets on isolated `eval-corpus-v2`, marking unexecuted or quota-blocked runs transparently as `unavailable`.

```powershell
# Run offline evaluation suite (zero API or DB calls)
.\.venv\Scripts\python.exe -m pytest tests/evaluation -q

# Run full offline regression suite
.\.venv\Scripts\python.exe -m pytest -m "not integration" -q

# Inspect evaluation CLI options
.\.venv\Scripts\python.exe -m vidscope.evaluation.runner --help
```

### Measured Keyword Benchmark Progression (Neon PostgreSQL 18)

| Dataset | Version | Workspace / Scope | Mode | Day 5 MRR | Day 6 MRR | Day 7 MRR | Day 7 Recall@10 | Day 7 Mean Latency |
| :--- | :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| `vidscope_gold_v1` | `1.1.0` | Default Workspace (2 videos) | `keyword` | `0.0000` | `0.8472` | `0.8472` | `0.5008` | `774.5 ms` |
| `vidscope_contradictions_v1` | `1.1.0` | Default Workspace (2 videos) | `keyword` | `0.1250` | `0.6250` | `0.6250` | `0.2955` | `737.4 ms` |
| `vidscope_kg_gold_v1` | `1.1.0` | Default Workspace (2 videos) | `keyword` | `0.0000` | `0.7000` | `0.7000` | `0.2950` | `679.7 ms` |
| `vidscope_gold_v2` | `2.0.0` | `eval-corpus-v2` (5 videos, 2 creators) | `keyword` | — | — | `0.7647` | `0.4728` | `704.3 ms` |
| `vidscope_contradictions_v2` | `2.0.0` | `eval-corpus-v2` (5 videos, 2 creators) | `keyword` | — | — | `0.5313` | `0.3602` | `697.5 ms` |
| `vidscope_kg_gold_v2` | `2.0.0` | `eval-corpus-v2` (5 videos, 2 creators) | `keyword` | — | — | `0.7292` | `0.3713` | `684.6 ms` |

---

## 12. Deployment Instructions

- **Docker:** `docker build -t vidscope-ai:latest .` and `docker run --rm -p 8501:8501 -e DATABASE_URL=... -e GOOGLE_API_KEY=... vidscope-ai:latest`
- **Streamlit Community Cloud:** Connect GitHub repository, set entrypoint to `app.py`, configure `DATABASE_URL` and `GOOGLE_API_KEY` in Secrets (`.streamlit/config.toml` already enforces XSRF protection, 5 MiB upload cap, and `showErrorDetails = false`).
- **Render:** Use [`render.yaml`](render.yaml) (Docker runtime with `/_stcore/health`).

See [docs/DEPLOYMENT_AND_TROUBLESHOOTING.md](docs/DEPLOYMENT_AND_TROUBLESHOOTING.md) for details.

---

## 13. Screenshots (Live Local Streamlit + Neon PostgreSQL 18)

| View | Capture |
| :--- | :--- |
| Main Ingestion & Neon Status | ![Main Ingestion](docs/assets/01_main_ingestion.png) |
| Multi-Creator Ingested Library | ![Ingested Library](docs/assets/02_ingested_library.png) |
| Timestamped Transcript Browser | ![Transcript Segments](docs/assets/02b_transcript_segments.png) |
| Live Multi-Video Keyword Search | ![Keyword Search Results](docs/assets/03_keyword_search_results.png) |
| Research Intelligence Tabs | ![Research Intelligence](docs/assets/04_research_intelligence.png) |
| Knowledge Graph Explorer | ![Knowledge Graph](docs/assets/05_knowledge_graph.png) |
| Evidence-Backed Research Reports | ![Research Reports](docs/assets/06_research_reports.png) |
| Measured Benchmark Results | ![Evaluation Benchmarks](docs/assets/07b_evaluation_benchmarks_measured.png) |

---

## 14. Known Limitations

- **Gemini Free Tier Embedding Quota:** On `eval-corpus-v2`, `950 / 1,178` transcript segments are completed (`228` remain failed/resumable in `Ilg3gGewQ5U` and `IHZwWFHWa-w`); live Semantic/Hybrid `v2.0.0` benchmarks remain blocked (`unavailable`) until the Gemini Free Tier `1,000` RPD limit resets or billing is enabled.
- **Hosted YouTube Caption Blocking:** Cloud datacenter IPs may encounter YouTube rate limiting (`RequestBlocked`), making the `.srt`/`.vtt`/`.txt`/`.json` fallback uploader essential in production.
- **Unannotated Positive Conflict Cases:** Neither 3Blue1Brown Chapters 1–3 nor the two StatQuest lectures contain genuine factual contradictions, so `VG-14` and `CONTRA-06` remain honestly marked `needs_annotation`.
- **Lexical Answer Matching:** Deterministic `AnswerEvaluator` handles contractions and negation windows without an LLM, so deep semantic paraphrases still require optional opt-in LLM judging or human review.

---

## 15. Future Improvements

- Complete the remaining `228` `eval-corpus-v2` embeddings after quota reset (`~13:30:01+05:30`) and publish live Semantic vs. Hybrid RRF `v2.0.0` comparison baselines.
- Add genuine curated positive-contradiction video pairs to resolve `CONTRA-06` and `VG-14`.
- Run container smoke verification (`docker build` + `docker run`) and remote GitHub Actions CI upon repository push.

---

## 16. Documentation & Final Release Reports

- [Final Release Audit](FINAL_RELEASE_AUDIT.md)
- [Day 7 Final Semantic & Hybrid Benchmark Report](DAY7_FINAL_SEMANTIC_HYBRID_BENCHMARK_REPORT.md)
- [Final Testing & Reliability Report](FINAL_TESTING_AND_RELIABILITY_REPORT.md)
- [Final Deployment Readiness Report](FINAL_DEPLOYMENT_READINESS_REPORT.md)
- [Final Portfolio & 25-Q&A Interview Guide](FINAL_PORTFOLIO_AND_INTERVIEW_GUIDE.md)
- [Final Project Completion Report](FINAL_PROJECT_COMPLETION_REPORT.md)
- [System Architecture](docs/ARCHITECTURE.md) | [Evaluation Guide](docs/EVALUATION.md) | [Deployment Guide](docs/DEPLOYMENT_AND_TROUBLESHOOTING.md) | [Demo Script](docs/DEMO_SCRIPT.md)
