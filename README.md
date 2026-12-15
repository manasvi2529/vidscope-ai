# VIDSCOPE AI — Multi-Video Intelligence & Evidence Analysis Platform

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

## 4. Key Features

- **Two Connected Product Experiences:** Opens with a Midnight Navy + Electric Blue SaaS **Public Landing Website** (`landing_view.py`) featuring top navigation, interactive product preview, architectural depth, and live-read benchmark tables; clicking **Launch Workspace** or **Start Investigating** transitions into the compact research **Application Workspace** (`Intelligence Home`, `Video Library`, `Evidence Explorer`, `Evidence Trail`, `Claim & Contradiction Lab`, `Knowledge Map`, `Research Studio`, and `Evaluation Center`).
- **Signature Feature — Evidence Trail:** Traces every investigation along the explicit lineage `Video -> Transcript Segment -> Claim -> Evidence -> Finding`, surfacing supporting vs. conflicting excerpts, YouTube `?t=` jump links, evidence sufficiency, unresolved gaps, and human-review requirements.
- **YouTube Ingestion & Fallback Uploads:** Parses `youtube.com/watch?v=`, `youtu.be/`, `/shorts/`, `/live/`, and `/embed/` URLs; extracts accessible captions and public metadata; falls back cleanly to `.srt`, `.vtt`, `.txt`, and `.json` uploads (5 MiB limit + path sanitization) when captions are unavailable.
- **Embeddings & Hybrid Retrieval:** `gemini-embedding-001` (1536d L2-normalized vectors, LRU query cache) + `pgvector` cosine HNSW + PostgreSQL 18 GIN full-text search with Day 6 relaxed quorum/IDF/bigram/window scoring + Reciprocal Rank Fusion (`fuse_rrf`) + SQL `ROW_NUMBER()` multi-video batching.
- **Evidence-Grounded Q&A & Contradiction Analysis:** Side-by-side Answer Canvas & Evidence Inspector, source-coverage badges (contributing vs. non-contributing videos), strict `E1..En` citation verification, explicit abstention on missing evidence, and cautious classification separating *Different explanations* from *Potential contradictions*.
- **Knowledge Map & Research Studio:** Normalized PostgreSQL graph (`knowledge_nodes`, `knowledge_edges`, `knowledge_evidence`, `kg_extraction_checkpoints`) with composite workspace foreign keys, styled SVG subgraph explorer, and 8-section structured Research Briefs with Markdown and XSS-escaped HTML export.
- **Evaluation Center:** Reproducible `v1.1.0` and `v2.0.0` datasets, SHA-256 dataset checksums, MRR comparison bar visuals, and explicit retrieval vs. answer methodology disclosures.

---

## 5. Architecture Overview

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

## 6. Technology Stack

- **Frontend:** Streamlit (`>=1.42.0`)
- **Database & Vector Search:** Neon PostgreSQL 18, `pgvector` (`0.8.7`), SQLAlchemy `2.0`, Alembic (`0004_knowledge_graph_reports`)
- **AI & Transcripts:** `google-genai` (`gemini-embedding-001`, `gemini-3.5-flash`), `youtube-transcript-api`, `yt-dlp`, `httpx`, `tenacity`
- **Validation & Testing:** Pydantic v2, `pydantic-settings`, `pytest`, Streamlit `AppTest`

---

## 7. RAG Pipeline, Hybrid Retrieval & Knowledge Graph

- **RAG Pipeline (`ingestion/` -> `answering/`):** Validates YouTube URLs or `.srt`/`.vtt`/`.txt`/`.json` uploads (<= 5 MiB), deduplicates segments per workspace via SHA-256, retrieves evidence through `MultiVideoEvidenceRetriever`, scores sufficiency (`SufficiencyEvaluator`), prompts Gemini with transient `E1..En` handles, validates every returned ID inside `CitationValidator`, and explicitly abstains when evidence is missing.
- **Hybrid Retrieval (`retrieval/`):** Pairs 1536d L2-normalized `gemini-embedding-001` cosine HNSW search (`SemanticSearchService`) with relaxed quorum/IDF/bigram/window PostgreSQL 18 GIN full-text search (`KeywordSearchService` + `query_builder.py`, `simple` FTS config), merged via scale-invariant Reciprocal Rank Fusion (`fuse_rrf`) and batched SQL `ROW_NUMBER()` multi-video partitioning.
- **Knowledge Graph & Cited Reports (`knowledge/`, `reports/`):** Extracts `explicit`, `paraphrased`, and `model_inferred` nodes and edges into PostgreSQL tables (`0004_knowledge_graph_reports`) protected by composite workspace foreign keys, renders an interactive SVG subgraph preview, and exports Markdown or XSS-escaped HTML briefs.

---

## 8. Installation Instructions (Windows PowerShell)

```powershell
git clone https://github.com/manasvi2529/vidscope-ai.git
cd vidscope-ai
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install --upgrade pip
pip install -r requirements.txt
pip install -e . --no-deps
```

---

## 9. Environment Configuration

```powershell
Copy-Item .env.example .env
```

Populate `.env` (never commit `.env` or `.streamlit/secrets.toml`):
- `DATABASE_URL` — Neon pooled connection URL (`sslmode=require`)
- `DATABASE_URL_UNPOOLED` — Neon direct connection URL (for Alembic DDL migrations)
- `GOOGLE_API_KEY` — Google Gemini API key (optional when running Keyword-only search or offline tests)

---

## 10. Database Setup & Migrations

```powershell
# Verify runtime environment & Neon pgvector connectivity
.\.venv\Scripts\python.exe -m vidscope.core.health

# Apply schema migrations (0001 -> 0004_knowledge_graph_reports)
.\.venv\Scripts\alembic.exe upgrade head
```

---

## 11. Application Startup Instructions

```powershell
.\.venv\Scripts\streamlit.exe run app.py
```

Open `http://localhost:8501`.

---

## 12. Evaluation Methodology & Benchmarks

### Evaluation Methodology
- Evaluates retrieval (`MRR`, `Recall@K`, `CappedRecall@K`, `Precision@K`, `nDCG@K`), citation fidelity, abstention accuracy, contradiction classification, and knowledge graph extraction deterministically offline (`UnifiedEvaluationRunner`) with SHA-256 dataset checksums and strict workspace-scope provenance validation (`require_verified_scope=True`).
- Keeps frozen `v1.1.0` benchmarks on `Default Workspace` separated from 5-video multi-creator `v2.0.0` datasets on isolated `eval-corpus-v2` (`1,178 / 1,178` segments embedded with `gemini-embedding-001`, `1536d`).

```powershell
# Run offline evaluation suite (zero API or DB calls)
.\.venv\Scripts\python.exe -m pytest tests/evaluation -q

# Run full offline regression suite
.\.venv\Scripts\python.exe -m pytest -m "not integration" -q

# Inspect evaluation CLI options
.\.venv\Scripts\python.exe -m vidscope.evaluation.runner --help
```

### Measured Keyword Progression (`v1.1.0` & `v2.0.0`, Neon PostgreSQL 18)

| Dataset | Version | Workspace / Scope | Mode | Day 5 MRR | Day 6 MRR | Day 7 MRR | Day 7 Recall@10 | Day 7 Mean Latency |
| :--- | :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| `vidscope_gold_v1` | `1.1.0` | Default Workspace (2 videos) | `keyword` | `0.0000` | `0.8472` | `0.8472` | `0.5008` | `774.5 ms` |
| `vidscope_contradictions_v1` | `1.1.0` | Default Workspace (2 videos) | `keyword` | `0.1250` | `0.6250` | `0.6250` | `0.2955` | `737.4 ms` |
| `vidscope_kg_gold_v1` | `1.1.0` | Default Workspace (2 videos) | `keyword` | `0.0000` | `0.7000` | `0.7000` | `0.2950` | `679.7 ms` |
| `vidscope_gold_v2` | `2.0.0` | `eval-corpus-v2` (5 videos, 2 creators) | `keyword` | — | — | `0.7647` | `0.4728` | `704.3 ms` |
| `vidscope_contradictions_v2` | `2.0.0` | `eval-corpus-v2` (5 videos, 2 creators) | `keyword` | — | — | `0.5313` | `0.3602` | `697.5 ms` |
| `vidscope_kg_gold_v2` | `2.0.0` | `eval-corpus-v2` (5 videos, 2 creators) | `keyword` | — | — | `0.7292` | `0.3713` | `684.6 ms` |

### Live `v2.0.0` Comparison: Keyword vs. Semantic vs. Hybrid RRF (`eval-corpus-v2`, `1,178 / 1,178` Embedded)

Across `36` non-pending queries per mode (`33` scored + `3` empty-relevance excluded; pending examples `VG-14`, `CONTRA-06`, `KG-06` skipped; `0` errors; `scope_validated = True`):

| Dataset (`2.0.0`) | Mode | MRR | Recall@10 | Precision@1 | nDCG@10 | Mean / P95 Latency |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| `vidscope_gold_v2` (`17` scored / `3` skipped) | `keyword` | `0.7647` | `0.4728` | `0.6471` | `0.4824` | `704.3 / 792.4 ms` |
| `vidscope_gold_v2` | `semantic` | `0.7451` | **`0.5617`** | `0.5882` | `0.5216` | `1214.7 / 2751.1 ms` *(cold embed)* |
| `vidscope_gold_v2` | `hybrid` | **`0.8039`** | `0.5437` | **`0.6471`** | **`0.5291`** | `805.2 / 924.4 ms` *(cached vec)* |
| `vidscope_contradictions_v2` (`8` scored / `2` skipped) | `keyword` | **`0.5313`** | `0.3602` | **`0.3750`** | **`0.3397`** | `697.5 / 732.3 ms` |
| `vidscope_contradictions_v2` | `semantic` | `0.4260` | `0.2968` | `0.2500` | `0.2639` | `1130.9 / 1203.3 ms` *(cold embed)* |
| `vidscope_contradictions_v2` | `hybrid` | `0.4219` | **`0.3956`** | `0.2500` | `0.3330` | `804.2 / 852.6 ms` *(cached vec)* |
| `vidscope_kg_gold_v2` (`8` scored / `1` skipped) | `keyword` | `0.7292` | `0.3713` | `0.6250` | `0.4344` | `684.6 / 706.9 ms` |
| `vidscope_kg_gold_v2` | `semantic` | `0.7417` | `0.4192` | `0.6250` | `0.4338` | `1118.9 / 1181.2 ms` *(cold embed)* |
| `vidscope_kg_gold_v2` | `hybrid` | **`0.9000`** | **`0.4338`** | **`0.8750`** | **`0.5065`** | `786.4 / 816.9 ms` *(cached vec)* |

> **Latency & API Cache Note:** `Semantic` issued all `36` live cold Gemini `embed_query` requests, whereas `Hybrid` ran immediately afterward in the same process reusing those `36` vectors from `GeminiEmbeddingService`'s LRU query cache (`0` extra Gemini API calls). Live cold Hybrid queries therefore include one Gemini `embed_query` network round-trip in addition to Neon SQL + RRF execution.

---

## 13. Deployment Instructions

- **Streamlit Community Cloud (Recommended):** Connect GitHub repository `manasvi2529/vidscope-ai`, branch `master`, entrypoint `app.py` (`Python 3.13`), and configure `DATABASE_URL`, `DATABASE_URL_UNPOOLED`, and `GOOGLE_API_KEY` via Streamlit Cloud Secrets (top-level keys only; `.streamlit/config.toml` enforces XSRF protection, 5 MiB upload cap, and `showErrorDetails = false`).
- **Docker:** `docker build -t vidscope-ai:latest .` and `docker run --rm -p 8501:8501 -e DATABASE_URL=... -e GOOGLE_API_KEY=... vidscope-ai:latest`
- **Render:** Use [`render.yaml`](render.yaml) (Docker runtime with `/_stcore/health`).

See [docs/DEPLOYMENT_AND_TROUBLESHOOTING.md](docs/DEPLOYMENT_AND_TROUBLESHOOTING.md) for full Secrets setup steps.

---

## 14. Screenshots (Verified Live Product & Neon PostgreSQL 18)

| Experience / View | Capture |
| :--- | :--- |
| Public Landing Website — Hero & Traceability Graph | ![Landing Hero](docs/assets/saas_01_landing_hero.png) |
| Public Landing Website — Saved Benchmark Showcase | ![Landing Benchmarks](docs/assets/saas_02_landing_benchmarks.png) |
| Mobile Responsive Layout (`390×844`) | ![Landing Mobile](docs/assets/saas_03_landing_mobile.png) |
| Intelligence Home — Guided Workspace Shell | ![Intelligence Home](docs/assets/saas_04_intelligence_home.png) |
| Video Library — Multi-Creator Cards & Thumbnails | ![Video Library](docs/assets/saas_05_video_library.png) |
| Live Keyword FTS Segment Search (`Evaluation Corpus v2`) | ![Keyword Search](docs/assets/saas_06_keyword_search.png) |
| Evaluation Center — Semantic vs. Hybrid MRR & Tables | ![Evaluation Center](docs/assets/saas_07_evaluation_center.png) |

_(Historical Day 9 development captures remain preserved under `docs/assets/01_*.png`–`07b_*.png`.)_

---

## 15. Known Limitations

- **Gemini Free Tier Rate Limits:** Gemini Free Tier imposes `100` RPM / `1,000` RPD (`embed_content_free_tier_requests`) on `gemini-embedding-001` and daily limits on `gemini-3.5-flash`. While `eval-corpus-v2` (`1,178 / 1,178`) and `Default Workspace` (`592 / 592`) are fully embedded, large new corpora will require batched pacing or paid API billing.
- **Hybrid Warm Query-Vector Latency in Benchmarks:** In the completed 36-query Day 7 benchmark workload, `Hybrid` reused the `36` cached query embeddings from `Semantic` in-process, so Hybrid latency reflects warm dual-index SQL + RRF execution rather than cold embedding latency.
- **Hosted YouTube Caption Blocking:** Cloud datacenter IPs frequently encounter YouTube rate limiting (`RequestBlocked`), making the `.srt`/`.vtt`/`.txt`/`.json` fallback uploader essential in hosted deployments.
- **Unannotated Positive Conflict Cases:** Neither 3Blue1Brown Chapters 1–3 nor the two StatQuest lectures contain genuine factual contradictions, so `VG-14`, `CONTRA-06`, and `KG-06` remain honestly marked `needs_annotation`.
- **Lexical Answer Matching:** Deterministic `AnswerEvaluator` handles contractions and negation windows without an LLM, so deep semantic paraphrases still require optional opt-in LLM judging or human review.

---

## 16. Future Improvements

- Add genuine curated positive-contradiction video pairs to resolve `VG-14`, `CONTRA-06`, and `KG-06`.
- Measure cold-cache Hybrid latency separately once additional daily Gemini embedding budget is allocated.
- Verify container image builds (`docker build`) in an environment with Docker Engine installed.

---

## 17. Documentation & Final Release Reports

- [Final Release & Deployment Report](FINAL_RELEASE_AND_DEPLOYMENT_REPORT.md)
- [Day 7 Final Semantic & Hybrid Benchmark Report](DAY7_FINAL_SEMANTIC_HYBRID_BENCHMARK_REPORT.md)
- [Day 7 Completion & Quota Recovery Report](DAY7_FINAL_COMPLETION_AND_QUOTA_RECOVERY_REPORT.md)
- [Day 7 Gemini Quota Root-Cause Report](DAY7_GEMINI_QUOTA_ROOT_CAUSE_REPORT.md)
- [Final Release Audit](FINAL_RELEASE_AUDIT.md)
- [Final Testing & Reliability Report](FINAL_TESTING_AND_RELIABILITY_REPORT.md)
- [Final Deployment Readiness Report](FINAL_DEPLOYMENT_READINESS_REPORT.md)
- [Final Portfolio & 25-Q&A Interview Guide](FINAL_PORTFOLIO_AND_INTERVIEW_GUIDE.md)
- [Final Project Completion Report](FINAL_PROJECT_COMPLETION_REPORT.md)
- [System Architecture](docs/ARCHITECTURE.md) | [Evaluation Guide](docs/EVALUATION.md) | [Deployment Guide](docs/DEPLOYMENT_AND_TROUBLESHOOTING.md) | [Demo Script](docs/DEMO_SCRIPT.md)
