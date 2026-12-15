# VIDSCOPE AI — System Architecture

## 1. End-to-End Platform Flow

```mermaid
flowchart TD
    A["YouTube / Transcript Upload"] --> B["Ingestion Pipeline (Validator, Metadata, Transcriber / 5 MB Fallback)"]
    B --> C["Transcript Storage (Neon PostgreSQL 18: workspaces, videos, transcript_segments)"]
    C --> D["Embedding Pipeline (gemini-embedding-001, 1536d L2-normalized)"]
    D --> E["Neon PostgreSQL + pgvector (HNSW Vector Index + GIN tsvector)"]
    C --> E
    E --> F["Keyword / Semantic / Hybrid Retrieval (Query Builder + RRF + Multi-Video Batching)"]
    F --> G["Evidence-Grounded Q&A (CitationValidator + SufficiencyEvaluator + ContradictionDetector)"]
    G --> H["Knowledge Graph and Research Reports (Provenance-Bound Tables + MD/HTML Exporters)"]
    F --> I["Evaluation Framework (v1.1.0 & v2.0.0 Datasets, Metrics, Runner & UI)"]
    G --> I
    H --> I
```

---

## 2. Layer Separation (`src/vidscope/`)

| Module Package | Responsibility | External Dependencies |
| :--- | :--- | :--- |
| `vidscope.core` | Pydantic settings (`SecretStr`), logging, typed exceptions, credential sanitization, readiness probe (`health.py`) | None / DB optional in `health` |
| `vidscope.db` | SQLAlchemy 2.0 ORM (`workspaces`, `videos`, `transcript_segments`, `ingestion_jobs`, `knowledge_*`, `research_reports`), pooled/unpooled sessions, bulk repository writes | Neon PostgreSQL 18 + `pgvector` |
| `vidscope.ingestion` | URL validation (`validator.py`), metadata (`metadata.py`), caption extraction (`transcriber.py`), segment cleaning (`cleaner.py`), 5 MiB fallback `.srt/.vtt/.txt/.json` parser (`fallback.py`), dedup orchestrator (`pipeline.py`) | Public YouTube endpoints (on ingest) |
| `vidscope.retrieval` | `GeminiEmbeddingService` (1536d L2-normalized + 128-entry LRU query cache), `KeywordSearchService` (`query_builder` + GIN FTS + correlated context windows), `SemanticSearchService` (HNSW cosine + multi-video SQL partitioning), `HybridSearchService` (`fuse_rrf`) | Neon PostgreSQL + Gemini API (semantic/backfill) |
| `vidscope.answering` | `MultiVideoEvidenceRetriever` (`RetrievalTimingBreakdown`), `CitationValidator`, `SufficiencyEvaluator`, `EvidenceGroundedAnswerEngine`, cross-video comparison & contradiction detection, daily-quota-safe retry handling | `HybridSearchService` + Gemini structured output |
| `vidscope.knowledge` | Provenance-bound extractor, deterministic entity canonicalizer (`normalize_surface_name`), PostgreSQL graph repository & multi-hop query service | Neon PostgreSQL + Gemini |
| `vidscope.reports` | Grounded comparative/brief report builder and XSS-safe HTML & Markdown exporters | Neon PostgreSQL + Gemini |
| `vidscope.evaluation` | Typed v1/v2 dataset schemas & loader, offline retrieval/answer/contradiction/KG evaluators, `UnifiedEvaluationRunner`, SHA-256 checksum reports, secret-safe telemetry | Offline JSON by default; live adapters opt-in |
| `vidscope.ui` + `app.py` | Two connected Streamlit experiences: Public SaaS Landing Website (`theme.py`, `landing_view.py`) + Workspace Shell (`workspace_shell.py`, `workspace_home_view.py`, `library_view.py`, `evidence_trail_view.py`, `research_view.py`, `knowledge_graph_view.py`, `reports_view.py`, `evaluation_view.py`, `ingestion_view.py`, `search_view.py`) | Streamlit |

---

## 3. Database Schema & Migrations (`alembic/`)

Current Alembic revision head: **`0004_knowledge_graph_reports`**.

1. `0001_initial_schema`: `workspaces`, `videos`, `transcript_segments`, `ingestion_jobs`.
2. `0002_video_dedup_and_job_fk`: Per-workspace SHA-256 content deduplication and job foreign keys.
3. `0003_embeddings_and_hybrid_search`: `embedding vector(1536)`, `embedding_model`, `embedding_dimension`, `embedded_at`, `embedding_status`, `embedding_error`, generated `text_search_vector tsvector` (`simple` FTS configuration), HNSW cosine index, and GIN FTS index.
4. `0004_knowledge_graph_and_reports`: `knowledge_nodes`, `knowledge_edges`, `knowledge_evidence`, `kg_extraction_checkpoints`, and `research_reports`, enforcing composite `(id, workspace_id)` foreign keys so cross-workspace edges or evidence rows are prevented by PostgreSQL itself.

---

## 4. Retrieval & Latency Engineering (Days 6–7)

- **Query Formulation & Ranking (`src/vidscope/retrieval/query_builder.py`):** Replaced strict all-token `AND` `websearch_to_tsquery` queries (which failed on ~63-char caption rows) with stopword-pruned, operator-sanitized `OR` tsquery candidates ranked by quorum threshold, IDF weighting, bigram hits, and correlated adjacent-segment context (`prev_text`/`next_text`).
- **Session & Multi-Video Batching:** Replaced N per-video pooled queries with a shared SQLAlchemy session (`_shared_session_context`) and SQL `ROW_NUMBER() OVER (PARTITION BY video_id ...)` window batching (`search_multi_video`), recording per-stage timings inside `RetrievalTimingBreakdown`.

---

## 5. SaaS Product UI Architecture & Evidence Trail (`src/vidscope/ui/`)

1. **Dual-Experience Entry Router (`app.py`):**
   - Renders the **Public Landing Website** (`landing_view.py`) immediately without requiring database roundtrips on landing load, synchronizing Streamlit Cloud top-level `st.secrets` keys cleanly into `os.environ` via `_sync_streamlit_secrets_to_env()`.
   - Clicking **Launch Workspace** or **Start Investigating** transitions cleanly into the **Application Workspace** (`workspace_shell.py`) with sidebar navigation, bidirectional workspace synchronization, and keyed `st.container` isolation across workspace views.
2. **Signature Feature — Evidence Trail (`evidence_trail_view.py`):**
   - Visualizes the full provenance chain `Video -> Transcript Segment -> Claim -> Evidence -> Finding` using persisted `AnswerResponse`, `ComparisonResponse`, and `ContradictionReport` state without introducing speculative database migrations.
   - Surfaces main findings alongside segment-ID citations, YouTube `?t=...` links, supporting vs. conflicting excerpts, sufficiency state, coverage gaps, and human-review requirements.
