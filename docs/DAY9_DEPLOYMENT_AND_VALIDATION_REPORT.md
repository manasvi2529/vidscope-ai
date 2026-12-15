# VIDSCOPE AI — Day 9 Deployment & Real-World Validation Report

**Date:** 2026-12-15
**Baseline Commit:** `d991bf8` (`Complete Day 5 evaluation and reliability framework`, working tree with Days 6–9 changes)
**Database Migration Head:** `0004_knowledge_graph_reports (head)` on Neon PostgreSQL 18 (`pgvector 0.8.7`)

---

## 1. Deployment Architecture & Hosting Decision

### Selected Architecture
- **Frontend & App Runtime:** Streamlit single-process Python web server (`app.py`, port `8501` / `$PORT`), packaged with both native Streamlit configuration (`.streamlit/config.toml`) and a non-root container (`Dockerfile`, `.dockerignore`, `Procfile`, `render.yaml`).
- **Database Tier:** Managed Neon PostgreSQL 18 (`ap-southeast-1`) using pooled connections (`DATABASE_URL`) for queries and direct unpooled connections (`DATABASE_URL_UNPOOLED`) exclusively for Alembic schema migrations.
- **External AI & Transcript APIs:** Google Gemini API (`gemini-embedding-001`, 1536d; `GEMINI_GENERATION_MODEL`) paired with public YouTube caption extraction (`youtube-transcript-api` + metadata via oEmbed/`yt-dlp`) and 5 MiB `.srt`/`.vtt`/`.txt`/`.json` upload fallback.

### Hosting Option Evaluation

| Platform | Fit for VIDSCOPE AI | Expected Cost | Limitations / Trade-offs | Recommendation |
| :--- | :--- | :--- | :--- | :--- |
| **Streamlit Community Cloud** | Native support for `app.py`, `.streamlit/config.toml`, `requirements.txt` (`app.py` inserts `src/` cleanly) | Free | Public/GitHub repo required; cold sleep on inactivity; datacenter IP may hit YouTube rate limits | **Primary zero-cost portfolio demo host** (pending GitHub push + user authorization) |
| **Render (Docker Blueprint)** | Full container control via `Dockerfile` + `render.yaml` (`healthCheckPath: /_stcore/health`, non-root `appuser`) | Free tier (spins down) / ~$7/mo Starter | Free instances sleep after 15 min idle; WebSocket session reconnect on wake | **Primary portable container deployment target** |
| **Railway** | Container/Procfile deployment honoring `$PORT` | ~$5/mo usage-based Hobby plan | Requires billing setup; no always-free compute tier | Viable alternative if user prefers paid always-on hosting |

### Public Deployment Status
- **Status:** **`BLOCKED` (Awaiting User Authorization & Git Push)**
- Per project rules (*no public deployment, paid resources, or GitHub push without explicit user approval*), VIDSCOPE AI has been fully configured and locally verified without creating external hosting accounts or pushing code.

---

## 2. Production Configuration Added (Phase 9.2)

- [`.streamlit/config.toml`](../.streamlit/config.toml): Enforces `headless = true`, `maxUploadSize = 5`, `enableXsrfProtection = true`, `enableCORS = false`, `gatherUsageStats = false`, `showErrorDetails = false`, `toolbarMode = "minimal"`, and dark theme styling.
- [`render.yaml`](../render.yaml) & [`Procfile`](../Procfile): Reproducible Docker web service blueprint with `/_stcore/health` readiness probe and `$PORT` binding.
- [`.gitignore`](../.gitignore) & [`.dockerignore`](../.dockerignore): Extended to exclude `.streamlit/secrets.toml` in addition to `.env`, `.venv/`, caches, and logs.
- Existing Day 8 readiness & security modules preserved: `src/vidscope/core/health.py` (`python -m vidscope.core.health [--offline]`), `MAX_UPLOAD_BYTES = 5 MiB` upload cap in `src/vidscope/ingestion/fallback.py`, non-root `appuser` in `Dockerfile`, and `sanitize_error_message` credential masking.

---

## 3. Real-World Validation & Smoke Test Results (Phase 9.4)

Executed against live local Streamlit (`127.0.0.1:8519`), live Neon PostgreSQL 18, and live public YouTube captions (zero Gemini API calls made):

| # | Smoke Test | Environment | Actual Result | Status |
| :--- | :--- | :--- | :--- | :---: |
| 1 | Runtime health probe | Live Neon + `vidscope.core.health` | `ready=True`, `pgvector=0.8.7`, `datasets=6` | **PASS** |
| 2 | Local Streamlit boot & HTTP probe | `streamlit run app.py --server.port=8519` | `GET /_stcore/health` -> `200 ok`; `GET /` -> `200` | **PASS** |
| 3 | Workspace listing & isolation | Live Neon (`Default` + `eval-corpus-v2`) | `workspaces=2`, `default_videos=2`, `eval_v2_videos=5` | **PASS** |
| 4 | YouTube URL validation & live transcript | Public YouTube `youtu.be/sDv4f4s2SB8?t=60` | `video_id=sDv4f4s2SB8`, `242` `manual_captions` segments; bad URL raises `InvalidYouTubeURLError` | **PASS** |
| 5 | Fallback upload & size limit | Local `parse_uploaded_transcript` | `.srt` timestamps preserved (`5.0s`), traversal stripped, `>5 MiB` raises `TranscriptParseError` | **PASS** |
| 6 | Multi-video Keyword search & isolation | Live Neon `eval-corpus-v2` (5 videos) | `items=8`, `total_ms=850.2`, `t=` timestamp links valid; foreign workspace video ID rejected | **PASS** |
| 7 | KG & Report persistence / exporters | Live Neon + `ResearchReport` exporters | Schema & `KnowledgeGraphQueryService` healthy (`default_kg_nodes=0`, `saved_reports=0` in live Default WS) | **PASS** |
| 8 | DB failure & Gemini quota resilience | Injected `OperationalError` + mock HTTP 429 | Passwords & API keys redacted; `EmbeddingQuotaExhaustedError` raised cleanly without retry loops | **PASS** |
| 9 | Concurrent DB read benchmark | 4 parallel threads against Neon | Wall `1112.0 ms`; per-query `[364.0, 964.3, 923.2, 1086.0]` ms | **PASS** |
| 10 | Live Semantic Search / Q&A / KG LLM generation | External Gemini Free Tier | Deferred during active review to respect `1,000` RPD embed quota (`278/1,178` remaining on `eval-corpus-v2`); offline `AppTest` UI tests cover rendering paths | **BLOCKED (Quota)** |

---

## 4. Reliability, Bottlenecks & Security Findings (Phase 9.5)

- **Latency Profile:** Cross-workspace pooled Keyword queries averaged ~`700–850 ms` on single queries and completed `4` concurrent multi-video queries in `1.11 s` total wall time over remote `ap-southeast-1` Neon TLS pooling.
- **Bottlenecks & Rate Limits:**
  - Remote round-trip network latency to Singapore Neon adds `~100–350 ms` per DB call, mitigated by shared sessions and `search_multi_video`.
  - Gemini Free Tier `100` RPM / `1,000` RPD limits bulk embedding runs cleanly without retry storms, leaving `278` segments on `eval-corpus-v2` resumable on quota reset.
  - Hosted cloud IPs risk YouTube caption throttling; the `.srt`/`.vtt`/`.txt`/`.json` fallback mitigates ingestion blocks.
- **Security Posture:** `.env`, `.venv`, and `.streamlit/secrets.toml` are ignored by Git and Docker; `showErrorDetails = false` hides stack traces in production Streamlit; all SQL uses parameterized ORM queries scoped by `workspace_id`.

---

## 5. Day 9 Gate Verdict

**PASS (Local Production Configuration & Real Validation Complete; Public Hosting Deferred Pending User Approval).**
