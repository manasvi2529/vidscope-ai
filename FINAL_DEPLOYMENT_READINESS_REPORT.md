# VIDSCOPE AI — Final Deployment Readiness Report (`FINAL_DEPLOYMENT_READINESS_REPORT.md`)

**Date:** 2026-12-15 (`13:23+05:30`)
**Git Baseline:** `b7c6c7c`
**Migration Head:** `0004_knowledge_graph_reports (head)`

---

## 1. Packaging & Configuration Audit

| Artifact | Verified Configuration | Security / Reproducibility Notes |
| :--- | :--- | :--- |
| `Dockerfile` | `python:3.13-slim`, installs `requirements.txt` + `pip install -e . --no-deps`, runs as non-root `appuser`, exposes `8501`, `HEALTHCHECK` runs `python -m vidscope.core.health --offline`, boots `streamlit run app.py --server.port=${PORT:-8501} --server.address=0.0.0.0 --server.headless=true` | Safe non-root container; Docker build not executed locally because `docker` CLI is not installed on Windows host PATH |
| `.dockerignore` | Excludes `.env`, `.env.*` (except `.env.example`), `.streamlit/secrets.toml`, `.venv/`, `__pycache__/`, `*.py[cod]`, `.pytest_cache/`, `.git/`, `*.log` | Prevents local secrets or environments from entering container context |
| `Procfile` | `web: streamlit run app.py --server.port=${PORT:-8501} --server.address=0.0.0.0 --server.headless=true` | Compatible with PaaS runners expecting `$PORT` |
| `render.yaml` | `runtime: docker`, `plan: free`, `dockerfilePath: ./Dockerfile`, `healthCheckPath: /_stcore/health`, secret env vars marked `sync: false` | Reproducible Render blueprint; zero embedded credentials |
| `.streamlit/config.toml` | `headless = true`, `maxUploadSize = 5`, `enableXsrfProtection = true`, `enableCORS = false`, `gatherUsageStats = false`, `showErrorDetails = false`, `toolbarMode = "minimal"` | Hides Python tracebacks from end users and caps browser uploads at 5 MiB (matching `MAX_UPLOAD_BYTES`) |
| `.env.example` | Documents `DATABASE_URL`, `DATABASE_URL_UNPOOLED`, `GOOGLE_API_KEY`, embedding, search, Q&A, KG, and timeout settings | Template placeholders only; real `.env` ignored by `.gitignore` |
| `.github/workflows/ci.yml` | Runs Python 3.13 `compileall`, `pytest -m "not integration" -q`, `python -m vidscope.evaluation.runner --help`, and `python -m vidscope.core.health --offline` | Uses dummy localhost CI `DATABASE_URL` and empty `GOOGLE_API_KEY` |

---

## 2. Environment Variables & Health Verification

- **Required Secrets (never committed):**
  - `DATABASE_URL` — Neon pooled endpoint (`sslmode=require`) for app queries.
  - `DATABASE_URL_UNPOOLED` — Neon direct endpoint for Alembic schema migrations (`alembic upgrade head`).
  - `GOOGLE_API_KEY` — Gemini API key for embeddings (`gemini-embedding-001`, 1536d) and generation (`gemini-3.5-flash`).
- **Live Readiness Probes Verified Locally:**
  - `python -m vidscope.core.health --offline` -> `ready: true`, `6` datasets present.
  - `python -m vidscope.core.health` -> `ready: true`, `database_connected: true`, `pgvector_installed: true`, `pgvector_version: "0.8.7"`.
  - Day 9 local HTTP probe (`streamlit run app.py --server.port=8519`) -> `GET /_stcore/health` returned `200 ok`, `GET /` returned `200`.

---

## 3. Cost, Limitations & Deployment Prerequisites

| Item | Free Tier Option | Paid / Production Option | Notes |
| :--- | :--- | :--- | :--- |
| **App Hosting** | **Streamlit Community Cloud** or **Render Free Docker** (`$0/mo`) | **Render Starter** (`$7/mo`) or **Railway** (`~$5+/mo`) | Free hosts sleep after idle periods; public deployment requires user approval + Git push |
| **Database** | **Neon Free Tier** (`$0/mo`, active `vidscope-ai` project `ap-southeast-1`) | Neon Launch/Scale (`usage-based`) | Remote TLS pooling latency adds `~100–350 ms` per query |
| **Gemini Embeddings & LLM** | **Google AI Studio Free Tier** (`100` RPM / `1,000` RPD embed quota) | Pay-as-you-go Cloud billing | Free Tier currently blocked remaining `228/1,178` segments until quota resets (`~13:30:01+05:30`) |

- **YouTube Hosting Constraint:** Cloud datacenter IPs frequently face YouTube transcript throttling; end users on hosted deployments rely on the 5 MiB `.srt`/`.vtt`/`.txt`/`.json` fallback tab when YouTube blocks caption extraction.
- **Unverified Locally:** `docker build` / container execution (`docker` CLI absent on local Windows host) and remote `.github/workflows/ci.yml` execution (awaiting GitHub push approval).
