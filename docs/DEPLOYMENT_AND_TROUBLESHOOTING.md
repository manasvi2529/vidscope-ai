# VIDSCOPE AI — Deployment & Troubleshooting Guide

## 1. Environment Variables (`.env`)

Copy `.env.example` to `.env` and supply:
- `DATABASE_URL`: Neon pooled connection string (`postgresql://...pooler...?sslmode=require`).
- `DATABASE_URL_UNPOOLED`: Neon direct connection string used exclusively for Alembic migrations (`alembic upgrade head`).
- `GOOGLE_API_KEY`: Gemini API key used by `gemini-embedding-001` (1536d) and `GEMINI_GENERATION_MODEL`.

Never commit `.env`, `.venv/`, or logs containing secrets. All error helpers run `sanitize_error_message` to mask `AIza...` keys and Postgres passwords.

---

## 2. Streamlit Community Cloud Deployment (Recommended Hosted Target)

1. Sign in to [share.streamlit.io](https://share.streamlit.io) with GitHub access to `manasvi2529/vidscope-ai`.
2. Select:
   - **Repository:** `manasvi2529/vidscope-ai`
   - **Branch:** `master`
   - **Main file path:** `app.py`
   - **Advanced settings -> Python version:** `3.13`
3. Under **App settings -> Secrets**, paste top-level TOML keys using your production Neon PostgreSQL URLs and Gemini API key (never commit real secrets or share them in logs/screenshots):

```toml
DATABASE_URL = "postgresql://user:password@ep-example-pooler.region.aws.neon.tech/neondb?sslmode=require"
DATABASE_URL_UNPOOLED = "postgresql://user:password@ep-example.region.aws.neon.tech/neondb?sslmode=require"
GOOGLE_API_KEY = "your_google_gemini_api_key_here"
```

4. Ensure Alembic migrations (`0001`–`0004_knowledge_graph_reports`) have already been applied against Neon (`alembic upgrade head`).
5. Click **Deploy!** (`app.py` inserts `./src` onto `sys.path` automatically, syncs top-level `st.secrets` keys via `_sync_streamlit_secrets_to_env()`, and boots the Public Landing Website immediately before entering the Database-backed Research Workspace).

---

## 3. Running Locally (Windows PowerShell)

```powershell
.\.venv\Scripts\Activate.ps1
.\.venv\Scripts\python.exe -m vidscope.core.health
.\.venv\Scripts\alembic.exe upgrade head
.\.venv\Scripts\streamlit.exe run app.py
```

---

## 4. Docker Container Deployment

```powershell
# Build image (excludes .env and .venv via .dockerignore)
docker build -t vidscope-ai:latest .

# Run container with runtime environment variables
docker run --rm -p 8501:8501 `
  -e DATABASE_URL="postgresql://..." `
  -e GOOGLE_API_KEY="AIza..." `
  vidscope-ai:latest
```

The container runs as a non-root user (`appuser`), exposes port `8501` (`$PORT` override supported), and runs an offline readiness probe via `python -m vidscope.core.health --offline`.

---

## 5. Common Troubleshooting

| Symptom | Root Cause | Resolution |
| :--- | :--- | :--- |
| `alembic upgrade head` fails or hangs on pooled endpoint | DDL/locks require unpooled connection | Ensure `DATABASE_URL_UNPOOLED` points to the direct (non-`-pooler`) Neon host |
| `EmbeddingQuotaExhaustedError` or HTTP 429 | Gemini Free Tier limit (`100` RPM / `1,000` RPD for `gemini-embedding-001`) | Pipeline halts safely preserving completed segments; resume later using `TranscriptEmbeddingPipeline.run(include_failed=True)` |
| Semantic search returns empty while Keyword works | Segments have not been embedded in that workspace | Trigger embedding backfill in the UI Search tab or `TranscriptEmbeddingPipeline` once API quota is available |
| YouTube ingestion fails with `TranscriptUnavailableError` | Target video disables captions or restricts automated access | Upload an `.srt`, `.vtt`, `.txt`, or `.json` file under 5 MB in the Transcript Upload Fallback tab |
| `ConfigurationError` on startup | Missing `.env` or required `DATABASE_URL` | Copy `.env.example` to `.env` and verify PostgreSQL connection string |
