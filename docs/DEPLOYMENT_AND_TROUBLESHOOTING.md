# VIDSCOPE AI — Deployment & Troubleshooting Guide

## 1. Environment Variables (`.env`)

Copy `.env.example` to `.env` and supply:
- `DATABASE_URL`: Neon pooled connection string (`postgresql://...pooler...?sslmode=require`).
- `DATABASE_URL_UNPOOLED`: Neon direct connection string used exclusively for Alembic migrations (`alembic upgrade head`).
- `GOOGLE_API_KEY`: Gemini API key used by `gemini-embedding-001` (1536d) and `GEMINI_GENERATION_MODEL`.

Never commit `.env`, `.venv/`, or logs containing secrets. All error helpers run `sanitize_error_message` to mask `AIza...` keys and Postgres passwords.

---

## 2. Running Locally (Windows PowerShell)

```powershell
.\.venv\Scripts\Activate.ps1
.\.venv\Scripts\python.exe -m vidscope.core.health
.\.venv\Scripts\alembic.exe upgrade head
.\.venv\Scripts\streamlit.exe run app.py
```

---

## 3. Docker Container Deployment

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

## 4. Common Troubleshooting

| Symptom | Root Cause | Resolution |
| :--- | :--- | :--- |
| `alembic upgrade head` fails or hangs on pooled endpoint | DDL/locks require unpooled connection | Ensure `DATABASE_URL_UNPOOLED` points to the direct (non-`-pooler`) Neon host |
| `EmbeddingQuotaExhaustedError` or HTTP 429 | Gemini Free Tier limit (`100` RPM / `1,000` RPD for `gemini-embedding-001`) | Pipeline halts safely preserving completed segments; resume later using `TranscriptEmbeddingPipeline.run(include_failed=True)` |
| Semantic search returns empty while Keyword works | Segments have not been embedded in that workspace | Trigger embedding backfill in the UI Search tab or `TranscriptEmbeddingPipeline` once API quota is available |
| YouTube ingestion fails with `TranscriptUnavailableError` | Target video disables captions or restricts automated access | Upload an `.srt`, `.vtt`, `.txt`, or `.json` file under 5 MB in the Transcript Upload Fallback tab |
| `ConfigurationError` on startup | Missing `.env` or required `DATABASE_URL` | Copy `.env.example` to `.env` and verify PostgreSQL connection string |
