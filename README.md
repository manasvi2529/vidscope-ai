# VIDSCOPE AI — Multi-Video Intelligence & Evidence Analysis Platform

**Day 1 Deliverable:** Modular YouTube Video Ingestion Engine backed by **Neon PostgreSQL (PG 18)** with **`pgvector`** enabled and a **Streamlit** UI.

## Architecture (Day 1)

- `src/vidscope/core/` — Pydantic Settings (`.env` / `SecretStr`), structured logging, typed domain exceptions.
- `src/vidscope/ingestion/`
  - `validator.py` — YouTube URL validation & ID extraction (`watch?v=`, `youtu.be/`, `/shorts/`, `/live/`, `/embed/`).
  - `metadata.py` — Public oEmbed + metadata-only `yt-dlp` (`skip_download=True`) retrieval with `tenacity` retries.
  - `transcriber.py` — `youtube-transcript-api` (v1.x) caption extraction with retry and explicit handling for disabled/missing/restricted tracks.
  - `cleaner.py` — HTML entity decoding, Unicode NFKC normalization, whitespace normalization, exact timestamp preservation.
  - `fallback.py` — `.srt`, `.vtt`, `.txt`, and `.json` transcript upload fallback parsers.
  - `pipeline.py` — End-to-end orchestrator with progress callbacks and SHA-256 deduplication.
- `src/vidscope/db/` — SQLAlchemy 2.0 ORM (`videos`, `transcript_segments`), Alembic migrations (`alembic/`), and repository layer.
- `src/vidscope/ui/` & `app.py` — Streamlit ingestion status, fallback uploader, and Neon library viewer.

## Setup & Commands (Windows PowerShell)

```powershell
# 1. Activate virtual environment
.\.venv\Scripts\Activate.ps1

# 2. Apply database migrations (uses DATABASE_URL_UNPOOLED)
.\.venv\Scripts\alembic.exe upgrade head

# 3. Run unit tests (fast, offline)
.\.venv\Scripts\pytest.exe -m "not integration"

# 4. Run full suite including Neon Postgres + real YouTube video verification
.\.venv\Scripts\pytest.exe

# 5. Launch Streamlit app
.\.venv\Scripts\streamlit.exe run app.py
```
