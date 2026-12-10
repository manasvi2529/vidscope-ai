"""VIDSCOPE AI Streamlit entrypoint (Day 1: YouTube Video Ingestion Engine)."""

from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

_SRC_DIR = Path(__file__).resolve().parent / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from vidscope.core.config import get_settings
from vidscope.core.exceptions import ConfigurationError
from vidscope.core.logging import configure_logging
from vidscope.db.repository import VideoRepository
from vidscope.db.session import create_db_engine, create_session_factory
from vidscope.ingestion.pipeline import IngestionPipeline
from vidscope.ui.ingestion_view import (
    render_fallback_upload_tab,
    render_youtube_ingestion_tab,
)
from vidscope.ui.library_view import render_library_tab


@st.cache_resource
def _get_repository() -> VideoRepository:
    """Initialize cached SQLAlchemy engine and VideoRepository."""
    settings = get_settings()
    configure_logging(settings.log_level)
    engine = create_db_engine(settings, unpooled=False)
    return VideoRepository(create_session_factory(engine))


def main() -> None:
    """Render the VIDSCOPE AI Day 1 Ingestion application."""
    st.set_page_config(
        page_title="VIDSCOPE AI — Video Ingestion Engine",
        page_icon="🎬",
        layout="wide",
    )

    st.title("🎬 VIDSCOPE AI")
    st.caption("Multi-Video Intelligence & Evidence Analysis Platform · Day 1 Ingestion Engine")

    try:
        repository = _get_repository()
        health = repository.verify_health()
    except ConfigurationError as exc:
        st.error(exc.message)
        if exc.hint:
            st.info(exc.hint)
        st.stop()
        return

    with st.sidebar:
        st.header("System Status")
        if health.connected:
            st.success(f"Neon PostgreSQL: Connected ({health.database_name})")
            if health.pgvector_installed:
                st.success(f"pgvector Extension: Enabled (v{health.pgvector_version})")
            else:
                st.warning("pgvector Extension: Not enabled")
        else:
            st.error(f"Database Unreachable ({health.error})")
            st.info("Verify DATABASE_URL in .env and ensure migrations have run.")
            st.stop()

        st.divider()
        st.markdown(
            """
            **Day 1 Scope**
            - YouTube URL validation (`watch?v=`, `youtu.be`, `shorts`)
            - Public metadata extraction
            - Timestamped caption extraction & cleaning
            - `.srt`, `.vtt`, `.txt`, `.json` upload fallback
            - Neon PostgreSQL persistence
            """
        )

    pipeline = IngestionPipeline(repository=repository, settings=get_settings())

    tab_url, tab_upload, tab_library = st.tabs(
        ["YouTube URL Ingestion", "Transcript Upload Fallback", "Ingested Library"]
    )
    with tab_url:
        render_youtube_ingestion_tab(pipeline)
    with tab_upload:
        render_fallback_upload_tab(pipeline)
    with tab_library:
        render_library_tab(repository)


if __name__ == "__main__":
    main()
