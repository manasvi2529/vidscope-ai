"""VIDSCOPE AI Streamlit entrypoint."""

from __future__ import annotations

import os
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
from vidscope.ui.evaluation_view import render_evaluation_tab
from vidscope.ui.ingestion_view import (
    render_fallback_upload_tab,
    render_youtube_ingestion_tab,
)
from vidscope.ui.knowledge_graph_view import render_knowledge_graph_tab
from vidscope.ui.library_view import render_library_tab
from vidscope.ui.reports_view import render_reports_tab
from vidscope.ui.research_view import render_research_tab
from vidscope.ui.search_view import render_search_tab


def _sync_streamlit_secrets_to_env() -> None:
    """Expose top-level Streamlit Secrets keys to environment settings when unset."""
    try:
        secrets = st.secrets
        for key in (
            "DATABASE_URL",
            "DATABASE_URL_UNPOOLED",
            "GOOGLE_API_KEY",
            "GEMINI_API_KEY",
        ):
            if not os.environ.get(key) and key in secrets:
                val = secrets[key]
                if isinstance(val, str) and val.strip():
                    os.environ[key] = val.strip()
    except Exception:
        # No secrets.toml configured (standard .env / CI runtime)
        pass


@st.cache_resource
def _get_session_factory():
    """Initialize cached SQLAlchemy engine and session factory."""
    _sync_streamlit_secrets_to_env()
    settings = get_settings()
    configure_logging(settings.log_level)
    engine = create_db_engine(settings, unpooled=False)
    return create_session_factory(engine)


def main() -> None:
    """Render the VIDSCOPE AI Ingestion & Hybrid Retrieval application."""
    _sync_streamlit_secrets_to_env()
    st.set_page_config(
        page_title="VIDSCOPE AI — Multi-Video Evidence Platform",
        page_icon="🎬",
        layout="wide",
    )

    st.title("🎬 VIDSCOPE AI")
    st.caption(
        "Multi-Video Intelligence & Evidence Analysis Platform · Hybrid RAG, Knowledge Graph & Evaluation"
    )

    settings = get_settings()
    try:
        session_factory = _get_session_factory()
        repository = VideoRepository(session_factory)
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
            **Platform Capabilities**
            - YouTube URL & fallback transcript ingestion
            - Timestamped Neon PostgreSQL (`pgvector`) storage
            - Semantic, Keyword (`FTS`), & Hybrid (`RRF`) search
            - Evidence-grounded Q&A, Comparison & Contradiction checks
            - Workspace Knowledge Graph & Cited Research Reports
            - Versioned Gold Benchmarks & Offline Evaluation Suite
            """
        )

    pipeline = IngestionPipeline(repository=repository, settings=settings)

    tab_url, tab_upload, tab_search, tab_library, tab_research, tab_kg, tab_reports, tab_eval = st.tabs(
        [
            "YouTube URL Ingestion",
            "Transcript Upload Fallback",
            "Search Evidence",
            "Ingested Library",
            "Research Intelligence",
            "Knowledge Graph",
            "Research Reports",
            "Evaluation Benchmarks",
        ]
    )
    with tab_url:
        render_youtube_ingestion_tab(pipeline)
    with tab_upload:
        render_fallback_upload_tab(pipeline)
    with tab_search:
        render_search_tab(
            repository=repository, session_factory=session_factory, settings=settings
        )
    with tab_library:
        render_library_tab(repository)
    with tab_research:
        render_research_tab(
            repository=repository, session_factory=session_factory, settings=settings
        )
    with tab_kg:
        render_knowledge_graph_tab(
            repository=repository, session_factory=session_factory, settings=settings
        )
    with tab_reports:
        render_reports_tab(
            repository=repository, session_factory=session_factory, settings=settings
        )
    with tab_eval:
        render_evaluation_tab()


if __name__ == "__main__":
    main()
