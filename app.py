"""VIDSCOPE AI Streamlit entrypoint with Public Landing Website and Application Workspace."""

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
from vidscope.knowledge.repository import KnowledgeGraphRepository
from vidscope.ui.evaluation_view import render_evaluation_tab
from vidscope.ui.evidence_trail_view import render_evidence_trail_page
from vidscope.ui.knowledge_graph_view import render_knowledge_graph_tab
from vidscope.ui.landing_view import render_landing_page
from vidscope.ui.library_view import render_library_tab
from vidscope.ui.reports_view import render_reports_tab
from vidscope.ui.research_view import (
    render_contradiction_lab_page,
    render_evidence_explorer_page,
)
from vidscope.ui.theme import inject_design_system
from vidscope.ui.workspace_home_view import render_intelligence_home
from vidscope.ui.workspace_shell import WORKSPACE_PAGES, render_workspace_chrome

_VALID_WORKSPACE_PAGES = {slug for slug, _ in WORKSPACE_PAGES}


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
        pass


@st.cache_resource
def _get_session_factory():
    """Initialize cached SQLAlchemy engine and session factory."""
    _sync_streamlit_secrets_to_env()
    settings = get_settings()
    configure_logging(settings.log_level)
    engine = create_db_engine(settings, unpooled=False)
    return create_session_factory(engine)


def _init_routing_state() -> None:
    """Initialize view mode ('landing' vs 'workspace') and target page once per session."""
    if "vidscope_view_mode" not in st.session_state:
        qp_view = st.query_params.get("view", "landing")
        st.session_state["vidscope_view_mode"] = (
            "workspace" if qp_view == "workspace" else "landing"
        )
    if "vidscope_workspace_page" not in st.session_state:
        qp_page = st.query_params.get("page", "home")
        st.session_state["vidscope_workspace_page"] = (
            qp_page if qp_page in _VALID_WORKSPACE_PAGES else "home"
        )


def _go_workspace(target_page: str = "home") -> None:
    resolved = target_page if target_page in _VALID_WORKSPACE_PAGES else "home"
    st.session_state["vidscope_view_mode"] = "workspace"
    st.session_state["vidscope_workspace_page"] = resolved
    st.rerun()


def _go_landing() -> None:
    st.session_state["vidscope_view_mode"] = "landing"
    st.rerun()


def main() -> None:
    """Render Experience A (Public SaaS Landing) or Experience B (Research Workspace)."""
    _sync_streamlit_secrets_to_env()
    st.set_page_config(
        page_title="VIDSCOPE AI — Evidence Intelligence Platform",
        page_icon="◆",
        layout="wide",
        initial_sidebar_state="auto",
    )
    inject_design_system()
    _init_routing_state()

    view_mode = st.session_state.get("vidscope_view_mode", "landing")
    if view_mode != "workspace":
        st.markdown(
            "<style>[data-testid='stSidebar'], [data-testid='collapsedControl'], [data-testid='stSidebarCollapsedControl'] { display: none !important; width: 0 !important; min-width: 0 !important; } [data-testid='stMain'] { width: 100% !important; max-width: 100% !important; }</style>",
            unsafe_allow_html=True,
        )
        with st.container(key="vs_landing_canvas"):
            render_landing_page(on_launch=_go_workspace)
        return

    try:
        settings = get_settings()
        session_factory = _get_session_factory()
        repository = VideoRepository(session_factory)
        health = repository.verify_health()
    except ConfigurationError as exc:
        st.error(exc.message)
        if exc.hint:
            st.info(exc.hint)
        if st.button("Back to Product Website", key="err_back_landing"):
            _go_landing()
        st.stop()
        return

    if not health.connected:
        st.error(f"Database Unreachable ({health.error})")
        st.info("Verify DATABASE_URL in .env or Streamlit Secrets and ensure migrations have run.")
        if st.button("Back to Product Website", key="db_err_back_landing"):
            _go_landing()
        st.stop()
        return

    active_page = st.session_state.get("vidscope_workspace_page", "home")
    if active_page not in _VALID_WORKSPACE_PAGES:
        active_page = "home"

    active_ws_id, active_ws_name = render_workspace_chrome(
        repository=repository,
        health=health,
        active_page=active_page,
        on_select_page=_go_workspace,
        on_exit_to_landing=_go_landing,
    )

    pipeline = IngestionPipeline(repository=repository, settings=settings)

    with st.container(key=f"vs_page_{active_page}_{active_ws_id}"):
        if active_page == "home":
            kg_repo = KnowledgeGraphRepository(session_factory)
            render_intelligence_home(
                repository=repository,
                kg_repository=kg_repo,
                health=health,
                settings=settings,
                active_workspace_id=active_ws_id,
                active_workspace_name=active_ws_name,
                on_navigate=_go_workspace,
            )
        elif active_page == "library":
            render_library_tab(
                repository,
                pipeline=pipeline,
                session_factory=session_factory,
                settings=settings,
                active_workspace_id=active_ws_id,
            )
        elif active_page == "explorer":
            render_evidence_explorer_page(
                repository=repository,
                session_factory=session_factory,
                settings=settings,
                active_workspace_id=active_ws_id,
                on_navigate=_go_workspace,
            )
        elif active_page == "trail":
            render_evidence_trail_page(on_navigate=_go_workspace)
        elif active_page == "contradictions":
            render_contradiction_lab_page(
                repository=repository,
                session_factory=session_factory,
                settings=settings,
                active_workspace_id=active_ws_id,
            )
        elif active_page == "knowledge":
            render_knowledge_graph_tab(
                repository=repository,
                session_factory=session_factory,
                settings=settings,
                active_workspace_id=active_ws_id,
            )
        elif active_page == "reports":
            render_reports_tab(
                repository=repository,
                session_factory=session_factory,
                settings=settings,
                active_workspace_id=active_ws_id,
            )
        elif active_page == "evaluation":
            render_evaluation_tab()


if __name__ == "__main__":
    main()
