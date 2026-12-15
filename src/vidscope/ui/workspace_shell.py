"""Application workspace shell, compact sidebar navigation, and topbar."""

from __future__ import annotations

from collections.abc import Callable

import streamlit as st

from vidscope.core.exceptions import VidScopeError
from vidscope.db.repository import DatabaseHealth, VideoRepository, WorkspaceSummary
from vidscope.ui.theme import brand_logo_svg, esc, status_pill_html

WORKSPACE_PAGES: list[tuple[str, str]] = [
    ("home", "Intelligence Home"),
    ("library", "Video Library"),
    ("explorer", "Evidence Explorer"),
    ("trail", "Evidence Trail"),
    ("contradictions", "Claim & Contradiction Lab"),
    ("knowledge", "Knowledge Map"),
    ("reports", "Research Studio"),
    ("evaluation", "Evaluation Center"),
]

_PAGE_LABELS = dict(WORKSPACE_PAGES)


def render_workspace_chrome(
    *,
    repository: VideoRepository,
    health: DatabaseHealth,
    active_page: str,
    on_select_page: Callable[[str], None],
    on_exit_to_landing: Callable[[], None],
) -> tuple[str, str]:
    """Render sidebar navigation, global workspace selector, and top workspace bar.

    Returns `(active_workspace_id, active_workspace_name)`.
    """
    workspaces: list[WorkspaceSummary] = []
    try:
        workspaces = repository.list_workspaces()
    except VidScopeError:
        workspaces = []

    if not workspaces:
        try:
            workspaces = [repository.get_or_create_default_workspace()]
        except Exception:
            workspaces = []

    if not workspaces:
        workspaces = [
            WorkspaceSummary(
                id="default",
                name="Default Workspace",
                slug="default",
                is_default=True,
            )
        ]

    ws_labels = {
        ws.id: f"{ws.name} (Default)" if ws.is_default else ws.name
        for ws in workspaces
    }
    ws_ids = [ws.id for ws in workspaces]
    current_ws = st.session_state.get("active_workspace_id")
    # Honor any in-page workspace dropdown change so sidebar and breadcrumb stay synced
    for scoped_key in (
        "library_workspace_select",
        "research_workspace_select",
        "lab_workspace_select",
        "kg_workspace_select",
        "report_workspace_select",
    ):
        scoped_val = st.session_state.get(scoped_key)
        if scoped_val in ws_labels and scoped_val != current_ws and st.session_state.get("shell_workspace_select") == current_ws:
            current_ws = scoped_val
            st.session_state["active_workspace_id"] = current_ws
            st.session_state["shell_workspace_select"] = current_ws
            break

    if current_ws not in ws_labels:
        current_ws = ws_ids[0]
        st.session_state["active_workspace_id"] = current_ws

    with st.sidebar:
        st.markdown(brand_logo_svg(compact=True), unsafe_allow_html=True)
        st.markdown("<div style='height:0.55rem;'></div>", unsafe_allow_html=True)

        selected_ws_id = st.selectbox(
            "Workspace",
            options=ws_ids,
            index=ws_ids.index(current_ws),
            format_func=lambda wid: ws_labels.get(wid, wid),
            key="shell_workspace_select",
        )
        if selected_ws_id != st.session_state.get("active_workspace_id"):
            st.session_state["active_workspace_id"] = selected_ws_id
            # Sync page-level workspace pickers and clear cross-workspace session state cleanly
            for scoped_key in (
                "library_workspace_select",
                "research_workspace_select",
                "lab_workspace_select",
                "kg_workspace_select",
                "report_workspace_select",
                "yt_ingest_workspace",
                "upload_ingest_workspace",
            ):
                st.session_state[scoped_key] = selected_ws_id
            st.session_state.pop("search_workspace_select", None)
            for transient_key in (
                "research_answer_response",
                "research_comparison_response",
                "research_contradiction_report",
                "research_latest_source",
                "kg_last_build_summary",
                "active_research_report",
            ):
                st.session_state.pop(transient_key, None)

        st.markdown(
            "<div style='font-size:0.72rem;color:#94a3b8;text-transform:uppercase;letter-spacing:0.06em;margin:0.85rem 0 0.35rem 0;'>Navigation</div>",
            unsafe_allow_html=True,
        )
        for slug, label in WORKSPACE_PAGES:
            btn_type = "primary" if active_page == slug else "secondary"
            if st.button(
                label,
                key=f"nav_btn_{slug}",
                type=btn_type,
                use_container_width=True,
            ):
                on_select_page(slug)

        st.divider()
        if st.button("Back to Product Website", key="nav_back_landing", use_container_width=True):
            on_exit_to_landing()

        pgv = health.pgvector_version or "enabled"
        db_name = health.database_name or "connected"
        st.markdown(
            f"""
            <div style="margin-top:0.85rem;padding:0.7rem 0.8rem;background:#0d1424;border:1px solid rgba(148,163,184,0.16);border-radius:10px;font-size:0.78rem;">
                <div style="color:#94a3b8;font-family:var(--vs-font-mono);font-size:0.7rem;margin-bottom:0.25rem;">SYSTEM RUNTIME</div>
                <div style="color:#f8fafc;">Neon: <strong>{esc(db_name)}</strong></div>
                <div style="color:#6ee7b7;font-family:var(--vs-font-mono);font-size:0.73rem;">pgvector v{esc(pgv)}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    active_ws_name = ws_labels.get(selected_ws_id, "Default Workspace")
    active_page_title = _PAGE_LABELS.get(active_page, "Intelligence Home")
    st.markdown(
        f"""
        <div class="vs-workspace-header">
            <div style="display:flex;align-items:center;gap:0.65rem;flex-wrap:wrap;">
                {status_pill_html("WORKSPACE", "blue")}
                <strong style="color:#f8fafc;font-size:0.96rem;">{esc(active_ws_name)}</strong>
                <span style="color:#64748b;">/</span>
                <span style="color:#cbd5e1;font-size:0.92rem;">{esc(active_page_title)}</span>
            </div>
            <div style="display:flex;gap:0.45rem;flex-wrap:wrap;">
                {status_pill_html("Workspace Isolated", "green")}
                {status_pill_html("Evidence Provenance Active", "violet")}
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    return selected_ws_id, active_ws_name
