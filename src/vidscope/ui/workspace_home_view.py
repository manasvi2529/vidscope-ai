"""Intelligence Home workspace overview and guided onboarding flow."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import streamlit as st

from vidscope.core.config import Settings
from vidscope.core.exceptions import VidScopeError
from vidscope.db.repository import DatabaseHealth, VideoRepository
from vidscope.knowledge.repository import KnowledgeGraphRepository
from vidscope.reports.models import ResearchReport
from vidscope.ui.theme import esc, evidence_flow_strip_svg, status_pill_html


def _render_guided_flow(
    *,
    has_workspace: bool,
    video_count: int,
    completed_embeddings: int,
    has_investigation: bool,
    has_report: bool,
) -> None:
    steps = [
        ("01", "Workspace", has_workspace),
        ("02", "Add Videos", video_count > 0),
        ("03", "Index Segs", completed_embeddings > 0),
        ("04", "Ask Query", has_investigation),
        ("05", "Audit Trail", has_investigation),
        ("06", "Brief Export", has_report),
    ]
    first_pending = next((idx for idx, (_, _, done) in enumerate(steps) if not done), None)
    cards: list[str] = []
    for idx, (num, title, done) in enumerate(steps):
        cls = "is-done" if done else ("is-active" if idx == first_pending else "")
        state_lbl = "Ready" if done else ("Next" if idx == first_pending else "Pending")
        cards.append(
            f'<div class="vs-step-chip {cls}">'
            f'<span class="vs-mono" style="font-size:0.7rem;">STEP {num} · {state_lbl}</span>'
            f"<strong>{esc(title)}</strong>"
            "</div>"
        )
    st.markdown(f'<div class="vs-step-strip">{"".join(cards)}</div>', unsafe_allow_html=True)


def render_intelligence_home(
    *,
    repository: VideoRepository,
    kg_repository: KnowledgeGraphRepository,
    health: DatabaseHealth,
    settings: Settings,
    active_workspace_id: str,
    active_workspace_name: str,
    on_navigate: Callable[[str], None],
) -> None:
    """Render Intelligence Home with real workspace metrics, recent artifacts, and quick actions."""
    try:
        videos = repository.list_videos(workspace_id=active_workspace_id, limit=200)
        emb_stats = repository.get_embedding_stats(workspace_id=active_workspace_id)
        jobs = repository.list_ingestion_jobs(limit=5)
    except VidScopeError as exc:
        st.error(exc.message)
        return

    try:
        kg_stats = kg_repository.get_checkpoint_stats(active_workspace_id)
        saved_reports = kg_repository.list_reports(workspace_id=active_workspace_id, limit=10)
    except Exception:
        kg_stats = {"total_segments": 0, "completed_segments": 0, "pending_segments": 0, "failed_segments": 0}
        saved_reports = []

    investigations: list[dict[str, Any]] = st.session_state.get("investigation_history", [])
    has_investigation = bool(
        investigations
        or st.session_state.get("research_answer_response") is not None
    )
    has_report = bool(saved_reports or st.session_state.get("active_research_report") is not None)

    st.markdown(
        f"""
        <div class="vs-card-elevated" style="margin-bottom:1.1rem;">
            <div style="display:flex;justify-content:space-between;align-items:flex-start;flex-wrap:wrap;gap:1rem;">
                <div>
                    <div style="margin-bottom:0.45rem;">
                        {status_pill_html(f"ACTIVE WORKSPACE · {active_workspace_name}", "blue")}
                        {status_pill_html(f"pgvector v{health.pgvector_version or 'enabled'}", "green")}
                    </div>
                    <h2 style="margin:0.2rem 0 0.35rem 0;font-size:1.65rem;">Intelligence Home</h2>
                    <p style="margin:0;color:#cbd5e1;font-size:0.93rem;max-width:64ch;">
                        Investigate multi-video evidence, trace every claim along the Evidence Trail, and publish strictly cited research briefs.
                    </p>
                </div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    cta_a, cta_b, cta_c = st.columns([1.2, 1.2, 1.6])
    with cta_a:
        if st.button(
            "Start Investigation",
            type="primary",
            key="home_start_investigation_btn",
            use_container_width=True,
        ):
            on_navigate("explorer")
    with cta_b:
        if st.button(
            "Add Videos",
            key="home_add_videos_btn",
            use_container_width=True,
        ):
            on_navigate("library")
    with cta_c:
        if st.button(
            "Open Evaluation Center",
            key="home_open_eval_btn",
            use_container_width=True,
        ):
            on_navigate("evaluation")

    _render_guided_flow(
        has_workspace=bool(active_workspace_id),
        video_count=len(videos),
        completed_embeddings=emb_stats.completed_segments,
        has_investigation=has_investigation,
        has_report=has_report,
    )

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Indexed Videos", str(len(videos)))
    m2.metric(
        "Vector Segments",
        f"{emb_stats.completed_segments} / {emb_stats.total_segments}",
    )
    m3.metric(
        "KG Segments Extracted",
        f"{kg_stats.get('completed_segments', 0)} / {kg_stats.get('total_segments', 0)}",
    )
    m4.metric("Saved Briefs", str(len(saved_reports)))

    col_left, col_right = st.columns([1.05, 0.95], gap="large")
    with col_left:
        st.markdown("#### Recent Investigations (This Session)")
        ws_investigations = [
            inv for inv in investigations if inv.get("workspace_id") == active_workspace_id
        ]
        if not ws_investigations:
            empty_html = (
                '<div class="vs-card">'
                f'<div style="margin-bottom:0.55rem;">{status_pill_html("NO SESSION QUERIES YET", "slate")}</div>'
                '<p style="font-size:0.9rem;color:#cbd5e1;margin-bottom:0.8rem;">'
                "Launch <strong>Evidence Explorer</strong> to ask a cross-video question and generate an interactive Evidence Trail."
                "</p>"
                f"{evidence_flow_strip_svg()}"
                "</div>"
            )
            st.markdown(empty_html, unsafe_allow_html=True)
        else:
            for idx, item in enumerate(reversed(ws_investigations[-4:]), start=1):
                st.markdown(
                    f"""
                    <div class="vs-trail-node">
                        <div style="display:flex;justify-content:space-between;align-items:center;">
                            <span class="vs-mono" style="font-size:0.74rem;color:#93c5fd;">{esc(item.get("status_label", "Investigated"))}</span>
                            <span class="vs-mono" style="font-size:0.74rem;color:#94a3b8;">{esc(item.get("citation_count", 0))} citation(s)</span>
                        </div>
                        <div style="font-weight:600;color:#f8fafc;margin-top:0.25rem;">{esc(item.get("question", ""))}</div>
                        <div style="font-size:0.82rem;color:#94a3b8;margin-top:0.2rem;">{esc(item.get("strength", ""))}</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

    with col_right:
        st.markdown("#### Saved Research Briefs (Neon PostgreSQL)")
        if not saved_reports:
            st.markdown(
                """
                <div class="vs-card">
                    <div style="margin-bottom:0.5rem;">
                        <span class="vs-pill vs-pill-slate">NO SAVED BRIEFS IN WORKSPACE</span>
                    </div>
                    <p style="font-size:0.9rem;color:#cbd5e1;margin:0;">
                        Generate cited single-video or comparative briefs inside <strong>Research Studio</strong>.
                        Saved briefs persist in Neon PostgreSQL for offline inspection and HTML/Markdown export.
                    </p>
                </div>
                """,
                unsafe_allow_html=True,
            )
        else:
            for rep in saved_reports[:4]:
                c_info, c_btn = st.columns([3.2, 1.3], vertical_alignment="center")
                with c_info:
                    st.markdown(
                        f"**{esc(rep['title'])}**  \n"
                        f"`{rep['report_type']}` · {rep['created_at_iso'][:10]}"
                    )
                with c_btn:
                    if st.button("Open Brief", key=f"home_open_rep_{rep['id']}", use_container_width=True):
                        st.session_state["active_research_report"] = ResearchReport.from_json(
                            rep["report_payload_json"],
                            report_id=rep["id"],
                        )
                        on_navigate("reports")

        with st.expander("System & Ingestion Status", expanded=False):
            st.markdown(
                f"- **Database:** `{health.database_name or 'Connected'}` (`{health.postgres_version or 'PostgreSQL 18'}`)\n"
                f"- **Vector Extension:** `pgvector v{health.pgvector_version or 'enabled'}`\n"
                f"- **Embedding Model:** `{settings.gemini_embedding_model}` (`{settings.embedding_dimension}d`)\n"
                f"- **Generation Model:** `{settings.gemini_generation_model}`\n"
                f"- **Pending / Failed Embeddings:** `{emb_stats.pending_segments}` pending / `{emb_stats.failed_segments}` failed"
            )
            if jobs:
                st.markdown("**Recent Ingestion Jobs**")
                for j in jobs:
                    err = f" · `{j.error_code}`" if j.error_code else ""
                    st.caption(f"{j.status.upper()} · {j.source_type} · {j.progress_percent}%{err}")

    with st.expander("Advanced Workspace Management", expanded=False):
        create_fn = getattr(repository, "create_workspace", None)
        if callable(create_fn):
            with st.form("home_create_workspace_form", clear_on_submit=True):
                new_ws_name = st.text_input(
                    "Create New Isolated Workspace",
                    placeholder="e.g., CS229 Lectures",
                    key="home_new_ws_name",
                )
                created = st.form_submit_button("Create Workspace")
                if created:
                    if not new_ws_name.strip():
                        st.warning("Enter a workspace name before creating.")
                    else:
                        try:
                            ws = create_fn(new_ws_name.strip())
                            st.session_state["active_workspace_id"] = ws.id
                            st.success(f"Created workspace '{ws.name}'.")
                            st.rerun()
                        except VidScopeError as exc:
                            st.error(exc.message)
        else:
            st.caption("Workspace creation is disabled in read-only or mocked test mode.")
