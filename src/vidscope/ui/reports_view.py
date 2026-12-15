"""Streamlit Research Studio for generating, inspecting, and exporting 8-section Research Briefs."""

from __future__ import annotations

import streamlit as st

from vidscope.answering.models import AnswerStatus, Citation
from vidscope.core.config import Settings
from vidscope.core.exceptions import VidScopeError, sanitize_error_message
from vidscope.db.repository import VideoRepository
from vidscope.knowledge.queries import KnowledgeGraphQueryService
from vidscope.knowledge.repository import KnowledgeGraphRepository
from vidscope.reports.exporter import export_report_html, export_report_markdown
from vidscope.reports.models import ReportClaim, ReportType, ResearchReport
from vidscope.reports.report_generator import ResearchReportService
from vidscope.retrieval.embeddings import GeminiEmbeddingService
from vidscope.retrieval.hybrid_search import HybridSearchService
from vidscope.retrieval.keyword_search import KeywordSearchService
from vidscope.retrieval.semantic_search import SemanticSearchService
from vidscope.ui.theme import esc, status_pill_html


def _build_report_service(
    *,
    video_repository: VideoRepository,
    kg_repository: KnowledgeGraphRepository,
    session_factory,
    settings: Settings,
) -> ResearchReportService:
    embedding_service = GeminiEmbeddingService(settings=settings)
    semantic_service = SemanticSearchService(
        session_factory=session_factory,
        embedding_service=embedding_service,
    )
    keyword_service = KeywordSearchService(session_factory=session_factory)
    hybrid_service = HybridSearchService(
        semantic_service=semantic_service,
        keyword_service=keyword_service,
        settings=settings,
    )
    kg_query = KnowledgeGraphQueryService(kg_repository, settings=settings)
    return ResearchReportService(
        search_service=hybrid_service,
        video_repository=video_repository,
        kg_repository=kg_repository,
        kg_query_service=kg_query,
        settings=settings,
    )


def _format_citation_links(citations: list[Citation]) -> str:
    return " | ".join(
        f"[{c.display_label}]({c.timestamp_url})" if c.timestamp_url else c.display_label
        for c in citations
    )


def _render_claim_list(heading: str, claims: list[ReportClaim]) -> None:
    if heading:
        st.markdown(f"**{heading}**")
    if not claims:
        st.caption("None identified in the supplied evidence.")
        return
    for claim in claims:
        badge = claim.provenance.value.replace("_", " ").title()
        st.markdown(f"- `[{badge}]` {claim.statement} — {_format_citation_links(claim.citations)}")


def _render_report_preview(report: ResearchReport) -> None:
    c1, c2, c3 = st.columns(3)
    c1.metric("Report Status", report.answer_status.value.replace("_", " ").title())
    c2.metric("Evidence Sufficiency", report.sufficiency_state.value.title())
    c3.metric("Verified Citations", str(len(report.bibliography)))

    if report.answer_status == AnswerStatus.GENERATION_FAILED:
        prefix = f"[{report.error_category}] " if report.error_category else ""
        st.error(f"{prefix}{report.error_message or report.executive_summary}")
        if report.bibliography:
            st.info(
                f"{len(report.bibliography)} retrieved transcript segment(s) remain preserved below for inspection."
            )
    else:
        st.markdown(
            f"""
            <div class="vs-card-elevated" style="margin:0.85rem 0;">
                <div style="margin-bottom:0.45rem;">
                    {status_pill_html(report.report_type.value.replace("_", " ").upper(), "blue")}
                    {status_pill_html(f"SUFFICIENCY: {report.sufficiency_state.value.upper()}", "green")}
                </div>
                <h3 style="margin:0.15rem 0 0.35rem 0;">{esc(report.title)}</h3>
                <div style="font-size:0.82rem;color:#94a3b8;">
                    Generated: <code>{esc(report.generated_at_iso[:19])}</code> · Sources: {esc(", ".join(report.selected_video_titles) or "None")}
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        # 1. Executive Summary
        st.markdown("#### 1. Executive Summary")
        st.write(report.executive_summary)

        # 2. Key Findings
        st.markdown("#### 2. Key Findings")
        _render_claim_list("Main Findings", report.main_findings)
        if report.important_concepts:
            st.markdown("**Key Concepts & Entities**")
            for ic in report.important_concepts:
                badge = ic.provenance.value.replace("_", " ").title()
                st.markdown(
                    f"- **{ic.name}** (`{ic.node_type}`, `[{badge}]`): {ic.description} — {_format_citation_links(ic.citations)}"
                )
        if report.source_findings:
            with st.expander(f"Source-by-Source Findings ({len(report.source_findings)} video(s))", expanded=False):
                for sf in report.source_findings:
                    st.markdown(f"**{sf.video_title}**")
                    if sf.summary:
                        st.write(sf.summary)
                    _render_claim_list("", sf.findings)

        # 3. Supporting Evidence
        st.markdown("#### 3. Supporting Evidence")
        _render_claim_list("Aligned Points Across Sources", report.similarities)
        if report.bibliography:
            st.caption(
                f"{len(report.bibliography)} database-verified transcript excerpt(s) anchor the claims above (full trace under Section 5)."
            )

        # 4. Conflicting Evidence
        st.markdown("#### 4. Conflicting Evidence & Differences")
        _render_claim_list("Identified Differences", report.differences)
        if not report.candidate_disagreements:
            st.caption("No candidate disagreements flagged across the retrieved evidence.")
        else:
            for dis in report.candidate_disagreements:
                st.markdown(f"- **{dis.topic}** (`{dis.label}`): {dis.explanation}")
                st.caption(f"Claim A: {dis.claim_a} | Claim B: {dis.claim_b}")

    # 5. Source References
    st.markdown("#### 5. Source References")
    if not report.bibliography:
        st.caption("No database-verified source references attached.")
    else:
        with st.expander(f"Source Bibliography ({len(report.bibliography)} verified references)", expanded=True):
            for bib in report.bibliography:
                link = (
                    f"[{bib.video_title} — {bib.timestamp_label}]({bib.timestamp_url})"
                    if bib.timestamp_url
                    else f"{bib.video_title} — {bib.timestamp_label}"
                )
                st.markdown(f"- **{bib.citation_id}** (Segment `{bib.segment_id}`): {link} — _{bib.excerpt}_")

    # 6. Uncertainty and Limitations
    st.markdown("#### 6. Uncertainty & Limitations")
    if not report.evidence_limitations:
        st.caption("No explicit coverage limitations noted for this query scope.")
    else:
        for lim in report.evidence_limitations:
            st.markdown(f"- {lim}")

    # 7. Unresolved Questions
    st.markdown("#### 7. Unresolved Questions")
    if not report.unanswered_questions:
        st.caption("No open unresolved questions recorded for the selected evidence.")
    else:
        for uq in report.unanswered_questions:
            st.markdown(f"- {uq}")

    # 8. Conclusion
    st.markdown("#### 8. Conclusion")
    st.markdown(
        f"""
        <div class="vs-card">
            <div style="font-size:0.9rem;color:#cbd5e1;">
                Brief status: <strong>{esc(report.answer_status.value.replace('_', ' ').title())}</strong> ·
                Evidence sufficiency: <strong>{esc(report.sufficiency_state.value.title())}</strong> ·
                Grounded findings: <strong>{len(report.main_findings)}</strong> ·
                Verified references: <strong>{len(report.bibliography)}</strong> across <strong>{len(report.selected_video_titles)}</strong> selected video(s).
                All claims remain bounded strictly to the cited transcript segments above.
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if report.answer_status != AnswerStatus.GENERATION_FAILED:
        st.markdown("<div style='height:0.65rem;'></div>", unsafe_allow_html=True)
        md_content = export_report_markdown(report)
        html_content = export_report_html(report)
        d1, d2 = st.columns(2)
        with d1:
            st.download_button(
                "Download Markdown Report (.md)",
                data=md_content,
                file_name="vidscope_research_report.md",
                mime="text/markdown",
                key="report_download_md",
                use_container_width=True,
            )
        with d2:
            st.download_button(
                "Download HTML Report (.html)",
                data=html_content,
                file_name="vidscope_research_report.html",
                mime="text/html",
                key="report_download_html",
                use_container_width=True,
            )


def render_reports_tab(
    *,
    repository: VideoRepository,
    session_factory,
    settings: Settings,
    active_workspace_id: str | None = None,
) -> None:
    """Render Research Studio: 8-section structured brief generation, history, and MD/HTML export."""
    st.markdown("## Research Studio")
    st.caption(
        "Synthesize structured, strictly cited 8-section research briefs and export to Markdown or standalone HTML."
    )

    try:
        workspaces = repository.list_workspaces()
    except VidScopeError as exc:
        st.error(sanitize_error_message(str(exc)))
        return

    if not workspaces:
        st.info("No workspaces found. Ingest a YouTube video first.")
        return

    ws_labels = {
        ws.id: f"{ws.name} (Default)" if ws.is_default else ws.name
        for ws in workspaces
    }
    ws_ids = [ws.id for ws in workspaces]
    default_idx = ws_ids.index(active_workspace_id) if active_workspace_id in ws_ids else 0
    selected_ws_id = st.selectbox(
        "Report Workspace",
        options=ws_ids,
        index=default_idx,
        format_func=lambda wid: ws_labels.get(wid, wid),
        key="report_workspace_select",
    )
    videos = repository.list_videos(workspace_id=selected_ws_id, limit=200)
    if not videos:
        st.info("No ingested videos in this workspace yet.")
        return

    video_labels = {
        v.id: f"{v.title} ({v.youtube_id or v.id[:8]})" for v in videos
    }
    kg_repo = KnowledgeGraphRepository(session_factory)

    c_type, c_vids = st.columns([1, 2])
    with c_type:
        report_type = st.selectbox(
            "Report Type",
            options=list(ReportType),
            format_func=lambda rt: rt.value.replace("_", " ").title(),
            key="report_type_select",
        )
    with c_vids:
        default_vids = (
            [videos[0].id]
            if report_type == ReportType.SINGLE_VIDEO
            else [v.id for v in videos[: min(2, len(videos))]]
        )
        selected_vids = st.multiselect(
            "Selected videos",
            options=[v.id for v in videos],
            default=default_vids,
            format_func=lambda vid: video_labels.get(vid, vid),
            key="report_video_multiselect",
        )

    question = st.text_input(
        "Research question or report topic",
        placeholder="e.g., How do neural network weights, biases, and gradient descent produce learning?",
        key="report_question_input",
    )

    if st.button("Generate Research Report", type="primary", key="report_generate_button"):
        if not question.strip():
            st.warning("Enter a research question or topic first.")
        else:
            with st.spinner("Retrieving hybrid evidence, validating citations, and building report..."):
                try:
                    service = _build_report_service(
                        video_repository=repository,
                        kg_repository=kg_repo,
                        session_factory=session_factory,
                        settings=settings,
                    )
                    report = service.generate(
                        question.strip(),
                        workspace_id=selected_ws_id,
                        report_type=report_type,
                        selected_video_ids=selected_vids or None,
                    )
                    st.session_state["active_research_report"] = report
                except Exception as exc:
                    secret = None
                    try:
                        secret = settings.google_api_key.get_secret_value() if settings.google_api_key else None
                    except Exception:
                        secret = None
                    st.error(sanitize_error_message(str(exc), secret))

    saved_records = kg_repo.list_reports(workspace_id=selected_ws_id, limit=25)
    if saved_records:
        with st.expander(f"Report History ({len(saved_records)} cached in Neon PostgreSQL)", expanded=False):
            saved_map = {
                r["id"]: f"{r['title']} [{r['report_type']}] ({r['created_at_iso'][:19]})"
                for r in saved_records
            }
            chosen_saved = st.selectbox(
                "Select saved report (works offline from Gemini)",
                options=[r["id"] for r in saved_records],
                format_func=lambda rid: saved_map.get(rid, rid),
                key="report_saved_select",
            )
            if st.button("Load Saved Report", key="report_load_saved_button"):
                matched = next(r for r in saved_records if r["id"] == chosen_saved)
                st.session_state["active_research_report"] = ResearchReport.from_json(
                    matched["report_payload_json"],
                    report_id=matched["id"],
                )

    active_report: ResearchReport | None = st.session_state.get("active_research_report")
    if active_report is not None:
        st.divider()
        _render_report_preview(active_report)
