"""Streamlit UI for generating, previewing, loading offline, and exporting Research Reports."""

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
        st.markdown(f"### {report.title}")
        st.caption(
            f"Type: `{report.report_type.value}` | Generated: `{report.generated_at_iso}` | "
            f"Videos: {', '.join(report.selected_video_titles)}"
        )
        st.markdown("**Executive Summary**")
        st.write(report.executive_summary)

        _render_claim_list("Main Findings", report.main_findings)

        st.markdown("**Important Concepts**")
        if not report.important_concepts:
            st.caption("None isolated.")
        else:
            for ic in report.important_concepts:
                badge = ic.provenance.value.replace("_", " ").title()
                st.markdown(
                    f"- **{ic.name}** (`{ic.node_type}`, `[{badge}]`): {ic.description} — {_format_citation_links(ic.citations)}"
                )

        st.markdown("**Source-by-Source Findings**")
        if not report.source_findings:
            st.caption("No source-level sections produced.")
        else:
            for sf in report.source_findings:
                with st.expander(sf.video_title, expanded=False):
                    if sf.summary:
                        st.write(sf.summary)
                    _render_claim_list("Findings", sf.findings)

        _render_claim_list("Similarities", report.similarities)
        _render_claim_list("Differences", report.differences)

        st.markdown("**Candidate Disagreements**")
        if not report.candidate_disagreements:
            st.caption("No material disagreements flagged.")
        else:
            for dis in report.candidate_disagreements:
                st.markdown(f"- **{dis.topic}** (`{dis.label}`): {dis.explanation}")
                st.caption(f"Claim A: {dis.claim_a} | Claim B: {dis.claim_b}")

    if report.evidence_limitations:
        with st.expander("Evidence Limitations", expanded=False):
            for lim in report.evidence_limitations:
                st.markdown(f"- {lim}")

    if report.unanswered_questions:
        with st.expander("Unanswered Questions", expanded=False):
            for uq in report.unanswered_questions:
                st.markdown(f"- {uq}")

    if report.bibliography:
        with st.expander(f"Source Bibliography ({len(report.bibliography)} verified references)", expanded=False):
            for bib in report.bibliography:
                link = (
                    f"[{bib.video_title} — {bib.timestamp_label}]({bib.timestamp_url})"
                    if bib.timestamp_url
                    else f"{bib.video_title} — {bib.timestamp_label}"
                )
                st.markdown(f"- **{bib.citation_id}** (Segment `{bib.segment_id}`): {link} — _{bib.excerpt}_")

    if report.answer_status != AnswerStatus.GENERATION_FAILED:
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
            )
        with d2:
            st.download_button(
                "Download HTML Report (.html)",
                data=html_content,
                file_name="vidscope_research_report.html",
                mime="text/html",
                key="report_download_html",
            )


def render_reports_tab(
    *,
    repository: VideoRepository,
    session_factory,
    settings: Settings,
) -> None:
    """Render Day 4 evidence-backed Research Reports generation, offline history, and exports."""
    st.subheader("Evidence-Backed Research Reports")
    st.caption(
        "Generate structured, strictly cited reports and export to Markdown or standalone HTML."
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
    selected_ws_id = st.selectbox(
        "Report Workspace",
        options=[ws.id for ws in workspaces],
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
        with st.expander(f"Previously Generated Reports ({len(saved_records)} cached in Neon)", expanded=False):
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
