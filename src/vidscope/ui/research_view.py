"""Streamlit Evidence Explorer and Claim & Contradiction Lab UI views."""

from __future__ import annotations

import inspect
from collections.abc import Callable

import streamlit as st

from vidscope.answering.answer_engine import AnswerEngine
from vidscope.answering.comparison import CrossVideoComparisonService
from vidscope.answering.contradictions import ContradictionDetector
from vidscope.answering.models import (
    AnswerResponse,
    AnswerStatus,
    Citation,
    ComparisonPoint,
    ComparisonResponse,
    ContradictionLabel,
    ContradictionReport,
    EvidenceItem,
    EvidenceStrength,
    ReviewStatus,
)
from vidscope.core.config import Settings
from vidscope.core.exceptions import VidScopeError, sanitize_error_message
from vidscope.db.repository import VideoRepository
from vidscope.ingestion.validator import format_timestamp
from vidscope.retrieval.embeddings import GeminiEmbeddingService
from vidscope.retrieval.hybrid_search import HybridSearchService
from vidscope.retrieval.keyword_search import KeywordSearchService
from vidscope.retrieval.models import SearchMode
from vidscope.retrieval.semantic_search import SemanticSearchService
from vidscope.ui.evidence_trail_view import render_evidence_trail_panel
from vidscope.ui.theme import esc, status_pill_html

_STRENGTH_STYLES = {
    EvidenceStrength.STRONG: "Strong evidence",
    EvidenceStrength.MODERATE: "Moderate evidence",
    EvidenceStrength.LIMITED: "Limited evidence",
    EvidenceStrength.INSUFFICIENT: "Insufficient evidence",
}

_EXPLORER_MODE_OPTIONS: dict[str, SearchMode] = {
    "Hybrid (RRF)": SearchMode.HYBRID,
    "Semantic (pgvector)": SearchMode.SEMANTIC,
    "Keyword (PostgreSQL FTS)": SearchMode.KEYWORD,
}


def _build_services(
    *,
    repository: VideoRepository,
    session_factory,
    settings: Settings,
) -> tuple[AnswerEngine, CrossVideoComparisonService, ContradictionDetector]:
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
    answer_engine = AnswerEngine(
        search_service=hybrid_service,
        repository=repository,
        settings=settings,
    )
    comparison_service = CrossVideoComparisonService(
        search_service=hybrid_service,
        repository=repository,
        settings=settings,
    )
    contradiction_detector = ContradictionDetector(
        search_service=hybrid_service,
        repository=repository,
        settings=settings,
    )
    return answer_engine, comparison_service, contradiction_detector


def _format_citation_markdown(citation: Citation) -> str:
    if citation.timestamp_url:
        return f"[{citation.display_label}]({citation.timestamp_url})"
    return citation.display_label


def _render_citations_list(citations: list[Citation]) -> None:
    if not citations:
        st.caption("No database-verified citations attached.")
        return

    for citation in citations:
        header = _format_citation_markdown(citation)
        st.markdown(f"- {header}")
        with st.expander(f"Source Excerpt: {citation.citation_id} ({citation.display_label})", expanded=False):
            st.write(citation.cited_text)
            if citation.timestamp_url:
                st.markdown(f"Open YouTube segment: {header}")


def _render_comparison_points(title: str, points: list[ComparisonPoint]) -> None:
    st.markdown(f"**{title}**")
    if not points:
        st.caption("None identified in the retrieved evidence.")
        return
    for point in points:
        citation_links = " | ".join(_format_citation_markdown(c) for c in point.citations)
        st.markdown(f"- {point.statement} — {citation_links}")


def _render_evidence_inspector(
    evidence_items: list[EvidenceItem],
    *,
    source_label: str,
) -> None:
    st.markdown("### Supporting Evidence & Segment Scores")
    st.caption(
        f"Showing {len(evidence_items)} retrieved transcript segment(s) from **{source_label}**."
    )
    if not evidence_items:
        st.info("Run an investigation, comparison, or contradiction scan to inspect retrieved segments.")
        return

    for item in evidence_items:
        ts_range = f"{format_timestamp(item.start_sec)} -> {format_timestamp(item.end_sec)}"
        expander_title = f"{item.evidence_id} | {item.video_title} | {ts_range} | Score {item.score:.4f}"
        with st.expander(expander_title, expanded=False):
            meta_cols = st.columns(4)
            meta_cols[0].metric("Composite Score", f"{item.score:.4f}")
            meta_cols[1].metric(
                "Semantic Cosine",
                f"{item.semantic_score:.3f}" if item.semantic_score is not None else "n/a",
            )
            meta_cols[2].metric(
                "Keyword FTS",
                f"{item.keyword_score:.3f}" if item.keyword_score is not None else "n/a",
            )
            meta_cols[3].metric(
                "RRF Score",
                f"{item.rrf_score:.4f}" if item.rrf_score is not None else "n/a",
            )
            st.caption(f"Inclusion rationale: {item.inclusion_reason}")
            st.caption(
                f"Workspace ID: `{item.workspace_id}` | Video ID: `{item.video_id}` | "
                f"Segment ID: `{item.segment_id}` | Channel: {item.channel or 'Unknown'}"
            )
            st.write(item.cleaned_text)
            if item.timestamp_url:
                st.markdown(f"[Open YouTube at {item.timestamp_label}]({item.timestamp_url})")


def _render_generation_failure_banner(
    *,
    message: str,
    error_category: str | None,
    limitations: list[str],
    evidence_count: int,
) -> None:
    """Display an actionable, secret-free error banner while highlighting preserved evidence."""
    prefix = f"[{error_category}] " if error_category else ""
    st.error(f"{prefix}{message}")
    if evidence_count > 0:
        st.info(
            f"{evidence_count} retrieved transcript segment(s) are preserved below in Section D (Evidence Inspector)."
        )
    if limitations:
        with st.expander("Diagnostic Details & Recovery Actions", expanded=True):
            for note in limitations:
                st.markdown(f"- {note}")


def _safe_error_display(exc: Exception, settings: Settings) -> None:
    secret = None
    try:
        secret = settings.google_api_key.get_secret_value() if settings.google_api_key else None
    except Exception:
        secret = None
    msg = sanitize_error_message(str(exc), secret)
    if isinstance(exc, VidScopeError) and exc.hint:
        st.error(f"{msg} Hint: {sanitize_error_message(exc.hint, secret)}")
    else:
        st.error(f"Research operation failed safely: {msg}")


def _resolve_workspace_and_videos(
    *,
    repository: VideoRepository,
    settings: Settings,
    active_workspace_id: str | None,
    select_key: str,
    select_label: str,
):
    try:
        workspaces = repository.list_workspaces()
    except VidScopeError as exc:
        _safe_error_display(exc, settings)
        return None, [], {}, []

    if not workspaces:
        st.info("No workspaces available yet. Ingest a YouTube video first.")
        return None, [], {}, []

    ws_labels = {
        ws.id: f"{ws.name} (Default)" if ws.is_default else ws.name
        for ws in workspaces
    }
    ws_ids = [ws.id for ws in workspaces]
    default_idx = ws_ids.index(active_workspace_id) if active_workspace_id in ws_ids else 0
    selected_ws_id = st.selectbox(
        select_label,
        options=ws_ids,
        index=default_idx,
        format_func=lambda wid: ws_labels.get(wid, wid),
        key=select_key,
    )
    videos = repository.list_videos(workspace_id=selected_ws_id, limit=200)
    if not videos:
        st.info("This workspace has no ingested videos yet. Add YouTube videos or upload transcripts in Video Library.")
        return selected_ws_id, [], {}, []

    video_labels = {
        v.id: f"{v.title} ({v.youtube_id or v.id[:8]})" for v in videos
    }
    video_ids = [v.id for v in videos]
    return selected_ws_id, videos, video_labels, video_ids


def _render_source_coverage_card(answer_resp: AnswerResponse) -> None:
    contrib = answer_resp.contributing_videos
    non_contrib = answer_resp.non_contributing_videos
    contrib_badges = " ".join(status_pill_html(v, "green") for v in contrib) or status_pill_html("None", "slate")
    non_contrib_badges = " ".join(status_pill_html(v, "amber") for v in non_contrib) or status_pill_html("None", "slate")
    st.markdown(
        f"""
        <div class="vs-card" style="margin:0.85rem 0;">
            <div class="vs-mono" style="font-size:0.74rem;color:#93c5fd;margin-bottom:0.45rem;">SOURCE COVERAGE &amp; SUFFICIENCY</div>
            <div style="margin-bottom:0.45rem;font-size:0.86rem;color:#cbd5e1;">
                <strong>Contributing Sources ({len(contrib)}):</strong><br/>
                <div style="margin-top:0.25rem;display:flex;flex-wrap:wrap;gap:0.35rem;">{contrib_badges}</div>
            </div>
            <div style="font-size:0.86rem;color:#cbd5e1;">
                <strong>Did Not Contribute Qualifying Evidence ({len(non_contrib)}):</strong><br/>
                <div style="margin-top:0.25rem;display:flex;flex-wrap:wrap;gap:0.35rem;">{non_contrib_badges}</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _render_explorer_section(
    *,
    repository: VideoRepository,
    session_factory,
    settings: Settings,
    selected_ws_id: str,
    video_ids: list[str],
    video_labels: dict[str, str],
    on_navigate: Callable[[str], None] | None = None,
    include_trail_tab: bool = True,
) -> None:
    st.markdown("#### Investigation Canvas")
    c_vids, c_mode = st.columns([2.2, 1.1])
    with c_vids:
        ask_video_ids = st.multiselect(
            "Select videos (leave empty to investigate all workspace videos)",
            options=video_ids,
            format_func=lambda vid: video_labels.get(vid, vid),
            key="research_video_multiselect",
        )
    with c_mode:
        mode_label = st.selectbox(
            "Retrieval Mode",
            options=list(_EXPLORER_MODE_OPTIONS.keys()),
            key="explorer_retrieval_mode",
        )
    selected_mode = _EXPLORER_MODE_OPTIONS[mode_label]

    with st.expander("Advanced Settings (Retrieval Envelope)", expanded=False):
        max_segments = st.slider(
            "Max evidence segments retrieved",
            min_value=4,
            max_value=24,
            value=settings.qa_max_evidence_segments,
            key="explorer_max_segments",
        )

    question_input = st.text_area(
        "Research question",
        placeholder="e.g., How do these videos explain weights, biases, and gradient descent?",
        key="research_question_input",
        height=92,
    )
    ask_clicked = st.button("Ask Research Question", type="primary", key="research_ask_button")

    if ask_clicked:
        if not question_input.strip():
            st.warning("Enter a research question before querying.")
        else:
            with st.spinner("Retrieving evidence, assessing sufficiency, and verifying citations..."):
                try:
                    answer_engine, _, _ = _build_services(
                        repository=repository,
                        session_factory=session_factory,
                        settings=settings,
                    )
                    kwargs: dict = {
                        "workspace_id": selected_ws_id,
                        "selected_video_ids": ask_video_ids or None,
                        "max_segments": int(max_segments),
                    }
                    if "mode" in inspect.signature(answer_engine.answer).parameters:
                        kwargs["mode"] = selected_mode
                    response = answer_engine.answer(question_input.strip(), **kwargs)
                    st.session_state["research_answer_response"] = response
                    st.session_state["research_latest_source"] = "Ask Across Videos"
                    history = st.session_state.setdefault("investigation_history", [])
                    history.append(
                        {
                            "workspace_id": selected_ws_id,
                            "question": question_input.strip(),
                            "status_label": response.answer_status.value.replace("_", " ").title(),
                            "strength": response.evidence_strength.value,
                            "citation_count": len(response.citations),
                        }
                    )
                except Exception as exc:
                    _safe_error_display(exc, settings)

    answer_resp: AnswerResponse | None = st.session_state.get("research_answer_response")
    if answer_resp is None:
        st.info(
            "Select target videos, pick a retrieval mode, and run a question to inspect grounded findings alongside timestamped supporting excerpts."
        )
        return

    strength_label = _STRENGTH_STYLES.get(
        answer_resp.evidence_strength, answer_resp.evidence_strength.value
    )
    col_status, col_strength, col_count = st.columns(3)
    col_status.metric("Answer Status", answer_resp.answer_status.value.replace("_", " ").title())
    col_strength.metric("Evidence Strength", strength_label)
    col_count.metric("Verified Citations", str(len(answer_resp.citations)))

    left_answer, right_evidence = st.columns([1.1, 1.0], gap="large")
    with left_answer:
        st.markdown("#### Answer Canvas")
        if answer_resp.answer_status == AnswerStatus.INSUFFICIENT_EVIDENCE:
            st.warning(answer_resp.answer_text)
            st.caption(
                f"Abstention Rationale: {answer_resp.sufficiency.rationale or 'Retrieved evidence fell below deterministic sufficiency requirements.'}"
            )
        elif answer_resp.answer_status == AnswerStatus.GENERATION_FAILED:
            _render_generation_failure_banner(
                message=answer_resp.answer_text,
                error_category=answer_resp.error_category,
                limitations=answer_resp.limitations,
                evidence_count=len(answer_resp.evidence_items),
            )
        else:
            st.markdown(
                f'<div class="vs-card-elevated" style="margin-bottom:0.85rem;"><div style="font-size:0.97rem;color:#f8fafc;line-height:1.65;">{esc(answer_resp.answer_text)}</div></div>',
                unsafe_allow_html=True,
            )
            if answer_resp.key_points:
                _render_comparison_points("Key Findings", answer_resp.key_points)

        st.caption(
            f"Evidence Sufficiency: `{answer_resp.evidence_sufficiency.value}` · {answer_resp.confidence}"
        )
        _render_source_coverage_card(answer_resp)

        if answer_resp.limitations and answer_resp.answer_status != AnswerStatus.GENERATION_FAILED:
            with st.expander("Limitations & Abstention Notes", expanded=False):
                for note in answer_resp.limitations:
                    st.markdown(f"- {note}")

        st.markdown("**Verified Citations**")
        _render_citations_list(answer_resp.citations)

    with right_evidence:
        _render_evidence_inspector(
            answer_resp.evidence_items,
            source_label=f"{selected_mode.value} retrieval",
        )

    if include_trail_tab:
        st.divider()
        t_head, t_btn = st.columns([3.5, 1.2], vertical_alignment="center")
        with t_head:
            st.markdown("### Evidence Trail (Claim Provenance Lineage)")
        with t_btn:
            if on_navigate is not None and st.button(
                "Open Dedicated Trail View",
                key="explorer_open_trail_btn",
                use_container_width=True,
            ):
                on_navigate("trail")
        render_evidence_trail_panel(
            answer_resp=answer_resp,
            comparison_resp=st.session_state.get("research_comparison_response"),
            contradiction_report=st.session_state.get("research_contradiction_report"),
            key_prefix="explorer_trail",
        )


def _render_compare_section(
    *,
    repository: VideoRepository,
    session_factory,
    settings: Settings,
    selected_ws_id: str,
    videos: list,
    video_ids: list[str],
    video_labels: dict[str, str],
) -> None:
    st.markdown("#### Cross-Video Comparison")
    if len(videos) < 2:
        st.info("Cross-video comparison requires at least two videos in the selected workspace.")
        return

    compare_video_ids = st.multiselect(
        "Select at least two videos to compare",
        options=video_ids,
        default=video_ids[: min(2, len(video_ids))],
        format_func=lambda vid: video_labels.get(vid, vid),
        key="compare_video_multiselect",
    )
    compare_topic = st.text_input(
        "Comparison topic or question",
        placeholder="e.g., How do these speakers explain weight updates and intuition?",
        key="compare_topic_input",
    )
    compare_clicked = st.button("Compare Selected Videos", type="primary", key="compare_run_button")

    if compare_clicked:
        if len(compare_video_ids) < 2:
            st.warning("Select at least two distinct videos to compare.")
        elif not compare_topic.strip():
            st.warning("Enter a comparison topic or question.")
        else:
            with st.spinner("Comparing multi-video evidence and validating citations..."):
                try:
                    _, comparison_service, _ = _build_services(
                        repository=repository,
                        session_factory=session_factory,
                        settings=settings,
                    )
                    comp_resp = comparison_service.compare(
                        compare_topic.strip(),
                        workspace_id=selected_ws_id,
                        selected_video_ids=compare_video_ids,
                    )
                    st.session_state["research_comparison_response"] = comp_resp
                    st.session_state["research_latest_source"] = "Compare Videos"
                except Exception as exc:
                    _safe_error_display(exc, settings)

    comp_resp: ComparisonResponse | None = st.session_state.get("research_comparison_response")
    if comp_resp is not None:
        cols = st.columns(3)
        cols[0].metric("Status", comp_resp.answer_status.value.replace("_", " ").title())
        cols[1].metric("Evidence Strength", comp_resp.evidence_strength.value)
        cols[2].metric(
            "Contributing Videos",
            f"{len(comp_resp.contributing_videos)} / {len(comp_resp.contributing_videos) + len(comp_resp.non_contributing_videos)}",
        )

        if comp_resp.answer_status == AnswerStatus.GENERATION_FAILED:
            _render_generation_failure_banner(
                message=comp_resp.error_message or "Cross-video comparison generation failed.",
                error_category=comp_resp.error_category,
                limitations=comp_resp.limitations,
                evidence_count=len(comp_resp.evidence_items),
            )
        else:
            c_left, c_right = st.columns(2, gap="large")
            with c_left:
                _render_comparison_points("Common Points", comp_resp.common_points)
            with c_right:
                _render_comparison_points("Differences", comp_resp.differences)

            st.markdown("**Claims Unique to Individual Videos**")
            if not comp_resp.unique_claims:
                st.caption("No single-video unique claims isolated from retrieved evidence.")
            else:
                for vid_label, claims in comp_resp.unique_claims.items():
                    _render_comparison_points(f"Unique to {vid_label}", claims)

            if comp_resp.unresolved_questions:
                st.markdown("**Unresolved Questions**")
                for uq in comp_resp.unresolved_questions:
                    st.markdown(f"- {uq}")

            if comp_resp.limitations:
                with st.expander("Comparison Limitations", expanded=False):
                    for note in comp_resp.limitations:
                        st.markdown(f"- {note}")


def _render_contradictions_section(
    *,
    repository: VideoRepository,
    session_factory,
    settings: Settings,
    selected_ws_id: str,
    video_ids: list[str],
    video_labels: dict[str, str],
) -> None:
    st.markdown("#### Candidate Contradiction Analysis & Human Adjudication")
    st.markdown(
        f"""
        <div class="vs-card" style="margin-bottom:0.9rem;padding:0.85rem 1.05rem;">
            <div style="display:flex;flex-wrap:wrap;gap:0.5rem;margin-bottom:0.4rem;">
                {status_pill_html("Different Explanations", "blue")}
                {status_pill_html("Potentially Conflicting Claims", "amber")}
                {status_pill_html("Verified Factual Contradictions (Human Review Required)", "rose")}
            </div>
            <div style="font-size:0.85rem;color:#cbd5e1;">
                VIDSCOPE AI flags candidate disagreements cautiously and never claims factual falsification solely from wording differences.
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.session_state.setdefault("research_review_statuses", {})

    contradiction_video_ids = st.multiselect(
        "Select videos to inspect (leave empty to inspect all workspace videos)",
        options=video_ids,
        default=video_ids[: min(2, len(video_ids))] if len(video_ids) >= 2 else video_ids,
        format_func=lambda vid: video_labels.get(vid, vid),
        key="contradiction_video_multiselect",
    )
    contradiction_topic = st.text_input(
        "Topic or claim to check for potential conflicts",
        placeholder="e.g., Role of hidden layers or activation assumptions",
        key="contradiction_topic_input",
    )
    contradiction_clicked = st.button(
        "Analyze Candidate Contradictions",
        type="primary",
        key="contradiction_run_button",
    )

    if contradiction_clicked:
        if not contradiction_topic.strip():
            st.warning("Enter a topic or claim focus to analyze.")
        else:
            with st.spinner("Checking candidate conflicts cautiously across evidence..."):
                try:
                    _, _, detector = _build_services(
                        repository=repository,
                        session_factory=session_factory,
                        settings=settings,
                    )
                    report = detector.detect(
                        contradiction_topic.strip(),
                        workspace_id=selected_ws_id,
                        selected_video_ids=contradiction_video_ids or None,
                    )
                    st.session_state["research_contradiction_report"] = report
                    st.session_state["research_latest_source"] = "Potential Contradictions"
                except Exception as exc:
                    _safe_error_display(exc, settings)

    report: ContradictionReport | None = st.session_state.get("research_contradiction_report")
    if report is not None:
        c1, c2, c3 = st.columns(3)
        c1.metric("Analysis Status", report.status.value.replace("_", " ").title())
        c2.metric("Evidence Strength", report.evidence_strength.value)
        c3.metric("Candidate Pairs", str(len(report.candidates)))

        for note in report.summary_notes:
            st.info(note)

        if report.status == AnswerStatus.GENERATION_FAILED:
            _render_generation_failure_banner(
                message=report.error_message or "Candidate contradiction analysis generation failed.",
                error_category=report.error_category,
                limitations=report.limitations,
                evidence_count=len(report.evidence_items),
            )
        elif not report.candidates:
            st.success("No candidate contradictions flagged for the selected evidence.")
        else:
            review_map: dict[str, ReviewStatus] = st.session_state["research_review_statuses"]
            review_options = [
                ReviewStatus.PENDING_REVIEW,
                ReviewStatus.CONFIRMED,
                ReviewStatus.DISMISSED,
            ]
            for idx, cand in enumerate(report.candidates, start=1):
                current_status = review_map.get(cand.candidate_id, cand.review_status)
                cand.review_status = current_status
                label_tag = cand.label.value
                tone = (
                    "rose"
                    if current_status == ReviewStatus.CONFIRMED and cand.label == ContradictionLabel.POTENTIAL_CONTRADICTION
                    else (
                        "amber"
                        if cand.label in {ContradictionLabel.POTENTIAL_CONTRADICTION, ContradictionLabel.INSUFFICIENT_CONTEXT}
                        else "blue"
                    )
                )
                header = f"Candidate #{idx}: {label_tag} ({current_status.value.replace('_', ' ').title()})"
                with st.expander(header, expanded=True):
                    st.markdown(
                        f"{status_pill_html(label_tag, tone)} "
                        f"{status_pill_html('Human Review: ' + current_status.value.replace('_', ' ').title(), 'slate')}",
                        unsafe_allow_html=True,
                    )
                    col_a, col_b = st.columns(2, gap="medium")
                    with col_a:
                        st.markdown(f"**Claim A — {_format_citation_markdown(cand.citation_a)}**")
                        st.markdown(
                            f'<div class="vs-trail-node"><div style="color:#f8fafc;">{esc(cand.claim_a)}</div>'
                            f'<div style="font-size:0.82rem;color:#94a3b8;margin-top:0.35rem;">"{esc(cand.excerpt_a)}"</div></div>',
                            unsafe_allow_html=True,
                        )
                    with col_b:
                        st.markdown(f"**Claim B — {_format_citation_markdown(cand.citation_b)}**")
                        st.markdown(
                            f'<div class="vs-trail-node is-violet"><div style="color:#f8fafc;">{esc(cand.claim_b)}</div>'
                            f'<div style="font-size:0.82rem;color:#94a3b8;margin-top:0.35rem;">"{esc(cand.excerpt_b)}"</div></div>',
                            unsafe_allow_html=True,
                        )

                    st.markdown(
                        f"**Analysis ({label_tag} | Category: {cand.classification}):** {cand.conflict_explanation}"
                    )
                    for lim in cand.evidence_limitations:
                        st.caption(f"- {lim}")
                    selected_review = st.selectbox(
                        "Review Status",
                        options=review_options,
                        index=review_options.index(current_status),
                        format_func=lambda status: status.value.replace("_", " ").title(),
                        key=f"contradiction_review_{cand.candidate_id}",
                    )
                    review_map[cand.candidate_id] = selected_review
                    cand.review_status = selected_review

        if report.limitations and report.status != AnswerStatus.GENERATION_FAILED:
            with st.expander("Contradiction Analysis Limitations", expanded=False):
                for note in report.limitations:
                    st.markdown(f"- {note}")


def render_evidence_explorer_page(
    *,
    repository: VideoRepository,
    session_factory,
    settings: Settings,
    active_workspace_id: str | None = None,
    on_navigate: Callable[[str], None] | None = None,
) -> None:
    """Render Experience B's primary Evidence Explorer investigation canvas + Evidence Trail."""
    st.markdown("## Evidence Explorer")
    st.caption(
        "Ask cross-video questions, choose retrieval strategy, verify source coverage, and inspect the Evidence Trail."
    )
    selected_ws_id, videos, video_labels, video_ids = _resolve_workspace_and_videos(
        repository=repository,
        settings=settings,
        active_workspace_id=active_workspace_id,
        select_key="research_workspace_select",
        select_label="Active Investigation Workspace",
    )
    if not videos or not selected_ws_id:
        return

    _render_explorer_section(
        repository=repository,
        session_factory=session_factory,
        settings=settings,
        selected_ws_id=selected_ws_id,
        video_ids=video_ids,
        video_labels=video_labels,
        on_navigate=on_navigate,
        include_trail_tab=True,
    )


def render_contradiction_lab_page(
    *,
    repository: VideoRepository,
    session_factory,
    settings: Settings,
    active_workspace_id: str | None = None,
) -> None:
    """Render Experience B's Claim & Contradiction Lab (Comparison + Conflict Adjudication)."""
    st.markdown("## Claim & Contradiction Lab")
    st.caption(
        "Compare multi-video perspectives side by side and separate explanation differences from candidate conflicts."
    )
    selected_ws_id, videos, video_labels, video_ids = _resolve_workspace_and_videos(
        repository=repository,
        settings=settings,
        active_workspace_id=active_workspace_id,
        select_key="lab_workspace_select",
        select_label="Comparison Workspace",
    )
    if not videos or not selected_ws_id:
        return

    tab_compare, tab_conflicts = st.tabs(
        ["Cross-Video Comparison", "Candidate Contradictions"]
    )
    with tab_compare:
        _render_compare_section(
            repository=repository,
            session_factory=session_factory,
            settings=settings,
            selected_ws_id=selected_ws_id,
            videos=videos,
            video_ids=video_ids,
            video_labels=video_labels,
        )
    with tab_conflicts:
        _render_contradictions_section(
            repository=repository,
            session_factory=session_factory,
            settings=settings,
            selected_ws_id=selected_ws_id,
            video_ids=video_ids,
            video_labels=video_labels,
        )


def render_research_tab(
    *,
    repository: VideoRepository,
    session_factory,
    settings: Settings,
    active_workspace_id: str | None = None,
) -> None:
    """Unified multi-tab research view preserving Ask, Compare, Contradictions, and Evidence Inspector."""
    st.subheader("Research Intelligence")
    st.caption(
        "Evidence-grounded multi-video Q&A, cross-video comparisons, cautious contradiction review, "
        "and full transcript provenance."
    )
    selected_ws_id, videos, video_labels, video_ids = _resolve_workspace_and_videos(
        repository=repository,
        settings=settings,
        active_workspace_id=active_workspace_id,
        select_key="research_workspace_select",
        select_label="Active Research Workspace",
    )
    if not videos or not selected_ws_id:
        return

    st.session_state.setdefault("research_latest_source", None)
    sub_ask, sub_compare, sub_contradictions = st.tabs(
        [
            "A. Ask Across Videos",
            "B. Compare Videos",
            "C. Potential Contradictions",
        ]
    )
    with sub_ask:
        _render_explorer_section(
            repository=repository,
            session_factory=session_factory,
            settings=settings,
            selected_ws_id=selected_ws_id,
            video_ids=video_ids,
            video_labels=video_labels,
            include_trail_tab=False,
        )
    with sub_compare:
        _render_compare_section(
            repository=repository,
            session_factory=session_factory,
            settings=settings,
            selected_ws_id=selected_ws_id,
            videos=videos,
            video_ids=video_ids,
            video_labels=video_labels,
        )
    with sub_contradictions:
        _render_contradictions_section(
            repository=repository,
            session_factory=session_factory,
            settings=settings,
            selected_ws_id=selected_ws_id,
            video_ids=video_ids,
            video_labels=video_labels,
        )

    st.divider()
    latest_source = st.session_state.get("research_latest_source")
    inspected_items: list[EvidenceItem] = []
    source_label = "Research"
    if latest_source == "Compare Videos" and st.session_state.get("research_comparison_response"):
        inspected_items = st.session_state["research_comparison_response"].evidence_items
        source_label = "Compare Videos"
    elif latest_source == "Potential Contradictions" and st.session_state.get("research_contradiction_report"):
        inspected_items = st.session_state["research_contradiction_report"].evidence_items
        source_label = "Potential Contradictions"
    elif st.session_state.get("research_answer_response"):
        inspected_items = st.session_state["research_answer_response"].evidence_items
        source_label = "Ask Across Videos"

    _render_evidence_inspector(inspected_items, source_label=source_label)
