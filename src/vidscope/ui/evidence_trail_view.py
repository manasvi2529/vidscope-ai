"""Signature Evidence Trail renderer showing Video -> Segment -> Claim -> Evidence -> Finding lineage."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import streamlit as st

from vidscope.answering.models import (
    AnswerResponse,
    AnswerStatus,
    ComparisonResponse,
    ContradictionLabel,
    ContradictionReport,
    EvidenceItem,
    SufficiencyState,
)
from vidscope.ingestion.validator import format_timestamp
from vidscope.ui.theme import esc, status_pill_html


def _sufficiency_tone(state: SufficiencyState) -> str:
    if state == SufficiencyState.SUFFICIENT:
        return "green"
    if state == SufficiencyState.PARTIAL:
        return "blue"
    if state == SufficiencyState.CONFLICTING:
        return "rose"
    return "amber"


def _human_review_requirements(
    *,
    answer_resp: AnswerResponse,
    contradiction_report: ContradictionReport | None,
) -> list[str]:
    reqs: list[str] = []
    if answer_resp.answer_status == AnswerStatus.INSUFFICIENT_EVIDENCE:
        reqs.append(
            "Required: Retrieval did not meet sufficiency thresholds. Verify additional videos or refine the investigation query before drawing conclusions."
        )
    elif answer_resp.answer_status == AnswerStatus.PARTIALLY_ANSWERED:
        reqs.append(
            "Recommended: Partial coverage only. Inspect non-contributing sources and unresolved aspects before relying on the answer."
        )
    elif answer_resp.answer_status == AnswerStatus.GENERATION_FAILED:
        reqs.append(
            "Required: Answer synthesis did not run due to a generation error. Inspect preserved raw transcript evidence manually below."
        )
    else:
        reqs.append(
            "Verification check: Open cited YouTube timestamps [MM:SS] to confirm speaker tone, visual slides, and surrounding context."
        )

    if answer_resp.non_contributing_videos:
        reqs.append(
            f"Source coverage check: {len(answer_resp.non_contributing_videos)} selected video(s) contributed no qualifying evidence."
        )

    if contradiction_report and contradiction_report.candidates:
        reqs.append(
            f"Conflict review required: {len(contradiction_report.candidates)} candidate cross-video pair(s) require human adjudication in Claim & Contradiction Lab."
        )
    return reqs


def _build_dynamic_lineage_svg(
    *,
    contributing_count: int,
    segment_count: int,
    finding_count: int,
    citation_count: int,
    conflict_count: int,
    sufficiency_label: str,
) -> str:
    conflict_stroke = "#f59e0b" if conflict_count > 0 else "#475569"
    conflict_text = f"{conflict_count} flagged" if conflict_count > 0 else "0 flagged"
    return f"""
<svg viewBox="0 0 820 112" width="100%" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="Investigation Evidence Lineage">
  <rect x="2" y="4" width="816" height="104" rx="12" fill="#0d1424" stroke="rgba(148,163,184,0.22)"/>

  <rect x="18" y="22" width="136" height="68" rx="9" fill="#121c32" stroke="#3b82f6" stroke-opacity="0.6"/>
  <text x="86" y="44" fill="#93c5fd" font-size="9.5" text-anchor="middle" font-family="JetBrains Mono, monospace">VIDEOS</text>
  <text x="86" y="65" fill="#f8fafc" font-size="14" font-weight="700" text-anchor="middle" font-family="Space Grotesk, sans-serif">{contributing_count} source(s)</text>

  <path d="M 156 56 L 180 56" stroke="#38bdf8" stroke-width="2"/>

  <rect x="182" y="22" width="136" height="68" rx="9" fill="#121c32" stroke="#38bdf8" stroke-opacity="0.6"/>
  <text x="250" y="44" fill="#38bdf8" font-size="9.5" text-anchor="middle" font-family="JetBrains Mono, monospace">SEGMENTS</text>
  <text x="250" y="65" fill="#f8fafc" font-size="14" font-weight="700" text-anchor="middle" font-family="Space Grotesk, sans-serif">{segment_count} retrieved</text>

  <path d="M 320 56 L 344 56" stroke="#8b5cf6" stroke-width="2"/>

  <rect x="346" y="22" width="136" height="68" rx="9" fill="#171934" stroke="#8b5cf6" stroke-opacity="0.6"/>
  <text x="414" y="44" fill="#c4b5fd" font-size="9.5" text-anchor="middle" font-family="JetBrains Mono, monospace">CLAIMS &amp; LINKS</text>
  <text x="414" y="65" fill="#f8fafc" font-size="14" font-weight="700" text-anchor="middle" font-family="Space Grotesk, sans-serif">{citation_count} verified ID(s)</text>

  <path d="M 484 56 L 508 56" stroke="{conflict_stroke}" stroke-width="2"/>

  <rect x="510" y="22" width="136" height="68" rx="9" fill="#121c32" stroke="{conflict_stroke}" stroke-opacity="0.75"/>
  <text x="578" y="44" fill="#fcd34d" font-size="9.5" text-anchor="middle" font-family="JetBrains Mono, monospace">CONFLICTS</text>
  <text x="578" y="65" fill="#f8fafc" font-size="14" font-weight="700" text-anchor="middle" font-family="Space Grotesk, sans-serif">{conflict_text}</text>

  <path d="M 648 56 L 672 56" stroke="#10b981" stroke-width="2"/>

  <rect x="674" y="22" width="128" height="68" rx="9" fill="#0d2224" stroke="#10b981" stroke-opacity="0.75"/>
  <text x="738" y="44" fill="#6ee7b7" font-size="9.5" text-anchor="middle" font-family="JetBrains Mono, monospace">FINDINGS</text>
  <text x="738" y="65" fill="#f8fafc" font-size="13" font-weight="700" text-anchor="middle" font-family="Space Grotesk, sans-serif">{finding_count} · {esc(sufficiency_label)}</text>
</svg>
"""


def render_evidence_trail_panel(
    *,
    answer_resp: AnswerResponse | None,
    comparison_resp: ComparisonResponse | None = None,
    contradiction_report: ContradictionReport | None = None,
    key_prefix: str = "trail",
) -> None:
    """Render the interactive Video -> Segment -> Claim -> Evidence -> Finding Evidence Trail."""
    if answer_resp is None:
        st.info(
            "No active investigation yet. Ask a question in **Evidence Explorer** to inspect its end-to-end Evidence Trail."
        )
        return

    conflicts = [
        c
        for c in (contradiction_report.candidates if contradiction_report else [])
        if c.label in {ContradictionLabel.POTENTIAL_CONTRADICTION, ContradictionLabel.DIFFERENT_PERSPECTIVES, ContradictionLabel.DIFFERENT_CONTEXT}
    ]
    finding_count = max(1, len(answer_resp.key_points)) if answer_resp.answer_status in {AnswerStatus.ANSWERED, AnswerStatus.PARTIALLY_ANSWERED} else 0

    st.markdown(
        _build_dynamic_lineage_svg(
            contributing_count=len(answer_resp.contributing_videos),
            segment_count=len(answer_resp.evidence_items),
            finding_count=finding_count,
            citation_count=len(answer_resp.citations),
            conflict_count=len(conflicts),
            sufficiency_label=answer_resp.evidence_sufficiency.value.upper(),
        ),
        unsafe_allow_html=True,
    )

    st.markdown("<div style='height:0.65rem;'></div>", unsafe_allow_html=True)

    suff_tone = _sufficiency_tone(answer_resp.evidence_sufficiency)
    st.markdown(
        f"""
        <div class="vs-card-elevated" style="margin-bottom:0.9rem;">
            <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:0.5rem;margin-bottom:0.5rem;">
                <span class="vs-mono" style="font-size:0.74rem;color:#93c5fd;">ORIGINAL QUESTION &amp; SUFFICIENCY VERDICT</span>
                <div>
                    {status_pill_html(f"SUFFICIENCY: {answer_resp.evidence_sufficiency.value.upper()}", suff_tone)}
                    {status_pill_html(answer_resp.evidence_strength.value, "slate")}
                </div>
            </div>
            <div style="font-size:1.05rem;font-weight:600;color:#f8fafc;">{esc(answer_resp.question)}</div>
            <div style="font-size:0.86rem;color:#94a3b8;margin-top:0.35rem;">{esc(answer_resp.sufficiency.rationale or answer_resp.confidence)}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    col_findings, col_sources = st.columns([1.05, 0.95], gap="large")
    ev_by_id: dict[str, EvidenceItem] = {ev.evidence_id: ev for ev in answer_resp.evidence_items}

    with col_findings:
        st.markdown("#### Main Findings & Segment Traceability")
        if answer_resp.key_points:
            for idx, kp in enumerate(answer_resp.key_points, start=1):
                links = []
                for cit in kp.citations:
                    if cit.timestamp_url:
                        links.append(
                            f'<a href="{esc(cit.timestamp_url)}" target="_blank" rel="noopener noreferrer" style="color:#38bdf8;text-decoration:none;font-family:var(--vs-font-mono);font-size:0.78rem;">{esc(cit.citation_id)} · {esc(cit.display_label)}</a>'
                        )
                    else:
                        links.append(
                            f'<span class="vs-mono" style="color:#93c5fd;font-size:0.78rem;">{esc(cit.citation_id)} · {esc(cit.display_label)}</span>'
                        )
                st.markdown(
                    f"""
                    <div class="vs-trail-node">
                        <div class="vs-mono" style="font-size:0.72rem;color:#93c5fd;margin-bottom:0.2rem;">FINDING #{idx}</div>
                        <div style="color:#f8fafc;font-size:0.93rem;margin-bottom:0.45rem;">{esc(kp.statement)}</div>
                        <div style="display:flex;flex-wrap:wrap;gap:0.65rem;">{" ".join(links) or '<span style="color:#94a3b8;font-size:0.8rem;">No direct citation tags attached</span>'}</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
                with st.expander(f"Trace Finding #{idx} back to source transcript", expanded=False):
                    if not kp.citations:
                        st.caption("No verified citations attached to this finding.")
                    for cit in kp.citations:
                        ev = ev_by_id.get(cit.citation_id)
                        st.markdown(
                            f"- **{cit.citation_id}** · `{cit.video_title}` · Segment `{cit.segment_id}` · "
                            + (f"[{cit.display_label}]({cit.timestamp_url})" if cit.timestamp_url else cit.display_label)
                        )
                        st.write(ev.cleaned_text if ev else cit.cited_text)
        else:
            st.markdown(
                f"""
                <div class="vs-trail-node is-amber">
                    <div class="vs-mono" style="font-size:0.72rem;color:#fcd34d;">NO SYNTHESIZED FINDINGS</div>
                    <div style="color:#cbd5e1;font-size:0.9rem;margin-top:0.25rem;">{esc(answer_resp.answer_text)}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        st.markdown("#### Unresolved Questions & Coverage Gaps")
        gaps: list[str] = []
        if answer_resp.non_contributing_videos:
            gaps.append(
                "Selected videos with no qualifying evidence: " + ", ".join(answer_resp.non_contributing_videos)
            )
        gaps.extend(answer_resp.sufficiency.missing_aspects or [])
        if comparison_resp and comparison_resp.unresolved_questions:
            gaps.extend(comparison_resp.unresolved_questions)
        for lim in answer_resp.limitations:
            if lim not in gaps:
                gaps.append(lim)
        if not gaps:
            st.caption("No coverage gaps or unresolved questions reported for this run.")
        else:
            for g in gaps:
                st.markdown(f"- {g}")

        st.markdown("#### Human-Review Requirements")
        for req in _human_review_requirements(
            answer_resp=answer_resp,
            contradiction_report=contradiction_report,
        ):
            st.markdown(f"- {req}")

    with col_sources:
        st.markdown(f"#### Supporting Source Segments ({len(answer_resp.evidence_items)})")
        if not answer_resp.evidence_items:
            st.caption("No qualifying transcript segments retrieved.")
        else:
            for ev in answer_resp.evidence_items:
                ts_range = f"{format_timestamp(ev.start_sec)} - {format_timestamp(ev.end_sec)}"
                jump_html = (
                    f'<a href="{esc(ev.timestamp_url)}" target="_blank" rel="noopener noreferrer" style="color:#38bdf8;text-decoration:none;font-family:var(--vs-font-mono);font-size:0.78rem;">Open Video @ {esc(ev.timestamp_label)}</a>'
                    if ev.timestamp_url
                    else '<span style="color:#94a3b8;font-size:0.76rem;">No YouTube link</span>'
                )
                st.markdown(
                    f"""
                    <div class="vs-trail-node is-emerald">
                        <div style="display:flex;justify-content:space-between;align-items:center;gap:0.5rem;flex-wrap:wrap;">
                            <span class="vs-mono" style="font-size:0.74rem;color:#6ee7b7;">{esc(ev.evidence_id)} · seg #{ev.segment_id} · score {ev.score:.4f}</span>
                            <span class="vs-mono" style="font-size:0.74rem;color:#94a3b8;">[{esc(ts_range)}]</span>
                        </div>
                        <div style="font-weight:600;color:#f8fafc;margin:0.2rem 0;">{esc(ev.video_title)}</div>
                        <div style="font-size:0.87rem;color:#cbd5e1;margin-bottom:0.35rem;">"{esc(ev.cleaned_text)}"</div>
                        <div>{jump_html}</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

        st.markdown(f"#### Conflicting / Differing Source Segments ({len(conflicts)})")
        if not conflicts:
            st.caption(
                "None flagged in this workspace investigation. Run Claim & Contradiction Lab to test specific cross-video assertions."
            )
        else:
            for cand in conflicts:
                st.markdown(
                    f"""
                    <div class="vs-trail-node is-amber">
                        <div style="display:flex;justify-content:space-between;align-items:center;">
                            <span class="vs-mono" style="font-size:0.73rem;color:#fcd34d;">{esc(cand.label.value)}</span>
                            <span class="vs-mono" style="font-size:0.72rem;color:#94a3b8;">{esc(cand.review_status.value)}</span>
                        </div>
                        <div style="font-size:0.86rem;color:#f8fafc;margin-top:0.25rem;"><strong>{esc(cand.source_video_a)}:</strong> {esc(cand.claim_a)}</div>
                        <div style="font-size:0.86rem;color:#cbd5e1;margin-top:0.2rem;"><strong>{esc(cand.source_video_b)}:</strong> {esc(cand.claim_b)}</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )


def render_evidence_trail_page(*, on_navigate: Callable[[str], None] | None = None) -> None:
    """Render the dedicated Evidence Trail workspace page."""
    st.markdown("## Evidence Trail")
    st.caption(
        "Audit the complete provenance chain behind every investigation: Video → Transcript Segment → Claim → Evidence → Finding."
    )
    answer_resp: AnswerResponse | None = st.session_state.get("research_answer_response")
    comparison_resp: ComparisonResponse | None = st.session_state.get("research_comparison_response")
    contradiction_report: ContradictionReport | None = st.session_state.get("research_contradiction_report")

    if answer_resp is None and on_navigate is not None:
        st.info("Run a question in Evidence Explorer first to populate the interactive Evidence Trail.")
        if st.button("Go to Evidence Explorer", type="primary", key="trail_go_explorer_btn"):
            on_navigate("explorer")
        return

    render_evidence_trail_panel(
        answer_resp=answer_resp,
        comparison_resp=comparison_resp,
        contradiction_report=contradiction_report,
        key_prefix="trail_page",
    )
