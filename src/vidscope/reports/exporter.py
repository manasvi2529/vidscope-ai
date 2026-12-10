"""Markdown and XSS-safe standalone HTML exporters for validated VIDSCOPE AI research reports."""

from __future__ import annotations

import html
from collections.abc import Sequence

from vidscope.answering.models import AnswerStatus, Citation
from vidscope.core.exceptions import CitationValidationError
from vidscope.reports.models import ReportClaim, ResearchReport

_PROVENANCE_LABELS = {
    "direct": "Direct Transcript Claim",
    "paraphrased": "Paraphrased",
    "model_inferred": "Model-Inferred Interpretation",
}


def _assert_exportable_report(report: ResearchReport) -> None:
    """Block export of failed generation placeholders or uncited factual sections."""
    if report.answer_status == AnswerStatus.GENERATION_FAILED:
        raise CitationValidationError(
            "Cannot export a failed research report before citation validation succeeds."
        )
    if report.answer_status != AnswerStatus.INSUFFICIENT_EVIDENCE:
        for claim in (
            list(report.main_findings)
            + [f for sf in report.source_findings for f in sf.findings]
            + list(report.similarities)
            + list(report.differences)
        ):
            if not claim.citations:
                raise CitationValidationError(
                    "Cannot export report containing factual claims without verified citations."
                )


def _format_citations_md(citations: Sequence[Citation]) -> str:
    parts: list[str] = []
    for c in citations:
        if c.timestamp_url:
            parts.append(f"[{c.display_label}]({c.timestamp_url})")
        else:
            parts.append(c.display_label)
    return " | ".join(parts)


def _format_citations_html(citations: Sequence[Citation]) -> str:
    parts: list[str] = []
    for c in citations:
        label = html.escape(c.display_label)
        if c.timestamp_url:
            url = html.escape(c.timestamp_url, quote=True)
            parts.append(f'<a href="{url}" target="_blank" rel="noopener noreferrer">{label}</a>')
        else:
            parts.append(f"<span>{label}</span>")
    return " &middot; ".join(parts)


def _render_claims_md(heading: str, claims: Sequence[ReportClaim]) -> list[str]:
    lines = [f"## {heading}"]
    if not claims:
        lines.append("_None identified in the supplied evidence._")
        lines.append("")
        return lines
    for claim in claims:
        badge = _PROVENANCE_LABELS.get(claim.provenance.value, claim.provenance.value)
        cits = _format_citations_md(claim.citations)
        lines.append(f"- **[{badge}]** {claim.statement} — {cits}")
    lines.append("")
    return lines


def export_report_markdown(report: ResearchReport) -> str:
    """Export a validated ResearchReport to self-contained Markdown preserving links & limitations."""
    _assert_exportable_report(report)
    lines: list[str] = [
        f"# {report.title}",
        "",
        f"- **Report Type:** `{report.report_type.value}`",
        f"- **Research Question:** {report.research_question}",
        f"- **Generated At (UTC):** {report.generated_at_iso}",
        f"- **Selected Videos:** {', '.join(report.selected_video_titles) or 'None'}",
        f"- **Evidence Sufficiency:** `{report.sufficiency_state.value}` ({report.evidence_strength.value})",
        "",
        "## Executive Summary",
        report.executive_summary,
        "",
    ]

    lines.extend(_render_claims_md("Main Findings", report.main_findings))

    lines.append("## Important Concepts")
    if not report.important_concepts:
        lines.append("_None isolated._")
    else:
        for ic in report.important_concepts:
            badge = _PROVENANCE_LABELS.get(ic.provenance.value, ic.provenance.value)
            cits = _format_citations_md(ic.citations)
            lines.append(f"- **{ic.name}** (`{ic.node_type}`, **[{badge}]**): {ic.description} — {cits}")
    lines.append("")

    lines.append("## Source-by-Source Findings")
    if not report.source_findings:
        lines.append("_No source-level sections produced._")
    else:
        for sf in report.source_findings:
            lines.append(f"### {sf.video_title}")
            if sf.summary:
                lines.append(sf.summary)
            for claim in sf.findings:
                badge = _PROVENANCE_LABELS.get(claim.provenance.value, claim.provenance.value)
                cits = _format_citations_md(claim.citations)
                lines.append(f"- **[{badge}]** {claim.statement} — {cits}")
            lines.append("")

    lines.extend(_render_claims_md("Similarities", report.similarities))
    lines.extend(_render_claims_md("Differences", report.differences))

    lines.append("## Candidate Disagreements")
    if not report.candidate_disagreements:
        lines.append("_No material disagreements flagged in retrieved evidence._")
    else:
        for dis in report.candidate_disagreements:
            cits = _format_citations_md(dis.citations)
            lines.append(f"- **{dis.topic}** (`{dis.label}`)")
            lines.append(f"  - Claim A: {dis.claim_a}")
            lines.append(f"  - Claim B: {dis.claim_b}")
            lines.append(f"  - Explanation: {dis.explanation}")
            if cits:
                lines.append(f"  - Evidence: {cits}")
    lines.append("")

    lines.append("## Evidence Limitations")
    if not report.evidence_limitations:
        lines.append("_None noted._")
    else:
        for lim in report.evidence_limitations:
            lines.append(f"- {lim}")
    lines.append("")

    lines.append("## Unanswered Questions")
    if not report.unanswered_questions:
        lines.append("_None noted._")
    else:
        for uq in report.unanswered_questions:
            lines.append(f"- {uq}")
    lines.append("")

    lines.append("## Source Bibliography")
    if not report.bibliography:
        lines.append("_No bibliography citations attached._")
    else:
        for bib in report.bibliography:
            link = (
                f"[{bib.video_title} — {bib.timestamp_label}]({bib.timestamp_url})"
                if bib.timestamp_url
                else f"{bib.video_title} — {bib.timestamp_label}"
            )
            lines.append(
                f"- **{bib.citation_id}** (Segment `{bib.segment_id}`): {link} — \"{bib.excerpt}\""
            )
    lines.append("")
    return "\n".join(lines)


def _render_claims_html(heading: str, claims: Sequence[ReportClaim]) -> str:
    h = html.escape(heading)
    if not claims:
        return f"<section><h2>{h}</h2><p class='muted'>None identified in the supplied evidence.</p></section>"
    items_html: list[str] = []
    for claim in claims:
        badge = html.escape(_PROVENANCE_LABELS.get(claim.provenance.value, claim.provenance.value))
        cls_name = f"badge badge-{html.escape(claim.provenance.value)}"
        stmt = html.escape(claim.statement)
        cits = _format_citations_html(claim.citations)
        items_html.append(
            f"<li><span class='{cls_name}'>{badge}</span> {stmt} <span class='cits'>{cits}</span></li>"
        )
    return f"<section><h2>{h}</h2><ul>{''.join(items_html)}</ul></section>"


def export_report_html(report: ResearchReport) -> str:
    """Export a validated ResearchReport to a responsive, XSS-escaped standalone HTML document."""
    _assert_exportable_report(report)
    title = html.escape(report.title)
    question = html.escape(report.research_question)
    gen_date = html.escape(report.generated_at_iso)
    videos = html.escape(", ".join(report.selected_video_titles) or "None")
    summary = html.escape(report.executive_summary)
    suff = html.escape(f"{report.sufficiency_state.value} ({report.evidence_strength.value})")
    rtype = html.escape(report.report_type.value)

    concepts_html = (
        "<p class='muted'>None isolated.</p>"
        if not report.important_concepts
        else "<ul>"
        + "".join(
            f"<li><strong>{html.escape(ic.name)}</strong> "
            f"(<code>{html.escape(ic.node_type)}</code>, "
            f"<span class='badge badge-{html.escape(ic.provenance.value)}'>"
            f"{html.escape(_PROVENANCE_LABELS.get(ic.provenance.value, ic.provenance.value))}</span>): "
            f"{html.escape(ic.description)} <span class='cits'>{_format_citations_html(ic.citations)}</span></li>"
            for ic in report.important_concepts
        )
        + "</ul>"
    )

    sources_blocks: list[str] = []
    if not report.source_findings:
        sources_blocks.append("<p class='muted'>No source-level sections produced.</p>")
    else:
        for sf in report.source_findings:
            claims_li = "".join(
                f"<li><span class='badge badge-{html.escape(c.provenance.value)}'>"
                f"{html.escape(_PROVENANCE_LABELS.get(c.provenance.value, c.provenance.value))}</span> "
                f"{html.escape(c.statement)} <span class='cits'>{_format_citations_html(c.citations)}</span></li>"
                for c in sf.findings
            )
            sources_blocks.append(
                f"<div class='card'><h3>{html.escape(sf.video_title)}</h3>"
                f"<p>{html.escape(sf.summary)}</p><ul>{claims_li}</ul></div>"
            )

    disagree_html = (
        "<p class='muted'>No material disagreements flagged in retrieved evidence.</p>"
        if not report.candidate_disagreements
        else "".join(
            f"<div class='card'><strong>{html.escape(d.topic)}</strong> "
            f"<code>{html.escape(d.label)}</code>"
            f"<p><b>Claim A:</b> {html.escape(d.claim_a)}<br/>"
            f"<b>Claim B:</b> {html.escape(d.claim_b)}<br/>"
            f"<b>Analysis:</b> {html.escape(d.explanation)}</p>"
            f"<div class='cits'>{_format_citations_html(d.citations)}</div></div>"
            for d in report.candidate_disagreements
        )
    )

    lim_html = (
        "<p class='muted'>None noted.</p>"
        if not report.evidence_limitations
        else "<ul>" + "".join(f"<li>{html.escape(x)}</li>" for x in report.evidence_limitations) + "</ul>"
    )
    unans_html = (
        "<p class='muted'>None noted.</p>"
        if not report.unanswered_questions
        else "<ul>" + "".join(f"<li>{html.escape(x)}</li>" for x in report.unanswered_questions) + "</ul>"
    )

    bib_rows = (
        "<p class='muted'>No bibliography citations attached.</p>"
        if not report.bibliography
        else "<ul>"
        + "".join(
            "<li><strong>"
            + html.escape(b.citation_id)
            + f"</strong> (Segment <code>{b.segment_id}</code>): "
            + (
                f"<a href='{html.escape(b.timestamp_url, quote=True)}' target='_blank' rel='noopener noreferrer'>"
                f"{html.escape(b.video_title)} &mdash; {html.escape(b.timestamp_label)}</a>"
                if b.timestamp_url
                else f"{html.escape(b.video_title)} &mdash; {html.escape(b.timestamp_label)}"
            )
            + f" &mdash; &ldquo;{html.escape(b.excerpt)}&rdquo;</li>"
            for b in report.bibliography
        )
        + "</ul>"
    )

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>{title}</title>
<style>
  body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; line-height: 1.6; max-width: 960px; margin: 2rem auto; padding: 0 1.25rem; color: #1e293b; background: #f8fafc; }}
  header {{ background: #0f172a; color: #f8fafc; padding: 1.5rem; border-radius: 10px; margin-bottom: 1.5rem; }}
  header h1 {{ margin: 0 0 0.5rem 0; font-size: 1.6rem; }}
  .meta {{ font-size: 0.9rem; color: #cbd5e1; }}
  section {{ background: #ffffff; padding: 1.25rem 1.5rem; border-radius: 8px; margin-bottom: 1rem; border: 1px solid #e2e8f0; }}
  h2 {{ margin-top: 0; font-size: 1.2rem; color: #0f172a; border-bottom: 1px solid #e2e8f0; padding-bottom: 0.4rem; }}
  .card {{ background: #f8fafc; border: 1px solid #e2e8f0; border-radius: 6px; padding: 0.9rem 1rem; margin-bottom: 0.75rem; }}
  .badge {{ display: inline-block; font-size: 0.75rem; font-weight: 600; padding: 0.1rem 0.45rem; border-radius: 4px; margin-right: 0.35rem; }}
  .badge-direct {{ background: #dcfce7; color: #166534; }}
  .badge-paraphrased {{ background: #dbeafe; color: #1e40af; }}
  .badge-model_inferred {{ background: #fef3c7; color: #92400e; }}
  .cits {{ font-size: 0.88rem; color: #475569; }}
  .muted {{ color: #64748b; font-style: italic; }}
  a {{ color: #2563eb; text-decoration: none; }}
  a:hover {{ text-decoration: underline; }}
</style>
</head>
<body>
<header>
  <h1>{title}</h1>
  <div class="meta">
    <div><strong>Research Question:</strong> {question}</div>
    <div><strong>Report Type:</strong> {rtype} | <strong>Generated (UTC):</strong> {gen_date}</div>
    <div><strong>Selected Videos:</strong> {videos}</div>
    <div><strong>Evidence Sufficiency:</strong> {suff}</div>
  </div>
</header>
<section><h2>Executive Summary</h2><p>{summary}</p></section>
{_render_claims_html("Main Findings", report.main_findings)}
<section><h2>Important Concepts</h2>{concepts_html}</section>
<section><h2>Source-by-Source Findings</h2>{"".join(sources_blocks)}</section>
{_render_claims_html("Similarities", report.similarities)}
{_render_claims_html("Differences", report.differences)}
<section><h2>Candidate Disagreements</h2>{disagree_html}</section>
<section><h2>Evidence Limitations</h2>{lim_html}</section>
<section><h2>Unanswered Questions</h2>{unans_html}</section>
<section><h2>Source Bibliography</h2>{bib_rows}</section>
</body>
</html>
"""
