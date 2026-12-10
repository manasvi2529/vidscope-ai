"""Day 4 evidence-backed research report generation and Markdown/HTML export."""

from vidscope.reports.exporter import export_report_html, export_report_markdown
from vidscope.reports.models import (
    BibliographyEntry,
    ReportClaim,
    ReportConceptItem,
    ReportDisagreement,
    ReportProvenance,
    ReportType,
    ResearchReport,
    SourceVideoFinding,
)
from vidscope.reports.report_generator import ResearchReportService

__all__ = [
    "BibliographyEntry",
    "ReportClaim",
    "ReportConceptItem",
    "ReportDisagreement",
    "ReportProvenance",
    "ReportType",
    "ResearchReport",
    "ResearchReportService",
    "SourceVideoFinding",
    "export_report_html",
    "export_report_markdown",
]
