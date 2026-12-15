"""Citation validation binding LLM evidence references strictly to database records."""

from __future__ import annotations

import math
import re
from collections.abc import Collection, Sequence
from dataclasses import dataclass

from vidscope.answering.models import Citation, EvidenceItem
from vidscope.core.exceptions import CitationValidationError
from vidscope.ingestion.validator import build_timestamp_url, format_timestamp

_EVIDENCE_ID_RE = re.compile(r"^\[?(E\d+)\]?$", re.IGNORECASE)
_INLINE_EVIDENCE_RE = re.compile(r"\b(E\d+)\b", re.IGNORECASE)
_TIMESTAMP_TOLERANCE_SEC = 1e-3


def normalize_evidence_id(raw_id: str) -> str:
    """Normalize an evidence identifier such as 'e1' or '[E1]' to 'E1'."""
    cleaned = raw_id.strip()
    match = _EVIDENCE_ID_RE.match(cleaned)
    if match:
        return match.group(1).upper()
    return cleaned.upper()


def extract_inline_evidence_ids(text: str) -> list[str]:
    """Extract ordered unique E<n> evidence ID tokens mentioned in generated text."""
    seen: set[str] = set()
    ordered: list[str] = []
    for match in _INLINE_EVIDENCE_RE.finditer(text or ""):
        token = match.group(1).upper()
        if token not in seen:
            seen.add(token)
            ordered.append(token)
    return ordered


def format_citation_label(video_title: str, start_sec: float | None) -> str:
    """Format standardized UI citation label: [Video title — MM:SS]."""
    title = (video_title or "Untitled Video").strip() or "Untitled Video"
    return f"[{title} \u2014 {format_timestamp(start_sec)}]"


@dataclass(frozen=True, slots=True)
class CitationReference:
    """Optional expected metadata bounds for strict single-citation verification."""

    evidence_id: str
    expected_video_id: str | None = None
    expected_segment_id: int | None = None
    expected_start_sec: float | None = None
    expected_end_sec: float | None = None


class CitationValidator:
    """Validates citation IDs and resolves provenance exclusively from retrieved evidence."""

    @staticmethod
    def build_evidence_index(evidence_items: Sequence[EvidenceItem]) -> dict[str, EvidenceItem]:
        """Index retrieved EvidenceItem records by normalized evidence ID."""
        index: dict[str, EvidenceItem] = {}
        for item in evidence_items:
            key = normalize_evidence_id(item.evidence_id)
            if key in index:
                raise CitationValidationError(
                    f"Duplicate retrieved evidence ID '{key}' cannot be indexed unambiguously."
                )
            index[key] = item
        return index

    @staticmethod
    def _validate_timestamps(start_sec: float | None, end_sec: float | None, evidence_id: str) -> None:
        if start_sec is not None:
            if not math.isfinite(start_sec) or start_sec < 0:
                raise CitationValidationError(
                    f"Invalid start timestamp on evidence '{evidence_id}': {start_sec!r}."
                )
        if end_sec is not None:
            if not math.isfinite(end_sec) or end_sec < 0:
                raise CitationValidationError(
                    f"Invalid end timestamp on evidence '{evidence_id}': {end_sec!r}."
                )
        if start_sec is not None and end_sec is not None and end_sec + _TIMESTAMP_TOLERANCE_SEC < start_sec:
            raise CitationValidationError(
                f"Corrupted timestamp range on evidence '{evidence_id}': end ({end_sec}) < start ({start_sec})."
            )

    @staticmethod
    def _timestamps_match(expected: float | None, actual: float | None) -> bool:
        if expected is None and actual is None:
            return True
        if expected is None or actual is None:
            return False
        return abs(expected - actual) <= _TIMESTAMP_TOLERANCE_SEC

    def validate_citation(
        self,
        raw_evidence_id: str,
        evidence_index: dict[str, EvidenceItem],
        *,
        workspace_id: str,
        allowed_video_ids: Collection[str] | None = None,
        expected_video_id: str | None = None,
        expected_segment_id: int | None = None,
        expected_start_sec: float | None = None,
        expected_end_sec: float | None = None,
    ) -> Citation:
        """Resolve and validate a single evidence reference against retrieved DB evidence."""
        if not workspace_id or not workspace_id.strip():
            raise CitationValidationError("Workspace ID is required to validate citations.")

        ev_id = normalize_evidence_id(raw_evidence_id)
        item = evidence_index.get(ev_id)
        if item is None:
            raise CitationValidationError(
                f"Citation references unknown evidence ID '{raw_evidence_id}'."
            )

        if item.workspace_id != workspace_id:
            raise CitationValidationError(
                f"Citation '{ev_id}' belongs to another workspace and cannot cross workspace boundaries."
            )

        if allowed_video_ids is not None and item.video_id not in set(allowed_video_ids):
            raise CitationValidationError(
                f"Citation '{ev_id}' references video '{item.video_id}' outside the selected videos."
            )

        if expected_video_id is not None and item.video_id != expected_video_id:
            raise CitationValidationError(
                f"Citation '{ev_id}' video mismatch: expected '{expected_video_id}', got '{item.video_id}'."
            )

        if expected_segment_id is not None and item.segment_id != expected_segment_id:
            raise CitationValidationError(
                f"Citation '{ev_id}' segment mismatch: expected {expected_segment_id}, got {item.segment_id}."
            )

        self._validate_timestamps(item.start_sec, item.end_sec, ev_id)

        if expected_start_sec is not None:
            if not math.isfinite(expected_start_sec) or expected_start_sec < 0:
                raise CitationValidationError(
                    f"Citation '{ev_id}' supplied invalid expected start_sec: {expected_start_sec!r}."
                )
            if not self._timestamps_match(expected_start_sec, item.start_sec):
                raise CitationValidationError(
                    f"Citation '{ev_id}' start timestamp mismatch: expected {expected_start_sec}, got {item.start_sec}."
                )

        if expected_end_sec is not None:
            if not math.isfinite(expected_end_sec) or expected_end_sec < 0:
                raise CitationValidationError(
                    f"Citation '{ev_id}' supplied invalid expected end_sec: {expected_end_sec!r}."
                )
            if not self._timestamps_match(expected_end_sec, item.end_sec):
                raise CitationValidationError(
                    f"Citation '{ev_id}' end timestamp mismatch: expected {expected_end_sec}, got {item.end_sec}."
                )

        timestamp_url = (
            build_timestamp_url(item.youtube_id, item.start_sec)
            if item.youtube_id
            else item.timestamp_url
        )
        display_label = format_citation_label(item.video_title, item.start_sec)

        return Citation(
            citation_id=ev_id,
            video_id=item.video_id,
            video_title=item.video_title,
            youtube_video_id=item.youtube_id,
            segment_id=item.segment_id,
            start_sec=item.start_sec,
            end_sec=item.end_sec,
            cited_text=item.cleaned_text,
            timestamp_url=timestamp_url,
            display_label=display_label,
        )

    def validate_evidence_ids(
        self,
        raw_evidence_ids: Sequence[str],
        evidence_items: Sequence[EvidenceItem],
        *,
        workspace_id: str,
        allowed_video_ids: Collection[str] | None = None,
        strict: bool = False,
    ) -> tuple[list[Citation], list[str]]:
        """Validate a sequence of evidence IDs, deduplicating by segment and reporting rejections."""
        evidence_index = self.build_evidence_index(evidence_items)
        valid_citations: list[Citation] = []
        rejected_ids: list[str] = []
        seen_segment_ids: set[int] = set()
        seen_evidence_ids: set[str] = set()
        seen_rejected: set[str] = set()

        for raw_id in raw_evidence_ids:
            if not isinstance(raw_id, str) or not raw_id.strip():
                if strict:
                    raise CitationValidationError("Citation list contains an empty evidence ID.")
                continue

            normalized = normalize_evidence_id(raw_id)
            if normalized in seen_evidence_ids:
                continue

            item = evidence_index.get(normalized)
            if item is not None and item.workspace_id != workspace_id:
                raise CitationValidationError(
                    f"Cross-workspace citation rejected for evidence '{normalized}'."
                )

            try:
                citation = self.validate_citation(
                    normalized,
                    evidence_index,
                    workspace_id=workspace_id,
                    allowed_video_ids=allowed_video_ids,
                )
            except CitationValidationError:
                if strict:
                    raise
                if normalized not in seen_rejected:
                    seen_rejected.add(normalized)
                    rejected_ids.append(normalized)
                continue

            seen_evidence_ids.add(normalized)
            if citation.segment_id in seen_segment_ids:
                continue
            seen_segment_ids.add(citation.segment_id)
            valid_citations.append(citation)

        return valid_citations, rejected_ids
