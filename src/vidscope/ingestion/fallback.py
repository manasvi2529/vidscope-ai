"""Transcript file upload fallback parsers (.srt, .vtt, .txt, .json)."""

from __future__ import annotations

import json
import re
from pathlib import Path

from vidscope.core.exceptions import TranscriptParseError
from vidscope.ingestion.cleaner import clean_segments
from vidscope.ingestion.models import TranscriptExtractionResult

MAX_UPLOAD_BYTES = 5 * 1024 * 1024  # 5 MiB safety cap for transcript uploads

_SRT_RANGE_RE = re.compile(
    r"^\s*(?P<start>(?:\d{1,2}:)?\d{1,2}:\d{2}[.,]\d{3})\s*-->\s*"
    r"(?P<end>(?:\d{1,2}:)?\d{1,2}:\d{2}[.,]\d{3})"
)
_VTT_TAG_RE = re.compile(r"<[^>]+>")
_TXT_TIMESTAMP_LINE_RE = re.compile(
    r"^\s*[\[(]?(?P<ts>(?:\d{1,2}:)?\d{1,2}:\d{2})[\])]?(?:\s*[-:|]\s*|\s+)(?P<text>.+?)\s*$"
)


def _parse_clock_to_seconds(clock: str) -> float:
    """Convert HH:MM:SS.mmm, HH:MM:SS,mmm, or MM:SS.mmm into seconds."""
    normalized = clock.strip().replace(",", ".")
    parts = normalized.split(":")
    if len(parts) == 2:
        hours = 0.0
        minutes, seconds = float(parts[0]), float(parts[1])
    elif len(parts) == 3:
        hours, minutes, seconds = float(parts[0]), float(parts[1]), float(parts[2])
    else:
        raise TranscriptParseError(f"Invalid timestamp token: '{clock}'")
    return round(hours * 3600 + minutes * 60 + seconds, 3)


def _decode_text_bytes(raw_bytes: bytes, filename: str) -> str:
    """Decode uploaded bytes as UTF-8 (with BOM support) and reject empty/binary files."""
    if not raw_bytes or not raw_bytes.strip():
        raise TranscriptParseError(
            f"Uploaded transcript file '{filename}' is empty.",
            hint="Upload a non-empty .srt, .vtt, .txt, or .json transcript file.",
        )
    try:
        return raw_bytes.decode("utf-8-sig")
    except UnicodeDecodeError:
        try:
            return raw_bytes.decode("cp1252")
        except UnicodeDecodeError as exc:
            raise TranscriptParseError(
                f"File '{filename}' is not valid UTF-8 or text encoding.",
                hint="Export or save your transcript as plain UTF-8 text.",
            ) from exc


def _parse_srt(text: str) -> TranscriptExtractionResult:
    """Parse SubRip (.srt) cue blocks preserving exact start and end timestamps."""
    blocks = re.split(r"\r?\n\s*\r?\n", text.strip())
    raw_items: list[tuple[float | None, float | None, str]] = []

    for block in blocks:
        lines = [line.strip() for line in block.splitlines() if line.strip()]
        if not lines:
            continue
        match = _SRT_RANGE_RE.match(lines[0])
        text_start_idx = 1
        if not match and len(lines) >= 2:
            match = _SRT_RANGE_RE.match(lines[1])
            text_start_idx = 2
        if not match:
            continue
        start_sec = _parse_clock_to_seconds(match.group("start"))
        end_sec = _parse_clock_to_seconds(match.group("end"))
        duration = max(0.0, round(end_sec - start_sec, 3))
        cue_text = " ".join(lines[text_start_idx:])
        raw_items.append((start_sec, duration, cue_text))

    segments = clean_segments(raw_items)
    if not segments:
        raise TranscriptParseError(
            "No valid subtitle cues were found in the uploaded .srt file."
        )
    return TranscriptExtractionResult(
        segments=segments,
        language=None,
        is_generated=False,
        transcript_type="uploaded_srt",
        has_timestamps=True,
    )


def _parse_vtt(text: str) -> TranscriptExtractionResult:
    """Parse WebVTT (.vtt) cues, stripping headers and inline cue tags."""
    blocks = re.split(r"\r?\n\s*\r?\n", text.strip())
    raw_items: list[tuple[float | None, float | None, str]] = []

    for block in blocks:
        lines = [line.strip() for line in block.splitlines() if line.strip()]
        if not lines:
            continue
        header = lines[0].upper()
        if header.startswith(("WEBVTT", "NOTE", "STYLE", "REGION")):
            continue
        match = _SRT_RANGE_RE.match(lines[0])
        text_start_idx = 1
        if not match and len(lines) >= 2:
            match = _SRT_RANGE_RE.match(lines[1])
            text_start_idx = 2
        if not match:
            continue
        start_sec = _parse_clock_to_seconds(match.group("start"))
        end_sec = _parse_clock_to_seconds(match.group("end"))
        duration = max(0.0, round(end_sec - start_sec, 3))
        cue_text = _VTT_TAG_RE.sub("", " ".join(lines[text_start_idx:]))
        raw_items.append((start_sec, duration, cue_text))

    segments = clean_segments(raw_items)
    if not segments:
        raise TranscriptParseError(
            "No valid subtitle cues were found in the uploaded .vtt file."
        )
    return TranscriptExtractionResult(
        segments=segments,
        language=None,
        is_generated=False,
        transcript_type="uploaded_vtt",
        has_timestamps=True,
    )


def _parse_json_transcript(text: str) -> TranscriptExtractionResult:
    """Parse JSON list of transcript objects (`text`, optional `start` and `duration`)."""
    try:
        payload = json.loads(text)
    except json.JSONDecodeError as exc:
        raise TranscriptParseError(f"Invalid JSON transcript file: {exc}") from exc

    if isinstance(payload, dict) and isinstance(payload.get("segments"), list):
        items = payload["segments"]
    elif isinstance(payload, list):
        items = payload
    else:
        raise TranscriptParseError(
            "JSON transcript must be a list of segments or an object with a 'segments' list."
        )

    raw_items: list[tuple[float | None, float | None, str]] = []
    has_any_timestamp = False
    for entry in items:
        if not isinstance(entry, dict):
            continue
        content = str(entry.get("text") or entry.get("cleaned_text") or "")
        start = entry.get("start") if "start" in entry else entry.get("start_sec")
        duration = entry.get("duration") if "duration" in entry else entry.get("duration_sec")
        if start is not None:
            has_any_timestamp = True
        raw_items.append(
            (
                float(start) if start is not None else None,
                float(duration) if duration is not None else None,
                content,
            )
        )

    segments = clean_segments(raw_items)
    if not segments:
        raise TranscriptParseError("JSON transcript contained no non-empty text segments.")
    return TranscriptExtractionResult(
        segments=segments,
        language=None,
        is_generated=False,
        transcript_type="uploaded_json",
        has_timestamps=has_any_timestamp,
    )


def _parse_txt(text: str) -> TranscriptExtractionResult:
    """Parse timestamped `[MM:SS] ...` text lines or untimestamped plain prose."""
    non_empty_lines = [line.strip() for line in text.splitlines() if line.strip()]
    matched_lines: list[tuple[float, str]] = []

    for line in non_empty_lines:
        match = _TXT_TIMESTAMP_LINE_RE.match(line)
        if match:
            matched_lines.append((_parse_clock_to_seconds(match.group("ts")), match.group("text")))

    if non_empty_lines and len(matched_lines) >= max(1, len(non_empty_lines) // 2):
        raw_items: list[tuple[float | None, float | None, str]] = []
        for idx, (start_sec, content) in enumerate(matched_lines):
            duration: float | None = None
            if idx + 1 < len(matched_lines):
                next_start = matched_lines[idx + 1][0]
                if next_start > start_sec:
                    duration = round(next_start - start_sec, 3)
            raw_items.append((start_sec, duration, content))
        segments = clean_segments(raw_items)
        return TranscriptExtractionResult(
            segments=segments,
            language=None,
            is_generated=False,
            transcript_type="uploaded_txt",
            has_timestamps=True,
        )

    # Plain untimestamped text: preserve original paragraph/line structure without fabricating timestamps.
    paragraphs = [p.strip() for p in re.split(r"\r?\n\s*\r?\n", text.strip()) if p.strip()]
    if len(paragraphs) <= 1 and len(non_empty_lines) > 1:
        paragraphs = non_empty_lines

    raw_plain: list[tuple[float | None, float | None, str]] = [
        (None, None, para) for para in paragraphs
    ]
    segments = clean_segments(raw_plain)
    if not segments:
        raise TranscriptParseError("Uploaded .txt transcript contained no readable text.")
    return TranscriptExtractionResult(
        segments=segments,
        language=None,
        is_generated=False,
        transcript_type="uploaded_txt",
        has_timestamps=False,
    )


def parse_uploaded_transcript(filename: str, raw_bytes: bytes) -> TranscriptExtractionResult:
    """Parse an uploaded fallback transcript file (.srt, .vtt, .txt, .json)."""
    safe_name = Path(filename or "").name.strip()
    if not safe_name:
        raise TranscriptParseError(
            "Uploaded transcript filename is missing.",
            hint="Provide a valid .srt, .vtt, .txt, or .json filename.",
        )
    if len(raw_bytes) > MAX_UPLOAD_BYTES:
        raise TranscriptParseError(
            f"Uploaded transcript file '{safe_name}' exceeds maximum allowed size of "
            f"{MAX_UPLOAD_BYTES // (1024 * 1024)} MB.",
            hint="Split large transcripts or upload plain subtitle cues under 5 MB.",
        )

    ext = Path(safe_name).suffix.lower()
    text = _decode_text_bytes(raw_bytes, safe_name)

    if ext == ".srt":
        return _parse_srt(text)
    if ext == ".vtt":
        return _parse_vtt(text)
    if ext == ".json":
        return _parse_json_transcript(text)
    if ext == ".txt":
        return _parse_txt(text)

    raise TranscriptParseError(
        f"Unsupported transcript file extension '{ext or '(none)'}'.",
        hint="Upload a .srt, .vtt, .txt, or .json transcript file.",
    )
