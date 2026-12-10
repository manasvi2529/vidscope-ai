"""Accessible YouTube transcript extraction with retry and graceful failure modes."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from tenacity import retry, retry_if_exception_type, stop_after_attempt, wait_exponential
from youtube_transcript_api import YouTubeTranscriptApi
from youtube_transcript_api import _errors as yt_errors

from vidscope.core.exceptions import (
    TranscriptUnavailableError,
    VideoAccessRestrictedError,
    VideoUnavailableError,
)
from vidscope.core.logging import get_logger
from vidscope.ingestion.cleaner import clean_segments
from vidscope.ingestion.models import TranscriptExtractionResult

logger = get_logger("ingestion.transcriber")

_FALLBACK_HINT = (
    "You can upload an exported .srt, .vtt, .txt, or .json transcript in the "
    "Transcript Upload Fallback tab."
)


class _TransientTranscriptError(Exception):
    """Internal exception for transient network/upstream caption failures."""


def _is_error(exc: Exception, *names: str) -> bool:
    """Safely check exception subclasses across youtube-transcript-api versions."""
    for name in names:
        err_cls = getattr(yt_errors, name, None)
        if err_cls is not None and isinstance(exc, err_cls):
            return True
    return False


def _select_transcript(transcript_list: Any, preferred_languages: Sequence[str]) -> Any:
    """Select the highest-quality accessible transcript track."""
    langs = list(preferred_languages) if preferred_languages else ["en"]
    find_manual = getattr(transcript_list, "find_manually_created_transcript", None)
    find_generated = getattr(transcript_list, "find_generated_transcript", None)

    if callable(find_manual):
        try:
            return find_manual(langs)
        except Exception:
            pass

    if callable(find_generated):
        try:
            return find_generated(langs)
        except Exception:
            pass

    available = list(transcript_list)
    if not available:
        raise TranscriptUnavailableError(
            "No transcript tracks exist for this video.",
            hint=_FALLBACK_HINT,
        )

    manual_tracks = [track for track in available if not getattr(track, "is_generated", False)]
    return manual_tracks[0] if manual_tracks else available[0]


def _extract_raw_tuples(fetched: Any) -> list[tuple[float | None, float | None, str]]:
    """Convert FetchedTranscript snippets or dict lists into `(start, duration, text)` tuples."""
    if hasattr(fetched, "to_raw_data"):
        raw_items = fetched.to_raw_data()
    else:
        raw_items = list(fetched)

    tuples: list[tuple[float | None, float | None, str]] = []
    for item in raw_items:
        if isinstance(item, dict):
            text = str(item.get("text", ""))
            start = item.get("start")
            duration = item.get("duration")
        else:
            text = str(getattr(item, "text", ""))
            start = getattr(item, "start", None)
            duration = getattr(item, "duration", None)
        tuples.append(
            (
                float(start) if start is not None else None,
                float(duration) if duration is not None else None,
                text,
            )
        )
    return tuples


@retry(
    reraise=True,
    stop=stop_after_attempt(3),
    wait=wait_exponential(multiplier=0.75, min=0.75, max=4.0),
    retry=retry_if_exception_type(_TransientTranscriptError),
)
def _fetch_transcript_with_retry(
    api_client: Any,
    video_id: str,
    preferred_languages: Sequence[str],
) -> tuple[Any, Any]:
    """Fetch transcript list and chosen track while classifying terminal vs transient errors."""
    try:
        transcript_list = api_client.list(video_id)
        chosen = _select_transcript(transcript_list, preferred_languages)
        fetched = chosen.fetch()
        return chosen, fetched
    except TranscriptUnavailableError:
        raise
    except Exception as exc:
        if _is_error(exc, "TranscriptsDisabled"):
            raise TranscriptUnavailableError(
                f"Captions are disabled for YouTube video '{video_id}'.",
                hint=_FALLBACK_HINT,
            ) from exc
        if _is_error(exc, "NoTranscriptFound"):
            raise TranscriptUnavailableError(
                f"No accessible transcript track was found for video '{video_id}'.",
                hint=_FALLBACK_HINT,
            ) from exc
        if _is_error(exc, "VideoUnavailable", "InvalidVideoId"):
            raise VideoUnavailableError(
                f"YouTube video '{video_id}' is unavailable or does not exist.",
                hint="Verify the URL in a browser before retrying.",
            ) from exc
        if _is_error(
            exc,
            "AgeRestricted",
            "RequestBlocked",
            "IpBlocked",
            "PoTokenRequired",
            "VideoUnplayable",
        ):
            raise VideoAccessRestrictedError(
                f"YouTube restricted automated transcript access for video '{video_id}' ({type(exc).__name__}).",
                hint=_FALLBACK_HINT,
            ) from exc
        if _is_error(exc, "YouTubeRequestFailed", "HTTPError", "CouldNotRetrieveTranscript"):
            logger.warning("Transient transcript error for %s: %s", video_id, exc)
            raise _TransientTranscriptError(str(exc)) from exc
        if isinstance(exc, (TimeoutError, ConnectionError, OSError)):
            logger.warning("Network error fetching transcript for %s: %s", video_id, exc)
            raise _TransientTranscriptError(str(exc)) from exc
        raise TranscriptUnavailableError(
            f"Unable to extract transcript for video '{video_id}': {exc}",
            hint=_FALLBACK_HINT,
        ) from exc


def extract_youtube_transcript(
    video_id: str,
    *,
    preferred_languages: Sequence[str] = ("en", "en-US", "en-GB"),
    api_client: Any | None = None,
) -> TranscriptExtractionResult:
    """Extract and clean accessible captions with preserved timestamps for a video ID."""
    client = api_client or YouTubeTranscriptApi()

    try:
        chosen, fetched = _fetch_transcript_with_retry(
            client, video_id, preferred_languages
        )
    except _TransientTranscriptError as exc:
        raise TranscriptUnavailableError(
            f"YouTube transcript service failed after retries for video '{video_id}': {exc}",
            hint=_FALLBACK_HINT,
        ) from exc

    segments = clean_segments(_extract_raw_tuples(fetched))
    if not segments:
        raise TranscriptUnavailableError(
            f"Transcript track for video '{video_id}' contained no usable text segments.",
            hint=_FALLBACK_HINT,
        )

    is_generated = bool(getattr(chosen, "is_generated", False))
    language = getattr(chosen, "language_code", None)
    transcript_type = "auto_captions" if is_generated else "manual_captions"

    return TranscriptExtractionResult(
        segments=segments,
        language=language,
        is_generated=is_generated,
        transcript_type=transcript_type,
        has_timestamps=True,
    )
