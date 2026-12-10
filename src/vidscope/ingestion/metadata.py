"""YouTube video metadata retrieval respecting public endpoints and access boundaries."""

from __future__ import annotations

from typing import Any

import httpx
import yt_dlp
from tenacity import retry, retry_if_exception_type, stop_after_attempt, wait_exponential

from vidscope.core.exceptions import VideoAccessRestrictedError, VideoUnavailableError
from vidscope.core.logging import get_logger
from vidscope.ingestion.models import ParsedYouTubeURL, VideoMetadata

logger = get_logger("ingestion.metadata")

_OEMBED_URL = "https://www.youtube.com/oembed"


class _TransientMetadataError(Exception):
    """Internal marker for transient HTTP failures eligible for retry."""


@retry(
    reraise=True,
    stop=stop_after_attempt(3),
    wait=wait_exponential(multiplier=0.5, min=0.5, max=4.0),
    retry=retry_if_exception_type(_TransientMetadataError),
)
def _fetch_oembed(canonical_url: str, timeout_seconds: float) -> dict[str, Any]:
    """Fetch public YouTube oEmbed metadata with retry handling for transient failures."""
    try:
        with httpx.Client(timeout=timeout_seconds, follow_redirects=True) as client:
            response = client.get(
                _OEMBED_URL,
                params={"url": canonical_url, "format": "json"},
                headers={"Accept": "application/json"},
            )
    except httpx.TimeoutException as exc:
        raise _TransientMetadataError("YouTube oEmbed request timed out.") from exc
    except httpx.TransportError as exc:
        raise _TransientMetadataError(f"Network error contacting YouTube oEmbed: {exc}") from exc

    if response.status_code == 404:
        raise VideoUnavailableError(
            "YouTube video was not found or is unavailable.",
            hint="Verify that the video exists and is publicly accessible.",
        )
    if response.status_code in {401, 403}:
        raise VideoAccessRestrictedError(
            "YouTube video metadata is private or embedding/access is restricted.",
            hint="If you have authorized access to the transcript text, use the Transcript File Upload fallback.",
        )
    if response.status_code == 429 or response.status_code >= 500:
        raise _TransientMetadataError(
            f"YouTube oEmbed returned HTTP {response.status_code}."
        )
    if response.status_code >= 400:
        raise VideoUnavailableError(
            f"Failed to retrieve YouTube metadata (HTTP {response.status_code})."
        )

    payload = response.json()
    if not isinstance(payload, dict) or not payload.get("title"):
        raise VideoUnavailableError("YouTube returned incomplete oEmbed metadata.")
    return payload


def _fetch_ytdlp_metadata_only(
    canonical_url: str, timeout_seconds: float
) -> dict[str, Any] | None:
    """Best-effort metadata-only lookup via yt-dlp (`skip_download=True`) for duration."""
    ydl_opts: dict[str, Any] = {
        "quiet": True,
        "no_warnings": True,
        "skip_download": True,
        "noplaylist": True,
        "extract_flat": False,
        "socket_timeout": timeout_seconds,
        "ignoreerrors": False,
    }
    try:
        with yt_dlp.YoutubeDL(ydl_opts) as ydl:
            info = ydl.extract_info(canonical_url, download=False)
            return info if isinstance(info, dict) else None
    except yt_dlp.utils.DownloadError as exc:
        logger.warning("Metadata-only yt-dlp enrichment skipped: %s", exc)
        return None
    except Exception as exc:  # pragma: no cover - defensive fallback
        logger.warning("Unexpected yt-dlp metadata error: %s", exc)
        return None


def fetch_video_metadata(
    parsed_url: ParsedYouTubeURL,
    *,
    http_timeout_seconds: float = 15.0,
    ytdlp_timeout_seconds: float = 15.0,
) -> VideoMetadata:
    """Retrieve title, channel, thumbnail, and duration without downloading media."""
    oembed_error: Exception | None = None
    oembed_data: dict[str, Any] | None = None

    try:
        oembed_data = _fetch_oembed(parsed_url.canonical_url, http_timeout_seconds)
    except (VideoUnavailableError, VideoAccessRestrictedError):
        raise
    except _TransientMetadataError as exc:
        oembed_error = exc
        logger.warning("oEmbed metadata failed after retries: %s", exc)

    ytdlp_data = _fetch_ytdlp_metadata_only(
        parsed_url.canonical_url, ytdlp_timeout_seconds
    )

    if oembed_data is None and ytdlp_data is None:
        raise VideoUnavailableError(
            "Unable to retrieve public metadata for this YouTube video.",
            hint=str(oembed_error) if oembed_error else "Check network connectivity and video visibility.",
        )

    title = str(
        (oembed_data or {}).get("title")
        or (ytdlp_data or {}).get("title")
        or f"YouTube Video ({parsed_url.video_id})"
    ).strip()
    channel = (
        (oembed_data or {}).get("author_name")
        or (ytdlp_data or {}).get("uploader")
        or (ytdlp_data or {}).get("channel")
    )
    if isinstance(channel, str):
        channel = channel.strip() or None

    raw_duration = (ytdlp_data or {}).get("duration")
    duration_sec = int(raw_duration) if isinstance(raw_duration, (int, float)) else None

    thumbnail_url = (oembed_data or {}).get("thumbnail_url") or (ytdlp_data or {}).get(
        "thumbnail"
    )

    source_parts = []
    if oembed_data:
        source_parts.append("youtube_oembed")
    if ytdlp_data:
        source_parts.append("yt_dlp_metadata")

    return VideoMetadata(
        video_id=parsed_url.video_id,
        canonical_url=parsed_url.canonical_url,
        title=title,
        channel=channel,
        duration_sec=duration_sec,
        thumbnail_url=thumbnail_url,
        metadata_source="+".join(source_parts) or "unknown",
    )
