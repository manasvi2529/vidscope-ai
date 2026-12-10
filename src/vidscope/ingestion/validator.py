"""Strict YouTube URL validation, canonicalization, and ID extraction."""

from __future__ import annotations

import re
from urllib.parse import parse_qs, urlparse

from vidscope.core.exceptions import InvalidYouTubeURLError
from vidscope.ingestion.models import ParsedYouTubeURL

YOUTUBE_VIDEO_ID_RE = re.compile(r"^[A-Za-z0-9_-]{11}$")
_TIMESTAMP_TOKEN_RE = re.compile(
    r"^(?:(?P<hours>\d+)h)?(?:(?P<minutes>\d+)m)?(?:(?P<seconds>\d+)s?)?$",
    re.IGNORECASE,
)

_STANDARD_HOSTS = frozenset(
    {
        "youtube.com",
        "www.youtube.com",
        "m.youtube.com",
        "music.youtube.com",
        "youtube-nocookie.com",
        "www.youtube-nocookie.com",
    }
)
_SHORT_HOSTS = frozenset({"youtu.be", "www.youtu.be"})


def _parse_start_offset(raw_value: str | None) -> int | None:
    """Parse YouTube `t` or `start` query parameter values like `90`, `90s`, or `1m30s`."""
    if not raw_value:
        return None
    cleaned = raw_value.strip()
    if not cleaned:
        return None
    if cleaned.isdigit():
        return int(cleaned)
    match = _TIMESTAMP_TOKEN_RE.match(cleaned)
    if not match or not any(match.groupdict().values()):
        return None
    hours = int(match.group("hours") or 0)
    minutes = int(match.group("minutes") or 0)
    seconds = int(match.group("seconds") or 0)
    return hours * 3600 + minutes * 60 + seconds


def _validate_video_id(candidate: str, raw_url: str) -> str:
    """Validate that an extracted candidate matches YouTube's 11-character ID format."""
    if not YOUTUBE_VIDEO_ID_RE.match(candidate):
        raise InvalidYouTubeURLError(
            f"Invalid YouTube video ID '{candidate}' in URL: {raw_url}",
            hint="Expected an 11-character YouTube video ID (e.g., https://www.youtube.com/watch?v=dQw4w9WgXcQ).",
        )
    return candidate


def parse_youtube_url(raw_url: str) -> ParsedYouTubeURL:
    """Validate and extract a canonical YouTube video ID from supported URL formats.

    Supports standard watch URLs, `youtu.be` short links, `/shorts/<id>`, `/live/<id>`,
    and `/embed/<id>` URLs.
    """
    if not isinstance(raw_url, str) or not raw_url.strip():
        raise InvalidYouTubeURLError(
            "YouTube URL cannot be empty.",
            hint="Paste a valid youtube.com/watch?v=..., youtu.be/..., or youtube.com/shorts/... URL.",
        )

    trimmed = raw_url.strip()
    if any(ch.isspace() for ch in trimmed):
        raise InvalidYouTubeURLError(
            "YouTube URL must not contain whitespace.",
            hint="Provide a single valid YouTube video URL without spaces.",
        )

    candidate_url = trimmed
    if "://" not in candidate_url:
        lowered = candidate_url.lower()
        if lowered.startswith(("youtube.com/", "www.youtube.com/", "m.youtube.com/", "music.youtube.com/", "youtu.be/")):
            candidate_url = f"https://{candidate_url}"
        else:
            raise InvalidYouTubeURLError(
                f"Unsupported or malformed URL: {trimmed}",
                hint="Include https:// and use a valid youtube.com or youtu.be video URL.",
            )

    parsed = urlparse(candidate_url)
    scheme = parsed.scheme.lower()
    if scheme not in {"http", "https"}:
        raise InvalidYouTubeURLError(
            f"Unsupported URL scheme '{parsed.scheme}'. Only http and https are allowed."
        )

    host = (parsed.hostname or "").lower()
    query = parse_qs(parsed.query)
    path_parts = [part for part in parsed.path.split("/") if part]
    start_offset = _parse_start_offset((query.get("t") or query.get("start") or [None])[0])

    if host in _SHORT_HOSTS:
        if len(path_parts) != 1:
            raise InvalidYouTubeURLError(
                f"Missing or malformed video ID in short YouTube URL: {trimmed}",
                hint="Expected format: https://youtu.be/<11-char-video-id>.",
            )
        video_id = _validate_video_id(path_parts[0], trimmed)
        variant = "short_link"
    elif host in _STANDARD_HOSTS:
        if parsed.path in {"/watch", "/watch/"}:
            values = query.get("v")
            if not values or not values[0].strip():
                raise InvalidYouTubeURLError(
                    f"YouTube watch URL is missing the 'v' video ID parameter: {trimmed}",
                    hint="Expected format: https://www.youtube.com/watch?v=<11-char-video-id>.",
                )
            video_id = _validate_video_id(values[0].strip(), trimmed)
            variant = "standard"
        elif len(path_parts) >= 2 and path_parts[0] in {"shorts", "live", "embed"}:
            video_id = _validate_video_id(path_parts[1], trimmed)
            variant = path_parts[0]
        else:
            raise InvalidYouTubeURLError(
                f"Unsupported YouTube URL path '{parsed.path or '/'}': {trimmed}",
                hint="Provide a video URL (/watch?v=..., youtu.be/..., or /shorts/...), not a channel or playlist-only URL.",
            )
    else:
        raise InvalidYouTubeURLError(
            f"Unsupported host '{host or 'unknown'}'. Only YouTube video URLs are accepted.",
            hint="Use youtube.com/watch?v=..., youtu.be/..., or youtube.com/shorts/...",
        )

    return ParsedYouTubeURL(
        video_id=video_id,
        source_variant=variant,
        canonical_url=f"https://www.youtube.com/watch?v={video_id}",
        start_offset_sec=start_offset,
    )


def format_timestamp(seconds: float | None) -> str:
    """Format fractional seconds into MM:SS or HH:MM:SS for display."""
    if seconds is None:
        return "--:--"
    total = max(0, int(seconds))
    hours, remainder = divmod(total, 3600)
    minutes, secs = divmod(remainder, 60)
    if hours > 0:
        return f"{hours:02d}:{minutes:02d}:{secs:02d}"
    return f"{minutes:02d}:{secs:02d}"


def build_timestamp_url(video_id: str, start_sec: float | None) -> str:
    """Build a direct clickable YouTube jump link to the exact segment timestamp."""
    if start_sec is None:
        return f"https://youtu.be/{video_id}"
    return f"https://youtu.be/{video_id}?t={max(0, int(start_sec))}"
