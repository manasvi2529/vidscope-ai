"""Shared Gemini API retry delay, rate-limit, and quota classification helpers."""

from __future__ import annotations

import random
import re
from typing import Any

from tenacity import wait_exponential_jitter

_RETRY_AFTER_DURATION_RE = re.compile(
    r"retry in\s+(?:(?P<hours>\d+(?:\.\d+)?)h)?\s*(?:(?P<minutes>\d+(?:\.\d+)?)m)?\s*(?:(?P<seconds>\d+(?:\.\d+)?)s)?",
    re.IGNORECASE,
)
_HARD_RETRY_THRESHOLD_SEC = 300.0
_MAX_TRANSIENT_RETRY_WAIT_SEC = 120.0


class RetryableGeminiError(Exception):
    """Internal exception marking transient Gemini API/network failures for tenacity."""

    def __init__(
        self,
        message: str,
        *,
        rate_limited: bool = False,
        retry_after_sec: float | None = None,
    ) -> None:
        super().__init__(message)
        self.rate_limited = rate_limited
        self.retry_after_sec = retry_after_sec


def extract_retry_after(message: str) -> float | None:
    """Parse server-suggested retry cooldown in total seconds (supports XhYmZs)."""
    match = _RETRY_AFTER_DURATION_RE.search(message or "")
    if not match:
        return None
    hours_s = match.group("hours")
    mins_s = match.group("minutes")
    secs_s = match.group("seconds")
    if hours_s is None and mins_s is None and secs_s is None:
        return None
    try:
        total = 0.0
        if hours_s is not None:
            total += float(hours_s) * 3600.0
        if mins_s is not None:
            total += float(mins_s) * 60.0
        if secs_s is not None:
            total += float(secs_s)
        return total
    except ValueError:
        return None


def extract_retry_after_display(message: str) -> str | None:
    """Format a concise human-readable cooldown summary from a Gemini retry hint."""
    total = extract_retry_after(message)
    if total is None:
        return None
    if total >= 3600:
        hours = int(total // 3600)
        mins = int((total % 3600) // 60)
        return f"~{hours}h {mins}m" if mins else f"~{hours}h"
    if total >= 60:
        mins = int(total // 60)
        secs = int(total % 60)
        return f"~{mins}m {secs}s" if secs else f"~{mins}m"
    return f"~{max(1, round(total))}s"


def wait_for_gemini_retry(retry_state: Any) -> float:
    """Honor server retry delay with jitter for transient throttles, else exponential backoff with jitter."""
    exc = retry_state.outcome.exception() if retry_state.outcome else None
    if isinstance(exc, RetryableGeminiError) and exc.retry_after_sec is not None:
        return min(
            _MAX_TRANSIENT_RETRY_WAIT_SEC,
            max(0.5, float(exc.retry_after_sec) + random.uniform(0.5, 1.5)),
        )
    return float(
        wait_exponential_jitter(initial=1.0, max=8.0, exp_base=2.0, jitter=1.0)(
            retry_state
        )
    )


def is_hard_quota_exhaustion(message: str) -> bool:
    """Distinguish unrecoverable daily/billing/zero quota errors from transient RPM throttles."""
    lowered = (message or "").lower()

    # Check explicit unrecoverable/daily quota markers BEFORE generic retry phrases.
    if any(
        marker in lowered
        for marker in (
            "limit: 0",
            "daily",
            "per day",
            "per_day",
            "requests per day",
            "tokens per day",
        )
    ):
        return True

    # Multi-hour or >=5m cooldowns indicate quota window exhaustion rather than RPM throttling.
    retry_after = extract_retry_after(message)
    if retry_after is not None and retry_after >= _HARD_RETRY_THRESHOLD_SEC:
        return True

    # Transient per-minute throttles or short sub-5-minute retry windows remain retryable.
    if any(
        rpm_marker in lowered
        for rpm_marker in (
            "per minute",
            "requests per minute",
            "tokens per minute",
        )
    ):
        return False
    if retry_after is not None:
        return False

    return any(
        marker in lowered
        for marker in (
            "exceeded your current quota",
            "quota exceeded",
            "billing",
            "insufficient quota",
        )
    )
