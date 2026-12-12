"""Opt-in, privacy-conscious telemetry and latency aggregation for VIDSCOPE evaluation runs.

Privacy & Integrity Guarantees
------------------------------
1. Telemetry collection is opt-in (``enabled=False`` by default).
2. Never logs or stores API keys, database passwords, transcript excerpts, or user PII.
3. Never fabricates latency numbers: offline fixtures without ``latency_ms`` are
   reported strictly with ``available=False`` and ``unavailable_count`` rather than
   zero-filled fake timings.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

from pydantic import BaseModel, ConfigDict, Field

from vidscope.core.exceptions import sanitize_error_message


class EvaluationTelemetryConfig(BaseModel):
    """Explicit opt-in telemetry configuration for unified evaluation runs."""

    model_config = ConfigDict(extra="forbid")

    enabled: bool = False
    include_per_example_timings: bool = True


class LatencySummary(BaseModel):
    """Measured latency statistics distinguishing unavailable timings from 0.0 ms."""

    model_config = ConfigDict(extra="forbid")

    available: bool
    sample_count: int
    unavailable_count: int
    total_ms: float | None = None
    mean_ms: float | None = None
    min_ms: float | None = None
    max_ms: float | None = None
    p95_ms: float | None = None


class TelemetrySnapshot(BaseModel):
    """Privacy-safe telemetry snapshot for an evaluation run."""

    model_config = ConfigDict(extra="forbid")

    enabled: bool = False
    retrieval_latency: LatencySummary
    answer_generation_latency: LatencySummary
    contradiction_latency: LatencySummary
    kg_latency: LatencySummary
    evaluation_latency_ms: float | None = None
    total_run_duration_ms: float | None = None
    per_example_processing_ms: dict[str, float] = Field(default_factory=dict)
    failure_counts: dict[str, int] = Field(default_factory=dict)
    privacy_policy_note: str = (
        "No API keys, database URLs, raw transcript content, or private user fields stored in telemetry."
    )


def sanitize_telemetry_text(text: str, *secrets: str | None) -> str:
    """Redact credentials and API keys from warning/error/telemetry messages."""
    return sanitize_error_message(text or "", *secrets)


def summarize_latencies(raw_values: Sequence[float | None]) -> LatencySummary:
    """Compute summary statistics over measured non-negative latency samples only."""
    measured: list[float] = []
    unavailable = 0
    for val in raw_values:
        if val is None or isinstance(val, bool):
            unavailable += 1
            continue
        num = float(val)
        if not math.isfinite(num) or num < 0.0:
            unavailable += 1
            continue
        measured.append(num)

    if not measured:
        return LatencySummary(
            available=False,
            sample_count=0,
            unavailable_count=unavailable,
            total_ms=None,
            mean_ms=None,
            min_ms=None,
            max_ms=None,
            p95_ms=None,
        )

    ordered = sorted(measured)
    n = len(ordered)
    p95_idx = min(n - 1, max(0, math.ceil(0.95 * n) - 1))
    total = sum(ordered)
    return LatencySummary(
        available=True,
        sample_count=n,
        unavailable_count=unavailable,
        total_ms=round(total, 4),
        mean_ms=round(total / n, 4),
        min_ms=round(ordered[0], 4),
        max_ms=round(ordered[-1], 4),
        p95_ms=round(ordered[p95_idx], 4),
    )


def disabled_telemetry_snapshot(*, failure_counts: dict[str, int] | None = None) -> TelemetrySnapshot:
    """Return a clean telemetry snapshot when opt-in telemetry is disabled."""
    empty = summarize_latencies([])
    return TelemetrySnapshot(
        enabled=False,
        retrieval_latency=empty,
        answer_generation_latency=empty,
        contradiction_latency=empty,
        kg_latency=empty,
        evaluation_latency_ms=None,
        total_run_duration_ms=None,
        per_example_processing_ms={},
        failure_counts=dict(sorted((failure_counts or {}).items())),
    )


def build_telemetry_snapshot(
    *,
    config: EvaluationTelemetryConfig,
    retrieval_latencies_ms: Sequence[float | None] = (),
    answer_latencies_ms: Sequence[float | None] = (),
    contradiction_latencies_ms: Sequence[float | None] = (),
    kg_latencies_ms: Sequence[float | None] = (),
    evaluation_latency_ms: float | None = None,
    total_run_duration_ms: float | None = None,
    per_example_processing_ms: dict[str, float] | None = None,
    failure_counts: dict[str, int] | None = None,
) -> TelemetrySnapshot:
    """Construct a TelemetrySnapshot respecting opt-in/opt-out and no-fake-latency rules."""
    if not config.enabled:
        return disabled_telemetry_snapshot(failure_counts=failure_counts)

    eval_ms = (
        round(float(evaluation_latency_ms), 4)
        if evaluation_latency_ms is not None and math.isfinite(evaluation_latency_ms) and evaluation_latency_ms >= 0.0
        else None
    )
    total_ms = (
        round(float(total_run_duration_ms), 4)
        if total_run_duration_ms is not None and math.isfinite(total_run_duration_ms) and total_run_duration_ms >= 0.0
        else None
    )
    per_ex = (
        {k: round(float(v), 4) for k, v in sorted((per_example_processing_ms or {}).items())}
        if config.include_per_example_timings
        else {}
    )
    return TelemetrySnapshot(
        enabled=True,
        retrieval_latency=summarize_latencies(retrieval_latencies_ms),
        answer_generation_latency=summarize_latencies(answer_latencies_ms),
        contradiction_latency=summarize_latencies(contradiction_latencies_ms),
        kg_latency=summarize_latencies(kg_latencies_ms),
        evaluation_latency_ms=eval_ms,
        total_run_duration_ms=total_ms,
        per_example_processing_ms=per_ex,
        failure_counts=dict(sorted((failure_counts or {}).items())),
    )


__all__ = [
    "EvaluationTelemetryConfig",
    "LatencySummary",
    "TelemetrySnapshot",
    "build_telemetry_snapshot",
    "disabled_telemetry_snapshot",
    "sanitize_telemetry_text",
    "summarize_latencies",
]
