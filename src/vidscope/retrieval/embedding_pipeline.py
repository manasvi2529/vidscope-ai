"""Resumable transcript segment embedding pipeline."""

from __future__ import annotations

from collections.abc import Callable
from datetime import datetime, timezone
import time
from typing import TYPE_CHECKING

from vidscope.core.config import Settings, get_settings
from vidscope.core.exceptions import (
    EmbeddingError,
    EmbeddingQuotaExhaustedError,
    EmbeddingRateLimitError,
    EmbeddingValidationError,
    sanitize_error_message,
)
from vidscope.core.gemini_retry import extract_retry_after_display
from vidscope.core.logging import get_logger
from vidscope.db.repository import SegmentEmbeddingUpdate, SegmentForEmbedding
from vidscope.retrieval.embeddings import GeminiEmbeddingService
from vidscope.retrieval.models import EmbeddingBackfillSummary

if TYPE_CHECKING:
    from vidscope.db.repository import VideoRepository

logger = get_logger("retrieval.embedding_pipeline")

EmbeddingProgressCallback = Callable[[int, int, str], None]


class TranscriptEmbeddingPipeline:
    """Generates and persists pgvector embeddings for stored transcript segments."""

    def __init__(
        self,
        repository: VideoRepository,
        embedding_service: GeminiEmbeddingService,
        settings: Settings | None = None,
    ) -> None:
        self._repository = repository
        self._embedding_service = embedding_service
        self._settings = settings or get_settings()

    def _emit_progress(
        self,
        callback: EmbeddingProgressCallback | None,
        processed: int,
        total: int,
        message: str,
    ) -> None:
        if callback is not None:
            callback(processed, total, message)

    def _persist_batch_success(
        self,
        segments: list[SegmentForEmbedding],
        vectors: list[list[float]],
        *,
        model: str,
        dimension: int,
    ) -> int:
        now = datetime.now(timezone.utc)
        updates = [
            SegmentEmbeddingUpdate(
                segment_id=seg.id,
                embedding=vec,
                model=model,
                dimension=dimension,
                embedded_at=now,
            )
            for seg, vec in zip(segments, vectors, strict=True)
        ]
        return self._repository.save_segment_embeddings(updates)

    def _format_safe_failure_message(
        self,
        category: str,
        exc: Exception,
    ) -> str:
        """Sanitize error text while keeping category and retry-window hint inside 500 chars."""
        safe_msg = sanitize_error_message(str(exc))
        window = extract_retry_after_display(safe_msg)
        prefix = f"[{category}] "
        if window and window not in safe_msg[:420]:
            prefix += f"(retry {window}) "
        return f"{prefix}{safe_msg}"[:500]

    def _deduplicate_candidates(
        self,
        candidates: list[SegmentForEmbedding],
        *,
        force_reembed: bool,
    ) -> list[SegmentForEmbedding]:
        """Deduplicate candidate segment IDs and skip already-completed items unless forced."""
        seen_ids: set[int] = set()
        filtered: list[SegmentForEmbedding] = []
        for seg in candidates:
            if seg.id in seen_ids:
                continue
            seen_ids.add(seg.id)
            if not force_reembed and seg.embedding_status == "completed":
                continue
            filtered.append(seg)
        return filtered

    def _halt_remaining_segments(
        self,
        *,
        unprocessed: list[SegmentForEmbedding],
        category: str,
        exc: Exception,
        total_candidates: int,
        processed: int,
        on_progress: EmbeddingProgressCallback | None,
    ) -> tuple[int, list[tuple[int, str]], int]:
        """Record resumable failure metadata on remaining segments without leaking secrets."""
        safe_msg = self._format_safe_failure_message(category, exc)
        seg_ids = [s.id for s in unprocessed]
        logger.warning(
            "Halting embedding run (%s) for %d remaining segment(s) (sample IDs=%s): %s",
            category,
            len(seg_ids),
            seg_ids[:10],
            safe_msg,
        )
        self._repository.mark_segment_embeddings_failed(
            seg_ids,
            error_message=safe_msg,
            model=self._embedding_service.model,
        )
        errs = [(seg.id, safe_msg) for seg in unprocessed]
        new_processed = processed + len(unprocessed)
        self._emit_progress(
            on_progress,
            new_processed,
            total_candidates,
            f"Paused embedding run ({category}): {safe_msg}",
        )
        return len(unprocessed), errs, new_processed

    def _isolate_batch_failures(
        self,
        batch: list[SegmentForEmbedding],
    ) -> tuple[int, int, list[tuple[int, str]], bool]:
        """Process a failing batch one segment at a time to preserve partial progress.

        Returns `(succeeded, failed, errors, halt_requested)`.
        """
        succeeded = 0
        failed = 0
        errors: list[tuple[int, str]] = []

        for idx, seg in enumerate(batch):
            try:
                result = self._embedding_service.embed_documents([seg.cleaned_text], batch_size=1)
                self._persist_batch_success(
                    [seg],
                    result.vectors,
                    model=result.model,
                    dimension=result.dimension,
                )
                succeeded += 1
            except EmbeddingQuotaExhaustedError as exc:
                safe_msg = self._format_safe_failure_message("QUOTA_EXHAUSTED", exc)
                remaining_ids = [s.id for s in batch[idx:]]
                logger.warning(
                    "Hard quota exhausted during isolated segment %s (remaining=%s): %s",
                    seg.id,
                    remaining_ids[:10],
                    safe_msg,
                )
                self._repository.mark_segment_embeddings_failed(
                    remaining_ids,
                    error_message=safe_msg,
                    model=self._embedding_service.model,
                )
                for rem in batch[idx:]:
                    failed += 1
                    errors.append((rem.id, safe_msg))
                return succeeded, failed, errors, True
            except EmbeddingRateLimitError as exc:
                safe_msg = self._format_safe_failure_message("TRANSIENT_RATE_LIMIT", exc)
                remaining_ids = [s.id for s in batch[idx:]]
                logger.warning(
                    "Rate limit exhausted during isolated segment %s (remaining=%s): %s",
                    seg.id,
                    remaining_ids[:10],
                    safe_msg,
                )
                self._repository.mark_segment_embeddings_failed(
                    remaining_ids,
                    error_message=safe_msg,
                    model=self._embedding_service.model,
                )
                for rem in batch[idx:]:
                    failed += 1
                    errors.append((rem.id, safe_msg))
                return succeeded, failed, errors, True
            except EmbeddingError as exc:
                safe_msg = self._format_safe_failure_message("EMBEDDING_ERROR", exc)
                logger.warning("Isolated segment %s failed: %s", seg.id, safe_msg)
                self._repository.mark_segment_embeddings_failed(
                    [seg.id],
                    error_message=safe_msg,
                    model=self._embedding_service.model,
                )
                failed += 1
                errors.append((seg.id, safe_msg))

        return succeeded, failed, errors, False

    def run(
        self,
        *,
        workspace_id: str | None = None,
        video_id: str | None = None,
        include_failed: bool = True,
        force_reembed: bool = False,
        batch_size: int | None = None,
        limit: int | None = None,
        inter_batch_delay_seconds: float | None = None,
        max_rate_limit_cooldown_seconds: float = 65.0,
        on_progress: EmbeddingProgressCallback | None = None,
    ) -> EmbeddingBackfillSummary:
        """Generate and store embeddings for pending/failed transcript segments."""
        stats = self._repository.get_embedding_stats(
            workspace_id=workspace_id, video_id=video_id
        )
        raw_candidates = self._repository.fetch_segments_needing_embeddings(
            workspace_id=workspace_id,
            video_id=video_id,
            include_failed=include_failed,
            force_reembed=force_reembed,
            limit=limit,
        )
        candidates = self._deduplicate_candidates(
            raw_candidates, force_reembed=force_reembed
        )

        skipped_count = max(0, stats.total_segments - len(candidates))
        total_candidates = len(candidates)

        if total_candidates == 0:
            self._emit_progress(
                on_progress,
                0,
                0,
                "All matching transcript segments already have embeddings.",
            )
            return EmbeddingBackfillSummary(
                total_candidates=0,
                succeeded_count=0,
                failed_count=0,
                skipped_count=skipped_count,
                model=self._embedding_service.model,
                dimension=self._embedding_service.dimension,
            )

        effective_batch = min(
            max(1, batch_size or self._embedding_service.batch_size), 100
        )
        effective_delay = max(
            0.0,
            self._settings.embedding_inter_batch_delay_seconds
            if inter_batch_delay_seconds is None
            else inter_batch_delay_seconds,
        )

        # Filter empty/whitespace segments cleanly before batch API calls
        valid_candidates: list[SegmentForEmbedding] = []
        failed_count = 0
        errors: list[tuple[int, str]] = []

        for seg in candidates:
            if not seg.cleaned_text or not seg.cleaned_text.strip():
                msg = "Segment text is empty; skipped embedding generation."
                self._repository.mark_segment_embeddings_failed(
                    [seg.id],
                    error_message=msg,
                    model=self._embedding_service.model,
                )
                failed_count += 1
                errors.append((seg.id, msg))
            else:
                valid_candidates.append(seg)

        succeeded_count = 0
        processed = failed_count
        pipeline_cooldown_used = False

        for start in range(0, len(valid_candidates), effective_batch):
            batch = valid_candidates[start : start + effective_batch]
            texts = [seg.cleaned_text for seg in batch]
            try:
                batch_result = self._embedding_service.embed_documents(
                    texts, batch_size=effective_batch
                )
                self._persist_batch_success(
                    batch,
                    batch_result.vectors,
                    model=batch_result.model,
                    dimension=batch_result.dimension,
                )
                succeeded_count += len(batch)
                processed += len(batch)
                self._emit_progress(
                    on_progress,
                    processed,
                    total_candidates,
                    f"Embedded {succeeded_count}/{total_candidates} segments...",
                )
            except EmbeddingQuotaExhaustedError as exc:
                add_fail, add_errs, processed = self._halt_remaining_segments(
                    unprocessed=valid_candidates[start:],
                    category="QUOTA_EXHAUSTED",
                    exc=exc,
                    total_candidates=total_candidates,
                    processed=processed,
                    on_progress=on_progress,
                )
                failed_count += add_fail
                errors.extend(add_errs)
                break
            except EmbeddingRateLimitError as exc:
                # Allow at most one bounded pipeline-level cooldown on transient 429 before halting cleanly.
                raw_retry_after = getattr(exc, "retry_after_sec", None)
                cooldown_sec = (
                    min(max_rate_limit_cooldown_seconds, max(0.0, float(raw_retry_after)))
                    if raw_retry_after is not None
                    else min(max_rate_limit_cooldown_seconds, max(effective_delay, 2.0))
                )
                if not pipeline_cooldown_used and max_rate_limit_cooldown_seconds > 0:
                    pipeline_cooldown_used = True
                    logger.warning(
                        "Transient embedding rate limit on batch segment IDs %s; waiting %.2fs once before bounded retry.",
                        [s.id for s in batch[:10]],
                        cooldown_sec,
                    )
                    if cooldown_sec > 0:
                        time.sleep(cooldown_sec)
                    try:
                        retry_result = self._embedding_service.embed_documents(
                            texts, batch_size=max(1, min(effective_batch, 10))
                        )
                        self._persist_batch_success(
                            batch,
                            retry_result.vectors,
                            model=retry_result.model,
                            dimension=retry_result.dimension,
                        )
                        succeeded_count += len(batch)
                        processed += len(batch)
                        self._emit_progress(
                            on_progress,
                            processed,
                            total_candidates,
                            f"Embedded {succeeded_count}/{total_candidates} segments after cooldown...",
                        )
                        continue
                    except EmbeddingQuotaExhaustedError as quota_exc:
                        add_fail, add_errs, processed = self._halt_remaining_segments(
                            unprocessed=valid_candidates[start:],
                            category="QUOTA_EXHAUSTED",
                            exc=quota_exc,
                            total_candidates=total_candidates,
                            processed=processed,
                            on_progress=on_progress,
                        )
                        failed_count += add_fail
                        errors.extend(add_errs)
                        break
                    except EmbeddingRateLimitError as rl_exc:
                        exc = rl_exc

                add_fail, add_errs, processed = self._halt_remaining_segments(
                    unprocessed=valid_candidates[start:],
                    category="TRANSIENT_RATE_LIMIT",
                    exc=exc,
                    total_candidates=total_candidates,
                    processed=processed,
                    on_progress=on_progress,
                )
                failed_count += add_fail
                errors.extend(add_errs)
                break
            except (EmbeddingValidationError, EmbeddingError) as exc:
                logger.warning(
                    "Batch embedding failed for segment IDs %s (%s); isolating individual segments",
                    [s.id for s in batch[:10]],
                    sanitize_error_message(str(exc)),
                )
                b_ok, b_fail, b_errs, halt = self._isolate_batch_failures(batch)
                succeeded_count += b_ok
                failed_count += b_fail
                errors.extend(b_errs)
                processed += b_ok + b_fail
                self._emit_progress(
                    on_progress,
                    processed,
                    total_candidates,
                    f"Processed {processed}/{total_candidates} segments ({b_fail} failed in batch)...",
                )
                if halt:
                    remaining = valid_candidates[start + len(batch) :]
                    if remaining:
                        halt_msg = b_errs[-1][1] if b_errs else sanitize_error_message(str(exc))
                        self._repository.mark_segment_embeddings_failed(
                            [s.id for s in remaining],
                            error_message=halt_msg,
                            model=self._embedding_service.model,
                        )
                        for seg in remaining:
                            failed_count += 1
                            errors.append((seg.id, halt_msg))
                    break

            if effective_delay > 0 and (start + effective_batch) < len(valid_candidates):
                time.sleep(effective_delay)

        return EmbeddingBackfillSummary(
            total_candidates=total_candidates,
            succeeded_count=succeeded_count,
            failed_count=failed_count,
            skipped_count=skipped_count,
            model=self._embedding_service.model,
            dimension=self._embedding_service.dimension,
            errors=errors,
        )
