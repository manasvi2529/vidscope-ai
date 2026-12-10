"""Resumable transcript segment embedding pipeline."""

from __future__ import annotations

from collections.abc import Callable
from datetime import datetime, timezone
from typing import TYPE_CHECKING

from vidscope.core.config import Settings, get_settings
from vidscope.core.exceptions import (
    EmbeddingError,
    EmbeddingQuotaExhaustedError,
    EmbeddingRateLimitError,
    EmbeddingValidationError,
    sanitize_error_message,
)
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
            except (EmbeddingQuotaExhaustedError, EmbeddingRateLimitError) as exc:
                safe_msg = sanitize_error_message(str(exc))
                remaining_ids = [s.id for s in batch[idx:]]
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
                safe_msg = sanitize_error_message(str(exc))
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
        on_progress: EmbeddingProgressCallback | None = None,
    ) -> EmbeddingBackfillSummary:
        """Generate and store embeddings for pending/failed transcript segments."""
        stats = self._repository.get_embedding_stats(
            workspace_id=workspace_id, video_id=video_id
        )
        candidates = self._repository.fetch_segments_needing_embeddings(
            workspace_id=workspace_id,
            video_id=video_id,
            include_failed=include_failed,
            force_reembed=force_reembed,
            limit=limit,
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
            except (EmbeddingQuotaExhaustedError, EmbeddingRateLimitError) as exc:
                safe_msg = sanitize_error_message(str(exc))
                logger.warning("Stopping embedding batch due to quota/rate limit: %s", safe_msg)
                unprocessed = valid_candidates[start:]
                self._repository.mark_segment_embeddings_failed(
                    [s.id for s in unprocessed],
                    error_message=safe_msg,
                    model=self._embedding_service.model,
                )
                for seg in unprocessed:
                    failed_count += 1
                    errors.append((seg.id, safe_msg))
                processed += len(unprocessed)
                self._emit_progress(
                    on_progress,
                    processed,
                    total_candidates,
                    f"Paused embedding run: {safe_msg}",
                )
                break
            except (EmbeddingValidationError, EmbeddingError) as exc:
                logger.warning(
                    "Batch embedding failed (%s); isolating individual segments", exc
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
                        halt_msg = b_errs[-1][1] if b_errs else str(exc)
                        self._repository.mark_segment_embeddings_failed(
                            [s.id for s in remaining],
                            error_message=halt_msg,
                            model=self._embedding_service.model,
                        )
                        for seg in remaining:
                            failed_count += 1
                            errors.append((seg.id, halt_msg))
                    break

        return EmbeddingBackfillSummary(
            total_candidates=total_candidates,
            succeeded_count=succeeded_count,
            failed_count=failed_count,
            skipped_count=skipped_count,
            model=self._embedding_service.model,
            dimension=self._embedding_service.dimension,
            errors=errors,
        )
