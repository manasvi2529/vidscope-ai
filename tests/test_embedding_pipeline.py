"""Unit tests for TranscriptEmbeddingPipeline resumability, deduplication, and partial failures."""

from __future__ import annotations

from dataclasses import dataclass

from vidscope.core.config import Settings
from vidscope.core.exceptions import EmbeddingQuotaExhaustedError, EmbeddingValidationError
from vidscope.db.repository import (
    SegmentEmbeddingUpdate,
    SegmentForEmbedding,
    WorkspaceEmbeddingStats,
)
from vidscope.retrieval.embedding_pipeline import TranscriptEmbeddingPipeline
from vidscope.retrieval.models import EmbeddingBatchResult


@dataclass
class _StoredSeg:
    id: int
    video_id: str
    seq_idx: int
    cleaned_text: str
    embedding_status: str = "pending"
    embedding: list[float] | None = None
    embedding_error: str | None = None
    embedding_model: str | None = None
    embedding_dim: int | None = None


class _FakeEmbeddingRepo:
    def __init__(self, segments: list[_StoredSeg]) -> None:
        self.segments = {s.id: s for s in segments}

    def get_embedding_stats(self, *, workspace_id=None, video_id=None) -> WorkspaceEmbeddingStats:
        items = list(self.segments.values())
        return WorkspaceEmbeddingStats(
            total_segments=len(items),
            completed_segments=sum(1 for s in items if s.embedding_status == "completed"),
            pending_segments=sum(1 for s in items if s.embedding_status == "pending"),
            failed_segments=sum(1 for s in items if s.embedding_status == "failed"),
        )

    def fetch_segments_needing_embeddings(
        self,
        *,
        workspace_id=None,
        video_id=None,
        include_failed=True,
        force_reembed=False,
        limit=None,
    ) -> list[SegmentForEmbedding]:
        out = []
        for s in sorted(self.segments.values(), key=lambda x: (x.video_id, x.seq_idx)):
            if force_reembed or s.embedding is None or s.embedding_status == "pending" or (
                include_failed and s.embedding_status == "failed"
            ):
                out.append(
                    SegmentForEmbedding(
                        id=s.id,
                        video_id=s.video_id,
                        seq_idx=s.seq_idx,
                        cleaned_text=s.cleaned_text,
                        embedding_status=s.embedding_status,
                    )
                )
        return out[:limit] if limit is not None else out

    def save_segment_embeddings(self, updates: list[SegmentEmbeddingUpdate]) -> int:
        for item in updates:
            row = self.segments[item.segment_id]
            row.embedding = item.embedding
            row.embedding_model = item.model
            row.embedding_dim = item.dimension
            row.embedding_status = "completed"
            row.embedding_error = None
        return len(updates)

    def mark_segment_embeddings_failed(
        self, segment_ids: list[int], *, error_message: str, model: str | None = None
    ) -> int:
        for sid in segment_ids:
            row = self.segments[sid]
            row.embedding_status = "failed"
            row.embedding_error = error_message
            row.embedding_model = model
        return len(segment_ids)


class _StubEmbeddingService:
    model = "gemini-embedding-001"
    dimension = 1536
    batch_size = 3

    def __init__(self, fn) -> None:
        self._fn = fn
        self.calls: list[list[str]] = []

    def embed_documents(self, texts, *, batch_size=None) -> EmbeddingBatchResult:
        self.calls.append(list(texts))
        vecs = self._fn(list(texts))
        return EmbeddingBatchResult(vectors=vecs, model=self.model, dimension=self.dimension)


def test_pipeline_skips_already_embedded_segments() -> None:
    repo = _FakeEmbeddingRepo(
        [
            _StoredSeg(
                id=1,
                video_id="v1",
                seq_idx=0,
                cleaned_text="Already done",
                embedding_status="completed",
                embedding=[1.0] + [0.0] * 1535,
            ),
            _StoredSeg(id=2, video_id="v1", seq_idx=1, cleaned_text="Needs embedding"),
        ]
    )
    svc = _StubEmbeddingService(lambda texts: [[1.0] + [0.0] * 1535 for _ in texts])
    pipeline = TranscriptEmbeddingPipeline(repo, svc, Settings(_env_file=None))

    summary = pipeline.run()
    assert summary.total_candidates == 1
    assert summary.succeeded_count == 1
    assert summary.skipped_count == 1
    assert svc.calls == [["Needs embedding"]]
    assert repo.segments[2].cleaned_text == "Needs embedding"

    # Second run skips everything (zero duplicate API calls)
    summary2 = pipeline.run()
    assert summary2.total_candidates == 0
    assert len(svc.calls) == 1


def test_pipeline_handles_partial_batch_failure_and_preserves_good_segments() -> None:
    repo = _FakeEmbeddingRepo(
        [
            _StoredSeg(id=1, video_id="v1", seq_idx=0, cleaned_text="Good A"),
            _StoredSeg(id=2, video_id="v1", seq_idx=1, cleaned_text="POISON_INPUT"),
            _StoredSeg(id=3, video_id="v1", seq_idx=2, cleaned_text="Good B"),
        ]
    )

    def _fn(texts: list[str]):
        if "POISON_INPUT" in texts:
            raise EmbeddingValidationError("Invalid segment payload")
        return [[1.0] + [0.0] * 1535 for _ in texts]

    svc = _StubEmbeddingService(_fn)
    pipeline = TranscriptEmbeddingPipeline(repo, svc, Settings(_env_file=None))

    summary = pipeline.run(batch_size=3)
    assert summary.succeeded_count == 2
    assert summary.failed_count == 1
    assert repo.segments[1].embedding_status == "completed"
    assert repo.segments[2].embedding_status == "failed"
    assert "Invalid segment payload" in (repo.segments[2].embedding_error or "")
    assert repo.segments[3].embedding_status == "completed"


def test_pipeline_quota_halt_is_resumable_and_retries_failed_segments() -> None:
    repo = _FakeEmbeddingRepo(
        [
            _StoredSeg(id=1, video_id="v1", seq_idx=0, cleaned_text="Batch 1"),
            _StoredSeg(id=2, video_id="v1", seq_idx=1, cleaned_text="Batch 2"),
        ]
    )
    should_exhaust = True

    def _fn(texts: list[str]):
        if should_exhaust and "Batch 2" in texts:
            raise EmbeddingQuotaExhaustedError("Quota exceeded for AIzaFakeSecret1234567890")
        return [[1.0] + [0.0] * 1535 for _ in texts]

    svc = _StubEmbeddingService(_fn)
    pipeline = TranscriptEmbeddingPipeline(repo, svc, Settings(_env_file=None))

    s1 = pipeline.run(batch_size=1)
    assert s1.succeeded_count == 1
    assert s1.failed_count == 1
    assert repo.segments[1].embedding_status == "completed"
    assert repo.segments[2].embedding_status == "failed"
    assert "AIzaFakeSecret" not in (repo.segments[2].embedding_error or "")

    # Resume after quota recovers -> only failed segment 2 is retried
    should_exhaust = False
    s2 = pipeline.run(batch_size=1, include_failed=True)
    assert s2.total_candidates == 1
    assert s2.succeeded_count == 1
    assert repo.segments[2].embedding_status == "completed"
    assert repo.segments[2].embedding_error is None
