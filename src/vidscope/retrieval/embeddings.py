"""Gemini embedding service using the official google-genai SDK."""

from __future__ import annotations

import math
import threading
from collections import OrderedDict
from collections.abc import Sequence
from typing import Any

import httpx
from google import genai
from google.genai import errors as genai_errors
from google.genai import types as genai_types
from tenacity import retry, retry_if_exception_type, stop_after_attempt

from vidscope.core.config import Settings, get_settings
from vidscope.core.exceptions import (
    EmbeddingError,
    EmbeddingQuotaExhaustedError,
    EmbeddingRateLimitError,
    EmbeddingValidationError,
    sanitize_error_message,
)
from vidscope.core.gemini_retry import (
    RetryableGeminiError,
    extract_retry_after,
    extract_retry_after_display,
    is_hard_quota_exhaustion,
    wait_for_gemini_retry,
)
from vidscope.core.logging import get_logger
from vidscope.retrieval.models import EmbeddingBatchResult

logger = get_logger("retrieval.embeddings")

_MAX_GEMINI_EMBED_BATCH = 100
_DOCUMENT_TASK_TYPE = "RETRIEVAL_DOCUMENT"
_QUERY_TASK_TYPE = "RETRIEVAL_QUERY"


def l2_normalize_and_validate(
    values: Sequence[float],
    expected_dimension: int,
) -> list[float]:
    """Validate finite values, length, and non-zero norm, then return L2-normalized vector."""
    if len(values) != expected_dimension:
        raise EmbeddingValidationError(
            f"Expected embedding dimension {expected_dimension}, received {len(values)}."
        )

    floats = [float(v) for v in values]
    if any(not math.isfinite(v) for v in floats):
        raise EmbeddingValidationError(
            "Embedding vector contains non-finite values (NaN or Inf)."
        )

    norm = math.sqrt(sum(v * v for v in floats))
    if not math.isfinite(norm) or norm <= 0.0:
        raise EmbeddingValidationError("Embedding vector has zero or invalid L2 norm.")

    return [v / norm for v in floats]


class GeminiEmbeddingService:
    """Modular Gemini embedding generator with validation, L2 normalization, and retries."""

    def __init__(
        self,
        settings: Settings | None = None,
        *,
        client: Any | None = None,
        query_cache_maxsize: int = 128,
    ) -> None:
        self._settings = settings or get_settings()
        self._model = self._settings.gemini_embedding_model
        self._dimension = self._settings.embedding_dimension
        self._batch_size = min(
            max(1, self._settings.embedding_batch_size), _MAX_GEMINI_EMBED_BATCH
        )
        self._query_cache_maxsize = max(0, int(query_cache_maxsize))
        self._query_cache: OrderedDict[tuple[str, int, str], tuple[float, ...]] = OrderedDict()
        self._query_cache_lock = threading.Lock()
        self._query_cache_hits = 0
        self._query_cache_misses = 0
        self._api_key_secret: str | None = None
        if client is not None:
            self._client = client
        else:
            api_key = self._settings.get_google_api_key()
            self._api_key_secret = api_key
            self._client = genai.Client(api_key=api_key)

    @property
    def model(self) -> str:
        """Configured Gemini embedding model identifier."""
        return self._model

    @property
    def dimension(self) -> int:
        """Configured embedding vector dimensionality."""
        return self._dimension

    @property
    def batch_size(self) -> int:
        """Configured document embedding batch size (capped at 100)."""
        return self._batch_size

    def _sanitize(self, message: str) -> str:
        return sanitize_error_message(message, self._api_key_secret)

    @retry(
        reraise=True,
        stop=stop_after_attempt(4),
        wait=wait_for_gemini_retry,
        retry=retry_if_exception_type(RetryableGeminiError),
    )
    def _call_embed_content(
        self,
        contents: list[str] | str,
        *,
        task_type: str,
    ) -> Any:
        """Invoke google-genai embed_content with controlled retry & error classification."""
        config = genai_types.EmbedContentConfig(
            task_type=task_type,
            output_dimensionality=self._dimension,
        )
        try:
            return self._client.models.embed_content(
                model=self._model,
                contents=contents,
                config=config,
            )
        except genai_errors.APIError as exc:
            code = getattr(exc, "code", None)
            status = getattr(exc, "status", "") or ""
            raw_msg = getattr(exc, "message", None) or str(exc)
            safe_msg = self._sanitize(raw_msg)

            if code == 429 or str(status).upper() == "RESOURCE_EXHAUSTED":
                if is_hard_quota_exhaustion(safe_msg):
                    window = extract_retry_after_display(safe_msg)
                    reset_note = f" Expected quota reset window: {window}." if window else ""
                    raise EmbeddingQuotaExhaustedError(
                        f"Gemini embedding quota exhausted: {safe_msg}",
                        hint=(
                            f"Check Google AI Studio / Cloud billing and quota limits before retrying.{reset_note}"
                        ),
                    ) from exc
                retry_delay = extract_retry_after(safe_msg)
                logger.warning(
                    "Gemini embedding rate limit (429); retrying (delay=%ss): %s",
                    retry_delay,
                    safe_msg,
                )
                raise RetryableGeminiError(
                    f"Rate limited by Gemini embedding API (429): {safe_msg}",
                    rate_limited=True,
                    retry_after_sec=retry_delay,
                ) from exc

            if isinstance(code, int) and code >= 500:
                logger.warning(
                    "Transient Gemini embedding server error (%s); retrying: %s",
                    code,
                    safe_msg,
                )
                raise RetryableGeminiError(
                    f"Gemini embedding server error ({code}): {safe_msg}"
                ) from exc

            raise EmbeddingError(
                f"Gemini embedding request failed ({code}): {safe_msg}"
            ) from exc
        except (httpx.TimeoutException, httpx.TransportError, TimeoutError, ConnectionError) as exc:
            safe_msg = self._sanitize(str(exc))
            logger.warning("Transient network error calling Gemini embeddings: %s", safe_msg)
            raise RetryableGeminiError(
                f"Network error calling Gemini embedding API: {safe_msg}"
            ) from exc
        except EmbeddingError:
            raise
        except Exception as exc:
            safe_msg = self._sanitize(str(exc))
            raise EmbeddingError(
                f"Unexpected embedding error ({type(exc).__name__}): {safe_msg}"
            ) from exc

    def _invoke_and_validate(
        self,
        texts: list[str],
        *,
        task_type: str,
    ) -> list[list[float]]:
        """Call embedding API and normalize/validate returned vectors."""
        try:
            response = self._call_embed_content(texts, task_type=task_type)
        except RetryableGeminiError as exc:
            if exc.rate_limited:
                raise EmbeddingRateLimitError(
                    str(exc),
                    hint="Reduce batch size or wait briefly before resuming embedding generation.",
                    retry_after_sec=exc.retry_after_sec,
                ) from exc
            raise EmbeddingError(str(exc)) from exc

        embeddings = getattr(response, "embeddings", None)
        if embeddings is None or len(embeddings) != len(texts):
            received = len(embeddings) if embeddings is not None else 0
            raise EmbeddingValidationError(
                f"Embedding response count mismatch: expected {len(texts)}, received {received}."
            )

        return [
            l2_normalize_and_validate(
                getattr(item, "values", []),
                self._dimension,
            )
            for item in embeddings
        ]

    def embed_documents(
        self,
        texts: Sequence[str],
        *,
        batch_size: int | None = None,
    ) -> EmbeddingBatchResult:
        """Embed document texts in bounded batches using RETRIEVAL_DOCUMENT."""
        if not texts:
            return EmbeddingBatchResult(
                vectors=[], model=self._model, dimension=self._dimension
            )

        cleaned_inputs: list[str] = []
        for idx, text in enumerate(texts):
            if not isinstance(text, str) or not text.strip():
                raise EmbeddingValidationError(
                    f"Cannot embed empty or whitespace-only document text at index {idx}."
                )
            cleaned_inputs.append(text.strip())

        effective_batch = min(
            max(1, batch_size or self._batch_size), _MAX_GEMINI_EMBED_BATCH
        )
        all_vectors: list[list[float]] = []
        for start in range(0, len(cleaned_inputs), effective_batch):
            batch = cleaned_inputs[start : start + effective_batch]
            all_vectors.extend(
                self._invoke_and_validate(batch, task_type=_DOCUMENT_TASK_TYPE)
            )

        return EmbeddingBatchResult(
            vectors=all_vectors,
            model=self._model,
            dimension=self._dimension,
        )

    def clear_query_cache(self) -> None:
        """Clear all cached query embedding vectors."""
        with self._query_cache_lock:
            self._query_cache.clear()
            self._query_cache_hits = 0
            self._query_cache_misses = 0

    def query_cache_stats(self) -> dict[str, int]:
        """Return bounded LRU cache telemetry (size, maxsize, hits, misses)."""
        with self._query_cache_lock:
            return {
                "size": len(self._query_cache),
                "maxsize": self._query_cache_maxsize,
                "hits": self._query_cache_hits,
                "misses": self._query_cache_misses,
            }

    def embed_query(self, query_text: str, *, use_cache: bool = True) -> list[float]:
        """Embed a single search query using RETRIEVAL_QUERY with safe LRU caching."""
        if not isinstance(query_text, str) or not query_text.strip():
            raise EmbeddingValidationError(
                "Search query cannot be empty when generating a query embedding."
            )

        cleaned = query_text.strip()
        cache_key = (self._model, self._dimension, cleaned)
        if use_cache and self._query_cache_maxsize > 0:
            with self._query_cache_lock:
                cached = self._query_cache.get(cache_key)
                if cached is not None:
                    self._query_cache.move_to_end(cache_key)
                    self._query_cache_hits += 1
                    return list(cached)
                self._query_cache_misses += 1

        vectors = self._invoke_and_validate(
            [cleaned], task_type=_QUERY_TASK_TYPE
        )
        vector = vectors[0]
        if use_cache and self._query_cache_maxsize > 0:
            with self._query_cache_lock:
                self._query_cache[cache_key] = tuple(vector)
                self._query_cache.move_to_end(cache_key)
                while len(self._query_cache) > self._query_cache_maxsize:
                    self._query_cache.popitem(last=False)
        return vector
