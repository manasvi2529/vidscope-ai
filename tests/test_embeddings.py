"""Unit tests for GeminiEmbeddingService validation, L2 normalization, batching, and retries."""

from __future__ import annotations

import math
from types import SimpleNamespace

import pytest
from google.genai import errors as genai_errors

from vidscope.core.config import Settings
from vidscope.core.exceptions import (
    ConfigurationError,
    EmbeddingError,
    EmbeddingQuotaExhaustedError,
    EmbeddingRateLimitError,
    EmbeddingValidationError,
)
from vidscope.retrieval.embeddings import (
    GeminiEmbeddingService,
    l2_normalize_and_validate,
)


def _settings_with_key() -> Settings:
    return Settings(
        _env_file=None,
        GOOGLE_API_KEY="AIzaDummyTestKey12345678901234567890",
        EMBEDDING_DIMENSION=1536,
        EMBEDDING_BATCH_SIZE=2,
    )


def _make_fake_client(handler):
    class _FakeModels:
        def embed_content(self, *, model, contents, config):
            return handler(model=model, contents=contents, config=config)

    return SimpleNamespace(models=_FakeModels())


def test_l2_normalize_and_validate_checks_dim_finite_and_zero_norm() -> None:
    vec = l2_normalize_and_validate([3.0, 4.0] + [0.0] * 1534, 1536)
    assert len(vec) == 1536
    assert math.isclose(sum(v * v for v in vec), 1.0, rel_tol=1e-6)
    assert math.isclose(vec[0], 0.6, rel_tol=1e-6)
    assert math.isclose(vec[1], 0.8, rel_tol=1e-6)

    with pytest.raises(EmbeddingValidationError):
        l2_normalize_and_validate([1.0, 2.0], 1536)

    with pytest.raises(EmbeddingValidationError):
        l2_normalize_and_validate([0.0] * 1536, 1536)

    with pytest.raises(EmbeddingValidationError):
        l2_normalize_and_validate([float("nan")] + [1.0] * 1535, 1536)


def test_embed_documents_and_query_use_task_types_batching_and_normalize() -> None:
    recorded_calls: list[dict] = []

    def _handler(*, model, contents, config):
        recorded_calls.append(
            {
                "model": model,
                "contents": contents,
                "task_type": config.task_type,
                "dim": config.output_dimensionality,
            }
        )
        items = contents if isinstance(contents, list) else [contents]
        return SimpleNamespace(
            embeddings=[
                SimpleNamespace(values=[2.0] + [0.0] * 1535) for _ in items
            ]
        )

    service = GeminiEmbeddingService(
        settings=_settings_with_key(),
        client=_make_fake_client(_handler),
    )

    batch_result = service.embed_documents(["seg one", "seg two", "seg three"])
    assert batch_result.model == "gemini-embedding-001"
    assert batch_result.dimension == 1536
    assert len(batch_result.vectors) == 3
    assert math.isclose(batch_result.vectors[0][0], 1.0, rel_tol=1e-6)
    assert len(recorded_calls) == 2
    assert all(c["task_type"] == "RETRIEVAL_DOCUMENT" for c in recorded_calls)
    assert [len(c["contents"]) for c in recorded_calls] == [2, 1]

    query_vec = service.embed_query("how do neural networks work?")
    assert len(query_vec) == 1536
    assert math.isclose(query_vec[0], 1.0, rel_tol=1e-6)
    assert recorded_calls[-1]["task_type"] == "RETRIEVAL_QUERY"
    assert recorded_calls[-1]["dim"] == 1536


def test_embed_empty_inputs_and_missing_api_key() -> None:
    with pytest.raises(ConfigurationError):
        GeminiEmbeddingService(settings=Settings(_env_file=None))

    service = GeminiEmbeddingService(
        settings=_settings_with_key(),
        client=_make_fake_client(lambda **_: None),
    )
    empty_batch = service.embed_documents([])
    assert empty_batch.vectors == []

    with pytest.raises(EmbeddingValidationError):
        service.embed_documents(["valid text", "   "])

    with pytest.raises(EmbeddingValidationError):
        service.embed_query("   ")


def test_embed_retries_transient_server_error_then_succeeds() -> None:
    calls = 0

    def _flaky_handler(*, model, contents, config):
        nonlocal calls
        calls += 1
        if calls < 2:
            raise genai_errors.ServerError(
                503, {"error": {"message": "Service temporarily unavailable", "status": "UNAVAILABLE"}}
            )
        return SimpleNamespace(
            embeddings=[SimpleNamespace(values=[1.0] + [0.0] * 1535)]
        )

    service = GeminiEmbeddingService(
        settings=_settings_with_key(),
        client=_make_fake_client(_flaky_handler),
    )
    service._call_embed_content.retry.wait = lambda *_: 0  # avoid test sleep

    vec = service.embed_query("retry test")
    assert calls == 2
    assert len(vec) == 1536


def test_embed_quota_exhaustion_and_rate_limit_and_secret_redaction() -> None:
    def _quota_handler(**_):
        raise genai_errors.ClientError(
            429,
            {
                "error": {
                    "message": "Quota exceeded: limit: 0 for key AIzaDummyTestKey12345678901234567890",
                    "status": "RESOURCE_EXHAUSTED",
                }
            },
        )

    service_quota = GeminiEmbeddingService(
        settings=_settings_with_key(),
        client=_make_fake_client(_quota_handler),
    )
    with pytest.raises(EmbeddingQuotaExhaustedError) as q_exc:
        service_quota.embed_query("test quota")
    assert "AIzaDummyTestKey" not in str(q_exc.value)

    def _rate_limit_handler(**_):
        raise genai_errors.ClientError(
            429,
            {
                "error": {
                    "message": "You exceeded your current quota, please check your plan and billing details. Embed content requests per minute limit exceeded on Free Tier. Please retry in 0.01s.",
                    "status": "RESOURCE_EXHAUSTED",
                }
            },
        )

    service_rl = GeminiEmbeddingService(
        settings=_settings_with_key(),
        client=_make_fake_client(_rate_limit_handler),
    )
    service_rl._call_embed_content.retry.wait = lambda *_: 0
    with pytest.raises(EmbeddingRateLimitError):
        service_rl.embed_query("test rate limit")

    def _bad_client_handler(**_):
        raise genai_errors.ClientError(
            400,
            {"error": {"message": "Invalid argument for key AIzaDummyTestKey12345678901234567890", "status": "INVALID_ARGUMENT"}},
        )

    service_bad = GeminiEmbeddingService(
        settings=_settings_with_key(),
        client=_make_fake_client(_bad_client_handler),
    )
    with pytest.raises(EmbeddingError) as bad_exc:
        service_bad.embed_query("bad")
    assert "AIzaDummyTestKey" not in str(bad_exc.value)
