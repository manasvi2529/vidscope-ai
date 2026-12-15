"""Unit tests proving daily quota exhaustion is distinguished from RPM throttling and never retried."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
from google.genai import errors as genai_errors

from vidscope.answering.llm_client import GeminiStructuredClient
from vidscope.answering.prompts import LLMAnswerPayload
from vidscope.core.config import Settings
from vidscope.core.exceptions import (
    EmbeddingQuotaExhaustedError,
    GenerationQuotaExhaustedError,
    GenerationRateLimitError,
)
from vidscope.core.gemini_retry import (
    RetryableGeminiError,
    extract_retry_after,
    extract_retry_after_display,
    is_hard_quota_exhaustion,
    wait_for_gemini_retry,
)
from vidscope.retrieval.embeddings import GeminiEmbeddingService


def _settings() -> Settings:
    return Settings(
        _env_file=None,
        GOOGLE_API_KEY="AIzaDummyQuotaTestSecret1234567890",
        EMBEDDING_DIMENSION=1536,
    )


def test_quota_classifier_distinguishes_daily_and_long_cooldown_from_rpm_throttle() -> None:
    daily_msg = (
        "You exceeded your current quota, please check your plan and billing details.\n"
        "* Quota exceeded for metric: generativelanguage.googleapis.com/generate_content_free_tier_requests, "
        "limit: 20, model: gemini-3.6-flash, description: Generate content requests per day limit exceeded on Free Tier.\n"
        "Please retry in 21h44m10.317218214s."
    )
    rpm_msg = (
        "You exceeded your current quota, please check your plan and billing details.\n"
        "* Quota exceeded for metric: generativelanguage.googleapis.com/embed_content_free_tier_requests, "
        "limit: 100, model: gemini-embedding-1.0, description: Embed content requests per minute limit exceeded on Free Tier.\n"
        "Please retry in 35.926s."
    )

    assert is_hard_quota_exhaustion(daily_msg) is True
    assert extract_retry_after(daily_msg) == pytest.approx(21 * 3600 + 44 * 60 + 10.317218214)
    assert extract_retry_after_display(daily_msg) == "~21h 44m"

    assert is_hard_quota_exhaustion(rpm_msg) is False
    assert extract_retry_after(rpm_msg) == pytest.approx(35.926)
    assert extract_retry_after_display(rpm_msg) == "~36s"

    assert is_hard_quota_exhaustion("Please retry in 2h0m0s.") is True
    assert is_hard_quota_exhaustion("Quota exceeded: limit: 0") is True
    assert is_hard_quota_exhaustion("Please retry in 5s.") is False


def test_generation_client_never_retries_daily_quota_and_redacts_secrets() -> None:
    calls = 0

    def _daily_quota_error(**_):
        nonlocal calls
        calls += 1
        raise genai_errors.ClientError(
            429,
            {
                "error": {
                    "message": (
                        "You exceeded your current quota for key AIzaDummyQuotaTestSecret1234567890. "
                        "Generate content requests per day limit exceeded on Free Tier. "
                        "Please retry in 21h44m10.3s."
                    ),
                    "status": "RESOURCE_EXHAUSTED",
                }
            },
        )

    client = GeminiStructuredClient(
        settings=_settings(),
        client=SimpleNamespace(models=SimpleNamespace(generate_content=_daily_quota_error)),
    )

    with pytest.raises(GenerationQuotaExhaustedError) as exc_info:
        client.generate_structured(
            "Explain weights.",
            response_model=LLMAnswerPayload,
            system_instruction="Be grounded.",
        )

    assert calls == 1
    assert "AIzaDummyQuotaTestSecret1234567890" not in str(exc_info.value)
    assert "~21h 44m" in (exc_info.value.hint or "")
    assert exc_info.value.__cause__ is not None


def test_generation_client_retries_transient_rpm_rate_limit_then_raises_rate_limit_error() -> None:
    calls = 0

    def _rpm_throttle(**_):
        nonlocal calls
        calls += 1
        raise genai_errors.ClientError(
            429,
            {
                "error": {
                    "message": "Embed/Generate requests per minute limit exceeded on Free Tier. Please retry in 0.01s.",
                    "status": "RESOURCE_EXHAUSTED",
                }
            },
        )

    client = GeminiStructuredClient(
        settings=_settings(),
        client=SimpleNamespace(models=SimpleNamespace(generate_content=_rpm_throttle)),
    )
    client._call_generate.retry.wait = lambda *_: 0

    with pytest.raises(GenerationRateLimitError):
        client.generate_structured(
            "Explain weights.",
            response_model=LLMAnswerPayload,
            system_instruction="Be grounded.",
        )

    assert calls == 3


def test_embedding_client_never_retries_daily_quota_exhaustion() -> None:
    calls = 0

    def _daily_embed_quota(**_):
        nonlocal calls
        calls += 1
        raise genai_errors.ClientError(
            429,
            {
                "error": {
                    "message": (
                        "Embed content requests per day limit exceeded for key "
                        "AIzaDummyQuotaTestSecret1234567890. Please retry in 12h15m0s."
                    ),
                    "status": "RESOURCE_EXHAUSTED",
                }
            },
        )

    emb = GeminiEmbeddingService(
        settings=_settings(),
        client=SimpleNamespace(models=SimpleNamespace(embed_content=_daily_embed_quota)),
    )

    with pytest.raises(EmbeddingQuotaExhaustedError) as exc_info:
        emb.embed_query("weights")

    assert calls == 1
    assert "AIzaDummyQuotaTestSecret1234567890" not in str(exc_info.value)


def test_wait_for_gemini_retry_respects_server_delay_with_jitter() -> None:
    class _FakeOutcome:
        def __init__(self, exc: Exception) -> None:
            self._exc = exc

        def exception(self) -> Exception:
            return self._exc

    retry_state = SimpleNamespace(
        attempt_number=2,
        outcome=_FakeOutcome(
            RetryableGeminiError("RPM limit", rate_limited=True, retry_after_sec=12.0)
        ),
    )
    wait_sec = wait_for_gemini_retry(retry_state)
    assert 12.5 <= wait_sec <= 13.5

    no_hint_state = SimpleNamespace(
        attempt_number=1,
        outcome=_FakeOutcome(RetryableGeminiError("503 unavailable")),
    )
    jittered = wait_for_gemini_retry(no_hint_state)
    assert 1.0 <= jittered <= 8.0


def test_embedding_rate_limit_retries_respect_retry_after_and_expose_delay() -> None:
    calls = 0

    def _rpm_then_ok(**_):
        nonlocal calls
        calls += 1
        if calls == 1:
            raise genai_errors.ClientError(
                429,
                {
                    "error": {
                        "message": "Embed content requests per minute limit exceeded. Please retry in 0.01s.",
                        "status": "RESOURCE_EXHAUSTED",
                    }
                },
            )
        return SimpleNamespace(embeddings=[SimpleNamespace(values=[1.0] + [0.0] * 1535)])

    emb = GeminiEmbeddingService(
        settings=_settings(),
        client=SimpleNamespace(models=SimpleNamespace(embed_content=_rpm_then_ok)),
    )
    emb._call_embed_content.retry.wait = lambda *_: 0

    vec = emb.embed_query("retry after test")
    assert calls == 2
    assert len(vec) == 1536
