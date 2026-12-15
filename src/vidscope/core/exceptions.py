"""Typed domain exceptions and secret-safe sanitization for VIDSCOPE AI."""

from __future__ import annotations

import re

_GOOGLE_KEY_RE = re.compile(r"AIza[0-9A-Za-z_-]{20,}")
_PG_URI_CRED_RE = re.compile(r"(postgres(?:ql)?(?:\+\w+)?://[^:\s]+:)([^@\s]+)(@)")


def sanitize_error_message(message: str, *secrets: str | None) -> str:
    """Redact API keys, database passwords, and explicit secret values from error text."""
    cleaned = message
    for secret in secrets:
        if secret and len(secret) >= 4:
            cleaned = cleaned.replace(secret, "[REDACTED]")
    cleaned = _GOOGLE_KEY_RE.sub("[REDACTED_API_KEY]", cleaned)
    cleaned = _PG_URI_CRED_RE.sub(r"\1[REDACTED]\3", cleaned)
    return cleaned


class VidScopeError(Exception):
    """Base domain error with optional user-facing remediation guidance."""

    def __init__(self, message: str, *, hint: str | None = None) -> None:
        super().__init__(message)
        self.message = message
        self.hint = hint

    def __str__(self) -> str:
        if self.hint:
            return f"{self.message} ({self.hint})"
        return self.message


class ConfigurationError(VidScopeError):
    """Raised when required environment settings are missing or invalid."""


class InvalidYouTubeURLError(VidScopeError):
    """Raised when an input URL is not a valid supported YouTube video URL."""


class VideoUnavailableError(VidScopeError):
    """Raised when a YouTube video does not exist, was removed, or is unavailable."""


class VideoAccessRestrictedError(VidScopeError):
    """Raised when YouTube restricts access (private, age-gated, rate-limited, or blocked)."""


class TranscriptUnavailableError(VidScopeError):
    """Raised when no accessible captions or transcript track can be retrieved."""


class TranscriptParseError(VidScopeError):
    """Raised when an uploaded fallback transcript file cannot be parsed."""


class StorageError(VidScopeError):
    """Raised when persisting or querying records in PostgreSQL fails."""


class EmbeddingError(VidScopeError):
    """Raised when generating or validating vector embeddings fails."""


class EmbeddingValidationError(EmbeddingError):
    """Raised when embedding inputs or returned vectors fail validation checks."""


class EmbeddingRateLimitError(EmbeddingError):
    """Raised when the embedding API rate-limits requests after retries."""

    def __init__(
        self,
        message: str,
        *,
        hint: str | None = None,
        retry_after_sec: float | None = None,
    ) -> None:
        super().__init__(message, hint=hint)
        self.retry_after_sec = retry_after_sec


class EmbeddingQuotaExhaustedError(EmbeddingError):
    """Raised when the embedding API account or project quota is exhausted."""


class SearchError(VidScopeError):
    """Raised when semantic, keyword, or hybrid retrieval fails."""


class GenerationError(VidScopeError):
    """Raised when Gemini structured generation fails."""


class GenerationRateLimitError(GenerationError):
    """Raised when Gemini generation hits transient rate limits (RPM/TPM)."""


class GenerationQuotaExhaustedError(GenerationError):
    """Raised when Gemini generation daily or account quota is exhausted."""


class GenerationSchemaError(GenerationError):
    """Raised when Gemini returns invalid JSON or fails schema validation."""


class CitationValidationError(VidScopeError):
    """Raised when a citation references an unknown, mismatched, or cross-workspace source."""


class KnowledgeGraphError(VidScopeError):
    """Raised when knowledge extraction, resolution, or graph querying fails."""
