"""Typed domain exceptions for VIDSCOPE AI."""

from __future__ import annotations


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
