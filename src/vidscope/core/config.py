"""Environment-driven application configuration using Pydantic Settings."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic import AliasChoices, Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

from vidscope.core.exceptions import ConfigurationError


def _normalize_sqlalchemy_url(raw_url: str) -> str:
    """Ensure PostgreSQL URLs explicitly use the psycopg v3 SQLAlchemy dialect."""
    cleaned = raw_url.strip()
    if cleaned.startswith("postgresql+psycopg://"):
        return cleaned
    if cleaned.startswith("postgresql://"):
        return "postgresql+psycopg://" + cleaned[len("postgresql://") :]
    if cleaned.startswith("postgres://"):
        return "postgresql+psycopg://" + cleaned[len("postgres://") :]
    return cleaned


class Settings(BaseSettings):
    """Runtime settings loaded from environment variables and optional .env file."""

    model_config = SettingsConfigDict(
        env_file=str(Path.cwd() / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    database_url: SecretStr | None = Field(default=None, alias="DATABASE_URL")
    database_url_unpooled: SecretStr | None = Field(
        default=None, alias="DATABASE_URL_UNPOOLED"
    )
    google_api_key: SecretStr | None = Field(
        default=None,
        validation_alias=AliasChoices("GOOGLE_API_KEY", "GEMINI_API_KEY"),
    )

    log_level: str = Field(default="INFO", alias="LOG_LEVEL")
    youtube_preferred_languages: str = Field(
        default="en,en-US,en-GB", alias="YOUTUBE_PREFERRED_LANGUAGES"
    )
    http_timeout_seconds: float = Field(default=15.0, alias="HTTP_TIMEOUT_SECONDS")
    ytdlp_timeout_seconds: float = Field(default=15.0, alias="YTDLP_TIMEOUT_SECONDS")

    # Day 2: Embedding & Hybrid Search Configuration
    gemini_embedding_model: str = Field(
        default="gemini-embedding-001", alias="GEMINI_EMBEDDING_MODEL"
    )
    embedding_dimension: int = Field(
        default=1536, ge=1, le=2000, alias="EMBEDDING_DIMENSION"
    )
    embedding_batch_size: int = Field(
        default=20, ge=1, le=100, alias="EMBEDDING_BATCH_SIZE"
    )
    embedding_inter_batch_delay_seconds: float = Field(
        default=1.0,
        ge=0.0,
        le=30.0,
        alias="EMBEDDING_INTER_BATCH_DELAY_SECONDS",
    )
    fts_language_config: str = Field(default="simple", alias="FTS_LANGUAGE_CONFIG")
    search_rrf_k: int = Field(default=60, ge=1, alias="SEARCH_RRF_K")
    search_default_limit: int = Field(
        default=10, ge=1, le=100, alias="SEARCH_DEFAULT_LIMIT"
    )

    # Day 3: Evidence-Grounded Q&A, Sufficiency & Multi-Video Intelligence
    gemini_generation_model: str = Field(
        default="gemini-3.5-flash", alias="GEMINI_GENERATION_MODEL"
    )
    qa_temperature: float = Field(default=0.0, ge=0.0, le=1.0, alias="QA_TEMPERATURE")
    qa_max_evidence_segments: int = Field(
        default=12, ge=1, le=30, alias="QA_MAX_EVIDENCE_SEGMENTS"
    )
    qa_max_context_chars: int = Field(
        default=12000, ge=1000, le=50000, alias="QA_MAX_CONTEXT_CHARS"
    )
    sufficiency_min_semantic_score: float = Field(
        default=0.64, ge=0.0, le=1.0, alias="SUFFICIENCY_MIN_SEMANTIC_SCORE"
    )
    sufficiency_moderate_semantic_score: float = Field(
        default=0.68, ge=0.0, le=1.0, alias="SUFFICIENCY_MODERATE_SEMANTIC_SCORE"
    )
    sufficiency_strong_semantic_score: float = Field(
        default=0.74, ge=0.0, le=1.0, alias="SUFFICIENCY_STRONG_SEMANTIC_SCORE"
    )

    # Day 4: Knowledge Graph & Research Reports
    kg_extraction_batch_segments: int = Field(
        default=12, ge=1, le=30, alias="KG_EXTRACTION_BATCH_SEGMENTS"
    )
    kg_max_segments_per_run: int = Field(
        default=48, ge=1, le=500, alias="KG_MAX_SEGMENTS_PER_RUN"
    )
    kg_max_traversal_depth: int = Field(
        default=3, ge=1, le=5, alias="KG_MAX_TRAVERSAL_DEPTH"
    )
    report_max_evidence_segments: int = Field(
        default=16, ge=2, le=40, alias="REPORT_MAX_EVIDENCE_SEGMENTS"
    )

    @property
    def preferred_language_list(self) -> tuple[str, ...]:
        """Return ordered tuple of non-empty preferred language codes."""
        langs = [
            item.strip()
            for item in self.youtube_preferred_languages.split(",")
            if item.strip()
        ]
        return tuple(langs) if langs else ("en", "en-US", "en-GB")

    def get_google_api_key(self) -> str:
        """Resolve configured Gemini/Google API key or raise ConfigurationError."""
        if self.google_api_key is None or not self.google_api_key.get_secret_value().strip():
            raise ConfigurationError(
                "Gemini API key is not configured.",
                hint="Set GOOGLE_API_KEY in .env before generating embeddings or running semantic search.",
            )
        return self.google_api_key.get_secret_value().strip()

    def get_sqlalchemy_url(self, *, unpooled: bool = False) -> str:
        """Resolve SQLAlchemy connection URL without exposing credentials in errors."""
        chosen = (
            self.database_url_unpooled or self.database_url
            if unpooled
            else self.database_url or self.database_url_unpooled
        )
        if chosen is None or not chosen.get_secret_value().strip():
            raise ConfigurationError(
                "Database connection string is not configured.",
                hint="Set DATABASE_URL (and optionally DATABASE_URL_UNPOOLED) in .env.",
            )
        return _normalize_sqlalchemy_url(chosen.get_secret_value())


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached Settings instance."""
    return Settings()
