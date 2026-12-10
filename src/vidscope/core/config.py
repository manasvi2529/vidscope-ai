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
        default=50, ge=1, le=100, alias="EMBEDDING_BATCH_SIZE"
    )
    fts_language_config: str = Field(default="simple", alias="FTS_LANGUAGE_CONFIG")
    search_rrf_k: int = Field(default=60, ge=1, alias="SEARCH_RRF_K")
    search_default_limit: int = Field(
        default=10, ge=1, le=100, alias="SEARCH_DEFAULT_LIMIT"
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
