"""Structured Gemini generation client with schema validation, retries, and secret safety."""

from __future__ import annotations

from typing import Any, TypeVar

import httpx
from google import genai
from google.genai import errors as genai_errors
from google.genai import types as genai_types
from pydantic import BaseModel, ValidationError
from tenacity import retry, retry_if_exception_type, stop_after_attempt

from vidscope.core.config import Settings, get_settings
from vidscope.core.exceptions import (
    GenerationError,
    GenerationQuotaExhaustedError,
    GenerationRateLimitError,
    GenerationSchemaError,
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

logger = get_logger("answering.llm_client")

T = TypeVar("T", bound=BaseModel)


class GeminiStructuredClient:
    """Executes structured JSON generation calls using google-genai."""

    def __init__(
        self,
        settings: Settings | None = None,
        *,
        client: Any | None = None,
    ) -> None:
        self._settings = settings or get_settings()
        self._model = self._settings.gemini_generation_model
        self._default_temperature = self._settings.qa_temperature
        self._api_key_secret: str | None = None

        if client is not None:
            self._client = client
        else:
            api_key = self._settings.get_google_api_key()
            self._api_key_secret = api_key
            self._client = genai.Client(api_key=api_key)

    @property
    def model(self) -> str:
        """Configured Gemini generation model ID."""
        return self._model

    def _sanitize(self, message: str) -> str:
        return sanitize_error_message(message, self._api_key_secret)

    @retry(
        reraise=True,
        stop=stop_after_attempt(3),
        wait=wait_for_gemini_retry,
        retry=retry_if_exception_type(RetryableGeminiError),
    )
    def _call_generate(
        self,
        *,
        prompt: str,
        system_instruction: str,
        response_model: type[BaseModel],
        temperature: float,
    ) -> Any:
        config = genai_types.GenerateContentConfig(
            system_instruction=system_instruction,
            temperature=temperature,
            response_mime_type="application/json",
            response_schema=response_model,
        )
        try:
            return self._client.models.generate_content(
                model=self._model,
                contents=prompt,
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
                    reset_note = (
                        f" Expected quota reset window: {window}." if window else ""
                    )
                    logger.warning(
                        "Gemini daily/hard quota exhausted; aborting without retries: %s",
                        safe_msg,
                    )
                    raise GenerationQuotaExhaustedError(
                        f"Gemini daily/account generation quota exhausted: {safe_msg}",
                        hint=(
                            f"Daily or account quota is exhausted.{reset_note} "
                            "All retrieved transcript segments remain preserved in the Evidence Inspector. "
                            "Retry after quota resets or configure an API key/billing tier with active quota."
                        ),
                    ) from exc
                delay = extract_retry_after(safe_msg)
                logger.warning("Gemini generation rate limit (429); retrying: %s", safe_msg)
                raise RetryableGeminiError(
                    f"Rate limited by Gemini generation API (429): {safe_msg}",
                    rate_limited=True,
                    retry_after_sec=delay,
                ) from exc

            if isinstance(code, int) and code >= 500:
                logger.warning("Transient Gemini generation server error (%s); retrying", code)
                raise RetryableGeminiError(
                    f"Gemini generation server error ({code}): {safe_msg}"
                ) from exc

            raise GenerationError(
                f"Gemini generation request failed ({code}): {safe_msg}"
            ) from exc
        except (httpx.TimeoutException, httpx.TransportError, TimeoutError, ConnectionError) as exc:
            safe_msg = self._sanitize(str(exc))
            raise RetryableGeminiError(
                f"Network error calling Gemini generation API: {safe_msg}"
            ) from exc
        except GenerationError:
            raise
        except Exception as exc:
            safe_msg = self._sanitize(str(exc))
            raise GenerationError(
                f"Unexpected generation error ({type(exc).__name__}): {safe_msg}"
            ) from exc

    def generate_structured(
        self,
        prompt: str,
        *,
        response_model: type[T],
        system_instruction: str,
        temperature: float | None = None,
    ) -> T:
        """Call Gemini and parse/validate JSON response strictly against `response_model`."""
        resolved_temp = (
            self._default_temperature if temperature is None else float(temperature)
        )
        try:
            response = self._call_generate(
                prompt=prompt,
                system_instruction=system_instruction,
                response_model=response_model,
                temperature=resolved_temp,
            )
        except RetryableGeminiError as exc:
            if exc.rate_limited:
                raise GenerationRateLimitError(
                    str(exc),
                    hint="Wait briefly and retry your research question.",
                ) from exc
            raise GenerationError(str(exc)) from exc

        raw_text = getattr(response, "text", None)
        if not isinstance(raw_text, str) or not raw_text.strip():
            raise GenerationSchemaError(
                "Gemini returned an empty response instead of structured JSON."
            )

        try:
            return response_model.model_validate_json(raw_text)
        except ValidationError as exc:
            raise GenerationSchemaError(
                f"Gemini response failed schema validation: {exc.error_count()} error(s)."
            ) from exc


def describe_generation_failure(
    exc: GenerationError,
    *,
    retrieved_count: int,
) -> tuple[str, str, list[str]]:
    """Build preserved exception category, actionable UI message, and safe limitation notes."""
    category = type(exc).__name__
    preserved_note = (
        f"All {retrieved_count} retrieved transcript segment(s) are preserved below in the Evidence Inspector."
        if retrieved_count > 0
        else "No retrieved segments were available."
    )
    if isinstance(exc, GenerationQuotaExhaustedError):
        user_message = (
            f"Daily or account Gemini generation quota is exhausted ({category}). "
            f"Retrying was skipped immediately. {preserved_note}"
        )
    elif isinstance(exc, GenerationRateLimitError):
        user_message = (
            f"Gemini generation rate limit was exceeded ({category}). {preserved_note} "
            "Wait briefly and retry."
        )
    elif isinstance(exc, GenerationSchemaError):
        user_message = (
            f"Gemini returned a malformed or invalid structured response ({category}). {preserved_note}"
        )
    else:
        user_message = f"AI generation could not complete ({category}). {preserved_note}"

    notes = [f"Generation error ({category}): {exc}"]
    if exc.hint:
        notes.append(exc.hint)
    return category, user_message, notes
