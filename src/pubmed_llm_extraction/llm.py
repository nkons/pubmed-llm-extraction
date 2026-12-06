"""Client for OpenAI-compatible chat-completion APIs (Gemini, Groq, OpenRouter, Ollama, ...).

Responsibilities: request throttling, retries with backoff (honouring the provider's retry hints),
cancellation, and one error policy (`_classify`) that turns any provider/SDK failure into an
actionable category:

| Error                 | Meaning                                        | Extraction does    |
|-----------------------|------------------------------------------------|--------------------|
| LLMConfigurationError | affects every request (bad key, unknown model) | abort the run      |
| LLMQuotaExceededError | still rate-limited after all retries           | stop, resume later |
| LLMUnavailableError   | endpoint unreachable after all retries         | stop, resume later |
| LLMCancelledError     | the run is being stopped                       | mark paper skipped |
| LLMError (others)     | this abstract failed                           | mark failed, go on |
"""

import json
import logging
import re
import threading
import time
from types import TracebackType

import openai
from pydantic import ValidationError
from tenacity import (
    RetryCallState,
    Retrying,
    retry_if_exception_type,
    stop_after_attempt,
    stop_when_event_set,
    wait_exponential_jitter,
)

from pubmed_llm_extraction.config import Settings
from pubmed_llm_extraction.models import ExtractedEntities
from pubmed_llm_extraction.prompts import build_messages

logger = logging.getLogger(__name__)

MAX_HINTED_WAIT_SECONDS = 120.0


class LLMError(Exception):
    """Entity extraction failed for one abstract."""


class LLMConfigurationError(LLMError):
    """A problem that affects every request (missing/invalid key, unknown model, ...)."""


class LLMQuotaExceededError(LLMError):
    """The provider kept rate-limiting after all retries - the quota is probably exhausted."""


class LLMUnavailableError(LLMError):
    """The LLM endpoint could not be reached after all retries."""


class LLMCancelledError(LLMError):
    """The run is being stopped (Ctrl+C, quota or outage); the abstract was not processed."""


class LLMResponseError(LLMError):
    """The model answered, but not with valid JSON for the expected schema."""


class _Retryable(Exception):
    """Internal: a transient failure worth another attempt, tagged with its kind."""

    def __init__(self, kind: str, cause: BaseException):
        super().__init__(f"{kind}: {_short(cause)}")
        self.kind = kind  # rate_limit | unavailable | server | response
        self.cause = cause


class RateLimiter:
    """Thread-safe limiter that spaces request starts at least `60 / rpm` seconds apart."""

    def __init__(self, requests_per_minute: float):
        self._interval = 60.0 / requests_per_minute if requests_per_minute > 0 else 0.0
        self._lock = threading.Lock()
        self._next_slot = 0.0

    def wait(self, cancel: threading.Event | None = None) -> bool:
        """Block until the next slot; return False if `cancel` was set while waiting."""
        with self._lock:
            now = time.monotonic()
            slot = max(now, self._next_slot)
            self._next_slot = slot + self._interval
        delay = slot - now
        if cancel is None:
            if delay > 0:
                time.sleep(delay)
            return True
        return not cancel.wait(delay) if delay > 0 else not cancel.is_set()


def _short(exc: BaseException, limit: int = 300) -> str:
    text = " ".join(str(exc).split())
    return text if len(text) <= limit else text[:limit] + "..."


def retry_after_seconds(exc: BaseException | None) -> float | None:
    """Delay suggested by the provider: a Retry-After header or Gemini's `retryDelay` field."""
    if not isinstance(exc, openai.APIStatusError):
        return None
    header = exc.response.headers.get("retry-after")
    if header:
        try:
            return float(header)
        except ValueError:
            pass
    match = re.search(r"retryDelay\W+(\d+(?:\.\d+)?)s", str(exc.body))
    return float(match.group(1)) if match else None


def parse_entities_json(content: str) -> ExtractedEntities:
    """Validate a JSON answer, tolerating a Markdown code fence around it."""
    content = re.sub(r"^```(?:json)?\s*|\s*```$", "", content.strip())
    return ExtractedEntities.model_validate_json(content)


class LLMClient:
    """Extracts `ExtractedEntities` from an abstract with an OpenAI-compatible model."""

    def __init__(self, settings: Settings, client: openai.OpenAI | None = None):
        if client is None:
            if settings.llm_api_key is None and not settings.llm_is_local:
                raise LLMConfigurationError(
                    "LLM_API_KEY is not set. Create a free Gemini key at "
                    "https://aistudio.google.com/apikey and put it in the .env file "
                    "(see README), or point LLM_BASE_URL/LLM_MODEL to another provider."
                )
            client = openai.OpenAI(
                base_url=settings.llm_base_url,
                # Local servers ignore the key, but the SDK requires a non-empty value.
                api_key=settings.llm_api_key.get_secret_value() if settings.llm_api_key else "-",
                timeout=settings.llm_timeout_seconds,
                max_retries=0,  # retries are handled here, with provider-aware waits
            )
        self._client = client
        self._settings = settings
        self._limiter = RateLimiter(settings.llm_requests_per_minute)
        self._backoff = wait_exponential_jitter(initial=2, max=60)

    def __enter__(self) -> "LLMClient":
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        self.close()

    def close(self) -> None:
        close = getattr(self._client, "close", None)
        if callable(close):
            close()

    def extract(self, abstract: str, cancel: threading.Event | None = None) -> ExtractedEntities:
        """Extract entities, retrying transient failures; raises one of the LLMError classes.

        Setting `cancel` stops waiting and retrying promptly (LLMCancelledError).
        """
        cancel = cancel or threading.Event()
        attempts = self._settings.llm_max_retries
        retrying = Retrying(
            stop=stop_after_attempt(attempts) | stop_when_event_set(cancel),
            wait=self._wait,
            sleep=cancel.wait,  # a cancelled run wakes up immediately instead of sleeping on
            retry=retry_if_exception_type(_Retryable),
            before_sleep=self._log_retry,
            reraise=True,
        )
        try:
            for attempt in retrying:
                with attempt:
                    if not self._limiter.wait(cancel):
                        raise LLMCancelledError("run stopped before the request was sent")
                    return self._attempt(abstract)
        except _Retryable as exc:
            if cancel.is_set():
                raise LLMCancelledError("run stopped while retrying") from exc.cause
            raise self._give_up(exc, attempts) from exc.cause
        raise AssertionError("unreachable: tenacity re-raises the last error")  # pragma: no cover

    def _attempt(self, abstract: str) -> ExtractedEntities:
        try:
            return self._request(abstract)
        except Exception as exc:
            raise self._classify(exc) from exc

    def _request(self, abstract: str) -> ExtractedEntities:
        settings = self._settings
        request = {
            "model": settings.llm_model,
            "messages": build_messages(abstract),
            "temperature": 0,
        }
        if settings.llm_json_mode == "schema":
            completion = self._client.chat.completions.parse(
                **request, response_format=ExtractedEntities
            )
            message = self._first_message(completion)
            if message.parsed is None:
                raise LLMResponseError(f"no structured output (refusal: {message.refusal!r})")
            return message.parsed
        completion = self._client.chat.completions.create(
            **request, response_format={"type": "json_object"}
        )
        return parse_entities_json(self._first_message(completion).content or "")

    @staticmethod
    def _first_message(completion):
        if not getattr(completion, "choices", None):
            raise LLMResponseError("the provider returned no choices")
        return completion.choices[0].message

    def _classify(self, exc: Exception) -> Exception:
        """The whole error policy in one place: map any failure to _Retryable or an LLMError."""
        settings = self._settings
        if isinstance(exc, LLMError):  # raised by _request itself (bad/empty output)
            return _Retryable("response", exc)
        if isinstance(exc, openai.RateLimitError):
            return _Retryable("rate_limit", exc)
        if isinstance(exc, (openai.APITimeoutError, openai.APIConnectionError)):
            return _Retryable("unavailable", exc)
        if isinstance(exc, openai.InternalServerError):  # HTTP 5xx
            return _Retryable("server", exc)
        if isinstance(exc, (openai.AuthenticationError, openai.PermissionDeniedError)) or (
            isinstance(exc, openai.BadRequestError) and "api key" in str(exc).lower()
        ):  # Gemini reports an invalid key as HTTP 400 "API key not valid"
            return LLMConfigurationError(
                f"The LLM provider rejected the API key ({_short(exc, 150)}). "
                "Check LLM_API_KEY and LLM_BASE_URL."
            )
        if isinstance(exc, openai.NotFoundError):
            return LLMConfigurationError(
                f"Model {settings.llm_model!r} was not found at {settings.llm_base_url}. "
                "Check LLM_MODEL."
            )
        if isinstance(exc, openai.BadRequestError):
            return LLMConfigurationError(
                f"The LLM provider rejected the request: {_short(exc)}. If the provider does not "
                "support JSON-schema output, set LLM_JSON_MODE=json_object."
            )
        if isinstance(exc, openai.APIStatusError) and exc.status_code == 402:
            return LLMConfigurationError(f"The LLM account has no credits left: {_short(exc)}")
        if isinstance(
            exc,
            (
                openai.LengthFinishReasonError,
                openai.ContentFilterFinishReasonError,
                openai.APIResponseValidationError,
                ValidationError,
                json.JSONDecodeError,
            ),
        ):
            return _Retryable("response", LLMResponseError(f"invalid model output: {_short(exc)}"))
        if isinstance(exc, openai.APIStatusError):  # e.g. 409, 413 request too large, 422
            return LLMError(f"LLM request failed (HTTP {exc.status_code}): {_short(exc)}")
        return LLMError(f"LLM request failed ({type(exc).__name__}): {_short(exc)}")

    def _give_up(self, exc: _Retryable, attempts: int) -> LLMError:
        detail = f"after {attempts} attempts: {_short(exc.cause)}"
        if exc.kind == "rate_limit":
            return LLMQuotaExceededError(f"still rate-limited {detail}")
        if exc.kind == "unavailable":
            return LLMUnavailableError(f"cannot reach {self._settings.llm_base_url} {detail}")
        if exc.kind == "response":
            return LLMResponseError(f"invalid model output {detail}")
        return LLMError(f"LLM server error {detail}")

    def _wait(self, retry_state: RetryCallState) -> float:
        exc = retry_state.outcome.exception() if retry_state.outcome else None
        hinted = retry_after_seconds(exc.cause if isinstance(exc, _Retryable) else exc)
        if hinted is not None:
            return min(hinted + 1.0, MAX_HINTED_WAIT_SECONDS)
        return self._backoff(retry_state)

    def _log_retry(self, retry_state: RetryCallState) -> None:
        exc = retry_state.outcome.exception() if retry_state.outcome else None
        cause = exc.cause if isinstance(exc, _Retryable) else exc
        logger.warning(
            "LLM call failed (%s); retrying in %.0fs (attempt %d/%d)",
            type(cause).__name__,
            retry_state.next_action.sleep if retry_state.next_action else 0,
            retry_state.attempt_number,
            self._settings.llm_max_retries,
        )
