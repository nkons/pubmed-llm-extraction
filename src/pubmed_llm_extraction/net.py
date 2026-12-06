"""Shared HTTP plumbing: a configured httpx client and a request helper with retries."""

import logging

import httpx
from tenacity import (
    Retrying,
    before_sleep_log,
    retry_if_exception,
    stop_after_attempt,
    wait_exponential_jitter,
)

from pubmed_llm_extraction.config import Settings

logger = logging.getLogger(__name__)

# Statuses worth retrying: rate limiting and transient server-side failures.
RETRYABLE_STATUS = {429, 500, 502, 503, 504}


def create_http_client(settings: Settings) -> httpx.Client:
    return httpx.Client(
        timeout=settings.http_timeout_seconds,
        follow_redirects=True,
        headers={"User-Agent": settings.user_agent},
    )


def _is_retryable(exc: BaseException) -> bool:
    if isinstance(exc, httpx.TransportError):  # timeouts, connection resets, DNS hiccups
        return True
    return isinstance(exc, httpx.HTTPStatusError) and exc.response.status_code in RETRYABLE_STATUS


def request_with_retries(
    client: httpx.Client, method: str, url: str, *, max_attempts: int = 3, **kwargs
) -> httpx.Response:
    """Send a request, retrying transient failures with exponential backoff.

    Raises `httpx.HTTPError` once retries are exhausted or for non-retryable statuses (4xx).
    """
    retrying = Retrying(
        stop=stop_after_attempt(max_attempts),
        wait=wait_exponential_jitter(initial=1, max=20),
        retry=retry_if_exception(_is_retryable),
        before_sleep=before_sleep_log(logger, logging.WARNING),
        reraise=True,
    )
    for attempt in retrying:
        with attempt:
            response = client.request(method, url, **kwargs)
            response.raise_for_status()
            return response
    raise AssertionError("unreachable: tenacity re-raises the last error")  # pragma: no cover
