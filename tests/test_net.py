import threading
import time

import httpx
import pytest

from pubmed_llm_extraction import net
from pubmed_llm_extraction.llm import RateLimiter


@pytest.fixture(autouse=True)
def no_backoff(monkeypatch):
    monkeypatch.setattr(net, "wait_exponential_jitter", lambda **_: lambda state: 0)


def _client(statuses: list[int]) -> tuple[httpx.Client, list[int]]:
    seen: list[int] = []

    def handler(request: httpx.Request) -> httpx.Response:
        status = statuses[min(len(seen), len(statuses) - 1)]
        seen.append(status)
        return httpx.Response(status, text="ok")

    return httpx.Client(transport=httpx.MockTransport(handler)), seen


def test_transient_errors_are_retried():
    client, seen = _client([503, 429, 200])
    response = net.request_with_retries(client, "GET", "https://x.test/", max_attempts=3)
    assert response.status_code == 200
    assert seen == [503, 429, 200]


def test_client_errors_are_not_retried():
    client, seen = _client([404])
    with pytest.raises(httpx.HTTPStatusError):
        net.request_with_retries(client, "GET", "https://x.test/", max_attempts=3)
    assert seen == [404]


def test_retries_give_up_after_max_attempts():
    client, seen = _client([503])
    with pytest.raises(httpx.HTTPStatusError):
        net.request_with_retries(client, "GET", "https://x.test/", max_attempts=2)
    assert len(seen) == 2


def test_rate_limiter_spaces_requests():
    limiter = RateLimiter(requests_per_minute=600)  # one request per 0.1 s
    start = time.monotonic()
    for _ in range(3):
        limiter.wait()
    assert time.monotonic() - start >= 0.19


def test_rate_limiter_wait_is_interrupted_by_cancel():
    limiter = RateLimiter(requests_per_minute=1)  # the second slot is a minute away
    cancel = threading.Event()
    assert limiter.wait(cancel) is True
    threading.Timer(0.05, cancel.set).start()
    start = time.monotonic()
    assert limiter.wait(cancel) is False
    assert time.monotonic() - start < 5
