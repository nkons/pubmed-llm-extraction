import threading
import time
from types import SimpleNamespace

import httpx2  # the HTTP library of the openai SDK, used to build its error objects
import openai
import pytest

from pubmed_llm_extraction.llm import (
    LLMCancelledError,
    LLMClient,
    LLMConfigurationError,
    LLMError,
    LLMQuotaExceededError,
    LLMResponseError,
    LLMUnavailableError,
    _Retryable,
    parse_entities_json,
    retry_after_seconds,
)
from tests.conftest import sample_entities

REQUEST = httpx2.Request("POST", "https://llm.test/v1/chat/completions")


def status_error(cls, status: int, message: str = "error", headers=None, body=None):
    response = httpx2.Response(status, request=REQUEST, headers=headers or {})
    return cls(message, response=response, body=body)


def rate_limit_error(headers=None, body=None) -> openai.RateLimitError:
    return status_error(openai.RateLimitError, 429, "rate limited", headers, body)


class FakeCompletions:
    """Stands in for `client.chat.completions`: replays a script of results/exceptions."""

    def __init__(self, script):
        self.script = list(script)
        self.calls = 0

    def _next(self):
        self.calls += 1
        item = self.script.pop(0) if len(self.script) > 1 else self.script[0]
        if isinstance(item, Exception):
            raise item
        return item

    def parse(self, **kwargs):
        item = self._next()
        if item == "no-choices":
            return SimpleNamespace(choices=[])
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(parsed=item, refusal=None))]
        )

    def create(self, **kwargs):
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content=self._next()))]
        )


def make_client(settings, script) -> tuple[LLMClient, FakeCompletions]:
    completions = FakeCompletions(script)
    fake = SimpleNamespace(chat=SimpleNamespace(completions=completions))
    client = LLMClient(settings, client=fake)
    client._wait = lambda retry_state: 0  # no real sleeping in tests
    return client, completions


def test_retries_transient_errors_then_succeeds(settings):
    client, completions = make_client(
        settings, [rate_limit_error(), openai.APITimeoutError(request=REQUEST), sample_entities()]
    )
    assert client.extract("abstract") == sample_entities()
    assert completions.calls == 3


@pytest.mark.parametrize(
    ("error", "expected"),
    [
        (rate_limit_error(), LLMQuotaExceededError),
        (openai.APIConnectionError(request=REQUEST), LLMUnavailableError),
        (openai.APITimeoutError(request=REQUEST), LLMUnavailableError),
        (status_error(openai.InternalServerError, 503), LLMError),
    ],
    ids=["rate-limit", "connection", "timeout", "server-error"],
)
def test_persistent_transient_errors_are_classified_after_retries(settings, error, expected):
    client, completions = make_client(settings, [error])
    with pytest.raises(expected):
        client.extract("abstract")
    assert completions.calls == settings.llm_max_retries


@pytest.mark.parametrize(
    ("error", "match"),
    [
        (status_error(openai.AuthenticationError, 401, "bad key"), "API key"),
        (
            status_error(openai.BadRequestError, 400, "API key not valid. Please pass a valid key"),
            "API key",
        ),
        (status_error(openai.NotFoundError, 404, "no such model"), "LLM_MODEL"),
        (status_error(openai.BadRequestError, 400, "response_format unsupported"), "LLM_JSON_MODE"),
        (status_error(openai.APIStatusError, 402, "insufficient credits"), "no credits"),
    ],
    ids=["401", "gemini-invalid-key", "404", "400", "402"],
)
def test_configuration_errors_fail_fast_with_a_hint(settings, error, match):
    client, completions = make_client(settings, [error])
    with pytest.raises(LLMConfigurationError, match=match):
        client.extract("abstract")
    assert completions.calls == 1


@pytest.mark.parametrize("status", [409, 413, 422])
def test_unmapped_http_errors_fail_only_this_abstract(settings, status):
    client, completions = make_client(settings, [status_error(openai.APIStatusError, status)])
    with pytest.raises(LLMError, match=f"HTTP {status}") as info:
        client.extract("abstract")
    assert type(info.value) is LLMError  # not a configuration error: the run goes on
    assert completions.calls == 1


@pytest.mark.parametrize("bad_output", [None, "no-choices"], ids=["no-parsed", "no-choices"])
def test_invalid_output_is_retried_then_reported(settings, bad_output):
    client, completions = make_client(settings, [bad_output])
    with pytest.raises(LLMResponseError):
        client.extract("abstract")
    assert completions.calls == settings.llm_max_retries


def test_json_object_mode_parses_fenced_json(settings):
    settings.llm_json_mode = "json_object"
    content = "```json\n" + sample_entities().model_dump_json() + "\n```"
    client, _ = make_client(settings, [content])
    assert client.extract("abstract") == sample_entities()


def test_cancel_stops_waiting_and_retrying(settings):
    client, completions = make_client(settings, [rate_limit_error()])
    client._wait = lambda retry_state: 60  # would sleep a minute between attempts
    cancel = threading.Event()
    threading.Timer(0.1, cancel.set).start()

    start = time.monotonic()
    with pytest.raises(LLMCancelledError):
        client.extract("abstract", cancel)
    assert time.monotonic() - start < 5
    assert completions.calls == 1


def test_wait_honours_the_provider_hint_with_a_cap(settings):
    client = LLMClient(settings, client=SimpleNamespace())

    def state(exc):
        return SimpleNamespace(outcome=SimpleNamespace(exception=lambda: exc), attempt_number=1)

    hinted = _Retryable("rate_limit", rate_limit_error(headers={"retry-after": "7"}))
    assert client._wait(state(hinted)) == 8.0
    huge = _Retryable("rate_limit", rate_limit_error(headers={"retry-after": "3600"}))
    assert client._wait(state(huge)) == 120.0


def test_missing_api_key_is_a_configuration_error(settings):
    settings.llm_api_key = None
    with pytest.raises(LLMConfigurationError, match="aistudio.google.com"):
        LLMClient(settings)


@pytest.mark.parametrize(
    "base_url", ["http://localhost:11434/v1", "http://host.docker.internal:11434/v1"]
)
def test_local_server_needs_no_api_key(settings, base_url):
    settings.llm_api_key = None
    settings.llm_base_url = base_url
    with LLMClient(settings) as client:
        assert client._settings.llm_base_url == base_url


def test_retry_after_seconds_reads_header_and_gemini_body():
    assert retry_after_seconds(rate_limit_error(headers={"retry-after": "3"})) == 3.0
    gemini_body = {"error": {"details": [{"@type": "RetryInfo", "retryDelay": "21s"}]}}
    assert retry_after_seconds(rate_limit_error(body=gemini_body)) == 21.0
    assert retry_after_seconds(rate_limit_error()) is None
    assert retry_after_seconds(ValueError("not an API error")) is None


def test_parse_entities_json_accepts_plain_json():
    assert parse_entities_json(sample_entities().model_dump_json()) == sample_entities()
