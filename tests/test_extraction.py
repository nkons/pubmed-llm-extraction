import threading

import pytest

from pubmed_llm_extraction.extraction import ExtractionCache, Extractor
from pubmed_llm_extraction.llm import (
    LLMCancelledError,
    LLMConfigurationError,
    LLMError,
    LLMQuotaExceededError,
    LLMUnavailableError,
)
from tests.conftest import SAMPLE_ABSTRACT, FakeLLM, make_entities, make_paper


def papers(n: int):
    return [make_paper(str(i), f"{SAMPLE_ABSTRACT} (paper {i})") for i in range(n)]


def test_results_are_cached_between_runs(settings):
    llm = FakeLLM()
    first = Extractor(settings, llm_factory=lambda: llm).run(papers(3))
    second = Extractor(settings, llm_factory=lambda: llm).run(papers(3))

    assert [r.status for r in first] == ["ok"] * 3
    assert [r.status for r in second] == ["cached"] * 3
    assert len(llm.calls) == 3
    assert second[0].entities == first[0].entities
    assert llm.closed


def test_no_cache_option_calls_the_llm_again(settings):
    llm = FakeLLM()
    Extractor(settings, llm_factory=lambda: llm).run(papers(2))
    Extractor(settings, use_cache=False, llm_factory=lambda: llm).run(papers(2))
    assert len(llm.calls) == 4


def test_cache_is_keyed_by_model(settings):
    llm = FakeLLM()
    Extractor(settings, llm_factory=lambda: llm).run(papers(1))
    settings.llm_model = "another-model"
    Extractor(settings, llm_factory=lambda: llm).run(papers(1))
    assert len(llm.calls) == 2


def test_corrupt_cache_files_are_ignored(settings):
    llm = FakeLLM()
    batch = papers(1)
    Extractor(settings, llm_factory=lambda: llm).run(batch)
    ExtractionCache(settings.cache_dir, settings.llm_model)._path(batch[0]).write_text("{oops")

    results = Extractor(settings, llm_factory=lambda: llm).run(batch)

    assert results[0].status == "ok"  # extracted again instead of crashing
    assert len(llm.calls) == 2


def test_papers_without_abstract_skip_the_llm(settings):
    llm = FakeLLM()
    results = Extractor(settings, llm_factory=lambda: llm).run([make_paper("9", abstract="")])
    assert results[0].status == "no_abstract"
    assert llm.calls == []


def test_one_failing_paper_does_not_stop_the_run(settings):
    batch = papers(3)
    llm = FakeLLM({batch[1].abstract: LLMError("bad output")})
    results = Extractor(settings, llm_factory=lambda: llm).run(batch)

    assert [r.status for r in results] == ["ok", "failed", "ok"]
    assert results[1].error == "bad output"


def test_unexpected_worker_errors_are_recorded_not_raised(settings):
    batch = papers(2)
    llm = FakeLLM({batch[0].abstract: RuntimeError("bug")})
    results = Extractor(settings, llm_factory=lambda: llm).run(batch)

    assert [r.status for r in results] == ["failed", "ok"]
    assert "unexpected error" in results[0].error


@pytest.mark.parametrize(
    ("error", "reason"),
    [
        (LLMQuotaExceededError("quota"), "quota exhausted"),
        (LLMUnavailableError("down"), "unreachable"),
    ],
)
def test_quota_or_outage_stops_the_run_and_skips_the_rest(settings, error, reason):
    batch = papers(4)
    llm = FakeLLM({batch[1].abstract: error})
    progress = []
    results = Extractor(settings, llm_factory=lambda: llm).run(
        batch, on_progress=lambda done, total: progress.append((done, total))
    )

    assert [r.status for r in results] == ["ok", "failed", "skipped", "skipped"]
    assert reason in results[2].error and "resume" in results[2].error
    assert progress[-1] == (4, 4)
    assert len(llm.calls) == 2


def test_stopping_with_parallel_workers_processes_every_paper_once(settings):
    settings.llm_max_concurrency = 3
    batch = papers(12)
    llm = FakeLLM({batch[2].abstract: LLMQuotaExceededError("quota")})
    results = Extractor(settings, llm_factory=lambda: llm).run(batch)

    assert len(results) == 12
    assert {r.status for r in results} <= {"ok", "failed", "skipped"}
    assert sum(r.status == "failed" for r in results) >= 1


def test_external_cancel_marks_papers_skipped(settings):
    cancel = threading.Event()

    class CancellingLLM(FakeLLM):
        def extract(self, abstract, cancel_event=None):
            cancel.set()  # e.g. DELETE /jobs/{id} while the first paper is processed
            raise LLMCancelledError("stopped")

    results = Extractor(settings, llm_factory=CancellingLLM, cancel=cancel).run(papers(3))

    assert [r.status for r in results] == ["skipped"] * 3
    assert "cancelled" in results[0].error


def test_configuration_errors_abort_the_run(settings):
    batch = papers(2)
    llm = FakeLLM({batch[0].abstract: LLMConfigurationError("bad key")})
    with pytest.raises(LLMConfigurationError):
        Extractor(settings, llm_factory=lambda: llm).run(batch)


def test_no_api_key_is_fine_when_everything_is_cached(settings):
    Extractor(settings, llm_factory=FakeLLM).run(papers(2))
    settings.llm_api_key = None

    results = Extractor(settings).run(papers(2))  # real LLMClient factory, never invoked

    assert [r.status for r in results] == ["cached", "cached"]
    with pytest.raises(LLMConfigurationError, match=r"1 of 3 papers need an LLM call \(2 are"):
        Extractor(settings).run(papers(3))  # paper 2 is not cached -> needs a key


def test_names_are_harmonised_across_papers(settings):
    class VaryingLLM(FakeLLM):
        def extract(self, abstract, cancel=None):
            name = "Mrsa" if "paper 0" in abstract else "MRSA"  # normalisation keeps both
            return make_entities(pathogens=[(name, name)])

    batch = [make_paper(str(i), f"MRSA and Mrsa (paper {i})") for i in range(3)]
    results = Extractor(settings, llm_factory=VaryingLLM).run(batch)
    assert {r.entities[0].name for r in results} == {"MRSA"}
