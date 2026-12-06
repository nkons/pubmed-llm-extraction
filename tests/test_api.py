import pytest
from fastapi.testclient import TestClient

from pubmed_llm_extraction.api import app, get_job_manager
from pubmed_llm_extraction.config import DEFAULT_SEARCH_URL, ConfigurationError, get_settings
from pubmed_llm_extraction.jobs import JobManager
from pubmed_llm_extraction.pipeline import PipelineOptions, PipelineResult, Stage
from pubmed_llm_extraction.scraper import ScrapeError
from pubmed_llm_extraction.storage import write_outputs
from tests.conftest import sample_results


class FakeRunner:
    """Replaces run_pipeline: records the options and writes sample outputs."""

    def __init__(self, error: Exception | None = None):
        self.error = error
        self.options: list[PipelineOptions] = []

    def __call__(self, settings, options, on_stage, *, cancel=None):
        self.options.append(options)
        on_stage(Stage.EXTRACTING, 4, 4)
        if self.error:
            raise self.error
        results = sample_results()
        results[0].paper.publication_year = None  # a missing value must serialise as null
        paths = write_outputs(results, settings.output_dir, {})
        return PipelineResult(
            source="pubmed_html",
            total_found=4,
            papers=4,
            status_counts={"ok": 3, "failed": 1},
            outputs={name: str(path) for name, path in paths.items()},
        )


@pytest.fixture
def runner() -> FakeRunner:
    return FakeRunner()


@pytest.fixture
def jobs(runner) -> JobManager:
    return JobManager(runner=runner)


@pytest.fixture
def client(settings, jobs):
    app.dependency_overrides[get_settings] = lambda: settings
    app.dependency_overrides[get_job_manager] = lambda: jobs
    yield TestClient(app)
    app.dependency_overrides.clear()


def test_scrape_starts_a_job_that_completes(client, runner):
    response = client.post("/scrape")  # the body is optional

    assert response.status_code == 202
    job_id = response.json()["job_id"]
    assert response.headers["location"] == f"/jobs/{job_id}"
    assert runner.options[0].search_url == DEFAULT_SEARCH_URL

    # TestClient runs background tasks before returning, so the job has finished.
    job = client.get(f"/jobs/{job_id}").json()
    assert job["status"] == "completed_with_errors"  # one paper failed in the sample results
    assert job["progress"] == {"stage": "done", "done": 4, "total": 4}
    assert job["result"]["status_counts"] == {"ok": 3, "failed": 1}
    assert job["downloads"]["papers_csv"] == "/results/papers.csv"
    assert [j["id"] for j in client.get("/jobs").json()] == [job_id]


def test_scrape_accepts_options(client, runner):
    url = "https://pubmed.ncbi.nlm.nih.gov/?term=colistin"
    response = client.post("/scrape", json={"url": url, "max_papers": 5, "use_cache": False})

    assert response.status_code == 202
    assert runner.options[0] == PipelineOptions(search_url=url, max_papers=5, use_cache=False)


@pytest.mark.parametrize(
    "body",
    [
        {"url": "https://example.com/?term=x"},
        {"max_papers": 0},
        {"max_paper": 5},  # typo in a field name
    ],
)
def test_scrape_validates_the_request(client, body):
    assert client.post("/scrape", json=body).status_code == 422


def test_only_one_job_runs_at_a_time(client, jobs):
    running = jobs.create(PipelineOptions(search_url=DEFAULT_SEARCH_URL))
    response = client.post("/scrape")
    assert response.status_code == 409
    assert running.id in response.json()["detail"]


def test_cancel_endpoint(client, jobs):
    queued = jobs.create(PipelineOptions(search_url=DEFAULT_SEARCH_URL))

    assert client.delete(f"/jobs/{queued.id}").status_code == 202
    assert jobs._cancel_events[queued.id].is_set()
    assert client.delete("/jobs/nope").status_code == 404


def test_failed_job_reports_the_error(settings, client):
    failing = JobManager(runner=FakeRunner(error=ScrapeError("PubMed is down")))
    app.dependency_overrides[get_job_manager] = lambda: failing
    job_id = client.post("/scrape").json()["job_id"]
    job = client.get(f"/jobs/{job_id}").json()
    assert job["status"] == "failed"
    assert job["error"] == "PubMed is down"


def test_unknown_job_is_404(client):
    assert client.get("/jobs/nope").status_code == 404


def test_results_endpoints(client):
    assert client.get("/papers").status_code == 404  # nothing generated yet
    assert client.get("/results/papers.csv").status_code == 404

    client.post("/scrape")

    papers = client.get("/papers").json()
    assert len(papers) == 4 and "abstract" not in papers[0]
    assert papers[0]["publication_year"] is None and papers[1]["publication_year"] == 2022
    filtered = client.get("/papers", params={"treatment": "COLISTIN"}).json()
    assert [p["pmid"] for p in filtered] == ["100", "101", "102"]
    by_disease = client.get("/papers", params={"disease": "pneumonia", "include_abstract": True})
    assert len(by_disease.json()) == 3 and "abstract" in by_disease.json()[0]
    download = client.get("/results/entities.csv")
    assert download.status_code == 200
    assert download.headers["content-type"].startswith("text/csv")
    assert client.get("/results/secrets.env").status_code == 404


def test_health_reports_configuration(client, settings):
    body = client.get("/health").json()
    assert body["status"] == "ok"
    assert body["llm_api_key_configured"] is True
    assert body["llm_model"] == settings.llm_model


def test_invalid_configuration_is_reported_readably(client):
    def broken_settings():
        raise ConfigurationError("Invalid configuration: LLM_JSON_MODE: bad value")

    app.dependency_overrides[get_settings] = broken_settings
    response = client.get("/health")
    assert response.status_code == 500
    assert "LLM_JSON_MODE" in response.json()["detail"]
