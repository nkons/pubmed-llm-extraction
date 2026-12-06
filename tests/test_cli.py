import pytest
from typer.testing import CliRunner

from pubmed_llm_extraction import cli
from pubmed_llm_extraction.config import get_settings
from pubmed_llm_extraction.llm import LLMConfigurationError
from pubmed_llm_extraction.pipeline import PipelineResult
from pubmed_llm_extraction.storage import write_outputs
from tests.conftest import sample_results

runner = CliRunner()


@pytest.fixture(autouse=True)
def isolated(settings, monkeypatch):
    """Use the test settings, and a fresh settings cache for tests that change the environment."""
    get_settings.cache_clear()
    monkeypatch.setattr(cli, "get_settings", lambda: settings)
    yield
    get_settings.cache_clear()


def fake_pipeline(result=None, error=None):
    def run(settings, options, on_stage):
        if error:
            raise error
        return result

    return run


def test_run_prints_a_summary(monkeypatch):
    result = PipelineResult(
        source="pubmed_html",
        total_found=2,
        papers=2,
        status_counts={"cached": 2},
        outputs={"papers_csv": "output/papers.csv"},
    )
    monkeypatch.setattr(cli, "run_pipeline", fake_pipeline(result))

    outcome = runner.invoke(cli.app, ["run"])

    assert outcome.exit_code == 0
    assert "2 papers processed" in outcome.output
    assert "output/papers.csv" in outcome.output


def test_user_errors_exit_1_without_a_traceback(monkeypatch):
    error = LLMConfigurationError("LLM_API_KEY is not set.")
    monkeypatch.setattr(cli, "run_pipeline", fake_pipeline(error=error))

    outcome = runner.invoke(cli.app, ["run"])

    assert outcome.exit_code == 1
    assert "Error: LLM_API_KEY is not set." in outcome.output
    assert "Traceback" not in outcome.output


def test_invalid_search_url_is_a_user_error():
    outcome = runner.invoke(cli.app, ["run", "--url", "https://example.com/?term=x"])
    assert outcome.exit_code == 1
    assert "Expected a PubMed search URL" in outcome.output


def test_invalid_configuration_is_reported_readably(monkeypatch):
    monkeypatch.setattr(cli, "get_settings", get_settings)  # the real loader
    monkeypatch.setenv("LLM_JSON_MODE", "jsonobject")
    monkeypatch.setenv("LLM_REQUESTS_PER_MINUTE", "-5")

    outcome = runner.invoke(cli.app, ["run"])

    assert outcome.exit_code == 1
    assert "LLM_JSON_MODE" in outcome.output and "LLM_REQUESTS_PER_MINUTE" in outcome.output
    assert "Traceback" not in outcome.output


def test_ctrl_c_exits_130_with_a_resume_hint(monkeypatch):
    monkeypatch.setattr(cli, "run_pipeline", fake_pipeline(error=KeyboardInterrupt()))
    outcome = runner.invoke(cli.app, ["run"])
    assert outcome.exit_code == 130
    assert "run again to resume" in outcome.output


def test_trial_run_without_output_dir_warns(monkeypatch):
    result = PipelineResult("pubmed_html", 169, 5, {"ok": 5}, {})
    monkeypatch.setattr(cli, "run_pipeline", fake_pipeline(result))
    outcome = runner.invoke(cli.app, ["run", "--max-papers", "5"])
    assert outcome.exit_code == 0
    assert "--output-dir" in outcome.output


def test_visualize_needs_csvs(tmp_path):
    outcome = runner.invoke(cli.app, ["visualize", "--output-dir", str(tmp_path)])
    assert outcome.exit_code == 1
    assert "Run `pubmed-llm-extraction run` first" in outcome.output


def test_visualize_builds_the_workbook(tmp_path):
    write_outputs(sample_results(), tmp_path, {})
    outcome = runner.invoke(cli.app, ["visualize", "--output-dir", str(tmp_path)])
    assert outcome.exit_code == 0
    assert (tmp_path / "visual_analysis.xlsx").exists()
