"""CSV storage, the Excel workbook and the end-to-end pipeline (with fake scraper and LLM)."""

import os
import threading
import zipfile

import pandas as pd
import pytest
from openpyxl import load_workbook

from pubmed_llm_extraction import fileio
from pubmed_llm_extraction.extraction import Extractor
from pubmed_llm_extraction.fileio import OutputLockedError, atomic_output
from pubmed_llm_extraction.pipeline import (
    PipelineCancelledError,
    PipelineError,
    PipelineOptions,
    Stage,
    run_pipeline,
)
from pubmed_llm_extraction.storage import load_entities, load_metadata, load_papers, write_outputs
from pubmed_llm_extraction.visualize import WORKBOOK_NAME, build_workbook
from tests.conftest import SAMPLE_ABSTRACT, FakeLLM, FakeScraper, make_paper, sample_results


def test_csv_outputs_round_trip(tmp_path):
    write_outputs(
        sample_results(), tmp_path, {"search_url": "https://pubmed.ncbi.nlm.nih.gov/?term=x"}
    )
    papers = load_papers(tmp_path)
    entities = load_entities(tmp_path)

    assert papers["pmid"].tolist() == ["100", "101", "102", "200"]
    first = papers.iloc[0]
    assert first["diseases"] == "bloodstream infection; pneumonia"  # ungrounded meningitis left out
    assert first["treatments"] == "ceftazidime-avibactam; colistin"
    assert first["antibiotics_in_susceptibility_profile"] == "amikacin; carbapenem"
    assert first["resistance_genes"] == "KPC"
    assert first["country"] == "China"
    assert papers.iloc[3]["extraction_status"] == "failed"
    assert papers.iloc[3]["extraction_error"] == "boom"
    assert set(entities["entity_type"]) == {"disease", "treatment", "pathogen", "resistance_gene"}
    assert entities["grounded"].dtype == bool
    assert not entities.loc[entities["name"] == "meningitis", "grounded"].any()


def test_publication_year_stays_numeric_when_some_are_missing(tmp_path):
    results = sample_results(2)
    results[0].paper.publication_year = None
    write_outputs(results, tmp_path, {})

    years = load_papers(tmp_path)["publication_year"]
    assert str(years.dtype) == "Int64"
    assert pd.isna(years.iloc[0]) and years.iloc[1] == 2022
    assert "2022.0" not in (tmp_path / "papers.csv").read_text("utf-8-sig")


def test_csv_is_excel_friendly_utf8_with_bom(tmp_path):
    paths = write_outputs(sample_results(), tmp_path, {})
    assert paths["papers_csv"].read_bytes().startswith(b"\xef\xbb\xbf")


def test_atomic_output_keeps_the_old_file_on_failure(tmp_path):
    target = tmp_path / "file.txt"
    target.write_text("old")
    with pytest.raises(RuntimeError), atomic_output(target) as tmp:
        tmp.write_text("half-written")
        raise RuntimeError("crash while writing")
    assert target.read_text() == "old"
    assert list(tmp_path.iterdir()) == [target]  # no temp file left behind


@pytest.mark.skipif(os.name != "posix", reason="POSIX permission bits")
def test_atomic_output_files_get_normal_permissions(tmp_path):
    # mkstemp would leave 0600: files written by Docker (as root) would be unreadable on the host.
    target = tmp_path / "file.txt"
    with atomic_output(target) as tmp:
        tmp.write_text("data")
    assert target.stat().st_mode & 0o777 == fileio._DEFAULT_FILE_MODE
    assert target.stat().st_mode & 0o044  # group/others can read (with the usual umask)


def test_locked_output_file_gives_a_clear_error(tmp_path, monkeypatch):
    def locked(src, dst):
        raise PermissionError("in use")

    monkeypatch.setattr(fileio.os, "replace", locked)
    with pytest.raises(OutputLockedError, match="open in another program"):
        write_outputs(sample_results(), tmp_path, {})


def test_workbook_has_all_sheets_and_native_charts(tmp_path):
    write_outputs(sample_results(), tmp_path, {"llm_model": "test-model"})
    path = build_workbook(tmp_path)

    assert path.name == WORKBOOK_NAME
    workbook = load_workbook(path)
    assert workbook.sheetnames == [
        "Summary",
        "Diseases",
        "Treatments",
        "Drug groups",
        "Pathogens",
        "Resistance genes",
        "Geography",
        "Disease x Treatment",
        "Pathogen x Treatment",
        "Pathogen x Gene",
        "Papers",
        "Entities",
    ]
    with zipfile.ZipFile(path) as archive:
        charts = [n for n in archive.namelist() if n.startswith("xl/charts/chart")]
    assert len(charts) == 9
    gene_matrix = workbook["Pathogen x Gene"]
    assert gene_matrix["A5"].value == "Klebsiella pneumoniae"
    assert gene_matrix["C5"].value == 3  # papers with both K. pneumoniae and KPC


def test_workbook_needs_the_csvs(tmp_path):
    with pytest.raises(FileNotFoundError):
        build_workbook(tmp_path)


def test_pipeline_end_to_end(settings):
    stages = []
    result = run_pipeline(
        settings,
        PipelineOptions(search_url=settings.search_url),
        lambda stage, done, total: stages.append((stage, done, total)),
        scraper=FakeScraper([make_paper("1", SAMPLE_ABSTRACT), make_paper("2", SAMPLE_ABSTRACT)]),
        extractor=Extractor(settings, llm_factory=FakeLLM),
    )

    assert result.complete
    assert result.status_counts == {"ok": 2}
    assert set(result.outputs) == {"papers_csv", "entities_csv", "run_metadata", "visual_analysis"}
    assert stages[0][0] == Stage.SCRAPING
    assert stages[-1] == (Stage.VISUALIZING, 2, 2)  # counts survive the last stages
    assert (settings.output_dir / WORKBOOK_NAME).exists()
    metadata = load_metadata(settings.output_dir)
    assert metadata["complete"] is True and metadata["max_papers"] is None


def test_partial_run_is_marked_incomplete(settings):
    run_pipeline(
        settings,
        PipelineOptions(search_url=settings.search_url, max_papers=1),
        scraper=FakeScraper([make_paper("1", SAMPLE_ABSTRACT)], total_found=169),
        extractor=Extractor(settings, llm_factory=FakeLLM),
    )
    metadata = load_metadata(settings.output_dir)
    assert metadata["complete"] is False and metadata["max_papers"] == 1


def test_pipeline_rejects_an_empty_search(settings):
    with pytest.raises(PipelineError, match="no papers"):
        run_pipeline(
            settings, PipelineOptions(search_url=settings.search_url), scraper=FakeScraper([])
        )


def test_cancelled_pipeline_leaves_outputs_untouched(settings):
    cancel = threading.Event()
    cancel.set()
    with pytest.raises(PipelineCancelledError):
        run_pipeline(
            settings,
            PipelineOptions(search_url=settings.search_url),
            scraper=FakeScraper([make_paper("1", SAMPLE_ABSTRACT)]),
            cancel=cancel,
        )
    assert not (settings.output_dir / "papers.csv").exists()


def test_failed_papers_do_not_stop_the_pipeline(settings):
    papers = [make_paper("1", SAMPLE_ABSTRACT), make_paper("2", "other abstract")]
    llm = FakeLLM({"other abstract": RuntimeError("bug")})
    result = run_pipeline(
        settings,
        PipelineOptions(search_url=settings.search_url),
        scraper=FakeScraper(papers),
        extractor=Extractor(settings, llm_factory=lambda: llm),
    )
    assert not result.complete
    assert result.status_counts == {"ok": 1, "failed": 1}
