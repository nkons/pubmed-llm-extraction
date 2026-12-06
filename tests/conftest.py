"""Shared fixtures and fakes. Tests never touch the network or a real LLM."""

import threading
from pathlib import Path

import pytest

from pubmed_llm_extraction.config import Settings
from pubmed_llm_extraction.models import ExtractedEntities, Paper, PaperResult, ScrapeResult
from pubmed_llm_extraction.normalize import to_records

FIXTURES = Path(__file__).parent / "fixtures"


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    """Isolated settings: temp output/cache dirs, no .env file, no throttling."""
    return Settings(
        _env_file=None,
        output_dir=tmp_path / "output",
        cache_dir=tmp_path / "cache",
        llm_api_key="test-key",
        llm_model="test-model",
        llm_requests_per_minute=0,
        llm_max_retries=3,
        llm_max_concurrency=1,
    )


def make_paper(pmid: str = "1", abstract: str = "", title: str = "A paper", **extra) -> Paper:
    return Paper(
        pmid=pmid,
        title=title,
        url=f"https://pubmed.ncbi.nlm.nih.gov/{pmid}/",
        abstract=abstract,
        journal="Journal",
        publication_date="2022 Jan",
        publication_year=2022,
        **extra,
    )


def make_entities(diseases=(), treatments=(), pathogens=(), genes=()) -> ExtractedEntities:
    """Build entities from compact tuples:
    diseases=(mention, name, category), treatments=(mention, name, drug_class, context),
    pathogens=(mention, name), genes=(mention, name)."""
    return ExtractedEntities.model_validate(
        {
            "diseases": [
                dict(zip(("mention", "name", "category"), d, strict=True)) for d in diseases
            ],
            "treatments": [
                dict(zip(("mention", "name", "drug_class", "context"), t, strict=True))
                for t in treatments
            ],
            "pathogens": [dict(zip(("mention", "name"), p, strict=True)) for p in pathogens],
            "resistance_genes": [dict(zip(("mention", "name"), g, strict=True)) for g in genes],
        }
    )


SAMPLE_ABSTRACT = (
    "Objectives: We compared ceftazidime-avibactam with colistin for bloodstream infections "
    "caused by Klebsiella pneumoniae carrying blaKPC-2.\n"
    "Results: Isolates were resistant to amikacin and carbapenems. Pneumonia was frequent."
)


def sample_entities() -> ExtractedEntities:
    return make_entities(
        diseases=[
            ("bloodstream infections", "Bloodstream infections", "bloodstream infection/sepsis"),
            ("Pneumonia", "pneumonia", "respiratory infection"),
            ("meningitis", "meningitis", "central nervous system infection"),  # not in text
        ],
        treatments=[
            (
                "ceftazidime-avibactam",
                "ceftazidime/avibactam",
                "beta-lactam/beta-lactamase inhibitor",
                "therapy",
            ),
            ("colistin", "colistin", "polymyxin", "therapy"),
            ("amikacin", "amikacin", "aminoglycoside", "susceptibility_profile"),
            ("carbapenems", "carbapenems", "carbapenem", "susceptibility_profile"),  # a class
        ],
        pathogens=[("Klebsiella pneumoniae", "Klebsiella pneumoniae")],
        genes=[("blaKPC-2", "KPC-2")],
    )


def sample_results(n: int = 3) -> list[PaperResult]:
    """n analysed papers with the sample entities (+ one failed paper), from two countries."""
    results = []
    for i in range(n):
        paper = make_paper(
            str(100 + i), SAMPLE_ABSTRACT, country="China" if i < n - 1 else "Brazil"
        )
        results.append(
            PaperResult(
                paper=paper,
                status="ok",
                entities=to_records(paper.pmid, paper.abstract, sample_entities()),
            )
        )
    results.append(
        PaperResult(paper=make_paper("200", "Some abstract"), status="failed", error="boom")
    )
    return results


class FakeLLM:
    """Returns sample entities; raises the exception mapped to an abstract, if any."""

    def __init__(self, failures: dict[str, BaseException] | None = None):
        self.failures = failures or {}
        self.calls: list[str] = []
        self.closed = False

    def extract(self, abstract: str, cancel: threading.Event | None = None) -> ExtractedEntities:
        self.calls.append(abstract)
        if abstract in self.failures:
            raise self.failures[abstract]
        return sample_entities()

    def close(self) -> None:
        self.closed = True


class FakeScraper:
    def __init__(self, papers: list[Paper], total_found: int | None = None):
        self.papers = papers
        self.total_found = len(papers) if total_found is None else total_found

    def fetch(self, search_url: str, max_papers: int | None = None) -> ScrapeResult:
        papers = self.papers[:max_papers] if max_papers else self.papers
        return ScrapeResult(papers=papers, source="pubmed_html", total_found=self.total_found)
