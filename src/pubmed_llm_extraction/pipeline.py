"""End-to-end pipeline: scrape -> LLM extraction -> normalisation -> CSV -> Excel visual analysis.

Shared by the API (background job) and the CLI (`pubmed-llm-extraction run`).
"""

import logging
import threading
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from enum import StrEnum
from typing import Protocol

from pubmed_llm_extraction.config import Settings
from pubmed_llm_extraction.extraction import Extractor
from pubmed_llm_extraction.models import ScrapeResult
from pubmed_llm_extraction.prompts import PROMPT_VERSION
from pubmed_llm_extraction.scraper import PubMedScraper
from pubmed_llm_extraction.storage import write_outputs
from pubmed_llm_extraction.visualize import build_workbook

logger = logging.getLogger(__name__)


class Stage(StrEnum):
    QUEUED = "queued"
    SCRAPING = "scraping"
    EXTRACTING = "extracting"
    WRITING = "writing"
    VISUALIZING = "visualizing"
    DONE = "done"


StageCallback = Callable[[Stage, int, int], None]  # (stage, papers done, papers total)


class PipelineError(Exception):
    """The pipeline could not produce any output."""


class PipelineCancelledError(PipelineError):
    """The run was cancelled; existing outputs were left untouched."""


class SearchSource(Protocol):
    """Anything with the scraper's `fetch` signature (the real scraper, or a fake in tests)."""

    def fetch(self, search_url: str, max_papers: int | None = None) -> ScrapeResult: ...


@dataclass
class PipelineOptions:
    search_url: str
    max_papers: int | None = None
    use_cache: bool = True
    build_visualization: bool = True


@dataclass
class PipelineResult:
    source: str
    total_found: int
    papers: int
    status_counts: dict[str, int]
    outputs: dict[str, str] = field(default_factory=dict)

    @property
    def complete(self) -> bool:
        """True when every paper with an abstract has entities (none failed or skipped)."""
        return not (self.status_counts.get("failed") or self.status_counts.get("skipped"))


def run_pipeline(
    settings: Settings,
    options: PipelineOptions,
    on_stage: StageCallback | None = None,
    *,
    scraper: SearchSource | None = None,
    extractor: Extractor | None = None,
    cancel: threading.Event | None = None,
) -> PipelineResult:
    def report(stage: Stage, done: int = 0, total: int = 0) -> None:
        if on_stage:
            on_stage(stage, done, total)

    started_at = datetime.now(UTC)
    cancel = cancel or threading.Event()

    def check_cancelled() -> None:
        if cancel.is_set():
            raise PipelineCancelledError(
                "Run cancelled: existing outputs were left untouched; finished papers are cached."
            )

    report(Stage.SCRAPING)
    if scraper is None:
        with PubMedScraper(settings) as pubmed:
            scrape = pubmed.fetch(options.search_url, options.max_papers)
    else:
        scrape = scraper.fetch(options.search_url, options.max_papers)
    if not scrape.papers:
        raise PipelineError("The PubMed search returned no papers - check the search URL.")
    check_cancelled()

    extractor = extractor or Extractor(settings, use_cache=options.use_cache, cancel=cancel)
    results = extractor.run(
        scrape.papers, lambda done, total: report(Stage.EXTRACTING, done, total)
    )
    check_cancelled()
    status_counts = dict(Counter(result.status for result in results))
    count = len(results)

    report(Stage.WRITING, count, count)
    complete = not (status_counts.get("failed") or status_counts.get("skipped"))
    metadata = {
        "search_url": options.search_url,
        "source": scrape.source,
        "total_found": scrape.total_found,
        "papers": count,
        "max_papers": options.max_papers,
        "complete": complete and count == scrape.total_found,
        "status_counts": status_counts,
        "llm_model": settings.llm_model,
        "llm_base_url": settings.llm_base_url,
        "prompt_version": PROMPT_VERSION,
        "started_at": started_at.isoformat(timespec="seconds"),
        "finished_at": datetime.now(UTC).isoformat(timespec="seconds"),
    }
    outputs = write_outputs(results, settings.output_dir, metadata)

    if options.build_visualization:
        report(Stage.VISUALIZING, count, count)
        outputs["visual_analysis"] = build_workbook(settings.output_dir)

    logger.info("Done: %s. Outputs in %s", status_counts, settings.output_dir.resolve())
    return PipelineResult(
        source=scrape.source,
        total_found=scrape.total_found,
        papers=count,
        status_counts=status_counts,
        outputs={name: str(path) for name, path in outputs.items()},
    )
