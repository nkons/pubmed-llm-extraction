"""Run LLM entity extraction over many papers.

* Cache: every raw LLM answer is stored on disk, keyed by PMID, model name, prompt version and
  abstract text. Re-runs are free and deterministic, and a run stopped by an exhausted free-tier
  quota resumes where it left off.
* Concurrency: a small thread pool; the LLM client itself enforces the requests-per-minute limit.
* Failure isolation: one bad abstract never aborts the run. Configuration errors (bad key, unknown
  model) abort it; quota exhaustion, an unreachable endpoint, Ctrl+C or an external cancel stop
  it promptly, and the papers not yet processed are marked `skipped`.
"""

import hashlib
import json
import logging
import threading
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import UTC, datetime
from pathlib import Path
from typing import Protocol

from pydantic import ValidationError

from pubmed_llm_extraction.config import Settings
from pubmed_llm_extraction.fileio import write_text_atomic
from pubmed_llm_extraction.llm import (
    LLMCancelledError,
    LLMClient,
    LLMConfigurationError,
    LLMError,
    LLMQuotaExceededError,
    LLMUnavailableError,
)
from pubmed_llm_extraction.models import ExtractedEntities, ExtractionStatus, Paper, PaperResult
from pubmed_llm_extraction.normalize import harmonize_names, to_records
from pubmed_llm_extraction.prompts import PROMPT_VERSION

logger = logging.getLogger(__name__)

ProgressCallback = Callable[[int, int], None]  # (papers done, papers total)
RESUME_HINT = "re-run later to resume; finished papers come from the cache"


class EntityExtractor(Protocol):
    """Anything that turns an abstract into entities (the LLM client, or a fake in tests)."""

    def extract(
        self, abstract: str, cancel: threading.Event | None = None
    ) -> ExtractedEntities: ...


class ExtractionCache:
    """One JSON file per (paper, model, prompt version, abstract text)."""

    def __init__(self, cache_dir: Path, model: str):
        self._dir = cache_dir / "llm"
        self._model = model

    def _path(self, paper: Paper) -> Path:
        digest = hashlib.sha256(
            f"{self._model}\n{PROMPT_VERSION}\n{paper.abstract}".encode()
        ).hexdigest()[:16]
        return self._dir / f"{paper.pmid}_{digest}.json"

    def get(self, paper: Paper) -> ExtractedEntities | None:
        path = self._path(paper)
        if not path.exists():
            return None
        try:
            return ExtractedEntities.model_validate(json.loads(path.read_text("utf-8"))["entities"])
        except (OSError, KeyError, json.JSONDecodeError, ValidationError):
            logger.warning("Ignoring unreadable cache file %s", path)
            return None

    def put(self, paper: Paper, entities: ExtractedEntities) -> None:
        payload = {
            "pmid": paper.pmid,
            "model": self._model,
            "prompt_version": PROMPT_VERSION,
            "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
            "entities": entities.model_dump(),
        }
        write_text_atomic(self._path(paper), json.dumps(payload, ensure_ascii=False, indent=1))


class Extractor:
    def __init__(
        self,
        settings: Settings,
        *,
        use_cache: bool = True,
        llm_factory: Callable[[], EntityExtractor] | None = None,
        cancel: threading.Event | None = None,
    ):
        """`cancel` lets a caller (e.g. an API job) stop the run from outside."""
        self._settings = settings
        self._use_cache = use_cache
        self._llm_factory = llm_factory or (lambda: LLMClient(settings))
        self._cache = ExtractionCache(settings.cache_dir, settings.llm_model)
        self._cancel = cancel or threading.Event()

    def run(
        self, papers: list[Paper], on_progress: ProgressCallback | None = None
    ) -> list[PaperResult]:
        """Extract entities for all papers; results are returned in the input order."""
        results: dict[str, PaperResult] = {}
        pending: list[Paper] = []
        for paper in papers:
            if not paper.abstract.strip():
                results[paper.pmid] = PaperResult(paper=paper, status="no_abstract")
            elif self._use_cache and (cached := self._cache.get(paper)) is not None:
                results[paper.pmid] = self._result(paper, cached, "cached")
            else:
                pending.append(paper)

        total = len(papers)
        logger.info(
            "%d papers: %d from cache, %d without abstract, %d to send to the LLM",
            total,
            sum(r.status == "cached" for r in results.values()),
            sum(r.status == "no_abstract" for r in results.values()),
            len(pending),
        )
        if on_progress:
            on_progress(len(results), total)
        if pending:
            self._extract_pending(pending, results, total, on_progress)

        ordered = [results[paper.pmid] for paper in papers]
        harmonize_names(entity for result in ordered for entity in result.entities)
        return ordered

    def _create_llm(self, pending: int, total: int) -> EntityExtractor:
        try:
            return self._llm_factory()
        except LLMConfigurationError as exc:
            cached = "" if pending == total else f" ({total - pending} are cached)"
            raise LLMConfigurationError(
                f"{pending} of {total} papers need an LLM call{cached}, but: {exc}"
            ) from exc

    def _extract_pending(
        self,
        pending: list[Paper],
        results: dict[str, PaperResult],
        total: int,
        on_progress: ProgressCallback | None,
    ) -> None:
        llm = self._create_llm(len(pending), total)
        stop = self._cancel
        stop_reason = "run cancelled"

        def work(paper: Paper) -> ExtractedEntities:
            if stop.is_set():
                raise LLMCancelledError("not started")
            try:
                entities = llm.extract(paper.abstract, stop)
            except (LLMConfigurationError, LLMQuotaExceededError, LLMUnavailableError):
                stop.set()  # set in the worker itself, so no further paper can start
                raise
            self._cache.put(paper, entities)
            return entities

        pool = ThreadPoolExecutor(max_workers=self._settings.llm_max_concurrency)
        skipped: list[Paper] = []
        try:
            futures = {pool.submit(work, paper): paper for paper in pending}
            for future in as_completed(futures):
                paper = futures[future]
                try:
                    results[paper.pmid] = self._result(paper, future.result(), "ok")
                except LLMCancelledError:
                    skipped.append(paper)
                    results[paper.pmid] = PaperResult(paper=paper, status="skipped")
                except LLMConfigurationError:
                    raise  # affects every request: abort the run with a clear message
                except (LLMQuotaExceededError, LLMUnavailableError) as exc:
                    stop_reason = (
                        "LLM quota exhausted"
                        if isinstance(exc, LLMQuotaExceededError)
                        else "LLM endpoint unreachable"
                    )
                    logger.error("Stopping extraction: %s (%s)", stop_reason, exc)
                    results[paper.pmid] = PaperResult(paper=paper, status="failed", error=str(exc))
                except LLMError as exc:
                    logger.warning("Extraction failed for PMID %s: %s", paper.pmid, exc)
                    results[paper.pmid] = PaperResult(paper=paper, status="failed", error=str(exc))
                except Exception as exc:  # a bug must not lose the other papers' results
                    logger.exception("Unexpected error for PMID %s", paper.pmid)
                    results[paper.pmid] = PaperResult(
                        paper=paper, status="failed", error=f"unexpected error: {exc!r}"
                    )
                if on_progress:
                    on_progress(len(results), total)
        except BaseException:
            stop.set()  # Ctrl+C or abort: let the workers stop at their next checkpoint
            raise
        finally:
            pool.shutdown(wait=True, cancel_futures=True)
            close = getattr(llm, "close", None)
            if callable(close):
                close()

        for paper in skipped:
            results[paper.pmid].error = f"not processed: {stop_reason} - {RESUME_HINT}"

    @staticmethod
    def _result(paper: Paper, entities: ExtractedEntities, status: ExtractionStatus) -> PaperResult:
        return PaperResult(
            paper=paper, status=status, entities=to_records(paper.pmid, paper.abstract, entities)
        )
