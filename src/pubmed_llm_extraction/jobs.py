"""In-memory registry of pipeline runs started through the API.

Deliberately simple for a single-process service: one run at a time, state lost on restart. A
production deployment would use a task queue (Celery/RQ/Arq) and a database instead.
"""

import logging
import threading
import uuid
from collections.abc import Callable
from dataclasses import asdict
from datetime import UTC, datetime
from enum import StrEnum
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from pubmed_llm_extraction.config import Settings
from pubmed_llm_extraction.fileio import OutputLockedError
from pubmed_llm_extraction.llm import LLMConfigurationError
from pubmed_llm_extraction.pipeline import (
    PipelineCancelledError,
    PipelineError,
    PipelineOptions,
    PipelineResult,
    Stage,
    run_pipeline,
)
from pubmed_llm_extraction.scraper import InvalidSearchURLError, ScrapeError

logger = logging.getLogger(__name__)

# Errors whose message is written for the user; anything else is reported as unexpected.
EXPECTED_ERRORS = (
    LLMConfigurationError,
    ScrapeError,
    InvalidSearchURLError,
    PipelineError,
    OutputLockedError,
)

Runner = Callable[..., PipelineResult]  # run_pipeline's signature


class JobStatus(StrEnum):
    QUEUED = "queued"
    RUNNING = "running"
    SUCCEEDED = "succeeded"
    COMPLETED_WITH_ERRORS = "completed_with_errors"  # outputs written, some papers failed
    CANCELLED = "cancelled"  # stopped on request; outputs left untouched
    FAILED = "failed"


ACTIVE_STATUSES = {JobStatus.QUEUED, JobStatus.RUNNING}


class JobProgress(BaseModel):
    stage: Stage = Stage.QUEUED
    done: int = 0
    total: int = 0


class Job(BaseModel):
    id: str
    status: JobStatus
    search_url: str
    max_papers: int | None
    use_cache: bool
    created_at: datetime
    started_at: datetime | None = None
    finished_at: datetime | None = None
    progress: JobProgress = Field(default_factory=JobProgress)
    result: dict[str, Any] | None = None
    downloads: dict[str, str] = Field(default_factory=dict)  # output name -> download URL
    error: str | None = None


class JobConflictError(Exception):
    def __init__(self, job_id: str):
        super().__init__(job_id)
        self.job_id = job_id


def _now() -> datetime:
    return datetime.now(UTC)


class JobManager:
    def __init__(self, runner: Runner = run_pipeline):
        self._jobs: dict[str, Job] = {}
        self._cancel_events: dict[str, threading.Event] = {}
        self._lock = threading.Lock()
        self.runner = runner

    def create(self, options: PipelineOptions) -> Job:
        """Register a new queued job; raises JobConflictError if another job is active."""
        with self._lock:
            active = next((j for j in self._jobs.values() if j.status in ACTIVE_STATUSES), None)
            if active:
                raise JobConflictError(active.id)
            job = Job(
                id=uuid.uuid4().hex[:12],
                status=JobStatus.QUEUED,
                search_url=options.search_url,
                max_papers=options.max_papers,
                use_cache=options.use_cache,
                created_at=_now(),
            )
            self._jobs[job.id] = job
            self._cancel_events[job.id] = threading.Event()
            return job.model_copy(deep=True)

    def get(self, job_id: str) -> Job | None:
        with self._lock:
            job = self._jobs.get(job_id)
            return job.model_copy(deep=True) if job else None

    def list_jobs(self) -> list[Job]:
        with self._lock:
            return [job.model_copy(deep=True) for job in self._jobs.values()]

    def cancel(self, job_id: str) -> Job | None:
        """Ask an active job to stop; it finishes as `cancelled` at the next checkpoint."""
        with self._lock:
            if job_id not in self._jobs:
                return None
            if self._jobs[job_id].status in ACTIVE_STATUSES:
                self._cancel_events[job_id].set()
            return self._jobs[job_id].model_copy(deep=True)

    def _update(self, job_id: str, **changes: Any) -> None:
        with self._lock:
            job = self._jobs[job_id]
            for name, value in changes.items():
                setattr(job, name, value)

    def _finish(self, job_id: str, status: JobStatus, **changes: Any) -> None:
        with self._lock:
            progress = self._jobs[job_id].progress  # keep the last counts, e.g. 169/169
        self._update(
            job_id,
            status=status,
            progress=JobProgress(stage=Stage.DONE, done=progress.done, total=progress.total),
            finished_at=_now(),
            **changes,
        )

    def run(self, job_id: str, settings: Settings, options: PipelineOptions) -> None:
        """Execute a job to completion; it always ends in a terminal status."""
        self._update(job_id, status=JobStatus.RUNNING, started_at=_now())

        def on_stage(stage: Stage, done: int, total: int) -> None:
            self._update(job_id, progress=JobProgress(stage=stage, done=done, total=total))

        try:
            result = self.runner(settings, options, on_stage, cancel=self._cancel_events[job_id])
        except PipelineCancelledError as exc:
            self._finish(job_id, JobStatus.CANCELLED, error=str(exc))
            return
        except EXPECTED_ERRORS as exc:
            logger.error("Job %s failed: %s", job_id, exc)
            self._finish(job_id, JobStatus.FAILED, error=str(exc))
            return
        except Exception as exc:
            logger.exception("Job %s crashed", job_id)
            self._finish(
                job_id, JobStatus.FAILED, error=f"Unexpected error ({type(exc).__name__}): {exc}"
            )
            return

        self._finish(
            job_id,
            JobStatus.SUCCEEDED if result.complete else JobStatus.COMPLETED_WITH_ERRORS,
            result=asdict(result),
            downloads={name: f"/results/{Path(p).name}" for name, p in result.outputs.items()},
        )
