"""HTTP API. Start it with `pubmed-llm-extraction serve` and open http://localhost:8000/docs.

Typical flow:
    POST   /scrape            -> 202 {"job_id": ...}   (starts scraping + LLM extraction)
    GET    /jobs/{job_id}     -> status and progress, until "succeeded"
    GET    /papers            -> the results as JSON
    GET    /results/{file}    -> download papers.csv, entities.csv or visual_analysis.xlsx
    DELETE /jobs/{job_id}     -> cancel a running job (outputs are left untouched)
"""

from typing import Annotated, Any

from fastapi import BackgroundTasks, Body, Depends, FastAPI, HTTPException, Query, Request, Response
from fastapi.responses import FileResponse, JSONResponse, RedirectResponse
from pydantic import BaseModel, ConfigDict, Field, field_validator

from pubmed_llm_extraction import __version__
from pubmed_llm_extraction.config import (
    DEFAULT_SEARCH_URL,
    ConfigurationError,
    Settings,
    get_settings,
)
from pubmed_llm_extraction.jobs import Job, JobConflictError, JobManager, JobStatus
from pubmed_llm_extraction.pipeline import PipelineOptions
from pubmed_llm_extraction.scraper import validate_search_url
from pubmed_llm_extraction.storage import ENTITIES_CSV, PAPERS_CSV, RUN_METADATA_JSON, load_papers
from pubmed_llm_extraction.visualize import WORKBOOK_NAME

DOWNLOADABLE_FILES = {
    PAPERS_CSV: "text/csv",
    ENTITIES_CSV: "text/csv",
    RUN_METADATA_JSON: "application/json",
    WORKBOOK_NAME: "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
}

app = FastAPI(
    title="PubMed LLM Extraction API",
    version=__version__,
    description=(
        "Scrapes a PubMed search, extracts diseases, treatments, pathogens and resistance genes "
        "from each abstract with an LLM, and stores the results as CSV plus an Excel visual "
        "analysis. Start with **POST /scrape**, then poll **GET /jobs/{job_id}**."
    ),
)

_job_manager = JobManager()


def get_job_manager() -> JobManager:
    return _job_manager


@app.exception_handler(ConfigurationError)
def _configuration_error(request: Request, exc: ConfigurationError) -> JSONResponse:
    return JSONResponse(status_code=500, content={"detail": str(exc)})


class ScrapeRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")  # a typo in a field name is an error, not ignored

    url: str | None = Field(
        default=None,
        description="PubMed search URL. Defaults to the configured SEARCH_URL "
        "(the default carbapenem-resistance search).",
        examples=[DEFAULT_SEARCH_URL],
    )
    max_papers: int | None = Field(
        default=None,
        ge=1,
        le=10_000,
        description="Only process the first N papers (a quick test; the outputs are then partial).",
    )
    use_cache: bool = Field(default=True, description="Reuse cached LLM extractions.")

    @field_validator("url")
    @classmethod
    def _valid_pubmed_url(cls, url: str | None) -> str | None:
        return validate_search_url(url) if url is not None else None


class JobAccepted(BaseModel):
    job_id: str
    status: JobStatus
    status_url: str


@app.get("/", include_in_schema=False)
def root() -> RedirectResponse:
    return RedirectResponse("/docs")


@app.get("/health", summary="Service health and configuration check")
def health(settings: Annotated[Settings, Depends(get_settings)]) -> dict[str, Any]:
    return {
        "status": "ok",
        "version": __version__,
        "llm_model": settings.llm_model,
        "llm_api_key_configured": settings.llm_api_key is not None or settings.llm_is_local,
    }


@app.post(
    "/scrape",
    status_code=202,
    summary="Start scraping and entity extraction",
    responses={409: {"description": "Another job is still running"}},
)
def start_scrape(
    response: Response,
    background_tasks: BackgroundTasks,
    settings: Annotated[Settings, Depends(get_settings)],
    jobs: Annotated[JobManager, Depends(get_job_manager)],
    request: Annotated[ScrapeRequest | None, Body()] = None,
) -> JobAccepted:
    """Starts the pipeline in the background and returns immediately with a job id.

    The body is optional: an empty request scrapes the default search.
    """
    request = request or ScrapeRequest()
    options = PipelineOptions(
        search_url=request.url or settings.search_url,
        max_papers=request.max_papers,
        use_cache=request.use_cache,
    )
    try:
        job = jobs.create(options)
    except JobConflictError as exc:
        raise HTTPException(
            status_code=409,
            detail=f"Job {exc.job_id} is still running. Poll /jobs/{exc.job_id}, cancel it with "
            f"DELETE /jobs/{exc.job_id}, or retry later.",
        ) from exc
    background_tasks.add_task(jobs.run, job.id, settings, options)
    response.headers["Location"] = f"/jobs/{job.id}"
    return JobAccepted(job_id=job.id, status=job.status, status_url=f"/jobs/{job.id}")


@app.get("/jobs", summary="List jobs")
def list_jobs(jobs: Annotated[JobManager, Depends(get_job_manager)]) -> list[Job]:
    return jobs.list_jobs()


@app.get("/jobs/{job_id}", summary="Job status and progress")
def get_job(job_id: str, jobs: Annotated[JobManager, Depends(get_job_manager)]) -> Job:
    job = jobs.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail=f"Unknown job id {job_id!r}")
    return job


@app.delete("/jobs/{job_id}", status_code=202, summary="Cancel a running job")
def cancel_job(job_id: str, jobs: Annotated[JobManager, Depends(get_job_manager)]) -> Job:
    """Asks the job to stop; it ends as `cancelled` and leaves existing outputs untouched."""
    job = jobs.cancel(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail=f"Unknown job id {job_id!r}")
    return job


@app.get("/papers", summary="Extraction results (one record per paper)")
def list_papers(
    settings: Annotated[Settings, Depends(get_settings)],
    disease: Annotated[str | None, Query(description="Filter: disease name contains")] = None,
    treatment: Annotated[str | None, Query(description="Filter: treatment name contains")] = None,
    include_abstract: bool = False,
) -> list[dict[str, Any]]:
    try:
        papers = load_papers(settings.output_dir)
    except FileNotFoundError as exc:
        raise HTTPException(
            status_code=404, detail="No results yet - start a run with POST /scrape."
        ) from exc
    if disease:
        papers = papers[papers["diseases"].str.contains(disease, case=False, regex=False)]
    if treatment:
        papers = papers[papers["treatments"].str.contains(treatment, case=False, regex=False)]
    if not include_abstract:
        papers = papers.drop(columns=["abstract"])
    return papers.astype(object).where(papers.notna(), None).to_dict(orient="records")


@app.get("/results/{filename}", summary="Download an output file")
def download(filename: str, settings: Annotated[Settings, Depends(get_settings)]) -> FileResponse:
    if filename not in DOWNLOADABLE_FILES:
        raise HTTPException(
            status_code=404, detail=f"Available files: {', '.join(DOWNLOADABLE_FILES)}"
        )
    path = settings.output_dir / filename
    if not path.exists():
        raise HTTPException(status_code=404, detail=f"{filename} has not been generated yet.")
    return FileResponse(path, media_type=DOWNLOADABLE_FILES[filename], filename=filename)
