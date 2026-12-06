"""Command-line interface: `pubmed-llm-extraction run | serve | visualize`."""

import logging
from pathlib import Path
from typing import Annotated

import typer

from pubmed_llm_extraction.config import ConfigurationError, Settings, get_settings
from pubmed_llm_extraction.fileio import OutputLockedError
from pubmed_llm_extraction.llm import LLMConfigurationError
from pubmed_llm_extraction.pipeline import PipelineError, PipelineOptions, Stage, run_pipeline
from pubmed_llm_extraction.scraper import InvalidSearchURLError, ScrapeError
from pubmed_llm_extraction.visualize import build_workbook

app = typer.Typer(
    add_completion=False,
    no_args_is_help=True,
    help="Scrape PubMed, extract entities with an LLM, write CSVs and an Excel visual analysis.",
)
logger = logging.getLogger("pubmed_llm_extraction")

# Errors whose message tells the user what to fix: shown without a traceback, exit code 1.
USER_ERRORS = (
    ConfigurationError,
    InvalidSearchURLError,
    ScrapeError,
    LLMConfigurationError,
    PipelineError,
    OutputLockedError,
)

OutputDirOption = Annotated[
    Path | None,
    typer.Option(help="Where to write the outputs (default: OUTPUT_DIR, i.e. ./output)."),
]


def _configure_logging(verbose: bool = False) -> None:
    logging.basicConfig(
        level=logging.DEBUG if verbose else logging.INFO,
        format="%(asctime)s %(levelname)-7s %(message)s",
        datefmt="%H:%M:%S",
    )
    for noisy in ("httpx", "httpx2", "httpcore", "httpcore2", "openai"):
        logging.getLogger(noisy).setLevel(logging.DEBUG if verbose else logging.WARNING)


def _fail(exc: BaseException | str, code: int = 1) -> typer.Exit:
    typer.secho(f"Error: {exc}", fg=typer.colors.RED, err=True)
    return typer.Exit(code=code)


def _settings(output_dir: Path | None = None) -> Settings:
    settings = get_settings()  # raises ConfigurationError with a readable message
    return settings.model_copy(update={"output_dir": output_dir}) if output_dir else settings


class _ProgressLogger:
    """Logs stage changes, and extraction progress every 10 papers."""

    def __init__(self) -> None:
        self._stage: Stage | None = None

    def __call__(self, stage: Stage, done: int, total: int) -> None:
        if stage != self._stage:
            self._stage = stage
            logger.info("Stage: %s", stage)
        if stage == Stage.EXTRACTING and done and (done % 10 == 0 or done == total):
            logger.info("Extracted %d/%d papers", done, total)


@app.command()
def run(
    url: Annotated[
        str | None, typer.Option(help="PubMed search URL (default: SEARCH_URL).")
    ] = None,
    max_papers: Annotated[
        int | None, typer.Option(min=1, help="Only process the first N papers (a quick trial).")
    ] = None,
    output_dir: OutputDirOption = None,
    no_cache: Annotated[
        bool, typer.Option("--no-cache", help="Ignore cached LLM results.")
    ] = False,
    no_visualization: Annotated[
        bool, typer.Option("--no-visualization", help="Skip building the Excel workbook.")
    ] = False,
    verbose: Annotated[bool, typer.Option("--verbose", "-v", help="Debug logging.")] = False,
) -> None:
    """Run the whole pipeline once, without starting the API server."""
    _configure_logging(verbose)
    try:
        settings = _settings(output_dir)
        options = PipelineOptions(
            search_url=url or settings.search_url,
            max_papers=max_papers,
            use_cache=not no_cache,
            build_visualization=not no_visualization,
        )
        result = run_pipeline(settings, options, _ProgressLogger())
    except USER_ERRORS as exc:
        raise _fail(exc) from exc
    except KeyboardInterrupt as exc:
        typer.secho(
            "\nInterrupted. Papers extracted so far are cached; run again to resume.",
            fg=typer.colors.YELLOW,
            err=True,
        )
        raise typer.Exit(code=130) from exc

    typer.secho(
        f"\n{result.papers} papers processed (source: {result.source}) - {result.status_counts}",
        fg=typer.colors.GREEN if result.complete else typer.colors.YELLOW,
    )
    for name, path in result.outputs.items():
        typer.echo(f"  {name:<16} {path}")
    if not result.complete:
        typer.secho(
            "Some papers failed or were skipped (see extraction_error in papers.csv). "
            "Re-run the same command to retry them; finished papers come from the cache.",
            fg=typer.colors.YELLOW,
        )
    if max_papers and output_dir is None:
        typer.secho(
            f"Note: this partial run replaced the outputs in {settings.output_dir}/. Use "
            "--output-dir for trials, and run without --max-papers to restore the full results.",
            fg=typer.colors.YELLOW,
        )


@app.command()
def serve(
    host: Annotated[str, typer.Option(help="Interface to bind.")] = "127.0.0.1",
    port: Annotated[int, typer.Option(help="Port to listen on.")] = 8000,
    reload: Annotated[bool, typer.Option(help="Auto-reload on code changes (dev).")] = False,
) -> None:
    """Start the HTTP API. Interactive docs at http://HOST:PORT/docs."""
    import uvicorn

    _configure_logging()
    try:
        _settings()  # fail fast on configuration errors, before the server starts
    except ConfigurationError as exc:
        raise _fail(exc) from exc
    uvicorn.run("pubmed_llm_extraction.api:app", host=host, port=port, reload=reload)


@app.command()
def visualize(output_dir: OutputDirOption = None) -> None:
    """Rebuild visual_analysis.xlsx from the CSV files in the output directory."""
    _configure_logging()
    try:
        path = build_workbook(_settings(output_dir).output_dir)
    except FileNotFoundError as exc:
        raise _fail(f"{exc}. Run `pubmed-llm-extraction run` first.") from exc
    except (ConfigurationError, OutputLockedError) as exc:
        raise _fail(exc) from exc
    typer.secho(f"Wrote {path}", fg=typer.colors.GREEN)
