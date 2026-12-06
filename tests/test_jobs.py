"""JobManager with the real pipeline (fake scraper and LLM injected)."""

import threading

from pubmed_llm_extraction.extraction import Extractor
from pubmed_llm_extraction.jobs import JobManager, JobStatus
from pubmed_llm_extraction.pipeline import PipelineOptions, run_pipeline
from tests.conftest import SAMPLE_ABSTRACT, FakeLLM, FakeScraper, make_paper


def real_runner(papers, llm_factory=FakeLLM):
    def runner(settings, options, on_stage, *, cancel=None):
        return run_pipeline(
            settings,
            options,
            on_stage,
            scraper=FakeScraper(papers),
            extractor=Extractor(settings, llm_factory=llm_factory, cancel=cancel),
            cancel=cancel,
        )

    return runner


def run_job(settings, jobs: JobManager):
    options = PipelineOptions(search_url=settings.search_url)
    job = jobs.create(options)
    jobs.run(job.id, settings, options)
    return jobs.get(job.id)


def test_finished_job_keeps_its_final_progress(settings):
    papers = [make_paper(str(i), SAMPLE_ABSTRACT) for i in range(3)]
    job = run_job(settings, JobManager(runner=real_runner(papers)))

    assert job.status == JobStatus.SUCCEEDED
    assert (job.progress.stage, job.progress.done, job.progress.total) == ("done", 3, 3)
    assert job.downloads["visual_analysis"] == "/results/visual_analysis.xlsx"


def test_unexpected_errors_end_the_job_as_failed(settings):
    def crashing(settings, options, on_stage, *, cancel=None):
        raise ZeroDivisionError("oops")

    job = run_job(settings, JobManager(runner=crashing))
    assert job.status == JobStatus.FAILED
    assert job.error == "Unexpected error (ZeroDivisionError): oops"


def test_cancelled_job_leaves_outputs_untouched(settings):
    jobs = JobManager()
    started = threading.Event()

    class SlowLLM(FakeLLM):
        def extract(self, abstract, cancel=None):
            started.set()
            cancel.wait(5)  # "working" until cancelled
            from pubmed_llm_extraction.llm import LLMCancelledError

            raise LLMCancelledError("stopped")

    papers = [make_paper(str(i), SAMPLE_ABSTRACT) for i in range(3)]
    jobs.runner = real_runner(papers, llm_factory=SlowLLM)
    options = PipelineOptions(search_url=settings.search_url)
    job = jobs.create(options)
    worker = threading.Thread(target=jobs.run, args=(job.id, settings, options))
    worker.start()
    assert started.wait(5)
    jobs.cancel(job.id)
    worker.join(5)

    finished = jobs.get(job.id)
    assert finished.status == JobStatus.CANCELLED
    assert not (settings.output_dir / "papers.csv").exists()
