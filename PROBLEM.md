# Problem statement

Design and build a small **data extraction and analysis system** that turns a set of biomedical
research papers into structured, explorable insights. It has to cover the whole path from raw
web pages to charts:

1. scraping research papers from the web,
2. recognising and extracting entities from free text with an LLM,
3. storing the results in a tabular format designed for analysis,
4. visualising trends and patterns in the extracted data.

## Domain context

Carbapenems are broad-spectrum β-lactam antibiotics, often held back as a last line of defence
against multidrug-resistant bacterial infections. Resistance to them leaves very few treatment
options, and carbapenem-resistant *Enterobacterales* and *Acinetobacter baumannii* are at the top
of the WHO's list of priority pathogens for which new antibiotics are urgently needed. The
research on this topic is large and fragmented, so a pipeline that reads the literature and
reports which diseases, drugs and organisms it discusses is a useful tool for research and
competitive intelligence.

## Requirements

### Part 1: Data extraction and enrichment

- **An HTTP API endpoint triggers the run.** The solution must show how to handle HTTP(S)
  requests and start a scraping task from them.
- **Source:** the PubMed search for **"carbapenem resistance"** with these filters:
  publication date 1–30 January 2022, abstract available, free full text, humans.

  ```text
  https://pubmed.ncbi.nlm.nih.gov/?term=carbapenem+resistance&filter=dates.2022%2F1%2F1-2022%2F1%2F30&filter=simsearch1.fha&filter=simsearch2.ffrft&filter=hum_ani.humans
  ```

- **Fields to extract for each paper:**
  - PubMed ID
  - title
  - URL
  - diseases identified in the abstract
  - treatments identified in the abstract
- **Entity recognition with a free LLM API.** Choosing the provider and model that suit the task
  best is part of the problem.
- **Output:** one or more CSV files stored locally. The tabular design is open, and should make
  the analysis in Part 2 as easy as possible.

### Part 2: Visual analysis

- Using the CSV data, produce **at least one visualisation** that highlights interesting trends or
  patterns: for example the frequency of diseases or treatments, or correlations between them.
- Any tool may be used (Excel, Google Sheets, Looker, a plotting library, …).
- Save the visualisations in a separate file named **`visual_analysis`**.

### Target architecture

```text
API endpoint ──► Data scraping ──► LLM entity recognition ──► Data storage ──► Visualisation
                 (PubMed search)   (in relation to             (CSV files)
                                    carbapenem resistance)
```

---

## How this project addresses it

| Aspect | Solution | Where |
| --- | --- | --- |
| API endpoint that triggers the run | `POST /scrape` starts a background job (202 + job id); `GET /jobs/{id}` reports progress, `DELETE` cancels it. Swagger UI at `/docs`. | [`api.py`](src/pubmed_llm_extraction/api.py), [`jobs.py`](src/pubmed_llm_extraction/jobs.py) |
| Scrape the PubMed search | The search page is fetched with `format=abstract&size=200`, so all 169 papers and their abstracts come from a single request. If PubMed serves a bot challenge or a changed layout, the scraper falls back to the official NCBI E-utilities API with an equivalent query. | [`scraper.py`](src/pubmed_llm_extraction/scraper.py), [`eutils.py`](src/pubmed_llm_extraction/eutils.py) |
| PubMed ID, title, URL | `pmid`, `title` and `url` columns, plus journal, date, DOI and the first author's country | [`output/papers.csv`](output/papers.csv) |
| Diseases and treatments from the abstract | JSON-schema-constrained LLM extraction with domain rules: resistance phenotypes are not diseases, and drugs that are only tested in the lab are kept apart from drugs used as therapy. Every entity must quote its text span, which is checked against the abstract. Pathogens and resistance genes are extracted as well. | [`llm.py`](src/pubmed_llm_extraction/llm.py), [`prompts.py`](src/pubmed_llm_extraction/prompts.py), [`normalize.py`](src/pubmed_llm_extraction/normalize.py) |
| Free LLM API | Google Gemini free tier (`gemini-3.5-flash-lite`) by default. Any OpenAI-compatible provider (Groq, a local Ollama model, …) works through configuration alone. | [`.env.example`](.env.example) |
| CSV design that serves the analysis | `papers.csv`: one row per paper, easy to read. `entities.csv`: one row per (paper, entity), tidy and ready for group-bys and co-occurrence counts. | [README: Outputs](README.md#outputs-extracted-data) |
| Visualisation file | `visual_analysis.xlsx`: native, editable Excel charts, co-occurrence heatmaps and a summary sheet of data-driven key findings | [`output/visual_analysis.xlsx`](output/visual_analysis.xlsx), [`visualize.py`](src/pubmed_llm_extraction/visualize.py) |
| Runs on any OS | Docker Compose, or plain `pip install` on Python 3.11+. Pure-Python tooling (no shell scripts), pinned dependency versions. | [`Dockerfile`](Dockerfile), [`requirements.lock`](requirements.lock) |
| Developer experience | The shipped LLM cache reproduces every output with no API key. Settings are validated before a run starts, errors come with actionable messages, runs resume after quota errors, and files are written atomically. | [README: Error handling](README.md#error-handling) |
| Code quality | Modular package (scrape, extract, normalise, analyse, render), typed models, ruff-clean, and 195 tests that need no network or API key | [`src/`](src/pubmed_llm_extraction), [`tests/`](tests) |

The key findings from the data are summarised in the [README](README.md#results-at-a-glance).
