# PubMed LLM Extraction

An API-triggered pipeline that scrapes the PubMed search for **"carbapenem resistance"** (PubMed publication date 1–30 January 2022, has abstract, free full text, humans: 169 papers), uses a free LLM to extract **diseases, treatments, pathogens and resistance genes** from each abstract, stores the results as CSV, and builds an Excel workbook of native charts (`visual_analysis.xlsx`).

> **Case study.** The brief this project was built against (requirements and target
> architecture) is in [PROBLEM.md](PROBLEM.md), along with a map from each requirement to the
> code that implements it.

```text
POST /scrape ──► Scraper ──────────────► LLM entity extraction ──► Normalise ──► CSV ──► Excel
                 PubMed web page         Gemini (free tier), any     + check      papers.csv  visual_analysis.xlsx
                 (E-utilities fallback)  OpenAI-compatible API       grounding    entities.csv
```

## Results at a glance

- **All 169 papers processed.** They were scraped from the PubMed page in a single request, and
  entities were extracted with `gemini-3.5-flash-lite` in about 11 minutes. The run produced
  1,325 entities; only one of them could not be found verbatim in its abstract.
- **Outputs:** `output/papers.csv` and `output/entities.csv` (extracted data) and
  `output/visual_analysis.xlsx` (charts). The workbook's Summary sheet lists the key findings;
  each has a sheet with the chart behind it.

![Heatmap of pathogens against resistance genes: KPC, NDM and OXA-48-like appear mostly with Klebsiella pneumoniae; OXA-23 and OXA-51 with Acinetobacter baumannii](docs/images/heatmap-pathogen-x-gene.png)

*Pathogens x resistance genes: number of papers that mention both. From the `Pathogen x Gene`
sheet of `visual_analysis.xlsx`; more charts below the key findings.*

Key findings (counts are numbers of papers):

1. ***Klebsiella pneumoniae* dominates the research.** It appears in 71 papers (42%), followed by
   Enterobacterales (49), *E. coli* (37), *A. baumannii* (35) and *P. aeruginosa* (29).
2. **Each carbapenemase shows up with its known host** (*Pathogen x Gene* heatmap):
   - KPC (36 papers), NDM (30) and OXA-48-like (24) appear mostly with *K. pneumoniae*
     (28/36, 17/30, 17/24).
   - OXA-23 and OXA-51 appear mostly with *A. baumannii* (OXA-23: 7 of 10).
3. **Metallo-β-lactamases are common.** Class B enzymes (NDM, VIM, IMP) appear in 34 of the 71
   papers that name a gene. This matters because ceftazidime-avibactam, meropenem-vaborbactam and
   imipenem-relebactam do not inhibit them.
4. **Newer drugs are discussed as treatments; older ones as often as lab test results**
   (*Drug groups* sheet):
   - Newer β-lactam combinations and cefiderocol are discussed as *therapy* in 83% of the papers
     that mention them (19 of 23).
   - Carbapenems, polymyxins, aminoglycosides and tetracyclines are around 50%.
   - For individual drugs: meropenem 6 therapy vs 22 susceptibility-only, imipenem 6 vs 15,
     colistin 6 vs 12, but ceftazidime-avibactam 13 vs 3.
   - Half of all drug mentions are susceptibility results, so counting every drug name as a
     "treatment" would overstate how often drugs are used.
5. **Therapy–pathogen pairs:** ceftazidime-avibactam is most often discussed with *K. pneumoniae*
   (9 papers); tigecycline appears with both *K. pneumoniae* (6) and *A. baumannii* (4).
6. **Clinical focus:**
   - Top conditions: colonization (19), healthcare-associated infection (19), urinary tract
     infection (14), bloodstream infection (13) and pneumonia (11).
   - Respiratory and bloodstream infections are the leading infection types.
   - 9 papers involve COVID-19.
7. **Geography.** Based on the first author's affiliation, the papers come from 39 countries.
   China leads with 52 papers (31%), followed by the United States (17) and Brazil (9).

<details>
<summary><b>More charts from <code>visual_analysis.xlsx</code></b> (11 charts; click to expand)</summary>
<br>

<table>
  <tr>
    <td width="50%"><a href="docs/images/pathogens-top15.png"><img src="docs/images/pathogens-top15.png" alt="Top 15 pathogens by number of papers: Klebsiella pneumoniae (71) leads, followed by Enterobacterales, Escherichia coli, Acinetobacter baumannii and Pseudomonas aeruginosa"></a></td>
    <td width="50%"><a href="docs/images/resistance-genes-top15.png"><img src="docs/images/resistance-genes-top15.png" alt="Top 15 resistance gene families by number of papers: KPC (36), NDM (30) and OXA-48-like (24) lead"></a></td>
  </tr>
  <tr>
    <td width="50%"><a href="docs/images/carbapenemase-classes.png"><img src="docs/images/carbapenemase-classes.png" alt="Carbapenemase classes by number of papers: class A, class B (metallo-beta-lactamases) and class D (OXA) appear in similar numbers of papers"></a></td>
    <td width="50%"><a href="docs/images/drug-groups-therapy-vs-tested.png"><img src="docs/images/drug-groups-therapy-vs-tested.png" alt="Drug groups discussed as therapy versus only tested: newer beta-lactam combinations and cefiderocol are mostly discussed as therapy; carbapenems, polymyxins, aminoglycosides and tetracyclines about half the time"></a></td>
  </tr>
  <tr>
    <td width="50%"><a href="docs/images/treatments-top15.png"><img src="docs/images/treatments-top15.png" alt="Top 15 drugs and interventions, split into therapy and susceptibility-profile mentions: meropenem and imipenem appear mostly as susceptibility results, ceftazidime-avibactam mostly as therapy"></a></td>
    <td width="50%"><a href="docs/images/drug-classes-therapy.png"><img src="docs/images/drug-classes-therapy.png" alt="Drug classes discussed as therapy: carbapenems and beta-lactam/beta-lactamase inhibitor combinations lead"></a></td>
  </tr>
  <tr>
    <td width="50%"><a href="docs/images/heatmap-pathogen-x-treatment.png"><img src="docs/images/heatmap-pathogen-x-treatment.png" alt="Heatmap of pathogens against therapies: ceftazidime-avibactam is most often discussed with Klebsiella pneumoniae (9 papers)"></a></td>
    <td width="50%"><a href="docs/images/heatmap-disease-x-treatment.png"><img src="docs/images/heatmap-disease-x-treatment.png" alt="Heatmap of conditions against therapies: infection control appears most with colonization, hand hygiene with COVID-19"></a></td>
  </tr>
  <tr>
    <td width="50%"><a href="docs/images/diseases-top15.png"><img src="docs/images/diseases-top15.png" alt="Top 15 diseases and conditions by number of papers: colonization and healthcare-associated infection (19 each) lead"></a></td>
    <td width="50%"><a href="docs/images/infection-types.png"><img src="docs/images/infection-types.png" alt="Infection types by number of papers: respiratory and bloodstream infections are the leading specific types"></a></td>
  </tr>
  <tr>
    <td width="50%"><a href="docs/images/countries-top15.png"><img src="docs/images/countries-top15.png" alt="Top 15 countries by number of papers (first author's affiliation): China (52) leads, followed by the United States (17) and Brazil (9)"></a></td>
    <td width="50%"></td>
  </tr>
</table>

</details>

---

## Quick start

Prerequisites: **Docker** (Engine or Desktop, with Compose v2.24+), **or Python 3.11+** (tested
on 3.12 and 3.14). Run every command from this folder.

### 1. Reproduce the published results (no API key needed)

`data/cache/` ships the LLM answers behind the CSVs in `output/`. A run with the default settings
re-scrapes PubMed and serves every paper from that cache, so it needs no key and makes no LLM calls.

```bash
docker compose run --rm api pubmed-llm-extraction run     # outputs are written to ./output
```

or, without Docker:

```bash
python -m venv .venv
source .venv/bin/activate                            # Windows: .venv\Scripts\activate
pip install -c requirements.lock -e ".[dev]"         # pinned, tested dependency versions
pubmed-llm-extraction run
pytest                                               # 195 tests, no network or key needed
```

### 2. Use the API

```bash
docker compose up --build        # or, locally: pubmed-llm-extraction serve
```

Open **<http://localhost:8000/docs>** (Swagger UI) to try every endpoint in the browser, or use
curl from a second terminal:

```bash
curl -X POST http://localhost:8000/scrape                  # -> 202 {"job_id": "..."}
curl http://localhost:8000/jobs/<job_id>                   # poll until "succeeded"
curl "http://localhost:8000/papers?treatment=colistin"     # results as JSON
curl -O http://localhost:8000/results/visual_analysis.xlsx # download outputs
```

On Windows PowerShell, type `curl.exe` instead of `curl` (in Windows PowerShell 5, `curl` is an
alias for a different command), or use the Swagger UI.

### 3. Extract again with your own key

Needed only for a different search, model or prompt. For a full re-extraction, add `--no-cache`.

1. Create a **free** Gemini key at <https://aistudio.google.com/apikey>.
2. Copy the settings template: `cp .env.example .env` (Windows: `copy .env.example .env`).
3. Set `LLM_API_KEY=...` in `.env`.

Other free providers (Groq, a local Ollama model) take a two-line change; see `.env.example`.
Without a key, the run stops with a message saying how many papers are not cached.

For a quick trial, write to a separate folder so the full results stay intact:

```bash
pubmed-llm-extraction run --max-papers 5 --output-dir output-trial
```

---

## API

| Method & path | Purpose |
| --- | --- |
| `POST /scrape` | Start a run in the background. Returns **202** with `job_id` and a `Location` header. The body is optional: `{"url": "<PubMed search URL>", "max_papers": 10, "use_cache": true}`. |
| `GET /jobs/{job_id}` | Status (`queued`, `running`, `succeeded`, `completed_with_errors`, `cancelled`, `failed`), stage, progress (`done`/`total`), result summary, download links, error message. |
| `DELETE /jobs/{job_id}` | Cancel a running job. It stops promptly and leaves existing outputs untouched; finished papers stay cached. |
| `GET /jobs` | All jobs since the server started. |
| `GET /papers` | Results, one record per paper. Optional filters: `disease`, `treatment` (substring match), `include_abstract=true`. |
| `GET /results/{file}` | Download `papers.csv`, `entities.csv`, `run_metadata.json` or `visual_analysis.xlsx`. |
| `GET /health` | Liveness, plus whether an LLM key is configured. |

Validation and conflicts:

- **422:** a non-PubMed URL, `max_papers < 1`, or an unknown field (e.g. a typo such as
  `max_paper`).
- **409:** starting a run while another is active; the response names the running job.

---

## Outputs: extracted data

The two CSVs look at the same data from two angles. Both are UTF-8 with BOM, so Excel shows `β`
and other special characters correctly.

### `output/papers.csv`: one row per paper

| Column | Meaning |
| --- | --- |
| `pmid`, `title`, `url` | PubMed ID, title, `https://pubmed.ncbi.nlm.nih.gov/<pmid>/` |
| `journal`, `publication_date`, `publication_year`, `doi` | Citation details. The date is the journal issue date (see [Time window](#time-window)). |
| `country` | Country of the first author's first affiliation (best effort; empty if not recognisable) |
| `diseases` | Identified diseases / conditions (semicolon-separated, normalised names) |
| `treatments` | Identified treatments **used, recommended or evaluated as therapy** |
| `antibiotics_in_susceptibility_profile` | Drugs named only when describing what isolates are resistant or susceptible to (tested, not used) |
| `pathogens`, `resistance_genes` | Extra entities: organisms, and gene families (e.g. `KPC`, `NDM`, `OXA-48-like`) |
| `n_diseases`, `n_treatments` | Counts of the two required entity lists |
| `extraction_status`, `extraction_error` | `ok` / `cached` / `failed` / `skipped` / `no_abstract`, and why |
| `abstract` | The abstract the entities came from, for auditing |

### `output/entities.csv`: one row per (paper, entity), the tidy format used for analysis

| Column | Meaning |
| --- | --- |
| `pmid` | Paper |
| `entity_type` | `disease`, `treatment`, `pathogen`, `resistance_gene` |
| `name` | Normalised name used for counting |
| `mention` | The text span as it appears in the abstract (whitespace collapsed) |
| `category` | Disease: infection type. Treatment: drug class. Gene: carbapenemase (Ambler) class. |
| `context` | Treatments only: `therapy` or `susceptibility_profile` |
| `grounded` | `True` if `mention` occurs in the abstract. Ungrounded rows (possible hallucinations) are kept for audit but left out of `papers.csv` and the charts. |

`papers.csv` answers "what is in paper X?". `entities.csv` answers "how often does X appear, and
with what?" with a plain group-by, no string splitting. `run_metadata.json` records the search URL,
data source, model, prompt version, timings, status counts, and whether the run was complete.

---

## Visual analysis

`output/visual_analysis.xlsx` is built with native, editable Excel charts. Each chart sits next to
the table it is drawn from, and every sheet prints or exports to PDF on one landscape page.

| Sheet | Content |
| --- | --- |
| Summary | Headline numbers and data-driven key findings |
| Diseases | Top conditions and infection types |
| Treatments | Top drugs, split into *used as therapy* vs *only in susceptibility profiles*; drug classes discussed as therapy |
| Drug groups | For each drug group, how often it is discussed as therapy vs only as a lab test result |
| Pathogens | Most studied organisms |
| Resistance genes | Gene families and carbapenemase classes (A: KPC; B: metallo-β-lactamases NDM/VIM/IMP; D: OXA) |
| Geography | Papers per country (first author's affiliation) |
| Disease x Treatment, Pathogen x Treatment | Co-occurrence heatmaps: which therapies are discussed for which conditions and organisms |
| Pathogen x Gene | Co-occurrence heatmap: which resistance genes are found in which organisms |
| Papers, Entities | The raw data as filterable Excel tables, ready for pivot tables |

- **Counts** are numbers of papers mentioning an entity.
- **Rankings of individual entities leave out non-specific names:**
  - generic terms: "infections" (71 papers), "antibiotics", "bacteria";
  - drug-class names such as "carbapenems", which have their own chart.

  They remain in the CSVs.

### Time window

The search selects papers by **PubMed publication date**, 1–30 January 2022. That date includes
online-first publication, so the journal issue dates in `publication_date` spread over 2022–2023.
With a one-month window, the workbook looks at composition and co-occurrence rather than at
trends over time.

---

## How it works

| Step | Module | Notes |
| --- | --- | --- |
| API / CLI | `api.py`, `jobs.py`, `cli.py` | FastAPI with background jobs, cancellation and an in-memory job registry; Typer CLI |
| Scrape | `scraper.py`, `eutils.py`, `geography.py` | See [Scraping](#scraping) |
| Extract | `llm.py`, `prompts.py`, `extraction.py` | See [LLM extraction](#llm-extraction) |
| Normalise | `normalize.py` | Spelling variants, gene families, grounding check |
| Store | `storage.py`, `fileio.py` | CSVs, cache and workbook written atomically |
| Analyse | `analysis.py` | Pure pandas: rankings, drug groups, co-occurrences, key findings |
| Visualise | `visualize.py` | Excel rendering only (XlsxWriter) |
| Orchestrate | `pipeline.py` | Shared by the API and the CLI |

### Scraping

- **One request for everything.** The search page accepts `format=abstract&size=200`, which
  renders up to 200 results **including full abstracts**. All 169 papers come from one request
  (about 15 s), with paging for larger searches. Individual article pages were not an option:
  they sit behind a bot/cookie challenge.
- **Fallback to the official API.** If PubMed serves that challenge, or a page whose layout
  changed, the scraper switches to **NCBI E-utilities**. The web filters are translated into an
  equivalent query (`dates.X-Y` → `X:Y[dp]`, `simsearch1.fha` → `hasabstract`, …). In testing,
  both sources returned the same 169 PMIDs with identical abstracts.
- **Inline markup is kept intact,** so `bla<sub>KPC</sub>` reads `blaKPC`. This matters for the
  grounding check.
- **Country** comes from the first author's first affiliation. Only names found in a list of
  countries are accepted, so a trailing "Department of …" yields no country rather than a wrong
  one.

### LLM extraction

- **Provider:** any OpenAI-compatible chat API, configured by `LLM_BASE_URL`, `LLM_MODEL` and
  `LLM_API_KEY`. The default is the Google Gemini free tier with `gemini-3.5-flash-lite`. On
  27 Sep 2026 the larger Flash models returned *503: high demand* on the free tier, while
  Flash-Lite was available, took about 3 s per abstract and extracted well on spot checks.
- **Output format:** the answer is constrained by a JSON schema (Pydantic models via
  `chat.completions.parse`), with temperature 0. The prompt includes one worked example, and its
  version is part of the cache key. The cache is keyed by model name, prompt version and abstract
  text.
- **Domain rules in the prompt:**
  - Resistance phenotypes ("carbapenem resistance") are not diseases.
  - Drug names inside phenotype labels ("colistin-resistant") are not treatments.
  - Every drug is labelled `therapy` or `susceptibility_profile`. Many of these papers are lab
    studies listing what isolates resist, so counting every drug name as a treatment would be
    misleading.
  - Entities mentioned only as absent ("KPC was not detected") are skipped.

### Normalisation and quality review

- **Grounding.** Every entity must quote its `mention` from the abstract, which is then verified
  (`grounded`).
- **Deterministic normalisation:**
  - merges spelling variants (`ceftazidime/avibactam`, `CAZ-AVI` → `ceftazidime-avibactam`;
    `Klebsiella spp` → `Klebsiella`);
  - maps genes to families and Ambler classes;
  - gives each entity one display spelling across the dataset.
- **No LLM calls needed to improve it.** Normalisation runs on the cached raw LLM answers, so
  `pubmed-llm-extraction run` regenerates every output from the cache in seconds.
- **Rules added after manually reviewing the extracted names:**
  - Plural class names are merged ("carbapenems" → "carbapenem") and kept out of individual-drug
    rankings.
  - Organism-specific infections ("*P. aeruginosa* infection") are mapped to "bacterial
    infection"; the organism is kept as a pathogen.
  - The model filed COVID-19 as a "non-infectious condition", so a small override table corrects
    the category of a few well-known diseases.

### Error handling

| Situation | Behaviour |
| --- | --- |
| Network hiccup, HTTP 429/5xx, timeout | Retried with exponential backoff and jitter. The provider's `Retry-After` / Gemini `retryDelay` hint is honoured. |
| Requests per minute | A thread-safe limiter spaces calls (`LLM_REQUESTS_PER_MINUTE`, `LLM_MAX_CONCURRENCY`) |
| One abstract fails (invalid output, HTTP 413/422, repeated server errors) | That paper is marked `failed` with the reason; the run continues |
| Free-tier quota exhausted, or LLM endpoint unreachable | The run stops promptly and the remaining papers are marked `skipped`. Re-running resumes: finished papers come from the cache. |
| Missing or invalid key (including Gemini's HTTP 400 "API key not valid"), unknown model, no credits | The run stops at once with an actionable message (CLI exit code 1; job `failed`) |
| Invalid setting in `.env` | A readable list of the variables to fix, before any work starts |
| Ctrl+C / `DELETE /jobs/{id}` | Stops promptly; completed papers stay cached; a cancelled job leaves outputs untouched |
| PubMed blocks scraping or changes its layout | Falls back to E-utilities automatically |
| Output file open in Excel (Windows) | Clear "close the file and run again" message; the old file is kept |
| Crash while writing | CSV, cache, metadata and workbook files are written atomically; readers never see half a file |

---

## Configuration

All settings are environment variables (or `.env`). The defaults work out of the box, and invalid
values are reported before a run starts.

| Variable | Default | Purpose |
| --- | --- | --- |
| `LLM_API_KEY` | – | API key (not needed for local servers such as Ollama, or cache-only runs) |
| `LLM_BASE_URL` | Gemini OpenAI-compatible endpoint | Any OpenAI-compatible API |
| `LLM_MODEL` | `gemini-3.5-flash-lite` | Model name |
| `LLM_REQUESTS_PER_MINUTE` / `LLM_MAX_CONCURRENCY` | `10` / `2` | Throttling; match your free-tier limits (`0` = no throttling) |
| `LLM_MAX_RETRIES` / `LLM_TIMEOUT_SECONDS` | `5` / `90` | Total attempts per abstract / seconds per request |
| `LLM_JSON_MODE` | `schema` | `json_object` for providers without JSON-schema support |
| `SEARCH_URL` | the carbapenem-resistance search above | Default search for `run` and `POST /scrape` |
| `HTTP_MAX_RETRIES` / `HTTP_TIMEOUT_SECONDS` | `3` / `60` | Total attempts / seconds per PubMed request |
| `USER_AGENT` | `pubmed-llm-extraction/1.0 …` | Sent to PubMed |
| `NCBI_API_KEY` | – | Optional; raises the E-utilities rate limit |
| `OUTPUT_DIR` / `CACHE_DIR` | `output` / `data/cache` | Where results and the LLM cache live (`--output-dir` overrides the first) |

---

## Development

```bash
pytest                     # 195 tests: parsers (saved PubMed pages), fallbacks, LLM error policy,
                           # retries and cancellation, cache/resume, normalisation, analysis,
                           # workbook, CLI, API endpoints and jobs, packaging
ruff check . && ruff format --check .
python scripts/package.py  # builds dist/pubmed-llm-extraction.zip (code, cache and outputs)
```

- **Tests** use saved PubMed pages, a trimmed E-utilities response and fake LLM clients, so they
  are fast and need no network or key.
- **Dependencies:** `requirements.lock` pins the versions the solution was tested with; the Docker
  image installs exactly those.
- **The packaging script refuses** to package the outputs of a partial run (`--max-papers`, or
  failed/skipped papers) and any file containing the API key.

## Limitations and next steps

- **No gold-standard evaluation yet.** Extraction was spot-checked by hand. Next step: annotate
  around 30 abstracts and measure precision/recall per entity type and model.
- **Viral diseases have no category of their own.** The category list is bacteria-oriented,
  which is why the model misfiled COVID-19; the next prompt version should add a viral-infection
  category. It is corrected by an override for now, to keep the shipped cache valid.
- **Normalisation uses small hand-made dictionaries,** built from reviewing this dataset. Mapping
  to ontologies (MeSH for diseases, RxNorm/ATC for drugs, NCBI Taxonomy for organisms) would scale
  better.
- **Country is a heuristic:** the first author's first affiliation, ending in a recognisable
  country name (6 of 169 papers have none).
- **Single process.** The job registry lives in memory and one run executes at a time. Production
  would use a task queue (Celery/RQ/Arq) and a database.
- **Docker runs as root** so the bind-mounted `output/` and `data/` folders are writable on every
  OS; a production image would use a dedicated user.
- **One month of papers** rules out trend analysis. The pipeline accepts any PubMed search URL, so
  a multi-year search would enable it.

## Project layout

```text
src/pubmed_llm_extraction/  api.py jobs.py cli.py pipeline.py            API, jobs, CLI, orchestration
                            scraper.py eutils.py geography.py net.py     data collection
                            llm.py prompts.py extraction.py              LLM extraction
                            normalize.py analysis.py visualize.py        normalise, analyse, render
                            storage.py fileio.py config.py models.py     storage, settings, models
tests/                      one test module per area; fixtures/ holds saved PubMed pages
scripts/package.py          builds a self-contained release zip
data/cache/                 cached LLM answers (makes runs reproducible without a key)
output/                     papers.csv, entities.csv, run_metadata.json, visual_analysis.xlsx
docs/images/                PNG exports of the workbook's charts, shown in this README
.github/                    CI workflow (ruff + tests on every pull request) and CODEOWNERS
PROBLEM.md                  the problem statement and how this project addresses it
LICENSE.md                  PolyForm Noncommercial License 1.0.0
requirements.lock           tested dependency versions
```

## License

PubMed LLM Extraction: Copyright (c) Nikolaos Konstantinou (<https://nkons.github.io>).

PubMed LLM Extraction is licensed under the
[PolyForm Noncommercial License 1.0.0](https://polyformproject.org/licenses/noncommercial/1.0.0/),
a license written for software. In short:

- You may use, copy, change and share it for any **non-commercial** purpose: personal, hobby,
  study, teaching, research.
- If you share it, or something based on it, include the license and the `Required Notice` line
  with the author's name from [LICENSE.md](LICENSE.md).
- Commercial use is not allowed.

See [LICENSE.md](LICENSE.md) for the full terms. Because commercial use isn't allowed, PubMed
Insights is *source-available*, not "open source" in the OSI sense.

Paper titles, abstracts and other bibliographic data retrieved from PubMed (in `output/` and
`tests/fixtures/`) belong to their authors and publishers and are not covered by this license.
