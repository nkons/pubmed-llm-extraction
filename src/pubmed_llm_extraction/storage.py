"""CSV output: the extracted data, stored for analysis.

Two complementary files:
* papers.csv   - one row per paper (the required fields plus context). Easy to read in Excel:
                 "what did we find in paper X?". Entity columns hold `; `-separated names.
* entities.csv - one row per (paper, entity), the long/tidy format. Ready for counting, pivoting
                 and co-occurrence analysis without any string splitting.
Files are written as UTF-8 with a BOM so Excel shows characters such as "β" correctly.
"""

import json
from pathlib import Path
from typing import Any

import pandas as pd

from pubmed_llm_extraction.fileio import atomic_output, write_text_atomic
from pubmed_llm_extraction.models import PaperResult

PAPERS_CSV = "papers.csv"
ENTITIES_CSV = "entities.csv"
RUN_METADATA_JSON = "run_metadata.json"
CSV_ENCODING = "utf-8-sig"
LIST_SEPARATOR = "; "

PAPER_COLUMNS = [
    "pmid",
    "title",
    "url",
    "journal",
    "publication_date",
    "publication_year",
    "country",
    "doi",
    "diseases",
    "treatments",
    "antibiotics_in_susceptibility_profile",
    "pathogens",
    "resistance_genes",
    "n_diseases",
    "n_treatments",
    "extraction_status",
    "extraction_error",
    "abstract",
]
ENTITY_COLUMNS = ["pmid", "entity_type", "name", "mention", "category", "context", "grounded"]


def _names(result: PaperResult, entity_type: str, context: str | None = None) -> list[str]:
    """Grounded entity names of one type (optionally one treatment context) for a paper."""
    return [
        e.name
        for e in result.entities
        if e.entity_type == entity_type and e.grounded and (context is None or e.context == context)
    ]


def papers_frame(results: list[PaperResult]) -> pd.DataFrame:
    rows = []
    for result in results:
        paper = result.paper
        diseases = _names(result, "disease")
        treatments = _names(result, "treatment", "therapy")
        rows.append(
            {
                "pmid": paper.pmid,
                "title": paper.title,
                "url": paper.url,
                "journal": paper.journal,
                "publication_date": paper.publication_date,
                "publication_year": paper.publication_year,
                "country": paper.country,
                "doi": paper.doi,
                "diseases": LIST_SEPARATOR.join(diseases),
                "treatments": LIST_SEPARATOR.join(treatments),
                "antibiotics_in_susceptibility_profile": LIST_SEPARATOR.join(
                    _names(result, "treatment", "susceptibility_profile")
                ),
                "pathogens": LIST_SEPARATOR.join(_names(result, "pathogen")),
                "resistance_genes": LIST_SEPARATOR.join(_names(result, "resistance_gene")),
                "n_diseases": len(diseases),
                "n_treatments": len(treatments),
                "extraction_status": result.status,
                "extraction_error": result.error or "",
                "abstract": paper.abstract,
            }
        )
    frame = pd.DataFrame(rows, columns=PAPER_COLUMNS)
    frame["publication_year"] = frame["publication_year"].astype("Int64")  # no "2022.0"
    return frame


def entities_frame(results: list[PaperResult]) -> pd.DataFrame:
    rows = [entity.model_dump() for result in results for entity in result.entities]
    return pd.DataFrame(rows, columns=ENTITY_COLUMNS)


def _write_csv(frame: pd.DataFrame, path: Path) -> None:
    with atomic_output(path) as tmp:
        frame.to_csv(tmp, index=False, encoding=CSV_ENCODING)


def write_outputs(
    results: list[PaperResult], output_dir: Path, metadata: dict[str, Any]
) -> dict[str, Path]:
    """Write papers.csv, entities.csv and run_metadata.json atomically; return their paths."""
    paths = {
        "papers_csv": output_dir / PAPERS_CSV,
        "entities_csv": output_dir / ENTITIES_CSV,
        "run_metadata": output_dir / RUN_METADATA_JSON,
    }
    _write_csv(papers_frame(results), paths["papers_csv"])
    _write_csv(entities_frame(results), paths["entities_csv"])
    write_text_atomic(paths["run_metadata"], json.dumps(metadata, indent=2, default=str))
    return paths


def load_papers(output_dir: Path) -> pd.DataFrame:
    frame = pd.read_csv(
        output_dir / PAPERS_CSV, encoding=CSV_ENCODING, dtype={"pmid": str}, keep_default_na=False
    )
    # keep_default_na keeps empty text as "" - but the year must stay numeric (empty -> <NA>).
    frame["publication_year"] = pd.to_numeric(frame["publication_year"], errors="coerce").astype(
        "Int64"
    )
    return frame


def load_entities(output_dir: Path) -> pd.DataFrame:
    frame = pd.read_csv(
        output_dir / ENTITIES_CSV, encoding=CSV_ENCODING, dtype={"pmid": str}, keep_default_na=False
    )
    frame["grounded"] = frame["grounded"].astype(str).str.lower() == "true"
    return frame


def load_metadata(output_dir: Path) -> dict[str, Any]:
    path = output_dir / RUN_METADATA_JSON
    return json.loads(path.read_text("utf-8")) if path.exists() else {}
