"""The analysis behind the visual workbook: rankings, co-occurrences and data-driven findings.

Pure pandas, no Excel, so every number shown in the workbook is testable on its own. Conventions:
* Counts are numbers of papers mentioning something (a paper counts once per entity).
* Only grounded entities (mention found in the abstract) of successfully analysed papers count.
* Rankings of individual entities leave out generic names ("infections", "antibiotics") and
  drug-class names ("carbapenems"); see `normalize.NON_SPECIFIC_NAMES`.
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlsplit

import pandas as pd

from pubmed_llm_extraction.normalize import GENERIC_ENTITY_NAMES, NON_SPECIFIC_NAMES
from pubmed_llm_extraction.storage import (
    ENTITIES_CSV,
    PAPERS_CSV,
    load_entities,
    load_metadata,
    load_papers,
)

ANALYSED_STATUSES = ("ok", "cached")

# Drug groups for the "how are drugs discussed" comparison. Class names ("carbapenem") belong to
# their group here: a paper discussing "carbapenems" discusses the group.
DRUG_GROUPS: dict[str, set[str]] = {
    "Newer beta-lactam combinations and cefiderocol": {
        "ceftazidime-avibactam", "meropenem-vaborbactam", "imipenem-relebactam",
        "aztreonam-avibactam", "ceftolozane-tazobactam", "cefiderocol", "sulbactam-durlobactam",
        "cefepime-taniborbactam", "cefepime-enmetazobactam", "ceftazidime-avibactam + aztreonam",
        "meropenem-vaborbactam + aztreonam", "cefiderocol + ceftazidime-avibactam",
    },
    "Carbapenems": {
        "meropenem", "imipenem", "ertapenem", "doripenem", "carbapenem",
        "anti-pseudomonal carbapenem",
    },
    "Polymyxins": {"colistin", "polymyxin B", "polymyxin"},
    "Tetracyclines (incl. tigecycline)": {
        "tigecycline", "eravacycline", "minocycline", "doxycycline", "omadacycline", "tetracycline",
    },
    "Aminoglycosides": {"amikacin", "gentamicin", "tobramycin", "plazomicin", "aminoglycoside"},
}  # fmt: skip

MBL_LABEL = "class B metallo-beta-lactamase"


@dataclass
class Analysis:
    papers: pd.DataFrame
    entities: pd.DataFrame  # grounded entities of successfully analysed papers
    metadata: dict[str, Any]

    @classmethod
    def from_output_dir(cls, output_dir: Path) -> "Analysis":
        for name in (PAPERS_CSV, ENTITIES_CSV):
            if not (output_dir / name).exists():
                raise FileNotFoundError(f"{output_dir / name} not found")
        papers = load_papers(output_dir)
        entities = load_entities(output_dir)
        analysed = set(papers.loc[papers["extraction_status"].isin(ANALYSED_STATUSES), "pmid"])
        entities = entities[entities["grounded"] & entities["pmid"].isin(analysed)]
        return cls(papers=papers, entities=entities, metadata=load_metadata(output_dir))

    # ---- basic selections ----------------------------------------------------------------

    @property
    def n_analysed(self) -> int:
        return int(self.papers["extraction_status"].isin(ANALYSED_STATUSES).sum())

    def of_type(
        self, entity_type: str, context: str | None = None, *, specific: bool = False
    ) -> pd.DataFrame:
        """Entities of one type (and treatment context); `specific` drops non-specific names."""
        frame = self.entities[self.entities["entity_type"] == entity_type]
        if context is not None:
            frame = frame[frame["context"] == context]
        if specific:
            frame = frame[~frame["name"].isin(NON_SPECIFIC_NAMES.get(entity_type, set()))]
        return frame

    def papers_with(self, entity_type: str, names: set[str], context: str | None = None) -> int:
        frame = self.of_type(entity_type, context)
        return int(frame.loc[frame["name"].isin(names), "pmid"].nunique())

    # ---- rankings ------------------------------------------------------------------------

    def ranking(self, entity_type: str, context: str | None = None) -> pd.DataFrame:
        """Specific entities ranked by papers: columns name, category, papers, share."""
        frame = self.of_type(entity_type, context, specific=True)
        if frame.empty:
            return pd.DataFrame(columns=["name", "category", "papers", "share"])
        grouped = frame.groupby("name").agg(
            papers=("pmid", "nunique"), category=("category", lambda s: s.mode().iat[0])
        )
        ranked = grouped.reset_index().sort_values(["papers", "name"], ascending=[False, True])
        ranked["share"] = ranked["papers"] / max(self.n_analysed, 1)
        return ranked[["name", "category", "papers", "share"]].reset_index(drop=True)

    def category_ranking(self, entity_type: str, context: str | None = None) -> pd.DataFrame:
        """Papers per category; drug-class names count towards their class, generic names don't."""
        frame = self.of_type(entity_type, context)
        frame = frame[~frame["name"].isin(GENERIC_ENTITY_NAMES.get(entity_type, set()))]
        counts = frame.groupby("category")["pmid"].nunique().rename("papers").reset_index()
        return counts.sort_values(["papers", "category"], ascending=[False, True]).reset_index(
            drop=True
        )

    def generic_papers(self, entity_type: str) -> int:
        """Papers mentioning a generic name of this type (for chart footnotes)."""
        frame = self.of_type(entity_type)
        generic = GENERIC_ENTITY_NAMES.get(entity_type, set())
        return int(frame.loc[frame["name"].isin(generic), "pmid"].nunique())

    def treatment_table(self) -> pd.DataFrame:
        """Per specific drug: papers discussing it as therapy vs only in susceptibility profiles."""
        frame = self.of_type("treatment", specific=True)
        columns = ["name", "category", "therapy", "susceptibility_only", "total"]
        if frame.empty:
            return pd.DataFrame(columns=columns)
        table = (
            frame.pivot_table(index="name", columns="context", values="pmid", aggfunc="nunique")
            .reindex(columns=["therapy", "susceptibility_profile"])
            .fillna(0)
            .astype(int)
            .rename(columns={"susceptibility_profile": "susceptibility_only"})
        )
        table["total"] = table["therapy"] + table["susceptibility_only"]
        table["category"] = frame.groupby("name")["category"].agg(lambda s: s.mode().iat[0])
        table = table.reset_index().sort_values(["total", "name"], ascending=[False, True])
        return table[columns].reset_index(drop=True)

    def drug_group_table(self) -> pd.DataFrame:
        """Per drug group: papers discussing it as therapy vs only as a susceptibility result."""
        frame = self.of_type("treatment")
        rows = []
        for group, names in DRUG_GROUPS.items():
            in_group = frame[frame["name"].isin(names)]
            therapy = set(in_group.loc[in_group["context"] == "therapy", "pmid"])
            mentioned = set(in_group["pmid"])
            rows.append(
                {
                    "group": group,
                    "therapy": len(therapy),
                    "susceptibility_only": len(mentioned - therapy),
                    "total": len(mentioned),
                    "therapy_share": len(therapy) / len(mentioned) if mentioned else 0.0,
                }
            )
        return pd.DataFrame(rows).sort_values("therapy_share", ascending=False, ignore_index=True)

    def country_ranking(self) -> pd.DataFrame:
        """Papers per country of the first author's affiliation: columns country, papers, share."""
        countries = self.papers["country"].replace("", pd.NA).dropna()
        counts = countries.value_counts().rename_axis("country").reset_index(name="papers")
        counts = counts.sort_values(["papers", "country"], ascending=[False, True])
        counts["share"] = counts["papers"] / max(len(self.papers), 1)
        return counts.reset_index(drop=True)

    def cooccurrence(
        self,
        row_type: str,
        row_names: list[str],
        col_type: str,
        col_names: list[str],
        col_context: str | None = None,
    ) -> pd.DataFrame:
        """Number of papers mentioning both a row entity and a column entity."""
        row_papers = self.of_type(row_type).groupby("name")["pmid"].agg(set)
        col_papers = self.of_type(col_type, col_context).groupby("name")["pmid"].agg(set)
        return pd.DataFrame(
            [
                [len(row_papers.get(r, set()) & col_papers.get(c, set())) for c in col_names]
                for r in row_names
            ],
            index=row_names,
            columns=col_names,
        )

    def top_host(self, gene_family: str) -> tuple[str, int] | None:
        """The pathogen most often named together with a gene family, and in how many papers."""
        pathogens = self.ranking("pathogen")["name"].tolist()
        if not pathogens:
            return None
        counts = self.cooccurrence("resistance_gene", [gene_family], "pathogen", pathogens).iloc[0]
        return (str(counts.idxmax()), int(counts.max())) if counts.max() else None

    # ---- context ---------------------------------------------------------------------------

    def search_window_note(self) -> str:
        """Plain-language description of the time window, including why trends are not shown."""
        years = self.papers["publication_year"].dropna()
        issue_range = f"{years.min()}-{years.max()}" if len(years) else "unknown"
        params = parse_qs(urlsplit(self.metadata.get("search_url", "")).query)
        dates = [f.split(".", 1)[1] for f in params.get("filter", []) if f.startswith("dates.")]
        if not dates:
            return f"Journal issue years of the papers: {issue_range}."
        return (
            f"The search selects papers by PubMed publication date ({dates[0]}, which includes "
            f"online-first publication), so journal issue dates spread over {issue_range}. "
            "With a one-month window the workbook looks at composition and co-occurrence, "
            "not trends over time."
        )


def _join(items: list[str]) -> str:
    return ", ".join(items[:-1]) + f" and {items[-1]}" if len(items) > 1 else "".join(items)


def _listing(frame: pd.DataFrame, k: int = 3) -> str:
    return _join([f"{row.name} ({row.papers})" for row in frame.head(k).itertuples()])


def _plural(count: int, word: str) -> str:
    return f"{count} {word}" if count == 1 else f"{count} {word}s"


def key_findings(analysis: Analysis) -> list[str]:
    """Headline findings for the Summary sheet, computed from the data (skips missing parts)."""
    n = analysis.n_analysed
    if n == 0:
        return ["No papers were analysed successfully - see papers.csv for extraction errors."]
    findings: list[str] = []

    countries = analysis.country_ranking()
    coverage = f"{_plural(n, 'paper')} analysed"
    if not countries.empty:
        top = countries.iloc[0]
        coverage += (
            f", from {len(countries)} "
            f"{'country' if len(countries) == 1 else 'countries'} (first author's affiliation); "
            f"{top['country']} leads with {top['papers']} ({top['share']:.0%})"
        )
        if len(countries) > 1:
            coverage += f", followed by {_listing_countries(countries)}"
    findings.append(coverage + ". Numbers in brackets are paper counts.")

    pathogens = analysis.ranking("pathogen")
    if not pathogens.empty:
        top = pathogens.iloc[0]
        text = f"{top['name']} is the most studied pathogen ({top['papers']}, {top['share']:.0%})"
        if len(pathogens) > 1:
            text += f", followed by {_listing(pathogens.iloc[1:], 2)}"
        findings.append(text + ".")

    genes = analysis.ranking("resistance_gene")
    carbapenemases = genes[genes["category"].str.startswith("class")].head(5)
    if not carbapenemases.empty:
        parts = []
        for row in carbapenemases.itertuples():
            host = analysis.top_host(row.name)
            parts.append(
                f"{row.name} ({row.papers}; with {host[0]} in {host[1]})"
                if host
                else f"{row.name} ({row.papers})"
            )
        findings.append(
            "Leading carbapenemase families and their main host organism: " + _join(parts) + "."
        )
        gene_papers = analysis.of_type("resistance_gene")["pmid"].nunique()
        mbl = analysis.of_type("resistance_gene")
        mbl_papers = mbl.loc[mbl["category"] == MBL_LABEL, "pmid"].nunique()
        if mbl_papers:
            findings.append(
                f"Metallo-beta-lactamases (class B) appear in {mbl_papers} of the {gene_papers} "
                "papers naming a resistance gene; ceftazidime-avibactam, meropenem-vaborbactam "
                "and imipenem-relebactam do not inhibit them."
            )

    groups = analysis.drug_group_table()
    groups = groups[groups["total"] > 0]
    if not groups.empty:
        shares = [
            f"{row.group.lower()} {row.therapy_share:.0%} ({row.therapy} of {row.total})"
            for row in groups.itertuples()
        ]
        findings.append(
            "Share of papers discussing a drug group as therapy rather than only as a "
            "susceptibility result: " + _join(shares) + "."
        )

    therapies = analysis.ranking("treatment", "therapy")
    if not therapies.empty:
        findings.append(f"Most discussed individual therapies: {_listing(therapies, 4)}.")

    treatments = analysis.of_type("treatment")
    if not treatments.empty:
        share = (treatments["context"] == "susceptibility_profile").mean()
        findings.append(
            f"{share:.0%} of all drug mentions are susceptibility results, not treatments - "
            "counting every drug name as a treatment would overstate drug use."
        )

    rows = pathogens["name"].head(10).tolist()
    cols = therapies["name"].head(10).tolist()
    if rows and cols:
        stacked = analysis.cooccurrence("pathogen", rows, "treatment", cols, "therapy").stack()
        if stacked.max():
            (pathogen, therapy), count = stacked.idxmax(), int(stacked.max())
            findings.append(
                f"Strongest pathogen-therapy pairing: {pathogen} with {therapy} ({count} papers)."
            )

    diseases = analysis.ranking("disease")
    if not diseases.empty:
        findings.append(f"Most discussed conditions: {_listing(diseases)}.")
    return findings


def _listing_countries(countries: pd.DataFrame) -> str:
    return _join([f"{row.country} ({row.papers})" for row in countries.iloc[1:3].itertuples()])
