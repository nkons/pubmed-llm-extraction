"""Domain models shared across the pipeline.

Two groups live here:
* `Paper`, `EntityRecord`, `PaperResult` - what the pipeline scrapes, stores and returns.
* `ExtractedEntities` and its parts - the JSON schema the LLM must answer with. Every field is
  required and the structure is flat so it works with strict JSON-schema output modes; the
  `Field(description=...)` texts are sent to the model as part of that schema.
"""

from typing import Literal

from pydantic import BaseModel, Field

PUBMED_ARTICLE_URL = "https://pubmed.ncbi.nlm.nih.gov/{pmid}/"


def pubmed_url(pmid: str) -> str:
    return PUBMED_ARTICLE_URL.format(pmid=pmid)


class Paper(BaseModel):
    """A PubMed article as scraped from the search results."""

    pmid: str
    title: str
    url: str
    abstract: str = ""
    journal: str | None = None
    publication_date: str | None = None  # journal issue date as printed, e.g. "2022 Jan 19"
    publication_year: int | None = None
    doi: str | None = None
    authors: list[str] = Field(default_factory=list)
    country: str | None = None  # country of the first author's first affiliation (best effort)


class ScrapeResult(BaseModel):
    """Papers of one search, plus where they came from."""

    papers: list[Paper]
    source: Literal["pubmed_html", "eutils"]
    total_found: int  # number of results PubMed reports for the search


# --------------------------------------------------------------------------------------------
# LLM output schema
# --------------------------------------------------------------------------------------------

DiseaseCategory = Literal[
    "bloodstream infection/sepsis",
    "respiratory infection",
    "urinary tract infection",
    "intra-abdominal infection",
    "skin/soft tissue/bone infection",
    "central nervous system infection",
    "other or unspecified infection",
    "colonization/carriage",
    "non-infectious condition",
]

DrugClass = Literal[
    "carbapenem",
    "beta-lactam/beta-lactamase inhibitor",
    "cephalosporin",
    "penicillin",
    "monobactam",
    "polymyxin",
    "tetracycline/glycylcycline",
    "aminoglycoside",
    "fluoroquinolone",
    "fosfomycin",
    "sulfonamide/trimethoprim",
    "antibiotic combination",
    "other antibiotic",
    "antifungal/antiviral",
    "bacteriophage therapy",
    "other non-antibiotic therapy",
    "infection prevention/control",
]

TreatmentContext = Literal["therapy", "susceptibility_profile"]


class Disease(BaseModel):
    mention: str = Field(description="Exact text span copied from the abstract.")
    name: str = Field(
        description="Standardised clinical syndrome/disease name: abbreviations expanded, "
        "singular, without organism or resistance qualifiers (e.g. 'bloodstream infection')."
    )
    category: DiseaseCategory


class Treatment(BaseModel):
    mention: str = Field(description="Exact text span copied from the abstract.")
    name: str = Field(
        description="Standard generic drug or intervention name, abbreviations expanded "
        "(e.g. 'ceftazidime-avibactam')."
    )
    drug_class: DrugClass
    context: TreatmentContext = Field(
        description="'therapy' if used, recommended or evaluated as a treatment/prevention; "
        "'susceptibility_profile' if only named in describing isolates' resistance/susceptibility."
    )


class Pathogen(BaseModel):
    mention: str = Field(description="Exact text span copied from the abstract.")
    name: str = Field(
        description="Full binomial species name or taxonomic group without resistance "
        "qualifiers (e.g. 'Klebsiella pneumoniae', 'Enterobacterales')."
    )


class ResistanceGene(BaseModel):
    mention: str = Field(description="Exact text span copied from the abstract.")
    name: str = Field(
        description="Gene/enzyme name without the 'bla' prefix, keeping the variant "
        "(e.g. 'KPC-2', 'NDM-1', 'OXA-48', 'mcr-1')."
    )


class ExtractedEntities(BaseModel):
    """Entities found in one abstract."""

    diseases: list[Disease]
    treatments: list[Treatment]
    pathogens: list[Pathogen]
    resistance_genes: list[ResistanceGene]


# --------------------------------------------------------------------------------------------
# Pipeline results
# --------------------------------------------------------------------------------------------

EntityType = Literal["disease", "treatment", "pathogen", "resistance_gene"]
ExtractionStatus = Literal["ok", "cached", "no_abstract", "failed", "skipped"]


class EntityRecord(BaseModel):
    """One (paper, entity) row - the long/tidy format written to entities.csv."""

    pmid: str
    entity_type: EntityType
    name: str  # normalised name used for counting
    mention: str  # verbatim text from the abstract
    category: str = ""  # disease category / drug class / carbapenemase (Ambler) class
    context: str = ""  # treatments only: therapy | susceptibility_profile
    grounded: bool = True  # False if the mention could not be found in the abstract


class PaperResult(BaseModel):
    """A scraped paper together with the outcome of its entity extraction."""

    paper: Paper
    status: ExtractionStatus
    entities: list[EntityRecord] = Field(default_factory=list)
    error: str | None = None
