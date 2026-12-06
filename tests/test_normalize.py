import pytest

from pubmed_llm_extraction.models import EntityRecord
from pubmed_llm_extraction.normalize import (
    carbapenemase_label,
    clean_text,
    gene_family,
    harmonize_names,
    is_grounded,
    normalize_disease,
    normalize_pathogen,
    normalize_treatment,
    to_records,
)
from tests.conftest import SAMPLE_ABSTRACT, make_entities, sample_entities


def test_clean_text_unifies_dashes_beta_and_whitespace():
    assert clean_text("  β‐lactamase–inhibitor ,") == "beta-lactamase-inhibitor"


@pytest.mark.parametrize(
    "raw",
    ["Ceftazidime/avibactam", "ceftazidime–avibactam", "CAZ-AVI", "ceftazidime avibactam"],
)
def test_treatment_spelling_variants_collapse(raw):
    assert normalize_treatment(raw) == "ceftazidime-avibactam"


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("Carbapenems", "carbapenem"),  # plural class names become singular
        ("third generation cephalosporins", "third-generation cephalosporin"),
        ("Antibiotics", "antibiotic"),
        ("gentamycin", "gentamicin"),
        ("amoxicillin-clavulanate", "amoxicillin-clavulanic acid"),
        ("Polymyxin B", "polymyxin B"),
        ("colistin sulfate", "colistin"),
        ("ceftazidime-avibactam plus aztreonam", "ceftazidime-avibactam + aztreonam"),
        ("hand washing", "hand hygiene"),
    ],
)
def test_normalize_treatment(raw, expected):
    assert normalize_treatment(raw) == expected


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("Bloodstream infections", "bloodstream infection"),
        ("COVID-19 infection", "COVID-19"),
        ("Covid-19", "COVID-19"),
        ("bacteraemia", "bacteremia"),
        ("Ventilator-associated pneumonia", "ventilator-associated pneumonia"),
        ("infection", "bacterial infection"),
        ("Pseudomonas aeruginosa infections", "bacterial infection"),
        ("P. aeruginosa infection", "bacterial infection"),
        ("CRKP infection", "bacterial infection"),
        ("rotavirus infection", "rotavirus infection"),
        ("lower respiratory infection", "lower respiratory tract infection"),
    ],
)
def test_normalize_disease(raw, expected):
    assert normalize_disease(raw) == expected


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("carbapenem-resistant Klebsiella Pneumoniae", "Klebsiella pneumoniae"),
        ("CRAB", "Acinetobacter baumannii"),
        ("Enterobacteriaceae", "Enterobacterales"),
        ("escherichia coli", "Escherichia coli"),
        ("Uropathogenic escherichia coli", "Escherichia coli"),
        ("hypervirulent Klebsiella pneumoniae", "Klebsiella pneumoniae"),
        ("Enterobacteriales", "Enterobacterales"),
        ("Klebsiella spp", "Klebsiella"),
        ("Klebsiella species", "Klebsiella"),
        ("Enterobacter cloacae complex", "Enterobacter cloacae complex"),
        ("gram-negative bacteria", "Gram-negative bacteria"),
        ("coagulase-negative Staphylococcus spp", "coagulase-negative staphylococci"),
        (
            "Middle East respiratory syndrome coronavirus",
            "Middle East respiratory syndrome coronavirus",
        ),
    ],
)
def test_normalize_pathogen(raw, expected):
    assert normalize_pathogen(raw) == expected


@pytest.mark.parametrize(
    ("raw", "family"),
    [
        ("blaKPC-2", "KPC"),
        ("NDM-1", "NDM"),
        ("OXA-232", "OXA-48-like"),
        ("blaOXA-23", "OXA-23"),
        ("CTX-M-15", "CTX-M"),
        ("mcr-1", "mcr"),
        ("tet(X4)", "tet(X)"),
        ("KPC", "KPC"),
        ("ompK36", "ompK36"),
        ("qacE △ 1-sul1", "qacEΔ1-sul1"),
        ("bla KPC-2", "KPC"),
        ("CTXM", "CTX-M"),
        ("CTX-M-9group", "CTX-M"),
        ("KPC-28-31-34-50", "KPC"),
        ("IMI/NMC-A", "IMI"),
        ("SHV group", "SHV"),
        ("KPC carbapenemase", "KPC"),
        ("mph(E)", "mphE"),
    ],
)
def test_gene_family(raw, family):
    assert gene_family(raw) == family


def test_carbapenemase_label():
    assert carbapenemase_label("NDM") == "class B metallo-beta-lactamase"
    assert carbapenemase_label("SMB") == "class B metallo-beta-lactamase"
    assert carbapenemase_label("OXA-48-like") == "class D carbapenemase (OXA)"
    assert carbapenemase_label("CTX-M") == "other resistance determinant"


def test_to_records_normalises_and_grounds_entities():
    records = {
        (r.entity_type, r.name): r for r in to_records("1", SAMPLE_ABSTRACT, sample_entities())
    }

    assert records[("disease", "bloodstream infection")].grounded
    assert not records[("disease", "meningitis")].grounded  # hallucinated: not in the abstract
    assert records[("treatment", "ceftazidime-avibactam")].context == "therapy"
    assert records[("treatment", "amikacin")].context == "susceptibility_profile"
    assert ("treatment", "carbapenem") in records
    gene = records[("resistance_gene", "KPC")]
    assert gene.mention == "blaKPC-2"
    assert gene.category == "class A carbapenemase"


def test_mentions_are_stored_verbatim():
    entities = make_entities(genes=[("metallo-β-lactamase NDM", "NDM-1")])
    (record,) = to_records("1", "A metallo-β-lactamase NDM producer.", entities)
    assert record.mention == "metallo-β-lactamase NDM"
    assert record.grounded


def test_to_records_deduplicates_and_prefers_therapy_context():
    entities = make_entities(
        treatments=[
            ("colistin", "colistin", "polymyxin", "susceptibility_profile"),
            ("Colistin", "Colistin", "polymyxin", "therapy"),
        ]
    )
    records = to_records("1", "Colistin was used; isolates were susceptible to colistin.", entities)

    assert len(records) == 1
    assert records[0].context == "therapy"


def test_duplicates_keep_the_grounded_mention():
    entities = make_entities(
        pathogens=[("K. pneumonia", "K. pneumoniae"), ("Klebsiella pneumoniae", "CRKP")]
    )
    (record,) = to_records("1", "Isolates of Klebsiella pneumoniae.", entities)
    assert record.grounded
    assert record.mention == "Klebsiella pneumoniae"


@pytest.mark.parametrize(
    ("mention", "grounded"),
    [
        ("metallo-Β-lactamase", True),  # capital Greek beta vs "β" in the text
        ("Pseudomonas aeruginosa ... infections", True),  # elided span, parts in order
        ("infections ... Pseudomonas aeruginosa", False),  # parts out of order
        ("meningitis", False),
        ("...", False),
    ],
)
def test_is_grounded(mention, grounded):
    abstract = "New Delhi metallo-β-lactamase in Pseudomonas aeruginosa bloodstream infections."
    assert is_grounded(mention, clean_text(abstract.casefold())) is grounded


def test_disease_category_overrides_fix_known_misclassifications():
    entities = make_entities(diseases=[("COVID-19", "COVID-19", "non-infectious condition")])
    (record,) = to_records("1", "Patients with COVID-19.", entities)
    assert record.category == "respiratory infection"


def test_harmonize_names_uses_the_most_frequent_spelling():
    def record(pmid: str, name: str) -> EntityRecord:
        return EntityRecord(pmid=pmid, entity_type="pathogen", name=name, mention=name)

    records = [
        record("1", "Gram-negative bacteria"),
        record("2", "gram-negative bacteria"),
        record("3", "Gram-negative bacteria"),
    ]
    harmonize_names(records)
    assert {r.name for r in records} == {"Gram-negative bacteria"}
