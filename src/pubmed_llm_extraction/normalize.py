"""Turn raw LLM entities into clean, countable records.

The LLM already returns standardised names; this module adds deterministic clean-up on top so that
trivially different spellings count as one entity ("Ceftazidime/avibactam", "ceftazidime–avibactam"
-> "ceftazidime-avibactam"), maps resistance genes to families and carbapenemase (Ambler) classes,
and checks that every mention really occurs in the abstract (a guard against hallucinations).

It runs on the cached raw LLM answers, so improving a rule never requires new LLM calls. The
dictionaries below were built from reviewing the entity names actually extracted.
"""

import re
import unicodedata
from collections import Counter, defaultdict
from collections.abc import Iterable

from pubmed_llm_extraction.models import EntityRecord, ExtractedEntities

_DASHES = re.compile(r"[‐-―−]")

# --------------------------------------------------------------------------------------------
# Diseases
# --------------------------------------------------------------------------------------------

DISEASE_SYNONYMS = {
    "bacteraemia": "bacteremia",
    "bsi": "bloodstream infection",
    "blood stream infection": "bloodstream infection",
    "septicaemia": "sepsis",
    "septicemia": "sepsis",
    "uti": "urinary tract infection",
    "vap": "ventilator-associated pneumonia",
    "hap": "hospital-acquired pneumonia",
    "cap": "community-acquired pneumonia",
    "hai": "healthcare-associated infection",
    "hospital-acquired infection": "healthcare-associated infection",
    "hospital infection": "healthcare-associated infection",
    "nosocomial infection": "healthcare-associated infection",
    "lower respiratory infection": "lower respiratory tract infection",
    "covid-19": "COVID-19",
    "covid-19 infection": "COVID-19",
    "sars-cov-2 infection": "COVID-19",
    "sars-cov-2": "COVID-19",
    "sars-cov2": "COVID-19",
    "coronavirus disease 2019": "COVID-19",
    "infection": "bacterial infection",
    "infectious disease": "bacterial infection",
    "severe infection": "bacterial infection",
}

# Categories the model gets wrong for well-known diseases (it filed COVID-19 as "non-infectious",
# presumably because the category list is bacteria-oriented).
DISEASE_CATEGORY_OVERRIDES = {
    "COVID-19": "respiratory infection",
    "influenza": "respiratory infection",
    "tuberculosis": "respiratory infection",
}

# "Klebsiella pneumoniae infection" -> "bacterial infection": the organism is already captured as
# a pathogen entity, and the disease list should hold clinical syndromes.
_ORGANISM_INFECTION = re.compile(
    r"^(?:[a-z]\. \w+|(?:acinetobacter|citrobacter|enterobacter|enterococcus|escherichia|klebsiella"
    r"|pseudomonas|salmonella|serratia|staphylococcus|stenotrophomonas|streptococcus)(?: \w+)?"
    r"|cre|crkp|crab|crpa|cro|mdro|mrsa|vre|gram-negative|gram-positive) infection$"
)

# --------------------------------------------------------------------------------------------
# Treatments
# --------------------------------------------------------------------------------------------

_BL_COMBINATIONS = [
    ("ceftazidime", "avibactam"),
    ("meropenem", "vaborbactam"),
    ("imipenem", "relebactam"),
    ("aztreonam", "avibactam"),
    ("ceftolozane", "tazobactam"),
    ("piperacillin", "tazobactam"),
    ("ampicillin", "sulbactam"),
    ("cefoperazone", "sulbactam"),
    ("sulbactam", "durlobactam"),
    ("cefepime", "taniborbactam"),
    ("cefepime", "enmetazobactam"),
    ("trimethoprim", "sulfamethoxazole"),
]

TREATMENT_SYNONYMS = {
    "caz-avi": "ceftazidime-avibactam",
    "cza": "ceftazidime-avibactam",
    "polymyxin e": "colistin",
    "colistimethate": "colistin",
    "colistimethate sodium": "colistin",
    "colistin methanesulfonate": "colistin",
    "colistin sulfate": "colistin",
    "gentamycin": "gentamicin",
    "amoxicillin-clavulanate": "amoxicillin-clavulanic acid",
    "co-trimoxazole": "trimethoprim-sulfamethoxazole",
    "tmp-smx": "trimethoprim-sulfamethoxazole",
    "sulfamethoxazole-trimethoprim": "trimethoprim-sulfamethoxazole",
    "imipenem-cilastatin-relebactam": "imipenem-relebactam",
    "imipenem-cilastatin": "imipenem",
    "phage therapy": "bacteriophage therapy",
    "faecal microbiota transplantation": "fecal microbiota transplantation",
    "control measures": "infection control",
    "infection control measures": "infection control",
    "infection control practices": "infection control",
    "infection prevention and control": "infection control",
    "infection prevention measures": "infection control",
    "hygiene measures": "infection control",
    "hand washing": "hand hygiene",
    "hand washing protocols": "hand hygiene",
    "cleaning": "environmental cleaning",
    "environmental cleaning-disinfection": "environmental cleaning",
    "environmental hygiene": "environmental cleaning",
    "disinfection procedures": "environmental cleaning",
    **{f"{a} {b}": f"{a}-{b}" for a, b in _BL_COMBINATIONS},
}

# Generic terms ("antibiotic therapy") say nothing about which drug: left out of every ranking.
GENERIC_TREATMENTS = {
    "antibiotic", "antimicrobial", "antibacterial drug", "antimicrobial drug",
    "antibiotic therapy", "antibiotic treatment", "antimicrobial therapy", "empirical therapy",
    "antibiotic empirical therapy", "antibiotic definitive therapy", "antipseudomonal agent",
}  # fmt: skip

# Drug-class names ("carbapenems"): counted in the drug-class chart, but left out of rankings of
# individual drugs, where "carbapenem" would otherwise outrank real drugs.
DRUG_CLASS_NAMES = {
    "anti-pseudomonal carbapenem", "beta-lactam", "beta-lactamase inhibitor",
    "beta-lactam-beta-lactamase inhibitor combination", "cephalosporin-beta-lactamase inhibitor",
    "carbapenem", "cephalosporin", "third-generation cephalosporin", "aminoglycoside",
    "fluoroquinolone", "quinolone", "polymyxin", "glycopeptide", "macrolide", "penicillin",
    "aminopenicillin", "antifungal",
}  # fmt: skip

# --------------------------------------------------------------------------------------------
# Pathogens
# --------------------------------------------------------------------------------------------

PATHOGEN_SYNONYMS = {
    "k. pneumoniae": "Klebsiella pneumoniae",
    "crkp": "Klebsiella pneumoniae",
    "hvkp": "Klebsiella pneumoniae",
    "a. baumannii": "Acinetobacter baumannii",
    "crab": "Acinetobacter baumannii",
    "acinetobacter baumannii complex": "Acinetobacter baumannii",
    "acinetobacter baumannii-calcoaceticus complex": "Acinetobacter baumannii",
    "acinetobacter calcoaceticus-baumannii": "Acinetobacter baumannii",
    "acinetibacter": "Acinetobacter",
    "p. aeruginosa": "Pseudomonas aeruginosa",
    "crpa": "Pseudomonas aeruginosa",
    "e. coli": "Escherichia coli",
    "e. cloacae": "Enterobacter cloacae",
    "enterobacteriaceae": "Enterobacterales",
    "enterobacteriales": "Enterobacterales",
    "cre": "Enterobacterales",
    "cpe": "Enterobacterales",
    "enterococci": "Enterococcus",
    "coagulase-negative staphylococcus": "coagulase-negative staphylococci",
    "coagulase-negative staphylococci": "coagulase-negative staphylococci",
    "gram-negative bacteria": "Gram-negative bacteria",
    "gram-positive bacteria": "Gram-positive bacteria",
    "sars-cov-2": "SARS-CoV-2",
    "severe acute respiratory syndrome coronavirus 2": "SARS-CoV-2",
}

# Resistance and pathotype qualifiers are dropped: "carbapenem-resistant Klebsiella pneumoniae",
# "hypervirulent Klebsiella pneumoniae" and "Klebsiella pneumoniae" are counted as one organism.
_ORGANISM_QUALIFIER = re.compile(
    r"^(?:(?:(?:carbapenem|carbapenemase|colistin|tigecycline|multidrug|multi-drug|extensively drug"
    r"|pan-?drug|ESBL|KPC|NDM|OXA-48)[- ](?:resistant|susceptible|producing)"
    r"|uropathogenic|hypervirulent|hypermucoviscous|extraintestinal pathogenic|enteropathogenic"
    r"|enterotoxigenic|enterohemorrhagic|clinical)\s+)+",
    flags=re.IGNORECASE,
)
_GENUS_SUFFIX = re.compile(r"\s+(?:spp\.?|sp\.|species|group)$", flags=re.IGNORECASE)

# --------------------------------------------------------------------------------------------
# Resistance genes
# --------------------------------------------------------------------------------------------

# OXA-48 and its close variants form one epidemiological group ("OXA-48-like").
OXA48_LIKE = {48, 162, 163, 181, 204, 232, 244, 245, 247, 370, 405, 438, 484, 505, 514, 515, 519}

# Ambler class of the common carbapenemase families.
AMBLER_CLASS = {
    "KPC": "A", "GES": "A", "IMI": "A", "SME": "A", "NMC": "A", "FRI": "A",
    "NDM": "B", "VIM": "B", "IMP": "B", "SPM": "B", "GIM": "B", "SIM": "B", "DIM": "B", "AIM": "B",
    "SMB": "B", "TMB": "B",
    "OXA-48-like": "D", "OXA-23": "D", "OXA-24": "D", "OXA-40": "D", "OXA-51": "D",
    "OXA-58": "D", "OXA-143": "D",
}  # fmt: skip

# Families whose variant number is dropped when grouping (KPC-2, KPC-3 -> KPC).
BETA_LACTAMASE_FAMILIES = {
    *(family for family in AMBLER_CLASS if not family.startswith("OXA")),
    "CTX-M", "TEM", "SHV", "CMY", "DHA", "ACT", "PER", "VEB", "BEL", "ACC", "FOX", "MOX",
}  # fmt: skip

CARBAPENEMASE_LABELS = {
    "A": "class A carbapenemase",
    "B": "class B metallo-beta-lactamase",
    "D": "class D carbapenemase (OXA)",
}
OTHER_DETERMINANT = "other resistance determinant"
_GENE_DESCRIPTOR = re.compile(
    r"[\s-]+(?:group|carbapenemase|beta-lactamase|genes?|type|enzyme|family)$", flags=re.IGNORECASE
)

# Names too generic to rank or chart ("infections", "bacteria"); kept in the CSVs.
GENERIC_ENTITY_NAMES: dict[str, set[str]] = {
    "disease": {"bacterial infection"},
    "treatment": GENERIC_TREATMENTS,
    "pathogen": {"bacteria"},
}
# Names left out of rankings of individual entities (generic terms plus drug-class names).
NON_SPECIFIC_NAMES: dict[str, set[str]] = {
    **GENERIC_ENTITY_NAMES,
    "treatment": GENERIC_TREATMENTS | DRUG_CLASS_NAMES,
}

# --------------------------------------------------------------------------------------------
# Functions
# --------------------------------------------------------------------------------------------


def clean_text(text: str) -> str:
    """Unicode-normalise, unify dashes, spell out beta, collapse whitespace, trim punctuation."""
    text = unicodedata.normalize("NFKC", text).replace("­", "")  # drop soft hyphens
    text = _DASHES.sub("-", text).replace("β", "beta")
    return " ".join(text.split()).strip(" .,;:")


def _match_key(text: str) -> str:
    return clean_text(text.casefold())


def is_grounded(mention: str, abstract_key: str) -> bool:
    """True if the mention occurs in the abstract; "A ... B" mentions need each part, in order."""
    position = 0
    parts = [_match_key(part) for part in re.split(r"\s*(?:\.\.\.|…)\s*", mention)]
    if not any(parts):
        return False
    for part in filter(None, parts):
        position = abstract_key.find(part, position)
        if position < 0:
            return False
        position += len(part)
    return True


def _smart_lower(name: str) -> str:
    """Lower-case a name but keep acronyms (tokens with 2+ capitals, e.g. 'COVID-19', 'ICU')."""
    return " ".join(
        token if sum(c.isupper() for c in token) >= 2 else token.lower() for token in name.split()
    )


def normalize_disease(name: str) -> str:
    name = _smart_lower(clean_text(name))
    name = re.sub(r"\binfections\b", "infection", name)
    name = re.sub(r"\bdiseases\b", "disease", name)
    if _ORGANISM_INFECTION.match(name.casefold()):
        return "bacterial infection"
    return DISEASE_SYNONYMS.get(name.casefold(), name)


def normalize_treatment(name: str) -> str:
    name = clean_text(name).lower()
    name = re.sub(r"\s*/\s*", "-", name)  # "ceftazidime/avibactam"
    name = re.sub(r"\s*-\s*", "-", name)  # "ceftazidime - avibactam"
    name = re.sub(r"\s*(?:\+|\bplus\b)\s*", " + ", name)  # "X plus Y" / "X+Y" -> "X + Y"
    name = re.sub(r"\b(first|second|third|fourth|fifth) generation\b", r"\1-generation", name)
    if name.endswith("s") and name[:-1] in GENERIC_TREATMENTS | DRUG_CLASS_NAMES:  # plurals
        name = name[:-1]
    name = TREATMENT_SYNONYMS.get(name, name)
    return re.sub(r"(?<=\w) ([a-z])$", lambda m: f" {m.group(1).upper()}", name)  # polymyxin B


def normalize_pathogen(name: str) -> str:
    name = _ORGANISM_QUALIFIER.sub("", clean_text(name))
    name = _GENUS_SUFFIX.sub("", name)  # "Klebsiella spp" -> "Klebsiella"
    if name.casefold() in PATHOGEN_SYNONYMS:
        return PATHOGEN_SYNONYMS[name.casefold()]
    parts = name.split()
    is_binomial = len(parts) == 2 or (len(parts) == 3 and parts[2].casefold() == "complex")
    if is_binomial and parts[0].isalpha():  # "Genus species": capital genus, lower-case species
        return " ".join([parts[0].capitalize(), *(p.lower() for p in parts[1:])])
    return name[:1].upper() + name[1:]


def gene_family(name: str) -> str:
    """Map a gene/enzyme variant to its family: blaKPC-2 -> KPC, OXA-232 -> OXA-48-like."""
    name = _GENE_DESCRIPTOR.sub("", clean_text(name).replace("△", "Δ"))  # "SHV group" -> "SHV"
    # Gene symbols never contain spaces: "qacE △ 1-sul1" and "qacEΔ1-sul1" are the same gene.
    name = re.sub(r"\s+", "", name)
    name = re.sub(r"^bla[_-]?", "", name, flags=re.IGNORECASE)
    upper = name.upper()
    if match := re.match(r"^OXA-?(\d+)", upper):
        number = int(match.group(1))
        return "OXA-48-like" if number in OXA48_LIKE else f"OXA-{number}"
    if re.match(r"^TET\s*\(X\d*\)", upper):
        return "tet(X)"
    if re.match(r"^MCR-?\d", upper):
        return "mcr"
    if re.match(r"^CTX-?M", upper):  # CTX-M-15, CTXM, CTX-M-1 group
        return "CTX-M"
    # Family prefix followed by a variant, list or separator: KPC-2, NDM-1, KPC-28-31, IMI/NMC-A
    match = re.match(r"^([A-Z]{2,5})(?=$|[-\d/(,])", upper)
    if match and match.group(1) in BETA_LACTAMASE_FAMILIES:
        return match.group(1)
    return re.sub(r"^([a-z]{3})\(([A-Za-z]\d*)\)$", r"\1\2", name)  # mph(E) -> mphE


def carbapenemase_label(family: str) -> str:
    ambler = AMBLER_CLASS.get(family)
    return CARBAPENEMASE_LABELS[ambler] if ambler else OTHER_DETERMINANT


def to_records(pmid: str, abstract: str, entities: ExtractedEntities) -> list[EntityRecord]:
    """Normalise, ground and de-duplicate the entities extracted from one abstract."""
    abstract_key = _match_key(abstract)
    records: dict[tuple[str, str], EntityRecord] = {}

    def add(entity_type: str, name: str, mention: str, category: str = "", context: str = ""):
        if not name:
            return
        record = EntityRecord(
            pmid=pmid,
            entity_type=entity_type,
            name=name,
            mention=" ".join(mention.split()),  # verbatim, only whitespace collapsed
            category=category,
            context=context,
            grounded=is_grounded(mention, abstract_key),
        )
        key = (entity_type, name.casefold())
        existing = records.get(key)
        if existing is None:
            records[key] = record
            return
        # Same entity mentioned twice: keep the strongest evidence.
        if record.grounded and not existing.grounded:
            existing.mention, existing.grounded = record.mention, True
        if context == "therapy":
            existing.context = "therapy"

    for disease in entities.diseases:
        name = normalize_disease(disease.name)
        category = DISEASE_CATEGORY_OVERRIDES.get(name, disease.category)
        add("disease", name, disease.mention, category)
    for treatment in entities.treatments:
        add(
            "treatment",
            normalize_treatment(treatment.name),
            treatment.mention,
            treatment.drug_class,
            treatment.context,
        )
    for pathogen in entities.pathogens:
        add("pathogen", normalize_pathogen(pathogen.name), pathogen.mention)
    for gene in entities.resistance_genes:
        family = gene_family(gene.name)
        add("resistance_gene", family, gene.mention, carbapenemase_label(family))
    return list(records.values())


def harmonize_names(records: Iterable[EntityRecord]) -> None:
    """Give every entity one display spelling across the dataset: its most frequent variant.

    Per-abstract normalisation cannot know that "Covid-19" in one paper and "COVID-19" in another
    are the same; grouping case-insensitively over all papers can.
    """
    records = list(records)
    variants: dict[tuple[str, str], Counter[str]] = defaultdict(Counter)
    for record in records:
        variants[(record.entity_type, record.name.casefold())][record.name] += 1
    for record in records:
        record.name = variants[(record.entity_type, record.name.casefold())].most_common(1)[0][0]
