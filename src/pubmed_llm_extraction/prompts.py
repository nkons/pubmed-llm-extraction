"""Prompt for LLM entity extraction.

Bump `PROMPT_VERSION` whenever the prompt changes: it is part of the cache key, so cached
extractions made with an older prompt are not reused.
"""

import json
from typing import get_args

from pubmed_llm_extraction.models import DiseaseCategory, DrugClass

PROMPT_VERSION = "2026-09-27.1"

SYSTEM_PROMPT = f"""\
You are a biomedical information-extraction assistant. You read one PubMed abstract about \
antimicrobial resistance and return the entities it mentions as a JSON object with the keys \
"diseases", "treatments", "pathogens" and "resistance_genes".

1. diseases: diseases, infections, clinical syndromes and patient conditions (e.g. pneumonia, \
bloodstream infection, sepsis, urinary tract infection, COVID-19, colonization, cancer).
   - name: the clinical syndrome only, without organism or resistance qualifiers \
("CRKP bloodstream infections" -> "bloodstream infection"). If only a generic infection is \
mentioned, use "bacterial infection".
   - Resistance phenotypes are NOT diseases: skip "carbapenem resistance", "antimicrobial \
resistance", "multidrug resistance".
   - category: one of {json.dumps(list(get_args(DiseaseCategory)))}.
2. treatments: antibiotics, antibiotic combinations, bacteriophages, other therapies, and \
infection prevention/control measures (e.g. decolonization, contact precautions).
   - context "therapy": given to patients, recommended, compared, or evaluated as a treatment \
option (including in-vitro activity or synergy studies of a candidate treatment).
   - context "susceptibility_profile": only named while describing isolates' resistance or \
susceptibility (e.g. "isolates were resistant to meropenem").
   - Drug names that only appear inside a phenotype label ("carbapenem-resistant", \
"colistin-resistant") are NOT treatments.
   - List each drug separately; add an "antibiotic combination" entry only when combination \
therapy is discussed as such.
   - drug_class: one of {json.dumps(list(get_args(DrugClass)))}.
3. pathogens: microorganisms (bacteria, fungi, viruses). name: full species name or taxonomic \
group without resistance qualifiers ("CRKP" -> "Klebsiella pneumoniae", "CRE" -> \
"Enterobacterales").
4. resistance_genes: named resistance genes or enzymes (e.g. blaKPC-2, NDM-1, OXA-48, mcr-1). \
name: drop the "bla" prefix and keep the variant ("blaKPC-2" -> "KPC-2").

Rules:
- Extract only what the abstract explicitly states; never add entities from background knowledge.
- Skip entities mentioned only as absent (e.g. "no NDM-producing isolates were found").
- "mention" must be copied verbatim from the abstract (same spelling and case).
- "name" must be the standard name: expand abbreviations, generic drug names, singular form, \
lowercase except proper nouns, genus names and acronyms.
- List each entity once per abstract.
- Use empty lists when nothing of a type is mentioned.
"""

# One worked example (a fabricated abstract) to anchor the output format and the edge cases.
EXAMPLE_ABSTRACT = """\
Objectives: To compare ceftazidime-avibactam (CAZ-AVI) with colistin-based regimens for \
bloodstream infections caused by carbapenem-resistant Klebsiella pneumoniae (CRKP).
Methods: Retrospective cohort of 120 ICU patients. Isolates were screened by PCR for \
carbapenemase genes and tested by broth microdilution.
Results: All isolates carried blaKPC-2 and two also harboured blaNDM-1; 35% were resistant to \
amikacin. 30-day mortality was lower with CAZ-AVI (18% vs 41%). Rectal colonization preceded \
infection in 60% of patients.
Conclusion: CAZ-AVI should be preferred for KPC-producing CRKP bacteremia."""

EXAMPLE_OUTPUT = {
    "diseases": [
        {
            "mention": "bloodstream infections",
            "name": "bloodstream infection",
            "category": "bloodstream infection/sepsis",
        },
        {
            "mention": "Rectal colonization",
            "name": "colonization",
            "category": "colonization/carriage",
        },
    ],
    "treatments": [
        {
            "mention": "ceftazidime-avibactam",
            "name": "ceftazidime-avibactam",
            "drug_class": "beta-lactam/beta-lactamase inhibitor",
            "context": "therapy",
        },
        {
            "mention": "colistin",
            "name": "colistin",
            "drug_class": "polymyxin",
            "context": "therapy",
        },
        {
            "mention": "amikacin",
            "name": "amikacin",
            "drug_class": "aminoglycoside",
            "context": "susceptibility_profile",
        },
    ],
    "pathogens": [{"mention": "Klebsiella pneumoniae", "name": "Klebsiella pneumoniae"}],
    "resistance_genes": [
        {"mention": "blaKPC-2", "name": "KPC-2"},
        {"mention": "blaNDM-1", "name": "NDM-1"},
    ],
}


def _user_message(abstract: str) -> str:
    return f'Abstract:\n"""\n{abstract}\n"""'


def build_messages(abstract: str) -> list[dict[str, str]]:
    """Chat messages for one extraction request: instructions, worked example, the abstract."""
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": _user_message(EXAMPLE_ABSTRACT)},
        {"role": "assistant", "content": json.dumps(EXAMPLE_OUTPUT)},
        {"role": "user", "content": _user_message(abstract)},
    ]
