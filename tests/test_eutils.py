import logging

import pytest

from pubmed_llm_extraction.config import DEFAULT_SEARCH_URL
from pubmed_llm_extraction.eutils import EutilsError, parse_efetch_xml, search_url_to_query
from tests.conftest import FIXTURES


def test_default_search_translates_to_equivalent_query():
    assert search_url_to_query(DEFAULT_SEARCH_URL) == (
        "(carbapenem resistance) AND 2022/1/1:2022/1/30[dp] AND hasabstract "
        "AND free full text[sb] AND humans[mh]"
    )


def test_unknown_filters_are_ignored_with_a_warning(caplog):
    with caplog.at_level(logging.WARNING):
        query = search_url_to_query("https://pubmed.ncbi.nlm.nih.gov/?term=x&filter=mystery.1")
    assert query == "(x)"
    assert "mystery.1" in caplog.text


def test_parse_efetch_xml():
    papers = parse_efetch_xml((FIXTURES / "efetch_sample.xml").read_bytes())

    assert [p.pmid for p in papers] == ["34851134", "35021124"]
    structured = papers[1]
    assert structured.abstract.startswith("Objectives: The prevalence and molecular epidemiology")
    assert "\nMethods: " in structured.abstract
    assert not structured.title.endswith(".")
    assert structured.journal == "Journal of global antimicrobial resistance"
    assert structured.publication_date == "2022 Mar"
    assert structured.publication_year == 2022
    assert structured.doi == "10.1016/j.jgar.2022.01.005"
    assert structured.country == "China"
    assert papers[0].authors[0] == "Jing Yang"


@pytest.mark.parametrize(
    "xml",
    [
        b"<PubmedArticleSet><PubmedArticle>",  # truncated
        b"<PubmedArticleSet><PubmedArticle><MedlineCitation/></PubmedArticle></PubmedArticleSet>",
    ],
    ids=["malformed", "missing-article"],
)
def test_bad_efetch_documents_raise_eutils_error(xml):
    with pytest.raises(EutilsError):
        parse_efetch_xml(xml)
