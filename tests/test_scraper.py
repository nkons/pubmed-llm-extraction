import json
from urllib.parse import parse_qs, urlsplit

import httpx
import pytest

from pubmed_llm_extraction.config import DEFAULT_SEARCH_URL
from pubmed_llm_extraction.scraper import (
    BlockedError,
    InvalidSearchURLError,
    PubMedScraper,
    ScrapeError,
    build_page_url,
    parse_search_page,
    validate_search_url,
)
from tests.conftest import FIXTURES

SEARCH_PAGE = (FIXTURES / "search_abstract_page.html").read_text("utf-8")
CHALLENGE_PAGE = (FIXTURES / "challenge_page.html").read_text("utf-8")
EFETCH_XML = (FIXTURES / "efetch_sample.xml").read_bytes()
FIXTURE_PMIDS = ["34851134", "35633330", "35112586"]


def test_parse_search_page_extracts_all_fields():
    total, papers = parse_search_page(SEARCH_PAGE)

    assert total == 3
    assert [p.pmid for p in papers] == FIXTURE_PMIDS
    paper = papers[0]
    assert paper.title.startswith("Klebsiella oxytoca Complex: Update on Taxonomy")
    assert paper.url == "https://pubmed.ncbi.nlm.nih.gov/34851134/"
    assert paper.journal == "Clinical microbiology reviews"
    assert paper.publication_date == "2022 Jan 19"
    assert paper.publication_year == 2022
    assert paper.doi == "10.1128/CMR.00006-21"
    assert paper.authors[:2] == ["Jing Yang", "Haiyan Long"]
    assert paper.abstract.startswith("Klebsiella oxytoca is actually a complex of nine species")
    assert [p.country for p in papers] == ["China", "Ukraine", "Turkey"]


def test_inline_markup_is_not_split_by_spaces():
    # "bla<sub>OXY</sub>," must read "blaOXY," - exactly as E-utilities returns it.
    _, papers = parse_search_page(SEARCH_PAGE)
    assert "intrinsic blaOXY, many genes" in papers[0].abstract


def test_structured_abstract_keeps_one_line_per_section():
    _, papers = parse_search_page(SEARCH_PAGE)
    lines = papers[1].abstract.split("\n")
    assert len(lines) > 1
    assert all(line.split(":")[0].replace(" ", "").isalpha() for line in lines)


def test_challenge_page_is_detected():
    with pytest.raises(BlockedError):
        parse_search_page(CHALLENGE_PAGE)


def test_unknown_layout_is_an_error():
    with pytest.raises(ScrapeError):
        parse_search_page("<html><body><p>Hello</p></body></html>")


def test_layout_change_with_a_result_count_is_detected():
    # The count meta tag survives a redesign, but the result blocks are renamed.
    page = SEARCH_PAGE.replace("results-article", "result-card")
    with pytest.raises(ScrapeError, match="layout"):
        parse_search_page(page)


def test_build_page_url_keeps_filters_and_sets_paging():
    url = build_page_url(DEFAULT_SEARCH_URL + "&format=summary&page=7", page=2, page_size=50)
    query = parse_qs(urlsplit(url).query)

    assert query["term"] == ["carbapenem resistance"]
    assert query["filter"] == [
        "dates.2022/1/1-2022/1/30",
        "simsearch1.fha",
        "simsearch2.ffrft",
        "hum_ani.humans",
    ]
    assert query["format"] == ["abstract"]
    assert query["size"] == ["50"]
    assert query["page"] == ["2"]


@pytest.mark.parametrize(
    "url",
    [
        "https://example.com/?term=carbapenem",
        "https://pubmed.ncbi.nlm.nih.gov/?filter=hum_ani.humans",
        "ftp://pubmed.ncbi.nlm.nih.gov/?term=x",
    ],
)
def test_validate_search_url_rejects_invalid_urls(url):
    with pytest.raises(InvalidSearchURLError):
        validate_search_url(url)


def _scraper(settings, handler) -> tuple[PubMedScraper, list[httpx.Request]]:
    requests: list[httpx.Request] = []

    def recording_handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return handler(request)

    client = httpx.Client(transport=httpx.MockTransport(recording_handler))
    return PubMedScraper(settings, client=client), requests


def test_fetch_follows_pages_until_all_results_are_collected(settings):
    page_one = SEARCH_PAGE.replace('content="3"', 'content="6"')
    page_two = page_one
    for i, pmid in enumerate(FIXTURE_PMIDS):  # same markup, three different papers
        page_two = page_two.replace(pmid, f"9000000{i}")

    def handler(request: httpx.Request) -> httpx.Response:
        page = parse_qs(request.url.query.decode())["page"][0]
        return httpx.Response(200, text=page_one if page == "1" else page_two)

    scraper, requests = _scraper(settings, handler)
    result = scraper.fetch(DEFAULT_SEARCH_URL)

    assert len(requests) == 2
    assert [p.pmid for p in result.papers] == [*FIXTURE_PMIDS, "90000000", "90000001", "90000002"]


def test_fetch_stops_when_a_page_adds_nothing_new(settings):
    page = SEARCH_PAGE.replace('content="3"', 'content="400"')  # pretend there are more pages
    scraper, requests = _scraper(settings, lambda r: httpx.Response(200, text=page))

    result = scraper.fetch(DEFAULT_SEARCH_URL)

    assert result.source == "pubmed_html"
    assert len(result.papers) == 3
    assert len(requests) == 2  # page 2 repeated page 1, so pagination stopped


def test_fetch_uses_a_small_page_for_max_papers(settings):
    scraper, requests = _scraper(settings, lambda r: httpx.Response(200, text=SEARCH_PAGE))

    result = scraper.fetch(DEFAULT_SEARCH_URL, max_papers=2)

    assert [p.pmid for p in result.papers] == FIXTURE_PMIDS[:2]
    assert parse_qs(requests[0].url.query.decode())["size"] == ["10"]


def _eutils_handler(first_page: str, efetch: bytes = EFETCH_XML):
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.host == "pubmed.ncbi.nlm.nih.gov":
            return httpx.Response(200, text=first_page)
        if request.url.path.endswith("esearch.fcgi"):
            body = {"esearchresult": {"count": "2", "idlist": ["34851134", "35021124"]}}
            return httpx.Response(200, text=json.dumps(body))
        return httpx.Response(200, content=efetch)

    return handler


@pytest.mark.parametrize(
    "first_page",
    [CHALLENGE_PAGE, SEARCH_PAGE.replace("results-article", "result-card")],
    ids=["bot-challenge", "layout-change"],
)
def test_fetch_falls_back_to_eutils(settings, first_page):
    scraper, requests = _scraper(settings, _eutils_handler(first_page))
    result = scraper.fetch(DEFAULT_SEARCH_URL)

    assert result.source == "eutils"
    assert result.total_found == 2
    assert [p.pmid for p in result.papers] == ["34851134", "35021124"]
    term = parse_qs(requests[1].url.query.decode())["term"][0]
    assert "humans[mh]" in term


def test_unparsable_eutils_response_is_a_scrape_error(settings):
    scraper, _ = _scraper(settings, _eutils_handler(CHALLENGE_PAGE, efetch=b"<not xml"))
    with pytest.raises(ScrapeError, match="both failed"):
        scraper.fetch(DEFAULT_SEARCH_URL)


def test_fetch_reports_when_both_sources_fail(settings):
    scraper, _ = _scraper(settings, lambda r: httpx.Response(404, text="not found"))
    with pytest.raises(ScrapeError, match="both failed"):
        scraper.fetch(DEFAULT_SEARCH_URL)


def test_scraper_closes_only_its_own_client(settings):
    injected = httpx.Client(transport=httpx.MockTransport(lambda r: httpx.Response(200)))
    with PubMedScraper(settings, client=injected):
        pass
    assert not injected.is_closed

    with PubMedScraper(settings) as scraper:
        own = scraper._client
    assert own.is_closed
