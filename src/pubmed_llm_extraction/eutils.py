"""Fallback data source: NCBI E-utilities, the official programmatic interface to PubMed.

Used when the PubMed web page cannot be scraped (e.g. a bot challenge). The web search URL is
translated into an equivalent E-utilities query; for the default search both return the
same 169 papers.
"""

import logging
import re
import time
from urllib.parse import parse_qs, urlsplit

import httpx
from lxml import etree

from pubmed_llm_extraction.config import Settings
from pubmed_llm_extraction.geography import country_from_affiliation
from pubmed_llm_extraction.models import Paper, ScrapeResult, pubmed_url
from pubmed_llm_extraction.net import request_with_retries

logger = logging.getLogger(__name__)

EUTILS_BASE = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils"
EFETCH_BATCH_SIZE = 200
MAX_RESULTS = 10_000

# PubMed web-UI filter tokens -> equivalent E-utilities query clauses.
FILTER_TO_QUERY = {
    "simsearch1.fha": "hasabstract",
    "simsearch2.ffrft": "free full text[sb]",
    "simsearch3.fft": "full text[sb]",
    "hum_ani.humans": "humans[mh]",
    "hum_ani.animal": "animals[mh]",
    "lang.english": "english[la]",
    "pubt.review": "review[pt]",
    "pubt.systematicreview": "systematic review[pt]",
    "pubt.meta-analysis": "meta-analysis[pt]",
    "pubt.clinicaltrial": "clinical trial[pt]",
    "pubt.randomizedcontrolledtrial": "randomized controlled trial[pt]",
}


def search_url_to_query(search_url: str) -> str:
    """Translate a PubMed web search URL into an E-utilities `term`.

    >>> search_url_to_query("https://pubmed.ncbi.nlm.nih.gov/?term=a+b&filter=hum_ani.humans")
    '(a b) AND humans[mh]'
    """
    params = parse_qs(urlsplit(search_url).query)
    clauses = [f"({params.get('term', [''])[0].strip()})"]
    for token in params.get("filter", []):
        if token.startswith(("dates.", "years.")):  # dates.2022/1/1-2022/1/30, years.2020-2022
            start, _, end = token.split(".", 1)[1].partition("-")
            clauses.append(f"{start}:{end}[dp]")
        elif token in FILTER_TO_QUERY:
            clauses.append(FILTER_TO_QUERY[token])
        else:
            logger.warning("Filter %r has no known E-utilities equivalent and is ignored", token)
    return " AND ".join(clauses)


class EutilsError(Exception):
    """E-utilities answered with something that could not be parsed."""


class EutilsClient:
    def __init__(self, settings: Settings, client: httpx.Client):
        self._settings = settings
        self._client = client

    def _params(self, **extra: str | int) -> dict[str, str | int]:
        params: dict[str, str | int] = {"db": "pubmed", "tool": "pubmed-llm-extraction", **extra}
        if self._settings.ncbi_api_key:
            params["api_key"] = self._settings.ncbi_api_key.get_secret_value()
        return params

    def fetch(self, search_url: str, max_papers: int | None = None) -> ScrapeResult:
        query = search_url_to_query(search_url)
        logger.info("Querying E-utilities: %s", query)
        pmids, total = self.search(query, max_papers or MAX_RESULTS)
        papers = self.fetch_details(pmids)
        logger.info("Fetched %d papers from E-utilities (%d results reported)", len(papers), total)
        return ScrapeResult(papers=papers, source="eutils", total_found=total)

    def search(self, query: str, limit: int) -> tuple[list[str], int]:
        response = request_with_retries(
            self._client,
            "GET",
            f"{EUTILS_BASE}/esearch.fcgi",
            params=self._params(term=query, retmode="json", retmax=limit, sort="relevance"),
            max_attempts=self._settings.http_max_retries,
        )
        try:
            result = response.json()["esearchresult"]
            return result["idlist"], int(result["count"])
        except (ValueError, KeyError, TypeError) as exc:
            raise EutilsError(f"unexpected ESearch response: {exc!r}") from exc

    def fetch_details(self, pmids: list[str]) -> list[Paper]:
        papers: list[Paper] = []
        for start in range(0, len(pmids), EFETCH_BATCH_SIZE):
            if start:
                time.sleep(0.4)  # NCBI allows 3 requests/second without an API key
            response = request_with_retries(
                self._client,
                "POST",
                f"{EUTILS_BASE}/efetch.fcgi",
                data=self._params(
                    id=",".join(pmids[start : start + EFETCH_BATCH_SIZE]), retmode="xml"
                ),
                max_attempts=self._settings.http_max_retries,
            )
            papers.extend(parse_efetch_xml(response.content))
        return papers


def _all_text(node: etree._Element | None) -> str:
    """Text of an element including inline markup such as <i> or <sup>, whitespace collapsed."""
    return " ".join("".join(node.itertext()).split()) if node is not None else ""


def parse_efetch_xml(xml: bytes) -> list[Paper]:
    """Parse an EFetch `PubmedArticleSet` document into papers (raises EutilsError)."""
    parser = etree.XMLParser(resolve_entities=False, no_network=True)  # no XXE
    try:
        root = etree.fromstring(xml, parser=parser)
        return [_parse_pubmed_article(node) for node in root.iter("PubmedArticle")]
    except (etree.XMLSyntaxError, AttributeError, ValueError) as exc:
        raise EutilsError(f"unexpected EFetch response: {exc}") from exc


def _parse_pubmed_article(node: etree._Element) -> Paper:
    citation = node.find("MedlineCitation")
    article = citation.find("Article")
    pmid = (citation.findtext("PMID") or "").strip()

    sections = []
    for part in article.findall("Abstract/AbstractText"):
        text, label = _all_text(part), part.get("Label")
        if text:
            sections.append(f"{label.capitalize()}: {text}" if label else text)

    publication_date, year = _format_pub_date(article.find("Journal/JournalIssue/PubDate"))
    doi = next(
        (
            e.text.strip()
            for e in article.findall("ELocationID")
            if e.get("EIdType") == "doi" and e.text
        ),
        None,
    )
    authors = []
    for author in article.findall("AuthorList/Author"):
        name = author.findtext("CollectiveName") or " ".join(
            part for part in (author.findtext("ForeName"), author.findtext("LastName")) if part
        )
        if name:
            authors.append(name)

    title = _all_text(article.find("ArticleTitle"))
    return Paper(
        pmid=pmid,
        title=title[:-1] if title.endswith(".") else title,  # match the web page's title style
        url=pubmed_url(pmid),
        abstract="\n".join(sections),
        journal=article.findtext("Journal/Title"),
        publication_date=publication_date,
        publication_year=year,
        doi=doi,
        authors=authors,
        country=country_from_affiliation(
            article.findtext("AuthorList/Author/AffiliationInfo/Affiliation")
        ),
    )


def _format_pub_date(node: etree._Element | None) -> tuple[str | None, int | None]:
    """PubDate is either Year/Month/Day parts or a free-text MedlineDate ('2022 Jan-Feb')."""
    if node is None:
        return None, None
    medline_date = node.findtext("MedlineDate")
    if medline_date:
        year = re.search(r"\d{4}", medline_date)
        return medline_date, int(year.group(0)) if year else None
    parts = [p for p in (node.findtext(t) for t in ("Year", "Month", "Day")) if p]
    year = int(parts[0]) if parts and parts[0].isdigit() else None
    return (" ".join(parts) or None), year
