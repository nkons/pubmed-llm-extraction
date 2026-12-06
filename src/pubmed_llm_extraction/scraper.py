"""Scrape papers from a PubMed search-results URL.

Strategy (verified against the live site):
* The search page accepts `format=abstract&size=200`, which renders up to 200 results per page
  *including their full abstracts*. The 169 papers of the default search therefore need a
  single request - no need to visit each article page (those are behind a bot challenge).
* If PubMed serves a bot/cookie challenge or an unexpected layout instead, we fall back to the
  official NCBI E-utilities API with an equivalent query (see `eutils.py`).
"""

import logging
import re
from types import TracebackType
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

import httpx
from bs4 import BeautifulSoup, Tag

from pubmed_llm_extraction.config import Settings
from pubmed_llm_extraction.eutils import EutilsClient, EutilsError
from pubmed_llm_extraction.geography import country_from_affiliation
from pubmed_llm_extraction.models import Paper, ScrapeResult, pubmed_url
from pubmed_llm_extraction.net import create_http_client, request_with_retries

logger = logging.getLogger(__name__)

PUBMED_HOST = "pubmed.ncbi.nlm.nih.gov"
PAGE_SIZES = (10, 20, 50, 100, 200)  # page sizes offered by the PubMed web UI
MAX_PAGES = 50  # PubMed only exposes the first 10,000 results of any search


class ScrapeError(Exception):
    """The search results could not be retrieved or parsed."""


class BlockedError(ScrapeError):
    """PubMed served a bot/cookie challenge page instead of search results."""


class InvalidSearchURLError(ValueError):
    """The given URL is not a PubMed search URL (a ValueError, so request validation reports it)."""


def validate_search_url(url: str) -> str:
    """Ensure `url` is a PubMed search URL with a search term; return it stripped."""
    url = url.strip()
    parts = urlsplit(url)
    if parts.scheme not in ("http", "https") or parts.hostname != PUBMED_HOST:
        raise InvalidSearchURLError(
            f"Expected a PubMed search URL on https://{PUBMED_HOST}/, got {url!r}"
        )
    if not dict(parse_qsl(parts.query)).get("term", "").strip():
        raise InvalidSearchURLError(
            "The PubMed search URL must contain a non-empty 'term' parameter"
        )
    return url


def build_page_url(search_url: str, page: int, page_size: int = 200) -> str:
    """Return the URL of one results page in 'abstract' format, keeping the user's filters."""
    parts = urlsplit(search_url)
    params = [
        (key, value)
        for key, value in parse_qsl(parts.query, keep_blank_values=True)
        if key not in {"format", "size", "page"}
    ]
    params += [("format", "abstract"), ("size", str(page_size)), ("page", str(page))]
    return urlunsplit(parts._replace(scheme="https", query=urlencode(params)))


def _text(node: Tag | None) -> str:
    """Visible text of a node with whitespace collapsed ('' for a missing node).

    No separator is inserted between child nodes: inline markup such as `bla<sub>KPC</sub>`
    or `<i>A. baumannii</i>.` must read "blaKPC" / "A. baumannii." exactly as in the source.
    """
    return " ".join(node.get_text().split()) if node else ""


def parse_search_page(html: str) -> tuple[int, list[Paper]]:
    """Parse one results page. Returns (total results reported by PubMed, papers on the page)."""
    soup = BeautifulSoup(html, "lxml")
    count_meta = soup.select_one('meta[name="log_resultcount"]')
    articles = soup.select("div.results-article")
    if count_meta is None and not articles:
        lowered = html.lower()
        if "challenge" in lowered or "cookies" in lowered:
            raise BlockedError("PubMed returned a bot-protection (cookie/JS challenge) page")
        raise ScrapeError("Unrecognised PubMed page layout: no search results found")
    total = int(count_meta["content"]) if count_meta else len(articles)
    if total and not articles:
        # The count is there but no result blocks: PubMed changed its markup.
        raise ScrapeError(
            f"PubMed reports {total} results but none could be parsed (page layout changed?)"
        )
    return total, [parse_article(article) for article in articles]


def _first_affiliation(node: Tag) -> str:
    item = node.select_one("div.affiliations li")
    if item is None:
        return ""
    key = item.select_one("sup")
    if key is not None:
        key.extract()  # the affiliation number
    return _text(item)


def parse_article(node: Tag) -> Paper:
    """Parse one `div.results-article` block of an abstract-format results page."""
    pmid = _text(node.select_one("strong.current-id"))
    if not pmid:
        link = node.select_one("h1.heading-title a[data-article-id]")
        pmid = link["data-article-id"] if link else ""
    if not pmid:
        raise ScrapeError("Found a search result without a PubMed ID")

    abstract = ""
    abstract_node = node.select_one("div.abstract-content.selected")  # English abstract
    if abstract_node:
        # Structured abstracts have one <p> per section, each starting with e.g. "Methods:".
        paragraphs = [_text(p) for p in abstract_node.select("p")] or [_text(abstract_node)]
        abstract = "\n".join(p for p in paragraphs if p)

    journal_button = node.select_one("button.journal-actions-trigger")
    journal = (journal_button.get("title") or _text(journal_button)) if journal_button else None

    # Citation looks like "2022 Feb 12;399(10325):629-655." or "2022 Mar:28:161-167."
    citation = _text(node.select_one("span.cit"))
    publication_date = re.split(r"[;:]", citation, maxsplit=1)[0].strip(" .") or None
    year = re.search(r"\b(?:19|20)\d{2}\b", citation)

    doi = re.search(r"10\.\d{4,9}/\S+", _text(node.select_one("span.citation-doi")))

    authors_list = node.select_one(".authors-list")
    authors = (
        list(dict.fromkeys(_text(a) for a in authors_list.select("a.full-name")))
        if authors_list
        else []
    )

    return Paper(
        pmid=pmid,
        title=_text(node.select_one("h1.heading-title")),
        url=pubmed_url(pmid),
        abstract=abstract,
        journal=journal or None,
        publication_date=publication_date,
        publication_year=int(year.group(0)) if year else None,
        doi=doi.group(0).rstrip(".") if doi else None,
        authors=authors,
        country=country_from_affiliation(_first_affiliation(node)),
    )


class PubMedScraper:
    """Fetch all papers of a PubMed search, from the web page or (fallback) E-utilities.

    Use as a context manager (or call `close()`) to release the HTTP connection pool.
    """

    def __init__(self, settings: Settings, client: httpx.Client | None = None):
        self._settings = settings
        self._owns_client = client is None
        self._client = client or create_http_client(settings)
        self._eutils = EutilsClient(settings, self._client)

    def __enter__(self) -> "PubMedScraper":
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        self.close()

    def fetch(self, search_url: str, max_papers: int | None = None) -> ScrapeResult:
        search_url = validate_search_url(search_url)
        try:
            return self._fetch_html(search_url, max_papers)
        except (ScrapeError, httpx.HTTPError) as exc:
            logger.warning(
                "Scraping the PubMed web page failed (%s); falling back to NCBI E-utilities", exc
            )
        try:
            return self._eutils.fetch(search_url, max_papers)
        except (httpx.HTTPError, EutilsError) as exc:
            raise ScrapeError(
                f"PubMed web scraping and the E-utilities fallback both failed: {exc}"
            ) from exc

    def _fetch_html(self, search_url: str, max_papers: int | None) -> ScrapeResult:
        # Use the smallest page size that covers `max_papers` to avoid downloading 200 abstracts
        # when only a handful are requested.
        page_size = next((s for s in PAGE_SIZES if max_papers and s >= max_papers), PAGE_SIZES[-1])
        papers: dict[str, Paper] = {}
        total = 0
        for page in range(1, MAX_PAGES + 1):
            logger.info("Fetching PubMed results page %d (up to %d results)", page, page_size)
            response = request_with_retries(
                self._client,
                "GET",
                build_page_url(search_url, page, page_size),
                max_attempts=self._settings.http_max_retries,
            )
            total, batch = parse_search_page(response.text)
            before = len(papers)
            for paper in batch:
                papers.setdefault(paper.pmid, paper)
            no_progress = len(papers) == before  # empty or repeated page: stop, don't spin
            if no_progress or len(papers) >= total or (max_papers and len(papers) >= max_papers):
                break

        items = list(papers.values())[:max_papers] if max_papers else list(papers.values())
        logger.info("Scraped %d papers (PubMed reports %d results)", len(items), total)
        return ScrapeResult(papers=items, source="pubmed_html", total_found=total)

    def close(self) -> None:
        if self._owns_client:
            self._client.close()
