"""
The Maritime Executive scraper (ported & enhanced from Defence_News_Agent).
Extracts title, URL, author, date, excerpt, and thumbnail from search pages.
"""
import logging
from typing import Dict, List
from urllib.parse import urljoin

from bs4 import BeautifulSoup

from data_collection.config import REQUEST_TIMEOUT
from data_collection.scrapers.base import create_session, parse_timestamp

logger = logging.getLogger(__name__)
BASE_URL = "https://maritime-executive.com"
SEARCH_URL = "https://maritime-executive.com/search"

DEFAULT_QUERIES = [
    "India",
    "Indian Navy",
    "maritime security",
    "geopolitics",
    "European Union",
]


def fetch_maritime_query(query: str, max_pages: int = 1) -> List[Dict]:
    session = create_session()
    results: List[Dict] = []
    seen = set()

    for page in range(1, max_pages + 1):
        params = {"key": query}
        if page > 1:
            params["page"] = page
        try:
            resp = session.get(SEARCH_URL, params=params, timeout=REQUEST_TIMEOUT)
            if resp.status_code != 200:
                break
            soup = BeautifulSoup(resp.text, "html.parser")
            cards = soup.select("div.article-item")
            if not cards:
                break

            for card in cards:
                a_el = card.select_one("div.article-content h2 a")
                if not a_el:
                    continue
                title = a_el.get_text(strip=True)
                href = a_el.get("href", "").strip()
                if not href or not title:
                    continue
                full_url = urljoin(BASE_URL, href)
                if full_url in seen:
                    continue
                seen.add(full_url)

                author_el = card.select_one("div.article-author")
                author = author_el.get_text().replace("By", "").strip() if author_el else ""
                date_el = card.select_one("div.article-date")
                date_raw = date_el.get_text(strip=True) if date_el else ""
                excerpt_el = card.select_one("div.article-excerpt")
                excerpt = excerpt_el.get_text(strip=True) if excerpt_el else ""
                img_el = card.select_one("div.article-image img")
                img_url = img_el.get("src", "") if img_el else ""

                results.append({
                    "collector_name": "maritime_executive",
                    "original_url": full_url,
                    "resolved_url": full_url,
                    "title": title,
                    "description": excerpt,
                    "full_text": "",
                    "source_name": "The Maritime Executive",
                    "source_domain": "maritime-executive.com",
                    "source_home_url": BASE_URL,
                    "source_country": "USA",
                    "source_type": "defence_journal",
                    "perspective_note": "Maritime security, naval operations, shipping lanes, and global trade",
                    "published_at": parse_timestamp(date_raw),
                    "thumbnail_url": img_url,
                    "authors": [author] if author else [],
                    "editors": [],
                    "matched_query": f"maritime:{query}",
                    "raw_payload_json": {
                        "title": title,
                        "url": full_url,
                        "date": date_raw,
                        "author": author,
                        "excerpt": excerpt,
                    },
                })
        except Exception as exc:
            logger.debug("Maritime Exec [%s] page %d failed: %s", query, page, exc)
            break

    return results


def get_maritime_tasks(max_pages: int = 1):
    return [
        (f"maritime:{q}", lambda qry=q: fetch_maritime_query(qry, max_pages=max_pages))
        for q in DEFAULT_QUERIES
    ]
