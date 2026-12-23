"""
Optional NewsData.io API scraper.
Automatically skipped if NEWS_DATA_API is not set in .env.
Respects the free-tier 100-char query length limit.
"""
import logging
from typing import Dict, List

from data_collection.config import NEWS_DATA_API, REQUEST_TIMEOUT
from data_collection.scrapers.base import create_session, extract_domain, parse_timestamp

logger = logging.getLogger(__name__)
API_URL = "https://newsdata.io/api/1/latest"
QUERY = '("Indian Army" OR "Indian Navy" OR "IAF" OR "DRDO" OR missile OR UAV)'


def fetch_newsdata(max_pages: int = 1) -> List[Dict]:
    if not NEWS_DATA_API:
        return []
    session = create_session(accept="application/json")
    out: List[Dict] = []
    next_page = None

    for _ in range(max_pages):
        params = {"apikey": NEWS_DATA_API, "country": "in", "language": "en", "q": QUERY}
        if next_page:
            params["page"] = next_page
        try:
            resp = session.get(API_URL, params=params, timeout=REQUEST_TIMEOUT)
            resp.raise_for_status()
            payload = resp.json()
        except Exception as exc:
            logger.debug("NewsData failed: %s", exc)
            break

        if payload.get("status") != "success":
            break
        for art in payload.get("results", []) or []:
            link = (art.get("link") or "").strip()
            title = (art.get("title") or "").strip()
            if not link or not title:
                continue
            creators = art.get("creator") or []
            if isinstance(creators, str):
                creators = [creators]
            out.append({
                "collector_name": "newsdata_api",
                "original_url": link,
                "resolved_url": link,
                "title": title,
                "description": art.get("description") or "",
                "full_text": art.get("content") or "",
                "source_name": art.get("source_name") or extract_domain(link),
                "source_domain": extract_domain(art.get("source_url") or link),
                "source_home_url": art.get("source_url") or "",
                "source_type": "mainstream_news",
                "published_at": parse_timestamp(art.get("pubDate")),
                "thumbnail_url": art.get("image_url"),
                "sentiment": art.get("sentiment"),
                "authors": [c.strip() for c in creators if c and isinstance(c, str)],
                "editors": [],
                "keywords": art.get("keywords") or [],
                "matched_query": "newsdata:india_defence",
                "raw_payload_json": art,
            })
        next_page = payload.get("nextPage")
        if not next_page:
            break
    return out


def get_newsdata_tasks(max_pages: int = 1):
    if not NEWS_DATA_API:
        return []
    return [("newsdata:india_defence", lambda: fetch_newsdata(max_pages=max_pages))]
