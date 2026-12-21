"""
Optional Guardian Open Platform API scraper.
Automatically skipped if THE_GUARDIAN_API is not set in .env.
"""
import logging
from datetime import datetime, timedelta, timezone
from typing import Dict, List

from data_collection.config import REQUEST_TIMEOUT, THE_GUARDIAN_API
from data_collection.scrapers.base import create_session, parse_timestamp

logger = logging.getLogger(__name__)
GUARDIAN_API_URL = "https://content.guardianapis.com/search"

QUERIES = [
    ("guardian_india", 'India AND (defence OR defense OR military OR army OR navy OR border OR missile OR drone OR geopolitics)'),
    ("guardian_eu_us", '(NATO OR "European Union" OR Pentagon) AND (missile OR drone OR aerospace OR bilateral OR India OR China)'),
]


def fetch_guardian_query(pack_name: str, query: str, days_back: int = 14, page_size: int = 30) -> List[Dict]:
    if not THE_GUARDIAN_API:
        return []
    now_utc = datetime.now(timezone.utc)
    params = {
        "api-key": THE_GUARDIAN_API,
        "q": query,
        "section": "world|politics|business|technology|science",
        "from-date": (now_utc - timedelta(days=days_back)).strftime("%Y-%m-%d"),
        "to-date": now_utc.strftime("%Y-%m-%d"),
        "show-fields": "headline,trailText,byline,publication,bodyText,thumbnail,wordcount,lastModified",
        "show-tags": "keyword,contributor",
        "order-by": "newest",
        "page-size": min(page_size, 50),
    }
    session = create_session(accept="application/json")
    try:
        resp = session.get(GUARDIAN_API_URL, params=params, timeout=REQUEST_TIMEOUT)
        resp.raise_for_status()
        results = resp.json().get("response", {}).get("results", [])
    except Exception as exc:
        logger.debug("Guardian [%s] failed: %s", pack_name, exc)
        return []

    out: List[Dict] = []
    for art in results:
        fields = art.get("fields", {}) or {}
        tags = art.get("tags", []) or []
        contributors = [t.get("webTitle") for t in tags if t.get("type") == "contributor" and t.get("webTitle")]
        keywords = [t.get("webTitle") for t in tags if t.get("type") == "keyword" and t.get("webTitle")]
        byline = (fields.get("byline") or "").strip()
        authors = contributors or ([byline] if byline else [])

        out.append({
            "collector_name": "guardian_api",
            "original_url": art.get("webUrl", ""),
            "resolved_url": art.get("webUrl", ""),
            "title": art.get("webTitle") or fields.get("headline", ""),
            "description": fields.get("trailText", ""),
            "full_text": fields.get("bodyText", ""),
            "source_name": "The Guardian",
            "source_domain": "theguardian.com",
            "source_home_url": "https://www.theguardian.com",
            "source_country": "UK",
            "source_type": "mainstream_news",
            "section_name": art.get("sectionName"),
            "perspective_note": "UK international journalism and strategic commentary",
            "published_at": parse_timestamp(art.get("webPublicationDate")),
            "modified_at": parse_timestamp(fields.get("lastModified")),
            "thumbnail_url": fields.get("thumbnail"),
            "authors": authors,
            "editors": [],
            "keywords": keywords[:25],
            "matched_query": f"guardian:{pack_name}",
            "raw_payload_json": {
                "id": art.get("id"),
                "sectionName": art.get("sectionName"),
                "webPublicationDate": art.get("webPublicationDate"),
                "byline": byline,
                "contributors": contributors,
                "keywords": keywords,
            },
        })
    return out


def get_guardian_tasks(days_back: int = 14, page_size: int = 30):
    if not THE_GUARDIAN_API:
        return []
    return [
        (f"guardian:{n}", lambda name=n, q=qry: fetch_guardian_query(name, q, days_back=days_back, page_size=page_size))
        for n, qry in QUERIES
    ]
