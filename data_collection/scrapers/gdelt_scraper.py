"""
GDELT 2.0 Doc API scraper (free, no API key required).
Queries multiple geopolitical, defence, neighbour, EU/USA, and technology packs.
"""
import logging
import time
from datetime import datetime, timedelta, timezone
from typing import Dict, List

from data_collection.config import GDELT_QUERY_PACKS, REQUEST_TIMEOUT
from data_collection.scrapers.base import create_session, extract_domain, parse_timestamp

logger = logging.getLogger(__name__)
API_URL = "https://api.gdeltproject.org/api/v2/doc/doc"


def fetch_gdelt_pack(pack_name: str, query: str, days_back: int = 10, max_records: int = 100) -> List[Dict]:
    end = datetime.now(timezone.utc).replace(second=0, microsecond=0)
    start = end - timedelta(days=days_back)
    params = {
        "query": query,
        "mode": "artlist",
        "format": "json",
        "maxrecords": str(min(max_records, 250)),
        "sort": "datedesc",
        "startdatetime": start.strftime("%Y%m%d%H%M%S"),
        "enddatetime": end.strftime("%Y%m%d%H%M%S"),
    }
    session = create_session(accept="application/json")

    payload = None
    for attempt in range(3):
        try:
            resp = session.get(API_URL, params=params, timeout=max(REQUEST_TIMEOUT, 35))
            if resp.status_code == 429:
                time.sleep(5 * (attempt + 1))
                continue
            resp.raise_for_status()
            payload = resp.json()
            break
        except Exception as exc:
            logger.debug("GDELT [%s] attempt %d failed: %s", pack_name, attempt + 1, exc)
            if attempt < 2:
                time.sleep(3 * (attempt + 1))

    if not payload:
        return []

    out: List[Dict] = []
    for art in payload.get("articles", []) or []:
        url = (art.get("url") or "").strip()
        title = (art.get("title") or "").strip()
        if not url or not title:
            continue
        domain = (art.get("domain") or extract_domain(url)).lower().removeprefix("www.")
        out.append({
            "collector_name": "gdelt",
            "original_url": url,
            "resolved_url": url,
            "title": title,
            "description": "",
            "full_text": "",
            "source_name": domain,
            "source_domain": domain,
            "source_country": art.get("sourcecountry"),
            "source_type": "mainstream_news",
            "published_at": parse_timestamp(art.get("seendate")),
            "language": (art.get("language") or "en")[:12],
            "thumbnail_url": art.get("socialimage"),
            "authors": [],
            "editors": [],
            "matched_query": f"gdelt:{pack_name}",
            "raw_payload_json": art,
        })
    return out


def get_gdelt_tasks(days_back: int = 10, max_records: int = 100):
    return [
        (f"gdelt:{name}", lambda n=name, q=query: fetch_gdelt_pack(n, q, days_back=days_back, max_records=max_records))
        for name, query in GDELT_QUERY_PACKS
    ]
