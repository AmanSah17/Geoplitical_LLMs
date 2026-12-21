"""
Google News RSS multi-region, multi-topic scraper (free, unlimited, no API key).
Covers India, neighbours, EU/NATO, USA, bilateral partnerships, conferences,
missiles, UAVs, aerospace, border tech, business/investment, and tech sharing.
"""
import logging
import xml.etree.ElementTree as ET
from typing import Dict, List

from data_collection.config import GOOGLE_NEWS_QUERY_PACKS, REQUEST_TIMEOUT
from data_collection.scrapers.base import clean_html_snippet, create_session, extract_domain, parse_timestamp

logger = logging.getLogger(__name__)
RSS_URL = "https://news.google.com/rss/search"


def fetch_google_news_pack(
    pack_name: str,
    query: str,
    hl: str = "en-IN",
    gl: str = "IN",
    ceid: str = "IN:en",
    max_articles: int = 40,
) -> List[Dict]:
    session = create_session(accept="application/rss+xml,application/xml;q=0.9,*/*;q=0.8")
    params = {"q": query, "hl": hl, "gl": gl, "ceid": ceid}

    try:
        resp = session.get(RSS_URL, params=params, timeout=REQUEST_TIMEOUT)
        resp.raise_for_status()
        root = ET.fromstring(resp.content)
    except Exception as exc:
        logger.debug("Google News [%s] failed: %s", pack_name, exc)
        return []

    articles: List[Dict] = []
    for item in root.findall(".//item"):
        raw_title = (item.findtext("title") or "").strip()
        link = (item.findtext("link") or "").strip()
        pub_raw = (item.findtext("pubDate") or "").strip()
        raw_desc = (item.findtext("description") or "").strip()
        guid = (item.findtext("guid") or "").strip()

        source_elem = item.find("source")
        source_name = source_elem.text.strip() if source_elem is not None and source_elem.text else ""
        source_url = source_elem.get("url", "").strip() if source_elem is not None else ""

        clean_title = raw_title
        if source_name and raw_title.endswith(f" - {source_name}"):
            clean_title = raw_title[: -len(f" - {source_name}")].strip()

        if not link or not clean_title:
            continue

        articles.append({
            "collector_name": "google_news_rss",
            "original_url": link,
            "resolved_url": None,
            "title": clean_title,
            "description": clean_html_snippet(raw_desc),
            "full_text": "",
            "source_name": source_name or extract_domain(source_url),
            "source_domain": extract_domain(source_url) or extract_domain(link),
            "source_home_url": source_url,
            "source_type": "mainstream_news",
            "published_at": parse_timestamp(pub_raw),
            "language": hl.split("-")[0],
            "authors": [],
            "editors": [],
            "matched_query": f"gnews:{pack_name}",
            "raw_payload_json": {
                "title": raw_title,
                "link": link,
                "pubDate": pub_raw,
                "guid": guid,
                "source_name": source_name,
                "source_url": source_url,
                "edition": ceid,
            },
        })

    articles.sort(key=lambda a: a.get("published_at") or "", reverse=True)
    return articles[:max_articles]


def get_google_news_tasks(max_per_pack: int = 40):
    return [
        (
            f"gnews:{name}",
            lambda n=name, q=query, h=hl, g=gl, c=ceid: fetch_google_news_pack(
                n, q, hl=h, gl=g, ceid=c, max_articles=max_per_pack
            ),
        )
        for name, query, hl, gl, ceid in GOOGLE_NEWS_QUERY_PACKS
    ]
