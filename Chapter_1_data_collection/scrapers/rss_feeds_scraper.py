"""
Direct RSS / Atom scraper for official ministries (PIB India, US DoD, NATO),
defence journals, aerospace/UAV blogs, and strategic think tanks.
Extracts author/creator/contributor tags directly from RSS/Atom XML.
"""
import logging
import xml.etree.ElementTree as ET
from typing import Dict, List

from data_collection.config import REQUEST_TIMEOUT, RSS_FEEDS
from data_collection.scrapers.base import clean_html_snippet, create_session, extract_domain, parse_timestamp

logger = logging.getLogger(__name__)

ATOM_NS = {"atom": "http://www.w3.org/2005/Atom"}
DC_NS = {"dc": "http://purl.org/dc/elements/1.1/"}
CONTENT_NS = {"content": "http://purl.org/rss/1.0/modules/content/"}


def _get_text(elem, path: str, ns=None) -> str:
    node = elem.find(path, ns) if ns else elem.find(path)
    return (node.text or "").strip() if node is not None else ""


def fetch_rss_feed(feed: Dict, max_items: int = 30) -> List[Dict]:
    url = feed["url"]
    session = create_session(accept="application/rss+xml,application/atom+xml,application/xml;q=0.9,*/*;q=0.8")
    try:
        resp = session.get(url, timeout=REQUEST_TIMEOUT)
        resp.raise_for_status()
        root = ET.fromstring(resp.content)
    except Exception as exc:
        logger.debug("RSS feed [%s] failed: %s", feed["name"], exc)
        return []

    articles: List[Dict] = []

    # RSS 2.0 <item>
    items = root.findall(".//item")
    if items:
        for item in items[:max_items]:
            title = _get_text(item, "title")
            link = _get_text(item, "link")
            desc = _get_text(item, "description")
            content_encoded = _get_text(item, "content:encoded", CONTENT_NS)
            pub_raw = _get_text(item, "pubDate") or _get_text(item, "dc:date", DC_NS)
            creator = _get_text(item, "dc:creator", DC_NS) or _get_text(item, "author")
            categories = [c.text.strip() for c in item.findall("category") if c.text and c.text.strip()]

            if not link or not title:
                continue

            full_text = clean_html_snippet(content_encoded) if len(content_encoded) > len(desc) else ""
            articles.append({
                "collector_name": "rss_feed",
                "original_url": link,
                "resolved_url": link,
                "title": clean_html_snippet(title),
                "description": clean_html_snippet(desc)[:1500],
                "full_text": full_text,
                "source_name": feed["name"],
                "source_domain": feed.get("domain") or extract_domain(link),
                "source_home_url": f"https://{feed['domain']}" if feed.get("domain") else "",
                "source_country": feed.get("country"),
                "source_type": feed.get("source_type", "defence_journal"),
                "perspective_note": feed.get("perspective_note", ""),
                "published_at": parse_timestamp(pub_raw),
                "authors": [creator] if creator else [],
                "editors": [],
                "keywords": categories[:20],
                "matched_query": f"rss:{feed['domain']}",
                "raw_payload_json": {
                    "feed_name": feed["name"],
                    "feed_url": url,
                    "title": title,
                    "link": link,
                    "pubDate": pub_raw,
                    "creator": creator,
                    "categories": categories,
                },
            })
        return articles

    # Atom <entry> fallback
    for entry in root.findall(".//atom:entry", ATOM_NS)[:max_items]:
        title = _get_text(entry, "atom:title", ATOM_NS)
        link_el = entry.find("atom:link", ATOM_NS)
        link = link_el.get("href", "").strip() if link_el is not None else ""
        summary = _get_text(entry, "atom:summary", ATOM_NS) or _get_text(entry, "atom:content", ATOM_NS)
        pub_raw = _get_text(entry, "atom:published", ATOM_NS) or _get_text(entry, "atom:updated", ATOM_NS)
        author_name = _get_text(entry, "atom:author/atom:name", ATOM_NS)

        if not link or not title:
            continue

        articles.append({
            "collector_name": "rss_feed",
            "original_url": link,
            "resolved_url": link,
            "title": clean_html_snippet(title),
            "description": clean_html_snippet(summary)[:1500],
            "full_text": "",
            "source_name": feed["name"],
            "source_domain": feed.get("domain") or extract_domain(link),
            "source_country": feed.get("country"),
            "source_type": feed.get("source_type", "defence_journal"),
            "perspective_note": feed.get("perspective_note", ""),
            "published_at": parse_timestamp(pub_raw),
            "authors": [author_name] if author_name else [],
            "editors": [],
            "keywords": [],
            "matched_query": f"atom:{feed['domain']}",
            "raw_payload_json": {
                "feed_name": feed["name"],
                "feed_url": url,
                "title": title,
                "link": link,
                "published": pub_raw,
                "author": author_name,
            },
        })
    return articles


def get_rss_feed_tasks(max_per_feed: int = 25):
    return [
        (f"rss:{f['domain']}", lambda feed=f: fetch_rss_feed(feed, max_items=max_per_feed))
        for f in RSS_FEEDS
    ]
