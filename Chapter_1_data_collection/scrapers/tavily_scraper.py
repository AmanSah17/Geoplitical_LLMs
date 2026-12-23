"""
Tavily Search API collector (uses TAVILY_API_KEY from .env).
Returns geopolitical, defence, think-tank, and bilateral news articles with
optional full raw_content extracted by Tavily.
"""
from typing import Callable, Dict, List, Tuple

from data_collection.config import REQUEST_TIMEOUT, TAVILY_API_KEY
from data_collection.scrapers.base import create_session, extract_domain, parse_timestamp

TAVILY_SEARCH_URL = "https://api.tavily.com/search"

TAVILY_QUERIES = [
    ("tavily_eu_nato", "European Union NATO defence technology sharing procurement missile strategy"),
    ("tavily_indo_pacific", "Indo-Pacific QUAD AUKUS maritime security naval bilateral treaty"),
    ("tavily_middle_east_africa", "Middle East Red Sea Gulf geopolitics security diplomacy bilateral"),
    ("tavily_think_tank_strategy", "geopolitics strategic autonomy deterrence missile UAV defense policy analysis"),
    ("tavily_india_bilateral", "India bilateral defence aerospace technology transfer France USA Japan Russia"),
]


def fetch_tavily_pack(pack_name: str, query: str, max_results: int = 20) -> List[Dict]:
    if not TAVILY_API_KEY:
        return []
    session = create_session("application/json")
    payload = {
        "api_key": TAVILY_API_KEY,
        "query": query,
        "topic": "news",
        "search_depth": "advanced",
        "max_results": min(max_results, 20),
        "include_raw_content": True,
    }
    resp = session.post(TAVILY_SEARCH_URL, json=payload, timeout=REQUEST_TIMEOUT)
    if resp.status_code != 200:
        return []
    data = resp.json()
    articles: List[Dict] = []
    for item in data.get("results", []):
        url = (item.get("url") or "").strip()
        title = (item.get("title") or "").strip()
        if not url or not title:
            continue
        domain = extract_domain(url)
        raw_content = (item.get("raw_content") or item.get("content") or "").strip()
        wc = len(raw_content.split()) if raw_content else 0
        articles.append({
            "collector_name": "tavily_api",
            "original_url": url,
            "resolved_url": url,
            "title": title,
            "description": (item.get("content") or "")[:500],
            "full_text": raw_content if wc >= 80 else "",
            "source_name": domain,
            "source_domain": domain,
            "source_home_url": f"https://{domain}" if domain else None,
            "source_type": "mainstream_news",
            "source_country": None,
            "perspective_note": "Tavily news search discovery",
            "published_at": parse_timestamp(item.get("published_date")),
            "authors": [],
            "editors": [],
            "keywords": [],
            "matched_query": f"tavily:{pack_name}",
            "scrape_status": "cached_fulltext" if wc >= 80 else "pending",
            "text_word_count": wc if wc >= 80 else 0,
            "raw_payload_json": {"score": item.get("score"), "query": query},
        })
    return articles


def get_tavily_tasks(max_results: int = 20) -> List[Tuple[str, Callable[[], List[Dict]]]]:
    if not TAVILY_API_KEY:
        return []
    tasks: List[Tuple[str, Callable[[], List[Dict]]]] = []
    for pack_name, q in TAVILY_QUERIES:
        tasks.append((f"tavily:{pack_name}", lambda p=pack_name, qry=q: fetch_tavily_pack(p, qry, max_results)))
    return tasks
