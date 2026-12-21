"""
Exa Neural Search API collector (uses EXA_API_KEY from .env).
Targets diverse international think tanks, defence journals, and geopolitical analysis
with full text extraction.
"""
from typing import Callable, Dict, List, Tuple

from data_collection.config import EXA_API_KEY, REQUEST_TIMEOUT
from data_collection.scrapers.base import create_session, extract_domain, parse_timestamp

EXA_SEARCH_URL = "https://api.exa.ai/search"

EXA_QUERIES = [
    ("exa_eu_uk_thinktanks", "European strategic autonomy NATO deterrence foreign policy analysis"),
    ("exa_asia_pacific_geopolitics", "Indo-Pacific maritime security South China Sea Taiwan Strait bilateral"),
    ("exa_middle_east_eurasia", "Middle East Eurasia energy security diplomacy sanctions geopolitics"),
    ("exa_defence_tech_aerospace", "hypersonic missile autonomous drone air defence aerospace co-development"),
]


def fetch_exa_pack(pack_name: str, query: str, num_results: int = 25) -> List[Dict]:
    if not EXA_API_KEY:
        return []
    session = create_session("application/json")
    headers = {"x-api-key": EXA_API_KEY, "Content-Type": "application/json"}
    payload = {
        "query": query,
        "type": "auto",
        "category": "news",
        "numResults": min(num_results, 30),
        "contents": {"text": True},
    }
    resp = session.post(EXA_SEARCH_URL, headers=headers, json=payload, timeout=REQUEST_TIMEOUT)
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
        body = (item.get("text") or "").strip()
        wc = len(body.split()) if body else 0
        author = (item.get("author") or "").strip()
        articles.append({
            "collector_name": "exa_api",
            "original_url": url,
            "resolved_url": url,
            "title": title,
            "description": body[:400],
            "full_text": body if wc >= 80 else "",
            "source_name": domain,
            "source_domain": domain,
            "source_home_url": f"https://{domain}" if domain else None,
            "source_type": "mainstream_news",
            "source_country": None,
            "perspective_note": "Exa neural search discovery",
            "published_at": parse_timestamp(item.get("publishedDate")),
            "authors": [author] if author else [],
            "editors": [],
            "keywords": [],
            "matched_query": f"exa:{pack_name}",
            "scrape_status": "cached_fulltext" if wc >= 80 else "pending",
            "text_word_count": wc if wc >= 80 else 0,
            "raw_payload_json": {"id": item.get("id"), "score": item.get("score")},
        })
    return articles


def get_exa_tasks(num_results: int = 25) -> List[Tuple[str, Callable[[], List[Dict]]]]:
    if not EXA_API_KEY:
        return []
    tasks: List[Tuple[str, Callable[[], List[Dict]]]] = []
    for pack_name, q in EXA_QUERIES:
        tasks.append((f"exa:{pack_name}", lambda p=pack_name, qry=q: fetch_exa_pack(p, qry, num_results)))
    return tasks
