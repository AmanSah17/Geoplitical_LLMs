"""
Historical Sitemap Archive Crawler for balanced multi-country, multi-source_type
geopolitical & defence corpus collection.

Unlike RSS feeds (which only return ~15-30 recent items), XML sitemaps expose
years of historical articles, policy briefs, and official releases.
Enforces --max-per-domain and skips URLs already in SQLite/Parquet.

Usage:
    D:\\CUDA_ENV\\CUDA_ENV\\Scripts\\python.exe -m data_collection.sitemap_crawler --max-per-domain 200
"""
import argparse
import gzip
import logging
import sys
import uuid
import warnings
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from typing import Dict, List, Optional
from xml.etree import ElementTree as ET

import urllib3
from tqdm import tqdm

warnings.filterwarnings("ignore")
urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)

from data_collection.classifier import classify_article
from data_collection.config import CRAWL_WORKERS, PER_HOST_MIN_INTERVAL, REQUEST_TIMEOUT
from data_collection.db import CorpusStore
from data_collection.parquet_store import load_existing_hashes
from data_collection.provenance_extractor import crawl_and_extract
from data_collection.scrapers.base import HostRateLimiter, create_session, normalize_content_hash, normalize_url, sha256_text
from data_collection.sqlite_store import SQLiteProvenanceDB

for _noisy in ("httpx", "httpcore", "urllib3", "urllib3.connectionpool", "trafilatura"):
    logging.getLogger(_noisy).setLevel(logging.CRITICAL)

# Balanced multi-country, multi-source_type sitemap targets
SITEMAP_SOURCES: List[Dict[str, str]] = [
    # Official Ministries / Alliances
    {"name": "NATO News", "domain": "nato.int", "home": "https://www.nato.int", "sitemap": "https://www.nato.int/sitemap.xml", "source_type": "official_ministry", "country": "EU/NATO", "note": "Official NATO releases and summits"},
    {"name": "US Department of Defense", "domain": "defense.gov", "home": "https://www.defense.gov", "sitemap": "https://www.defense.gov/sitemap.xml", "source_type": "official_ministry", "country": "USA", "note": "Official US DoD releases"},
    {"name": "EEAS (European Union)", "domain": "eeas.europa.eu", "home": "https://www.eeas.europa.eu", "sitemap": "https://www.eeas.europa.eu/sitemap.xml", "source_type": "official_ministry", "country": "EU", "note": "Official EU foreign & security policy"},
    # Think Tanks
    {"name": "ORF (India)", "domain": "orfonline.org", "home": "https://www.orfonline.org", "sitemap": "https://www.orfonline.org/sitemap_index.xml", "source_type": "think_tank", "country": "India", "note": "Indian strategic think tank"},
    {"name": "MP-IDSA (India)", "domain": "idsa.in", "home": "https://www.idsa.in", "sitemap": "https://www.idsa.in/sitemap.xml", "source_type": "think_tank", "country": "India", "note": "Manohar Parrikar Institute for Defence Studies"},
    {"name": "War on the Rocks", "domain": "warontherocks.com", "home": "https://warontherocks.com", "sitemap": "https://warontherocks.com/sitemap_index.xml", "source_type": "think_tank", "country": "USA", "note": "US defence strategy essays"},
    {"name": "The Diplomat", "domain": "thediplomat.com", "home": "https://thediplomat.com", "sitemap": "https://thediplomat.com/sitemap_index.xml", "source_type": "think_tank", "country": "Indo-Pacific", "note": "Asia-Pacific geopolitics"},
    {"name": "RUSI (UK)", "domain": "rusi.org", "home": "https://www.rusi.org", "sitemap": "https://www.rusi.org/sitemap.xml", "source_type": "think_tank", "country": "UK", "note": "UK defence & security think tank"},
    {"name": "ASPI Strategist (Australia)", "domain": "aspistrategist.org.au", "home": "https://www.aspistrategist.org.au", "sitemap": "https://www.aspistrategist.org.au/sitemap_index.xml", "source_type": "think_tank", "country": "Australia", "note": "Australian Strategic Policy Institute"},
    {"name": "ECFR (Europe)", "domain": "ecfr.eu", "home": "https://ecfr.eu", "sitemap": "https://ecfr.eu/sitemap_index.xml", "source_type": "think_tank", "country": "EU", "note": "European Council on Foreign Relations"},
    {"name": "SIPRI (Sweden)", "domain": "sipri.org", "home": "https://www.sipri.org", "sitemap": "https://www.sipri.org/sitemap.xml", "source_type": "think_tank", "country": "EU/Sweden", "note": "Stockholm International Peace Research Institute"},
    # Defence Journals
    {"name": "Breaking Defense", "domain": "breakingdefense.com", "home": "https://breakingdefense.com", "sitemap": "https://breakingdefense.com/sitemap_index.xml", "source_type": "defence_journal", "country": "USA", "note": "Defence policy & aerospace"},
    {"name": "Defense One", "domain": "defenseone.com", "home": "https://www.defenseone.com", "sitemap": "https://www.defenseone.com/sitemap.xml", "source_type": "defence_journal", "country": "USA", "note": "US national security & defence tech"},
    {"name": "The War Zone", "domain": "twz.com", "home": "https://www.twz.com", "sitemap": "https://www.twz.com/sitemap_index.xml", "source_type": "defence_journal", "country": "USA", "note": "Technical military systems analysis"},
    {"name": "SpaceNews", "domain": "spacenews.com", "home": "https://spacenews.com", "sitemap": "https://spacenews.com/sitemap_index.xml", "source_type": "defence_journal", "country": "USA", "note": "Space & military satellites"},
    {"name": "gCaptain", "domain": "gcaptain.com", "home": "https://gcaptain.com", "sitemap": "https://gcaptain.com/sitemap_index.xml", "source_type": "defence_journal", "country": "USA", "note": "Maritime security & naval ops"},
    # Specialist Blogposts
    {"name": "Livefist Defence", "domain": "livefistdefence.com", "home": "https://www.livefistdefence.com", "sitemap": "https://www.livefistdefence.com/sitemap_index.xml", "source_type": "blogpost", "country": "India", "note": "Indian military & DRDO specialist blog"},
    {"name": "The Aviationist", "domain": "theaviationist.com", "home": "https://theaviationist.com", "sitemap": "https://theaviationist.com/sitemap_index.xml", "source_type": "blogpost", "country": "EU/Italy", "note": "Military aviation specialist blog"},
    # International Broadcasters & Global Think Tanks
    {"name": "France 24", "domain": "france24.com", "home": "https://www.france24.com", "sitemap": "https://www.france24.com/en/sitemap.xml", "source_type": "mainstream_news", "country": "France", "note": "French & European international news"},
    {"name": "Al Jazeera English", "domain": "aljazeera.com", "home": "https://www.aljazeera.com", "sitemap": "https://www.aljazeera.com/sitemap.xml", "source_type": "mainstream_news", "country": "Middle East/Qatar", "note": "Middle East & Global South geopolitics"},
    {"name": "Euronews", "domain": "euronews.com", "home": "https://www.euronews.com", "sitemap": "https://www.euronews.com/sitemap.xml", "source_type": "mainstream_news", "country": "EU", "note": "Pan-European news and foreign policy"},
    {"name": "Council on Foreign Relations", "domain": "cfr.org", "home": "https://www.cfr.org", "sitemap": "https://www.cfr.org/sitemap.xml", "source_type": "think_tank", "country": "USA", "note": "US foreign policy think tank"},
    {"name": "RAND Corporation", "domain": "rand.org", "home": "https://www.rand.org", "sitemap": "https://www.rand.org/sitemap.xml", "source_type": "think_tank", "country": "USA", "note": "US defence & strategic research"},
]


def _fetch_xml(url: str, timeout: int = 15) -> Optional[ET.Element]:
    session = create_session("application/xml,text/xml,*/*")
    try:
        resp = session.get(url, timeout=timeout)
        if resp.status_code != 200 or not resp.content:
            return None
        data = resp.content
        if url.endswith(".gz") or data[:2] == b"\x1f\x8b":
            data = gzip.decompress(data)
        return ET.fromstring(data)
    except Exception:
        return None


def discover_sitemap_urls(
    src: Dict[str, str],
    max_urls: int,
    seen_url_hashes: set[str],
    max_child_sitemaps: int = 8,
) -> List[Dict]:
    """Walk sitemap_index or urlset and return unseen article candidates up to max_urls."""
    root = _fetch_xml(src["sitemap"])
    if root is None:
        return []

    ns = {"sm": "http://www.sitemaps.org/schemas/sitemap/0.9"}
    child_sitemaps: List[str] = []
    article_urls: List[tuple[str, Optional[str]]] = []

    for loc in root.findall(".//sm:sitemap/sm:loc", ns):
        if loc.text:
            u = loc.text.strip()
            if any(skip in u.lower() for skip in ("author", "category", "tag", "page-", "image", "video")):
                continue
            child_sitemaps.append(u)

    if child_sitemaps:
        # Prefer post/article/news sitemaps (most recent first)
        post_maps = [u for u in child_sitemaps if any(k in u.lower() for k in ("post", "article", "news", "2026", "2025", "2024"))]
        chosen = (post_maps or child_sitemaps)[-max_child_sitemaps:]
        for sm_url in reversed(chosen):
            if len(article_urls) >= max_urls:
                break
            sub = _fetch_xml(sm_url)
            if sub is None:
                continue
            for url_el in sub.findall(".//sm:url", ns):
                loc_el = url_el.find("sm:loc", ns)
                mod_el = url_el.find("sm:lastmod", ns)
                if loc_el is not None and loc_el.text:
                    article_urls.append((loc_el.text.strip(), mod_el.text.strip() if mod_el is not None and mod_el.text else None))
                    if len(article_urls) >= max_urls * 2:
                        break
    else:
        for url_el in root.findall(".//sm:url", ns):
            loc_el = url_el.find("sm:loc", ns)
            mod_el = url_el.find("sm:lastmod", ns)
            if loc_el is not None and loc_el.text:
                article_urls.append((loc_el.text.strip(), mod_el.text.strip() if mod_el is not None and mod_el.text else None))
                if len(article_urls) >= max_urls * 2:
                    break

    candidates: List[Dict] = []
    for raw_url, lastmod in article_urls:
        norm = normalize_url(raw_url)
        uh = sha256_text(norm)
        if not norm or uh in seen_url_hashes:
            continue
        seen_url_hashes.add(uh)
        slug = norm.rstrip("/").rsplit("/", 1)[-1].replace("-", " ").replace("_", " ").strip()
        title_guess = slug.title() if len(slug) > 5 else src["name"]
        candidates.append({
            "collector_name": "sitemap",
            "original_url": raw_url,
            "resolved_url": raw_url,
            "title": title_guess[:500],
            "description": "",
            "source_name": src["name"],
            "source_domain": src["domain"],
            "source_home_url": src["home"],
            "source_type": src["source_type"],
            "source_country": src["country"],
            "perspective_note": src["note"],
            "published_at": lastmod,
            "matched_query": f"sitemap:{src['domain']}",
            "raw_payload_json": {"sitemap": src["sitemap"], "lastmod": lastmod},
        })
        if len(candidates) >= max_urls:
            break
    return candidates


def main() -> None:
    parser = argparse.ArgumentParser(description="Historical Sitemap Crawler (Balanced Multi-Source)")
    parser.add_argument("--max-per-domain", type=int, default=60, help="Max new articles per domain (default: 60)")
    parser.add_argument("--crawl-workers", type=int, default=CRAWL_WORKERS)
    args = parser.parse_args()

    run_id = "sm_" + datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S") + "_" + uuid.uuid4().hex[:6]
    pq_u, pq_c = load_existing_hashes()
    sq_u, sq_c = SQLiteProvenanceDB().get_seen_hashes()
    seen_u = pq_u | sq_u
    seen_c = pq_c | sq_c

    discovered: List[Dict] = []
    with tqdm(SITEMAP_SOURCES, desc="1/2 Discovering sitemaps", unit="site", colour="cyan", dynamic_ncols=True) as pbar:
        for src in pbar:
            batch = discover_sitemap_urls(src, max_urls=args.max_per_domain, seen_url_hashes=seen_u)
            discovered.extend(batch)
            pbar.set_postfix_str(f"{src['domain']} +{len(batch)} (total={len(discovered)})")

    if not discovered:
        print("[*] No new unseen sitemap URLs found.")
        return

    limiter = HostRateLimiter(min_interval=PER_HOST_MIN_INTERVAL)
    enriched: List[Dict] = []
    with ThreadPoolExecutor(max_workers=args.crawl_workers) as pool:
        futures = [pool.submit(crawl_and_extract, art, limiter, REQUEST_TIMEOUT, True) for art in discovered]
        with tqdm(total=len(futures), desc="2/2 Crawling sitemap articles", unit="art", colour="green", dynamic_ncols=True) as pbar:
            for fut in as_completed(futures):
                try:
                    art = fut.result()
                except Exception:
                    pbar.update(1)
                    continue
                if int(art.get("text_word_count") or 0) < 40:
                    pbar.update(1)
                    continue
                ch = normalize_content_hash(art.get("full_text") or "")
                if ch and ch in seen_c:
                    pbar.update(1)
                    continue
                if ch:
                    seen_c.add(ch)
                art.update(classify_article(art.get("title", ""), art.get("description", ""), art.get("full_text", "")))
                enriched.append(art)
                pbar.set_postfix(saved=len(enriched))
                pbar.update(1)

    if enriched:
        store = CorpusStore(use_postgres=False)
        info = store.write_parquet(enriched, run_id)
        print(f"\n[PARQUET] Saved {info['run_count']} sitemap articles -> {info['run_path']}")
        print(f"[MASTER]  Total unique in corpus_all.parquet: {info['total']} (+{info['new']} new)")
        print(f"[SQLITE]  Provenance DB synced: {info['sqlite']}")


if __name__ == "__main__":
    main()
