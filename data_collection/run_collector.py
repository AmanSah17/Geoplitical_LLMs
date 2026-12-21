

"""
Main multi-threaded collector orchestrator with tqdm progress bars.

Pipeline:
  1. Concurrent Discovery (Google News RSS, GDELT 2.0, Official/Think-Tank/Blog RSS,
     Maritime Executive, optional Guardian API & NewsData.io API)
  2. In-memory URL deduplication
  3. Concurrent URL resolution + full-text & writer/editor/ministry provenance extraction
  4. Multi-label taxonomy classification (regions, countries, bilateral pairs, topics, ministries)
  5. Storage in local PostgreSQL (password: 123 by default) — or JSONL staging if PG is offline

Usage:
    D:\\CUDA_ENV\\CUDA_ENV\\Scripts\\python.exe -m data_collection.run_collector
    D:\\CUDA_ENV\\CUDA_ENV\\Scripts\\python.exe -m data_collection.run_collector --sources rss,gnews --max-articles 80
"""
import argparse
import logging
import sys
import time
import uuid
import warnings
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from typing import Dict, List

import urllib3
from tqdm import tqdm

# Silence HTTPS / InsecureRequestWarning / BS4 / third-party warnings so tqdm bars stay visible
warnings.filterwarnings("ignore")
urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)

from data_collection.classifier import classify_article
from data_collection.config import (
    CRAWL_WORKERS,
    DISCOVERY_WORKERS,
    PER_HOST_MIN_INTERVAL,
    REQUEST_TIMEOUT,
)
from data_collection.db import CorpusStore
from data_collection.parquet_store import load_existing_hashes
from data_collection.provenance_extractor import crawl_and_extract
from data_collection.scrapers.base import HostRateLimiter, normalize_content_hash, normalize_url, sha256_text
from data_collection.sqlite_store import SQLiteProvenanceDB
from data_collection.scrapers.exa_scraper import get_exa_tasks
from data_collection.scrapers.gdelt_scraper import get_gdelt_tasks
from data_collection.scrapers.google_news_rss import get_google_news_tasks
from data_collection.scrapers.guardian_api import get_guardian_tasks
from data_collection.scrapers.maritime_exec import get_maritime_tasks
from data_collection.scrapers.newsdata_api import get_newsdata_tasks
from data_collection.scrapers.rss_feeds_scraper import get_rss_feed_tasks
from data_collection.scrapers.tavily_scraper import get_tavily_tasks

class _TqdmLoggingHandler(logging.Handler):
    def emit(self, record: logging.LogRecord) -> None:
        try:
            msg = self.format(record)
            tqdm.write(msg, file=sys.stderr)
        except Exception:
            self.handleError(record)


_handler = _TqdmLoggingHandler()
_handler.setFormatter(logging.Formatter("%(asctime)s | %(levelname)-7s | %(message)s", datefmt="%H:%M:%S"))
logging.basicConfig(level=logging.INFO, handlers=[_handler], force=True)
# Silence noisy per-request logs from httpx/googlenewsdecoder, urllib3 retries, and trafilatura
# so the tqdm progress bars stay clean and readable.
for _noisy in ("httpx", "httpcore", "urllib3", "urllib3.connectionpool", "trafilatura", "googlenewsdecoder"):
    logging.getLogger(_noisy).setLevel(logging.CRITICAL)
logger = logging.getLogger("collector")


def build_tasks(sources: List[str], days_back: int, max_per_pack: int):
    tasks = []
    if "rss" in sources:
        tasks.extend(get_rss_feed_tasks(max_per_feed=min(max_per_pack, 30)))
    if "gnews" in sources:
        tasks.extend(get_google_news_tasks(max_per_pack=max_per_pack))
    if "gdelt" in sources:
        tasks.extend(get_gdelt_tasks(days_back=days_back, max_records=max(max_per_pack, 50)))
    if "maritime" in sources:
        tasks.extend(get_maritime_tasks(max_pages=1))
    if "guardian" in sources:
        g_tasks = get_guardian_tasks(days_back=days_back, page_size=min(max_per_pack, 50))
        if not g_tasks:
            logger.info("Skipping Guardian API (THE_GUARDIAN_API not set in .env).")
        tasks.extend(g_tasks)
    if "newsdata" in sources:
        n_tasks = get_newsdata_tasks(max_pages=1)
        if not n_tasks:
            logger.info("Skipping NewsData.io API (NEWS_DATA_API not set in .env).")
        tasks.extend(n_tasks)
    if "tavily" in sources:
        t_tasks = get_tavily_tasks(max_results=min(max_per_pack, 20))
        if not t_tasks:
            logger.info("Skipping Tavily API (TAVILY_API_KEY not set in .env).")
        tasks.extend(t_tasks)
    if "exa" in sources:
        e_tasks = get_exa_tasks(num_results=min(max_per_pack, 25))
        if not e_tasks:
            logger.info("Skipping Exa API (EXA_API_KEY not set in .env).")
        tasks.extend(e_tasks)
    return tasks


def main() -> None:
    parser = argparse.ArgumentParser(description="Multi-threaded Geopolitical & Defence News Collector")
    parser.add_argument(
        "--sources",
        type=str,
        default="rss,gnews,gdelt,maritime,guardian,newsdata,tavily,exa",
        help="Comma-separated sources: rss,gnews,gdelt,maritime,guardian,newsdata,tavily,exa",
    )
    parser.add_argument("--days", type=int, default=14, help="Days lookback for GDELT/Guardian (default: 14)")
    parser.add_argument("--max-per-pack", type=int, default=35, help="Max articles per query/feed (default: 35)")
    parser.add_argument("--max-articles", type=int, default=0, help="Cap total articles to crawl (0 = unlimited)")
    parser.add_argument("--discovery-workers", type=int, default=DISCOVERY_WORKERS)
    parser.add_argument("--crawl-workers", type=int, default=CRAWL_WORKERS)
    parser.add_argument("--no-fulltext", action="store_true", help="Skip downloading full article bodies")
    parser.add_argument("--stage-only", action="store_true", help="Skip PostgreSQL and write local files only")
    parser.add_argument(
        "--storage",
        choices=["auto", "parquet", "jsonl", "both", "postgres"],
        default="auto",
        help="Storage backend: auto (PG if online else Parquet), parquet, jsonl, both, postgres",
    )
    parser.add_argument("--recrawl", action="store_true", help="Re-crawl URLs already present in corpus_all.parquet")
    args = parser.parse_args()

    sources = [s.strip().lower() for s in args.sources.split(",") if s.strip()]
    run_id = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S") + "_" + uuid.uuid4().hex[:6]

    print("=" * 72)
    print("  GEOPOLITICAL & DEFENCE LLM CORPUS COLLECTOR")
    print("=" * 72)
    print(f"  Run ID            : {run_id}")
    print(f"  Sources           : {', '.join(sources)}")
    print(f"  Discovery workers : {args.discovery_workers} | Crawl workers: {args.crawl_workers}")
    print(f"  Fetch full text   : {not args.no_fulltext}")
    print("=" * 72)

    tasks = build_tasks(sources, days_back=args.days, max_per_pack=args.max_per_pack)
    if not tasks:
        print("[!] No tasks enabled. Check --sources.")
        return

    use_pg = (not args.stage_only) and args.storage in ("auto", "postgres")
    store = CorpusStore(use_postgres=use_pg)
    if args.storage == "postgres" and not store.use_postgres:
        print("[!] --storage postgres requested, but PostgreSQL is unavailable.")
        return
    store.start_run(run_id, len(tasks), vars(args))

    # ── Phase 1: Concurrent Discovery ─────────────────────────────────────────
    discovered: List[Dict] = []
    seen_hashes: set = set()
    if args.recrawl:
        existing_url_hashes, existing_content_hashes = set(), set()
    else:
        pq_u, pq_c = load_existing_hashes()
        sq_u, sq_c = SQLiteProvenanceDB().get_seen_hashes()
        existing_url_hashes = pq_u | sq_u
        existing_content_hashes = pq_c | sq_c
    seen_hashes.update(existing_url_hashes)
    skipped_existing = 0

    with ThreadPoolExecutor(max_workers=args.discovery_workers) as pool:
        future_map = {}
        for label, fn in tasks:
            future_map[pool.submit(fn)] = (label, time.monotonic())

        with tqdm(
            total=len(future_map),
            desc="1/3 Discovering feeds",
            unit="feed",
            colour="cyan",
            dynamic_ncols=True,
            mininterval=0.2,
        ) as pbar:
            for fut in as_completed(future_map):
                label, t0 = future_map[fut]
                elapsed = round(time.monotonic() - t0, 3)
                collector = label.split(":", 1)[0]
                try:
                    batch = fut.result() or []
                    added = 0
                    for art in batch:
                        url = normalize_url(art.get("resolved_url") or art.get("original_url") or "")
                        h = sha256_text(url)
                        if not url or not art.get("title"):
                            continue
                        if h in seen_hashes:
                            if h in existing_url_hashes:
                                skipped_existing += 1
                            continue
                        seen_hashes.add(h)
                        discovered.append(art)
                        added += 1
                    store.log_fetch(run_id, collector, label, len(batch), elapsed, status="success")
                    pbar.set_postfix_str(f"{label} +{added} (total={len(discovered)})")
                except Exception as exc:
                    store.log_fetch(run_id, collector, label, 0, elapsed, status="error", error_msg=str(exc))
                    logger.debug("Discovery task %s failed: %s", label, exc)
                finally:
                    pbar.update(1)

    if args.max_articles and len(discovered) > args.max_articles:
        discovered = discovered[: args.max_articles]

    print(f"\n[*] Discovered {len(discovered)} new candidate articles (skipped {skipped_existing} already in corpus).")
    if not discovered:
        store.finish_run(run_id, {"found": 0, "new": 0, "updated": 0, "skipped": 0})
        store.close()
        return

    # ── Phase 2: Concurrent Full-Text & Provenance Extraction ─────────────────
    limiter = HostRateLimiter(min_interval=PER_HOST_MIN_INTERVAL)
    enriched: List[Dict] = []
    status_counts: Dict[str, int] = {}

    interrupted = False
    with ThreadPoolExecutor(max_workers=args.crawl_workers) as pool:
        futures = [
            pool.submit(
                crawl_and_extract,
                art,
                limiter,
                REQUEST_TIMEOUT,
                not args.no_fulltext,
            )
            for art in discovered
        ]
        try:
            with tqdm(
                total=len(futures),
                desc="2/3 Extracting text & provenance",
                unit="art",
                colour="green",
                dynamic_ncols=True,
                mininterval=0.2,
            ) as pbar:
                for fut in as_completed(futures):
                    try:
                        art = fut.result()
                    except Exception as exc:
                        logger.debug("Crawl worker error: %s", exc)
                        pbar.update(1)
                        continue

                    tax = classify_article(
                        art.get("title", ""),
                        art.get("description", ""),
                        art.get("full_text", ""),
                    )
                    art.update(tax)
                    st = art.get("scrape_status", "pending")
                    status_counts[st] = status_counts.get(st, 0) + 1
                    enriched.append(art)
                    pbar.set_postfix(
                        ok=status_counts.get("success", 0) + status_counts.get("cached_fulltext", 0),
                        snip=status_counts.get("fallback_snippet", 0),
                        fail=status_counts.get("failed", 0),
                    )
                    pbar.update(1)
        except KeyboardInterrupt:
            interrupted = True
            print(f"\n[!] Interrupted by user (Ctrl+C). Saving {len(enriched)} completed articles...")
            for f in futures:
                f.cancel()
            pool.shutdown(wait=False, cancel_futures=True)

    # ── Phase 2.5: Post-crawl URL & Content Deduplication ─────────────────────
    deduped: List[Dict] = []
    post_url_hashes = set(existing_url_hashes)
    post_content_hashes = set(existing_content_hashes)
    dup_post_url = 0
    dup_post_content = 0
    for art in enriched:
        canon_url = normalize_url(art.get("canonical_url") or art.get("resolved_url") or art.get("original_url") or "")
        uh = sha256_text(canon_url)
        if uh in post_url_hashes:
            dup_post_url += 1
            continue
        ch = normalize_content_hash(art.get("full_text") or "")
        if ch and ch in post_content_hashes:
            dup_post_content += 1
            continue
        post_url_hashes.add(uh)
        if ch:
            post_content_hashes.add(ch)
        deduped.append(art)
    if dup_post_url or dup_post_content:
        print(
            f"[*] Post-crawl dedup removed {dup_post_url} canonical-URL duplicates "
            f"and {dup_post_content} syndicated/content duplicates."
        )
    enriched = deduped

    # ── Phase 3: Store in PostgreSQL / Parquet / JSONL ────────────────────────
    stats = {"found": len(enriched), "new": 0, "updated": 0, "skipped": 0}
    if store.use_postgres and args.storage in ("auto", "postgres"):
        with tqdm(enriched, desc="3/3 Storing in PostgreSQL", unit="art", colour="yellow", dynamic_ncols=True) as pbar:
            for art in pbar:
                outcome, _ = store.upsert_article_pg(art, run_id)
                stats[outcome] = stats.get(outcome, 0) + 1
                pbar.set_postfix(new=stats["new"], upd=stats["updated"], skip=stats["skipped"])
        store.finish_run(run_id, stats, status="interrupted" if interrupted else "completed")
        print(f"\n[OK] Stored in PostgreSQL: new={stats['new']} updated={stats['updated']} skipped={stats['skipped']}")
    else:
        if args.storage in ("auto", "parquet", "both"):
            pq_info = store.write_parquet(enriched, run_id)
            print(f"\n[PARQUET] Saved {pq_info['run_count']} articles to: {pq_info['run_path']}")
            print(
                f"[PARQUET] Updated master corpus ({pq_info['total']} total unique, "
                f"+{pq_info['new']} new, ~{pq_info['updated']} updated, "
                f"-{pq_info.get('dedup_content_skipped', 0)} content-dups): {pq_info['master_path']}"
            )
        if args.storage in ("jsonl", "both"):
            staged_path = store.write_staged_jsonl(enriched, run_id)
            print(f"[JSONL]   Saved {len(enriched)} enriched articles to: {staged_path}")

    # Summary Breakdown
    topic_counts: Dict[str, int] = {}
    region_counts: Dict[str, int] = {}
    authors_found = sum(1 for a in enriched if a.get("authors"))
    editors_found = sum(1 for a in enriched if a.get("editors"))
    ministries_found = sum(1 for a in enriched if a.get("ministries"))
    for a in enriched:
        for t in a.get("topics", []):
            topic_counts[t] = topic_counts.get(t, 0) + 1
        for r in a.get("regions", []):
            region_counts[r] = region_counts.get(r, 0) + 1

    print("\n" + "=" * 72)
    print("  COLLECTION SUMMARY")
    print("=" * 72)
    print(f"  Total processed   : {len(enriched)}")
    print(f"  Scrape statuses   : {status_counts}")
    print(f"  With authors      : {authors_found} ({100*authors_found/max(1,len(enriched)):.1f}%)")
    print(f"  With editors      : {editors_found} ({100*editors_found/max(1,len(enriched)):.1f}%)")
    print(f"  With ministries   : {ministries_found} ({100*ministries_found/max(1,len(enriched)):.1f}%)")
    print("\n  Top Topics:")
    for k, v in sorted(topic_counts.items(), key=lambda x: -x[1])[:12]:
        print(f"    • {k:<22}: {v}")
    print("\n  Regions:")
    for k, v in sorted(region_counts.items(), key=lambda x: -x[1]):
        print(f"    • {k:<22}: {v}")
    print("=" * 72)

    store.close()


if __name__ == "__main__":
    main()
