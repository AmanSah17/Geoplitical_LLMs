"""
Open-Source Bulk Dataset Ingestor (Hugging Face Parquet -> SQLite + Master Parquet).

Downloads open-source government, parliamentary, and news Parquet shards via
`huggingface_hub` with live row-level `tqdm` progress bars, filters for
geopolitical/defence/strategic relevance, deduplicates against `corpus_provenance.db`,
and appends directly into `data/parquet/corpus_all.parquet`.

Usage:
    D:\\CUDA_ENV\\CUDA_ENV\\Scripts\\python.exe -m data_collection.hf_bulk_ingest --max-per-dataset 25000
    D:\\CUDA_ENV\\CUDA_ENV\\Scripts\\python.exe -m data_collection.hf_bulk_ingest --datasets lok_sabha,bharat_gov --max-per-dataset 5000
"""
import argparse
import os
import uuid
import warnings
from datetime import datetime, timezone
from typing import Any, Dict, List

os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
warnings.filterwarnings("ignore")

import pyarrow.parquet as pq
from huggingface_hub import HfApi, hf_hub_download
from tqdm import tqdm

from data_collection.classifier import classify_article
from data_collection.db import CorpusStore
from data_collection.parquet_store import load_existing_hashes
from data_collection.scrapers.base import normalize_content_hash, sha256_text
from data_collection.sqlite_store import SQLiteProvenanceDB

DEFENCE_MINISTRIES_FILTER = (
    "DEFENCE", "EXTERNAL AFFAIRS", "HOME AFFAIRS", "SPACE", "ATOMIC ENERGY",
    "COMMERCE", "ELECTRONICS", "CIVIL AVIATION", "SHIPPING", "PORTS",
)

GEOPOL_KEYWORDS = (
    "military", "defence", "defense", "missile", "nato", "pentagon", "bilateral",
    "sanctions", "geopolitics", "diplomacy", "foreign policy", "maritime", "naval",
    "air force", "drone", "uav", "treaty", "border", "indo-pacific", "sovereignty",
    "security council", "ceasefire", "nuclear", "aerospace", "summit",
)









def _list_hf_parquet_files(repo_id: str) -> List[str]:
    api = HfApi()
    files = api.list_repo_files(repo_id=repo_id, repo_type="dataset")
    return sorted([f for f in files if f.endswith(".parquet")])


def ingest_lok_sabha_qa(
    max_rows: int,
    seen_u: set[str],
    seen_c: set[str],
    max_shards: int = 5,
) -> List[Dict[str, Any]]:
    """Pull India Lok Sabha Parliamentary Q&As (opensansad/lok-sabha-qa) for strategic ministries."""
    pq_files = _list_hf_parquet_files("opensansad/lok-sabha-qa")[:max_shards]
    if not pq_files:
        return []

    records: List[Dict[str, Any]] = []
    for idx, fname in enumerate(pq_files, 1):
        if len(records) >= max_rows:
            break
        tqdm.write(f"[HF] Downloading/reading opensansad/lok-sabha-qa shard {idx}/{len(pq_files)}: {fname}")
        local_path = hf_hub_download(repo_id="opensansad/lok-sabha-qa", filename=fname, repo_type="dataset")
        table = pq.read_table(local_path)
        total_rows = table.num_rows

        with tqdm(
            total=total_rows,
            desc=f"lok-sabha shard {idx}/{len(pq_files)}",
            unit="row",
            colour="cyan",
            dynamic_ncols=True,
            mininterval=0.25,
        ) as pbar:
            for batch in table.to_batches(max_chunksize=1000):
                for row in batch.to_pylist():
                    pbar.update(1)
                    ministry = str(row.get("ministry") or "").upper()
                    if not any(k in ministry for k in DEFENCE_MINISTRIES_FILTER):
                        continue
                    q_text = str(row.get("question_text") or row.get("question") or "").strip()
                    a_text = str(row.get("answer_text") or row.get("answer") or "").strip()
                    subject = str(row.get("subject") or row.get("title") or f"Lok Sabha Q&A ({ministry})").strip()
                    full_text = f"Ministry: {ministry}\nSubject: {subject}\n\nQuestion:\n{q_text}\n\nAnswer:\n{a_text}".strip()
                    if len(full_text.split()) < 60:
                        continue

                    q_id = str(row.get("id") or row.get("question_no") or sha256_text(full_text)[:12])
                    orig_url = f"https://sansad.in/ls/questions/{q_id}"
                    uh = sha256_text(orig_url)
                    ch = normalize_content_hash(full_text)
                    if uh in seen_u or (ch and ch in seen_c):
                        continue
                    seen_u.add(uh)
                    if ch:
                        seen_c.add(ch)

                    art: Dict[str, Any] = {
                        "collector_name": "hf_opensansad",
                        "original_url": orig_url,
                        "resolved_url": orig_url,
                        "canonical_url": orig_url,
                        "title": subject[:500],
                        "description": q_text[:400],
                        "full_text": full_text,
                        "text_word_count": len(full_text.split()),
                        "source_name": "Lok Sabha (Digital Sansad)",
                        "source_domain": "sansad.in",
                        "source_home_url": "https://sansad.in",
                        "source_type": "official_ministry",
                        "source_country": "India",
                        "perspective_note": "Official Indian Parliament Q&A and Ministerial replies",
                        "published_at": str(row.get("date") or "") or None,
                        "authors": [str(row.get("member") or "Lok Sabha Member")],
                        "editors": [],
                        "scrape_status": "success",
                        "matched_query": f"hf:opensansad/lok-sabha-qa:{ministry}",
                        "raw_payload_json": {"ministry": ministry, "lok_sabha": row.get("lok_sabha")},
                    }
                    art.update(classify_article(art["title"], art["description"], full_text))
                    records.append(art)
                    pbar.set_postfix(kept=len(records))
                    if len(records) >= max_rows:
                        break
                if len(records) >= max_rows:
                    break
    return records


def ingest_bharat_gov(
    max_rows: int,
    seen_u: set[str],
    seen_c: set[str],
    max_shards: int = 2,
) -> List[Dict[str, Any]]:
    """Pull official .gov.in documents (ankitjh4/bharat-government-documents)."""
    pq_files = _list_hf_parquet_files("ankitjh4/bharat-government-documents")[:max_shards]
    if not pq_files:
        return []

    records: List[Dict[str, Any]] = []
    for idx, fname in enumerate(pq_files, 1):
        if len(records) >= max_rows:
            break
        tqdm.write(f"[HF] Downloading/reading ankitjh4/bharat-government-documents shard {idx}/{len(pq_files)}: {fname}")
        local_path = hf_hub_download(repo_id="ankitjh4/bharat-government-documents", filename=fname, repo_type="dataset")
        table = pq.read_table(local_path)

        with tqdm(
            total=table.num_rows,
            desc=f"bharat-gov shard {idx}/{len(pq_files)}",
            unit="row",
            colour="green",
            dynamic_ncols=True,
            mininterval=0.25,
        ) as pbar:
            for batch in table.to_batches(max_chunksize=1000):
                for row in batch.to_pylist():
                    pbar.update(1)
                    full_text = str(row.get("text") or row.get("content") or row.get("body") or "").strip()
                    if len(full_text.split()) < 80:
                        continue
                    title = str(row.get("title") or full_text.splitlines()[0][:160]).strip()
                    orig_url = str(row.get("url") or f"https://gov.in/doc/{sha256_text(full_text)[:16]}")
                    uh = sha256_text(orig_url)
                    ch = normalize_content_hash(full_text)
                    if uh in seen_u or (ch and ch in seen_c):
                        continue
                    seen_u.add(uh)
                    if ch:
                        seen_c.add(ch)

                    art: Dict[str, Any] = {
                        "collector_name": "hf_bharat_gov",
                        "original_url": orig_url,
                        "resolved_url": orig_url,
                        "canonical_url": orig_url,
                        "title": title[:500],
                        "description": full_text[:400],
                        "full_text": full_text,
                        "text_word_count": len(full_text.split()),
                        "source_name": "Government of India (.gov.in)",
                        "source_domain": "gov.in",
                        "source_home_url": "https://www.india.gov.in",
                        "source_type": "official_ministry",
                        "source_country": "India",
                        "perspective_note": "Official Government of India portal documents",
                        "published_at": str(row.get("date") or "") or None,
                        "authors": [],
                        "editors": [],
                        "scrape_status": "success",
                        "matched_query": "hf:ankitjh4/bharat-government-documents",
                        "raw_payload_json": {"shard": fname},
                    }
                    art.update(classify_article(art["title"], art["description"], full_text))
                    records.append(art)
                    pbar.set_postfix(kept=len(records))
                    if len(records) >= max_rows:
                        break
                if len(records) >= max_rows:
                    break
    return records


def ingest_cc_news(
    max_rows: int,
    seen_u: set[str],
    seen_c: set[str],
    max_shards: int = 2,
) -> List[Dict[str, Any]]:
    """Pull global geopolitical/defence news from Common Crawl News (lucadiliello/cc_news)."""
    pq_files = _list_hf_parquet_files("lucadiliello/cc_news")[:max_shards]
    if not pq_files:
        return []

    records: List[Dict[str, Any]] = []
    for idx, fname in enumerate(pq_files, 1):
        if len(records) >= max_rows:
            break
        tqdm.write(f"[HF] Downloading/reading lucadiliello/cc_news shard {idx}/{len(pq_files)}: {fname}")
        local_path = hf_hub_download(repo_id="lucadiliello/cc_news", filename=fname, repo_type="dataset")
        table = pq.read_table(local_path)

        with tqdm(
            total=table.num_rows,
            desc=f"cc_news shard {idx}/{len(pq_files)}",
            unit="row",
            colour="yellow",
            dynamic_ncols=True,
            mininterval=0.25,
        ) as pbar:
            for batch in table.to_batches(max_chunksize=1000):
                for row in batch.to_pylist():
                    pbar.update(1)
                    full_text = str(row.get("maintext") or row.get("text") or "").strip()
                    if len(full_text.split()) < 100:
                        continue
                    title = str(row.get("title") or "").strip()
                    hay = (title + " " + full_text[:1200]).lower()
                    if not any(kw in hay for kw in GEOPOL_KEYWORDS):
                        continue
                    orig_url = str(row.get("url") or f"https://ccnews.local/{sha256_text(full_text)[:16]}")
                    uh = sha256_text(orig_url)
                    ch = normalize_content_hash(full_text)
                    if uh in seen_u or (ch and ch in seen_c):
                        continue
                    seen_u.add(uh)
                    if ch:
                        seen_c.add(ch)

                    domain = str(row.get("source_domain") or "").strip() or "ccnews.org"
                    art: Dict[str, Any] = {
                        "collector_name": "hf_cc_news",
                        "original_url": orig_url,
                        "resolved_url": orig_url,
                        "canonical_url": orig_url,
                        "title": title[:500] or full_text[:120],
                        "description": str(row.get("description") or full_text[:400]),
                        "full_text": full_text,
                        "text_word_count": len(full_text.split()),
                        "source_name": domain,
                        "source_domain": domain,
                        "source_home_url": f"https://{domain}",
                        "source_type": "mainstream_news",
                        "source_country": None,
                        "perspective_note": "Common Crawl News global reporting",
                        "published_at": str(row.get("date_publish") or "") or None,
                        "authors": [],
                        "editors": [],
                        "scrape_status": "success",
                        "matched_query": "hf:lucadiliello/cc_news",
                        "raw_payload_json": {"shard": fname},
                    }
                    art.update(classify_article(art["title"], art["description"], full_text))
                    records.append(art)
                    pbar.set_postfix(kept=len(records))
                    if len(records) >= max_rows:
                        break
                if len(records) >= max_rows:
                    break
    return records


def main() -> None:
    parser = argparse.ArgumentParser(description="Ingest open-source HuggingFace Parquet datasets")
    parser.add_argument("--datasets", type=str, default="lok_sabha", help="Comma-separated: lok_sabha,bharat_gov,cc_news")
    parser.add_argument("--max-per-dataset", type=int, default=1500, help="Max records per dataset (default: 1500)")
    parser.add_argument("--max-shards", type=int, default=5, help="Max Parquet shards per dataset (default: 5)")
    args = parser.parse_args()

    selected = [s.strip().lower() for s in args.datasets.split(",") if s.strip()]
    run_id = "hf_" + datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S") + "_" + uuid.uuid4().hex[:6]

    print("[*] Loading existing URL & content hashes for deduplication...")
    pq_u, pq_c = load_existing_hashes()
    sq_u, sq_c = SQLiteProvenanceDB().get_seen_hashes()
    seen_u = pq_u | sq_u
    seen_c = pq_c | sq_c
    print(f"[*] Loaded {len(seen_u)} existing URL hashes and {len(seen_c)} content hashes.")

    all_records: List[Dict[str, Any]] = []
    if "lok_sabha" in selected:
        all_records.extend(ingest_lok_sabha_qa(args.max_per_dataset, seen_u, seen_c, max_shards=args.max_shards))
    if "bharat_gov" in selected:
        all_records.extend(ingest_bharat_gov(args.max_per_dataset, seen_u, seen_c, max_shards=args.max_shards))
    if "cc_news" in selected:
        all_records.extend(ingest_cc_news(args.max_per_dataset, seen_u, seen_c, max_shards=args.max_shards))

    if not all_records:
        print("[*] No new records ingested from Hugging Face datasets.")
        return

    store = CorpusStore(use_postgres=False)
    info = store.write_parquet(all_records, run_id)
    print(f"\n[PARQUET] Saved {info['run_count']} HF records -> {info['run_path']}")
    print(f"[MASTER]  Total unique in corpus_all.parquet: {info['total']} (+{info['new']} new)")
    print(f"[SQLITE]  Provenance DB synced: {info['sqlite']}")


if __name__ == "__main__":
    main()
