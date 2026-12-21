"""
Open-Source Bulk Dataset Ingestor (Hugging Face Parquet -> SQLite + Master Parquet).

Streams/downloads open-source government, parliamentary, and policy Parquet
datasets via `huggingface_hub` + `duckdb`, filters for geopolitical/defence/
strategic relevance, deduplicates against `corpus_provenance.db`, and appends
directly into `data/parquet/corpus_all.parquet`.

Usage:
    D:\\CUDA_ENV\\CUDA_ENV\\Scripts\\python.exe -m data_collection.hf_bulk_ingest --max-per-dataset 2000
"""
import argparse
import uuid
from datetime import datetime, timezone
from typing import Any, Dict, List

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


def _download_hf_parquet_files(repo_id: str, limit_files: int = 1) -> List[str]:
    api = HfApi()
    files = api.list_repo_files(repo_id=repo_id, repo_type="dataset")
    pq_files = sorted([f for f in files if f.endswith(".parquet")])[:limit_files]
    local_paths: List[str] = []
    for fname in pq_files:
        local_paths.append(hf_hub_download(repo_id=repo_id, filename=fname, repo_type="dataset"))
    return local_paths


def ingest_lok_sabha_qa(max_rows: int, seen_u: set[str], seen_c: set[str]) -> List[Dict[str, Any]]:
    """Pull India Lok Sabha Parliamentary Q&As (opensansad/lok-sabha-qa) for strategic ministries."""
    paths = _download_hf_parquet_files("opensansad/lok-sabha-qa", limit_files=1)
    if not paths:
        return []
    table = pq.read_table(paths[0])
    rows = table.to_pylist()

    records: List[Dict[str, Any]] = []
    for row in rows:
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
        if len(records) >= max_rows:
            break
    return records


def main() -> None:
    parser = argparse.ArgumentParser(description="Ingest open-source HuggingFace Parquet datasets")
    parser.add_argument("--max-per-dataset", type=int, default=1500, help="Max records per dataset (default: 1500)")
    args = parser.parse_args()

    run_id = "hf_" + datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S") + "_" + uuid.uuid4().hex[:6]
    pq_u, pq_c = load_existing_hashes()
    sq_u, sq_c = SQLiteProvenanceDB().get_seen_hashes()
    seen_u = pq_u | sq_u
    seen_c = pq_c | sq_c

    all_records: List[Dict[str, Any]] = []
    with tqdm(total=1, desc="Ingesting HF datasets", unit="ds", colour="magenta", dynamic_ncols=True) as pbar:
        ls_records = ingest_lok_sabha_qa(args.max_per_dataset, seen_u, seen_c)
        all_records.extend(ls_records)
        pbar.set_postfix_str(f"opensansad/lok-sabha-qa +{len(ls_records)}")
        pbar.update(1)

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
