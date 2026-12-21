"""
Compact ZSTD-compressed Apache Parquet storage for collected articles & metadata.

Designed for downstream LLM data cleaning, filtering, deduplication, and
training (compatible with PyArrow, Pandas, Polars, DuckDB, and HuggingFace Datasets).
"""
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

import pyarrow as pa
import pyarrow.parquet as pq

from data_collection.config import PARQUET_DIR, STAGING_DIR
from data_collection.scrapers.base import (
    extract_domain,
    normalize_content_hash,
    normalize_url,
    sha256_text,
)

ARTICLE_ARROW_SCHEMA = pa.schema([
    pa.field("url_hash", pa.string()),
    pa.field("content_hash", pa.string()),
    pa.field("original_url", pa.string()),
    pa.field("resolved_url", pa.string()),
    pa.field("canonical_url", pa.string()),
    pa.field("collector_name", pa.string()),
    pa.field("matched_query", pa.string()),
    pa.field("source_name", pa.string()),
    pa.field("source_domain", pa.string()),
    pa.field("source_home_url", pa.string()),
    pa.field("source_type", pa.string()),
    pa.field("source_country", pa.string()),
    pa.field("perspective_note", pa.string()),
    pa.field("section_name", pa.string()),
    pa.field("title", pa.string()),
    pa.field("description", pa.string()),
    pa.field("full_text", pa.string()),
    pa.field("text_word_count", pa.int32()),
    pa.field("language", pa.string()),
    pa.field("authors", pa.list_(pa.string())),
    pa.field("editors", pa.list_(pa.string())),
    pa.field("ministries", pa.list_(pa.string())),
    pa.field("regions", pa.list_(pa.string())),
    pa.field("countries", pa.list_(pa.string())),
    pa.field("bilateral_pairs", pa.list_(pa.string())),
    pa.field("topics", pa.list_(pa.string())),
    pa.field("primary_topic", pa.string()),
    pa.field("keywords", pa.list_(pa.string())),
    pa.field("sentiment", pa.string()),
    pa.field("published_at", pa.string()),
    pa.field("modified_at", pa.string()),
    pa.field("staged_at", pa.string()),
    pa.field("scrape_status", pa.string()),
    pa.field("http_status", pa.int32()),
    pa.field("thumbnail_url", pa.string()),
    pa.field("fetch_run_id", pa.string()),
    pa.field("provenance_json", pa.string()),
    pa.field("raw_payload_json", pa.string()),
])


def _str_or_none(val: Any) -> Optional[str]:
    if val is None:
        return None
    s = str(val).strip()
    return s if s else None


def _str_list(val: Any) -> List[str]:
    if not val:
        return []
    if isinstance(val, str):
        return [val.strip()] if val.strip() else []
    out: List[str] = []
    for item in val:
        if item is None:
            continue
        s = str(item).strip()
        if s:
            out.append(s)
    return out


def _json_str(val: Any) -> str:
    if isinstance(val, str):
        return val
    return json.dumps(val or {}, ensure_ascii=False, default=str)


def normalize_article_record(art: Dict[str, Any], run_id: Optional[str] = None) -> Dict[str, Any]:
    """Normalize an enriched article dict to match ARTICLE_ARROW_SCHEMA."""
    raw_key = art.get("canonical_url") or art.get("resolved_url") or art.get("original_url") or ""
    canonical_key = normalize_url(raw_key)
    url_hash = art.get("url_hash") or sha256_text(canonical_key)
    full_text = _str_or_none(art.get("full_text")) or ""
    content_hash = art.get("content_hash") or normalize_content_hash(full_text)
    domain = _str_or_none(art.get("source_domain")) or extract_domain(canonical_key)
    word_count = art.get("text_word_count")
    if word_count is None:
        word_count = len(full_text.split()) if full_text else 0

    http_status = art.get("http_status")
    try:
        http_status = int(http_status) if http_status is not None else None
    except (TypeError, ValueError):
        http_status = None

    return {
        "url_hash": url_hash,
        "content_hash": content_hash,
        "original_url": _str_or_none(art.get("original_url")),
        "resolved_url": _str_or_none(art.get("resolved_url")),
        "canonical_url": _str_or_none(art.get("canonical_url")),
        "collector_name": _str_or_none(art.get("collector_name")) or "unknown",
        "matched_query": _str_or_none(art.get("matched_query")),
        "source_name": _str_or_none(art.get("source_name")) or domain,
        "source_domain": domain,
        "source_home_url": _str_or_none(art.get("source_home_url")),
        "source_type": _str_or_none(art.get("source_type")) or "mainstream_news",
        "source_country": _str_or_none(art.get("source_country")),
        "perspective_note": _str_or_none(art.get("perspective_note")),
        "section_name": _str_or_none(art.get("section_name")),
        "title": _str_or_none(art.get("title")) or "",
        "description": _str_or_none(art.get("description")),
        "full_text": full_text or None,
        "text_word_count": int(word_count),
        "language": _str_or_none(art.get("language")) or "en",
        "authors": _str_list(art.get("authors")),
        "editors": _str_list(art.get("editors")),
        "ministries": _str_list(art.get("ministries")),
        "regions": _str_list(art.get("regions")) or ["GLOBAL"],
        "countries": _str_list(art.get("countries")),
        "bilateral_pairs": _str_list(art.get("bilateral_pairs")),
        "topics": _str_list(art.get("topics")) or ["GEOPOLITICS"],
        "primary_topic": _str_or_none(art.get("primary_topic")) or "GEOPOLITICS",
        "keywords": _str_list(art.get("keywords"))[:30],
        "sentiment": _str_or_none(art.get("sentiment")),
        "published_at": _str_or_none(art.get("published_at")),
        "modified_at": _str_or_none(art.get("modified_at")),
        "staged_at": _str_or_none(art.get("staged_at")) or datetime.now(timezone.utc).isoformat(),
        "scrape_status": _str_or_none(art.get("scrape_status")) or "pending",
        "http_status": http_status,
        "thumbnail_url": _str_or_none(art.get("thumbnail_url")),
        "fetch_run_id": _str_or_none(art.get("fetch_run_id")) or run_id,
        "provenance_json": _json_str(art.get("provenance_json")),
        "raw_payload_json": _json_str(art.get("raw_payload_json")),
    }


def write_parquet_records(
    records: Iterable[Dict[str, Any]],
    out_path: Path,
    run_id: Optional[str] = None,
    compression: str = "zstd",
) -> int:
    """Write normalized article records to a ZSTD-compressed Parquet file."""
    rows = [normalize_article_record(r, run_id=run_id) for r in records]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    table = pa.Table.from_pylist(rows, schema=ARTICLE_ARROW_SCHEMA)
    pq.write_table(table, out_path, compression=compression, use_dictionary=True)
    return len(rows)


def load_existing_hashes(master_path: Optional[Path] = None) -> tuple[set[str], set[str]]:
    """Load already-collected url_hash and content_hash sets from corpus_all.parquet."""
    target = master_path or (PARQUET_DIR / "corpus_all.parquet")
    if not target.exists():
        return set(), set()
    table = pq.read_table(target, columns=["url_hash", "content_hash"])
    url_hashes = {h for h in table.column("url_hash").to_pylist() if h}
    content_hashes = {h for h in table.column("content_hash").to_pylist() if h}
    return url_hashes, content_hashes


def upsert_master_parquet(
    new_records: Iterable[Dict[str, Any]],
    run_id: Optional[str] = None,
    master_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """
    Merge new_records into data/parquet/corpus_all.parquet, deduplicating by:
      1. url_hash (normalized canonical/resolved/original URL)
      2. content_hash (normalized full_text SHA-256, catching syndicated copies across sites)
    Keeps the version with higher text_word_count (or newer staged_at on ties).
    """
    target = master_path or (PARQUET_DIR / "corpus_all.parquet")
    merged: Dict[str, Dict[str, Any]] = {}
    content_to_url: Dict[str, str] = {}

    if target.exists():
        existing_table = pq.read_table(target)
        for row in existing_table.to_pylist():
            uh = row.get("url_hash")
            ch = row.get("content_hash")
            if uh:
                merged[uh] = row
                if ch:
                    content_to_url.setdefault(ch, uh)

    before_count = len(merged)
    new_count = 0
    updated_count = 0
    dedup_content_skipped = 0

    for art in new_records:
        rec = normalize_article_record(art, run_id=run_id)
        uh = rec["url_hash"]
        ch = rec.get("content_hash")

        # 1. Exact URL match
        prev = merged.get(uh)
        if prev is not None:
            prev_wc = int(prev.get("text_word_count") or 0)
            curr_wc = int(rec.get("text_word_count") or 0)
            if curr_wc > prev_wc or (curr_wc == prev_wc and (rec.get("staged_at") or "") > (prev.get("staged_at") or "")):
                merged[uh] = rec
                if ch:
                    content_to_url[ch] = uh
                updated_count += 1
            continue

        # 2. Same article body syndicated/republished on a different URL/site
        if ch and ch in content_to_url:
            dedup_content_skipped += 1
            continue

        merged[uh] = rec
        if ch:
            content_to_url[ch] = uh
        new_count += 1

    all_rows = sorted(
        merged.values(),
        key=lambda r: (r.get("published_at") or "", r.get("staged_at") or ""),
        reverse=True,
    )
    write_parquet_records(all_rows, target)
    return {
        "master_path": target,
        "before": before_count,
        "new": new_count,
        "updated": updated_count,
        "dedup_content_skipped": dedup_content_skipped,
        "total": len(all_rows),
    }


def merge_staged_jsonl_to_parquet(master_path: Optional[Path] = None) -> Dict[str, Any]:
    """Convert and merge all data/staged/corpus_*.jsonl files into corpus_all.parquet."""
    files = sorted(STAGING_DIR.glob("corpus_*.jsonl"))
    records: List[Dict[str, Any]] = []
    for path in files:
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                records.append(json.loads(line))
    if not records:
        return {"master_path": master_path or (PARQUET_DIR / "corpus_all.parquet"), "before": 0, "new": 0, "updated": 0, "total": 0}
    return upsert_master_parquet(records, master_path=master_path)
