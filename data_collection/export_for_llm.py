"""
Export collected articles with full provenance to JSONL for Small-LLM training:
  - Pretraining corpus (clean full_text + source/date/region/topic metadata header)
  - Provenance-tracked records (writer, editor, ministry, source_type, perspective_note, URL)

Usage:
    D:\\CUDA_ENV\\CUDA_ENV\\Scripts\\python.exe -m data_collection.export_for_llm --min-words 80
"""
import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import psycopg2
import pyarrow as pa
import pyarrow.parquet as pq
from psycopg2.extras import RealDictCursor
from tqdm import tqdm

from data_collection.config import EXPORTS_DIR, PARQUET_DIR, PG_DB, PG_HOST, PG_PASSWORD, PG_PORT, PG_USER, STAGING_DIR


def format_llm_document(row: dict) -> str:
    authors = ", ".join(row.get("authors") or []) or "Unknown"
    editors = ", ".join(row.get("editors") or []) or "Unknown"
    ministries = ", ".join(row.get("ministries") or []) or "None"
    regions = ", ".join(row.get("regions") or [])
    topics = ", ".join(row.get("topics") or [])
    bilateral = ", ".join(row.get("bilateral_pairs") or []) or "None"
    body = (row.get("full_text") or row.get("description") or "").strip()

    header = (
        f"[SOURCE: {row.get('source_display_name') or row.get('source_name') or 'Unknown'} "
        f"({row.get('source_type') or 'news'}, {row.get('source_country') or 'Global'})]\n"
        f"[PERSPECTIVE: {row.get('perspective_note') or 'General reporting'}]\n"
        f"[DATE: {row.get('published_at') or 'Unknown'}]\n"
        f"[AUTHORS: {authors} | EDITORS: {editors}]\n"
        f"[MINISTRIES: {ministries} | REGIONS: {regions} | BILATERAL: {bilateral}]\n"
        f"[TOPICS: {topics}]\n"
        f"[URL: {row.get('canonical_url') or row.get('resolved_url') or row.get('original_url')}]\n"
        f"# {row.get('title')}\n\n"
    )
    return header + body


def export_from_postgres(min_words: int, out_path: Path) -> int:
    conn = psycopg2.connect(host=PG_HOST, port=PG_PORT, user=PG_USER, password=PG_PASSWORD, dbname=PG_DB)
    count = 0
    try:
        with conn.cursor(cursor_factory=RealDictCursor) as cur:
            cur.execute(
                """
                SELECT * FROM v_articles_provenance
                WHERE COALESCE(text_word_count, 0) >= %s
                ORDER BY published_at DESC NULLS LAST
                """,
                (min_words,),
            )
            rows = cur.fetchall()
            with out_path.open("w", encoding="utf-8") as fh:
                for row in tqdm(rows, desc="Exporting from PG", unit="art", colour="magenta"):
                    row_dict = dict(row)
                    row_dict["published_at"] = str(row_dict["published_at"]) if row_dict.get("published_at") else None
                    row_dict["modified_at"] = str(row_dict["modified_at"]) if row_dict.get("modified_at") else None
                    row_dict["llm_text"] = format_llm_document(row_dict)
                    fh.write(json.dumps(row_dict, ensure_ascii=False, default=str) + "\n")
                    count += 1
    finally:
        conn.close()
    return count


def export_from_parquet(min_words: int, out_path: Path) -> int:
    master_path = PARQUET_DIR / "corpus_all.parquet"
    if not master_path.exists():
        return 0
    table = pq.read_table(master_path)
    rows = table.to_pylist()
    filtered = [r for r in rows if int(r.get("text_word_count") or 0) >= min_words]
    for r in filtered:
        r["llm_text"] = format_llm_document(r)

    if out_path.suffix == ".parquet":
        if not filtered:
            return 0
        out_table = pa.Table.from_pylist(filtered)
        pq.write_table(out_table, out_path, compression="zstd", use_dictionary=True)
    else:
        with out_path.open("w", encoding="utf-8") as fh:
            for r in filtered:
                fh.write(json.dumps(r, ensure_ascii=False, default=str) + "\n")
    return len(filtered)


def export_from_staged(min_words: int, out_path: Path) -> int:
    files = sorted(STAGING_DIR.glob("corpus_*.jsonl"))
    rows = []
    for path in files:
        for ln in path.read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            row = json.loads(ln)
            if int(row.get("text_word_count") or 0) < min_words:
                continue
            row["llm_text"] = format_llm_document(row)
            rows.append(row)

    if out_path.suffix == ".parquet":
        if not rows:
            return 0
        out_table = pa.Table.from_pylist(rows)
        pq.write_table(out_table, out_path, compression="zstd", use_dictionary=True)
    else:
        with out_path.open("w", encoding="utf-8") as fh:
            for row in rows:
                fh.write(json.dumps(row, ensure_ascii=False, default=str) + "\n")
    return len(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="Export corpus with provenance for LLM training")
    parser.add_argument("--min-words", type=int, default=80, help="Minimum word count (default: 80)")
    parser.add_argument("--from-staged", action="store_true", help="Export from data/staged instead of PostgreSQL")
    parser.add_argument("--from-parquet", action="store_true", help="Export from data/parquet/corpus_all.parquet")
    parser.add_argument("--format", choices=["parquet", "jsonl"], default="parquet", help="Output format (default: parquet)")
    args = parser.parse_args()

    ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    out_path = EXPORTS_DIR / f"geopol_llm_corpus_{ts}.{args.format}"
    if args.from_parquet or (not args.from_staged and (PARQUET_DIR / "corpus_all.parquet").exists()):
        n = export_from_parquet(args.min_words, out_path)
    elif args.from_staged:
        n = export_from_staged(args.min_words, out_path)
    else:
        try:
            n = export_from_postgres(args.min_words, out_path)
        except Exception as exc:
            print(f"[WARN] PostgreSQL unavailable ({exc}); exporting from staged JSONL instead.")
            n = export_from_staged(args.min_words, out_path)

    print(f"[OK] Exported {n} provenance-tagged documents to {out_path}")


if __name__ == "__main__":
    main()
