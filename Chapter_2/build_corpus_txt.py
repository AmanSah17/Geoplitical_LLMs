"""
Build an appended, cleaned UTF-8 text corpus (`Chapter_2/geopol_corpus.txt`)
from `data/parquet/corpus_all.parquet` as a drop-in replacement for `the-verdict.txt`
in Chapter 2 (`ch02 (1).ipynb` & `dataloader.ipynb`).

Each independent article is separated by `<|endoftext|>` so `tiktoken` BPE
and `GPTDatasetV1(..., allowed_special={"<|endoftext|>"})` never bleed context
across unrelated articles.

Usage:
    D:\\CUDA_ENV\\CUDA_ENV\\Scripts\\python.exe Chapter_2\\build_corpus_txt.py
    D:\\CUDA_ENV\\CUDA_ENV\\Scripts\\python.exe Chapter_2\\build_corpus_txt.py --no-cap --out Chapter_2\\geopol_corpus_all.txt
"""
import argparse
import html
import re
from collections import defaultdict
from pathlib import Path
from typing import Dict, List

import pyarrow.parquet as pq
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MASTER_PARQUET = PROJECT_ROOT / "data" / "parquet" / "corpus_all.parquet"
DEFAULT_OUT = Path(__file__).resolve().parent / "geopol_corpus.txt"


def clean_text(raw: str) -> str:
    if not raw:
        return ""
    text = html.unescape(raw)
    text = re.sub(r"\r\n?", "\n", text)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def format_document(row: Dict, max_words: int, include_header: bool = True) -> str:
    body = clean_text(row.get("full_text") or "")
    if not body:
        return ""
    words = body.split()
    if max_words > 0 and len(words) > max_words:
        body = " ".join(words[:max_words])

    title = clean_text(row.get("title") or "")
    if not include_header:
        return f"{title}\n\n{body}" if title else body

    src = row.get("source_name") or row.get("source_domain") or "Unknown"
    stype = row.get("source_type") or "news"
    country = row.get("source_country") or "Global"
    regions = ", ".join(row.get("regions") or []) or "GLOBAL"
    bilateral = ", ".join(row.get("bilateral_pairs") or []) or "None"
    topic = row.get("primary_topic") or "GEOPOLITICS"
    pub = (row.get("published_at") or "")[:10] or "Unknown"

    header = (
        f"[SOURCE: {src} | TYPE: {stype} | COUNTRY: {country} | DATE: {pub}]\n"
        f"[TOPIC: {topic} | REGIONS: {regions} | BILATERAL: {bilateral}]\n"
        f"# {title}\n\n"
    )
    return header + body


def main() -> None:
    parser = argparse.ArgumentParser(description="Build appended geopol_corpus.txt for Chapter 2 tokenization")
    parser.add_argument("--parquet", type=Path, default=MASTER_PARQUET)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--min-words", type=int, default=80, help="Minimum words per article (default: 80)")
    parser.add_argument("--max-words-per-doc", type=int, default=6000, help="Truncate ultra-long docs (0 = no limit)")
    parser.add_argument("--max-per-domain", type=int, default=5000, help="Cap docs per domain for balance (default: 5000)")
    parser.add_argument("--no-cap", action="store_true", help="Disable per-domain cap and max-words truncation")
    parser.add_argument("--no-header", action="store_true", help="Omit [SOURCE/TOPIC/BILATERAL] metadata headers")
    args = parser.parse_args()

    if not args.parquet.exists():
        raise FileNotFoundError(f"Master Parquet not found: {args.parquet}")

    table = pq.read_table(args.parquet)
    rows = table.to_pylist()

    max_per_domain = 0 if args.no_cap else args.max_per_domain
    max_words = 0 if args.no_cap else args.max_words_per_doc

    domain_counts: Dict[str, int] = defaultdict(int)
    docs: List[str] = []
    skipped_short = 0
    skipped_cap = 0

    for row in tqdm(rows, desc="Building appended corpus", unit="doc", colour="cyan", dynamic_ncols=True):
        wc = int(row.get("text_word_count") or 0)
        if wc < args.min_words:
            skipped_short += 1
            continue
        domain = (row.get("source_domain") or "unknown").lower()
        if max_per_domain > 0 and domain_counts[domain] >= max_per_domain:
            skipped_cap += 1
            continue
        formatted = format_document(row, max_words=max_words, include_header=not args.no_header)
        if not formatted:
            continue
        domain_counts[domain] += 1
        docs.append(formatted)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    separator = "\n<|endoftext|>\n"
    appended = separator.join(docs) + "\n<|endoftext|>\n"
    args.out.write_text(appended, encoding="utf-8")

    size_mb = args.out.stat().st_size / (1024 * 1024)
    print(f"\n[OK] Wrote {len(docs):,} documents to {args.out}")
    print(f"     File size     : {size_mb:.2f} MB ({len(appended):,} chars)")
    print(f"     Skipped short : {skipped_short:,} (< {args.min_words} words)")
    print(f"     Skipped cap   : {skipped_cap:,} (> {max_per_domain} docs/domain)")


if __name__ == "__main__":
    main()
