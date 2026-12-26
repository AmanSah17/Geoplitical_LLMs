"""
Consolidate, clean, deduplicate, language-verify, and tokenize corpus_all.parquet
into a tiered DuckDB + ZSTD Parquet training database for Small LLM pretraining.

Usage:
    D:\\CUDA_ENV\\CUDA_ENV\\Scripts\\python.exe Chapter_1_data_collection\\build_clean_corpus.py
"""
from __future__ import annotations

import hashlib
import json
import re
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import duckdb
import pyarrow as pa
import pyarrow.parquet as pq
import tiktoken
from tqdm import tqdm

# Paths
ROOT = Path(__file__).resolve().parent.parent
PARQUET_DIR = ROOT / "data" / "parquet"
RUNS_DIR = PARQUET_DIR / "runs"
MASTER_PATH = PARQUET_DIR / "corpus_all.parquet"

OUT_DIR = ROOT / "data" / "training"
OUT_PARQUET_DIR = OUT_DIR / "parquet"
DUCKDB_PATH = OUT_DIR / "training_corpus.duckdb"
REPORT_PATH = OUT_DIR / "cleaning_report.json"

# Cleaning thresholds
MIN_WORDS = 80
MAX_WORDS = 15_000
VAL_MOD = 20  # 1/20 = 5% deterministic validation split

TIER1_COLLECTORS = {
    "sitemap",
    "rss_feed",
    "guardian_api",
    "hf_opensansad",
    "gdelt",
    "google_news_rss",
    "newsdata_api",
}

# Compiled boilerplate / junk regexes
BOILERPLATE_PATTERNS = [
    re.compile(r"get daily updates directly to your inbox\s*\+?\s*subscribe.*?(?:invalid email|privacy notice)", re.IGNORECASE | re.DOTALL),
    re.compile(r"get the biggest [^.]{0,40} stories by email\s*subscribe.*?(?:invalid email|privacy notice)", re.IGNORECASE | re.DOTALL),
    re.compile(r"get [^.]{0,40} updates directly to your inbox\s*\+?\s*subscribe.*?(?:invalid email|privacy notice)", re.IGNORECASE | re.DOTALL),
    re.compile(r"sign up to free email alerts from [^.]{0,50} subscribe.*?(?:invalid email|privacy notice)", re.IGNORECASE | re.DOTALL),
    re.compile(r"the video will start in \d+\s*cancel", re.IGNORECASE),
    re.compile(r"thank you for subscribing!\s*(?:could not subscribe,?\s*try again later\s*)?(?:invalid email)?", re.IGNORECASE),
    re.compile(r"see our privacy notice(?:\s*could not subscribe,?\s*try again later\s*invalid email)?", re.IGNORECASE),
    re.compile(r"share on facebook\s*share (?:of|on) x \(formerly twitter\)\s*share on linkedin", re.IGNORECASE),
    re.compile(r"sign up for our newsletter.*?(?:\n|$)", re.IGNORECASE),
    re.compile(r"click here to subscribe.*?(?:\n|$)", re.IGNORECASE),
    re.compile(r"read more:.*?(?:\n|$)", re.IGNORECASE),
]

TEMPLATE_JUNK_RX = re.compile(r"\{\{(?:title|start_at_rate|format_dollars|start_price|format_cents)\}\}", re.IGNORECASE)
WHITESPACE_MULTI_SPACE_RX = re.compile(r"[ \t\u00a0]+")
WHITESPACE_MULTI_NL_RX = re.compile(r"\n{3,}")
ALPHA_NUM_RX = re.compile(r"[^a-z0-9]+")

# Strict strategic relevance keywords (word-boundary compiled)
_RAW_STRATEGIC_KW = [
    "military", "defence", "defense", "missile", "nato", "pentagon", "bilateral",
    "sanctions", "geopolitics", "geopolitical", "diplomacy", "diplomatic",
    "foreign policy", "maritime", "naval", "navy", "army", "air force", "drone",
    "uav", "treaty", "border", "indo-pacific", "sovereignty", "security council",
    "ceasefire", "nuclear", "aerospace", "warship", "submarine", "artillery",
    "fighter jet", "radar", "satellite", "alliance", "troops", "battalion",
    "brigade", "drdo", "isro", "brahmos", "rafale", "tejas", "aircraft carrier",
    "cybersecurity", "electronic warfare", "ballistic", "hypersonic", "ammunition",
    "procurement", "defence corridor", "defense budget", "national security",
    "ministry of defence", "external affairs", "state department", "foreign minister",
    "strategic partnership", "joint exercise", "quad", "aukus", "brics", "unsc",
]
STRATEGIC_KW_RX = [re.compile(rf"(?<!\w){re.escape(k)}(?!\w)", re.IGNORECASE) for k in _RAW_STRATEGIC_KW]

_BHARAT_GOV_JUNK_TITLE_KW = (
    "district judiciary",
    "eprocurement",
    "pmgsy",
    "paatra_nodal",
    "paatra nodal",
    "patra soochi",
    "automatically generated pdf from existing images",
    "construction workers welfare",
    "mandi parishad",
    "ration card",
    "birth certificate",
    "property tax",
    "tinsukia",
    "gradation list",
    "cause list",
    "recruitment notice",
    "tender notice",
)

_BHARAT_GOV_KEEP_KW = _RAW_STRATEGIC_KW + [
    "policy", "ministry", "parliament", "act,", "bill,", "regulation",
    "infrastructure", "aviation", "shipping", "ports", "commerce", "trade",
    "semiconductor", "quantum", "artificial intelligence", "energy", "telecom",
    "electronics", "economy", "export", "investment", "security",
]
BHARAT_GOV_KEEP_RX = [re.compile(rf"(?<!\w){re.escape(k)}(?!\w)", re.IGNORECASE) for k in _BHARAT_GOV_KEEP_KW]

_BAD_TITLES = {
    "home",
    "defense one",
    "untitled",
    "document",
    "index",
    "page",
}

CLEAN_SCHEMA = pa.schema([
    pa.field("doc_id", pa.string()),
    pa.field("url_hash", pa.string()),
    pa.field("clean_content_hash", pa.string()),
    pa.field("quality_tier", pa.string()),
    pa.field("split", pa.string()),
    pa.field("collector_name", pa.string()),
    pa.field("source_name", pa.string()),
    pa.field("source_domain", pa.string()),
    pa.field("source_type", pa.string()),
    pa.field("source_country", pa.string()),
    pa.field("perspective_note", pa.string()),
    pa.field("canonical_url", pa.string()),
    pa.field("title", pa.string()),
    pa.field("clean_text", pa.string()),
    pa.field("llm_text", pa.string()),
    pa.field("word_count", pa.int32()),
    pa.field("char_count", pa.int32()),
    pa.field("token_count", pa.int32()),
    pa.field("detected_lang", pa.string()),
    pa.field("original_lang", pa.string()),
    pa.field("primary_topic", pa.string()),
    pa.field("topics", pa.list_(pa.string())),
    pa.field("regions", pa.list_(pa.string())),
    pa.field("countries", pa.list_(pa.string())),
    pa.field("bilateral_pairs", pa.list_(pa.string())),
    pa.field("ministries", pa.list_(pa.string())),
    pa.field("authors", pa.list_(pa.string())),
    pa.field("published_at", pa.string()),
    pa.field("fetch_run_id", pa.string()),
])


def detect_language_by_script(text: str) -> str:
    """Fast deterministic Unicode-script detector on the first 2,000 chars."""
    sample = text[:2000]
    if not sample:
        return "unknown"

    latin = 0
    devanagari = 0
    kannada = 0
    indic_other = 0
    cjk = 0
    cyrillic = 0
    arabic = 0

    for ch in sample:
        o = ord(ch)
        if (65 <= o <= 90) or (97 <= o <= 122):
            latin += 1
        elif 0x0900 <= o <= 0x097F:
            devanagari += 1
        elif 0x0C80 <= o <= 0x0CFF:
            kannada += 1
        elif (0x0980 <= o <= 0x0C7F) or (0x0D00 <= o <= 0x0D7F):
            indic_other += 1
        elif (0x4E00 <= o <= 0x9FFF) or (0x3040 <= o <= 0x30FF) or (0xAC00 <= o <= 0xD7AF):
            cjk += 1
        elif 0x0400 <= o <= 0x04FF:
            cyrillic += 1
        elif 0x0600 <= o <= 0x06FF:
            arabic += 1

    letters = latin + devanagari + kannada + indic_other + cjk + cyrillic + arabic
    if letters == 0:
        return "unknown"

    non_latin = letters - latin
    if devanagari / letters >= 0.05:
        return "hi"
    if kannada / letters >= 0.05:
        return "kn"
    if indic_other / letters >= 0.05:
        return "indic"
    if cjk / letters >= 0.05:
        return "cjk"
    if cyrillic / letters >= 0.05:
        return "cyrillic"
    if arabic / letters >= 0.05:
        return "arabic"
    if latin / letters >= 0.85 and non_latin / letters < 0.05:
        return "en"
    return "other"


def clean_boilerplate(text: str) -> str:
    t = text.replace("\r\n", "\n").replace("\r", "\n")
    for rx in BOILERPLATE_PATTERNS:
        t = rx.sub(" ", t)
    lines = [WHITESPACE_MULTI_SPACE_RX.sub(" ", ln).strip() for ln in t.split("\n")]
    t = "\n".join(ln for ln in lines if ln)
    t = WHITESPACE_MULTI_NL_RX.sub("\n\n", t).strip()
    return t


def clean_title(title: Optional[str], clean_text: str) -> str:
    t = WHITESPACE_MULTI_SPACE_RX.sub(" ", (title or "")).strip()
    t_low = t.lower()
    is_bad = (
        not t
        or t_low in _BAD_TITLES
        or "subscribe" in t_low and "inbox" in t_low
        or "stories by email" in t_low
        or "video will start in" in t_low
        or t_low.startswith("http://")
        or t_low.startswith("https://")
        or t_low.startswith("/cms/")
        or t_low.startswith("/documents/")
    )
    if is_bad:
        first_line = clean_text.split("\n", 1)[0].strip()
        if len(first_line) > 140:
            first_line = first_line[:137].rsplit(" ", 1)[0] + "..."
        return first_line or "Untitled"
    return t[:500]


def is_tabular_dump(text: str) -> bool:
    """Reject giant OCR/PDF table dumps with very high digit ratio or tiny lines."""
    sample = text[:5000]
    if not sample:
        return True
    digits = sum(1 for ch in sample if ch.isdigit())
    alpha = sum(1 for ch in sample if ch.isalpha())
    if alpha == 0 or (digits / max(len(sample), 1)) > 0.35:
        return True
    lines = [ln for ln in sample.splitlines() if ln.strip()]
    if len(lines) >= 25:
        avg_line_len = sum(len(ln) for ln in lines) / len(lines)
        if avg_line_len < 22:
            return True
    return False


def normalized_hash(text: str) -> str:
    norm = ALPHA_NUM_RX.sub("", text.lower())
    return hashlib.sha256(norm.encode("utf-8", errors="ignore")).hexdigest()


def format_llm_document(rec: Dict[str, Any]) -> str:
    regions = ", ".join(rec["regions"]) if rec["regions"] else "GLOBAL"
    topics = ", ".join(rec["topics"]) if rec["topics"] else rec["primary_topic"]
    bilateral = ", ".join(rec["bilateral_pairs"]) if rec["bilateral_pairs"] else "None"
    ministries = ", ".join(rec["ministries"]) if rec["ministries"] else "None"
    date_str = rec["published_at"] or "Unknown"
    header = (
        f"[SOURCE: {rec['source_name']} ({rec['source_type']}, {rec['source_country'] or 'Global'})]\n"
        f"[DATE: {date_str}]\n"
        f"[REGIONS: {regions} | BILATERAL: {bilateral} | MINISTRIES: {ministries}]\n"
        f"[TOPICS: {topics}]\n"
        f"# {rec['title']}\n\n"
    )
    return header + rec["clean_text"]


def verify_runs_merged() -> Dict[str, Any]:
    run_files = sorted(RUNS_DIR.glob("*.parquet"))
    run_uh = set()
    raw_run_rows = 0
    for rf in run_files:
        t = pq.read_table(rf, columns=["url_hash"])
        raw_run_rows += t.num_rows
        run_uh.update(h for h in t.column("url_hash").to_pylist() if h)
    master_uh = set(h for h in pq.read_table(MASTER_PATH, columns=["url_hash"]).column("url_hash").to_pylist() if h)
    return {
        "run_files": len(run_files),
        "raw_run_rows": raw_run_rows,
        "unique_run_url_hashes": len(run_uh),
        "master_url_hashes": len(master_uh),
        "missing_from_master": len(run_uh - master_uh),
        "extra_in_master": len(master_uh - run_uh),
    }


def write_parquet(rows: List[Dict[str, Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tbl = pa.Table.from_pylist(rows, schema=CLEAN_SCHEMA)
    pq.write_table(tbl, path, compression="zstd", use_dictionary=True)


def main() -> None:
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    OUT_PARQUET_DIR.mkdir(parents=True, exist_ok=True)

    print("[1/6] Verifying runs/*.parquet vs corpus_all.parquet...")
    merge_check = verify_runs_merged()
    print(f"      Run files: {merge_check['run_files']} ({merge_check['raw_run_rows']:,} raw rows)")
    print(f"      Master unique URLs: {merge_check['master_url_hashes']:,} | Missing from master: {merge_check['missing_from_master']}")

    print("[2/6] Loading corpus_all.parquet...")
    table = pq.read_table(MASTER_PATH, columns=[
        "url_hash", "content_hash", "canonical_url", "resolved_url", "original_url",
        "collector_name", "source_name", "source_domain", "source_type", "source_country",
        "perspective_note", "title", "full_text", "text_word_count", "language",
        "authors", "ministries", "regions", "countries", "bilateral_pairs",
        "topics", "primary_topic", "published_at", "scrape_status", "fetch_run_id",
    ])
    rows = table.to_pylist()
    raw_count = len(rows)
    print(f"      Loaded {raw_count:,} rows.")

    print("[3/6] Computing exact BEFORE GPT-2 token counts (tiktoken)...")
    enc = tiktoken.get_encoding("gpt2")
    raw_nonempty = 0
    raw_words = 0
    raw_chars = 0
    raw_tokens = 0
    for r in tqdm(rows, desc="Before token count", unit="doc", dynamic_ncols=True):
        ft = r.get("full_text")
        if ft and ft.strip():
            raw_nonempty += 1
            raw_words += len(ft.split())
            raw_chars += len(ft)
            raw_tokens += len(enc.encode(ft, disallowed_special=()))

    print(f"      BEFORE: {raw_count:,} rows | {raw_nonempty:,} non-empty | {raw_words:,} words | {raw_tokens:,} GPT-2 tokens")

    print("[4/6] Cleaning, filtering, language-verifying & deduplicating...")
    drops = Counter()
    seen_clean_hashes = set()
    kept_en: List[Dict[str, Any]] = []
    kept_non_en: List[Dict[str, Any]] = []

    for r in tqdm(rows, desc="Cleaning corpus", unit="doc", dynamic_ncols=True):
        status = (r.get("scrape_status") or "").lower()
        ft = r.get("full_text") or ""
        if status == "failed" or not ft.strip():
            drops["failed_or_empty"] += 1
            continue

        if TEMPLATE_JUNK_RX.search(ft[:2000]) or TEMPLATE_JUNK_RX.search(r.get("title") or ""):
            drops["template_js_junk"] += 1
            continue

        cleaned = clean_boilerplate(ft)
        words = cleaned.split()
        wc = len(words)
        if wc < MIN_WORDS:
            drops["too_short_lt_80w"] += 1
            continue
        if wc > MAX_WORDS:
            drops["too_long_gt_15k_w"] += 1
            continue

        collector = r.get("collector_name") or "unknown"
        title_clean = clean_title(r.get("title"), cleaned)

        if is_tabular_dump(cleaned):
            drops["tabular_or_digit_dump"] += 1
            continue

        # Relevance gates for noisy bulk sources
        if collector == "hf_cc_news":
            hay = title_clean + " " + cleaned[:2500]
            hits = sum(1 for rx in STRATEGIC_KW_RX if rx.search(hay))
            if hits < 2:
                drops["cc_news_off_topic"] += 1
                continue
        elif collector == "hf_bharat_gov":
            t_low = title_clean.lower()
            orig_title_low = (r.get("title") or "").lower()
            if any(jk in t_low or jk in orig_title_low for jk in _BHARAT_GOV_JUNK_TITLE_KW):
                drops["bharat_gov_portal_junk"] += 1
                continue
            hay = title_clean + " " + cleaned[:2500]
            if not any(rx.search(hay) for rx in BHARAT_GOV_KEEP_RX):
                drops["bharat_gov_off_topic"] += 1
                continue

        # Content deduplication on cleaned text
        ch = normalized_hash(cleaned)
        if ch in seen_clean_hashes:
            drops["duplicate_clean_body"] += 1
            continue
        seen_clean_hashes.add(ch)

        # Script-based language detection
        detected_lang = detect_language_by_script(cleaned)
        orig_lang = r.get("language") or "unknown"

        # Determine split deterministically (5% val)
        split_bucket = int(ch[:8], 16) % VAL_MOD
        split = "val" if split_bucket == 0 else "train"

        tier = "tier1_gold" if collector in TIER1_COLLECTORS else "tier2_silver"
        if detected_lang != "en":
            tier = "non_english"

        rec: Dict[str, Any] = {
            "doc_id": ch[:16],
            "url_hash": r.get("url_hash") or "",
            "clean_content_hash": ch,
            "quality_tier": tier,
            "split": split,
            "collector_name": collector,
            "source_name": r.get("source_name") or r.get("source_domain") or "Unknown",
            "source_domain": r.get("source_domain") or "unknown",
            "source_type": r.get("source_type") or "mainstream_news",
            "source_country": r.get("source_country"),
            "perspective_note": r.get("perspective_note"),
            "canonical_url": r.get("canonical_url") or r.get("resolved_url") or r.get("original_url"),
            "title": title_clean,
            "clean_text": cleaned,
            "llm_text": "",
            "word_count": int(wc),
            "char_count": int(len(cleaned)),
            "token_count": 0,
            "detected_lang": detected_lang,
            "original_lang": orig_lang,
            "primary_topic": r.get("primary_topic") or "GEOPOLITICS",
            "topics": r.get("topics") or ["GEOPOLITICS"],
            "regions": r.get("regions") or ["GLOBAL"],
            "countries": r.get("countries") or [],
            "bilateral_pairs": r.get("bilateral_pairs") or [],
            "ministries": r.get("ministries") or [],
            "authors": r.get("authors") or [],
            "published_at": r.get("published_at"),
            "fetch_run_id": r.get("fetch_run_id"),
        }
        rec["llm_text"] = format_llm_document(rec)

        if detected_lang == "en":
            kept_en.append(rec)
        else:
            kept_non_en.append(rec)

    print("[5/6] Computing exact AFTER GPT-2 token counts (tiktoken)...")
    for rec in tqdm(kept_en, desc="After token count (EN)", unit="doc", dynamic_ncols=True):
        rec["token_count"] = int(len(enc.encode(rec["clean_text"], disallowed_special=())))
    for rec in tqdm(kept_non_en, desc="After token count (non-EN)", unit="doc", dynamic_ncols=True):
        rec["token_count"] = int(len(enc.encode(rec["clean_text"], disallowed_special=())))

    tier1 = [r for r in kept_en if r["quality_tier"] == "tier1_gold"]
    tier2 = [r for r in kept_en if r["quality_tier"] == "tier2_silver"]
    train_rows = [r for r in kept_en if r["split"] == "train"]
    val_rows = [r for r in kept_en if r["split"] == "val"]

    print("[6/6] Writing ZSTD Parquet shards and DuckDB database...")
    write_parquet(tier1, OUT_PARQUET_DIR / "tier1_gold.parquet")
    write_parquet(tier2, OUT_PARQUET_DIR / "tier2_silver.parquet")
    write_parquet(train_rows, OUT_PARQUET_DIR / "train.parquet")
    write_parquet(val_rows, OUT_PARQUET_DIR / "val.parquet")
    write_parquet(kept_non_en, OUT_PARQUET_DIR / "non_english.parquet")

    # Build DuckDB database
    if DUCKDB_PATH.exists():
        DUCKDB_PATH.unlink()
    con = duckdb.connect(str(DUCKDB_PATH))
    con.execute(
        f"""
        CREATE TABLE documents AS
        SELECT * FROM read_parquet([
            '{(OUT_PARQUET_DIR / "tier1_gold.parquet").as_posix()}',
            '{(OUT_PARQUET_DIR / "tier2_silver.parquet").as_posix()}'
        ]);
        CREATE TABLE non_english_documents AS
        SELECT * FROM read_parquet('{(OUT_PARQUET_DIR / "non_english.parquet").as_posix()}');

        CREATE VIEW v_tier1_gold AS SELECT * FROM documents WHERE quality_tier = 'tier1_gold';
        CREATE VIEW v_tier2_silver AS SELECT * FROM documents WHERE quality_tier = 'tier2_silver';
        CREATE VIEW v_train AS SELECT * FROM documents WHERE split = 'train';
        CREATE VIEW v_val AS SELECT * FROM documents WHERE split = 'val';

        CREATE VIEW v_summary_by_tier AS
        SELECT
            quality_tier,
            split,
            COUNT(*) AS docs,
            SUM(word_count) AS words,
            SUM(token_count) AS tokens,
            ROUND(AVG(token_count), 1) AS avg_tokens
        FROM documents
        GROUP BY quality_tier, split
        ORDER BY quality_tier, split;

        CREATE VIEW v_summary_by_collector AS
        SELECT
            collector_name,
            quality_tier,
            COUNT(*) AS docs,
            SUM(word_count) AS words,
            SUM(token_count) AS tokens
        FROM documents
        GROUP BY collector_name, quality_tier
        ORDER BY tokens DESC;

        CREATE VIEW v_summary_by_topic AS
        SELECT
            primary_topic,
            COUNT(*) AS docs,
            SUM(token_count) AS tokens
        FROM documents
        GROUP BY primary_topic
        ORDER BY tokens DESC;
        """
    )

    def _agg(items: List[Dict[str, Any]]) -> Dict[str, Any]:
        return {
            "docs": len(items),
            "words": sum(r["word_count"] for r in items),
            "chars": sum(r["char_count"] for r in items),
            "tokens_gpt2": sum(r["token_count"] for r in items),
            "avg_tokens": round(sum(r["token_count"] for r in items) / max(len(items), 1), 1),
        }

    by_collector_after: Dict[str, Dict[str, int]] = {}
    for r in kept_en:
        entry = by_collector_after.setdefault(r["collector_name"], {"docs": 0, "words": 0, "tokens_gpt2": 0})
        entry["docs"] += 1
        entry["words"] += r["word_count"]
        entry["tokens_gpt2"] += r["token_count"]

    non_en_lang_counts = Counter(r["detected_lang"] for r in kept_non_en)

    # Also store audit summary inside DuckDB
    audit_rows = [
        ("raw_corpus_all", raw_count, raw_words, raw_tokens),
        ("kept_en_total", len(kept_en), sum(r["word_count"] for r in kept_en), sum(r["token_count"] for r in kept_en)),
        ("tier1_gold", len(tier1), sum(r["word_count"] for r in tier1), sum(r["token_count"] for r in tier1)),
        ("tier2_silver", len(tier2), sum(r["word_count"] for r in tier2), sum(r["token_count"] for r in tier2)),
        ("train_split", len(train_rows), sum(r["word_count"] for r in train_rows), sum(r["token_count"] for r in train_rows)),
        ("val_split", len(val_rows), sum(r["word_count"] for r in val_rows), sum(r["token_count"] for r in val_rows)),
        ("non_english_archived", len(kept_non_en), sum(r["word_count"] for r in kept_non_en), sum(r["token_count"] for r in kept_non_en)),
    ]
    con.execute("CREATE TABLE cleaning_audit (stage VARCHAR, docs BIGINT, words BIGINT, tokens_gpt2 BIGINT)")
    con.executemany("INSERT INTO cleaning_audit VALUES (?, ?, ?, ?)", audit_rows)
    con.close()

    report = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "elapsed_seconds": round(time.time() - t0, 1),
        "tokenizer": "tiktoken:gpt2",
        "runs_merge_check": merge_check,
        "before": {
            "total_rows": raw_count,
            "non_empty_rows": raw_nonempty,
            "words": raw_words,
            "chars": raw_chars,
            "tokens_gpt2": raw_tokens,
        },
        "drops": dict(drops.most_common()),
        "after": {
            "english_total": _agg(kept_en),
            "tier1_gold": _agg(tier1),
            "tier2_silver": _agg(tier2),
            "train": _agg(train_rows),
            "val": _agg(val_rows),
            "non_english_archived": _agg(kept_non_en),
            "non_english_by_script": dict(non_en_lang_counts.most_common()),
            "by_collector_english": dict(sorted(by_collector_after.items(), key=lambda x: -x[1]["tokens_gpt2"])),
        },
        "outputs": {
            "duckdb": str(DUCKDB_PATH),
            "tier1_gold_parquet": str(OUT_PARQUET_DIR / "tier1_gold.parquet"),
            "tier2_silver_parquet": str(OUT_PARQUET_DIR / "tier2_silver.parquet"),
            "train_parquet": str(OUT_PARQUET_DIR / "train.parquet"),
            "val_parquet": str(OUT_PARQUET_DIR / "val.parquet"),
            "non_english_parquet": str(OUT_PARQUET_DIR / "non_english.parquet"),
        },
    }
    REPORT_PATH.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    print("\n================ CLEANING COMPLETE ================")
    print(f"Elapsed: {report['elapsed_seconds']}s")
    print(f"BEFORE (raw corpus_all): {raw_count:,} docs | {raw_words:,} words | {raw_tokens:,} GPT-2 tokens")
    print(f"AFTER  (clean English):  {len(kept_en):,} docs | {report['after']['english_total']['words']:,} words | {report['after']['english_total']['tokens_gpt2']:,} GPT-2 tokens")
    print(f"  - Tier 1 (Gold):       {len(tier1):,} docs | {report['after']['tier1_gold']['tokens_gpt2']:,} tokens")
    print(f"  - Tier 2 (Silver):     {len(tier2):,} docs | {report['after']['tier2_silver']['tokens_gpt2']:,} tokens")
    print(f"  - Train (95%):         {len(train_rows):,} docs | {report['after']['train']['tokens_gpt2']:,} tokens")
    print(f"  - Val   (5%):          {len(val_rows):,} docs | {report['after']['val']['tokens_gpt2']:,} tokens")
    print(f"Archived non-English:    {len(kept_non_en):,} docs | {report['after']['non_english_archived']['tokens_gpt2']:,} tokens")
    print("Drops:", dict(drops.most_common()))
    print(f"DuckDB: {DUCKDB_PATH}")
    print(f"Report: {REPORT_PATH}")


if __name__ == "__main__":
    main()
