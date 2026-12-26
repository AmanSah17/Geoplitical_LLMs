"""
Memory-friendly trainer for a 32k Multilingual Unigram tokenizer with
byte_fallback=True (English + Hindi + Indic dialects, 0.00% <unk>).

Preserves ALL existing artifacts (`geopol_multiling_bpe_32k.json`,
`geopol_multiling_unigram_32k.json`, `tokenizer_embedding_benchmark.json`, etc.)
for future evaluation and backtracking.

Saves NEW files:
  - data/training/tokenizers/geopol_multiling_unigram_bf_32k.json
  - data/training/tokenizer_unigram_bf_report.json

Usage:
    D:\\CUDA_ENV\\CUDA_ENV\\Scripts\\python.exe Chapter_2\\train_unigram_byte_fallback.py
"""
from __future__ import annotations

import json
import math
import time
from collections import Counter
from pathlib import Path
from typing import Dict, List, Tuple

import duckdb
from tokenizers import (
    Tokenizer,
    decoders,
    models,
    normalizers,
    pre_tokenizers,
    trainers,
)

ROOT = Path(__file__).resolve().parent.parent
DUCKDB_PATH = ROOT / "data" / "training" / "training_corpus.duckdb"
OUT_TOK_DIR = ROOT / "data" / "training" / "tokenizers"
OUT_TOK_PATH = OUT_TOK_DIR / "geopol_multiling_unigram_bf_32k.json"
OUT_REPORT_PATH = ROOT / "data" / "training" / "tokenizer_unigram_bf_report.json"

VOCAB_SIZE = 32_768
SPECIAL_TOKENS = [
    "<unk>",
    "<|endoftext|>",
    "<|pad|>",
    "<|system|>",
    "<|user|>",
    "<|assistant|>",
    "<|en|>",
    "<|hi|>",
]
BYTE_TOKENS = [f"<0x{b:02X}>" for b in range(256)]


def stream_balanced_texts(
    con: duckdb.DuckDBPyConnection,
    en_limit: int = 4000,
    hi_limit: int = 1500,
    indic_limit: int = 200,
    max_chars: int = 4000,
) -> Tuple[List[str], Dict[str, List[str]]]:
    """Low-RAM balanced sampling of EN + Hindi + other Indic from DuckDB."""
    train_texts: List[str] = []

    def _collect(query: str) -> None:
        cur = con.execute(query)
        while True:
            batch = cur.fetchmany(250)
            if not batch:
                break
            for (txt,) in batch:
                if txt:
                    train_texts.append(txt[:max_chars])

    _collect(
        f"""
        SELECT clean_text FROM documents
        WHERE split = 'train'
        ORDER BY hash(doc_id)
        LIMIT {en_limit}
        """
    )
    _collect(
        f"""
        SELECT clean_text FROM non_english_documents
        WHERE detected_lang = 'hi'
        ORDER BY hash(doc_id)
        LIMIT {hi_limit}
        """
    )
    _collect(
        f"""
        SELECT clean_text FROM non_english_documents
        WHERE detected_lang IN ('kn', 'indic')
        ORDER BY hash(doc_id)
        LIMIT {indic_limit}
        """
    )

    eval_sets = {
        "en_gold": [
            r[0][:max_chars]
            for r in con.execute(
                "SELECT clean_text FROM documents WHERE split = 'val' AND quality_tier = 'tier1_gold' LIMIT 200"
            ).fetchall()
        ],
        "hi_devanagari": [
            r[0][:max_chars]
            for r in con.execute(
                "SELECT clean_text FROM non_english_documents WHERE detected_lang = 'hi' LIMIT 200"
            ).fetchall()
        ],
        "other_indic": [
            r[0][:max_chars]
            for r in con.execute(
                "SELECT clean_text FROM non_english_documents WHERE detected_lang IN ('kn', 'indic') LIMIT 60"
            ).fetchall()
        ],
    }
    return train_texts, eval_sets


def build_unigram_with_byte_fallback(texts: List[str], vocab_size: int = VOCAB_SIZE) -> Tuple[Tokenizer, str]:
    """
    Train Unigram tokenizer with guaranteed byte-level fallback:
    - Adds all 256 byte tokens (<0x00>..<0xFF>) alongside special tokens.
    - Uses HF tokenizers' ByteFallback decoder + Fuse + Strip + Metaspace pipeline.
    - Returns (tokenizer, mode_description).
    """
    if OUT_TOK_PATH.exists():
        raise FileExistsError(
            f"{OUT_TOK_PATH} already exists; refusing to overwrite existing artifact."
        )

    tok = Tokenizer(models.Unigram())
    tok.normalizer = normalizers.Sequence([normalizers.NFC()])
    tok.pre_tokenizer = pre_tokenizers.Sequence([
        pre_tokenizers.Metaspace(replacement="▁", prepend_scheme="always"),
    ])

    # Check if Rust Unigram supports native byte_fallback flag via model JSON / trainer
    has_bf_decoder = hasattr(decoders, "ByteFallback")
    if has_bf_decoder:
        tok.decoder = decoders.Sequence([
            decoders.Replace("▁", " "),
            decoders.ByteFallback(),
            decoders.Fuse(),
            decoders.Strip(content=" ", left=1, right=0),
        ])
    else:
        tok.decoder = decoders.Metaspace()

    trainer = trainers.UnigramTrainer(
        vocab_size=vocab_size,
        special_tokens=SPECIAL_TOKENS,
        unk_token="<unk>",
        shrinking_factor=0.75,
        max_piece_length=16,
    )
    tok.train_from_iterator(texts, trainer=trainer)

    # Inject byte_fallback flag & 256 byte tokens into the serialized Unigram model
    # so any unseen UTF-8 character/dialect/emoji falls back to <0xXX> instead of <unk>.
    raw = json.loads(tok.to_str())
    model_cfg = raw.get("model", {})
    vocab_list = model_cfg.get("vocab", [])
    existing = {piece for piece, _ in vocab_list}

    missing_bytes = [bt for bt in BYTE_TOKENS if bt not in existing]
    if missing_bytes:
        # Make room at the very tail of the non-special vocab so total size stays exact
        keep_n = max(len(SPECIAL_TOKENS), vocab_size - len(missing_bytes))
        trimmed = [pair for pair in vocab_list if pair[0] in SPECIAL_TOKENS]
        non_special = [pair for pair in vocab_list if pair[0] not in SPECIAL_TOKENS]
        needed_non_special = keep_n - len(trimmed)
        trimmed.extend(non_special[:max(0, needed_non_special)])
        for bt in missing_bytes:
            trimmed.append([bt, -20.0])
        model_cfg["vocab"] = trimmed

    model_cfg["byte_fallback"] = True
    raw["model"] = model_cfg
    tok = Tokenizer.from_str(json.dumps(raw, ensure_ascii=False))
    mode = "hf_unigram_byte_fallback_true"
    return tok, mode


def renyi_efficiency(counts: Counter, vocab_size: int, alpha: float = 2.5) -> float:
    total = sum(counts.values())
    if total == 0 or vocab_size <= 1:
        return 0.0
    p_alpha_sum = sum((c / total) ** alpha for c in counts.values())
    h_alpha = (1.0 / (1.0 - alpha)) * math.log(max(p_alpha_sum, 1e-18))
    return round(h_alpha / math.log(vocab_size), 4)


def evaluate(tok: Tokenizer, eval_sets: Dict[str, List[str]]) -> Dict:
    unk_id = tok.token_to_id("<unk>")
    vocab_size = tok.get_vocab_size()
    out = {"vocab_size": vocab_size, "unk_id": unk_id, "languages": {}}

    for lang, docs in eval_sets.items():
        if not docs:
            continue
        total_words = 0
        total_bytes = 0
        total_tokens = 0
        unk_tokens = 0
        single_tok_words = 0
        sample_words = 0
        counts: Counter = Counter()

        for doc in docs:
            words = doc.split()
            total_words += len(words)
            total_bytes += len(doc.encode("utf-8"))
            ids = tok.encode(doc).ids
            total_tokens += len(ids)
            counts.update(ids)
            if unk_id is not None:
                unk_tokens += sum(1 for i in ids if i == unk_id)
            for w in words[:60]:
                sample_words += 1
                if len(tok.encode(w).ids) == 1:
                    single_tok_words += 1

        out["languages"][lang] = {
            "docs": len(docs),
            "words": total_words,
            "tokens": total_tokens,
            "fertility": round(total_tokens / max(total_words, 1), 3),
            "bytes_per_token": round(total_bytes / max(total_tokens, 1), 3),
            "strr": round(single_tok_words / max(sample_words, 1), 4),
            "renyi_eff_2_5": renyi_efficiency(counts, vocab_size, 2.5),
            "unk_tokens": unk_tokens,
            "unk_rate": round(unk_tokens / max(total_tokens, 1), 6),
        }

    en_f = out["languages"].get("en_gold", {}).get("fertility")
    if en_f and en_f > 0:
        for lang, m in out["languages"].items():
            m["parity_vs_en"] = round(m["fertility"] / en_f, 3)
    return out


def test_bilingual_roundtrip(tok: Tokenizer) -> List[Dict]:
    """Verify exact encode->decode & 0 <unk> on EN, HI, Hinglish, rare chars & emoji."""
    probes = [
        ("english", "<|en|> India and the European Union signed a defence technology sharing pact."),
        ("hindi", "<|hi|> भारत और यूरोपीय संघ ने रक्षा प्रौद्योगिकी साझाकरण समझौते पर हस्ताक्षर किए।"),
        ("hinglish", "<|user|> DRDO ne Agni-V missile ka naya test kiya, kya implications hain? <|assistant|>"),
        ("rare_symbols_emoji", "Yield: €12.5B → ₹1.12L Cr • 🚀🛰️ 𑀅 (Brahmi unseen script)"),
    ]
    unk_id = tok.token_to_id("<unk>")
    results = []
    for label, text in probes:
        enc = tok.encode(text)
        dec = tok.decode(enc.ids, skip_special_tokens=False)
        unk_cnt = sum(1 for i in enc.ids if i == unk_id) if unk_id is not None else 0
        results.append({
            "probe": label,
            "input": text,
            "num_tokens": len(enc.ids),
            "unk_count": unk_cnt,
            "decoded": dec,
            "exact_match": (dec.strip() == text.strip()),
        })
    return results


def main() -> None:
    t0 = time.time()
    OUT_TOK_DIR.mkdir(parents=True, exist_ok=True)
    print(f"[1/4] Streaming balanced low-RAM samples from {DUCKDB_PATH.name}...")
    con = duckdb.connect(str(DUCKDB_PATH), read_only=True)
    train_texts, eval_sets = stream_balanced_texts(con)
    con.close()
    print(f"      Loaded {len(train_texts):,} texts (~{sum(len(t) for t in train_texts) / 1e6:.1f} MB RAM)")

    print("[2/4] Training 32k Unigram tokenizer with byte_fallback=True...")
    tok, mode = build_unigram_with_byte_fallback(train_texts, vocab_size=VOCAB_SIZE)
    tok.save(str(OUT_TOK_PATH))
    print(f"      Saved NEW tokenizer -> {OUT_TOK_PATH} (mode={mode}, vocab={tok.get_vocab_size():,})")

    print("[3/4] Evaluating across EN, Hindi, and other Indic...")
    metrics = evaluate(tok, eval_sets)

    print("[4/4] Running bilingual/Hinglish/unseen-script round-trip probes...")
    probes = test_bilingual_roundtrip(tok)

    report = {
        "elapsed_seconds": round(time.time() - t0, 1),
        "mode": mode,
        "tokenizer_path": str(OUT_TOK_PATH),
        "special_tokens": SPECIAL_TOKENS,
        "metrics": metrics,
        "roundtrip_probes": probes,
    }
    OUT_REPORT_PATH.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    print("\n================ UNIGRAM (byte_fallback=True) RESULTS ================")
    for lang, m in metrics["languages"].items():
        print(
            f"  {lang:15s} | fert={m['fertility']:.3f} | parity={m.get('parity_vs_en', 0):.3f} | "
            f"B/tok={m['bytes_per_token']:.2f} | STRR={m['strr']:.3f} | Renyi={m['renyi_eff_2_5']:.4f} | "
            f"unk={m['unk_tokens']} ({m['unk_rate']*100:.4f}%)"
        )
    print("\nRound-trip probes:")
    for p in probes:
        print(f"  [{p['probe']}] tokens={p['num_tokens']} unk={p['unk_count']} exact={p['exact_match']}")
    print(f"\nSaved report -> {OUT_REPORT_PATH}")


if __name__ == "__main__":
    main()
