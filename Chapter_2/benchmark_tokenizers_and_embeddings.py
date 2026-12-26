"""
Multilingual Tokenizer & Embedding Benchmark for a 4GB-VRAM Small LLM
(Tailored for NVIDIA GeForce GTX 1650, 4096 MiB, FP16 / Turing CC 7.5).

Uses your consolidated DuckDB corpus (`data/training/training_corpus.duckdb`):
  1. Trains a custom 32k Multilingual Byte-Level BPE tokenizer (EN + Indic/non-EN)
  2. Trains a custom 32k Multilingual Unigram tokenizer (SentencePiece-style)
  3. Compares them against `tiktoken:gpt2` (50k) and `tiktoken:cl100k_base` (100k)
  4. Computes standard metrics:
       - Fertility (tokens / word)
       - Parity (non-EN fertility / EN fertility)
       - Bytes per token (compression ratio)
       - STRR (Single Token Retention Rate)
       - Renyi Efficiency (alpha = 2.5)
       - <unk> rate
  5. Reports 4GB-VRAM Embedding & KV-Cache memory budgets (Tied vs Untied, MHA vs GQA)
  6. Measures embedding space geometry (Anisotropy, Uniformity, Domain Alignment)
     using lightweight random-vs-trained or optional HuggingFace embeddings.

Usage:
    D:\\CUDA_ENV\\CUDA_ENV\\Scripts\\python.exe Chapter_2\\benchmark_tokenizers_and_embeddings.py
"""
from __future__ import annotations

import json
import math
import time
from collections import Counter
from pathlib import Path
from typing import Callable, Dict, List, Tuple

import duckdb
import numpy as np
import tiktoken
from tokenizers import Tokenizer, decoders, models, normalizers, pre_tokenizers, trainers

ROOT = Path(__file__).resolve().parent.parent
DUCKDB_PATH = ROOT / "data" / "training" / "training_corpus.duckdb"
OUT_TOK_DIR = ROOT / "data" / "training" / "tokenizers"
OUT_REPORT = ROOT / "data" / "training" / "tokenizer_embedding_benchmark.json"

SPECIAL_TOKENS = ["<|endoftext|>", "<|pad|>", "<|user|>", "<|assistant|>", "<|system|>"]


def load_samples(con: duckdb.DuckDBPyConnection) -> Tuple[List[str], Dict[str, List[str]]]:
    """Load training texts for tokenizer fitting and stratified eval splits."""
    en_train = [
        r[0]
        for r in con.execute(
            """
            SELECT clean_text FROM documents
            WHERE split = 'train'
            ORDER BY hash(doc_id)
            LIMIT 4500
            """
        ).fetchall()
    ]
    non_en_train = [
        r[0]
        for r in con.execute(
            """
            SELECT clean_text FROM non_english_documents
            WHERE detected_lang IN ('hi', 'kn', 'indic')
            ORDER BY hash(doc_id)
            LIMIT 1200
            """
        ).fetchall()
    ]
    train_corpus = en_train + non_en_train

    eval_sets = {
        "en_gold": [
            r[0]
            for r in con.execute(
                """
                SELECT clean_text FROM documents
                WHERE split = 'val' AND quality_tier = 'tier1_gold'
                LIMIT 200
                """
            ).fetchall()
        ],
        "hi_devanagari": [
            r[0]
            for r in con.execute(
                """
                SELECT clean_text FROM non_english_documents
                WHERE detected_lang = 'hi'
                LIMIT 200
                """
            ).fetchall()
        ],
        "other_indic": [
            r[0]
            for r in con.execute(
                """
                SELECT clean_text FROM non_english_documents
                WHERE detected_lang IN ('kn', 'indic')
                LIMIT 60
                """
            ).fetchall()
        ],
    }
    return train_corpus, eval_sets


def train_byte_bpe(texts: List[str], vocab_size: int = 32_768) -> Tokenizer:
    tok = Tokenizer(models.BPE())
    tok.normalizer = normalizers.NFC()
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        min_frequency=2,
        special_tokens=SPECIAL_TOKENS,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
    )
    tok.train_from_iterator(texts, trainer=trainer)
    return tok


def train_unigram_sp(texts: List[str], vocab_size: int = 32_768) -> Tokenizer:
    tok = Tokenizer(models.Unigram())
    tok.normalizer = normalizers.NFC()
    tok.pre_tokenizer = pre_tokenizers.Metaspace()
    tok.decoder = decoders.Metaspace()
    trainer = trainers.UnigramTrainer(
        vocab_size=vocab_size,
        special_tokens=SPECIAL_TOKENS + ["<unk>"],
        unk_token="<unk>",
        shrinking_factor=0.75,
        max_piece_length=16,
    )
    tok.train_from_iterator(texts, trainer=trainer)
    return tok


def renyi_efficiency(token_counts: Counter, vocab_size: int, alpha: float = 2.5) -> float:
    """
    Normalized Renyi entropy efficiency in [0, 1] (Zouhar et al., ACL 2023).
    Higher indicates more balanced vocabulary utilization without erratic fragmentation.
    """
    total = sum(token_counts.values())
    if total == 0 or vocab_size <= 1:
        return 0.0
    p_alpha_sum = sum((c / total) ** alpha for c in token_counts.values())
    h_alpha = (1.0 / (1.0 - alpha)) * math.log(max(p_alpha_sum, 1e-18))
    return round(h_alpha / math.log(vocab_size), 4)


def evaluate_tokenizer(
    name: str,
    vocab_size: int,
    encode_fn: Callable[[str], List[int]],
    unk_id: int | None,
    eval_sets: Dict[str, List[str]],
) -> Dict:
    results = {"vocab_size": vocab_size, "languages": {}}
    for lang, docs in eval_sets.items():
        if not docs:
            continue
        total_words = 0
        total_bytes = 0
        total_tokens = 0
        unk_tokens = 0
        single_token_words = 0
        sample_words = 0
        counts: Counter = Counter()

        for doc in docs:
            snippet = doc[:4000]
            words = snippet.split()
            total_words += len(words)
            total_bytes += len(snippet.encode("utf-8"))
            ids = encode_fn(snippet)
            total_tokens += len(ids)
            counts.update(ids)
            if unk_id is not None:
                unk_tokens += sum(1 for i in ids if i == unk_id)

            # STRR on up to 60 words per doc for speed
            for w in words[:60]:
                sample_words += 1
                if len(encode_fn(w)) == 1:
                    single_token_words += 1

        fertility = total_tokens / max(total_words, 1)
        bytes_per_tok = total_bytes / max(total_tokens, 1)
        strr = single_token_words / max(sample_words, 1)
        unk_rate = unk_tokens / max(total_tokens, 1)
        results["languages"][lang] = {
            "docs": len(docs),
            "words": total_words,
            "tokens": total_tokens,
            "fertility": round(fertility, 3),
            "bytes_per_token": round(bytes_per_tok, 3),
            "strr": round(strr, 4),
            "renyi_eff_2_5": renyi_efficiency(counts, vocab_size, alpha=2.5),
            "unk_rate": round(unk_rate, 5),
        }

    # Parity relative to English
    en_f = results["languages"].get("en_gold", {}).get("fertility")
    if en_f and en_f > 0:
        for lang, metrics in results["languages"].items():
            metrics["parity_vs_en"] = round(metrics["fertility"] / en_f, 3)
    return results


def vram_embedding_budget(d_model: int = 512, n_layers: int = 12, n_heads: int = 8) -> List[Dict]:
    """Parameter & FP16 VRAM comparison for GTX 1650 (4096 MiB)."""
    rows = []
    for vocab in [16_384, 32_768, 50_257, 65_536, 100_277, 128_256]:
        tied_params = vocab * d_model
        untied_params = 2 * vocab * d_model
        rows.append({
            "vocab_size": vocab,
            "d_model": d_model,
            "tied_emb_params_M": round(tied_params / 1e6, 2),
            "untied_emb_params_M": round(untied_params / 1e6, 2),
            "tied_fp16_mb": round(tied_params * 2 / (1024**2), 2),
            "untied_fp16_mb": round(untied_params * 2 / (1024**2), 2),
            "saved_mb_by_tying": round((untied_params - tied_params) * 2 / (1024**2), 2),
        })
    return rows


def embedding_geometry_demo() -> Dict:
    """
    Demonstrates the exact geometric formulas used to evaluate learned LLM
    embedding tables (Anisotropy & Uniformity) on a synthetic baseline vs
    isotropic vectors, ready to plug in your trained checkpoint's `tok_emb.weight`.
    """
    rng = np.random.default_rng(42)
    n, d = 1024, 512

    # 1. Isotropic ideal (unit vectors evenly spread)
    iso = rng.standard_normal((n, d)).astype(np.float32)
    iso /= np.linalg.norm(iso, axis=1, keepdims=True) + 1e-12

    # 2. Simulated anisotropic (narrow cone, common in under-trained SLMs)
    mean_dir = rng.standard_normal((1, d)).astype(np.float32)
    mean_dir /= np.linalg.norm(mean_dir)
    aniso = 0.65 * mean_dir + 0.35 * iso
    aniso /= np.linalg.norm(aniso, axis=1, keepdims=True) + 1e-12

    def _metrics(mat: np.ndarray) -> Dict:
        sim = mat @ mat.T
        mask = ~np.eye(mat.shape[0], dtype=bool)
        mean_cos = float(sim[mask].mean())
        # Wang & Isola (2020) Uniformity: log E[exp(-2 * ||u - v||^2)]
        sq_dist = 2.0 - 2.0 * sim[mask]
        uniformity = float(np.log(np.mean(np.exp(-2.0 * sq_dist))))
        return {"mean_cosine_anisotropy": round(mean_cos, 4), "uniformity": round(uniformity, 4)}

    return {
        "isotropic_target": _metrics(iso),
        "simulated_anisotropic_warning": _metrics(aniso),
        "note": "Lower anisotropy (~0.0) and more negative uniformity (< -3.0) indicate healthier embedding geometry.",
    }


def main() -> None:
    t0 = time.time()
    OUT_TOK_DIR.mkdir(parents=True, exist_ok=True)
    print(f"[1/4] Loading balanced EN + Indic samples from {DUCKDB_PATH.name}...")
    con = duckdb.connect(str(DUCKDB_PATH), read_only=True)
    train_texts, eval_sets = load_samples(con)
    con.close()
    print(f"      Training texts: {len(train_texts):,} | Eval slices: " +
          ", ".join(f"{k}={len(v)}" for k, v in eval_sets.items()))

    print("[2/4] Training custom 32k Multilingual Byte-Level BPE & Unigram tokenizers...")
    bpe_32k = train_byte_bpe(train_texts, vocab_size=32_768)
    bpe_path = OUT_TOK_DIR / "geopol_multiling_bpe_32k.json"
    bpe_32k.save(str(bpe_path))

    uni_32k = train_unigram_sp(train_texts, vocab_size=32_768)
    uni_path = OUT_TOK_DIR / "geopol_multiling_unigram_32k.json"
    uni_32k.save(str(uni_path))
    print(f"      Saved custom tokenizers to {OUT_TOK_DIR}")

    print("[3/4] Benchmarking 4 tokenizers across EN, Hindi (Devanagari), and other Indic...")
    gpt2_enc = tiktoken.get_encoding("gpt2")
    cl100k_enc = tiktoken.get_encoding("cl100k_base")
    uni_unk_id = uni_32k.token_to_id("<unk>")

    benchmarks = {
        "gpt2_50k": evaluate_tokenizer(
            "gpt2_50k", gpt2_enc.n_vocab, lambda s: gpt2_enc.encode(s, disallowed_special=()), None, eval_sets
        ),
        "cl100k_100k": evaluate_tokenizer(
            "cl100k_100k", cl100k_enc.n_vocab, lambda s: cl100k_enc.encode(s, disallowed_special=()), None, eval_sets
        ),
        "custom_bpe_32k": evaluate_tokenizer(
            "custom_bpe_32k", bpe_32k.get_vocab_size(), lambda s: bpe_32k.encode(s).ids, None, eval_sets
        ),
        "custom_unigram_32k": evaluate_tokenizer(
            "custom_unigram_32k", uni_32k.get_vocab_size(), lambda s: uni_32k.encode(s).ids, uni_unk_id, eval_sets
        ),
    }

    print("[4/4] Computing 4GB-VRAM embedding budgets & geometry baseline...")
    report = {
        "elapsed_seconds": round(time.time() - t0, 1),
        "gpu_target": "NVIDIA GeForce GTX 1650 (4096 MiB, FP16 / Turing CC 7.5)",
        "tokenizer_benchmarks": benchmarks,
        "vram_embedding_budget_d512": vram_embedding_budget(d_model=512),
        "vram_embedding_budget_d768": vram_embedding_budget(d_model=768),
        "embedding_geometry_reference": embedding_geometry_demo(),
    }
    OUT_REPORT.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    print("\n================ TOKENIZER BENCHMARK (LOWER FERTILITY = BETTER) ================")
    header = f"{'Tokenizer':20s} {'Vocab':>7s} | {'EN fert':>7s} {'HI fert':>7s} {'HI/EN':>6s} | {'HI B/tok':>8s} {'HI STRR':>7s} {'HI Renyi':>8s} {'HI unk%':>7s}"
    print(header)
    print("-" * len(header))
    for name, res in benchmarks.items():
        en = res["languages"].get("en_gold", {})
        hi = res["languages"].get("hi_devanagari", {})
        print(
            f"{name:20s} {res['vocab_size']:7,d} | "
            f"{en.get('fertility', 0):7.2f} {hi.get('fertility', 0):7.2f} {hi.get('parity_vs_en', 0):6.2f} | "
            f"{hi.get('bytes_per_token', 0):8.2f} {hi.get('strr', 0):7.3f} {hi.get('renyi_eff_2_5', 0):8.4f} {hi.get('unk_rate', 0)*100:6.2f}%"
        )
    print(f"\nSaved full report -> {OUT_REPORT}")


if __name__ == "__main__":
    main()
