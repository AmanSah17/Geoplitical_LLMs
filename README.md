# LLMs_from_scratch — Geopolitical & Defence Bilingual Small LLM (EN + HI)

End-to-end pipeline for collecting, cleaning, tokenizing, benchmarking, and training a **bilingual (English + Hindi + Indic dialects) Small LLM** on a **4 GB VRAM NVIDIA GeForce GTX 1650 (FP16 / Turing CC 7.5)** for:
- Strategic **reasoning & thinking**
- **Multi-perspective** geopolitical framing (official ministries, think tanks, journals, and blogs across India, Neighbours, EU/NATO, USA)
- **Event forecasting** & temporal sequences
- **Bilateral relationship** analysis

---

## Pipeline Log & Progress

| Stage | Script(s) | Status | Key Outcome |
| :--- | :--- | :---: | :--- |
| **1. Data Collection & Provenance** | `Chapter_1_data_collection/*` | ✅ Done | 11 run Parquet files + staged JSONL merged into `corpus_all.parquet` (**79,042 rows**, **176.9M raw GPT-2 tokens**, synced to SQLite provenance DB) |
| **2. Audit, Cleaning & Consolidation** | `Chapter_1_data_collection/build_clean_corpus.py` | ✅ Done | Built tiered `training_corpus.duckdb` + ZSTD Parquet shards (**47,984 clean EN docs = 61.29M GPT-2 tokens**; **1,718 archived non-EN docs = 5.92M GPT-2 tokens**) |
| **3. Tokenizer Research & Benchmarks** | `Chapter_2/benchmark_tokenizers_and_embeddings.py`<br>`Chapter_2/train_unigram_byte_fallback.py` | ✅ Done | Benchmarked 5 tokenizers across EN, Hindi & other Indic. Selected **`geopol_multiling_unigram_bf_32k.json`** (`byte_fallback=True`, **0.0000% `<unk>`**) |
| **4. Low-RAM PyTorch DataLoader** | `Chapter_2/unigram_dataloader.py` | ✅ Done | Streaming DuckDB + zero-copy `uint16` memmap `.bin` DataLoader (`2 bytes/token`) with `<\|en\|>`, `<\|hi\|>`, `<\|endoftext\|>` control tokens |
| **5. Modern 4 GB-VRAM Architecture & MLflow Matrix** | `Chapter_4/gpt_unigram_modern.py`<br>`Chapter_4/mlflow_benchmark_matrix.py` | ✅ Done | Upgraded GPT to **Weight Tying + RoPE + GQA + RMSNorm + SwiGLU + fused SDPA** (`50.61M` params, `96.5 MB` FP16). Benchmarked `scaled_mha`, `efficient_mha`, `gqa` × `{unigram_bf_32k, bpe_32k}` in MLflow |
| **6. Full Pretraining & Bilingual SFT** | *Next* | ⏳ Pending | Build `train.bin`/`val.bin` and pretrain `UnigramModernGPT` on full ~61M+ EN+HI corpus |

---

## Quick Start (using `D:\CUDA_ENV\CUDA_ENV`)

```powershell
# 1. Activate virtual environment
D:\CUDA_ENV\CUDA_ENV\Scripts\Activate.ps1
cd D:\CUDA_ENV\LLMs_from_scratch

# 2. Clean & consolidate corpus_all.parquet -> training_corpus.duckdb + ZSTD shards
D:\CUDA_ENV\CUDA_ENV\Scripts\python.exe Chapter_1_data_collection\build_clean_corpus.py

# 3. Train/benchmark tokenizers (all prior artifacts preserved)
D:\CUDA_ENV\CUDA_ENV\Scripts\python.exe Chapter_2\benchmark_tokenizers_and_embeddings.py
D:\CUDA_ENV\CUDA_ENV\Scripts\python.exe Chapter_2\train_unigram_byte_fallback.py

# 4. Build low-RAM uint16 memmap token bins (once, ~120 MB on disk)
D:\CUDA_ENV\CUDA_ENV\Scripts\python.exe Chapter_2\unigram_dataloader.py --build-bins

# 5. Smoke-test modern Unigram GPT on GTX 1650 (FP16)
D:\CUDA_ENV\CUDA_ENV\Scripts\python.exe Chapter_4\gpt_unigram_modern.py

# 6. Run MLflow tokenizer x attention matrix & open MLflow UI
D:\CUDA_ENV\CUDA_ENV\Scripts\python.exe Chapter_4\mlflow_benchmark_matrix.py
D:\CUDA_ENV\CUDA_ENV\Scripts\mlflow.exe ui --backend-store-uri sqlite:///D:/CUDA_ENV/LLMs_from_scratch/mlflow.db
```

---

## 1. Corpus Audit & Cleaning Results (`build_clean_corpus.py`)

Verified all **11 Parquet files** inside `data/parquet/runs/` (`79,081` raw rows) are **100% merged** into `data/parquet/corpus_all.parquet` (`0` missing URL hashes; `+6` extra rows from staged JSONL).

| Stage / Split | Docs | Words | Exact GPT-2 Tokens | Avg Tokens/Doc |
| :--- | ---: | ---: | ---: | ---: |
| **BEFORE** (`corpus_all.parquet`) | 79,042 | 78,119,817 | **176,898,972** | 2,238.0 |
| **AFTER** (Clean English Total) | **47,984** | **39,732,998** | **61,287,315** | 1,277.2 |
| — `tier1_gold` (`sitemap`, `opensansad`, `rss`, news) | 36,173 | 28,006,891 | **41,768,874** | 1,154.7 |
| — `tier2_silver` (filtered `bharat_gov`, `cc_news`) | 11,811 | 11,726,107 | **19,518,441** | 1,652.6 |
| — `train` split (95% deterministic hash) | 45,619 | 37,813,179 | **58,300,932** | 1,278.0 |
| — `val` split (5% deterministic hash) | 2,365 | 1,919,819 | **2,986,383** | 1,262.7 |
| **Archived non-English** (`hi`: 1,578, `indic`: 71, `kn`: 15, other: 54) | 1,718 | 1,670,745 | **5,917,361** | **3,444.3** |

**Drops applied:** `cc_news_off_topic` (15,861), `bharat_gov_off_topic` (9,561), `too_short_lt_80w` (1,266), `tabular_or_digit_dump` (913), `failed_or_empty` (652), `too_long_gt_15k_w` (525), `bharat_gov_portal_junk` (386), `template_js_junk` (170), `duplicate_clean_body` (6).

> See [cleaning_report.json](data/training/cleaning_report.json) for full collector-level breakdowns.

---

## 2. Tokenization Techniques Explored & Benchmarks

Evaluated on held-out English (`en_gold`), Hindi Devanagari (`hi_devanagari`), and other-Indic (`other_indic`) slices from `training_corpus.duckdb`:

| Tokenizer | Vocab | EN Fert. ↓ | HI Fert. ↓ | HI/EN Parity (≈1.0) | Other Indic Fert. ↓ | HI B/tok ↑ | HI STRR ↑ | HI Rényi (α=2.5) ↑ | `<unk>` Rate | Tied Emb. VRAM (d=512, FP16) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `gpt2_50k` (baseline) | 50,257 | 1.36 | 2.12 | 1.56 | 7.61 | 3.24 | 48.7% | 0.3559 | 0.00% | 49.1 MB |
| `cl100k_100k` | 100,277 | 1.30 | 1.87 | 1.44 | 5.30 | 3.68 | 50.7% | 0.4046 | 0.00% | 97.9 MB |
| `custom_bpe_32k` | 32,768 | 1.37 | 1.61 | 1.18 | 3.23 | 4.27 | 57.1% | 0.4244 | 0.00% | 32.0 MB |
| `custom_unigram_32k` | 32,768 | **1.29** | 1.22 | 0.94 | 2.23 | 5.62 | 80.6% | 0.4469 | 0.028% (EN) | 32.0 MB |
| **`unigram_bf_32k` ✅** | **32,768** | 1.32 | **1.215** | **0.919** | **1.998** | **5.66** | **82.2%** | **0.4467** | **0.0000%** | **32.0 MB** |

**Why `unigram_bf_32k` was selected:**
- **43% shorter Hindi sequences** than `gpt2_50k` (`1.215` vs `2.12`) and **3.8× shorter** other-Indic sequences (`1.998` vs `7.61`).
- **82.2% Hindi whole-word retention (`STRR`)** vs `57.1%` for custom BPE.
- **`0.0000%` `<unk>`** guaranteed via 256 byte-fallback tokens (`<0x00>`–`<0xFF>`) + exact round-trip decoding on English, Hindi, Hinglish, rare symbols, emojis, and unseen Brahmi script.
- Includes bilingual & chat special tokens: `<unk>`, `<|endoftext|>`, `<|pad|>`, `<|system|>`, `<|user|>`, `<|assistant|>`, `<|en|>`, `<|hi|>`.
- Fits in **32.0 MB FP16** (tied embeddings at `d=512`), 3× smaller than `cl100k_100k`.

> Reports: [tokenizer_embedding_benchmark.json](data/training/tokenizer_embedding_benchmark.json) · [tokenizer_unigram_bf_report.json](data/training/tokenizer_unigram_bf_report.json)

---

## 3. Attention Hyperparameters & MLflow Matrix Summary

Controlled FP16 runs on `NVIDIA GeForce GTX 1650 (4096 MiB)` (`emb_dim=512`, `n_layers=8`, `n_heads=8`, `n_kv_heads=2` for GQA, `context_length=256`, `batch_size=4`, `grad_accum=2`, `max_steps=80`, `lr=3e-4`):

| Run | Params | Val Loss ↓ | **Val BPB ↓** *(fair metric)* | Tok/s ↑ | Peak VRAM ↓ | KV Cache/Tok ↓ |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `unigram_bf_32k__scaled_mha` | 42.48M | 7.7588 | **2.0884** | 427.3 | 1,503.2 MB | 16.0 KB |
| `unigram_bf_32k__efficient_mha` | 42.48M | 7.7752 | 2.0928 | 408.2 | 1,384.9 MB | 16.0 KB |
| **`unigram_bf_32k__gqa` ✅** | **39.33M** | 7.8324 | 2.1082 | **438.7** | **1,328.3 MB** | **4.0 KB (4× smaller)** |
| `bpe_32k__scaled_mha` | 42.48M | 6.7506 | 2.2264 | 392.1 | 1,496.5 MB | 16.0 KB |
| `bpe_32k__efficient_mha` | 42.48M | 6.7642 | 2.2309 | 408.2 | 1,381.4 MB | 16.0 KB |
| `bpe_32k__gqa` | 39.33M | 6.8448 | 2.2575 | 438.9 | 1,328.8 MB | 4.0 KB |

**Selected configuration:** **`unigram_bf_32k` + `GQA` (with RoPE + RMSNorm + SwiGLU + Weight Tying + fused SDPA)** — full details and geometry metrics in [Chapter_4/README.md](Chapter_4/README.md) and [mlflow_matrix_summary.json](data/training/mlflow_matrix_summary.json).

---

## 4. Original Data Collection & Provenance Strategy (`Chapter_1_data_collection`)

Every article is stored with normalized relational tables so you can always trace back to who wrote, edited, published, or issued it:
- `sources` — domain, publisher name, `source_type` (`official_ministry`, `defence_journal`, `think_tank`, `blogpost`, `mainstream_news`), `country`, and `perspective_note`.
- `authors` + `article_authors` — extracted from RSS/Atom, Guardian contributors, JSON-LD, and HTML meta tags.
- `editors` + `article_editors` — extracted from JSON-LD `editor` / `<meta name="editor">` where published.
- `ministries` + `article_ministries` — linked to seeded official bodies (`IN_MOD`, `IN_MEA`, `IN_MHA`, `IN_DRDO`, `IN_ISRO`, `IN_PIB`, `US_DOD`, `US_STATE`, `US_DARPA`, `EU_EEAS`, `NATO`, `UK_MOD`, `FR_MOD`, `CN_MND`, `PK_MOD`, `RU_MOD`, `IL_MOD`, `JP_MOD`, `AU_MOD`).
- `articles` — `original_url`, `resolved_url`, `canonical_url`, `url_hash`, `content_hash`, `full_text`, `provenance_json`, `raw_payload_json`.

| Collector | API Key? | Coverage |
| :--- | :--- | :--- |
| **Google News RSS** | No (Free) | 14 query packs across India (`en-IN`), USA (`en-US`), UK/EU (`en-GB`) |
| **GDELT 2.0 Doc API** | No (Free) | 4 multi-region & multi-topic packs |
| **Direct RSS/Atom Feeds** | No (Free) | 17 feeds: US DoD, NATO, PIB India, Defense News, Breaking Defense, Defense One, SpaceNews, The Aviationist, TWZ, War on the Rocks, The Diplomat, ORF, RUSI, gCaptain, Splash247, ET Defence, Livefist |
| **Historical Sitemaps** | No (Free) | Multi-year XML sitemap archives (`sitemap_crawler.py`) |
| **Hugging Face Bulk** | No (Free) | `opensansad/lok-sabha-qa`, `ankitjh4/bharat-government-documents`, `lucadiliello/cc_news` (`hf_bulk_ingest.py`) |
| **The Guardian / NewsData** | Optional | Full body text, contributor tags, real-time Indian defence news |

---

## Note on Tracked vs Ignored Files

Large binary artifacts (`*.parquet`, `*.duckdb`, `*.bin`, `*.db`, `mlflow.db`, `mlruns/`, `data/training/parquet/`, `data/training/tokens_unigram_bf/`) are excluded via `.gitignore`. All source scripts, compact tokenizer JSONs (~2.2 MB each), and JSON benchmark reports are tracked in Git for reproducibility and backtracking.
