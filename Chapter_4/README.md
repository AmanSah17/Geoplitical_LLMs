# Chapter 4 — Modern Multilingual Small LLM & Attention Benchmarks (4 GB VRAM)

This folder contains both the original textbook GPT-2 baseline (`gpt.py`) and the upgraded **bilingual (English + Hindi) modern Small-LLM architecture** tuned for **FP16 training on an NVIDIA GeForce GTX 1650 (4096 MiB VRAM, Turing Compute Capability 7.5)**, along with an **MLflow-tracked benchmark matrix** comparing tokenizers and attention mechanisms.

---

## Files

| File | Purpose |
| :--- | :--- |
| `gpt.py` | Original Chapter 4 GPT-2 baseline (`tiktoken:gpt2`, learned `pos_emb`, LayerNorm, GELU, standard MHA, untied head). **Kept untouched** for comparison/backtracking. |
| `gpt_unigram_modern.py` | Production Small-LLM (`UnigramModernGPT`) built for `geopol_multiling_unigram_bf_32k.json`: **Weight Tying + RoPE + GQA + RMSNorm + SwiGLU + fused SDPA + optional gradient checkpointing** (FP16-safe). |
| `mlflow_benchmark_matrix.py` | Controlled **2 tokenizers × 3 attention types** experiment runner logged to local MLflow (`sqlite:///mlflow.db`). Logs BPB, Val Loss, Perplexity, Throughput, Peak VRAM, KV-cache footprint, Embedding Geometry, and EN/HI sample generations. |
| `ch04.ipynb` / `flops-analysis.ipynb` | Exploratory notebooks. |

---

## Hardware Profile

- **GPU:** `NVIDIA GeForce GTX 1650` — **4,096 MiB VRAM** (Turing CC `7.5`)
- **Precision:** **FP16 + `GradScaler`** (Turing accelerates FP16 natively; BF16 is **not** natively supported)
- **Virtual Env:** `D:\CUDA_ENV\CUDA_ENV` (`torch 2.12.0+cu126`, `transformers 5.17.0`, `tokenizers 0.23.2`, `mlflow 3.10.1`, `duckdb 1.5.6`)

---

## Production Architecture (`gpt_unigram_modern.py`)

Configured via `UNIGRAM_SMALL_4GB_CONFIG`:

| Hyperparameter | Value | Engineering Rationale (4 GB VRAM) |
| :--- | :--- | :--- |
| `vocab_size` | `32,768` | Matches `geopol_multiling_unigram_bf_32k.json` (EN + HI + Indic + byte fallback) |
| `context_length` | `512` | Safe on 4 GB VRAM; RoPE extrapolates beyond training length |
| `emb_dim` (`d_model`) | `512` | Compact width leaving room for deeper layers |
| `n_layers` | `12` | Depth-first capacity for multi-step reasoning |
| `n_heads` / `n_kv_heads` | `8` / `2` | **GQA 4:1** → **4× smaller KV cache** (`head_dim = 64`) |
| `ff_multiple_of` | `64` | SwiGLU hidden dim (`~8/3 * emb_dim`) aligned for CUDA kernels |
| `norm` | `RMSNorm` | Faster & lighter than LayerNorm; computed in FP32 internally for FP16 stability |
| `pos_emb` | `RoPE` (`theta=10000`) | **0 learned parameters** (replaces GPT-2's absolute `pos_emb`) |
| `tie_weights` | `True` | Shares `tok_emb.weight` and `out_head.weight` → saves **16.78M params (32 MB FP16)** |
| `drop_rate` | `0.1` | Regularization for ~61M–67M token corpus |
| `use_checkpointing` | `False` (toggle `True`) | Enable when scaling to `batch_size >= 8` or `seq_len >= 1024` |

**Verified GTX 1650 Smoke Test (`gpt_unigram_modern.py`):**
- Unique parameters: **50,606,592 (50.61M)**
- Tied embedding table: **16.78M params (32.0 MB FP16)**
- Total FP16 model weights: **96.5 MB**
- Bilingual forward check: `<|en|>` loss `10.3850`, `<|hi|>` loss `10.4197` (matches ideal random-init $\ln(32768) = 10.397$)

---

## Attention Mechanisms Benchmarked (`mlflow_benchmark_matrix.py`)

Each attention mechanism was evaluated as an explicit hyperparameter (`attn_type`) inside the same controlled 8-layer backbone (`emb_dim=512`, `n_heads=8`, `n_kv_heads=2` for GQA, `context_length=256`, `batch_size=4`, `grad_accum=2`, `max_steps=80`, `lr=3e-4`, `weight_decay=0.1`, `precision=fp16`, `tie_weights=True`):

| `attn_type` | Implementation | KV Cache / Token (FP16) |
| :--- | :--- | ---: |
| `scaled_mha` | Manual `Q @ K^T / sqrt(d_k)` + explicit causal mask + FP32 softmax + dropout (Chapter 3 style) | `16.0 KB` |
| `efficient_mha` | PyTorch fused `F.scaled_dot_product_attention(..., is_causal=True)` with `n_kv_heads == n_heads` | `16.0 KB` |
| `gqa` | Grouped-Query Attention (`8 Q : 2 KV`, 4× head repeat) + fused `F.scaled_dot_product_attention` | **`4.0 KB`** |

### Fixed Bilingual Benchmark Split
- Source: `data/training/training_corpus.duckdb` (`450` EN + `150` HI train docs; `80` EN + `30` HI val docs)
- `unigram_bf_32k`: `244,930` train tokens, `45,623` val tokens (`5.360` bytes/token)
- `bpe_32k`: `307,106` train tokens, `55,902` val tokens (`4.374` bytes/token) — **25% more tokens for the exact same text!**

---

## MLflow Benchmark Matrix Results

All runs logged to MLflow experiments `slm_tokenizer_benchmarks` and `slm_attention_tokenizer_matrix` (`data/training/mlflow_matrix_summary.json`):

| Run | Unique Params | Val Loss ↓ | **Val BPB ↓** *(fair cross-tok)* | Val PPL ↓ | Tok/s ↑ | Peak VRAM ↓ | KV Cache/Tok ↓ | Anisotropy ↓ | Uniformity ↓ |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `unigram_bf_32k__scaled_mha` | 42.48M | 7.7588 | **2.0884** | 2,342.0 | 427.3 | 1,503.2 MB | 16.0 KB | 0.1573 | -3.2764 |
| `unigram_bf_32k__efficient_mha` | 42.48M | 7.7752 | 2.0928 | 2,380.7 | 408.2 | 1,384.9 MB | 16.0 KB | 0.1567 | -3.2798 |
| **`unigram_bf_32k__gqa`** | **39.33M** | 7.8324 | 2.1082 | 2,520.9 | **438.7** | **1,328.3 MB** | **4.0 KB** | **0.1553** | **-3.2884** |
| `bpe_32k__scaled_mha` | 42.48M | 6.7506 | 2.2264 | 854.6 | 392.1 | 1,496.5 MB | 16.0 KB | 0.1701 | -3.2166 |
| `bpe_32k__efficient_mha` | 42.48M | 6.7642 | 2.2309 | 866.2 | 408.2 | 1,381.4 MB | 16.0 KB | 0.1731 | -3.2013 |
| `bpe_32k__gqa` | 39.33M | 6.8448 | 2.2575 | 938.9 | 438.9 | 1,328.8 MB | 4.0 KB | — | — |

### Key Findings
1. **Why BPB matters:** `bpe_32k` appears to have lower raw `Val Loss` (`6.75` vs `7.76`) *only* because it splits words into smaller, easier-to-guess fragments. On tokenizer-independent **Bits-Per-Byte (`Val BPB`)**, **`unigram_bf_32k` beats `bpe_32k` by ~6–7% across every single attention type** while using **20% fewer tokens**.
2. **Why `gqa` is selected for production:** At 80 warmup steps, `gqa` is within `0.9%` BPB of `scaled_mha` while delivering:
   - **3.15M fewer parameters** (`39.33M` vs `42.48M`)
   - **175 MB lower Peak VRAM** (`1,328.3 MB` vs `1,503.2 MB`)
   - **4× smaller KV cache** (`4.0 KB/tok` vs `16.0 KB/tok`)
   - **Fastest throughput** (`438.7 tok/s` even under concurrent GPU load)
   - **Healthiest embedding geometry** (lowest anisotropy `0.1553`, most negative uniformity `-3.2884`)

---

## How to Run & Inspect in MLflow

```powershell
# Smoke-test the production 12-layer UnigramModernGPT on GPU
D:\CUDA_ENV\CUDA_ENV\Scripts\python.exe Chapter_4\gpt_unigram_modern.py

# Re-run the full MLflow tokenizer x attention matrix
D:\CUDA_ENV\CUDA_ENV\Scripts\python.exe Chapter_4\mlflow_benchmark_matrix.py

# Launch MLflow UI to inspect curves, params, metrics & artifacts
D:\CUDA_ENV\CUDA_ENV\Scripts\mlflow.exe ui --backend-store-uri sqlite:///D:/CUDA_ENV/LLMs_from_scratch/mlflow.db
```
