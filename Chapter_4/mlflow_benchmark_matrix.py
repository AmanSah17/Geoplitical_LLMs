"""
MLflow-tracked Benchmark Matrix:
  - Logs ALL tokenizer benchmarks from existing JSON reports (nothing recomputed/overwritten!)
  - Compares Tokenizers (`unigram_bf_32k` vs `bpe_32k`) x Attention Mechanisms
    (`scaled_mha`, `efficient_mha`, `gqa`) as hyperparameters on a controlled
    4GB-VRAM GTX 1650 FP16 training benchmark.
  - Logs fair cross-tokenizer Bits-Per-Byte (BPB), Val Loss, Perplexity, Throughput
    (tokens/sec), Peak VRAM (MB), KV-cache footprint, Embedding Geometry
    (anisotropy & uniformity), and bilingual EN/HI sample generations to MLflow.

Usage:
    D:\\CUDA_ENV\\CUDA_ENV\\Scripts\\python.exe Chapter_4\\mlflow_benchmark_matrix.py

View UI anytime:
    D:\\CUDA_ENV\\CUDA_ENV\\Scripts\\mlflow.exe ui --backend-store-uri sqlite:///mlflow.db
"""
from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import duckdb
import mlflow
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parent.parent
DUCKDB_PATH = ROOT / "data" / "training" / "training_corpus.duckdb"
TOK_DIR = ROOT / "data" / "training" / "tokenizers"
REPORT_BENCH_PATH = ROOT / "data" / "training" / "tokenizer_embedding_benchmark.json"
REPORT_BF_PATH = ROOT / "data" / "training" / "tokenizer_unigram_bf_report.json"
MATRIX_OUT_PATH = ROOT / "data" / "training" / "mlflow_matrix_summary.json"
MLFLOW_DB_URI = f"sqlite:///{(ROOT / 'mlflow.db').as_posix()}"

TOKENIZER_PATHS = {
    "unigram_bf_32k": TOK_DIR / "geopol_multiling_unigram_bf_32k.json",
    "bpe_32k": TOK_DIR / "geopol_multiling_bpe_32k.json",
}

ATTENTION_TYPES = ["scaled_mha", "efficient_mha", "gqa"]


# ---------------------------------------------------------------------------
# 1. Configurable Modern Small-LLM supporting scaled_mha / efficient_mha / gqa
# ---------------------------------------------------------------------------
class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_f = x.float()
        norm = x_f * torch.rsqrt(x_f.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (norm * self.weight.float()).type_as(x)


def precompute_rope(seq_len: int, head_dim: int, theta: float = 10000.0) -> Tuple[torch.Tensor, torch.Tensor]:
    freqs = 1.0 / (theta ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))
    pos = torch.arange(seq_len, dtype=torch.float32)
    angles = torch.outer(pos, freqs)
    return torch.cos(angles), torch.sin(angles)


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    t = x.shape[2]
    cos_t = cos[:t].to(dtype=x.dtype, device=x.device).unsqueeze(0).unsqueeze(0)
    sin_t = sin[:t].to(dtype=x.dtype, device=x.device).unsqueeze(0).unsqueeze(0)
    x1, x2 = x[..., ::2], x[..., 1::2]
    rot = torch.stack((-x2, x1), dim=-1).flatten(-2)
    return (x * torch.repeat_interleave(cos_t, 2, dim=-1)) + (rot * torch.repeat_interleave(sin_t, 2, dim=-1))


class ConfigurableAttention(nn.Module):
    """
    Unified attention module switched by `cfg['attn_type']`:
      - 'scaled_mha':    Manual Q@K^T / sqrt(d_k) + causal mask + softmax (Chapter 3 / gpt.py)
      - 'efficient_mha': Fused PyTorch SDPA multi-head attention (n_kv_heads == n_heads)
      - 'gqa':           Grouped-Query Attention (n_kv_heads < n_heads) + fused SDPA
    """
    def __init__(self, cfg: dict):
        super().__init__()
        self.attn_type = cfg["attn_type"]
        self.emb_dim = cfg["emb_dim"]
        self.n_heads = cfg["n_heads"]
        self.head_dim = self.emb_dim // self.n_heads
        self.drop_rate = cfg["drop_rate"]

        if self.attn_type == "gqa":
            self.n_kv_heads = cfg["n_kv_heads"]
        else:
            self.n_kv_heads = self.n_heads
        self.n_rep = self.n_heads // self.n_kv_heads

        self.w_q = nn.Linear(self.emb_dim, self.n_heads * self.head_dim, bias=False)
        self.w_k = nn.Linear(self.emb_dim, self.n_kv_heads * self.head_dim, bias=False)
        self.w_v = nn.Linear(self.emb_dim, self.n_kv_heads * self.head_dim, bias=False)
        self.w_o = nn.Linear(self.emb_dim, self.emb_dim, bias=False)
        self.attn_drop = nn.Dropout(self.drop_rate)

        if self.attn_type == "scaled_mha":
            mask = torch.triu(torch.ones(cfg["context_length"], cfg["context_length"], dtype=torch.bool), diagonal=1)
            self.register_buffer("causal_mask", mask, persistent=False)

    def forward(self, x: torch.Tensor, rope_cos: torch.Tensor, rope_sin: torch.Tensor) -> torch.Tensor:
        b, t, _ = x.shape
        q = self.w_q(x).view(b, t, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.w_k(x).view(b, t, self.n_kv_heads, self.head_dim).transpose(1, 2)
        v = self.w_v(x).view(b, t, self.n_kv_heads, self.head_dim).transpose(1, 2)

        q = apply_rope(q, rope_cos, rope_sin)
        k = apply_rope(k, rope_cos, rope_sin)

        if self.n_rep > 1:
            k = k.repeat_interleave(self.n_rep, dim=1)
            v = v.repeat_interleave(self.n_rep, dim=1)

        if self.attn_type == "scaled_mha":
            scores = (q @ k.transpose(2, 3)) / math.sqrt(self.head_dim)
            scores = scores.masked_fill(self.causal_mask[:t, :t], -torch.finfo(scores.dtype).max)
            weights = F.softmax(scores.float(), dim=-1).type_as(q)
            weights = self.attn_drop(weights)
            out = weights @ v
        else:
            out = F.scaled_dot_product_attention(
                q, k, v,
                dropout_p=self.drop_rate if self.training else 0.0,
                is_causal=True,
            )

        out = out.transpose(1, 2).contiguous().view(b, t, self.emb_dim)
        return self.w_o(out)


class SwiGLU(nn.Module):
    def __init__(self, cfg: dict):
        super().__init__()
        dim = cfg["emb_dim"]
        mult = cfg.get("ff_multiple_of", 64)
        hidden = int(math.ceil((8 * dim / 3) / mult) * mult)
        self.w_gate = nn.Linear(dim, hidden, bias=False)
        self.w_up = nn.Linear(dim, hidden, bias=False)
        self.w_down = nn.Linear(hidden, dim, bias=False)
        self.drop = nn.Dropout(cfg["drop_rate"])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.drop(self.w_down(F.silu(self.w_gate(x)) * self.w_up(x)))


class Block(nn.Module):
    def __init__(self, cfg: dict):
        super().__init__()
        self.n1 = RMSNorm(cfg["emb_dim"])
        self.attn = ConfigurableAttention(cfg)
        self.n2 = RMSNorm(cfg["emb_dim"])
        self.ff = SwiGLU(cfg)
        self.drop = nn.Dropout(cfg["drop_rate"])

    def forward(self, x: torch.Tensor, rope_cos: torch.Tensor, rope_sin: torch.Tensor) -> torch.Tensor:
        x = x + self.drop(self.attn(self.n1(x), rope_cos, rope_sin))
        x = x + self.drop(self.ff(self.n2(x)))
        return x


class BenchmarkGPT(nn.Module):
    def __init__(self, cfg: dict):
        super().__init__()
        self.cfg = cfg
        self.tok_emb = nn.Embedding(cfg["vocab_size"], cfg["emb_dim"])
        self.drop_emb = nn.Dropout(cfg["drop_rate"])
        head_dim = cfg["emb_dim"] // cfg["n_heads"]
        cos, sin = precompute_rope(cfg["context_length"], head_dim)
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)
        self.blocks = nn.ModuleList([Block(cfg) for _ in range(cfg["n_layers"])])
        self.final_norm = RMSNorm(cfg["emb_dim"])
        self.out_head = nn.Linear(cfg["emb_dim"], cfg["vocab_size"], bias=False)
        if cfg.get("tie_weights", True):
            self.out_head.weight = self.tok_emb.weight
        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(m: nn.Module) -> None:
        if isinstance(m, (nn.Linear, nn.Embedding)):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)

    def count_unique_params(self) -> int:
        seen = set()
        total = 0
        for p in self.parameters():
            if p.data_ptr() not in seen:
                seen.add(p.data_ptr())
                total += p.numel()
        return total

    def kv_cache_bytes_per_token_fp16(self) -> int:
        n_kv = self.cfg["n_kv_heads"] if self.cfg["attn_type"] == "gqa" else self.cfg["n_heads"]
        head_dim = self.cfg["emb_dim"] // self.cfg["n_heads"]
        # 2 tensors (K + V) * n_layers * n_kv * head_dim * 2 bytes (FP16)
        return 2 * self.cfg["n_layers"] * n_kv * head_dim * 2

    def forward(self, idx: torch.Tensor, targets: Optional[torch.Tensor] = None):
        x = self.drop_emb(self.tok_emb(idx))
        for b in self.blocks:
            x = b(x, self.rope_cos, self.rope_sin)
        x = self.final_norm(x)
        logits = self.out_head(x)
        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1))
        return logits, loss


# ---------------------------------------------------------------------------
# 2. Log existing tokenizer benchmark reports into MLflow (no recomputation!)
# ---------------------------------------------------------------------------
def log_existing_tokenizer_benchmarks() -> None:
    mlflow.set_experiment("slm_tokenizer_benchmarks")

    if REPORT_BENCH_PATH.exists():
        data = json.loads(REPORT_BENCH_PATH.read_text(encoding="utf-8"))
        for tok_name, res in data.get("tokenizer_benchmarks", {}).items():
            with mlflow.start_run(run_name=f"tok_{tok_name}"):
                mlflow.log_params({
                    "tokenizer_name": tok_name,
                    "vocab_size": res["vocab_size"],
                    "source_report": REPORT_BENCH_PATH.name,
                })
                for lang, m in res.get("languages", {}).items():
                    for k, v in m.items():
                        if isinstance(v, (int, float)):
                            mlflow.log_metric(f"{lang}_{k}", float(v))
                mlflow.log_artifact(str(REPORT_BENCH_PATH))

    if REPORT_BF_PATH.exists():
        bf = json.loads(REPORT_BF_PATH.read_text(encoding="utf-8"))
        res = bf["metrics"]
        with mlflow.start_run(run_name="tok_unigram_bf_32k"):
            mlflow.log_params({
                "tokenizer_name": "unigram_bf_32k",
                "mode": bf.get("mode", "byte_fallback"),
                "vocab_size": res["vocab_size"],
                "special_tokens_count": len(bf.get("special_tokens", [])),
                "source_report": REPORT_BF_PATH.name,
            })
            for lang, m in res.get("languages", {}).items():
                for k, v in m.items():
                    if isinstance(v, (int, float)):
                        mlflow.log_metric(f"{lang}_{k}", float(v))
            mlflow.log_artifact(str(REPORT_BF_PATH))
    print("[MLFLOW] Logged all 5 tokenizer benchmark runs to experiment 'slm_tokenizer_benchmarks'.")


# ---------------------------------------------------------------------------
# 3. Low-RAM Bilingual Slice Loader & Geometry Helper
# ---------------------------------------------------------------------------
def load_text_splits(en_train: int = 450, hi_train: int = 150, en_val: int = 80, hi_val: int = 30, max_chars: int = 2500):
    con = duckdb.connect(str(DUCKDB_PATH), read_only=True)
    tr_en = [r[0][:max_chars] for r in con.execute(f"SELECT clean_text FROM documents WHERE split='train' ORDER BY hash(doc_id) LIMIT {en_train}").fetchall()]
    tr_hi = [r[0][:max_chars] for r in con.execute(f"SELECT clean_text FROM non_english_documents WHERE detected_lang='hi' ORDER BY hash(doc_id) LIMIT {hi_train}").fetchall()]
    va_en = [r[0][:max_chars] for r in con.execute(f"SELECT clean_text FROM documents WHERE split='val' ORDER BY hash(doc_id) LIMIT {en_val}").fetchall()]
    va_hi = [r[0][:max_chars] for r in con.execute(f"SELECT clean_text FROM non_english_documents WHERE detected_lang='hi' LIMIT {hi_val}").fetchall()]
    con.close()
    return tr_en + tr_hi, va_en + va_hi


def encode_flat(tok: Tokenizer, texts: List[str]) -> Tuple[np.ndarray, int]:
    eot_id = tok.token_to_id("<|endoftext|>")
    ids: List[int] = []
    total_bytes = 0
    for enc, txt in zip(tok.encode_batch(texts), texts):
        ids.extend(enc.ids)
        if eot_id is not None:
            ids.append(eot_id)
        total_bytes += len(txt.encode("utf-8"))
    return np.array(ids, dtype=np.int64), total_bytes


def embedding_geometry(weight: torch.Tensor, sample_n: int = 512) -> Tuple[float, float]:
    with torch.no_grad():
        w = weight.detach().float()
        idx = torch.linspace(0, w.size(0) - 1, steps=min(sample_n, w.size(0))).long().to(w.device)
        s = F.normalize(w[idx], dim=-1)
        sim = s @ s.T
        mask = ~torch.eye(s.size(0), dtype=torch.bool, device=w.device)
        anisotropy = float(sim[mask].mean().item())
        sq_dist = 2.0 - 2.0 * sim[mask]
        uniformity = float(torch.log(torch.mean(torch.exp(-2.0 * sq_dist))).item())
        return round(anisotropy, 4), round(uniformity, 4)


def sample_batch(arr: np.ndarray, batch_size: int, seq_len: int, device: torch.device, rng: np.random.Generator):
    starts = rng.integers(0, len(arr) - seq_len - 1, size=batch_size)
    x = np.stack([arr[s : s + seq_len] for s in starts])
    y = np.stack([arr[s + 1 : s + seq_len + 1] for s in starts])
    return torch.from_numpy(x).to(device), torch.from_numpy(y).to(device)


@torch.no_grad()
def eval_model(model: BenchmarkGPT, val_ids: np.ndarray, val_bytes_per_tok: float, seq_len: int, batch_size: int, device: torch.device, n_batches: int = 12):
    model.eval()
    rng = np.random.default_rng(999)
    losses = []
    for _ in range(n_batches):
        x, y = sample_batch(val_ids, batch_size, seq_len, device, rng)
        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(device.type == "cuda")):
            _, loss = model(x, targets=y)
        losses.append(float(loss.item()))
    mean_loss = float(np.mean(losses))
    ppl = math.exp(min(mean_loss, 20.0))
    bpb = (mean_loss / math.log(2.0)) / max(val_bytes_per_tok, 1e-6)
    model.train()
    return mean_loss, ppl, bpb


@torch.no_grad()
def quick_generate(model: BenchmarkGPT, tok: Tokenizer, prompt: str, seq_len: int, device: torch.device, max_new: int = 16) -> str:
    model.eval()
    ids = torch.tensor([tok.encode(prompt).ids], dtype=torch.long, device=device)
    for _ in range(max_new):
        cond = ids[:, -seq_len:]
        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(device.type == "cuda")):
            logits, _ = model(cond)
        nxt = torch.argmax(logits[:, -1, :], dim=-1, keepdim=True)
        ids = torch.cat([ids, nxt], dim=1)
    model.train()
    return tok.decode(ids[0].tolist(), skip_special_tokens=False)


# ---------------------------------------------------------------------------
# 4. Run Controlled Matrix: Tokenizers x Attention Mechanisms
# ---------------------------------------------------------------------------
def main() -> None:
    mlflow.set_tracking_uri(MLFLOW_DB_URI)
    print(f"[MLFLOW] Tracking URI: {MLFLOW_DB_URI}")

    log_existing_tokenizer_benchmarks()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[DEVICE] {device} | Loading fixed EN+HI benchmark split from DuckDB...")
    train_texts, val_texts = load_text_splits()

    # Pre-encode splits once per tokenizer (low RAM)
    encoded_data = {}
    for t_name, t_path in TOKENIZER_PATHS.items():
        tok = Tokenizer.from_file(str(t_path))
        tr_ids, tr_bytes = encode_flat(tok, train_texts)
        va_ids, va_bytes = encode_flat(tok, val_texts)
        encoded_data[t_name] = {
            "tokenizer": tok,
            "vocab_size": tok.get_vocab_size(),
            "train_ids": tr_ids,
            "val_ids": va_ids,
            "train_bpt": tr_bytes / max(len(tr_ids), 1),
            "val_bpt": va_bytes / max(len(va_ids), 1),
        }
        print(f"  [{t_name}] train_tokens={len(tr_ids):,} val_tokens={len(va_ids):,} val_bytes_per_tok={va_bytes/len(va_ids):.3f}")

    # Controlled training hyperparameters (fits comfortably on 4 GB GTX 1650)
    base_hp = {
        "emb_dim": 512,
        "n_layers": 8,
        "n_heads": 8,
        "n_kv_heads": 2,
        "context_length": 256,
        "drop_rate": 0.1,
        "tie_weights": True,
        "ff_multiple_of": 64,
        "batch_size": 4,
        "grad_accum": 2,
        "max_steps": 80,
        "eval_interval": 20,
        "lr": 3e-4,
        "weight_decay": 0.1,
        "precision": "fp16",
    }

    mlflow.set_experiment("slm_attention_tokenizer_matrix")
    matrix_results: List[Dict] = []

    for t_name in TOKENIZER_PATHS.keys():
        pack = encoded_data[t_name]
        for attn_type in ATTENTION_TYPES:
            run_name = f"{t_name}__{attn_type}"
            print(f"\n>>> Running MLflow experiment: {run_name}")
            torch.manual_seed(42)
            if device.type == "cuda":
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats()

            cfg = dict(base_hp)
            cfg["vocab_size"] = pack["vocab_size"]
            cfg["attn_type"] = attn_type

            model = BenchmarkGPT(cfg).to(device)
            opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
            scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))
            rng = np.random.default_rng(42)

            unique_params = model.count_unique_params()
            kv_kb = model.kv_cache_bytes_per_token_fp16() / 1024.0

            with mlflow.start_run(run_name=run_name):
                mlflow.log_params({
                    **cfg,
                    "tokenizer": t_name,
                    "unique_params": unique_params,
                    "train_tokens_slice": len(pack["train_ids"]),
                    "val_tokens_slice": len(pack["val_ids"]),
                    "val_bytes_per_tok": round(pack["val_bpt"], 4),
                    "kv_cache_per_tok_kb_fp16": round(kv_kb, 3),
                })

                t_start = time.time()
                tokens_seen = 0
                model.train()
                for step in range(1, cfg["max_steps"] + 1):
                    opt.zero_grad(set_to_none=True)
                    step_loss = 0.0
                    for _ in range(cfg["grad_accum"]):
                        x, y = sample_batch(pack["train_ids"], cfg["batch_size"], cfg["context_length"], device, rng)
                        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(device.type == "cuda")):
                            _, loss = model(x, targets=y)
                            loss_scaled = loss / cfg["grad_accum"]
                        scaler.scale(loss_scaled).backward()
                        step_loss += float(loss.item()) / cfg["grad_accum"]
                        tokens_seen += x.numel()
                    scaler.unscale_(opt)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    scaler.step(opt)
                    scaler.update()

                    mlflow.log_metric("train_loss", step_loss, step=step)

                    if step % cfg["eval_interval"] == 0 or step == cfg["max_steps"]:
                        v_loss, v_ppl, v_bpb = eval_model(
                            model, pack["val_ids"], pack["val_bpt"], cfg["context_length"], cfg["batch_size"], device
                        )
                        mlflow.log_metrics({"val_loss": v_loss, "val_ppl": v_ppl, "val_bpb": v_bpb}, step=step)
                        print(f"    step {step:3d}/{cfg['max_steps']} | train={step_loss:.4f} | val={v_loss:.4f} | ppl={v_ppl:.1f} | bpb={v_bpb:.4f}")

                elapsed = time.time() - t_start
                tps = tokens_seen / max(elapsed, 1e-6)
                peak_vram = (torch.cuda.max_memory_allocated() / 1024**2) if device.type == "cuda" else 0.0
                aniso, unif = embedding_geometry(model.tok_emb.weight)

                gen_en = quick_generate(model, pack["tokenizer"], "India and the European Union", cfg["context_length"], device)
                gen_hi = quick_generate(model, pack["tokenizer"], "भारत और रक्षा समझौता", cfg["context_length"], device)

                summary = {
                    "run_name": run_name,
                    "tokenizer": t_name,
                    "attn_type": attn_type,
                    "unique_params": unique_params,
                    "kv_cache_kb_per_tok": round(kv_kb, 3),
                    "final_val_loss": round(v_loss, 4),
                    "final_val_ppl": round(v_ppl, 2),
                    "final_val_bpb": round(v_bpb, 4),
                    "tokens_per_sec": round(tps, 1),
                    "elapsed_sec": round(elapsed, 2),
                    "peak_vram_mb": round(peak_vram, 1),
                    "emb_anisotropy": aniso,
                    "emb_uniformity": unif,
                    "gen_en": gen_en,
                    "gen_hi": gen_hi,
                }
                matrix_results.append(summary)

                mlflow.log_metrics({
                    "final_val_loss": summary["final_val_loss"],
                    "final_val_ppl": summary["final_val_ppl"],
                    "final_val_bpb": summary["final_val_bpb"],
                    "tokens_per_sec": summary["tokens_per_sec"],
                    "peak_vram_mb": summary["peak_vram_mb"],
                    "emb_anisotropy": aniso,
                    "emb_uniformity": unif,
                    "kv_cache_kb_per_tok": summary["kv_cache_kb_per_tok"],
                })
                mlflow.log_dict(summary, "run_summary.json")

            del model, opt, scaler
            if device.type == "cuda":
                torch.cuda.empty_cache()

    MATRIX_OUT_PATH.write_text(json.dumps(matrix_results, indent=2, ensure_ascii=False), encoding="utf-8")

    print("\n================ MLFLOW BENCHMARK MATRIX SUMMARY ================")
    hdr = f"{'Run':32s} {'Params':>7s} {'ValLoss':>7s} {'ValBPB':>7s} {'Tok/s':>8s} {'VRAM MB':>8s} {'KV KB/t':>7s}"
    print(hdr)
    print("-" * len(hdr))
    for r in sorted(matrix_results, key=lambda x: x["final_val_bpb"]):
        print(
            f"{r['run_name']:32s} {r['unique_params']/1e6:6.2f}M "
            f"{r['final_val_loss']:7.4f} {r['final_val_bpb']:7.4f} "
            f"{r['tokens_per_sec']:8.1f} {r['peak_vram_mb']:8.1f} {r['kv_cache_kb_per_tok']:7.3f}"
        )
    print(f"\nSaved summary -> {MATRIX_OUT_PATH}")
    print(f"MLflow UI command: D:\\CUDA_ENV\\CUDA_ENV\\Scripts\\mlflow.exe ui --backend-store-uri {MLFLOW_DB_URI}")


if __name__ == "__main__":
    main()
