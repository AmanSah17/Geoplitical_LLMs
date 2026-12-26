"""
Modern Multilingual Small-LLM Architecture (Unigram + byte_fallback 32k)
Tuned for FP16 training on NVIDIA GeForce GTX 1650 (4096 MiB VRAM, Turing CC 7.5).

Leaves original `Chapter_4/gpt.py` untouched for backtracking & comparison.

Upgrades over Chapter_4/gpt.py:
  1. Weight Tying (`out_head.weight = tok_emb.weight`) -> halves embedding VRAM/params
  2. RoPE (Rotary Position Embeddings) -> zero learned positional params
  3. GQA (Grouped-Query Attention) + PyTorch SDPA -> 4x smaller KV cache & fused kernel
  4. RMSNorm -> faster & fewer params than LayerNorm
  5. SwiGLU Feed-Forward -> stronger expressiveness per parameter
  6. Optional Gradient Checkpointing -> cuts activation VRAM on 4 GB GPUs
  7. Native FP16 AMP compatibility (Turing CC 7.5; avoid BF16)

Usage:
    D:\\CUDA_ENV\\CUDA_ENV\\Scripts\\python.exe Chapter_4\\gpt_unigram_modern.py
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from tokenizers import Tokenizer
from torch.utils.checkpoint import checkpoint

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_TOKENIZER_PATH = ROOT / "data" / "training" / "tokenizers" / "geopol_multiling_unigram_bf_32k.json"

# Recommended config for GTX 1650 (4 GB VRAM, FP16, ~63M total params with tied embeddings)
UNIGRAM_SMALL_4GB_CONFIG = {
    "vocab_size": 32_768,      # geopol_multiling_unigram_bf_32k.json
    "context_length": 512,     # safe for 4 GB VRAM (can extrapolate via RoPE)
    "emb_dim": 512,            # d_model
    "n_heads": 8,              # query heads (head_dim = 64)
    "n_kv_heads": 2,           # GQA 4:1 ratio -> 4x smaller KV cache
    "n_layers": 12,            # transformer depth
    "ff_multiple_of": 64,      # SwiGLU hidden dim rounded for Tensor/CUDA alignment
    "drop_rate": 0.1,
    "rope_theta": 10000.0,
    "tie_weights": True,
    "use_checkpointing": False, # set True for batch_size >= 8 or seq_len >= 1024 on 4 GB
}


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Compute norm in float32 for FP16 numerical stability
        x_fp32 = x.float()
        norm = x_fp32 * torch.rsqrt(x_fp32.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (norm * self.weight.float()).type_as(x)


def precompute_rope_cache(seq_len: int, head_dim: int, theta: float = 10000.0) -> tuple[torch.Tensor, torch.Tensor]:
    """Precompute cos/sin tables for Rotary Position Embeddings (zero trainable params)."""
    assert head_dim % 2 == 0, "head_dim must be even for RoPE"
    freqs = 1.0 / (theta ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))
    positions = torch.arange(seq_len, dtype=torch.float32)
    angles = torch.outer(positions, freqs)  # (seq_len, head_dim // 2)
    return torch.cos(angles), torch.sin(angles)


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Apply RoPE to x of shape (B, n_heads, T, head_dim)."""
    seq_len = x.shape[2]
    cos_t = cos[:seq_len].to(dtype=x.dtype, device=x.device).unsqueeze(0).unsqueeze(0)
    sin_t = sin[:seq_len].to(dtype=x.dtype, device=x.device).unsqueeze(0).unsqueeze(0)
    x1 = x[..., ::2]
    x2 = x[..., 1::2]
    rotated = torch.stack((-x2, x1), dim=-1).flatten(-2)
    # Interleave cos/sin to match even/odd pairs
    cos_full = torch.repeat_interleave(cos_t, 2, dim=-1)
    sin_full = torch.repeat_interleave(sin_t, 2, dim=-1)
    return (x * cos_full) + (rotated * sin_full)


class GroupedQueryAttention(nn.Module):
    def __init__(self, cfg: dict):
        super().__init__()
        self.emb_dim = cfg["emb_dim"]
        self.n_heads = cfg["n_heads"]
        self.n_kv_heads = cfg["n_kv_heads"]
        assert self.emb_dim % self.n_heads == 0
        assert self.n_heads % self.n_kv_heads == 0

        self.head_dim = self.emb_dim // self.n_heads
        self.n_rep = self.n_heads // self.n_kv_heads

        self.w_q = nn.Linear(self.emb_dim, self.n_heads * self.head_dim, bias=False)
        self.w_k = nn.Linear(self.emb_dim, self.n_kv_heads * self.head_dim, bias=False)
        self.w_v = nn.Linear(self.emb_dim, self.n_kv_heads * self.head_dim, bias=False)
        self.w_o = nn.Linear(self.emb_dim, self.emb_dim, bias=False)
        self.drop_rate = cfg["drop_rate"]

    def forward(self, x: torch.Tensor, rope_cos: torch.Tensor, rope_sin: torch.Tensor) -> torch.Tensor:
        b, t, _ = x.shape

        q = self.w_q(x).view(b, t, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.w_k(x).view(b, t, self.n_kv_heads, self.head_dim).transpose(1, 2)
        v = self.w_v(x).view(b, t, self.n_kv_heads, self.head_dim).transpose(1, 2)

        q = apply_rope(q, rope_cos, rope_sin)
        k = apply_rope(k, rope_cos, rope_sin)

        # Expand KV heads to match Q heads
        if self.n_rep > 1:
            k = k.repeat_interleave(self.n_rep, dim=1)
            v = v.repeat_interleave(self.n_rep, dim=1)

        out = F.scaled_dot_product_attention(
            q, k, v,
            attn_mask=None,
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
        self.dropout = nn.Dropout(cfg["drop_rate"])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.dropout(self.w_down(F.silu(self.w_gate(x)) * self.w_up(x)))


class ModernTransformerBlock(nn.Module):
    def __init__(self, cfg: dict):
        super().__init__()
        self.norm1 = RMSNorm(cfg["emb_dim"])
        self.attn = GroupedQueryAttention(cfg)
        self.norm2 = RMSNorm(cfg["emb_dim"])
        self.ff = SwiGLU(cfg)
        self.drop = nn.Dropout(cfg["drop_rate"])

    def forward(self, x: torch.Tensor, rope_cos: torch.Tensor, rope_sin: torch.Tensor) -> torch.Tensor:
        x = x + self.drop(self.attn(self.norm1(x), rope_cos, rope_sin))
        x = x + self.drop(self.ff(self.norm2(x)))
        return x


class UnigramModernGPT(nn.Module):
    def __init__(self, cfg: dict):
        super().__init__()
        self.cfg = cfg
        self.use_checkpointing = cfg.get("use_checkpointing", False)
        self.tok_emb = nn.Embedding(cfg["vocab_size"], cfg["emb_dim"])
        self.drop_emb = nn.Dropout(cfg["drop_rate"])

        head_dim = cfg["emb_dim"] // cfg["n_heads"]
        rope_cos, rope_sin = precompute_rope_cache(
            cfg["context_length"], head_dim, theta=cfg.get("rope_theta", 10000.0)
        )
        self.register_buffer("rope_cos", rope_cos, persistent=False)
        self.register_buffer("rope_sin", rope_sin, persistent=False)

        self.blocks = nn.ModuleList([ModernTransformerBlock(cfg) for _ in range(cfg["n_layers"])])
        self.final_norm = RMSNorm(cfg["emb_dim"])
        self.out_head = nn.Linear(cfg["emb_dim"], cfg["vocab_size"], bias=False)

        # Weight tying (cuts embedding table params/VRAM in half!)
        if cfg.get("tie_weights", True):
            self.out_head.weight = self.tok_emb.weight

        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(module: nn.Module) -> None:
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def count_parameters(self) -> int:
        # Counts unique tensors so tied weights are not double-counted
        seen = set()
        total = 0
        for p in self.parameters():
            if p.data_ptr() not in seen:
                seen.add(p.data_ptr())
                total += p.numel()
        return total

    def forward(self, idx: torch.Tensor, targets: Optional[torch.Tensor] = None):
        x = self.drop_emb(self.tok_emb(idx))
        for block in self.blocks:
            if self.use_checkpointing and self.training:
                x = checkpoint(block, x, self.rope_cos, self.rope_sin, use_reentrant=False)
            else:
                x = block(x, self.rope_cos, self.rope_sin)
        x = self.final_norm(x)
        logits = self.out_head(x)

        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1))
        return logits, loss


@torch.no_grad()
def generate_text(
    model: UnigramModernGPT,
    idx: torch.Tensor,
    max_new_tokens: int,
    context_size: int,
    temperature: float = 0.8,
    top_k: int = 40,
) -> torch.Tensor:
    model.eval()
    for _ in range(max_new_tokens):
        idx_cond = idx[:, -context_size:]
        logits, _ = model(idx_cond)
        logits = logits[:, -1, :]
        if temperature <= 0.0:
            idx_next = torch.argmax(logits, dim=-1, keepdim=True)
        else:
            logits = logits / temperature
            if top_k is not None:
                v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits[logits < v[:, [-1]]] = -float("inf")
            probs = F.softmax(logits, dim=-1)
            idx_next = torch.multinomial(probs, num_samples=1)
        idx = torch.cat((idx, idx_next), dim=1)
    return idx


def main() -> None:
    torch.manual_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = UnigramModernGPT(UNIGRAM_SMALL_4GB_CONFIG).to(device)
    total_params = model.count_parameters()
    tied = model.out_head.weight.data_ptr() == model.tok_emb.weight.data_ptr()
    emb_params = model.tok_emb.weight.numel()

    print(f"Device: {device}")
    print(f"Unique parameters: {total_params:,} ({total_params / 1e6:.2f}M)")
    print(f"Tied embedding weights: {tied} (embedding table: {emb_params / 1e6:.2f}M params = {emb_params * 2 / 1024**2:.1f} MB FP16)")
    print(f"Estimated model weights in FP16: {total_params * 2 / 1024**2:.1f} MB")

    # Bilingual FP16 forward/loss check
    tok = Tokenizer.from_file(str(DEFAULT_TOKENIZER_PATH))
    prompts = [
        "<|en|> India and the EU defence pact:",
        "<|hi|> भारत और यूरोपीय संघ रक्षा समझौता:",
    ]
    for prompt in prompts:
        ids = torch.tensor([tok.encode(prompt).ids], dtype=torch.long, device=device)
        if device.type == "cuda":
            with torch.amp.autocast("cuda", dtype=torch.float16):
                logits, loss = model(ids[:, :-1], targets=ids[:, 1:])
        else:
            logits, loss = model(ids[:, :-1], targets=ids[:, 1:])
        print(f"  Prompt={prompt!r} -> logits={tuple(logits.shape)} loss={loss.item():.4f}")

    # Short generation check
    ids = torch.tensor([tok.encode("<|en|> India").ids], dtype=torch.long, device=device)
    out = generate_text(model, ids, max_new_tokens=8, context_size=UNIGRAM_SMALL_4GB_CONFIG["context_length"])
    print("Untrained smoke-test decode:", tok.decode(out[0].tolist(), skip_special_tokens=False))


if __name__ == "__main__":
    main()
