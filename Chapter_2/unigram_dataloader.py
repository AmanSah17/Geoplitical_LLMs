"""
Low-RAM Chapter 2 PyTorch DataLoader using your trained 32k Multilingual
Unigram + byte_fallback tokenizer (`geopol_multiling_unigram_bf_32k.json`).

Why uint16 memmap?
  - With vocab_size = 32,768 (<= 65,535), every token ID fits in 2 bytes (uint16).
  - 60M tokens occupies only ~120 MB on disk and near-zero RAM when streamed via
    `np.memmap`, making it ideal for low-RAM systems + a 4 GB VRAM GTX 1650.

Prepends explicit language control tokens (`<|en|>`, `<|hi|>`) and appends
`<|endoftext|>` so the Small LLM learns to answer cleanly in both English & Hindi.

Usage:
    # Build train.bin / val.bin once (low-RAM streaming from DuckDB)
    D:\\CUDA_ENV\\CUDA_ENV\\Scripts\\python.exe Chapter_2\\unigram_dataloader.py --build-bins

    # Quick DataLoader smoke test
    D:\\CUDA_ENV\\CUDA_ENV\\Scripts\\python.exe Chapter_2\\unigram_dataloader.py
"""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Iterator, Optional, Tuple

import duckdb
import numpy as np
import torch
from tokenizers import Tokenizer
from torch.utils.data import DataLoader, Dataset, IterableDataset
from tqdm import tqdm

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_TOKENIZER_PATH = ROOT / "data" / "training" / "tokenizers" / "geopol_multiling_unigram_bf_32k.json"
DEFAULT_DUCKDB_PATH = ROOT / "data" / "training" / "training_corpus.duckdb"
DEFAULT_BIN_DIR = ROOT / "data" / "training" / "tokens_unigram_bf"


def load_unigram_tokenizer(tokenizer_path: Path = DEFAULT_TOKENIZER_PATH) -> Tokenizer:
    if not tokenizer_path.exists():
        raise FileNotFoundError(f"Tokenizer not found: {tokenizer_path}")
    tok = Tokenizer.from_file(str(tokenizer_path))
    assert tok.get_vocab_size() <= 65_535, "vocab_size > 65535 requires uint32 instead of uint16"
    return tok


def _write_query_to_bin(
    con: duckdb.DuckDBPyConnection,
    query: str,
    tok: Tokenizer,
    fh,
    lang_tag_id: Optional[int],
    eot_id: int,
    batch_size: int = 250,
    desc: str = "Tokenizing",
) -> Tuple[int, int]:
    """Stream rows from DuckDB and append uint16 token IDs directly to binary file."""
    cur = con.execute(query)
    docs = 0
    total_tokens = 0
    pbar = tqdm(desc=desc, unit="doc", dynamic_ncols=True)
    while True:
        rows = cur.fetchmany(batch_size)
        if not rows:
            break
        texts = [r[0] for r in rows if r[0]]
        if not texts:
            continue
        encodings = tok.encode_batch(texts)
        chunks = []
        for enc in encodings:
            ids = enc.ids
            if lang_tag_id is not None:
                arr = np.empty(len(ids) + 2, dtype=np.uint16)
                arr[0] = lang_tag_id
                arr[1:-1] = ids
                arr[-1] = eot_id
            else:
                arr = np.empty(len(ids) + 1, dtype=np.uint16)
                arr[:-1] = ids
                arr[-1] = eot_id
            chunks.append(arr)
            docs += 1
            total_tokens += len(arr)
        np.concatenate(chunks).tofile(fh)
        pbar.update(len(texts))
    pbar.close()
    return docs, total_tokens


def build_memmap_bins(
    duckdb_path: Path = DEFAULT_DUCKDB_PATH,
    tokenizer_path: Path = DEFAULT_TOKENIZER_PATH,
    out_dir: Path = DEFAULT_BIN_DIR,
    include_hindi: bool = True,
    val_mod: int = 20,
) -> dict:
    """Create flat uint16 train.bin and val.bin files directly from DuckDB."""
    out_dir.mkdir(parents=True, exist_ok=True)
    train_bin = out_dir / "train.bin"
    val_bin = out_dir / "val.bin"

    tok = load_unigram_tokenizer(tokenizer_path)
    eot_id = tok.token_to_id("<|endoftext|>")
    en_id = tok.token_to_id("<|en|>")
    hi_id = tok.token_to_id("<|hi|>")

    con = duckdb.connect(str(duckdb_path), read_only=True)
    stats = {"train_docs": 0, "train_tokens": 0, "val_docs": 0, "val_tokens": 0}

    with train_bin.open("wb") as f_tr:
        d, t = _write_query_to_bin(
            con,
            "SELECT clean_text FROM documents WHERE split = 'train'",
            tok, f_tr, en_id, eot_id, desc="EN train -> train.bin",
        )
        stats["train_docs"] += d
        stats["train_tokens"] += t

        if include_hindi:
            d, t = _write_query_to_bin(
                con,
                f"SELECT clean_text FROM non_english_documents WHERE detected_lang = 'hi' AND (abs(hash(doc_id)) % {val_mod}) != 0",
                tok, f_tr, hi_id, eot_id, desc="HI train -> train.bin",
            )
            stats["train_docs"] += d
            stats["train_tokens"] += t

    with val_bin.open("wb") as f_va:
        d, t = _write_query_to_bin(
            con,
            "SELECT clean_text FROM documents WHERE split = 'val'",
            tok, f_va, en_id, eot_id, desc="EN val   -> val.bin",
        )
        stats["val_docs"] += d
        stats["val_tokens"] += t

        if include_hindi:
            d, t = _write_query_to_bin(
                con,
                f"SELECT clean_text FROM non_english_documents WHERE detected_lang = 'hi' AND (abs(hash(doc_id)) % {val_mod}) = 0",
                tok, f_va, hi_id, eot_id, desc="HI val   -> val.bin",
            )
            stats["val_docs"] += d
            stats["val_tokens"] += t

    con.close()
    print(f"[DONE] train.bin: {stats['train_docs']:,} docs | {stats['train_tokens']:,} tokens ({train_bin.stat().st_size / 1e6:.1f} MB)")
    print(f"[DONE] val.bin:   {stats['val_docs']:,} docs | {stats['val_tokens']:,} tokens ({val_bin.stat().st_size / 1e6:.1f} MB)")
    return stats


class MemmapGPTDataset(Dataset):
    """Zero-copy disk-backed PyTorch Dataset over a flat uint16 token .bin file."""

    def __init__(self, bin_path: Path, max_length: int = 512, stride: int = 512):
        self.bin_path = Path(bin_path)
        self.max_length = max_length
        self.stride = stride
        self.data = np.memmap(self.bin_path, dtype=np.uint16, mode="r")
        self.n_tokens = len(self.data)
        self.n_samples = max(0, (self.n_tokens - max_length - 1) // stride + 1)

    def __len__(self) -> int:
        return self.n_samples

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        start = idx * self.stride
        chunk = self.data[start : start + self.max_length + 1].astype(np.int64)
        x = torch.from_numpy(chunk[:-1])
        y = torch.from_numpy(chunk[1:])
        return x, y


class StreamingDuckDBDataset(IterableDataset):
    """On-the-fly streaming Dataset directly from DuckDB (no .bin file required)."""

    def __init__(
        self,
        duckdb_path: Path = DEFAULT_DUCKDB_PATH,
        tokenizer_path: Path = DEFAULT_TOKENIZER_PATH,
        split: str = "train",
        max_length: int = 512,
        include_hindi: bool = True,
        batch_docs: int = 64,
    ):
        self.duckdb_path = Path(duckdb_path)
        self.tokenizer_path = Path(tokenizer_path)
        self.split = split
        self.max_length = max_length
        self.include_hindi = include_hindi
        self.batch_docs = batch_docs

    def __iter__(self) -> Iterator[Tuple[torch.Tensor, torch.Tensor]]:
        tok = load_unigram_tokenizer(self.tokenizer_path)
        eot_id = tok.token_to_id("<|endoftext|>")
        en_id = tok.token_to_id("<|en|>")
        hi_id = tok.token_to_id("<|hi|>")

        con = duckdb.connect(str(self.duckdb_path), read_only=True)
        buf: list[int] = []
        queries = [(f"SELECT clean_text FROM documents WHERE split = '{self.split}'", en_id)]
        if self.include_hindi:
            cond = "=" if self.split == "val" else "!="
            queries.append(
                (f"SELECT clean_text FROM non_english_documents WHERE detected_lang = 'hi' AND (abs(hash(doc_id)) % 20) {cond} 0", hi_id)
            )

        for sql, lang_id in queries:
            cur = con.execute(sql)
            while True:
                rows = cur.fetchmany(self.batch_docs)
                if not rows:
                    break
                texts = [r[0] for r in rows if r[0]]
                for enc in tok.encode_batch(texts):
                    if lang_id is not None:
                        buf.append(lang_id)
                    buf.extend(enc.ids)
                    buf.append(eot_id)
                    while len(buf) >= self.max_length + 1:
                        chunk = buf[: self.max_length + 1]
                        del buf[: self.max_length]
                        t = torch.tensor(chunk, dtype=torch.long)
                        yield t[:-1], t[1:]
        con.close()


def create_unigram_dataloader(
    bin_path: Optional[Path] = None,
    batch_size: int = 4,
    max_length: int = 512,
    stride: int = 512,
    shuffle: bool = True,
    drop_last: bool = True,
    num_workers: int = 0,
    split: str = "train",
    pin_memory: bool = True,
) -> DataLoader:
    """Create a low-RAM DataLoader (uses uint16 memmap if bin exists, else streams DuckDB)."""
    target_bin = bin_path or (DEFAULT_BIN_DIR / f"{split}.bin")
    if target_bin.exists():
        ds = MemmapGPTDataset(target_bin, max_length=max_length, stride=stride)
        return DataLoader(
            ds,
            batch_size=batch_size,
            shuffle=shuffle,
            drop_last=drop_last,
            num_workers=num_workers,
            pin_memory=pin_memory and torch.cuda.is_available(),
        )
    ds_stream = StreamingDuckDBDataset(split=split, max_length=max_length)
    return DataLoader(
        ds_stream,
        batch_size=batch_size,
        drop_last=drop_last,
        num_workers=0,
        pin_memory=pin_memory and torch.cuda.is_available(),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Low-RAM Unigram + byte_fallback DataLoader")
    parser.add_argument("--build-bins", action="store_true", help="Pre-tokenize DuckDB into flat uint16 train.bin/val.bin")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--max-length", type=int, default=512)
    args = parser.parse_args()

    if args.build_bins:
        build_memmap_bins()
        return

    dl = create_unigram_dataloader(batch_size=args.batch_size, max_length=args.max_length, split="train")
    x, y = next(iter(dl))
    tok = load_unigram_tokenizer()
    print(f"Batch x.shape={tuple(x.shape)} dtype={x.dtype} | y.shape={tuple(y.shape)}")
    print("Decoded sample (first 120 chars):", tok.decode(x[0, :40].tolist(), skip_special_tokens=False)[:120])


if __name__ == "__main__":
    main()
