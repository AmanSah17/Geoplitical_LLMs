"""
Sync staged JSONL files from data/staged/ into local PostgreSQL.
Useful when scraping ran while PostgreSQL was temporarily stopped.

Usage:
    D:\\CUDA_ENV\\CUDA_ENV\\Scripts\\python.exe -m data_collection.sync_staged_to_pg
"""
import json
import sys
from pathlib import Path

from tqdm import tqdm

from data_collection.config import STAGING_DIR
from data_collection.db import CorpusStore


def main() -> None:
    files = sorted(STAGING_DIR.glob("corpus_*.jsonl"))
    if not files:
        print(f"[*] No staged JSONL files found in {STAGING_DIR}")
        return

    store = CorpusStore(use_postgres=True)
    if not store.use_postgres:
        print("[ERROR] PostgreSQL is still unreachable. Start PostgreSQL and retry.")
        sys.exit(1)

    total = {"new": 0, "updated": 0, "skipped": 0}
    for path in files:
        lines = [ln for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]
        run_id = path.stem.replace("corpus_", "")
        store.start_run(run_id, 0, {"source": "sync_staged_to_pg", "file": path.name})
        file_stats = {"found": len(lines), "new": 0, "updated": 0, "skipped": 0}

        for ln in tqdm(lines, desc=f"Syncing {path.name}", unit="art", colour="yellow"):
            art = json.loads(ln)
            outcome, _ = store.upsert_article_pg(art, run_id)
            file_stats[outcome] = file_stats.get(outcome, 0) + 1
            total[outcome] = total.get(outcome, 0) + 1

        store.finish_run(run_id, file_stats)
        done_path = path.with_suffix(".jsonl.synced")
        path.rename(done_path)
        print(f"[+] Synced {path.name} -> {done_path.name} | {file_stats}")

    store.close()
    print(f"[OK] Total synced: {total}")


if __name__ == "__main__":
    main()
