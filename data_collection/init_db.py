"""
Create the `geopol_llm_corpus` PostgreSQL database and apply schema.sql.
Seeds the `ministries` table idempotently.

Usage:
    D:\\CUDA_ENV\\CUDA_ENV\\Scripts\\python.exe data_collection/init_db.py
"""
import sys
from pathlib import Path

import psycopg2
from psycopg2 import sql

from data_collection.config import (
    BASE_DIR,
    PG_DB,
    PG_HOST,
    PG_PASSWORD,
    PG_PORT,
    PG_USER,
    SEED_MINISTRIES,
)


def create_database() -> None:
    conn = psycopg2.connect(
        host=PG_HOST,
        port=PG_PORT,
        user=PG_USER,
        password=PG_PASSWORD,
        dbname="postgres",
    )
    conn.autocommit = True
    try:
        with conn.cursor() as cur:
            cur.execute("SELECT 1 FROM pg_database WHERE datname = %s", (PG_DB,))
            if cur.fetchone():
                print(f"[*] Database '{PG_DB}' already exists.")
            else:
                cur.execute(sql.SQL("CREATE DATABASE {}").format(sql.Identifier(PG_DB)))
                print(f"[+] Created database '{PG_DB}'.")
    finally:
        conn.close()


def apply_schema() -> None:
    schema_path = BASE_DIR / "schema.sql"
    ddl = schema_path.read_text(encoding="utf-8")
    conn = psycopg2.connect(
        host=PG_HOST,
        port=PG_PORT,
        user=PG_USER,
        password=PG_PASSWORD,
        dbname=PG_DB,
    )
    conn.autocommit = True
    try:
        with conn.cursor() as cur:
            cur.execute(ddl)
            print(f"[+] Applied schema from {schema_path}")
            for m in SEED_MINISTRIES:
                cur.execute(
                    """
                    INSERT INTO ministries (code, name, country, official_url)
                    VALUES (%s, %s, %s, %s)
                    ON CONFLICT (code) DO UPDATE
                      SET name = EXCLUDED.name,
                          country = EXCLUDED.country,
                          official_url = EXCLUDED.official_url
                    """,
                    (m["code"], m["name"], m["country"], m["official_url"]),
                )
            print(f"[+] Seeded {len(SEED_MINISTRIES)} ministries/official bodies.")
    finally:
        conn.close()


def main() -> None:
    print("=" * 64)
    print("  Geopolitical & Defence LLM Corpus — PostgreSQL Initialiser")
    print("=" * 64)
    print(f"[*] Target: postgres://{PG_USER}:***@{PG_HOST}:{PG_PORT}/{PG_DB}")
    try:
        create_database()
        apply_schema()
        print("[OK] PostgreSQL database is ready.")
    except psycopg2.OperationalError as exc:
        print(f"\n[ERROR] Could not connect to PostgreSQL: {exc}")
        print("[HINT] Ensure local PostgreSQL is running on port "
              f"{PG_PORT} with password '{PG_PASSWORD}' (or update .env).")
        sys.exit(1)


if __name__ == "__main__":
    main()
