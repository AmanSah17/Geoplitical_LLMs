"""
PostgreSQL storage manager with full provenance upserts (sources, authors,
editors, ministries, articles, junction tables, fetch_runs, fetch_logs).
Includes automatic JSONL staging fallback when PostgreSQL is unreachable.
"""
import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import psycopg2
from psycopg2 import pool

from data_collection.config import (
    PARQUET_DIR,
    PG_DB,
    PG_HOST,
    PG_PASSWORD,
    PG_PORT,
    PG_USER,
    SEED_MINISTRIES,
    STAGING_DIR,
)
from data_collection.parquet_store import upsert_master_parquet, write_parquet_records
from data_collection.scrapers.base import extract_domain, normalize_content_hash, sha256_text
from data_collection.sqlite_store import SQLiteProvenanceDB

logger = logging.getLogger(__name__)


class CorpusStore:
    def __init__(self, use_postgres: bool = True):
        self.use_postgres = False
        self._pool: Optional[pool.ThreadedConnectionPool] = None
        if use_postgres:
            self._try_connect()

    def _try_connect(self) -> None:
        try:
            self._pool = pool.ThreadedConnectionPool(
                minconn=1,
                maxconn=8,
                host=PG_HOST,
                port=PG_PORT,
                user=PG_USER,
                password=PG_PASSWORD,
                dbname=PG_DB,
                connect_timeout=4,
            )
            self.use_postgres = True
            self._ensure_seed_ministries()
            logger.info("Connected to PostgreSQL %s:%s/%s", PG_HOST, PG_PORT, PG_DB)
        except Exception as exc:
            self._pool = None
            self.use_postgres = False
            logger.info(
                "PostgreSQL unavailable (%s). Using compact Parquet storage in %s",
                str(exc).splitlines()[0],
                PARQUET_DIR,
            )

    def _ensure_seed_ministries(self) -> None:
        if not self._pool:
            return
        conn = self._pool.getconn()
        try:
            with conn.cursor() as cur:
                for m in SEED_MINISTRIES:
                    cur.execute(
                        """
                        INSERT INTO ministries (code, name, country, official_url)
                        VALUES (%s, %s, %s, %s)
                        ON CONFLICT (code) DO NOTHING
                        """,
                        (m["code"], m["name"], m["country"], m["official_url"]),
                    )
            conn.commit()
        except Exception:
            conn.rollback()
        finally:
            self._pool.putconn(conn)

    def close(self) -> None:
        if self._pool:
            self._pool.closeall()
            self._pool = None

    def start_run(self, run_id: str, sources_attempted: int, config: Dict[str, Any]) -> None:
        if not self.use_postgres or not self._pool:
            return
        conn = self._pool.getconn()
        try:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    INSERT INTO fetch_runs (run_id, sources_attempted, config_json)
                    VALUES (%s, %s, %s)
                    ON CONFLICT (run_id) DO NOTHING
                    """,
                    (run_id, sources_attempted, json.dumps(config, default=str)),
                )
            conn.commit()
        except Exception:
            conn.rollback()
        finally:
            self._pool.putconn(conn)

    def log_fetch(
        self,
        run_id: str,
        collector_name: str,
        query_or_feed: str,
        articles_found: int,
        duration_secs: float,
        status: str = "success",
        error_msg: Optional[str] = None,
    ) -> None:
        if not self.use_postgres or not self._pool:
            return
        conn = self._pool.getconn()
        try:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    INSERT INTO fetch_logs
                        (run_id, collector_name, query_or_feed, articles_found, duration_secs, status, error_msg)
                    VALUES (%s, %s, %s, %s, %s, %s, %s)
                    """,
                    (run_id, collector_name, query_or_feed, articles_found, duration_secs, status, error_msg),
                )
            conn.commit()
        except Exception:
            conn.rollback()
        finally:
            self._pool.putconn(conn)

    def finish_run(self, run_id: str, stats: Dict[str, int], status: str = "completed") -> None:
        if not self.use_postgres or not self._pool:
            return
        conn = self._pool.getconn()
        try:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    UPDATE fetch_runs
                    SET finished_at = NOW(),
                        status = %s,
                        articles_found = %s,
                        articles_new = %s,
                        articles_updated = %s,
                        articles_skipped = %s
                    WHERE run_id = %s
                    """,
                    (
                        status,
                        stats.get("found", 0),
                        stats.get("new", 0),
                        stats.get("updated", 0),
                        stats.get("skipped", 0),
                        run_id,
                    ),
                )
            conn.commit()
        except Exception:
            conn.rollback()
        finally:
            self._pool.putconn(conn)

    def upsert_article_pg(self, art: Dict[str, Any], run_id: str) -> Tuple[str, Optional[int]]:
        """Insert or enrich a single article plus its provenance entities in PostgreSQL."""
        assert self._pool is not None
        canonical_key = art.get("canonical_url") or art.get("resolved_url") or art.get("original_url") or ""
        if not canonical_key or not art.get("title"):
            return "skipped", None

        url_hash = sha256_text(canonical_key)
        full_text = (art.get("full_text") or "").strip()
        content_hash = normalize_content_hash(full_text)
        domain = (
            art.get("source_domain")
            or extract_domain(art.get("resolved_url") or "")
            or extract_domain(art.get("original_url") or "")
            or "unknown"
        ).lower().removeprefix("www.")

        authors = [a.strip() for a in (art.get("authors") or []) if a and str(a).strip()]
        editors = [e.strip() for e in (art.get("editors") or []) if e and str(e).strip()]
        ministries = [m.strip() for m in (art.get("ministries") or []) if m and str(m).strip()]

        conn = self._pool.getconn()
        try:
            with conn.cursor() as cur:
                # 1. Upsert source
                cur.execute(
                    """
                    INSERT INTO sources (domain, name, source_type, home_url, country, perspective_note)
                    VALUES (%s, %s, %s, %s, %s, %s)
                    ON CONFLICT (domain) DO UPDATE SET
                        name = COALESCE(NULLIF(sources.name, ''), EXCLUDED.name),
                        perspective_note = COALESCE(NULLIF(sources.perspective_note, ''), EXCLUDED.perspective_note),
                        country = COALESCE(NULLIF(sources.country, ''), EXCLUDED.country),
                        updated_at = NOW()
                    RETURNING id
                    """,
                    (
                        domain,
                        (art.get("source_name") or domain)[:250],
                        art.get("source_type") or "mainstream_news",
                        art.get("source_home_url") or f"https://{domain}",
                        art.get("source_country"),
                        art.get("perspective_note"),
                    ),
                )
                source_id = cur.fetchone()[0]

                # 2. Upsert article
                cur.execute(
                    """
                    INSERT INTO articles (
                        url_hash, content_hash, original_url, resolved_url, canonical_url,
                        source_id, collector_name, source_name, source_type, section_name,
                        title, description, full_text, text_word_count, language,
                        author_raw, editor_raw, ministries,
                        regions, countries, bilateral_pairs, topics, primary_topic,
                        sentiment, keywords,
                        published_at, modified_at, last_crawled_at,
                        scrape_status, http_status, matched_query, thumbnail_url,
                        provenance_json, raw_payload_json, fetch_run_id
                    ) VALUES (
                        %s, %s, %s, %s, %s,
                        %s, %s, %s, %s, %s,
                        %s, %s, %s, %s, %s,
                        %s, %s, %s,
                        %s, %s, %s, %s, %s,
                        %s, %s,
                        %s, %s, NOW(),
                        %s, %s, %s, %s,
                        %s, %s, %s
                    )
                    ON CONFLICT (url_hash) DO UPDATE SET
                        full_text = CASE
                            WHEN LENGTH(COALESCE(EXCLUDED.full_text, '')) > LENGTH(COALESCE(articles.full_text, ''))
                            THEN EXCLUDED.full_text ELSE articles.full_text END,
                        text_word_count = GREATEST(articles.text_word_count, EXCLUDED.text_word_count),
                        content_hash = COALESCE(EXCLUDED.content_hash, articles.content_hash),
                        resolved_url = COALESCE(EXCLUDED.resolved_url, articles.resolved_url),
                        canonical_url = COALESCE(EXCLUDED.canonical_url, articles.canonical_url),
                        author_raw = COALESCE(NULLIF(articles.author_raw, ''), EXCLUDED.author_raw),
                        editor_raw = COALESCE(NULLIF(articles.editor_raw, ''), EXCLUDED.editor_raw),
                        scrape_status = CASE
                            WHEN EXCLUDED.scrape_status IN ('success', 'cached_fulltext') THEN EXCLUDED.scrape_status
                            ELSE articles.scrape_status END,
                        last_crawled_at = NOW()
                    RETURNING id, (xmax = 0) AS inserted
                    """,
                    (
                        url_hash,
                        content_hash,
                        (art.get("original_url") or "")[:2000],
                        (art.get("resolved_url") or "")[:2000] or None,
                        (art.get("canonical_url") or "")[:2000] or None,
                        source_id,
                        art.get("collector_name") or "unknown",
                        (art.get("source_name") or domain)[:250],
                        art.get("source_type") or "mainstream_news",
                        art.get("section_name"),
                        art["title"][:600],
                        (art.get("description") or "")[:2000],
                        full_text or None,
                        int(art.get("text_word_count") or len(full_text.split())),
                        (art.get("language") or "en")[:12],
                        "; ".join(authors)[:500] or None,
                        "; ".join(editors)[:500] or None,
                        ministries,
                        art.get("regions") or ["GLOBAL"],
                        art.get("countries") or [],
                        art.get("bilateral_pairs") or [],
                        art.get("topics") or ["GEOPOLITICS"],
                        art.get("primary_topic") or "GEOPOLITICS",
                        art.get("sentiment"),
                        (art.get("keywords") or [])[:25],
                        art.get("published_at"),
                        art.get("modified_at"),
                        art.get("scrape_status") or "pending",
                        art.get("http_status"),
                        art.get("matched_query"),
                        art.get("thumbnail_url"),
                        json.dumps(art.get("provenance_json") or {}, default=str),
                        json.dumps(art.get("raw_payload_json") or {}, default=str),
                        run_id,
                    ),
                )
                article_id, was_inserted = cur.fetchone()

                # 3. Link authors
                for name in authors:
                    norm = name.lower().strip()
                    if not norm:
                        continue
                    cur.execute(
                        """
                        INSERT INTO authors (name, normalized)
                        VALUES (%s, %s)
                        ON CONFLICT (normalized) DO UPDATE SET name = authors.name
                        RETURNING id
                        """,
                        (name[:200], norm[:200]),
                    )
                    author_id = cur.fetchone()[0]
                    cur.execute(
                        """
                        INSERT INTO article_authors (article_id, author_id)
                        VALUES (%s, %s) ON CONFLICT DO NOTHING
                        """,
                        (article_id, author_id),
                    )

                # 4. Link editors
                for name in editors:
                    norm = name.lower().strip()
                    if not norm:
                        continue
                    cur.execute(
                        """
                        INSERT INTO editors (name, normalized)
                        VALUES (%s, %s)
                        ON CONFLICT (normalized) DO UPDATE SET name = editors.name
                        RETURNING id
                        """,
                        (name[:200], norm[:200]),
                    )
                    editor_id = cur.fetchone()[0]
                    cur.execute(
                        """
                        INSERT INTO article_editors (article_id, editor_id)
                        VALUES (%s, %s) ON CONFLICT DO NOTHING
                        """,
                        (article_id, editor_id),
                    )

                # 5. Link ministries
                if ministries:
                    cur.execute(
                        "SELECT id, code FROM ministries WHERE code = ANY(%s)",
                        (ministries,),
                    )
                    for min_id, min_code in cur.fetchall():
                        relation = "issued_by" if art.get("source_type") == "official_ministry" else "mentioned"
                        cur.execute(
                            """
                            INSERT INTO article_ministries (article_id, ministry_id, relation)
                            VALUES (%s, %s, %s) ON CONFLICT DO NOTHING
                            """,
                            (article_id, min_id, relation),
                        )

            conn.commit()
            return ("new" if was_inserted else "updated"), article_id
        except Exception as exc:
            conn.rollback()
            logger.error("PG upsert failed for %s: %s", canonical_key[:80], exc)
            return "skipped", None
        finally:
            self._pool.putconn(conn)

    def write_staged_jsonl(self, articles: List[Dict[str, Any]], run_id: str) -> Path:
        out_path = STAGING_DIR / f"corpus_{run_id}.jsonl"
        with out_path.open("w", encoding="utf-8") as fh:
            for art in articles:
                record = {**art, "fetch_run_id": run_id, "staged_at": datetime.now(timezone.utc).isoformat()}
                fh.write(json.dumps(record, ensure_ascii=False, default=str) + "\n")
        return out_path

    def write_parquet(self, articles: List[Dict[str, Any]], run_id: str) -> Dict[str, Any]:
        run_path = PARQUET_DIR / "runs" / f"corpus_{run_id}.parquet"
        written = write_parquet_records(articles, run_path, run_id=run_id)
        master_info = upsert_master_parquet(articles, run_id=run_id)
        sqlite_info = SQLiteProvenanceDB().upsert_articles(
            articles, run_id=run_id, parquet_file=str(run_path)
        )
        return {
            "run_path": run_path,
            "run_count": written,
            "sqlite": sqlite_info,
            **master_info,
        }
