"""
Local SQLite Provenance & Deduplication Registry (`data/corpus_provenance.db`).

Tracks every fetched article's domain, source_type (official_ministry, think_tank,
defence_journal, blogpost, mainstream_news), authors/writers, editors, ministries,
canonical URLs, url_hash, and content_hash for:
  - Authenticity & provenance auditing
  - Fast cross-run URL & content deduplication
  - Per-domain / per-country / per-source_type balance monitoring
"""
import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

import pyarrow.parquet as pq

from data_collection.config import PARQUET_DIR, SEED_MINISTRIES, SQLITE_DB_PATH
from data_collection.parquet_store import normalize_article_record

SQLITE_SCHEMA = """
PRAGMA journal_mode = WAL;
PRAGMA foreign_keys = ON;

CREATE TABLE IF NOT EXISTS sources (
    id               INTEGER PRIMARY KEY AUTOINCREMENT,
    domain           TEXT UNIQUE NOT NULL,
    name             TEXT NOT NULL,
    home_url         TEXT,
    source_type      TEXT NOT NULL DEFAULT 'mainstream_news',
    country          TEXT,
    perspective_note TEXT,
    created_at       TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS authors (
    id         INTEGER PRIMARY KEY AUTOINCREMENT,
    name       TEXT NOT NULL,
    normalized TEXT UNIQUE NOT NULL
);

CREATE TABLE IF NOT EXISTS editors (
    id         INTEGER PRIMARY KEY AUTOINCREMENT,
    name       TEXT NOT NULL,
    normalized TEXT UNIQUE NOT NULL
);

CREATE TABLE IF NOT EXISTS ministries (
    id           INTEGER PRIMARY KEY AUTOINCREMENT,
    code         TEXT UNIQUE NOT NULL,
    name         TEXT NOT NULL,
    country      TEXT NOT NULL,
    official_url TEXT
);

CREATE TABLE IF NOT EXISTS fetch_runs (
    run_id            TEXT PRIMARY KEY,
    started_at        TEXT NOT NULL,
    finished_at       TEXT,
    sources_attempted INTEGER DEFAULT 0,
    articles_found    INTEGER DEFAULT 0,
    articles_new      INTEGER DEFAULT 0,
    articles_deduped  INTEGER DEFAULT 0,
    status            TEXT DEFAULT 'completed'
);

CREATE TABLE IF NOT EXISTS articles (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    url_hash        TEXT UNIQUE NOT NULL,
    content_hash    TEXT,
    original_url    TEXT NOT NULL,
    resolved_url    TEXT,
    canonical_url   TEXT,
    source_id       INTEGER REFERENCES sources(id) ON DELETE SET NULL,
    source_domain   TEXT,
    source_type     TEXT NOT NULL DEFAULT 'mainstream_news',
    source_country  TEXT,
    collector_name  TEXT NOT NULL,
    matched_query   TEXT,
    title           TEXT NOT NULL,
    published_at    TEXT,
    modified_at     TEXT,
    text_word_count INTEGER DEFAULT 0,
    scrape_status   TEXT NOT NULL DEFAULT 'pending',
    primary_topic   TEXT,
    regions_json    TEXT,
    topics_json     TEXT,
    fetch_run_id    TEXT,
    parquet_file    TEXT,
    provenance_json TEXT,
    created_at      TEXT NOT NULL,
    updated_at      TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_articles_content_hash ON articles(content_hash);
CREATE INDEX IF NOT EXISTS idx_articles_domain       ON articles(source_domain);
CREATE INDEX IF NOT EXISTS idx_articles_source_type  ON articles(source_type);
CREATE INDEX IF NOT EXISTS idx_articles_country      ON articles(source_country);
CREATE INDEX IF NOT EXISTS idx_articles_published    ON articles(published_at);

CREATE TABLE IF NOT EXISTS article_authors (
    article_id INTEGER NOT NULL REFERENCES articles(id) ON DELETE CASCADE,
    author_id  INTEGER NOT NULL REFERENCES authors(id)  ON DELETE CASCADE,
    PRIMARY KEY (article_id, author_id)
);

CREATE TABLE IF NOT EXISTS article_editors (
    article_id INTEGER NOT NULL REFERENCES articles(id) ON DELETE CASCADE,
    editor_id  INTEGER NOT NULL REFERENCES editors(id)  ON DELETE CASCADE,
    PRIMARY KEY (article_id, editor_id)
);

CREATE TABLE IF NOT EXISTS article_ministries (
    article_id  INTEGER NOT NULL REFERENCES articles(id)    ON DELETE CASCADE,
    ministry_id INTEGER NOT NULL REFERENCES ministries(id) ON DELETE CASCADE,
    relation    TEXT DEFAULT 'mentioned',
    PRIMARY KEY (article_id, ministry_id)
);

CREATE VIEW IF NOT EXISTS v_articles_provenance AS
SELECT
    a.id,
    a.url_hash,
    a.content_hash,
    a.title,
    a.canonical_url,
    a.resolved_url,
    a.original_url,
    a.collector_name,
    s.domain AS source_domain,
    s.name AS source_name,
    a.source_type,
    a.source_country,
    s.perspective_note,
    a.published_at,
    a.text_word_count,
    a.scrape_status,
    a.primary_topic,
    a.fetch_run_id,
    a.parquet_file,
    (SELECT GROUP_CONCAT(au.name, '; ')
     FROM article_authors aa JOIN authors au ON au.id = aa.author_id
     WHERE aa.article_id = a.id) AS authors,
    (SELECT GROUP_CONCAT(ed.name, '; ')
     FROM article_editors ae JOIN editors ed ON ed.id = ae.editor_id
     WHERE ae.article_id = a.id) AS editors,
    (SELECT GROUP_CONCAT(m.code, '; ')
     FROM article_ministries am JOIN ministries m ON m.id = am.ministry_id
     WHERE am.article_id = a.id) AS ministries
FROM articles a
LEFT JOIN sources s ON s.id = a.source_id;
"""


class SQLiteProvenanceDB:
    def __init__(self, db_path: Path = SQLITE_DB_PATH):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=30)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.executescript(SQLITE_SCHEMA)
            for m in SEED_MINISTRIES:
                conn.execute(
                    """
                    INSERT OR IGNORE INTO ministries (code, name, country, official_url)
                    VALUES (?, ?, ?, ?)
                    """,
                    (m["code"], m["name"], m["country"], m["official_url"]),
                )
            conn.commit()

    def get_seen_hashes(self) -> Tuple[set[str], set[str]]:
        with self._connect() as conn:
            url_hashes = {r[0] for r in conn.execute("SELECT url_hash FROM articles WHERE url_hash IS NOT NULL")}
            content_hashes = {r[0] for r in conn.execute("SELECT content_hash FROM articles WHERE content_hash IS NOT NULL")}
        return url_hashes, content_hashes

    def get_domain_counts(self) -> Dict[str, int]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT source_domain, COUNT(*) FROM articles WHERE scrape_status != 'failed' GROUP BY source_domain"
            ).fetchall()
        return {r[0]: int(r[1]) for r in rows if r[0]}

    def upsert_articles(
        self,
        articles: Iterable[Dict[str, Any]],
        run_id: Optional[str] = None,
        parquet_file: Optional[str] = None,
    ) -> Dict[str, int]:
        now = datetime.now(timezone.utc).isoformat()
        inserted = 0
        updated = 0
        skipped_content = 0

        with self._connect() as conn:
            ministry_map = {
                r[1]: r[0] for r in conn.execute("SELECT id, code FROM ministries").fetchall()
            }
            existing_content = {
                r[0]: r[1]
                for r in conn.execute("SELECT content_hash, url_hash FROM articles WHERE content_hash IS NOT NULL")
            }

            for raw in articles:
                rec = normalize_article_record(raw, run_id=run_id)
                uh = rec["url_hash"]
                ch = rec.get("content_hash")
                domain = rec.get("source_domain") or "unknown"

                if ch and ch in existing_content and existing_content[ch] != uh:
                    skipped_content += 1
                    continue

                # 1. Upsert source
                conn.execute(
                    """
                    INSERT INTO sources (domain, name, home_url, source_type, country, perspective_note, created_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(domain) DO UPDATE SET
                        name = COALESCE(excluded.name, sources.name),
                        perspective_note = COALESCE(excluded.perspective_note, sources.perspective_note)
                    """,
                    (
                        domain,
                        rec.get("source_name") or domain,
                        rec.get("source_home_url"),
                        rec.get("source_type") or "mainstream_news",
                        rec.get("source_country"),
                        rec.get("perspective_note"),
                        now,
                    ),
                )
                source_id = conn.execute("SELECT id FROM sources WHERE domain = ?", (domain,)).fetchone()[0]

                # 2. Check existing article by url_hash
                prev = conn.execute("SELECT id, text_word_count FROM articles WHERE url_hash = ?", (uh,)).fetchone()
                if prev is None:
                    cur = conn.execute(
                        """
                        INSERT INTO articles (
                            url_hash, content_hash, original_url, resolved_url, canonical_url,
                            source_id, source_domain, source_type, source_country, collector_name,
                            matched_query, title, published_at, modified_at, text_word_count,
                            scrape_status, primary_topic, regions_json, topics_json,
                            fetch_run_id, parquet_file, provenance_json, created_at, updated_at
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            uh,
                            ch,
                            rec.get("original_url") or "",
                            rec.get("resolved_url"),
                            rec.get("canonical_url"),
                            source_id,
                            domain,
                            rec.get("source_type") or "mainstream_news",
                            rec.get("source_country"),
                            rec.get("collector_name") or "unknown",
                            rec.get("matched_query"),
                            rec.get("title") or "",
                            rec.get("published_at"),
                            rec.get("modified_at"),
                            int(rec.get("text_word_count") or 0),
                            rec.get("scrape_status") or "pending",
                            rec.get("primary_topic"),
                            json.dumps(rec.get("regions") or []),
                            json.dumps(rec.get("topics") or []),
                            rec.get("fetch_run_id") or run_id,
                            parquet_file,
                            rec.get("provenance_json"),
                            now,
                            now,
                        ),
                    )
                    article_id = cur.lastrowid
                    inserted += 1
                else:
                    article_id = prev["id"]
                    if int(rec.get("text_word_count") or 0) > int(prev["text_word_count"] or 0):
                        conn.execute(
                            """
                            UPDATE articles SET
                                content_hash = COALESCE(?, content_hash),
                                resolved_url = COALESCE(?, resolved_url),
                                canonical_url = COALESCE(?, canonical_url),
                                text_word_count = ?,
                                scrape_status = ?,
                                parquet_file = COALESCE(?, parquet_file),
                                provenance_json = COALESCE(?, provenance_json),
                                updated_at = ?
                            WHERE id = ?
                            """,
                            (
                                ch,
                                rec.get("resolved_url"),
                                rec.get("canonical_url"),
                                int(rec.get("text_word_count") or 0),
                                rec.get("scrape_status") or "pending",
                                parquet_file,
                                rec.get("provenance_json"),
                                now,
                                article_id,
                            ),
                        )
                        updated += 1

                if ch:
                    existing_content[ch] = uh

                # 3. Link authors
                for name in rec.get("authors") or []:
                    norm = name.strip().lower()
                    if not norm:
                        continue
                    conn.execute(
                        "INSERT OR IGNORE INTO authors (name, normalized) VALUES (?, ?)",
                        (name.strip()[:200], norm[:200]),
                    )
                    au_id = conn.execute("SELECT id FROM authors WHERE normalized = ?", (norm[:200],)).fetchone()[0]
                    conn.execute(
                        "INSERT OR IGNORE INTO article_authors (article_id, author_id) VALUES (?, ?)",
                        (article_id, au_id),
                    )

                # 4. Link editors
                for name in rec.get("editors") or []:
                    norm = name.strip().lower()
                    if not norm:
                        continue
                    conn.execute(
                        "INSERT OR IGNORE INTO editors (name, normalized) VALUES (?, ?)",
                        (name.strip()[:200], norm[:200]),
                    )
                    ed_id = conn.execute("SELECT id FROM editors WHERE normalized = ?", (norm[:200],)).fetchone()[0]
                    conn.execute(
                        "INSERT OR IGNORE INTO article_editors (article_id, editor_id) VALUES (?, ?)",
                        (article_id, ed_id),
                    )

                # 5. Link ministries
                rel = "issued_by" if rec.get("source_type") == "official_ministry" else "mentioned"
                for code in rec.get("ministries") or []:
                    m_id = ministry_map.get(code)
                    if m_id:
                        conn.execute(
                            "INSERT OR IGNORE INTO article_ministries (article_id, ministry_id, relation) VALUES (?, ?, ?)",
                            (article_id, m_id, rel),
                        )

            conn.commit()
        return {"inserted": inserted, "updated": updated, "skipped_content": skipped_content}

    def sync_from_master_parquet(self, master_path: Optional[Path] = None) -> Dict[str, int]:
        target = master_path or (PARQUET_DIR / "corpus_all.parquet")
        if not target.exists():
            return {"inserted": 0, "updated": 0, "skipped_content": 0}
        rows = pq.read_table(target).to_pylist()
        return self.upsert_articles(rows, parquet_file=str(target))
