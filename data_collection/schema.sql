-- =============================================================================
-- Geopolitical & Defence LLM Corpus — PostgreSQL Schema
-- Designed for:
--   • Full source provenance (writer/author, editor, blogpost, ministry, URL)
--   • Multi-region & multi-topic intelligence (India, Neighbours, EU, USA, etc.)
--   • Small-LLM training (reasoning, multi-perspective, event forecasting,
--     bilateral relationship improvement strategies)
-- Safe idempotent migration: preserves existing tables and rows.
-- =============================================================================

CREATE EXTENSION IF NOT EXISTS pg_trgm;

-- -----------------------------------------------------------------------------
-- 1. Sources (newspapers, official ministries, defence journals, think tanks, blogs)
-- -----------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS sources (
    id                BIGSERIAL PRIMARY KEY,
    domain            TEXT UNIQUE NOT NULL,           -- e.g. 'thehindu.com', 'pib.gov.in', 'warontherocks.com'
    name              TEXT NOT NULL,
    source_type       TEXT DEFAULT 'news',            -- official_ministry | defence_journal | think_tank | blogpost | mainstream_news | research_conference | aggregator
    home_url          TEXT,
    country           TEXT,                           -- e.g. 'India', 'USA', 'EU', 'UK'
    perspective_note  TEXT,                           -- e.g. 'Official GoI release', 'US policy analysis', 'Independent defence blog'
    created_at        TIMESTAMPTZ DEFAULT NOW(),
    updated_at        TIMESTAMPTZ DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_sources_type    ON sources (source_type);
CREATE INDEX IF NOT EXISTS idx_sources_country ON sources (country);

-- -----------------------------------------------------------------------------
-- 2. Authors / Writers / Bloggers
-- -----------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS authors (
    id            BIGSERIAL PRIMARY KEY,
    name          TEXT NOT NULL,
    normalized    TEXT NOT NULL,                      -- lowercased trimmed name for dedup
    profile_url   TEXT,
    affiliation   TEXT,
    role          TEXT DEFAULT 'writer',              -- writer | blogger | analyst | correspondent | official_spokesperson
    created_at    TIMESTAMPTZ DEFAULT NOW(),
    UNIQUE (normalized)
);

-- -----------------------------------------------------------------------------
-- 3. Editors
-- -----------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS editors (
    id            BIGSERIAL PRIMARY KEY,
    name          TEXT NOT NULL,
    normalized    TEXT NOT NULL,
    profile_url   TEXT,
    created_at    TIMESTAMPTZ DEFAULT NOW(),
    UNIQUE (normalized)
);

-- -----------------------------------------------------------------------------
-- 4. Ministries & Official Bodies
-- -----------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS ministries (
    id            BIGSERIAL PRIMARY KEY,
    code          TEXT UNIQUE NOT NULL,               -- e.g. 'IN_MOD', 'IN_MEA', 'US_DOD', 'EU_EEAS', 'NATO'
    name          TEXT NOT NULL,                      -- e.g. 'Ministry of Defence (India)'
    country       TEXT,
    official_url  TEXT,
    created_at    TIMESTAMPTZ DEFAULT NOW()
);

-- -----------------------------------------------------------------------------
-- 5. Fetch Runs (batch execution metadata)
-- -----------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS fetch_runs (
    id                BIGSERIAL PRIMARY KEY,
    run_id            TEXT UNIQUE NOT NULL,
    started_at        TIMESTAMPTZ DEFAULT NOW(),
    finished_at       TIMESTAMPTZ,
    status            TEXT DEFAULT 'running',         -- running | completed | failed
    sources_attempted INT DEFAULT 0,
    articles_found    INT DEFAULT 0,
    articles_new      INT DEFAULT 0,
    articles_updated  INT DEFAULT 0,
    articles_skipped  INT DEFAULT 0,
    config_json       JSONB DEFAULT '{}'
);

-- -----------------------------------------------------------------------------
-- 6. Articles (core corpus with rich provenance)
-- -----------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS articles (
    id                  BIGSERIAL PRIMARY KEY,
    url_hash            CHAR(64) UNIQUE NOT NULL,     -- SHA-256 of canonical/resolved URL
    content_hash        CHAR(64),                     -- SHA-256 of normalized full_text (detects syndication/duplicates)

    -- Traceability & URLs
    original_url        TEXT NOT NULL,                -- URL from RSS/API (may be Google News redirect)
    resolved_url        TEXT,                         -- Final publisher URL after redirect decoding
    canonical_url       TEXT,                         -- <link rel="canonical"> from HTML
    source_id           BIGINT REFERENCES sources(id) ON DELETE SET NULL,
    collector_name      TEXT NOT NULL,                -- gdelt | google_news_rss | rss_feed | maritime_executive | guardian_api | newsdata_api
    source_name         TEXT,                         -- Publisher display name
    source_type         TEXT DEFAULT 'news',          -- official_ministry | defence_journal | think_tank | blogpost | mainstream_news | research_conference
    section_name        TEXT,                         -- e.g. 'world', 'defence', 'opinion', 'blog'

    -- Core Content
    title               TEXT NOT NULL,
    description         TEXT,                         -- RSS snippet / meta description / trailText
    full_text           TEXT,                         -- Clean extracted body (markdown/plain)
    text_word_count     INT DEFAULT 0,
    language            TEXT DEFAULT 'en',

    -- Inline Provenance (fast queries without joins; full normalized links in junction tables)
    author_raw          TEXT,                         -- Raw byline string from page/feed
    editor_raw          TEXT,                         -- Raw editor string from JSON-LD/meta
    ministries          TEXT[] DEFAULT '{}',          -- Array of ministry codes e.g. {'IN_MOD','IN_MEA'}

    -- Taxonomy for Reasoning, Forecasting & Multi-Perspective LLM Training
    regions             TEXT[] DEFAULT '{}',          -- INDIA | NEIGHBOURS | EU | USA | INDO_PACIFIC | MIDDLE_EAST | EURASIA | GLOBAL
    countries           TEXT[] DEFAULT '{}',          -- Specific countries mentioned
    bilateral_pairs     TEXT[] DEFAULT '{}',          -- e.g. {'India-USA', 'India-China', 'EU-India'}
    topics              TEXT[] DEFAULT '{}',          -- ARMY | NAVY | AIR_FORCE | BORDER_TECH | MISSILE | UAV | AEROSPACE | TECH_SHARING | BUSINESS_INVESTMENT | RESEARCH_CONFERENCE | GEOPOLITICS | BILATERAL | MARITIME
    primary_topic       TEXT DEFAULT 'GEOPOLITICS',
    sentiment           TEXT,                         -- optional from API (e.g. NewsData)
    keywords            TEXT[] DEFAULT '{}',

    -- Timestamps
    published_at        TIMESTAMPTZ,
    modified_at         TIMESTAMPTZ,
    fetched_at          TIMESTAMPTZ DEFAULT NOW(),
    last_crawled_at     TIMESTAMPTZ,

    -- Pipeline & Archival State
    scrape_status       TEXT DEFAULT 'pending',       -- pending | success | fallback_snippet | cached_fulltext | failed
    http_status         INT,
    matched_query       TEXT,
    thumbnail_url       TEXT,
    provenance_json     JSONB DEFAULT '{}',           -- JSON-LD, OpenGraph, Dublin Core, RSS extras, contributor tags
    raw_payload_json    JSONB DEFAULT '{}',           -- Original unmodified API/RSS record for re-parsing
    fetch_run_id        TEXT
);

CREATE INDEX IF NOT EXISTS idx_articles_url_hash       ON articles (url_hash);
CREATE INDEX IF NOT EXISTS idx_articles_content_hash   ON articles (content_hash);
CREATE INDEX IF NOT EXISTS idx_articles_published_at   ON articles (published_at DESC);
CREATE INDEX IF NOT EXISTS idx_articles_source_id      ON articles (source_id);
CREATE INDEX IF NOT EXISTS idx_articles_collector      ON articles (collector_name, published_at DESC);
CREATE INDEX IF NOT EXISTS idx_articles_primary_topic  ON articles (primary_topic);
CREATE INDEX IF NOT EXISTS idx_articles_scrape_status  ON articles (scrape_status);
CREATE INDEX IF NOT EXISTS idx_articles_regions_gin    ON articles USING GIN (regions);
CREATE INDEX IF NOT EXISTS idx_articles_countries_gin  ON articles USING GIN (countries);
CREATE INDEX IF NOT EXISTS idx_articles_bilateral_gin  ON articles USING GIN (bilateral_pairs);
CREATE INDEX IF NOT EXISTS idx_articles_topics_gin     ON articles USING GIN (topics);
CREATE INDEX IF NOT EXISTS idx_articles_ministries_gin ON articles USING GIN (ministries);
CREATE INDEX IF NOT EXISTS idx_articles_title_trgm     ON articles USING GIN (title gin_trgm_ops);

-- -----------------------------------------------------------------------------
-- 7. Provenance Junction Tables
-- -----------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS article_authors (
    article_id  BIGINT REFERENCES articles(id) ON DELETE CASCADE,
    author_id   BIGINT REFERENCES authors(id)  ON DELETE CASCADE,
    PRIMARY KEY (article_id, author_id)
);

CREATE TABLE IF NOT EXISTS article_editors (
    article_id  BIGINT REFERENCES articles(id) ON DELETE CASCADE,
    editor_id   BIGINT REFERENCES editors(id)  ON DELETE CASCADE,
    PRIMARY KEY (article_id, editor_id)
);

CREATE TABLE IF NOT EXISTS article_ministries (
    article_id   BIGINT REFERENCES articles(id)   ON DELETE CASCADE,
    ministry_id  BIGINT REFERENCES ministries(id) ON DELETE CASCADE,
    relation     TEXT DEFAULT 'mentioned',            -- issued_by | mentioned
    PRIMARY KEY (article_id, ministry_id)
);

-- -----------------------------------------------------------------------------
-- 8. Fetch Logs (per-collector / per-query observability)
-- -----------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS fetch_logs (
    id                BIGSERIAL PRIMARY KEY,
    run_id            TEXT NOT NULL,
    collector_name    TEXT NOT NULL,
    query_or_feed     TEXT,
    articles_found    INT DEFAULT 0,
    duration_secs     FLOAT DEFAULT 0.0,
    status            TEXT DEFAULT 'success',
    error_msg         TEXT,
    created_at        TIMESTAMPTZ DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_fetch_logs_run ON fetch_logs (run_id);

-- -----------------------------------------------------------------------------
-- 9. Convenience View: Full Provenance Export for Small-LLM Training
-- -----------------------------------------------------------------------------
CREATE OR REPLACE VIEW v_articles_provenance AS
SELECT
    a.id,
    a.title,
    a.description,
    a.full_text,
    a.text_word_count,
    a.published_at,
    a.modified_at,
    a.original_url,
    a.resolved_url,
    a.canonical_url,
    s.name              AS source_display_name,
    s.domain            AS source_domain,
    a.source_type,
    s.country           AS source_country,
    s.perspective_note,
    a.collector_name,
    COALESCE(
        (SELECT array_agg(au.name ORDER BY au.name)
         FROM article_authors aa JOIN authors au ON au.id = aa.author_id
         WHERE aa.article_id = a.id),
        CASE WHEN a.author_raw IS NOT NULL AND a.author_raw <> '' THEN ARRAY[a.author_raw] ELSE '{}' END
    ) AS authors,
    COALESCE(
        (SELECT array_agg(ed.name ORDER BY ed.name)
         FROM article_editors ae JOIN editors ed ON ed.id = ae.editor_id
         WHERE ae.article_id = a.id),
        CASE WHEN a.editor_raw IS NOT NULL AND a.editor_raw <> '' THEN ARRAY[a.editor_raw] ELSE '{}' END
    ) AS editors,
    a.ministries,
    a.regions,
    a.countries,
    a.bilateral_pairs,
    a.topics,
    a.primary_topic,
    a.language,
    a.scrape_status
FROM articles a
LEFT JOIN sources s ON s.id = a.source_id;
