# LLMs_from_scratch — Geopolitical & Defence Corpus Collector

Multi-threaded data collection pipeline feeding a local PostgreSQL corpus (`geopol_llm_corpus`, default password `123`) designed for training small LLMs on:
- Strategic **reasoning & thinking**
- **Multi-perspective** geopolitical framing (comparing official ministries, think tanks, journals, and blogs across India, Neighbours, EU/NATO, USA)
- **Event forecasting** & temporal sequences
- **Bilateral relationship improvement** strategies

## Quick Start (using `CUDA_ENV`)

```powershell
# 1. Activate CUDA_ENV
D:\CUDA_ENV\CUDA_ENV\Scripts\Activate.ps1
cd D:\CUDA_ENV\LLMs_from_scratch

# 2. (Optional) copy .env.example to .env and add THE_GUARDIAN_API / NEWS_DATA_API if desired
copy .env.example .env

# 3. Initialize PostgreSQL database & schema (requires local PostgreSQL running)
python -m data_collection.init_db

# 4. Run multi-threaded collector with tqdm progress bars
python -m data_collection.run_collector

# Example: fast targeted run (free RSS + Google News only, cap at 50 articles)
python -m data_collection.run_collector --sources rss,gnews --max-articles 50

# 5. If PostgreSQL was offline during collection, sync staged JSONL files later
python -m data_collection.sync_staged_to_pg

# 6. Export provenance-tagged JSONL for LLM training
python -m data_collection.export_for_llm --min-words 80
```

## Provenance Strategy (Tracing back to Writer, Editor, Blogpost, Ministry)

Every article is stored with normalized relational tables so you can always trace back to who wrote, edited, published, or issued it:
- `sources` — domain, publisher name, `source_type` (`official_ministry`, `defence_journal`, `think_tank`, `blogpost`, `mainstream_news`), `country`, and `perspective_note`.
- `authors` + `article_authors` — extracted from RSS `dc:creator`/Atom `<author>`, Guardian `contributor` tags, JSON-LD `author`, `<meta name="author">`, and `<a rel="author">`.
- `editors` + `article_editors` — extracted from JSON-LD `editor` and `<meta name="editor">` / `dc.contributor` where published.
- `ministries` + `article_ministries` — linked to seeded official bodies (`IN_MOD`, `IN_MEA`, `IN_MHA`, `IN_DRDO`, `IN_ISRO`, `IN_PIB`, `US_DOD`, `US_STATE`, `US_DARPA`, `EU_EEAS`, `NATO`, `UK_MOD`, `FR_MOD`, `CN_MND`, `PK_MOD`, `RU_MOD`, `IL_MOD`, `JP_MOD`, `AU_MOD`) with `relation` (`issued_by` vs `mentioned`).
- `articles` — stores `original_url`, `resolved_url`, `canonical_url`, `url_hash`, `content_hash` (for syndication dedup), `full_text` (markdown), `provenance_json` (JSON-LD/OpenGraph/meta snapshot), and `raw_payload_json` (original RSS/API payload for re-parsing).
- `v_articles_provenance` — ready-to-export SQL view joining articles, sources, authors, and editors.

## Sources & Coverage

| Collector | API Key? | Coverage |
| :--- | :--- | :--- |
| **Google News RSS** | No (Free) | 14 query packs across India (`en-IN`), USA (`en-US`), UK/EU (`en-GB`): Army/Border Tech, Navy/IAF, Missiles, UAVs, Aerospace, Tech Sharing, Business/Investment, China/Pakistan/South Asia, EU/NATO, USA Bilateral, Research/Conferences, Think-Tank Blogs |
| **GDELT 2.0 Doc API** | No (Free) | 4 multi-region & multi-topic packs |
| **Direct RSS/Atom Feeds** | No (Free) | 17 feeds: US DoD, NATO, PIB India, Defense News, Breaking Defense, Defense One, SpaceNews, The Aviationist, The War Zone, War on the Rocks, The Diplomat, ORF, RUSI, gCaptain, Splash247, ET Defence, Livefist |
| **The Maritime Executive** | No (Free) | Targeted search scraper (`India`, `Indian Navy`, `maritime security`, `geopolitics`, `European Union`) |
| **The Guardian API** | Optional (`THE_GUARDIAN_API`) | Full body text + contributor & keyword tags |
| **NewsData.io API** | Optional (`NEWS_DATA_API`) | Real-time Indian defence news + sentiment |
