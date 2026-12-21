"""
Central configuration for the Geopolitical & Defence LLM Data Collector.
Covers:
  - India & neighbouring countries
  - EU / NATO / Europe
  - USA
  - Bilateral relations & global partners
  - Research, conferences, geopolitics, Army, business, investment,
    border technology, missiles, UAVs, aerospace, and technology sharing.
"""
import os
from pathlib import Path
from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = BASE_DIR.parent
DATA_DIR = PROJECT_ROOT / "data"
STAGING_DIR = DATA_DIR / "staged"
PARQUET_DIR = DATA_DIR / "parquet"
EXPORTS_DIR = DATA_DIR / "exports"
SQLITE_DB_PATH = DATA_DIR / "corpus_provenance.db"

for _d in (DATA_DIR, STAGING_DIR, PARQUET_DIR, PARQUET_DIR / "runs", EXPORTS_DIR):
    _d.mkdir(parents=True, exist_ok=True)

# Load .env from LLMs_from_scratch first, and also check sibling Defence_News_Agent/.env
load_dotenv(PROJECT_ROOT / ".env", override=False)
_sibling_env = PROJECT_ROOT.parent / "Defence_News_Agent" / ".env"
if _sibling_env.exists():
    load_dotenv(_sibling_env, override=False)

# ── PostgreSQL (local default password: 123) ──────────────────────────────────
PG_HOST = os.getenv("POSTGRES_HOST", "localhost")
PG_PORT = int(os.getenv("POSTGRES_PORT", "5432"))
PG_USER = os.getenv("POSTGRES_USER", "postgres")
PG_PASSWORD = os.getenv("POSTGRES_PASSWORD", "123")
PG_DB = os.getenv("POSTGRES_DB", "geopol_llm_corpus")

# ── Optional API Keys (free tiers; collectors gracefully skip if missing) ─────
THE_GUARDIAN_API = os.getenv("THE_GUARDIAN_API", "").strip().strip('"').strip("'")
NEWS_DATA_API = os.getenv("NEWS_DATA_API", "").strip().strip('"').strip("'")
TAVILY_API_KEY = os.getenv("TAVILY_API_KEY", "").strip().strip('"').strip("'")
EXA_API_KEY = os.getenv("EXA_API_KEY", "").strip().strip('"').strip("'")
HF_TOKEN = os.getenv("HF_TOKEN", "").strip().strip('"').strip("'")
if HF_TOKEN:
    os.environ["HF_TOKEN"] = HF_TOKEN

# ── Concurrency & HTTP Settings ───────────────────────────────────────────────
DISCOVERY_WORKERS = int(os.getenv("DISCOVERY_WORKERS", "8"))
CRAWL_WORKERS = int(os.getenv("CRAWL_WORKERS", "12"))
REQUEST_TIMEOUT = int(os.getenv("REQUEST_TIMEOUT", "20"))
PER_HOST_MIN_INTERVAL = float(os.getenv("PER_HOST_MIN_INTERVAL", "0.35"))

USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
    "AppleWebKit/537.36 (KHTML, like Gecko) "
    "Chrome/126.0.0.0 Safari/537.36"
)

# ── Google News RSS Query Packs (FREE, NO API KEY) ────────────────────────────
# Each tuple: (pack_name, query, hl, gl, ceid)
GOOGLE_NEWS_QUERY_PACKS = [
    # 1. India Armed Forces & Border Technology
    (
        "india_army_border",
        '("Indian Army" OR "BSF" OR "ITBP" OR "smart border" OR "border surveillance" OR "LAC" OR "LoC" OR "Eastern Ladakh") when:14d',
        "en-IN", "IN", "IN:en",
    ),
    (
        "india_navy_airforce",
        '("Indian Navy" OR "Indian Air Force" OR "IAF" OR "Coast Guard" OR "INS" OR "Tejas" OR "Rafale") when:14d',
        "en-IN", "IN", "IN:en",
    ),
    # 2. Missiles, UAVs, Aerospace & Tech Sharing
    (
        "missiles_hypersonic",
        '("BrahMos" OR "Agni" OR "Prithvi" OR "Akash missile" OR "hypersonic missile" OR "ballistic missile" OR "cruise missile" OR "air defence" OR "S-400" OR "Iron Dome") when:14d',
        "en-IN", "IN", "IN:en",
    ),
    (
        "uav_drones_autonomous",
        '("UAV" OR "military drone" OR "loitering munition" OR "counter-drone" OR "swarm drone" OR "MQ-9B" OR "autonomous weapon") (India OR US OR EU OR China OR Pakistan OR NATO) when:14d',
        "en-IN", "IN", "IN:en",
    ),
    (
        "aerospace_space_defence",
        '("aerospace defence" OR "fighter jet" OR "jet engine" OR "ISRO defence" OR "military satellite" OR "AMCA" OR "stealth aircraft" OR "Space Force") when:14d',
        "en-IN", "IN", "IN:en",
    ),
    (
        "tech_sharing_tot",
        '("technology transfer" OR "co-development" OR "iCET" OR "defence technology sharing" OR "semiconductor defence" OR "AI defence" OR "quantum defence") (India OR USA OR EU OR France OR Israel OR Japan) when:30d',
        "en-US", "US", "US:en",
    ),
    # 3. Business, Investment, Startups & Procurement
    (
        "defence_business_investment",
        '("defence investment" OR "defence export" OR "defence contract" OR "defence budget" OR "defence corridor" OR "iDEX" OR "FDI defence" OR "Tata Advanced Systems" OR "L&T Defence" OR "Bharat Forge" OR "Adani Defence" OR "HAL" OR "BEL") when:14d',
        "en-IN", "IN", "IN:en",
    ),
    # 4. India & Neighbouring Countries
    (
        "india_china_pakistan",
        '("India China" OR "India Pakistan" OR "PLA border" OR "CPEC" OR "Pakistan military" OR "China military") (defence OR border OR missile OR Navy OR diplomacy OR talks) when:14d',
        "en-IN", "IN", "IN:en",
    ),
    (
        "india_south_asia_neighbours",
        '(India AND (Bangladesh OR "Sri Lanka" OR Nepal OR Bhutan OR Myanmar OR Maldives OR Afghanistan)) (defence OR military OR border OR bilateral OR security OR port OR diplomacy) when:30d',
        "en-IN", "IN", "IN:en",
    ),
    # 5. EU, NATO & USA Bilateral / Strategic
    (
        "eu_nato_defence",
        '("European Union" OR "EU defence" OR "NATO" OR "France India" OR "Germany India" OR "UK India") (defence OR military OR missile OR aerospace OR "technology sharing" OR bilateral OR summit) when:14d',
        "en-GB", "GB", "GB:en",
    ),
    (
        "usa_bilateral_defence",
        '("Pentagon" OR "US Department of Defense" OR "US-India" OR "QUAD" OR "AUKUS" OR "Indo-Pacific") (defence OR missile OR UAV OR bilateral OR exercise OR treaty OR "technology transfer") when:14d',
        "en-US", "US", "US:en",
    ),
    (
        "other_bilateral_partners",
        '(India AND (Russia OR Israel OR Japan OR Australia OR "South Korea" OR UAE OR "Saudi Arabia" OR ASEAN OR Vietnam)) (defence OR bilateral OR summit OR "arms deal" OR exercise OR "tech sharing") when:30d',
        "en-IN", "IN", "IN:en",
    ),
    # 6. Research, Conferences, Summits, Think Tanks & Policy Blogs
    (
        "conferences_research_geopolitics",
        '("Raisina Dialogue" OR "Shangri-La Dialogue" OR "Munich Security Conference" OR "Aero India" OR "DefExpo" OR "defence conference" OR "geopolitical summit" OR "think tank" OR "strategic dialogue") (India OR EU OR USA OR NATO OR Indo-Pacific) when:30d',
        "en-US", "US", "US:en",
    ),
    (
        "defence_research_policy_blogs",
        '("defence research" OR "military modernization" OR "strategic analysis" OR "border technology" OR "foreign policy" OR "bilateral relations") (DRDO OR DARPA OR SIPRI OR CSIS OR ORF OR IDSA OR RUSI OR "Carnegie") when:30d',
        "en-US", "US", "US:en",
    ),
]

# ── GDELT 2.0 Doc API Query Packs (FREE, NO API KEY) ─────────────────────────
# Note: GDELT requires parentheses around OR clauses and prefers concise queries.
GDELT_QUERY_PACKS = [
    (
        "gdelt_india_defence",
        '(India OR Indian) (defence OR defense OR military OR army OR navy OR "air force" OR DRDO OR missile OR UAV OR drone)',
    ),
    (
        "gdelt_india_neighbours",
        '(India OR Pakistan OR China OR Bangladesh OR "Sri Lanka" OR Myanmar OR Maldives) (border OR military OR defence OR missile OR bilateral OR diplomacy)',
    ),
    (
        "gdelt_eu_usa_bilateral",
        '("European Union" OR NATO OR Pentagon OR "United States") (India OR "Indo-Pacific" OR bilateral) (defence OR defense OR aerospace OR missile OR "technology transfer")',
    ),
    (
        "gdelt_tech_investment_summit",
        '(defence OR defense OR aerospace) (drone OR UAV OR hypersonic OR "border technology" OR investment OR export OR conference OR summit OR "tech sharing")',
    ),
]

# ── Direct RSS Feeds: Official Ministries, Defence Journals, Think Tanks, Blogs
RSS_FEEDS = [
    # Official Government & Ministries
    {
        "name": "US Department of Defense News",
        "url": "https://www.defense.gov/DesktopModules/ArticleCS/RSS.ashx?ContentType=1&Site=945&max=25",
        "domain": "defense.gov",
        "source_type": "official_ministry",
        "country": "USA",
        "perspective_note": "Official US Department of Defense releases and policy announcements",
    },
    {
        "name": "NATO News",
        "url": "https://www.nato.int/cps/en/natohq/news_rss.xml",
        "domain": "nato.int",
        "source_type": "official_ministry",
        "country": "EU/NATO",
        "perspective_note": "Official NATO press releases, summits, and alliance statements",
    },
    {
        "name": "Press Information Bureau India (Defence)",
        "url": "https://pib.gov.in/RssMain.aspx?ModId=6&Lang=1&Regid=3",
        "domain": "pib.gov.in",
        "source_type": "official_ministry",
        "country": "India",
        "perspective_note": "Official Government of India / Ministry of Defence press releases",
    },
    # Defence & Aerospace Journals
    {
        "name": "Defense News",
        "url": "https://www.defensenews.com/arc/outboundfeeds/rss/?outputType=xml",
        "domain": "defensenews.com",
        "source_type": "defence_journal",
        "country": "USA",
        "perspective_note": "Global defence industry, budgets, missiles, UAVs, and procurement journalism",
    },
    {
        "name": "Breaking Defense",
        "url": "https://breakingdefense.com/feed/",
        "domain": "breakingdefense.com",
        "source_type": "defence_journal",
        "country": "USA",
        "perspective_note": "Defence policy, Pentagon, aerospace, and allied tech sharing analysis",
    },
    {
        "name": "Defense One",
        "url": "https://www.defenseone.com/rss/all/",
        "domain": "defenseone.com",
        "source_type": "defence_journal",
        "country": "USA",
        "perspective_note": "US national security, geopolitics, AI/UAV defence tech, and strategy",
    },
    {
        "name": "SpaceNews",
        "url": "https://spacenews.com/feed/",
        "domain": "spacenews.com",
        "source_type": "defence_journal",
        "country": "USA",
        "perspective_note": "Aerospace, military satellites, launch vehicles, and space defence",
    },
    {
        "name": "The Aviationist",
        "url": "https://theaviationist.com/feed/",
        "domain": "theaviationist.com",
        "source_type": "blogpost",
        "country": "EU/Italy",
        "perspective_note": "Specialist military aviation, fighter jets, and aerospace blog",
    },
    {
        "name": "The War Zone",
        "url": "https://www.twz.com/feed",
        "domain": "twz.com",
        "source_type": "defence_journal",
        "country": "USA",
        "perspective_note": "Deep technical analysis of missiles, UAVs, aircraft, naval systems, and conflicts",
    },
    # Geopolitics, Think Tanks & Policy Blogs
    {
        "name": "War on the Rocks",
        "url": "https://warontherocks.com/feed/",
        "domain": "warontherocks.com",
        "source_type": "think_tank",
        "country": "USA",
        "perspective_note": "Expert essays on strategy, geopolitics, defence modernization, and alliances",
    },
    {
        "name": "The Diplomat",
        "url": "https://thediplomat.com/feed/",
        "domain": "thediplomat.com",
        "source_type": "think_tank",
        "country": "Indo-Pacific",
        "perspective_note": "Asia-Pacific, India, China, Pakistan, and regional bilateral geopolitics",
    },
    {
        "name": "ORF (Observer Research Foundation)",
        "url": "https://www.orfonline.org/rss/rss.xml",
        "domain": "orfonline.org",
        "source_type": "think_tank",
        "country": "India",
        "perspective_note": "Indian strategic think tank covering geopolitics, Raisina Dialogue, defence & trade",
    },
    {
        "name": "RUSI (Royal United Services Institute)",
        "url": "https://www.rusi.org/rss/all",
        "domain": "rusi.org",
        "source_type": "think_tank",
        "country": "UK",
        "perspective_note": "UK defence and security think tank research & commentary",
    },
    # Maritime Security
    {
        "name": "gCaptain",
        "url": "https://gcaptain.com/feed/",
        "domain": "gcaptain.com",
        "source_type": "defence_journal",
        "country": "USA",
        "perspective_note": "Maritime security, shipping lanes, naval operations, and trade",
    },
    {
        "name": "Splash247",
        "url": "https://splash247.com/feed/",
        "domain": "splash247.com",
        "source_type": "defence_journal",
        "country": "Global",
        "perspective_note": "Global maritime trade, ports, sanctions, and geopolitics",
    },
    # Indian Defence & Business
    {
        "name": "Economic Times Defence",
        "url": "https://economictimes.indiatimes.com/news/defence/rssfeeds/66402348.cms",
        "domain": "economictimes.indiatimes.com",
        "source_type": "mainstream_news",
        "country": "India",
        "perspective_note": "Indian defence industry, procurement, startups, budgets, and policy",
    },
    {
        "name": "Livefist Defence",
        "url": "https://www.livefistdefence.com/feed/",
        "domain": "livefistdefence.com",
        "source_type": "blogpost",
        "country": "India",
        "perspective_note": "Independent Indian military, aerospace, UAV, and DRDO specialist blog",
    },
    # International Geopolitics & Broadcasters
    {
        "name": "France 24 (English)",
        "url": "https://www.france24.com/en/rss",
        "domain": "france24.com",
        "source_type": "mainstream_news",
        "country": "France",
        "perspective_note": "French & European international news and geopolitics",
    },
    {
        "name": "Deutsche Welle (DW)",
        "url": "https://rss.dw.com/rdf/rss-en-all",
        "domain": "dw.com",
        "source_type": "mainstream_news",
        "country": "Germany",
        "perspective_note": "German & European international news and foreign policy",
    },
    {
        "name": "Al Jazeera English",
        "url": "https://www.aljazeera.com/xml/rss/all.xml",
        "domain": "aljazeera.com",
        "source_type": "mainstream_news",
        "country": "Middle East/Qatar",
        "perspective_note": "Middle East and Global South geopolitical reporting",
    },
    {
        "name": "Euronews",
        "url": "https://www.euronews.com/rss",
        "domain": "euronews.com",
        "source_type": "mainstream_news",
        "country": "EU",
        "perspective_note": "Pan-European news, EU policy, and international affairs",
    },
    {
        "name": "BBC World News",
        "url": "https://feeds.bbci.co.uk/news/world/rss.xml",
        "domain": "bbc.com",
        "source_type": "mainstream_news",
        "country": "UK",
        "perspective_note": "UK international news and geopolitical reporting",
    },
    {
        "name": "Council on Foreign Relations (CFR)",
        "url": "https://www.cfr.org/feed",
        "domain": "cfr.org",
        "source_type": "think_tank",
        "country": "USA",
        "perspective_note": "US foreign policy think tank analysis and briefs",
    },
]

# ── Seed Ministries & Official Bodies ─────────────────────────────────────────
SEED_MINISTRIES = [
    {"code": "IN_MOD",   "name": "Ministry of Defence (India)", "country": "India", "official_url": "https://www.mod.gov.in", "patterns": ["ministry of defence", "indian mod", "raksha mantri", "rajnath singh", "mod india", "dap 2020"]},
    {"code": "IN_MEA",   "name": "Ministry of External Affairs (India)", "country": "India", "official_url": "https://www.mea.gov.in", "patterns": ["ministry of external affairs", "jaishankar", "foreign secretary", "mea india"]},
    {"code": "IN_MHA",   "name": "Ministry of Home Affairs (India)", "country": "India", "official_url": "https://www.mha.gov.in", "patterns": ["ministry of home affairs", "amit shah", "bsf", "itbp", "ssb", "assam rifles", "border management"]},
    {"code": "IN_DRDO",  "name": "DRDO (India)", "country": "India", "official_url": "https://www.drdo.gov.in", "patterns": ["drdo", "defence research and development organisation"]},
    {"code": "IN_ISRO",  "name": "ISRO (India)", "country": "India", "official_url": "https://www.isro.gov.in", "patterns": ["isro", "indian space research organisation"]},
    {"code": "IN_PIB",   "name": "Press Information Bureau (India)", "country": "India", "official_url": "https://pib.gov.in", "patterns": ["press information bureau", "pib.gov.in", "pib india"]},
    {"code": "US_DOD",   "name": "US Department of Defense (Pentagon)", "country": "USA", "official_url": "https://www.defense.gov", "patterns": ["pentagon", "department of defense", "u.s. dod", "us dod", "defense secretary", "dsca"]},
    {"code": "US_STATE", "name": "US Department of State", "country": "USA", "official_url": "https://www.state.gov", "patterns": ["state department", "u.s. department of state", "secretary of state", "foggy bottom"]},
    {"code": "US_DARPA", "name": "DARPA (USA)", "country": "USA", "official_url": "https://www.darpa.mil", "patterns": ["darpa"]},
    {"code": "EU_EEAS",  "name": "European External Action Service (EU)", "country": "EU", "official_url": "https://www.eeas.europa.eu", "patterns": ["eeas", "european external action service", "european defence agency", "eda", "european commission"]},
    {"code": "NATO",     "name": "North Atlantic Treaty Organization", "country": "EU/NATO", "official_url": "https://www.nato.int", "patterns": ["nato", "north atlantic treaty"]},
    {"code": "UK_MOD",   "name": "Ministry of Defence (UK)", "country": "UK", "official_url": "https://www.gov.uk/government/organisations/ministry-of-defence", "patterns": ["uk ministry of defence", "british mod", "royal navy", "royal air force"]},
    {"code": "FR_MOD",   "name": "Ministry of the Armed Forces (France)", "country": "France", "official_url": "https://www.defense.gouv.fr", "patterns": ["french armed forces", "ministry of the armed forces", "dga france"]},
    {"code": "CN_MND",   "name": "Ministry of National Defense (China)", "country": "China", "official_url": "http://eng.mod.gov.cn", "patterns": ["pla", "people's liberation army", "chinese defense ministry", "chinese foreign ministry", "cmc china"]},
    {"code": "PK_MOD",   "name": "Ministry of Defence (Pakistan)", "country": "Pakistan", "official_url": "https://www.mod.gov.pk", "patterns": ["ispr", "pakistan army", "pakistan ministry of defence", "pakistan air force", "pakistan navy"]},
    {"code": "RU_MOD",   "name": "Ministry of Defence (Russia)", "country": "Russia", "official_url": "https://eng.mil.ru", "patterns": ["russian ministry of defence", "kremlin", "rosexport", "rosoboronexport"]},
    {"code": "IL_MOD",   "name": "Ministry of Defense (Israel)", "country": "Israel", "official_url": "https://english.mod.gov.il", "patterns": ["israel ministry of defense", "idf", "rafael advanced", "elbit systems", "iai israel"]},
    {"code": "JP_MOD",   "name": "Ministry of Defense (Japan)", "country": "Japan", "official_url": "https://www.mod.go.jp/en/", "patterns": ["japan ministry of defense", "jsdf", "self-defense forces"]},
    {"code": "AU_MOD",   "name": "Department of Defence (Australia)", "country": "Australia", "official_url": "https://www.defence.gov.au", "patterns": ["australian defence force", "adf", "department of defence australia"]},
]
