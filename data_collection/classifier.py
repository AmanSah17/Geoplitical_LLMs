"""
Rule-based multi-label taxonomy & provenance classifier.
Uses compiled word-boundary regexes so short tokens (e.g. 'port', 'lac', 'loc',
'ew', 'ins', 'pla') never false-match inside unrelated words ('report', 'place',
'new', 'remains', 'plan').

Extracts:
  - regions (INDIA, NEIGHBOURS, EU, USA, INDO_PACIFIC, MIDDLE_EAST, EURASIA, GLOBAL)
  - countries
  - bilateral_pairs (e.g. 'India-USA', 'India-China', 'EU-India')
  - topics (ARMY, NAVY, AIR_FORCE, MARITIME, BORDER_TECH, MISSILE, UAV,
            AEROSPACE, TECH_SHARING, BUSINESS_INVESTMENT,
            RESEARCH_CONFERENCE, GEOPOLITICS, BILATERAL, CYBER_SPACE)
  - ministries (codes matching config.SEED_MINISTRIES)
"""
import re
from itertools import combinations
from typing import Dict, List, Pattern

from data_collection.config import SEED_MINISTRIES


def _compile_patterns(items: List[str]) -> List[Pattern]:
    compiled = []
    for raw in items:
        term = raw.strip().lower()
        if not term:
            continue
        escaped = re.escape(term)
        compiled.append(re.compile(rf"(?<!\w){escaped}(?!\w)", re.IGNORECASE))
    return compiled


COUNTRY_PATTERNS: Dict[str, List[str]] = {
    "India":        ["india", "indian", "new delhi", "bharat", "modi", "rajnath", "jaishankar"],
    "China":        ["china", "chinese", "beijing", "pla", "xi jinping"],
    "Pakistan":     ["pakistan", "pakistani", "islamabad", "ispr", "rawalpindi"],
    "Bangladesh":   ["bangladesh", "dhaka"],
    "Sri Lanka":    ["sri lanka", "colombo"],
    "Nepal":        ["nepal", "kathmandu"],
    "Bhutan":       ["bhutan", "thimphu"],
    "Myanmar":      ["myanmar", "burma", "naypyidaw"],
    "Maldives":     ["maldives", "male"],
    "Afghanistan":  ["afghanistan", "kabul", "taliban"],
    "USA":          ["united states", "u.s.", "us army", "us navy", "pentagon", "washington", "white house", "us-india", "american"],
    "EU":           ["european union", "eu defence", "brussels", "european commission", "eurozone"],
    "NATO":         ["nato", "north atlantic treaty"],
    "UK":           ["united kingdom", "britain", "british", "london", "royal navy"],
    "France":       ["france", "french", "paris", "macron", "dassault", "rafale"],
    "Germany":      ["germany", "german", "berlin", "bundeswehr"],
    "Italy":        ["italy", "italian", "rome", "leonardo"],
    "Russia":       ["russia", "russian", "moscow", "kremlin", "putin"],
    "Ukraine":      ["ukraine", "ukrainian", "kyiv"],
    "Israel":       ["israel", "israeli", "idf", "tel aviv", "netanyahu", "elbit", "rafael advanced"],
    "Japan":        ["japan", "japanese", "tokyo", "jsdf"],
    "Australia":    ["australia", "australian", "canberra", "aukus"],
    "South Korea":  ["south korea", "seoul", "hanwha", "kf-21"],
    "UAE":          ["uae", "united arab emirates", "abu dhabi", "dubai"],
    "Saudi Arabia": ["saudi arabia", "riyadh"],
    "Iran":         ["iran", "iranian", "tehran"],
    "Taiwan":       ["taiwan", "taipei"],
    "Vietnam":      ["vietnam", "hanoi"],
    "Philippines":  ["philippines", "manila"],
    "Indonesia":    ["indonesia", "jakarta"],
}

NEIGHBOURS = {"China", "Pakistan", "Bangladesh", "Sri Lanka", "Nepal", "Bhutan", "Myanmar", "Maldives", "Afghanistan"}
EU_EUROPE = {"EU", "NATO", "UK", "France", "Germany", "Italy", "Ukraine"}
INDO_PACIFIC = {"Japan", "Australia", "South Korea", "Taiwan", "Vietnam", "Philippines", "Indonesia"}
MIDDLE_EAST = {"Israel", "UAE", "Saudi Arabia", "Iran"}

TOPIC_PATTERNS: Dict[str, List[str]] = {
    "ARMY": [
        "indian army", "army", "infantry", "artillery", "armoured", "battalion",
        "brigade", "troops", "soldiers", "tank", "t-90", "zorawar", "howitzer", "corps",
    ],
    "NAVY": [
        "navy", "naval", "warship", "submarine", "destroyer", "frigate", "corvette",
        "aircraft carrier", "ins vikrant", "ins vikramaditya", "ssn", "ssbn", "torpedo", "fleet",
    ],
    "AIR_FORCE": [
        "air force", "iaf", "fighter jet", "combat aircraft", "tejas", "rafale",
        "sukhoi", "su-30", "f-35", "f-16", "c295", "amca", "squadron", "bomber",
    ],
    "MARITIME": [
        "maritime", "piracy", "shipping lane", "red sea", "gulf of aden", "indian ocean",
        "arabian sea", "bay of bengal", "strait of hormuz", "south china sea",
        "naval port", "seaport", "coast guard", "vessel", "tanker",
    ],
    "BORDER_TECH": [
        "border technology", "smart border", "border surveillance", "border security",
        "border fencing", "line of actual control", "line of control", "lac", "loc",
        "eastern ladakh", "arunachal", "bsf", "itbp", "thermal imaging", "cibms",
    ],
    "MISSILE": [
        "missile", "brahmos", "agni", "prithvi", "akash", "pralay", "hypersonic",
        "ballistic", "cruise missile", "icbm", "air defence", "air defense", "s-400",
        "iron dome", "patriot", "interceptor", "rocket", "pinaka",
    ],
    "UAV": [
        "uav", "drone", "unmanned aerial", "loitering munition", "swarm drone", "counter-drone",
        "counter-uas", "mq-9", "predator", "reaper", "heron", "tapas", "fpv", "autonomous weapon",
    ],
    "AEROSPACE": [
        "aerospace", "jet engine", "propulsion", "satellite", "isro", "space force",
        "space command", "launch vehicle", "orbital", "stealth", "avionics", "ge f414",
        "safran", "airbus", "boeing", "lockheed", "hal", "aero india",
    ],
    "TECH_SHARING": [
        "technology sharing", "technology transfer", "tot", "co-development",
        "co-production", "icet", "joint development", "semiconductor", "quantum",
        "artificial intelligence", "ai defence", "export control", "itar", "offset",
    ],
    "BUSINESS_INVESTMENT": [
        "defence budget", "defense budget", "investment", "fdi", "export", "contract",
        "procurement", "tender", "order book", "revenue", "startup", "idex",
        "defence corridor", "private defence", "tata advanced", "l&t defence", "bharat forge",
        "kalyani", "adani defence", "zen tech", "solar industries", "bel", "bdl",
        "stock", "share price", "joint venture", "acquisition",
    ],
    "RESEARCH_CONFERENCE": [
        "conference", "summit", "dialogue", "raisina", "shangri-la", "munich security",
        "aero india", "defexpo", "symposium", "workshop", "think tank", "white paper",
        "research", "drdo", "darpa", "sipri", "policy paper", "seminar",
    ],
    "BILATERAL": [
        "bilateral", "2+2", "joint exercise", "treaty", "pact", "mou", "strategic partnership",
        "state visit", "diplomatic", "talks", "foreign minister", "defence minister", "alliance",
        "quad", "aukus", "brics", "i2u2", "g20",
    ],
    "CYBER_SPACE": [
        "cyber", "cybersecurity", "electronic warfare", "jamming", "spoofing", "c4isr",
        "command and control", "disinformation",
    ],
    "GEOPOLITICS": [
        "geopolitics", "geopolitical", "sanctions", "unsc", "indo-pacific", "sovereignty",
        "ceasefire", "escalation", "deterrence", "foreign policy", "security architecture",
    ],
}

_COUNTRY_RX = {k: _compile_patterns(v) for k, v in COUNTRY_PATTERNS.items()}
_TOPIC_RX = {k: _compile_patterns(v) for k, v in TOPIC_PATTERNS.items()}
_MINISTRY_RX = [(m["code"], _compile_patterns(m["patterns"])) for m in SEED_MINISTRIES]


def classify_article(title: str, description: str = "", full_text: str = "") -> Dict:
    """Return structured taxonomy dict for an article."""
    haystack = f"{title} {description} {full_text[:4000]}"

    countries: List[str] = [
        country for country, rxs in _COUNTRY_RX.items()
        if any(rx.search(haystack) for rx in rxs)
    ]

    regions = set()
    if "India" in countries:
        regions.add("INDIA")
    if any(c in NEIGHBOURS for c in countries):
        regions.add("NEIGHBOURS")
    if any(c in EU_EUROPE for c in countries):
        regions.add("EU")
    if "USA" in countries:
        regions.add("USA")
    if any(c in INDO_PACIFIC for c in countries) or "indo-pacific" in haystack.lower():
        regions.add("INDO_PACIFIC")
    if any(c in MIDDLE_EAST for c in countries):
        regions.add("MIDDLE_EAST")
    if "Russia" in countries:
        regions.add("EURASIA")
    if not regions:
        regions.add("GLOBAL")

    anchor = {"India", "USA", "EU", "NATO", "China"}
    bilateral_pairs: List[str] = []
    for a, b in combinations(sorted(countries), 2):
        if a in anchor or b in anchor:
            bilateral_pairs.append(f"{a}-{b}")
    bilateral_pairs = bilateral_pairs[:12]

    topic_scores: List[tuple] = []
    for topic, rxs in _TOPIC_RX.items():
        hits = sum(1 for rx in rxs if rx.search(haystack))
        if hits > 0:
            topic_scores.append((hits, topic))
    topic_scores.sort(reverse=True)
    topics = [t for _, t in topic_scores] or ["GEOPOLITICS"]
    primary_topic = topics[0]

    ministries: List[str] = [
        code for code, rxs in _MINISTRY_RX
        if any(rx.search(haystack) for rx in rxs)
    ]

    return {
        "regions": sorted(regions),
        "countries": countries,
        "bilateral_pairs": bilateral_pairs,
        "topics": topics,
        "primary_topic": primary_topic,
        "ministries": ministries,
    }
