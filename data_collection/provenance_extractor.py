"""
Full-text & rich provenance extractor.
Given an article URL (including opaque Google News RSS redirect URLs):
  1. Resolves Google News redirects via googlenewsdecoder (when needed).
  2. Fetches raw HTML once using a polite per-host rate limiter.
  3. Extracts clean article body (markdown) via trafilatura.
  4. Extracts provenance metadata via BeautifulSoup:
       - canonical_url (<link rel="canonical">)
       - authors / writers / bloggers (JSON-LD, meta author/article:author, rel="author", byline)
       - editors (JSON-LD editor, meta editor/dc.contributor)
       - publisher / source_name (og:site_name, JSON-LD publisher)
       - published_at & modified_at (JSON-LD, meta article:published_time / modified_time)
       - description (og:description, meta description)
       - thumbnail_url (og:image)
       - language (<html lang>)
       - keywords (meta keywords, JSON-LD keywords)
"""
import json
import logging
import re
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import urljoin

import trafilatura
from bs4 import BeautifulSoup

from data_collection.scrapers.base import HostRateLimiter, create_session, extract_domain, parse_timestamp

logger = logging.getLogger(__name__)

try:
    from googlenewsdecoder import gnewsdecoder
    HAS_GNEWSDECODER = True
except ImportError:
    HAS_GNEWSDECODER = False


def resolve_google_news_url(url: str) -> Tuple[str, bool]:
    """Decode a Google News RSS redirect URL to its real publisher URL."""
    if not url or "news.google.com" not in url or not HAS_GNEWSDECODER:
        return url, False
    try:
        res = gnewsdecoder(url, interval=0.3)
        if isinstance(res, dict) and (res.get("status") or res.get("success")):
            decoded = res.get("decoded_url")
            if decoded:
                return decoded, True
    except Exception as exc:
        logger.debug("gnewsdecoder failed for %s: %s", url[:60], exc)
    return url, False


def _flatten_people(val: Any) -> List[str]:
    names: List[str] = []
    if not val:
        return names
    if isinstance(val, str):
        for part in re.split(r",|\band\b|&|;", val):
            cleaned = re.sub(r"^\s*by\s+", "", part.strip(), flags=re.I)
            if 2 <= len(cleaned) <= 120:
                names.append(cleaned)
    elif isinstance(val, dict):
        name = val.get("name")
        if name and isinstance(name, str):
            names.append(name.strip())
    elif isinstance(val, list):
        for item in val:
            names.extend(_flatten_people(item))
    return names


def _dedup_preserve(items: List[str]) -> List[str]:
    seen = set()
    out = []
    for x in items:
        key = x.strip().lower()
        if key and key not in seen:
            seen.add(key)
            out.append(x.strip())
    return out


def extract_html_provenance(html: str, page_url: str) -> Dict[str, Any]:
    """Parse JSON-LD, OpenGraph, meta tags, and canonical links from raw HTML."""
    soup = BeautifulSoup(html, "html.parser")
    prov: Dict[str, Any] = {
        "canonical_url": None,
        "authors": [],
        "editors": [],
        "publisher": None,
        "published_at": None,
        "modified_at": None,
        "description": None,
        "thumbnail_url": None,
        "language": None,
        "keywords": [],
        "section": None,
        "json_ld_types": [],
    }

    # Language
    html_tag = soup.find("html")
    if html_tag and html_tag.get("lang"):
        prov["language"] = str(html_tag["lang"]).strip()[:12]

    # Canonical URL
    canon = soup.find("link", rel=lambda r: r and "canonical" in (r if isinstance(r, list) else [r]))
    if canon and canon.get("href"):
        prov["canonical_url"] = urljoin(page_url, canon["href"].strip())

    # Meta tags (OpenGraph, Dublin Core, standard)
    authors: List[str] = []
    editors: List[str] = []
    keywords: List[str] = []

    for meta in soup.find_all("meta"):
        key = (meta.get("property") or meta.get("name") or "").strip().lower()
        val = (meta.get("content") or "").strip()
        if not key or not val:
            continue

        if key in ("author", "article:author", "parsely-author", "dc.creator", "sailthru.author", "twitter:creator"):
            if not val.startswith("http"):
                authors.extend(_flatten_people(val))
        elif key in ("editor", "article:editor", "dc.contributor", "reviewed-by"):
            editors.extend(_flatten_people(val))
        elif key in ("og:site_name", "dc.publisher", "application-name"):
            prov["publisher"] = prov["publisher"] or val
        elif key in ("article:published_time", "pubdate", "dc.date", "dc.date.issued", "parsely-pub-date"):
            prov["published_at"] = prov["published_at"] or val
        elif key in ("article:modified_time", "og:updated_time", "last-modified"):
            prov["modified_at"] = prov["modified_at"] or val
        elif key in ("og:description", "description", "twitter:description"):
            prov["description"] = prov["description"] or val
        elif key in ("og:image", "twitter:image"):
            prov["thumbnail_url"] = prov["thumbnail_url"] or urljoin(page_url, val)
        elif key in ("article:section", "parsely-section"):
            prov["section"] = prov["section"] or val
        elif key in ("keywords", "news_keywords", "parsely-tags"):
            keywords.extend([k.strip() for k in val.split(",") if k.strip()])

    # <a rel="author"> fallback
    for a in soup.find_all("a", rel=lambda r: r and "author" in (r if isinstance(r, list) else [r])):
        txt = a.get_text(" ", strip=True)
        if 2 <= len(txt) <= 80:
            authors.append(txt)

    # JSON-LD structured data (richest source for writer, editor, publisher, dates)
    for script in soup.find_all("script", type="application/ld+json"):
        raw = script.string or script.get_text()
        if not raw:
            continue
        try:
            data = json.loads(raw)
        except Exception:
            continue

        nodes = data if isinstance(data, list) else [data]
        # Unwrap @graph
        expanded = []
        for n in nodes:
            if isinstance(n, dict):
                if isinstance(n.get("@graph"), list):
                    expanded.extend(n["@graph"])
                else:
                    expanded.append(n)

        for obj in expanded:
            if not isinstance(obj, dict):
                continue
            otype = obj.get("@type")
            if otype:
                prov["json_ld_types"].append(str(otype))
            t_str = str(otype).lower()
            if any(k in t_str for k in ("article", "blogposting", "report", "news")):
                authors.extend(_flatten_people(obj.get("author")))
                editors.extend(_flatten_people(obj.get("editor")))
                pub = obj.get("publisher")
                if isinstance(pub, dict) and pub.get("name"):
                    prov["publisher"] = prov["publisher"] or str(pub["name"]).strip()
                prov["published_at"] = prov["published_at"] or obj.get("datePublished")
                prov["modified_at"] = prov["modified_at"] or obj.get("dateModified")
                prov["description"] = prov["description"] or obj.get("description")
                prov["section"] = prov["section"] or (
                    obj.get("articleSection") if isinstance(obj.get("articleSection"), str) else None
                )
                kw = obj.get("keywords")
                if isinstance(kw, str):
                    keywords.extend([k.strip() for k in kw.split(",") if k.strip()])
                elif isinstance(kw, list):
                    keywords.extend([str(k).strip() for k in kw if str(k).strip()])

    prov["authors"] = _dedup_preserve(authors)[:10]
    prov["editors"] = _dedup_preserve(editors)[:6]
    prov["keywords"] = _dedup_preserve(keywords)[:25]
    return prov


def crawl_and_extract(
    article: Dict[str, Any],
    limiter: HostRateLimiter,
    timeout: int = 20,
    fetch_fulltext: bool = True,
) -> Dict[str, Any]:
    """
    Enrich a discovered article dict with resolved URL, clean full text,
    and rich writer/editor/publisher/canonical provenance.
    """
    orig_url = article.get("original_url", "")
    resolved_url, was_decoded = resolve_google_news_url(orig_url)
    article["resolved_url"] = resolved_url

    existing_text = (article.get("full_text") or "").strip()
    if not fetch_fulltext:
        article["scrape_status"] = "cached_fulltext" if len(existing_text.split()) >= 120 else "pending"
        article["text_word_count"] = len(existing_text.split())
        return article

    # Skip HTTP fetch if we already have substantial full text (e.g. Guardian API bodyText)
    if len(existing_text.split()) >= 250 and not was_decoded:
        article["scrape_status"] = "cached_fulltext"
        article["text_word_count"] = len(existing_text.split())
        return article

    if not resolved_url or not resolved_url.startswith("http"):
        article["scrape_status"] = "failed"
        return article

    domain = extract_domain(resolved_url)
    limiter.wait(domain)

    session = create_session()
    try:
        resp = session.get(resolved_url, timeout=(6, min(timeout, 15)), allow_redirects=True)
        article["http_status"] = resp.status_code
        article["resolved_url"] = resp.url or resolved_url
        if resp.status_code >= 400 or "text/html" not in resp.headers.get("Content-Type", "").lower():
            article["scrape_status"] = "fallback_snippet" if existing_text else "failed"
            article["text_word_count"] = len(existing_text.split())
            return article

        html = resp.text
        # 1. Extract provenance metadata
        prov = extract_html_provenance(html, article["resolved_url"])
        if prov.get("canonical_url"):
            article["canonical_url"] = prov["canonical_url"]
        if prov.get("authors") and not article.get("authors"):
            article["authors"] = prov["authors"]
        elif prov.get("authors"):
            article["authors"] = _dedup_preserve(list(article["authors"]) + prov["authors"])[:10]
        if prov.get("editors"):
            article["editors"] = _dedup_preserve(list(article.get("editors", [])) + prov["editors"])[:6]
        if prov.get("publisher") and not article.get("source_name"):
            article["source_name"] = prov["publisher"]
        if prov.get("published_at") and not article.get("published_at"):
            article["published_at"] = parse_timestamp(prov["published_at"])
        if prov.get("modified_at"):
            article["modified_at"] = parse_timestamp(prov["modified_at"])
        if prov.get("description") and not article.get("description"):
            article["description"] = prov["description"][:1500]
        if prov.get("thumbnail_url") and not article.get("thumbnail_url"):
            article["thumbnail_url"] = prov["thumbnail_url"]
        if prov.get("language"):
            article["language"] = prov["language"]
        if prov.get("section") and not article.get("section_name"):
            article["section_name"] = prov["section"]
        if prov.get("keywords"):
            article["keywords"] = _dedup_preserve(list(article.get("keywords", [])) + prov["keywords"])[:25]

        merged_prov = dict(article.get("provenance_json") or {})
        merged_prov["html_provenance"] = prov
        merged_prov["was_gnews_decoded"] = was_decoded
        article["provenance_json"] = merged_prov

        # 2. Extract clean full body via trafilatura
        extracted = trafilatura.extract(
            html,
            url=article["resolved_url"],
            output_format="markdown",
            include_comments=False,
            include_tables=True,
            favor_precision=True,
            deduplicate=True,
        )
        if extracted and len(extracted.split()) >= 40:
            article["full_text"] = extracted.strip()[:50000]
            article["text_word_count"] = len(extracted.split())
            article["scrape_status"] = "success"
        elif existing_text:
            article["text_word_count"] = len(existing_text.split())
            article["scrape_status"] = "fallback_snippet"
        else:
            article["scrape_status"] = "failed"
    except Exception as exc:
        logger.debug("Crawl error %s: %s", resolved_url[:80], exc)
        article["scrape_status"] = "fallback_snippet" if existing_text else "failed"
        article["text_word_count"] = len(existing_text.split())
    return article
