"""
Shared HTTP session, polite per-host rate limiter, hashing, and timestamp utils.
"""
import hashlib
import re
import threading
import time
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from typing import Optional
from urllib.parse import parse_qsl, urlencode, urlparse, urlunparse

import dateparser
import requests
from requests.adapters import HTTPAdapter
from urllib3.util import Retry

from data_collection.config import USER_AGENT

_thread_local = threading.local()


def create_session(accept: str = "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8") -> requests.Session:
    """Thread-local resilient requests Session with retries."""
    session = getattr(_thread_local, "session", None)
    if session is not None:
        return session
    session = requests.Session()
    retries = Retry(
        total=2,
        connect=1,
        read=1,
        backoff_factor=0.6,
        status_forcelist=[429, 500, 502, 503, 504],
        raise_on_status=False,
    )
    adapter = HTTPAdapter(max_retries=retries, pool_connections=16, pool_maxsize=16)
    session.mount("https://", adapter)
    session.mount("http://", adapter)
    session.headers.update({
        "User-Agent": USER_AGENT,
        "Accept": accept,
        "Accept-Language": "en-US,en;q=0.9,en-IN;q=0.8",
    })
    _thread_local.session = session
    return session


class HostRateLimiter:
    """Thread-safe polite per-domain rate limiter."""

    def __init__(self, min_interval: float = 0.35):
        self.min_interval = min_interval
        self._lock = threading.Lock()
        self._last_hit: dict = {}

    def wait(self, domain: str) -> None:
        if not domain or self.min_interval <= 0:
            return
        with self._lock:
            now = time.monotonic()
            last = self._last_hit.get(domain, 0.0)
            sleep_for = self.min_interval - (now - last)
            if sleep_for > 0:
                self._last_hit[domain] = now + sleep_for
            else:
                self._last_hit[domain] = now
                sleep_for = 0.0
        if sleep_for > 0:
            time.sleep(sleep_for)


_TRACKING_PARAMS = {
    "utm_source", "utm_medium", "utm_campaign", "utm_term", "utm_content",
    "utm_id", "fbclid", "gclid", "mc_cid", "mc_eid", "ref", "ref_src",
}


def normalize_url(url: str) -> str:
    """Strip tracking query params, fragments, and normalize scheme/host for dedup."""
    if not url:
        return ""
    try:
        p = urlparse(url.strip())
        query_pairs = [
            (k, v) for k, v in parse_qsl(p.query, keep_blank_values=False)
            if k.lower() not in _TRACKING_PARAMS and not k.lower().startswith("utm_")
        ]
        clean_path = p.path.rstrip("/") or "/"
        return urlunparse((
            p.scheme.lower(),
            p.netloc.lower(),
            clean_path,
            "",
            urlencode(query_pairs, doseq=True),
            "",
        ))
    except Exception:
        return url.strip()


def sha256_text(value: str) -> str:
    return hashlib.sha256((value or "").strip().encode("utf-8")).hexdigest()


def normalize_content_hash(text: str) -> Optional[str]:
    cleaned = re.sub(r"\s+", " ", (text or "").strip().lower())
    if len(cleaned) < 80:
        return None
    return hashlib.sha256(cleaned.encode("utf-8")).hexdigest()


def extract_domain(url: str) -> str:
    try:
        host = urlparse(url).netloc.lower()
        return host.removeprefix("www.")
    except Exception:
        return ""


def clean_html_snippet(raw_html: str) -> str:
    if not raw_html:
        return ""
    text = re.sub(r"<[^>]+>", " ", raw_html)
    return " ".join(text.split())


def parse_timestamp(raw_val) -> Optional[str]:
    """Parse ISO-8601, RFC-2822, GDELT compact timestamps, or natural dates to UTC ISO."""
    if not raw_val:
        return None
    s = str(raw_val).strip()
    if not s:
        return None

    # GDELT seendate format: YYYYMMDDTHHMMSSZ
    if re.fullmatch(r"\d{8}T\d{6}Z", s):
        try:
            dt = datetime.strptime(s, "%Y%m%dT%H%M%SZ").replace(tzinfo=timezone.utc)
            return dt.isoformat()
        except Exception:
            pass

    try:
        dt = datetime.fromisoformat(s.replace("Z", "+00:00"))
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.astimezone(timezone.utc).isoformat()
    except Exception:
        pass

    try:
        dt = parsedate_to_datetime(s)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.astimezone(timezone.utc).isoformat()
    except Exception:
        pass

    try:
        dt = dateparser.parse(s)
        if dt is not None:
            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=timezone.utc)
            return dt.astimezone(timezone.utc).isoformat()
    except Exception:
        pass

    return None
