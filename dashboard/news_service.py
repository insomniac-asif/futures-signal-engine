"""Free news service for the dashboard — tracked topics + macro events.

Sources (all free, ToS-clean):
  - Alpaca news API (Benzinga headlines) for tickers — uses existing Alpaca keys.
  - Google News RSS for arbitrary topics (Apple, Tesla, FOMC, ...).

Tracked topics live in data/tracked_topics.json and can be added at runtime via
add_topic() — that's the hook the chat widget / ABL calls when you say
"track Tesla news". Results are cached (data/news_cache.json) with a TTL so the
dashboard can poll cheaply.
"""
from __future__ import annotations

import json
import os
import time
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from datetime import datetime, timezone
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent
_TRACKED = _ROOT / "data" / "tracked_topics.json"
_CACHE = _ROOT / "data" / "news_cache.json"
_TTL = 300  # seconds

_KEY = os.getenv("APCA_API_KEY_ID") or os.getenv("ALPACA_API_KEY_ID") or ""
_SEC = os.getenv("APCA_API_SECRET_KEY") or os.getenv("ALPACA_API_SECRET_KEY") or ""

# Seeded macro topics relevant to ES/NQ/GC; user/ABL add tickers like Apple/Tesla.
_DEFAULTS = [
    {"label": "FOMC / Federal Reserve", "query": "FOMC Federal Reserve rate decision", "ticker": None},
    {"label": "CPI / Inflation", "query": "CPI inflation report", "ticker": None},
    {"label": "Jobs report (NFP)", "query": "nonfarm payrolls jobs report", "ticker": None},
    {"label": "S&P 500 / ES", "query": "S&P 500 futures", "ticker": "SPY"},
    {"label": "Nasdaq / NQ", "query": "Nasdaq 100 futures", "ticker": "QQQ"},
    {"label": "Gold / GC", "query": "gold futures price", "ticker": None},
]


def _load_tracked() -> list[dict]:
    if _TRACKED.exists():
        try:
            return json.loads(_TRACKED.read_text())
        except Exception:
            pass
    _TRACKED.write_text(json.dumps(_DEFAULTS, indent=2))
    return list(_DEFAULTS)


def _save_tracked(items: list[dict]) -> None:
    _TRACKED.write_text(json.dumps(items, indent=2))


def add_topic(label: str, query: str | None = None, ticker: str | None = None) -> list[dict]:
    """Add a topic to track. THE HOOK for chat/ABL ('track Tesla news')."""
    items = _load_tracked()
    label = label.strip()
    if any(i["label"].lower() == label.lower() for i in items):
        return items
    items.append({"label": label, "query": query or label, "ticker": (ticker or "").upper() or None})
    _save_tracked(items)
    return items


def remove_topic(label: str) -> list[dict]:
    items = [i for i in _load_tracked() if i["label"].lower() != label.strip().lower()]
    _save_tracked(items)
    return items


def list_topics() -> list[dict]:
    return _load_tracked()


def _alpaca_news(ticker: str, limit: int = 4) -> list[dict]:
    url = f"https://data.alpaca.markets/v1beta1/news?symbols={ticker}&limit={limit}"
    req = urllib.request.Request(url, headers={"APCA-API-KEY-ID": _KEY, "APCA-API-SECRET-KEY": _SEC})
    with urllib.request.urlopen(req, timeout=10) as r:
        news = json.load(r).get("news", [])
    return [{"title": n.get("headline", ""), "source": n.get("source", "alpaca"),
             "url": n.get("url", ""), "published": n.get("created_at", "")} for n in news]


def _google_rss(query: str, limit: int = 4) -> list[dict]:
    q = urllib.parse.quote(query)
    url = f"https://news.google.com/rss/search?q={q}&hl=en-US&gl=US&ceid=US:en"
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=10) as r:
        root = ET.fromstring(r.read())
    out = []
    for it in root.findall(".//item")[:limit]:
        out.append({"title": (it.findtext("title") or "").strip(),
                    "source": (it.findtext("source") or "Google News").strip(),
                    "url": (it.findtext("link") or "").strip(),
                    "published": (it.findtext("pubDate") or "").strip()})
    return out


def _fetch_one(item: dict) -> list[dict]:
    rows = []
    try:
        if item.get("ticker"):
            rows += _alpaca_news(item["ticker"])
    except Exception:
        pass
    try:
        rows += _google_rss(item.get("query") or item["label"])
    except Exception:
        pass
    for r in rows:
        r["topic"] = item["label"]
    return rows


def refresh(force: bool = False) -> dict:
    """Fetch news for all tracked topics (respecting TTL) and cache it."""
    if not force and _CACHE.exists():
        try:
            cached = json.loads(_CACHE.read_text())
            if time.time() - cached.get("ts", 0) < _TTL:
                return cached
        except Exception:
            pass
    items = _load_tracked()
    headlines = []
    for it in items:
        headlines += _fetch_one(it)
    # dedup by title, keep order
    seen, dedup = set(), []
    for h in headlines:
        k = h["title"].lower()[:80]
        if k and k not in seen:
            seen.add(k)
            dedup.append(h)
    cache = {"ts": time.time(), "fetched_at": datetime.now(timezone.utc).isoformat(),
             "count": len(dedup), "headlines": dedup}
    _CACHE.write_text(json.dumps(cache))
    return cache


def get_news(limit: int = 40) -> dict:
    c = refresh()
    return {"fetched_at": c.get("fetched_at"), "topics": [i["label"] for i in _load_tracked()],
            "headlines": c.get("headlines", [])[:limit]}


if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1 and sys.argv[1] == "add":
        print(add_topic(sys.argv[2], ticker=sys.argv[3] if len(sys.argv) > 3 else None))
    else:
        d = get_news(12)
        print(f"fetched {d['fetched_at']} — {len(d['headlines'])} headlines, topics: {d['topics']}")
        for h in d["headlines"][:12]:
            print(f"  [{h['topic']:<22}] {h['title'][:70]}  ({h['source']})")
