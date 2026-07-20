"""Brave Search API client for market intelligence.

Two modes:
  1. Historical event building (batch) — search for past CPI/NFP/FOMC/geopolitical events
  2. Live news monitoring (periodic) — pre-market scans, breaking event detection

Uses BRAVE_API_KEY from environment. Zero subscription cost with existing key.
All results cached to avoid redundant API calls (same query within TTL = cached).

Replaces Perplexity throughout the intelligence pipeline.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any
from urllib.parse import quote_plus
from urllib.request import Request, urlopen
from urllib.error import HTTPError, URLError

logger = logging.getLogger(__name__)

BRAVE_API_URL = "https://api.search.brave.com/res/v1/web/search"
DEFAULT_CACHE_TTL = 900  # 15 minutes
CACHE_DIR = Path(__file__).resolve().parent.parent.parent / "data" / "brave_cache"


@dataclass
class SearchResult:
    """A single search result from Brave API."""
    title: str
    url: str
    description: str
    age: str | None = None  # e.g., "2 days ago"
    extra_snippets: list[str] = field(default_factory=list)


@dataclass
class SearchResponse:
    """Complete response from a Brave search."""
    query: str
    results: list[SearchResult]
    timestamp: datetime
    cached: bool = False
    error: str | None = None


class BraveSearchClient:
    """Brave Search API client with caching.

    Args:
        api_key: Brave API key. If None, reads from BRAVE_API_KEY env var.
        cache_ttl: Cache TTL in seconds (default 15 min).
        cache_dir: Directory for cached results.
    """

    def __init__(
        self,
        api_key: str | None = None,
        cache_ttl: int = DEFAULT_CACHE_TTL,
        cache_dir: Path | None = None,
    ):
        self.api_key = api_key or os.environ.get("BRAVE_API_KEY", "")
        if not self.api_key:
            logger.warning("BRAVE_API_KEY not set — searches will fail")
        self.cache_ttl = cache_ttl
        self.cache_dir = cache_dir or CACHE_DIR
        self.cache_dir.mkdir(parents=True, exist_ok=True)

    def search(
        self,
        query: str,
        count: int = 10,
        freshness: str | None = None,
    ) -> SearchResponse:
        """Execute a search query against Brave API.

        Args:
            query: Search query string.
            count: Number of results (max 20).
            freshness: Time filter — "pd" (past day), "pw" (past week),
                       "pm" (past month), "py" (past year), or None.

        Returns:
            SearchResponse with results list.
        """
        # Check cache first
        cache_key = self._cache_key(query, count, freshness)
        cached = self._read_cache(cache_key)
        if cached is not None:
            return cached

        if not self.api_key:
            return SearchResponse(
                query=query, results=[], timestamp=datetime.now(),
                error="BRAVE_API_KEY not configured",
            )

        # Build request
        params = f"q={quote_plus(query)}&count={count}"
        if freshness:
            params += f"&freshness={freshness}"

        url = f"{BRAVE_API_URL}?{params}"
        headers = {
            "Accept": "application/json",
            "Accept-Encoding": "gzip",
            "X-Subscription-Token": self.api_key,
        }

        try:
            req = Request(url, headers=headers)
            with urlopen(req, timeout=15) as resp:
                data = json.loads(resp.read().decode("utf-8"))

            results = []
            for item in data.get("web", {}).get("results", []):
                results.append(SearchResult(
                    title=item.get("title", ""),
                    url=item.get("url", ""),
                    description=item.get("description", ""),
                    age=item.get("age"),
                    extra_snippets=item.get("extra_snippets", []),
                ))

            response = SearchResponse(
                query=query, results=results, timestamp=datetime.now(),
            )
            self._write_cache(cache_key, response)
            return response

        except HTTPError as e:
            logger.error("Brave API HTTP error %d for query: %s", e.code, query)
            return SearchResponse(
                query=query, results=[], timestamp=datetime.now(),
                error=f"HTTP {e.code}: {e.reason}",
            )
        except (URLError, TimeoutError) as e:
            logger.error("Brave API network error for query: %s — %s", query, e)
            return SearchResponse(
                query=query, results=[], timestamp=datetime.now(),
                error=str(e),
            )

    # ── Convenience methods for intelligence pipeline ────────────

    def search_economic_event(
        self, event_type: str, date: str, instrument: str = "ES"
    ) -> SearchResponse:
        """Search for a specific economic event by type and date.

        Args:
            event_type: CPI, NFP, FOMC, PPI, GDP, etc.
            date: Date string like "January 2020" or "2020-01-14".
            instrument: Context instrument for query refinement.
        """
        query = f"{event_type} report {date} actual expected consensus"
        return self.search(query, count=5)

    def search_geopolitical_event(self, description: str) -> SearchResponse:
        """Search for a geopolitical/market event."""
        query = f"{description} market impact futures"
        return self.search(query, count=5)

    def pre_market_scan(self) -> SearchResponse:
        """Run a pre-market news scan for futures-relevant headlines."""
        return self.search(
            "futures market news today ES NQ GC premarket",
            count=10,
            freshness="pd",
        )

    def breaking_news_check(self, topic: str = "market") -> SearchResponse:
        """Check for breaking news that could impact trading."""
        return self.search(
            f"breaking {topic} news today",
            count=5,
            freshness="pd",
        )

    # ── Cache management ─────────────────────────────────────────

    def _cache_key(self, query: str, count: int, freshness: str | None) -> str:
        raw = f"{query}|{count}|{freshness or 'none'}"
        return hashlib.md5(raw.encode()).hexdigest()

    def _read_cache(self, key: str) -> SearchResponse | None:
        cache_file = self.cache_dir / f"{key}.json"
        if not cache_file.exists():
            return None

        try:
            data = json.loads(cache_file.read_text())
            cached_at = data.get("cached_at", 0)
            if time.time() - cached_at > self.cache_ttl:
                cache_file.unlink(missing_ok=True)
                return None

            results = [SearchResult(**r) for r in data.get("results", [])]
            return SearchResponse(
                query=data["query"],
                results=results,
                timestamp=datetime.fromisoformat(data["timestamp"]),
                cached=True,
            )
        except Exception:
            cache_file.unlink(missing_ok=True)
            return None

    def _write_cache(self, key: str, response: SearchResponse) -> None:
        cache_file = self.cache_dir / f"{key}.json"
        try:
            data = {
                "query": response.query,
                "results": [
                    {
                        "title": r.title,
                        "url": r.url,
                        "description": r.description,
                        "age": r.age,
                        "extra_snippets": r.extra_snippets,
                    }
                    for r in response.results
                ],
                "timestamp": response.timestamp.isoformat(),
                "cached_at": time.time(),
            }
            cache_file.write_text(json.dumps(data, indent=2))
        except Exception:
            logger.debug("Failed to write cache for key %s", key)

    def clear_cache(self) -> int:
        """Remove all cached results. Returns count of files removed."""
        count = 0
        for f in self.cache_dir.glob("*.json"):
            f.unlink(missing_ok=True)
            count += 1
        return count
