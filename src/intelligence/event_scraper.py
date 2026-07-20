"""Event context scraper for MiroFish scenario improvement.

Enriches generic event descriptions with detailed market context:
- CPI: component breakdown, shelter/energy/core split
- NFP: unemployment rate, wages, revisions, sector breakdown
- FOMC: dot plot, statement language, press conference tone, dissents

Sources: Brave Search API (fast, cached). OpenClaw for browser-only pages (stubs).
"""

from __future__ import annotations

import json
import logging
import time
from dataclasses import dataclass, field
from pathlib import Path

logger = logging.getLogger(__name__)

CACHE_FILE = Path(__file__).resolve().parent.parent.parent / "data" / "event_enrichment_cache.json"


@dataclass
class RichEventContext:
    date: str
    event_type: str  # CPI, NFP, FOMC, CRISIS, TARIFF, GEOPOLITICAL
    actual_value: str | None = None
    expected_value: str | None = None
    surprise_direction: str | None = None  # hot, cold, inline
    component_breakdown: str | None = None
    market_reaction_5min: str | None = None
    rate_expectations: str | None = None
    analyst_narrative: str | None = None
    prior_trend: str | None = None
    revision_note: str | None = None
    es_price_at_event: float | None = None
    vix_at_event: float | None = None
    regime_at_event: str | None = None

    def to_mirofish_seed(self) -> str:
        """Format as rich seed for MiroFish scenario simulation."""
        parts = [f"{self.event_type} on {self.date}"]
        if self.actual_value and self.expected_value:
            parts.append(f"Actual: {self.actual_value} vs Expected: {self.expected_value} ({self.surprise_direction})")
        if self.component_breakdown:
            parts.append(f"Components: {self.component_breakdown}")
        if self.rate_expectations:
            parts.append(f"Rate expectations: {self.rate_expectations}")
        if self.prior_trend:
            parts.append(f"Trend: {self.prior_trend}")
        if self.revision_note:
            parts.append(f"Revision: {self.revision_note}")
        if self.regime_at_event:
            parts.append(f"Market regime: {self.regime_at_event}")
        if self.analyst_narrative:
            parts.append(f"Narrative: {self.analyst_narrative}")
        return " | ".join(parts)


class EventScraper:
    """Enriches generic event descriptions with detailed market context via Brave Search.

    Falls back gracefully when BRAVE_API_KEY is not available.
    Caches results to data/event_enrichment_cache.json to avoid redundant searches.
    """

    def __init__(self, cache_only: bool = False):
        self._brave_available = False
        self._brave: object = None
        self._cache_only = cache_only
        self._cache: dict[str, dict] = self._load_cache()

        try:
            from src.intelligence.brave_client import BraveSearchClient
            client = BraveSearchClient()
            if client.api_key:
                self._brave = client
                self._brave_available = True
                logger.debug("BraveSearchClient initialized for event enrichment")
            else:
                logger.warning("BRAVE_API_KEY not set — event enrichment will return minimal context")
        except ImportError:
            logger.warning("BraveSearchClient not importable — event enrichment disabled")

    # ── Cache management ─────────────────────────────────────────

    def _load_cache(self) -> dict[str, dict]:
        if CACHE_FILE.exists():
            try:
                return json.loads(CACHE_FILE.read_text())
            except Exception:
                logger.debug("Failed to load enrichment cache, starting fresh")
        return {}

    def _save_cache(self) -> None:
        try:
            CACHE_FILE.parent.mkdir(parents=True, exist_ok=True)
            CACHE_FILE.write_text(json.dumps(self._cache, indent=2))
        except Exception as e:
            logger.debug("Failed to save enrichment cache: %s", e)

    def _cache_key(self, event_type: str, date: str) -> str:
        return f"{event_type}_{date}"

    def _read_cached(self, event_type: str, date: str) -> RichEventContext | None:
        key = self._cache_key(event_type, date)
        if key not in self._cache:
            return None
        try:
            data = self._cache[key]
            return RichEventContext(**data)
        except Exception:
            return None

    def _write_cached(self, ctx: RichEventContext) -> None:
        key = self._cache_key(ctx.event_type, ctx.date)
        self._cache[key] = {
            "date": ctx.date,
            "event_type": ctx.event_type,
            "actual_value": ctx.actual_value,
            "expected_value": ctx.expected_value,
            "surprise_direction": ctx.surprise_direction,
            "component_breakdown": ctx.component_breakdown,
            "market_reaction_5min": ctx.market_reaction_5min,
            "rate_expectations": ctx.rate_expectations,
            "analyst_narrative": ctx.analyst_narrative,
            "prior_trend": ctx.prior_trend,
            "revision_note": ctx.revision_note,
            "es_price_at_event": ctx.es_price_at_event,
            "vix_at_event": ctx.vix_at_event,
            "regime_at_event": ctx.regime_at_event,
        }
        self._save_cache()

    # ── Extraction helpers ────────────────────────────────────────

    def _extract_from_results(self, results: list, keywords: list[str]) -> str | None:
        """Search result descriptions and extra_snippets for sentences containing any keyword.

        Returns first 200 chars of the first matching text, or None.
        """
        for result in results:
            # Combine all text sources
            texts = [result.description] + result.extra_snippets
            for text in texts:
                if not text:
                    continue
                text_lower = text.lower()
                if any(kw.lower() in text_lower for kw in keywords):
                    return text[:200].strip()
        return None

    # ── Event-specific enrichers ─────────────────────────────────

    def enrich_cpi_event(
        self,
        date: str,
        actual: str | None = None,
        expected: str | None = None,
    ) -> RichEventContext:
        """Enrich a CPI event with component breakdown and rate expectations."""
        cached = self._read_cached("CPI", date)
        if cached:
            return cached

        ctx = RichEventContext(
            date=date,
            event_type="CPI",
            actual_value=actual,
            expected_value=expected,
        )

        if actual and expected:
            try:
                a = float(actual.replace("%", ""))
                e = float(expected.replace("%", ""))
                if a > e + 0.05:
                    ctx.surprise_direction = "hot"
                elif a < e - 0.05:
                    ctx.surprise_direction = "cold"
                else:
                    ctx.surprise_direction = "inline"
            except (ValueError, AttributeError):
                pass

        if not self._brave_available or self._cache_only:
            self._write_cached(ctx)
            return ctx

        try:
            resp = self._brave.search(
                f"CPI inflation report {date} core shelter energy components breakdown actual",
                count=5,
            )
            if resp.results:
                ctx.component_breakdown = self._extract_from_results(
                    resp.results,
                    ["shelter", "core", "energy", "food", "services", "goods"],
                )
                ctx.market_reaction_5min = self._extract_from_results(
                    resp.results,
                    ["futures", "S&P", "stocks fell", "stocks rose", "market reaction", "ES"],
                )
                ctx.analyst_narrative = self._extract_from_results(
                    resp.results,
                    ["Fed", "rate cut", "rate hike", "inflation", "sticky", "disinflation"],
                )

            resp2 = self._brave.search(
                f"Fed rate expectations after CPI {date} cuts hikes probability",
                count=5,
            )
            if resp2.results:
                ctx.rate_expectations = self._extract_from_results(
                    resp2.results,
                    ["rate cut", "rate hike", "basis points", "probability", "CME FedWatch", "fed funds"],
                )

            resp3 = self._brave.search(
                f"CPI trend prior months {date} inflation trend",
                count=3,
            )
            if resp3.results:
                ctx.prior_trend = self._extract_from_results(
                    resp3.results,
                    ["prior month", "previous", "trend", "month over month", "year over year"],
                )

        except Exception as e:
            logger.warning("Brave search failed for CPI %s: %s", date, e)

        self._write_cached(ctx)
        return ctx

    def enrich_nfp_event(
        self,
        date: str,
        actual: str | None = None,
        expected: str | None = None,
    ) -> RichEventContext:
        """Enrich an NFP event with sector breakdown, wages, and unemployment."""
        cached = self._read_cached("NFP", date)
        if cached:
            return cached

        ctx = RichEventContext(
            date=date,
            event_type="NFP",
            actual_value=actual,
            expected_value=expected,
        )

        if actual and expected:
            try:
                a = float(actual.replace("K", "000").replace("k", "000").replace(",", ""))
                e = float(expected.replace("K", "000").replace("k", "000").replace(",", ""))
                if a > e * 1.1:
                    ctx.surprise_direction = "hot"
                elif a < e * 0.9:
                    ctx.surprise_direction = "cold"
                else:
                    ctx.surprise_direction = "inline"
            except (ValueError, AttributeError):
                pass

        if not self._brave_available or self._cache_only:
            self._write_cached(ctx)
            return ctx

        try:
            resp = self._brave.search(
                f"NFP jobs report {date} actual jobs added unemployment wages sectors breakdown",
                count=5,
            )
            if resp.results:
                ctx.component_breakdown = self._extract_from_results(
                    resp.results,
                    ["unemployment", "wages", "leisure", "healthcare", "manufacturing", "government", "private"],
                )
                ctx.market_reaction_5min = self._extract_from_results(
                    resp.results,
                    ["futures", "S&P", "market reaction", "stocks", "ES", "bonds"],
                )
                ctx.revision_note = self._extract_from_results(
                    resp.results,
                    ["revised", "revision", "prior month revised", "upward", "downward"],
                )
                ctx.analyst_narrative = self._extract_from_results(
                    resp.results,
                    ["Fed", "rate", "labor market", "economy", "soft landing", "recession"],
                )

            resp2 = self._brave.search(
                f"Fed rate expectations after NFP jobs report {date}",
                count=5,
            )
            if resp2.results:
                ctx.rate_expectations = self._extract_from_results(
                    resp2.results,
                    ["rate cut", "rate hike", "basis points", "probability", "CME FedWatch", "fed funds"],
                )

        except Exception as e:
            logger.warning("Brave search failed for NFP %s: %s", date, e)

        self._write_cached(ctx)
        return ctx

    def enrich_fomc_event(
        self,
        date: str,
        action: str | None = None,
    ) -> RichEventContext:
        """Enrich an FOMC event with dot plot, statement tone, and dissents."""
        cached = self._read_cached("FOMC", date)
        if cached:
            return cached

        ctx = RichEventContext(
            date=date,
            event_type="FOMC",
            actual_value=action,
        )

        if not self._brave_available or self._cache_only:
            self._write_cached(ctx)
            return ctx

        try:
            resp = self._brave.search(
                f"FOMC meeting {date} decision rate dot plot statement language dissents",
                count=5,
            )
            if resp.results:
                ctx.component_breakdown = self._extract_from_results(
                    resp.results,
                    ["dot plot", "projections", "dissent", "unanimous", "statement", "balance sheet"],
                )
                ctx.market_reaction_5min = self._extract_from_results(
                    resp.results,
                    ["futures", "S&P", "market reaction", "stocks", "ES", "treasuries", "yields"],
                )
                ctx.analyst_narrative = self._extract_from_results(
                    resp.results,
                    ["hawkish", "dovish", "neutral", "data dependent", "inflation", "employment", "press conference"],
                )

            resp2 = self._brave.search(
                f"Fed rate path expectations after FOMC {date} cuts hikes 2024 2025",
                count=5,
            )
            if resp2.results:
                ctx.rate_expectations = self._extract_from_results(
                    resp2.results,
                    ["rate cut", "rate hike", "basis points", "probability", "CME FedWatch", "fed funds", "terminal rate"],
                )

        except Exception as e:
            logger.warning("Brave search failed for FOMC %s: %s", date, e)

        self._write_cached(ctx)
        return ctx

    def enrich_event(self, event_dict: dict) -> RichEventContext:
        """Route to the correct enricher based on event_type.

        Args:
            event_dict: Event dict with keys: date, event_type, description,
                        actual_value, expected_value, etc.

        Returns:
            RichEventContext with enriched fields.
        """
        event_type = (event_dict.get("event_type") or "").upper()
        date = event_dict.get("date", "")
        actual = event_dict.get("actual_value")
        expected = event_dict.get("expected_value")

        try:
            if event_type == "CPI":
                return self.enrich_cpi_event(date=date, actual=actual, expected=expected)
            elif event_type == "NFP":
                return self.enrich_nfp_event(date=date, actual=actual, expected=expected)
            elif event_type == "FOMC":
                return self.enrich_fomc_event(date=date, action=actual)
            else:
                # CRISIS, TARIFF, GEOPOLITICAL — do a generic search
                cached = self._read_cached(event_type, date)
                if cached:
                    return cached

                ctx = RichEventContext(
                    date=date,
                    event_type=event_type,
                    actual_value=actual,
                    expected_value=expected,
                )

                if not self._brave_available or self._cache_only:
                    self._write_cached(ctx)
                    return ctx

                description = event_dict.get("description", "")
                if description:
                    try:
                        resp = self._brave.search(
                            f"{description} market impact futures ES S&P",
                            count=5,
                        )
                        if resp.results:
                            ctx.analyst_narrative = self._extract_from_results(
                                resp.results,
                                ["market", "futures", "S&P", "impact", "reaction", "risk"],
                            )
                            ctx.market_reaction_5min = self._extract_from_results(
                                resp.results,
                                ["futures fell", "futures rose", "stocks", "ES", "NQ"],
                            )
                    except Exception as e:
                        logger.warning("Brave search failed for %s %s: %s", event_type, date, e)

                self._write_cached(ctx)
                return ctx

        except Exception as e:
            logger.warning("Event enrichment failed for %s %s: %s", event_type, date, e)
            return RichEventContext(
                date=date,
                event_type=event_type or "UNKNOWN",
                actual_value=actual,
                expected_value=expected,
            )

    def enrich_all_events(self, events: list[dict]) -> list[RichEventContext]:
        """Batch enrich a list of events with 1s rate limiting between API calls.

        Args:
            events: List of event dicts.

        Returns:
            List of RichEventContext objects, one per input event.
        """
        results = []
        for i, event in enumerate(events):
            ctx = self.enrich_event(event)
            results.append(ctx)

            # Rate limit only on non-cached enrichments to avoid unnecessary delays
            if i < len(events) - 1 and self._brave_available and not self._cache_only:
                event_type = (event.get("event_type") or "").upper()
                date = event.get("date", "")
                # If we just fetched (not served from cache), wait 1s
                key = self._cache_key(event_type, date)
                if key in self._cache:
                    time.sleep(1.0)

        return results
