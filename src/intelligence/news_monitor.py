"""Live news monitor for market-moving events.

Runs on the always-on e2-medium VM. Triggers:
  - 8:00 AM ET: pre-market scan
  - On HMM regime change detected by signal engine
  - On VIX spike > 25
  - Manual trigger via Discord command

When triggered:
  1. Brave Search for relevant news
  2. Parse for high-impact events (CPI, FOMC, NFP, geopolitical)
  3. If high-impact found → produce context_score (0-100)
  4. Context score attaches to next signal via market_context

Cost: $0 beyond existing Brave API key usage.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from datetime import datetime, time
from typing import Any

logger = logging.getLogger(__name__)

# High-impact keyword patterns and their base impact scores
EVENT_PATTERNS = {
    r"\b(CPI|consumer price)\b": ("CPI", 85),
    r"\b(NFP|nonfarm|non-farm|payroll)\b": ("NFP", 80),
    r"\b(FOMC|federal reserve|fed rate|rate decision)\b": ("FOMC", 90),
    r"\b(GDP|gross domestic)\b": ("GDP", 70),
    r"\b(PPI|producer price)\b": ("PPI", 65),
    r"\b(tariff|trade war|sanctions)\b": ("TARIFF", 75),
    r"\b(war|invasion|military|missile)\b": ("GEOPOLITICAL", 80),
    r"\b(bank.?run|collapse|default|crisis)\b": ("CRISIS", 90),
    r"\b(shutdown|debt ceiling)\b": ("POLITICAL", 60),
    r"\b(VIX|volatility.?spike)\b": ("VOLATILITY", 70),
}


@dataclass
class NewsAlert:
    """A detected news event with impact assessment."""
    event_type: str
    headline: str
    description: str
    impact_score: int  # 0-100
    source_url: str
    detected_at: datetime
    instruments_affected: list[str]  # ["ES", "NQ", "GC"]


@dataclass
class MarketContext:
    """Context score and details for signal enrichment."""
    context_score: int  # 0-100, higher = more macro context supporting the trade
    alerts: list[NewsAlert]
    summary: str
    regime_note: str = ""


class NewsMonitor:
    """Monitors for market-moving news using Brave Search API.

    Designed to run on the always-on VM, NOT the laptop.
    """

    def __init__(self):
        from src.intelligence.brave_client import BraveSearchClient
        self.client = BraveSearchClient()
        self._last_scan_results: list[NewsAlert] = []

    def scan(self, trigger: str = "manual") -> MarketContext:
        """Run a news scan and return market context.

        Args:
            trigger: What triggered this scan — "premarket", "regime_change",
                     "vix_spike", "manual", "scheduled"

        Returns:
            MarketContext with aggregated context_score and alerts.
        """
        alerts: list[NewsAlert] = []

        # Pre-market general scan
        response = self.client.pre_market_scan()
        if not response.error:
            for result in response.results:
                alert = self._classify_result(result)
                if alert:
                    alerts.append(alert)

        # Specific instrument scans
        for query in [
            "S&P 500 futures ES news today",
            "gold futures GC news today",
        ]:
            response = self.client.search(query, count=3, freshness="pd")
            if not response.error:
                for result in response.results:
                    alert = self._classify_result(result)
                    if alert:
                        alerts.append(alert)

        # Deduplicate by event_type
        seen_types: set[str] = set()
        unique_alerts: list[NewsAlert] = []
        for alert in sorted(alerts, key=lambda a: a.impact_score, reverse=True):
            if alert.event_type not in seen_types:
                unique_alerts.append(alert)
                seen_types.add(alert.event_type)

        self._last_scan_results = unique_alerts

        # Compute aggregate context score
        if not unique_alerts:
            context_score = 50  # Neutral — no news is modestly bullish
            summary = "No high-impact news detected"
        else:
            # Weighted average of top alerts, capped at 100
            context_score = min(
                100,
                sum(a.impact_score for a in unique_alerts[:3]) // max(len(unique_alerts[:3]), 1),
            )
            summaries = [f"{a.event_type}: {a.headline[:60]}" for a in unique_alerts[:3]]
            summary = " | ".join(summaries)

        logger.info(
            "News scan [%s]: %d alerts, context_score=%d",
            trigger, len(unique_alerts), context_score,
        )

        return MarketContext(
            context_score=context_score,
            alerts=unique_alerts,
            summary=summary,
        )

    def _classify_result(self, result) -> NewsAlert | None:
        """Classify a search result as a high-impact event or None."""
        text = f"{result.title} {result.description}".lower()

        for pattern, (event_type, base_score) in EVENT_PATTERNS.items():
            if re.search(pattern, text, re.IGNORECASE):
                # Determine affected instruments
                instruments = ["ES", "NQ"]  # Most events affect equities
                if event_type in ("GEOPOLITICAL", "CRISIS", "TARIFF"):
                    instruments.append("GC")  # Gold reacts to geopolitical risk
                elif "gold" in text or "gc" in text:
                    instruments = ["GC"]

                return NewsAlert(
                    event_type=event_type,
                    headline=result.title[:120],
                    description=result.description[:300],
                    impact_score=base_score,
                    source_url=result.url,
                    detected_at=datetime.now(),
                    instruments_affected=instruments,
                )

        return None

    def should_scan_now(self) -> tuple[bool, str]:
        """Check if it's time for a scheduled scan.

        Returns (should_scan, trigger_reason).
        """
        now = datetime.now()
        t = now.time()

        # Pre-market scan at 8:00 AM ET (Mon-Fri)
        if now.weekday() < 5 and time(8, 0) <= t <= time(8, 5):
            return True, "premarket"

        return False, ""

    def get_last_alerts(self) -> list[NewsAlert]:
        """Return alerts from the most recent scan."""
        return self._last_scan_results
