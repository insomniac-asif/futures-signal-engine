"""Historical events dataset builder.

Builds a SQLite table of high-impact macro events (CPI, NFP, FOMC, etc.)
with actual/expected values and 1-hour price moves from existing 1-min data.

Data sources:
  1. FRED API (free, no key needed) — CPI, NFP, Fed Funds dates + values
  2. Brave Search API — political/geopolitical events, market shocks

Usage:
    from src.intelligence.events_dataset import EventsDatasetBuilder
    builder = EventsDatasetBuilder("data/events.db")
    builder.build_fred_events()  # Free, automated
    builder.build_brave_events()  # Uses Brave API key
"""

from __future__ import annotations

import json
import logging
import sqlite3
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any
from urllib.request import urlopen
from urllib.error import HTTPError

logger = logging.getLogger(__name__)

# FRED series IDs for key economic indicators
FRED_SERIES = {
    "CPI": "CPIAUCSL",           # Consumer Price Index
    "CORE_CPI": "CPILFESL",     # Core CPI (ex food & energy)
    "NFP": "PAYEMS",             # Nonfarm Payrolls
    "UNEMPLOYMENT": "UNRATE",    # Unemployment Rate
    "FED_FUNDS": "FEDFUNDS",    # Federal Funds Rate
    "GDP": "GDP",                # Gross Domestic Product
    "PPI": "PPIACO",            # Producer Price Index
}

# Known FOMC meeting dates (2010-2025) — FRED doesn't have these directly
# We store the ones we know; Brave Search fills gaps
FOMC_DATES_SAMPLE = [
    # 2024
    "2024-01-31", "2024-03-20", "2024-05-01", "2024-06-12",
    "2024-07-31", "2024-09-18", "2024-11-07", "2024-12-18",
    # 2023
    "2023-02-01", "2023-03-22", "2023-05-03", "2023-06-14",
    "2023-07-26", "2023-09-20", "2023-11-01", "2023-12-13",
    # 2022
    "2022-01-26", "2022-03-16", "2022-05-04", "2022-06-15",
    "2022-07-27", "2022-09-21", "2022-11-02", "2022-12-14",
]

DB_SCHEMA = """
CREATE TABLE IF NOT EXISTS events (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    date TEXT NOT NULL,
    event_type TEXT NOT NULL,
    description TEXT,
    actual_value REAL,
    expected_value REAL,
    surprise_direction TEXT,  -- 'hot', 'cold', 'inline', 'unknown'
    es_move_1h REAL,
    nq_move_1h REAL,
    gc_move_1h REAL,
    source TEXT,  -- 'fred', 'brave', 'manual'
    raw_data TEXT,  -- JSON blob for additional context
    created_at TEXT DEFAULT CURRENT_TIMESTAMP,
    UNIQUE(date, event_type)
);

CREATE INDEX IF NOT EXISTS idx_events_date ON events(date);
CREATE INDEX IF NOT EXISTS idx_events_type ON events(event_type);
"""


@dataclass
class MacroEvent:
    """A single macro event record."""
    date: str
    event_type: str
    description: str = ""
    actual_value: float | None = None
    expected_value: float | None = None
    surprise_direction: str = "unknown"
    es_move_1h: float | None = None
    nq_move_1h: float | None = None
    gc_move_1h: float | None = None
    source: str = "manual"
    raw_data: dict[str, Any] | None = None


class EventsDatasetBuilder:
    """Builds and manages the historical events SQLite database."""

    def __init__(self, db_path: str = "data/events.db"):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    def _init_db(self) -> None:
        with sqlite3.connect(self.db_path) as conn:
            conn.executescript(DB_SCHEMA)

    def _insert_event(self, event: MacroEvent) -> bool:
        """Insert an event, returning True if new (not duplicate)."""
        try:
            with sqlite3.connect(self.db_path) as conn:
                conn.execute(
                    """INSERT OR IGNORE INTO events
                    (date, event_type, description, actual_value, expected_value,
                     surprise_direction, es_move_1h, nq_move_1h, gc_move_1h,
                     source, raw_data)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                    (
                        event.date, event.event_type, event.description,
                        event.actual_value, event.expected_value,
                        event.surprise_direction,
                        event.es_move_1h, event.nq_move_1h, event.gc_move_1h,
                        event.source,
                        json.dumps(event.raw_data) if event.raw_data else None,
                    ),
                )
                return conn.total_changes > 0
        except sqlite3.Error as e:
            logger.error("Failed to insert event %s %s: %s", event.date, event.event_type, e)
            return False

    # ── FRED API (free, no key needed) ───────────────────────────

    def build_fred_events(self, start_date: str = "2010-01-01") -> int:
        """Fetch economic release dates from FRED API.

        Returns count of new events inserted.
        """
        count = 0
        for event_type, series_id in FRED_SERIES.items():
            try:
                new = self._fetch_fred_series(series_id, event_type, start_date)
                count += new
                logger.info("FRED %s: %d new events", event_type, new)
            except Exception:
                logger.exception("Failed to fetch FRED series %s", series_id)

        # Add known FOMC dates
        for date_str in FOMC_DATES_SAMPLE:
            event = MacroEvent(
                date=date_str,
                event_type="FOMC",
                description=f"FOMC rate decision {date_str}",
                source="manual",
            )
            if self._insert_event(event):
                count += 1

        logger.info("FRED build complete: %d total new events", count)
        return count

    def _fetch_fred_series(
        self, series_id: str, event_type: str, start_date: str
    ) -> int:
        """Fetch a single FRED series and insert release dates as events."""
        url = (
            f"https://api.stlouisfed.org/fred/series/observations"
            f"?series_id={series_id}"
            f"&observation_start={start_date}"
            f"&file_type=json"
            f"&api_key=DEMO_KEY"  # FRED allows DEMO_KEY for basic access
        )

        try:
            with urlopen(url, timeout=30) as resp:
                data = json.loads(resp.read().decode("utf-8"))
        except HTTPError as e:
            if e.code == 429:
                logger.warning("FRED rate limited for %s — try again later", series_id)
                return 0
            raise

        observations = data.get("observations", [])
        count = 0
        prev_value = None

        for obs in observations:
            date = obs.get("date", "")
            value_str = obs.get("value", ".")
            if value_str == "." or not date:
                continue

            try:
                value = float(value_str)
            except ValueError:
                continue

            # Determine surprise direction from month-over-month change
            surprise = "unknown"
            if prev_value is not None:
                change = value - prev_value
                if event_type in ("CPI", "CORE_CPI", "PPI"):
                    surprise = "hot" if change > 0 else "cold" if change < 0 else "inline"
                elif event_type == "NFP":
                    surprise = "hot" if change > 100 else "cold" if change < -100 else "inline"
                elif event_type == "UNEMPLOYMENT":
                    surprise = "cold" if change > 0 else "hot" if change < 0 else "inline"

            event = MacroEvent(
                date=date,
                event_type=event_type,
                description=f"{event_type} release: {value}",
                actual_value=value,
                expected_value=prev_value,  # Previous as proxy for expected
                surprise_direction=surprise,
                source="fred",
                raw_data={"series_id": series_id, "raw_value": value_str},
            )
            if self._insert_event(event):
                count += 1
            prev_value = value

        return count

    # ── Brave Search API ─────────────────────────────────────────

    def build_brave_events(self, event_queries: list[str] | None = None) -> int:
        """Search Brave for geopolitical/market events and add to dataset.

        Args:
            event_queries: Custom queries. If None, uses default high-impact list.

        Returns count of new events inserted.
        """
        from src.intelligence.brave_client import BraveSearchClient
        client = BraveSearchClient()

        if event_queries is None:
            event_queries = [
                "COVID market crash March 2020 futures",
                "SVB collapse March 2023 bank run",
                "Russia Ukraine invasion February 2022 market impact",
                "US China trade war tariffs 2018 2019",
                "Federal Reserve taper tantrum 2013",
                "Brexit vote June 2016 market reaction",
                "US government shutdown 2018 2019",
                "Trump tariff announcement 2018 S&P futures",
                "Fed emergency rate cut 2020 COVID",
                "Inflation surprise 2022 CPI hot",
            ]

        count = 0
        for query in event_queries:
            try:
                response = client.search(query, count=3)
                if response.error:
                    logger.warning("Brave search failed for '%s': %s", query, response.error)
                    continue

                # Extract event from top result
                if response.results:
                    top = response.results[0]
                    # Try to extract date from description or title
                    event = MacroEvent(
                        date=self._extract_date(top.description) or "unknown",
                        event_type="GEOPOLITICAL",
                        description=f"{top.title}: {top.description[:200]}",
                        source="brave",
                        raw_data={"query": query, "url": top.url},
                    )
                    if event.date != "unknown" and self._insert_event(event):
                        count += 1
            except Exception:
                logger.exception("Failed Brave search for '%s'", query)

        logger.info("Brave build complete: %d new events", count)
        return count

    def _extract_date(self, text: str) -> str | None:
        """Try to extract a date from text. Returns YYYY-MM-DD or None."""
        import re
        # Try YYYY-MM-DD pattern
        match = re.search(r"\d{4}-\d{2}-\d{2}", text)
        if match:
            return match.group()
        # Try "Month DD, YYYY" pattern
        months = {
            "january": "01", "february": "02", "march": "03", "april": "04",
            "may": "05", "june": "06", "july": "07", "august": "08",
            "september": "09", "october": "10", "november": "11", "december": "12",
        }
        match = re.search(
            r"(january|february|march|april|may|june|july|august|september|october|november|december)\s+(\d{1,2}),?\s+(\d{4})",
            text.lower(),
        )
        if match:
            month = months[match.group(1)]
            day = match.group(2).zfill(2)
            year = match.group(3)
            return f"{year}-{month}-{day}"
        return None

    # ── Price move computation ───────────────────────────────────

    def compute_price_moves(self, data_dir: str = "data/historical") -> int:
        """Compute 1-hour price moves after each event from 1-min data.

        Reads parquet files from data_dir for ES, NQ, GC.
        Updates events table with es_move_1h, nq_move_1h, gc_move_1h.

        Returns count of events updated.
        """
        import pandas as pd

        count = 0
        instruments = {"ES": "es_move_1h", "NQ": "nq_move_1h", "GC": "gc_move_1h"}

        for inst, col in instruments.items():
            parquet_path = Path(data_dir) / f"{inst}_5m.parquet"
            if not parquet_path.exists():
                logger.warning("No parquet for %s at %s", inst, parquet_path)
                continue

            try:
                df = pd.read_parquet(parquet_path)
                if df.empty:
                    continue

                # Ensure datetime index
                if not isinstance(df.index, pd.DatetimeIndex):
                    if "datetime" in df.columns:
                        df = df.set_index("datetime")
                    elif "timestamp" in df.columns:
                        df = df.set_index("timestamp")

                with sqlite3.connect(self.db_path) as conn:
                    events = conn.execute(
                        f"SELECT id, date FROM events WHERE {col} IS NULL"
                    ).fetchall()

                for event_id, date_str in events:
                    try:
                        # Find price at event date open (9:30 ET) and +1h
                        event_date = pd.Timestamp(date_str)
                        mask = df.index.date == event_date.date()
                        day_data = df[mask]
                        if len(day_data) < 13:  # Need at least 1hr of 5-min bars
                            continue

                        price_at_event = float(day_data["close"].iloc[0])
                        price_1h_later = float(day_data["close"].iloc[min(12, len(day_data) - 1)])
                        move = price_1h_later - price_at_event

                        with sqlite3.connect(self.db_path) as conn:
                            conn.execute(
                                f"UPDATE events SET {col} = ? WHERE id = ?",
                                (move, event_id),
                            )
                            count += 1
                    except Exception:
                        continue

            except Exception:
                logger.exception("Failed to compute moves for %s", inst)

        logger.info("Price moves computed: %d updates", count)
        return count

    # ── Query helpers ────────────────────────────────────────────

    def get_events(
        self,
        event_type: str | None = None,
        start_date: str | None = None,
        end_date: str | None = None,
    ) -> list[dict[str, Any]]:
        """Query events from the database."""
        query = "SELECT * FROM events WHERE 1=1"
        params: list[Any] = []

        if event_type:
            query += " AND event_type = ?"
            params.append(event_type)
        if start_date:
            query += " AND date >= ?"
            params.append(start_date)
        if end_date:
            query += " AND date <= ?"
            params.append(end_date)

        query += " ORDER BY date"

        with sqlite3.connect(self.db_path) as conn:
            conn.row_factory = sqlite3.Row
            rows = conn.execute(query, params).fetchall()
            return [dict(r) for r in rows]

    def get_event_count(self) -> dict[str, int]:
        """Return count of events by type."""
        with sqlite3.connect(self.db_path) as conn:
            rows = conn.execute(
                "SELECT event_type, COUNT(*) FROM events GROUP BY event_type ORDER BY COUNT(*) DESC"
            ).fetchall()
            return {r[0]: r[1] for r in rows}
