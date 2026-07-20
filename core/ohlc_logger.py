"""OHLC Logger — TheBrain's memory.

Records price bars, ticks, level tests, signal outcomes, and session stats
to SQLite so TheBrain can analyze patterns in real-time instead of operating
with amnesia on each scan cycle.

Database: data/market_memory.db
"""

from __future__ import annotations

import json
import logging
import sqlite3
from datetime import datetime, date, timedelta
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

DB_PATH = Path(__file__).resolve().parent.parent / "data" / "market_memory.db"

_SCHEMA = """
CREATE TABLE IF NOT EXISTS bars (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    timestamp TEXT NOT NULL,
    instrument TEXT NOT NULL,
    timeframe TEXT NOT NULL,  -- '1m', '5m'
    open REAL, high REAL, low REAL, close REAL, volume REAL,
    UNIQUE(timestamp, instrument, timeframe)
);

CREATE TABLE IF NOT EXISTS price_ticks (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    timestamp TEXT NOT NULL,
    instrument TEXT NOT NULL,
    price REAL NOT NULL,
    source TEXT  -- 'alpaca', 'yfinance', 'polygon'
);

CREATE TABLE IF NOT EXISTS level_tests (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    timestamp TEXT NOT NULL,
    instrument TEXT NOT NULL,
    level_type TEXT NOT NULL,  -- 'onl', 'onh', 'pdh', 'pdc', etc.
    level_price REAL NOT NULL,
    test_price REAL NOT NULL,  -- price when test happened
    result TEXT NOT NULL,  -- 'rejected', 'broken', 'testing'
    distance_atr REAL  -- how close price got (in ATR units)
);

CREATE TABLE IF NOT EXISTS signal_outcomes (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    timestamp TEXT NOT NULL,
    instrument TEXT NOT NULL,
    strategy TEXT NOT NULL,
    direction TEXT NOT NULL,
    tier TEXT,
    entry_price REAL,
    stop_price REAL,
    target_price REAL,
    live_price_at_signal REAL,
    outcome TEXT DEFAULT 'pending',  -- 'pending', 'win', 'loss', 'expired'
    pnl REAL,
    closed_at TEXT,
    session TEXT,
    level_type TEXT
);

CREATE TABLE IF NOT EXISTS session_stats (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    date TEXT NOT NULL,
    session TEXT NOT NULL,
    instrument TEXT NOT NULL,
    open_price REAL, high_price REAL, low_price REAL, close_price REAL,
    range_points REAL,
    avg_volume REAL,
    regime TEXT,
    UNIQUE(date, session, instrument)
);

CREATE INDEX IF NOT EXISTS idx_bars_inst_tf ON bars(instrument, timeframe, timestamp);
CREATE INDEX IF NOT EXISTS idx_ticks_inst ON price_ticks(instrument, timestamp);
CREATE INDEX IF NOT EXISTS idx_levels_inst ON level_tests(instrument, level_type, timestamp);
CREATE INDEX IF NOT EXISTS idx_signals_strat ON signal_outcomes(strategy, instrument, timestamp);
"""


class OHLCLogger:
    """TheBrain's memory — records and queries market data."""

    def __init__(self, db_path: Path | str | None = None):
        self._db_path = Path(db_path) if db_path else DB_PATH
        self._db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    def _init_db(self):
        with self._connect() as conn:
            conn.executescript(_SCHEMA)

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self._db_path), timeout=5)
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA busy_timeout=3000")
        conn.row_factory = sqlite3.Row
        return conn

    # ── Write methods ──────────────────────────────────────────

    def log_bar(self, instrument: str, timeframe: str, timestamp: str,
                open: float, high: float, low: float, close: float, volume: float) -> None:
        """Log a completed OHLCV bar."""
        try:
            with self._connect() as conn:
                conn.execute(
                    "INSERT OR IGNORE INTO bars (timestamp, instrument, timeframe, open, high, low, close, volume) VALUES (?,?,?,?,?,?,?,?)",
                    (timestamp, instrument, timeframe, open, high, low, close, volume)
                )
        except Exception:
            logger.debug("Failed to log bar", exc_info=True)

    def log_bars_bulk(self, instrument: str, timeframe: str, bars: list[dict]) -> int:
        """Bulk insert bars from a DataFrame. Returns count inserted."""
        try:
            with self._connect() as conn:
                count = 0
                for bar in bars:
                    try:
                        conn.execute(
                            "INSERT OR IGNORE INTO bars (timestamp, instrument, timeframe, open, high, low, close, volume) VALUES (?,?,?,?,?,?,?,?)",
                            (bar["timestamp"], instrument, timeframe, bar["open"], bar["high"], bar["low"], bar["close"], bar.get("volume", 0))
                        )
                        count += 1
                    except sqlite3.IntegrityError:
                        pass
                return count
        except Exception:
            logger.debug("Failed to bulk log bars", exc_info=True)
            return 0

    def log_price(self, instrument: str, price: float, source: str = "") -> None:
        """Log a price tick from Alpaca/yfinance."""
        try:
            ts = datetime.now().isoformat()
            with self._connect() as conn:
                conn.execute(
                    "INSERT INTO price_ticks (timestamp, instrument, price, source) VALUES (?,?,?,?)",
                    (ts, instrument, price, source)
                )
        except Exception:
            logger.debug("Failed to log price tick", exc_info=True)

    def log_level_test(self, instrument: str, level_type: str, level_price: float,
                       test_price: float, result: str, distance_atr: float = 0.0) -> None:
        """Log when price tests a key level."""
        try:
            ts = datetime.now().isoformat()
            with self._connect() as conn:
                conn.execute(
                    "INSERT INTO level_tests (timestamp, instrument, level_type, level_price, test_price, result, distance_atr) VALUES (?,?,?,?,?,?,?)",
                    (ts, instrument, level_type, level_price, test_price, result, distance_atr)
                )
        except Exception:
            logger.debug("Failed to log level test", exc_info=True)

    def log_signal(self, instrument: str, strategy: str, direction: str, tier: str,
                   entry: float, stop: float, target: float, live_price: float,
                   session: str = "", level_type: str = "") -> int:
        """Log a signal. Returns the row ID for later outcome update."""
        try:
            ts = datetime.now().isoformat()
            with self._connect() as conn:
                cur = conn.execute(
                    "INSERT INTO signal_outcomes (timestamp, instrument, strategy, direction, tier, entry_price, stop_price, target_price, live_price_at_signal, session, level_type) VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                    (ts, instrument, strategy, direction, tier, entry, stop, target, live_price, session, level_type)
                )
                return cur.lastrowid
        except Exception:
            logger.debug("Failed to log signal", exc_info=True)
            return 0

    def update_signal_outcome(self, signal_id: int, outcome: str, pnl: float = 0.0) -> None:
        """Update signal outcome when trade closes."""
        try:
            with self._connect() as conn:
                conn.execute(
                    "UPDATE signal_outcomes SET outcome=?, pnl=?, closed_at=? WHERE id=?",
                    (outcome, pnl, datetime.now().isoformat(), signal_id)
                )
        except Exception:
            logger.debug("Failed to update signal outcome", exc_info=True)

    def log_session_stats(self, date_str: str, session: str, instrument: str,
                          open_p: float, high_p: float, low_p: float, close_p: float,
                          avg_volume: float = 0, regime: str = "") -> None:
        """Log session summary stats."""
        try:
            range_pts = high_p - low_p
            with self._connect() as conn:
                conn.execute(
                    "INSERT OR REPLACE INTO session_stats (date, session, instrument, open_price, high_price, low_price, close_price, range_points, avg_volume, regime) VALUES (?,?,?,?,?,?,?,?,?,?)",
                    (date_str, session, instrument, open_p, high_p, low_p, close_p, range_pts, avg_volume, regime)
                )
        except Exception:
            logger.debug("Failed to log session stats", exc_info=True)

    # ── Read methods (TheBrain queries these) ──────────────────

    def get_recent_bars(self, instrument: str, timeframe: str = "5m", n_bars: int = 12) -> list[dict]:
        """Get last N bars for an instrument. Returns list of dicts."""
        try:
            with self._connect() as conn:
                rows = conn.execute(
                    "SELECT timestamp, open, high, low, close, volume FROM bars WHERE instrument=? AND timeframe=? ORDER BY timestamp DESC LIMIT ?",
                    (instrument, timeframe, n_bars)
                ).fetchall()
                return [dict(r) for r in reversed(rows)]  # chronological order
        except Exception:
            return []

    def get_level_test_history(self, instrument: str, level_type: str, lookback_days: int = 30) -> dict:
        """How often does this level type hold vs break?"""
        try:
            cutoff = (datetime.now() - timedelta(days=lookback_days)).isoformat()
            with self._connect() as conn:
                rows = conn.execute(
                    "SELECT result, COUNT(*) as cnt FROM level_tests WHERE instrument=? AND level_type=? AND timestamp>? GROUP BY result",
                    (instrument, level_type, cutoff)
                ).fetchall()
                results = {r["result"]: r["cnt"] for r in rows}
                total = sum(results.values())
                return {
                    "total_tests": total,
                    "reject_count": results.get("rejected", 0),
                    "break_count": results.get("broken", 0),
                    "reject_rate": results.get("rejected", 0) / max(total, 1),
                    "break_rate": results.get("broken", 0) / max(total, 1),
                }
        except Exception:
            return {"total_tests": 0, "reject_count": 0, "break_count": 0, "reject_rate": 0.5, "break_rate": 0.5}

    def get_signal_outcomes(self, strategy: str = "", instrument: str = "", lookback_days: int = 60) -> dict:
        """Live win rate for a strategy. Not backtest — actual results."""
        try:
            cutoff = (datetime.now() - timedelta(days=lookback_days)).isoformat()
            conditions = ["timestamp > ?", "outcome IN ('win', 'loss')"]
            params: list = [cutoff]
            if strategy:
                conditions.append("strategy = ?")
                params.append(strategy)
            if instrument:
                conditions.append("instrument = ?")
                params.append(instrument)

            where = " AND ".join(conditions)
            with self._connect() as conn:
                rows = conn.execute(f"SELECT outcome, pnl FROM signal_outcomes WHERE {where}", params).fetchall()
                if not rows:
                    return {"trades": 0, "wins": 0, "wr": 0, "pf": 0, "avg_win": 0, "avg_loss": 0}

                wins = [r for r in rows if r["outcome"] == "win"]
                losses = [r for r in rows if r["outcome"] == "loss"]
                total_win = sum(r["pnl"] for r in wins) if wins else 0
                total_loss = abs(sum(r["pnl"] for r in losses)) if losses else 0

                return {
                    "trades": len(rows),
                    "wins": len(wins),
                    "wr": len(wins) / len(rows) * 100 if rows else 0,
                    "pf": total_win / max(total_loss, 0.01),
                    "avg_win": total_win / max(len(wins), 1),
                    "avg_loss": total_loss / max(len(losses), 1),
                }
        except Exception:
            return {"trades": 0, "wins": 0, "wr": 0, "pf": 0, "avg_win": 0, "avg_loss": 0}

    def get_session_profile(self, instrument: str, session: str, lookback_days: int = 30) -> dict:
        """Typical range, direction, volume for this session."""
        try:
            cutoff = (datetime.now() - timedelta(days=lookback_days)).strftime("%Y-%m-%d")
            with self._connect() as conn:
                rows = conn.execute(
                    "SELECT * FROM session_stats WHERE instrument=? AND session=? AND date>=? ORDER BY date DESC",
                    (instrument, session, cutoff)
                ).fetchall()
                if not rows:
                    return {"sessions": 0, "avg_range": 0, "avg_volume": 0, "up_pct": 50}

                ranges = [r["range_points"] for r in rows if r["range_points"]]
                up_days = sum(1 for r in rows if r["close_price"] and r["open_price"] and r["close_price"] > r["open_price"])
                volumes = [r["avg_volume"] for r in rows if r["avg_volume"]]

                return {
                    "sessions": len(rows),
                    "avg_range": sum(ranges) / max(len(ranges), 1),
                    "avg_volume": sum(volumes) / max(len(volumes), 1),
                    "up_pct": up_days / len(rows) * 100 if rows else 50,
                }
        except Exception:
            return {"sessions": 0, "avg_range": 0, "avg_volume": 0, "up_pct": 50}

    def get_price_at_time(self, instrument: str, minutes_ago: int = 5) -> float | None:
        """Get the price from N minutes ago."""
        try:
            cutoff = (datetime.now() - timedelta(minutes=minutes_ago)).isoformat()
            with self._connect() as conn:
                row = conn.execute(
                    "SELECT price FROM price_ticks WHERE instrument=? AND timestamp<=? ORDER BY timestamp DESC LIMIT 1",
                    (instrument, cutoff)
                ).fetchone()
                return row["price"] if row else None
        except Exception:
            return None

    def cleanup_old_ticks(self, keep_hours: int = 24) -> int:
        """Delete price ticks older than N hours to keep DB size manageable."""
        try:
            cutoff = (datetime.now() - timedelta(hours=keep_hours)).isoformat()
            with self._connect() as conn:
                cur = conn.execute("DELETE FROM price_ticks WHERE timestamp < ?", (cutoff,))
                return cur.rowcount
        except Exception:
            return 0
