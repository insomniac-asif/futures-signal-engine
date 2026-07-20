"""SQLite analytics + projects database for the futures sim system.

Two logical stores in one file (data/analytics.db):
- Analytics tables: signals, blocked signals, trade features
- Projects tables: cross-project trades, signals, snapshots, heartbeats
  (mirrors QQQBot's projects.db schema for dashboard ingest API)
"""

from __future__ import annotations

import json
import sqlite3
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

logger = logging.getLogger(__name__)

DB_PATH = Path(__file__).resolve().parent.parent / "data" / "analytics.db"

_SCHEMA = """
-- ─── Analytics tables ───────────────────────────────────────────
CREATE TABLE IF NOT EXISTS signal_log (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    timestamp TEXT NOT NULL,
    sim_id TEXT,
    instrument TEXT,
    signal_mode TEXT,
    direction TEXT,
    conviction_score REAL,
    entry_price REAL,
    stop_price REAL,
    target_price REAL,
    risk_reward REAL,
    regime TEXT,
    session TEXT,
    outcome TEXT,         -- 'entered', 'blocked', 'skipped'
    block_reason TEXT,
    metadata TEXT DEFAULT '{}'
);

CREATE TABLE IF NOT EXISTS sim_snapshots (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    timestamp TEXT NOT NULL,
    sim_id TEXT NOT NULL,
    balance REAL,
    peak_balance REAL,
    drawdown REAL,
    pnl REAL,
    win_rate REAL,
    total_trades INTEGER,
    open_trades INTEGER,
    is_dead INTEGER DEFAULT 0,
    daily_loss REAL DEFAULT 0
);

-- ─── Projects tables (cross-project ingest) ─────────────────────
CREATE TABLE IF NOT EXISTS project_trades (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    project TEXT NOT NULL,
    timestamp TEXT NOT NULL,
    instrument TEXT,
    direction TEXT,
    side TEXT,
    size REAL,
    entry_price REAL,
    exit_price REAL,
    pnl REAL,
    pnl_pct REAL,
    status TEXT DEFAULT 'closed',
    strategy TEXT,
    sim_id TEXT,
    metadata TEXT DEFAULT '{}'
);

CREATE TABLE IF NOT EXISTS project_signals (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    project TEXT NOT NULL,
    timestamp TEXT NOT NULL,
    signal_type TEXT,
    instrument TEXT,
    direction TEXT,
    confidence REAL,
    timeframe TEXT,
    source TEXT,
    metadata TEXT DEFAULT '{}'
);

CREATE TABLE IF NOT EXISTS project_snapshots (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    project TEXT NOT NULL,
    timestamp TEXT NOT NULL,
    daily_pnl REAL DEFAULT 0,
    cumulative_pnl REAL DEFAULT 0,
    win_rate REAL,
    total_trades INTEGER DEFAULT 0,
    open_positions INTEGER DEFAULT 0,
    balance REAL,
    metadata TEXT DEFAULT '{}'
);

CREATE TABLE IF NOT EXISTS project_heartbeats (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    project TEXT NOT NULL,
    timestamp TEXT NOT NULL,
    status TEXT DEFAULT 'online',
    version TEXT,
    uptime_seconds REAL,
    metadata TEXT DEFAULT '{}'
);
"""

_INDEXES = """
CREATE INDEX IF NOT EXISTS idx_signal_log_ts ON signal_log(timestamp);
CREATE INDEX IF NOT EXISTS idx_signal_log_sim ON signal_log(sim_id);
CREATE INDEX IF NOT EXISTS idx_sim_snap_ts ON sim_snapshots(timestamp);
CREATE INDEX IF NOT EXISTS idx_sim_snap_sim ON sim_snapshots(sim_id);
CREATE INDEX IF NOT EXISTS idx_proj_trades_proj ON project_trades(project);
CREATE INDEX IF NOT EXISTS idx_proj_signals_proj ON project_signals(project);
CREATE INDEX IF NOT EXISTS idx_proj_snap_proj ON project_snapshots(project);
CREATE INDEX IF NOT EXISTS idx_proj_hb_proj ON project_heartbeats(project);
"""


class AnalyticsDB:
    """WAL-mode SQLite store for analytics and cross-project data."""

    def __init__(self, db_path: Path | str | None = None) -> None:
        self.db_path = Path(db_path) if db_path else DB_PATH
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path))
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA synchronous=NORMAL")
        return conn

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.executescript(_SCHEMA)
            conn.executescript(_INDEXES)
            conn.commit()

    # ─── Signal logging ──────────────────────────────────────────

    def log_signal(
        self,
        sim_id: str,
        instrument: str,
        signal_mode: str,
        direction: str,
        conviction: float,
        entry_price: float,
        stop_price: float,
        target_price: float,
        risk_reward: float,
        outcome: str,
        block_reason: str = "",
        regime: str = "",
        session: str = "",
        metadata: dict | None = None,
    ) -> int:
        with self._connect() as conn:
            cur = conn.execute(
                """INSERT INTO signal_log
                   (timestamp, sim_id, instrument, signal_mode, direction,
                    conviction_score, entry_price, stop_price, target_price,
                    risk_reward, regime, session, outcome, block_reason, metadata)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (
                    datetime.now(timezone.utc).isoformat(),
                    sim_id, instrument, signal_mode, direction,
                    conviction, entry_price, stop_price, target_price,
                    risk_reward, regime, session, outcome, block_reason,
                    json.dumps(metadata or {}),
                ),
            )
            conn.commit()
            return cur.lastrowid

    def log_sim_snapshot(self, sim_id: str, stats: dict[str, Any]) -> None:
        with self._connect() as conn:
            conn.execute(
                """INSERT INTO sim_snapshots
                   (timestamp, sim_id, balance, peak_balance, drawdown,
                    pnl, win_rate, total_trades, open_trades, is_dead, daily_loss)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (
                    datetime.now(timezone.utc).isoformat(),
                    sim_id,
                    stats.get("balance", 0),
                    stats.get("peak_balance", 0),
                    stats.get("drawdown", 0),
                    stats.get("pnl", 0),
                    stats.get("win_rate", 0),
                    stats.get("total_trades", 0),
                    stats.get("open_trades", 0),
                    1 if stats.get("is_dead") else 0,
                    stats.get("daily_loss", 0),
                ),
            )
            conn.commit()

    def get_recent_signals(self, limit: int = 100) -> list[dict]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM signal_log ORDER BY id DESC LIMIT ?", (limit,)
            ).fetchall()
            return [dict(r) for r in rows]

    # ─── Projects ingest ─────────────────────────────────────────

    def ingest_project_data(self, project: str, payload: dict[str, Any]) -> dict[str, int]:
        """Ingest data from a remote project (crypto, qqq, etc.).

        Args:
            project: Project name.
            payload: Dict with optional keys: trades, signals, snapshot, heartbeat.

        Returns:
            Dict with counts of ingested items.
        """
        counts = {"trades": 0, "signals": 0, "snapshots": 0, "heartbeats": 0}
        now = datetime.now(timezone.utc).isoformat()

        with self._connect() as conn:
            # Trades
            for trade in payload.get("trades", []):
                conn.execute(
                    """INSERT INTO project_trades
                       (project, timestamp, instrument, direction, side, size,
                        entry_price, exit_price, pnl, pnl_pct, status, strategy, sim_id, metadata)
                       VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                    (
                        project,
                        trade.get("timestamp", trade.get("entry_time", now)),
                        trade.get("instrument", ""),
                        trade.get("direction", ""),
                        trade.get("side", ""),
                        trade.get("size", 0),
                        trade.get("entry_price", 0),
                        trade.get("exit_price"),
                        trade.get("pnl"),
                        trade.get("pnl_pct"),
                        trade.get("status", "closed"),
                        trade.get("strategy", ""),
                        trade.get("sim_id", ""),
                        json.dumps(trade.get("metadata", {})),
                    ),
                )
                counts["trades"] += 1

            # Signals
            for sig in payload.get("signals", []):
                conn.execute(
                    """INSERT INTO project_signals
                       (project, timestamp, signal_type, instrument, direction,
                        confidence, timeframe, source, metadata)
                       VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                    (
                        project,
                        sig.get("timestamp", now),
                        sig.get("signal_type", ""),
                        sig.get("instrument", ""),
                        sig.get("direction", ""),
                        sig.get("confidence"),
                        sig.get("timeframe", ""),
                        sig.get("source", ""),
                        json.dumps(sig.get("metadata", {})),
                    ),
                )
                counts["signals"] += 1

            # Snapshot
            snap = payload.get("snapshot")
            if snap:
                conn.execute(
                    """INSERT INTO project_snapshots
                       (project, timestamp, daily_pnl, cumulative_pnl, win_rate,
                        total_trades, open_positions, balance, metadata)
                       VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                    (
                        project,
                        snap.get("timestamp", now),
                        snap.get("daily_pnl", 0),
                        snap.get("cumulative_pnl", 0),
                        snap.get("win_rate"),
                        snap.get("total_trades", 0),
                        snap.get("open_positions", 0),
                        snap.get("balance"),
                        json.dumps(snap.get("metadata", {})),
                    ),
                )
                counts["snapshots"] += 1

            # Heartbeat
            hb = payload.get("heartbeat")
            if hb:
                conn.execute(
                    """INSERT INTO project_heartbeats
                       (project, timestamp, status, version, uptime_seconds, metadata)
                       VALUES (?, ?, ?, ?, ?, ?)""",
                    (
                        project,
                        hb.get("timestamp", now),
                        hb.get("status", "online"),
                        hb.get("version", ""),
                        hb.get("uptime_seconds"),
                        json.dumps(hb.get("metadata", {})),
                    ),
                )
                counts["heartbeats"] += 1

            conn.commit()

        return counts

    # ─── Projects queries ────────────────────────────────────────

    def get_project_status(self, project: Optional[str] = None) -> list[dict]:
        with self._connect() as conn:
            if project:
                rows = conn.execute(
                    """SELECT project,
                              MAX(timestamp) as last_seen,
                              COUNT(*) as trade_count,
                              SUM(pnl) as total_pnl
                       FROM project_trades WHERE project = ? GROUP BY project""",
                    (project,),
                ).fetchall()
            else:
                rows = conn.execute(
                    """SELECT project,
                              MAX(timestamp) as last_seen,
                              COUNT(*) as trade_count,
                              SUM(pnl) as total_pnl
                       FROM project_trades GROUP BY project"""
                ).fetchall()
            return [dict(r) for r in rows]

    def get_project_trades(self, project: Optional[str] = None, limit: int = 100) -> list[dict]:
        with self._connect() as conn:
            if project:
                rows = conn.execute(
                    "SELECT * FROM project_trades WHERE project = ? ORDER BY id DESC LIMIT ?",
                    (project, limit),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM project_trades ORDER BY id DESC LIMIT ?", (limit,)
                ).fetchall()
            return [dict(r) for r in rows]

    def get_project_signals(self, project: Optional[str] = None, limit: int = 100) -> list[dict]:
        with self._connect() as conn:
            if project:
                rows = conn.execute(
                    "SELECT * FROM project_signals WHERE project = ? ORDER BY id DESC LIMIT ?",
                    (project, limit),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM project_signals ORDER BY id DESC LIMIT ?", (limit,)
                ).fetchall()
            return [dict(r) for r in rows]

    def get_project_snapshots(self, project: Optional[str] = None, limit: int = 50) -> list[dict]:
        with self._connect() as conn:
            if project:
                rows = conn.execute(
                    "SELECT * FROM project_snapshots WHERE project = ? ORDER BY id DESC LIMIT ?",
                    (project, limit),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM project_snapshots ORDER BY id DESC LIMIT ?", (limit,)
                ).fetchall()
            return [dict(r) for r in rows]

    def get_project_health(self) -> list[dict]:
        with self._connect() as conn:
            rows = conn.execute(
                """SELECT project, status, timestamp, version, uptime_seconds
                   FROM project_heartbeats
                   WHERE id IN (SELECT MAX(id) FROM project_heartbeats GROUP BY project)
                   ORDER BY project"""
            ).fetchall()
            return [dict(r) for r in rows]
