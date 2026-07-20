"""Trade journal — SQLite-backed trade logging with metadata."""

from __future__ import annotations

import logging
import sqlite3
from datetime import datetime, date
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

try:
    from dashboard_reporter import ProjectReporter as _ProjectReporter
    _reporter: _ProjectReporter | None = None
except ImportError:
    _reporter = None


def _get_reporter() -> Any:
    """Lazy-init the dashboard reporter for futures trades."""
    global _reporter
    if _reporter is None:
        try:
            from dashboard_reporter import ProjectReporter
            _reporter = ProjectReporter(project="futures")
        except Exception:
            pass
    return _reporter

DB_PATH = Path(__file__).resolve().parent.parent.parent / "data" / "journal.db"


def _get_conn(db_path: Path | str | None = None) -> sqlite3.Connection:
    """Get a SQLite connection, creating the table if needed."""
    path = Path(db_path) if db_path else DB_PATH
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(path))
    conn.row_factory = sqlite3.Row
    conn.execute("""
        CREATE TABLE IF NOT EXISTS trades (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp TEXT NOT NULL,
            instrument TEXT NOT NULL,
            direction TEXT NOT NULL,
            setup_type TEXT NOT NULL,
            entry_price REAL NOT NULL,
            exit_price REAL,
            stop_price REAL,
            target_price REAL,
            contracts INTEGER DEFAULT 1,
            pnl REAL,
            grade TEXT,
            notes TEXT,
            conviction_score REAL,
            exit_reason TEXT,
            hold_time_seconds INTEGER,
            created_at TEXT DEFAULT (datetime('now'))
        )
    """)
    conn.commit()
    return conn


def log_trade(
    timestamp: str | datetime,
    instrument: str,
    direction: str,
    setup_type: str,
    entry_price: float,
    exit_price: float | None = None,
    stop_price: float | None = None,
    target_price: float | None = None,
    contracts: int = 1,
    pnl: float | None = None,
    grade: str | None = None,
    notes: str | None = None,
    conviction_score: float | None = None,
    exit_reason: str | None = None,
    hold_time_seconds: int | None = None,
    db_path: Path | str | None = None,
) -> int:
    """Log a trade to the journal.

    Args:
        timestamp: Trade entry time.
        instrument: ES, NQ, GC.
        direction: LONG or SHORT.
        setup_type: ORB, VWAP_REVERSION, etc.
        entry_price: Entry price.
        exit_price: Exit price (None if still open).
        stop_price: Stop loss price.
        target_price: Target price.
        contracts: Number of contracts.
        pnl: Realized P&L.
        grade: Self-grade A/B/C/D/F.
        notes: Free-form notes.
        conviction_score: Signal conviction score.
        exit_reason: STOP, TARGET, EOD, MANUAL.
        hold_time_seconds: How long the trade was held.
        db_path: Override database path.

    Returns:
        Row ID of the inserted trade.
    """
    conn = _get_conn(db_path)
    ts = timestamp.isoformat() if isinstance(timestamp, datetime) else str(timestamp)
    cursor = conn.execute(
        """INSERT INTO trades
           (timestamp, instrument, direction, setup_type, entry_price,
            exit_price, stop_price, target_price, contracts, pnl,
            grade, notes, conviction_score, exit_reason, hold_time_seconds)
           VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
        (ts, instrument, direction, setup_type, entry_price,
         exit_price, stop_price, target_price, contracts, pnl,
         grade, notes, conviction_score, exit_reason, hold_time_seconds),
    )
    conn.commit()
    row_id = cursor.lastrowid
    conn.close()

    # Report to dashboard API
    reporter = _get_reporter()
    if reporter:
        try:
            reporter.log_trade({
                "instrument": instrument,
                "direction": direction.lower(),
                "size": contracts,
                "entry_price": entry_price,
                "exit_price": exit_price,
                "pnl": pnl,
                "entry_time": ts,
                "exit_time": ts,
                "metadata": {
                    "setup_type": setup_type,
                    "stop_price": stop_price,
                    "target_price": target_price,
                    "grade": grade,
                    "conviction_score": conviction_score,
                    "exit_reason": exit_reason,
                    "hold_time_seconds": hold_time_seconds,
                    "notes": notes,
                    "journal_id": row_id,
                },
            })
        except Exception:
            logger.debug("Failed to report trade to dashboard", exc_info=True)

    return row_id


def get_trades(
    instrument: str | None = None,
    setup_type: str | None = None,
    start_date: str | date | None = None,
    end_date: str | date | None = None,
    limit: int = 200,
    db_path: Path | str | None = None,
) -> list[dict[str, Any]]:
    """Query trades from the journal.

    Args:
        instrument: Filter by instrument.
        setup_type: Filter by setup type.
        start_date: Filter trades on or after this date.
        end_date: Filter trades on or before this date.
        limit: Maximum rows to return.
        db_path: Override database path.

    Returns:
        List of trade dicts.
    """
    conn = _get_conn(db_path)
    query = "SELECT * FROM trades WHERE 1=1"
    params: list[Any] = []

    if instrument:
        query += " AND instrument = ?"
        params.append(instrument)
    if setup_type:
        query += " AND setup_type = ?"
        params.append(setup_type)
    if start_date:
        query += " AND timestamp >= ?"
        params.append(str(start_date))
    if end_date:
        query += " AND timestamp <= ?"
        params.append(str(end_date) + "T23:59:59")

    query += " ORDER BY timestamp DESC LIMIT ?"
    params.append(limit)

    rows = conn.execute(query, params).fetchall()
    conn.close()
    return [dict(r) for r in rows]


def update_trade(
    trade_id: int,
    db_path: Path | str | None = None,
    auto_grade: bool = True,
    **kwargs: Any,
) -> None:
    """Update fields on an existing trade.

    When a trade is closed (exit_price and pnl are set) and no manual grade
    is provided, the grader auto-computes a grade based on plan adherence.

    Args:
        trade_id: Row ID to update.
        db_path: Override database path.
        auto_grade: If True, auto-grade when closing a trade without a manual grade.
        **kwargs: Fields to update (exit_price, pnl, grade, notes, etc.).
    """
    if not kwargs:
        return

    # Auto-grade if closing a trade (has exit_price/pnl) and no manual grade
    if auto_grade and "grade" not in kwargs and ("exit_price" in kwargs or "pnl" in kwargs):
        try:
            conn = _get_conn(db_path)
            row = conn.execute("SELECT * FROM trades WHERE id = ?", (trade_id,)).fetchone()
            conn.close()
            if row:
                trade_dict = dict(row)
                trade_dict.update(kwargs)
                from src.journal.grader import grade_trade
                result = grade_trade(trade_dict)
                kwargs["grade"] = result.grade
                logger.info(
                    "Auto-graded trade %d: %s (%d/100) — %s",
                    trade_id, result.grade, result.score, result.notes,
                )
        except Exception:
            logger.debug("Auto-grading failed for trade %d", trade_id, exc_info=True)

    conn = _get_conn(db_path)
    sets = ", ".join(f"{k} = ?" for k in kwargs)
    vals = list(kwargs.values()) + [trade_id]
    conn.execute(f"UPDATE trades SET {sets} WHERE id = ?", vals)
    conn.commit()
    conn.close()


def delete_trade(trade_id: int, db_path: Path | str | None = None) -> None:
    """Delete a trade from the journal.

    Args:
        trade_id: Row ID to delete.
        db_path: Override database path.
    """
    conn = _get_conn(db_path)
    conn.execute("DELETE FROM trades WHERE id = ?", (trade_id,))
    conn.commit()
    conn.close()
