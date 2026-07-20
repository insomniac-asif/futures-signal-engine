"""Blow-and-reset drawdown manager — tracks combined P&L across all sims.

Lucid's EOD trailing drawdown is $2,000.

Operational drawdown protocol:
  SAFE:      combined P&L > -$1,500
  WARNING:   combined P&L between -$1,500 and -$1,750 (review + diagnose, $500 buffer zone)
  HARD_PAUSE: combined P&L between -$1,750 and -$2,000 (stop trading, investigate, $250 margin left)
  BLOWN:     combined P&L <= -$2,000 (close all positions, RESET equity, signals KEEP firing)

Key behavior: The system NEVER stops generating signals. On blow:
  1. Log blow event to account_blows table
  2. Close all open positions at current price
  3. Reset equity to $50,000, P&L to $0
  4. Continue — sims keep running, brain keeps scoring

Usage:
    from src.risk.drawdown_manager import DrawdownManager, DrawdownStatus
    mgr = DrawdownManager()
    mgr.update_realized(pnl=-150)
    mgr.update_positions({"ES": {"upnl": -200}, "NQ": {"upnl": 100}})
    status = mgr.check_drawdown()
"""

from __future__ import annotations

import json
import logging
import sqlite3
import uuid
from dataclasses import dataclass, field
from datetime import date, datetime
from enum import Enum
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

logger = logging.getLogger(__name__)

ET = ZoneInfo("US/Eastern")

# Operational drawdown thresholds (Lucid's actual limit is $2,000)
WARNING_THRESHOLD = -1500.0   # $500 buffer — review and diagnose
HARD_PAUSE_THRESHOLD = -1750.0  # $250 margin left — stop trading, investigate
BLOW_THRESHOLD = -2000.0      # Lucid's limit — close all, reset, continue
STARTING_EQUITY = 50000.0

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
DB_PATH = PROJECT_ROOT / "data" / "analytics.db"


class DrawdownStatus(str, Enum):
    SAFE = "SAFE"
    WARNING = "WARNING"
    BLOWN = "BLOWN"


@dataclass
class DrawdownState:
    """Current drawdown state snapshot."""
    status: DrawdownStatus
    realized_pnl: float
    unrealized_pnl: float
    combined_pnl: float
    per_instrument_upnl: dict[str, float]
    remaining_to_warning: float
    remaining_to_blow: float
    equity: float
    blow_count: int
    days_since_last_blow: int
    clean_streak_days: int
    message: str


@dataclass
class BlowEvent:
    """Record of an account blow."""
    blow_id: str
    blow_timestamp: datetime
    total_pnl_at_blow: float
    realized_pnl: float
    unrealized_pnl: float
    open_positions_json: str
    trigger: str  # 'trailing_drawdown' or 'daily_cap'


class DrawdownManager:
    """Tracks combined P&L with blow-and-reset model.

    The brain is the portfolio manager. Sims are ensemble models.
    When the brain blows, it resets but sims keep generating predictions.
    """

    def __init__(
        self,
        warning_threshold: float = WARNING_THRESHOLD,
        blow_threshold: float = BLOW_THRESHOLD,
        starting_equity: float = STARTING_EQUITY,
    ) -> None:
        self.warning_threshold = warning_threshold
        self.blow_threshold = blow_threshold
        self.starting_equity = starting_equity

        self._equity: float = starting_equity
        self._realized_pnl: float = 0.0
        self._positions: dict[str, dict[str, Any]] = {}
        self._peak_equity: float = starting_equity
        self._last_status: DrawdownStatus = DrawdownStatus.SAFE

        # Blow tracking
        self._blow_count: int = 0
        self._last_blow_date: date | None = None
        self._blow_history: list[BlowEvent] = []

        # Load blow history from DB
        self._load_blow_history()

    @property
    def realized_pnl(self) -> float:
        return self._realized_pnl

    @property
    def unrealized_pnl(self) -> float:
        return sum(
            pos.get("upnl", 0) for pos in self._positions.values()
        )

    @property
    def combined_pnl(self) -> float:
        return self._realized_pnl + self.unrealized_pnl

    @property
    def equity(self) -> float:
        return self._equity + self.combined_pnl

    def update_realized(self, pnl: float) -> None:
        """Add to today's realized P&L (called when a trade closes)."""
        self._realized_pnl += pnl

    def set_realized(self, pnl: float) -> None:
        """Set today's total realized P&L (from sim aggregation)."""
        self._realized_pnl = pnl

    def update_positions(self, positions: dict[str, dict[str, Any]]) -> None:
        """Update all open position data."""
        self._positions = dict(positions)

    def check_drawdown(self) -> DrawdownState:
        """Check current drawdown status.

        Returns DrawdownState. NEVER blocks signals — only reports status.
        Blow detection and reset must be called explicitly via trigger_blow().
        """
        combined = self.combined_pnl
        per_inst = self.get_per_instrument_upnl()

        remaining_warn = self.warning_threshold - combined
        remaining_blow = self.blow_threshold - combined

        # Calculate days since last blow
        today_et = datetime.now(ET).date()
        days_since = 0
        clean_streak = 0
        if self._last_blow_date:
            days_since = (today_et - self._last_blow_date).days
            clean_streak = days_since
        else:
            # No blows ever — show 0 (no meaningful streak to report yet)
            clean_streak = 0

        if combined <= self.blow_threshold:
            status = DrawdownStatus.BLOWN
            message = (
                f"BLOWN: combined P&L ${combined:,.0f} | "
                f"Blow #{self._blow_count + 1} | Resetting to ${self.starting_equity:,.0f}"
            )
        elif combined <= self.warning_threshold:
            status = DrawdownStatus.WARNING
            message = (
                f"DRAWDOWN WARNING: ${combined:,.0f} | "
                f"${abs(remaining_blow):,.0f} remaining before blow | "
                f"Signals still active"
            )
        else:
            status = DrawdownStatus.SAFE
            blow_info = ""
            if self._blow_count > 0:
                blow_info = f" | Blown {self._blow_count}x | {days_since}d clean"
            message = f"Safe: ${combined:,.0f} combined P&L{blow_info}"

        if status != self._last_status:
            logger.info("Drawdown status changed: %s -> %s", self._last_status.value, status.value)
            self._last_status = status

        return DrawdownState(
            status=status,
            realized_pnl=self._realized_pnl,
            unrealized_pnl=self.unrealized_pnl,
            combined_pnl=combined,
            per_instrument_upnl=per_inst,
            remaining_to_warning=abs(remaining_warn) if combined > self.warning_threshold else 0,
            remaining_to_blow=abs(remaining_blow) if combined > self.blow_threshold else 0,
            equity=self.equity,
            blow_count=self._blow_count,
            days_since_last_blow=days_since,
            clean_streak_days=clean_streak,
            message=message,
        )

    def should_blow(self) -> bool:
        """Check if combined P&L has breached blow threshold."""
        return self.combined_pnl <= self.blow_threshold

    def trigger_blow(self, trigger: str = "trailing_drawdown") -> BlowEvent:
        """Execute a blow event: log it, then reset.

        Args:
            trigger: Why the blow happened ('trailing_drawdown' or 'daily_cap').

        Returns:
            BlowEvent record of the blow.
        """
        blow_id = f"BLOW_{uuid.uuid4().hex[:12]}"
        now = datetime.now(ET)

        event = BlowEvent(
            blow_id=blow_id,
            blow_timestamp=now,
            total_pnl_at_blow=self.combined_pnl,
            realized_pnl=self._realized_pnl,
            unrealized_pnl=self.unrealized_pnl,
            open_positions_json=json.dumps(
                {k: v for k, v in self._positions.items()},
                default=str,
            ),
            trigger=trigger,
        )

        logger.critical(
            "ACCOUNT BLOWN #%d: P&L $%.0f (realized $%.0f + unrealized $%.0f) | trigger=%s",
            self._blow_count + 1, self.combined_pnl,
            self._realized_pnl, self.unrealized_pnl, trigger,
        )

        # Log to DB
        self._save_blow_event(event)

        # Update tracking
        self._blow_count += 1
        self._last_blow_date = now.date()
        self._blow_history.append(event)

        # RESET — equity back to starting, P&L zeroed
        self._equity = self.starting_equity
        self._realized_pnl = 0.0
        self._positions.clear()
        self._peak_equity = self.starting_equity
        self._last_status = DrawdownStatus.SAFE

        logger.info(
            "Account reset to $%.0f — signals continue, sims continue",
            self.starting_equity,
        )

        return event

    def get_positions_to_close(self) -> list[str]:
        """Return list of instrument keys with open positions (for blow cleanup)."""
        return list(self._positions.keys())

    def get_per_instrument_upnl(self) -> dict[str, float]:
        """Per-instrument unrealized P&L breakdown."""
        return {
            inst: pos.get("upnl", 0)
            for inst, pos in self._positions.items()
        }

    def preview_signal_risk(
        self,
        signal_stop_loss_dollars: float,
        instrument: str = "",
    ) -> dict[str, Any]:
        """Preview what happens if we take this signal and it stops out."""
        potential = self.combined_pnl - abs(signal_stop_loss_dollars)
        would_warn = potential <= self.warning_threshold
        would_blow = potential <= self.blow_threshold

        return {
            "current_combined_pnl": self.combined_pnl,
            "signal_max_loss": -abs(signal_stop_loss_dollars),
            "potential_drawdown": potential,
            "would_trigger_warning": would_warn,
            "would_trigger_blow": would_blow,
            "risk_label": (
                "BLOW_RISK" if would_blow else
                "DANGER" if would_warn else
                "SAFE"
            ),
        }

    def reset_daily(self) -> None:
        """Reset daily P&L tracking (NOT a blow reset — just new day)."""
        self._realized_pnl = 0.0
        self._positions.clear()
        self._last_status = DrawdownStatus.SAFE
        logger.info("Drawdown manager: new day reset (not a blow)")

    def get_blow_history(self) -> list[dict[str, Any]]:
        """Return all blow events for dashboard display."""
        return [
            {
                "blow_id": e.blow_id,
                "timestamp": e.blow_timestamp.isoformat(),
                "date": e.blow_timestamp.strftime("%Y-%m-%d"),
                "time": e.blow_timestamp.strftime("%H:%M ET"),
                "total_pnl": round(e.total_pnl_at_blow, 2),
                "realized_pnl": round(e.realized_pnl, 2),
                "unrealized_pnl": round(e.unrealized_pnl, 2),
                "open_positions": e.open_positions_json,
                "trigger": e.trigger,
            }
            for e in self._blow_history
        ]

    def get_blow_stats(self) -> dict[str, Any]:
        """Compute blow statistics for dashboard."""
        if not self._blow_history:
            today = datetime.now(ET).date()
            return {
                "total_blows": 0,
                "avg_days_between_blows": 0,
                "longest_clean_streak": 0,
                "shortest_time_to_blow": 0,
                "days_since_last_blow": 0,
                "clean_streak_text": "No blows recorded",
            }

        today = datetime.now(ET).date()
        blow_dates = sorted(e.blow_timestamp.date() for e in self._blow_history)
        total = len(blow_dates)

        # Days between consecutive blows
        gaps = []
        for i in range(1, len(blow_dates)):
            gaps.append((blow_dates[i] - blow_dates[i - 1]).days)

        avg_gap = sum(gaps) / len(gaps) if gaps else 0
        longest = max(gaps) if gaps else (today - blow_dates[0]).days
        shortest = min(gaps) if gaps else 0
        days_since = (today - blow_dates[-1]).days

        return {
            "total_blows": total,
            "avg_days_between_blows": round(avg_gap, 1),
            "longest_clean_streak": longest,
            "shortest_time_to_blow": shortest,
            "days_since_last_blow": days_since,
            "clean_streak_text": (
                f"Blown {total}x | {days_since}d clean"
                if total > 0 else "No blows"
            ),
        }

    def to_dict(self) -> dict[str, Any]:
        """Serialize for API/dashboard consumption."""
        state = self.check_drawdown()
        stats = self.get_blow_stats()
        return {
            "status": state.status.value,
            "realized_pnl": round(state.realized_pnl, 2),
            "unrealized_pnl": round(state.unrealized_pnl, 2),
            "combined_pnl": round(state.combined_pnl, 2),
            "per_instrument_upnl": {
                k: round(v, 2) for k, v in state.per_instrument_upnl.items()
            },
            "remaining_to_warning": round(state.remaining_to_warning, 2),
            "remaining_to_blow": round(state.remaining_to_blow, 2),
            "equity": round(state.equity, 2),
            "warning_threshold": self.warning_threshold,
            "blow_threshold": self.blow_threshold,
            "blow_count": state.blow_count,
            "days_since_last_blow": state.days_since_last_blow,
            "clean_streak_days": state.clean_streak_days,
            "message": state.message,
            "blow_stats": stats,
            "blow_history": self.get_blow_history(),
        }

    # ── SQLite persistence ──────────────────────────────────────────

    def _ensure_table(self) -> None:
        """Create account_blows table if it doesn't exist."""
        try:
            db_path = DB_PATH
            db_path.parent.mkdir(parents=True, exist_ok=True)
            conn = sqlite3.connect(str(db_path))
            conn.execute("""
                CREATE TABLE IF NOT EXISTS account_blows (
                    blow_id TEXT PRIMARY KEY,
                    blow_timestamp DATETIME NOT NULL,
                    total_pnl_at_blow REAL NOT NULL,
                    realized_pnl REAL NOT NULL,
                    unrealized_pnl REAL NOT NULL,
                    open_positions_json TEXT,
                    trigger TEXT NOT NULL
                )
            """)
            conn.commit()
            conn.close()
        except Exception:
            logger.debug("Failed to create account_blows table", exc_info=True)

    def _save_blow_event(self, event: BlowEvent) -> None:
        """Persist a blow event to SQLite."""
        self._ensure_table()
        try:
            conn = sqlite3.connect(str(DB_PATH))
            conn.execute(
                """INSERT OR REPLACE INTO account_blows
                   (blow_id, blow_timestamp, total_pnl_at_blow, realized_pnl,
                    unrealized_pnl, open_positions_json, trigger)
                   VALUES (?, ?, ?, ?, ?, ?, ?)""",
                (
                    event.blow_id,
                    event.blow_timestamp.isoformat(),
                    event.total_pnl_at_blow,
                    event.realized_pnl,
                    event.unrealized_pnl,
                    event.open_positions_json,
                    event.trigger,
                ),
            )
            conn.commit()
            conn.close()
        except Exception:
            logger.exception("Failed to save blow event to DB")

    def _load_blow_history(self) -> None:
        """Load blow history from SQLite on startup."""
        self._ensure_table()
        try:
            conn = sqlite3.connect(str(DB_PATH))
            rows = conn.execute(
                "SELECT * FROM account_blows ORDER BY blow_timestamp"
            ).fetchall()
            conn.close()

            for row in rows:
                event = BlowEvent(
                    blow_id=row[0],
                    blow_timestamp=datetime.fromisoformat(row[1]),
                    total_pnl_at_blow=row[2],
                    realized_pnl=row[3],
                    unrealized_pnl=row[4],
                    open_positions_json=row[5] or "{}",
                    trigger=row[6],
                )
                self._blow_history.append(event)

            self._blow_count = len(self._blow_history)
            if self._blow_history:
                self._last_blow_date = self._blow_history[-1].blow_timestamp.date()
                logger.info(
                    "Loaded %d blow events (last: %s)",
                    self._blow_count, self._last_blow_date,
                )
        except Exception:
            logger.debug("Failed to load blow history", exc_info=True)
