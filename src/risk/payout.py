"""Payout cycle tracker — tracks profitable days and payout eligibility.

Lucid LucidFlex 50K payout rules:
- Need 5 profitable days per payout cycle
- Must be net profitable overall for the cycle
- First $10K at 100% split, then 90/10
- A profitable day = any day with net positive P&L (even $1 counts)
"""

from __future__ import annotations

import logging
import sqlite3
from dataclasses import dataclass, field
from datetime import date, datetime
from pathlib import Path

logger = logging.getLogger(__name__)

DEFAULT_DB_PATH = Path(__file__).resolve().parent.parent.parent / "data" / "risk_state.db"


@dataclass
class DailyPnl:
    """A single day's P&L record."""
    date: date
    pnl: float
    trade_count: int = 0

    @property
    def is_profitable(self) -> bool:
        """Whether this day was profitable (P&L > 0)."""
        return self.pnl > 0


@dataclass
class PayoutState:
    """Current payout cycle state.

    Attributes:
        cycle_number: Which payout cycle we're on (1-indexed).
        profitable_days: Number of profitable days in this cycle.
        profitable_days_needed: How many profitable days are needed.
        total_pnl: Net P&L for this cycle.
        total_payout: Cumulative payouts taken across all cycles.
        current_split: Current payout split (1.0 = 100%, 0.9 = 90%).
        eligible: Whether a payout can be requested now.
        daily_records: List of daily P&L records for this cycle.
        days_until_eligible: How many more profitable days needed.
    """
    cycle_number: int
    profitable_days: int
    profitable_days_needed: int
    total_pnl: float
    total_payout: float
    current_split: float
    eligible: bool
    daily_records: list[DailyPnl]
    days_until_eligible: int


class PayoutTracker:
    """Tracks payout cycle progress and eligibility.

    Usage:
        tracker = PayoutTracker(
            min_profitable_days=5,
            first_10k_split=1.0,
            standard_split=0.9,
        )

        # After each trading day:
        tracker.record_day(date(2026, 3, 14), pnl=250.0, trade_count=3)
        state = tracker.get_state()

        if state.eligible:
            tracker.request_payout(amount=1000.0)
    """

    def __init__(
        self,
        min_profitable_days: int = 5,
        first_10k_split: float = 1.0,
        standard_split: float = 0.90,
    ) -> None:
        """Initialize payout tracker.

        Args:
            min_profitable_days: Profitable days required per payout cycle.
            first_10k_split: Split for first $10K in payouts (1.0 = 100%).
            standard_split: Split after first $10K (0.9 = 90/10).
        """
        self._min_profitable_days = min_profitable_days
        self._first_10k_split = first_10k_split
        self._standard_split = standard_split

        # State
        self._cycle_number = 1
        self._cycle_records: list[DailyPnl] = []
        self._total_payout: float = 0.0
        self._all_records: list[DailyPnl] = []

    def record_day(
        self, trading_date: date, pnl: float, trade_count: int = 0
    ) -> PayoutState:
        """Record a trading day's results.

        Args:
            trading_date: The trading date.
            pnl: Net P&L for the day.
            trade_count: Number of trades taken.

        Returns:
            Updated PayoutState.
        """
        record = DailyPnl(date=trading_date, pnl=pnl, trade_count=trade_count)
        self._cycle_records.append(record)
        self._all_records.append(record)

        state = self.get_state()
        if record.is_profitable:
            logger.info(
                "Profitable day #%d (+$%.0f) — %d more needed for payout",
                state.profitable_days, pnl, state.days_until_eligible,
            )
        else:
            logger.info(
                "Red day ($%.0f) — %d profitable days so far this cycle",
                pnl, state.profitable_days,
            )

        return state

    def request_payout(self, amount: float) -> float:
        """Process a payout request.

        Calculates the trader's share based on the current split and
        updates cumulative payout tracking.

        Args:
            amount: Gross payout amount requested.

        Returns:
            Trader's net payout after split.

        Raises:
            ValueError: If not eligible for payout or amount is invalid.
        """
        state = self.get_state()
        if not state.eligible:
            raise ValueError(
                f"Not eligible for payout. "
                f"Need {state.days_until_eligible} more profitable days "
                f"and must be net profitable (current: ${state.total_pnl:.0f})"
            )
        if amount <= 0:
            raise ValueError(f"Payout amount must be positive, got {amount}")

        split = self._current_split()
        net_payout = amount * split
        self._total_payout += net_payout

        logger.info(
            "Payout processed: $%.0f gross × %.0f%% split = $%.0f net. "
            "Total payouts: $%.0f",
            amount, split * 100, net_payout, self._total_payout,
        )

        # Start new cycle
        self._cycle_number += 1
        self._cycle_records = []

        return net_payout

    def get_state(self) -> PayoutState:
        """Get the current payout cycle state."""
        profitable_days = sum(1 for r in self._cycle_records if r.is_profitable)
        total_pnl = sum(r.pnl for r in self._cycle_records)
        days_until = max(0, self._min_profitable_days - profitable_days)

        eligible = (
            profitable_days >= self._min_profitable_days
            and total_pnl > 0
        )

        return PayoutState(
            cycle_number=self._cycle_number,
            profitable_days=profitable_days,
            profitable_days_needed=self._min_profitable_days,
            total_pnl=total_pnl,
            total_payout=self._total_payout,
            current_split=self._current_split(),
            eligible=eligible,
            daily_records=list(self._cycle_records),
            days_until_eligible=days_until,
        )

    def all_time_stats(self) -> dict[str, float]:
        """Calculate all-time trading statistics.

        Returns:
            Dict with total_days, profitable_days, win_rate, total_pnl,
            avg_daily_pnl, total_payout.
        """
        total_days = len(self._all_records)
        profitable_days = sum(1 for r in self._all_records if r.is_profitable)
        total_pnl = sum(r.pnl for r in self._all_records)

        return {
            "total_days": total_days,
            "profitable_days": profitable_days,
            "red_days": total_days - profitable_days,
            "day_win_rate": profitable_days / total_days if total_days > 0 else 0.0,
            "total_pnl": total_pnl,
            "avg_daily_pnl": total_pnl / total_days if total_days > 0 else 0.0,
            "total_payout": self._total_payout,
            "cycles_completed": self._cycle_number - 1,
        }

    def save_to_db(self, db_path: Path | None = None) -> None:
        """Persist payout state and daily records to SQLite.

        Args:
            db_path: Path to the SQLite database. Defaults to data/risk_state.db.
        """
        db_path = db_path or DEFAULT_DB_PATH
        db_path.parent.mkdir(parents=True, exist_ok=True)

        conn = sqlite3.connect(str(db_path))
        try:
            conn.execute("""
                CREATE TABLE IF NOT EXISTS payout_state (
                    id INTEGER PRIMARY KEY CHECK (id = 1),
                    cycle_number INTEGER NOT NULL,
                    total_payout REAL NOT NULL,
                    min_profitable_days INTEGER NOT NULL,
                    first_10k_split REAL NOT NULL,
                    standard_split REAL NOT NULL,
                    updated_at TEXT NOT NULL
                )
            """)
            conn.execute("""
                CREATE TABLE IF NOT EXISTS payout_daily_records (
                    date TEXT NOT NULL,
                    pnl REAL NOT NULL,
                    trade_count INTEGER NOT NULL,
                    cycle_number INTEGER NOT NULL,
                    PRIMARY KEY (date, cycle_number)
                )
            """)

            conn.execute("""
                INSERT OR REPLACE INTO payout_state
                    (id, cycle_number, total_payout, min_profitable_days,
                     first_10k_split, standard_split, updated_at)
                VALUES (1, ?, ?, ?, ?, ?, ?)
            """, (
                self._cycle_number, self._total_payout,
                self._min_profitable_days, self._first_10k_split,
                self._standard_split, datetime.now().isoformat(),
            ))

            for rec in self._all_records:
                cycle = self._cycle_number
                if rec in self._cycle_records:
                    cycle = self._cycle_number
                conn.execute("""
                    INSERT OR REPLACE INTO payout_daily_records
                        (date, pnl, trade_count, cycle_number)
                    VALUES (?, ?, ?, ?)
                """, (rec.date.isoformat(), rec.pnl, rec.trade_count, cycle))

            conn.commit()
            logger.info(
                "Payout state saved: cycle %d, total payout $%.0f",
                self._cycle_number, self._total_payout,
            )
        finally:
            conn.close()

    @classmethod
    def load_from_db(
        cls,
        min_profitable_days: int = 5,
        first_10k_split: float = 1.0,
        standard_split: float = 0.90,
        db_path: Path | None = None,
    ) -> PayoutTracker:
        """Load tracker state from SQLite, or create fresh if no data.

        Args:
            min_profitable_days: Profitable days per payout cycle.
            first_10k_split: Split for first $10K.
            standard_split: Split after first $10K.
            db_path: Path to the SQLite database.

        Returns:
            PayoutTracker with restored state.
        """
        db_path = db_path or DEFAULT_DB_PATH

        tracker = cls(
            min_profitable_days=min_profitable_days,
            first_10k_split=first_10k_split,
            standard_split=standard_split,
        )

        if not db_path.exists():
            return tracker

        conn = sqlite3.connect(str(db_path))
        try:
            row = conn.execute(
                "SELECT cycle_number, total_payout FROM payout_state WHERE id = 1"
            ).fetchone()

            if row:
                tracker._cycle_number = row[0]
                tracker._total_payout = row[1]

            daily_rows = conn.execute(
                "SELECT date, pnl, trade_count, cycle_number "
                "FROM payout_daily_records ORDER BY date"
            ).fetchall()

            for dr in daily_rows:
                rec = DailyPnl(
                    date=date.fromisoformat(dr[0]),
                    pnl=dr[1],
                    trade_count=dr[2],
                )
                tracker._all_records.append(rec)
                if dr[3] == tracker._cycle_number:
                    tracker._cycle_records.append(rec)

            if row:
                logger.info(
                    "Payout state restored: cycle %d, %d records, total payout $%.0f",
                    tracker._cycle_number, len(tracker._all_records),
                    tracker._total_payout,
                )
        except sqlite3.OperationalError:
            logger.debug("No payout state table found, starting fresh")
        finally:
            conn.close()

        return tracker

    def _current_split(self) -> float:
        """Determine current payout split based on total payouts taken."""
        if self._total_payout < 10_000:
            return self._first_10k_split
        return self._standard_split
