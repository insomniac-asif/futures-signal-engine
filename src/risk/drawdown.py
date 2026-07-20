"""EOD drawdown tracker that mirrors Lucid Trading rules.

Lucid uses End-of-Day trailing drawdown:
- Drawdown floor trails UP with new equity highs (never goes down)
- Evaluated at market close (16:00 ET)
- If EOD equity falls below the floor, account is breached

This tracker:
- Updates at EOD with the day's closing equity
- Alerts at configurable warning thresholds (30%, 50%, 75% of floor)
- Stores history for equity curve analysis
"""

from __future__ import annotations

import logging
import sqlite3
from dataclasses import dataclass, field
from datetime import date, datetime
from enum import Enum
from pathlib import Path

logger = logging.getLogger(__name__)

DEFAULT_DB_PATH = Path(__file__).resolve().parent.parent.parent / "data" / "risk_state.db"


class DrawdownStatus(str, Enum):
    """Drawdown health status."""
    SAFE = "SAFE"               # > 75% cushion remaining
    CAUTION = "CAUTION"         # 50-75% cushion remaining
    WARNING = "WARNING"         # 30-50% cushion remaining
    DANGER = "DANGER"           # < 30% cushion remaining
    BREACHED = "BREACHED"       # Below floor — account blown


@dataclass
class DrawdownState:
    """Current drawdown state snapshot.

    Attributes:
        equity: Current account equity.
        high_water_mark: Highest equity achieved (EOD basis).
        drawdown_floor: Current floor — equity must stay above this at EOD.
        max_drawdown: Maximum drawdown amount from config.
        cushion: Distance between current equity and floor.
        cushion_pct: Cushion as percentage of max drawdown.
        status: Health classification.
        days_tracked: Number of trading days tracked.
    """
    equity: float
    high_water_mark: float
    drawdown_floor: float
    max_drawdown: float
    cushion: float
    cushion_pct: float
    status: DrawdownStatus
    days_tracked: int


@dataclass
class DailyEquityRecord:
    """A single day's equity snapshot."""
    date: date
    eod_equity: float
    high_water_mark: float
    drawdown_floor: float
    daily_pnl: float
    cushion: float
    status: DrawdownStatus


class DrawdownTracker:
    """Tracks EOD equity and drawdown floor per Lucid rules.

    Usage:
        tracker = DrawdownTracker(
            starting_equity=50000,
            max_drawdown=2500,
        )

        # After each trading day:
        tracker.update_eod(date(2026, 3, 14), eod_equity=50300)
        state = tracker.get_state()
        print(f"Cushion: ${state.cushion:.0f} ({state.status.value})")
    """

    def __init__(
        self,
        starting_equity: float,
        max_drawdown: float,
        warning_thresholds: dict[DrawdownStatus, float] | None = None,
    ) -> None:
        """Initialize drawdown tracker.

        Args:
            starting_equity: Initial account equity.
            max_drawdown: Maximum drawdown allowed (dollar amount).
            warning_thresholds: Map of status to cushion percentage thresholds.
                Defaults to DANGER < 30%, WARNING < 50%, CAUTION < 75%, SAFE >= 75%.
        """
        self._starting_equity = starting_equity
        self._max_drawdown = max_drawdown
        self._equity = starting_equity
        self._high_water_mark = starting_equity
        self._drawdown_floor = starting_equity - max_drawdown
        self._history: list[DailyEquityRecord] = []

        self._thresholds = warning_thresholds or {
            DrawdownStatus.DANGER: 0.30,
            DrawdownStatus.WARNING: 0.50,
            DrawdownStatus.CAUTION: 0.75,
        }

    @property
    def equity(self) -> float:
        """Current account equity."""
        return self._equity

    @property
    def high_water_mark(self) -> float:
        """Highest EOD equity achieved."""
        return self._high_water_mark

    @property
    def drawdown_floor(self) -> float:
        """Current drawdown floor — EOD equity must stay above this."""
        return self._drawdown_floor

    @property
    def cushion(self) -> float:
        """Dollar distance between current equity and floor."""
        return self._equity - self._drawdown_floor

    @property
    def cushion_pct(self) -> float:
        """Cushion as percentage of max drawdown (0.0-1.0+)."""
        if self._max_drawdown <= 0:
            return 0.0
        return self.cushion / self._max_drawdown

    @property
    def history(self) -> list[DailyEquityRecord]:
        """List of daily equity records."""
        return list(self._history)

    def update_eod(self, trading_date: date, eod_equity: float) -> DrawdownState:
        """Update tracker with end-of-day equity.

        This is the critical daily update. The drawdown floor trails up
        when a new high water mark is set, but never moves down.

        Args:
            trading_date: The trading date.
            eod_equity: Account equity at market close.

        Returns:
            Updated DrawdownState.
        """
        prev_equity = self._equity
        daily_pnl = eod_equity - prev_equity

        self._equity = eod_equity

        # Trail the high water mark up
        if eod_equity > self._high_water_mark:
            self._high_water_mark = eod_equity
            # Floor trails up with new highs
            self._drawdown_floor = self._high_water_mark - self._max_drawdown

        status = self._classify_status()

        record = DailyEquityRecord(
            date=trading_date,
            eod_equity=eod_equity,
            high_water_mark=self._high_water_mark,
            drawdown_floor=self._drawdown_floor,
            daily_pnl=daily_pnl,
            cushion=self.cushion,
            status=status,
        )
        self._history.append(record)

        if status == DrawdownStatus.BREACHED:
            logger.critical(
                "DRAWDOWN BREACHED on %s! Equity: $%.0f, Floor: $%.0f",
                trading_date, eod_equity, self._drawdown_floor,
            )
        elif status == DrawdownStatus.DANGER:
            logger.warning(
                "DANGER: Equity $%.0f is within 30%% of floor $%.0f on %s",
                eod_equity, self._drawdown_floor, trading_date,
            )

        return self.get_state()

    def check_intraday(self, current_equity: float) -> DrawdownState:
        """Check drawdown status intraday (without updating history).

        Use this for real-time monitoring. Does NOT update the high water mark
        or floor — those only update at EOD.

        Args:
            current_equity: Current unrealized equity.

        Returns:
            Hypothetical DrawdownState if the day ended now.
        """
        hypothetical_cushion = current_equity - self._drawdown_floor
        hypothetical_pct = hypothetical_cushion / self._max_drawdown if self._max_drawdown > 0 else 0

        status = self._classify_status_for(hypothetical_pct, current_equity)

        return DrawdownState(
            equity=current_equity,
            high_water_mark=self._high_water_mark,
            drawdown_floor=self._drawdown_floor,
            max_drawdown=self._max_drawdown,
            cushion=hypothetical_cushion,
            cushion_pct=hypothetical_pct,
            status=status,
            days_tracked=len(self._history),
        )

    def get_state(self) -> DrawdownState:
        """Get the current drawdown state."""
        return DrawdownState(
            equity=self._equity,
            high_water_mark=self._high_water_mark,
            drawdown_floor=self._drawdown_floor,
            max_drawdown=self._max_drawdown,
            cushion=self.cushion,
            cushion_pct=self.cushion_pct,
            status=self._classify_status(),
            days_tracked=len(self._history),
        )

    def would_breach(self, potential_loss: float) -> bool:
        """Check if a potential loss would breach the drawdown floor.

        Args:
            potential_loss: Potential dollar loss (positive number).

        Returns:
            True if the loss would put equity at or below the floor.
        """
        return (self._equity - potential_loss) <= self._drawdown_floor

    def max_loss_before_breach(self) -> float:
        """Calculate the maximum loss before breaching the floor.

        Returns:
            Dollar amount that can be lost before breach.
        """
        return max(0, self.cushion)

    def save_to_db(self, db_path: Path | None = None) -> None:
        """Persist current state and history to SQLite.

        Args:
            db_path: Path to the SQLite database. Defaults to data/risk_state.db.
        """
        db_path = db_path or DEFAULT_DB_PATH
        db_path.parent.mkdir(parents=True, exist_ok=True)

        conn = sqlite3.connect(str(db_path))
        try:
            conn.execute("""
                CREATE TABLE IF NOT EXISTS drawdown_state (
                    id INTEGER PRIMARY KEY CHECK (id = 1),
                    equity REAL NOT NULL,
                    high_water_mark REAL NOT NULL,
                    drawdown_floor REAL NOT NULL,
                    max_drawdown REAL NOT NULL,
                    starting_equity REAL NOT NULL,
                    updated_at TEXT NOT NULL
                )
            """)
            conn.execute("""
                CREATE TABLE IF NOT EXISTS drawdown_history (
                    date TEXT PRIMARY KEY,
                    eod_equity REAL NOT NULL,
                    high_water_mark REAL NOT NULL,
                    drawdown_floor REAL NOT NULL,
                    daily_pnl REAL NOT NULL,
                    cushion REAL NOT NULL,
                    status TEXT NOT NULL
                )
            """)

            conn.execute("""
                INSERT OR REPLACE INTO drawdown_state
                    (id, equity, high_water_mark, drawdown_floor, max_drawdown,
                     starting_equity, updated_at)
                VALUES (1, ?, ?, ?, ?, ?, ?)
            """, (
                self._equity, self._high_water_mark, self._drawdown_floor,
                self._max_drawdown, self._starting_equity,
                datetime.now().isoformat(),
            ))

            for rec in self._history:
                conn.execute("""
                    INSERT OR REPLACE INTO drawdown_history
                        (date, eod_equity, high_water_mark, drawdown_floor,
                         daily_pnl, cushion, status)
                    VALUES (?, ?, ?, ?, ?, ?, ?)
                """, (
                    rec.date.isoformat(), rec.eod_equity, rec.high_water_mark,
                    rec.drawdown_floor, rec.daily_pnl, rec.cushion,
                    rec.status.value,
                ))

            conn.commit()
            logger.info("Drawdown state saved: equity=$%.0f, floor=$%.0f", self._equity, self._drawdown_floor)
        finally:
            conn.close()

    @classmethod
    def load_from_db(
        cls,
        starting_equity: float,
        max_drawdown: float,
        db_path: Path | None = None,
    ) -> DrawdownTracker:
        """Load tracker state from SQLite, or create fresh if no data.

        Args:
            starting_equity: Fallback starting equity if no saved state.
            max_drawdown: Maximum drawdown amount.
            db_path: Path to the SQLite database.

        Returns:
            DrawdownTracker with restored state.
        """
        db_path = db_path or DEFAULT_DB_PATH

        tracker = cls(starting_equity=starting_equity, max_drawdown=max_drawdown)

        if not db_path.exists():
            return tracker

        conn = sqlite3.connect(str(db_path))
        try:
            row = conn.execute(
                "SELECT equity, high_water_mark, drawdown_floor, max_drawdown, starting_equity "
                "FROM drawdown_state WHERE id = 1"
            ).fetchone()

            if row:
                tracker._equity = row[0]
                tracker._high_water_mark = row[1]
                tracker._drawdown_floor = row[2]
                tracker._max_drawdown = row[3]
                tracker._starting_equity = row[4]

            history_rows = conn.execute(
                "SELECT date, eod_equity, high_water_mark, drawdown_floor, "
                "daily_pnl, cushion, status FROM drawdown_history ORDER BY date"
            ).fetchall()

            for hr in history_rows:
                tracker._history.append(DailyEquityRecord(
                    date=date.fromisoformat(hr[0]),
                    eod_equity=hr[1],
                    high_water_mark=hr[2],
                    drawdown_floor=hr[3],
                    daily_pnl=hr[4],
                    cushion=hr[5],
                    status=DrawdownStatus(hr[6]),
                ))

            if row:
                logger.info(
                    "Drawdown state restored: equity=$%.0f, floor=$%.0f, %d days",
                    tracker._equity, tracker._drawdown_floor, len(tracker._history),
                )
        except sqlite3.OperationalError:
            logger.debug("No drawdown state table found, starting fresh")
        finally:
            conn.close()

        return tracker

    def _classify_status(self) -> DrawdownStatus:
        """Classify current status based on cushion percentage."""
        return self._classify_status_for(self.cushion_pct, self._equity)

    def _classify_status_for(
        self, cushion_pct: float, equity: float
    ) -> DrawdownStatus:
        """Classify status for given cushion percentage and equity."""
        if equity <= self._drawdown_floor:
            return DrawdownStatus.BREACHED
        if cushion_pct < self._thresholds[DrawdownStatus.DANGER]:
            return DrawdownStatus.DANGER
        if cushion_pct < self._thresholds[DrawdownStatus.WARNING]:
            return DrawdownStatus.WARNING
        if cushion_pct < self._thresholds[DrawdownStatus.CAUTION]:
            return DrawdownStatus.CAUTION
        return DrawdownStatus.SAFE


def latest_blow_date(db_path=None) -> str | None:
    """ISO date (YYYY-MM-DD) of the most recent account blow in ``account_blows``
    (data/analytics.db, written by DrawdownManager.trigger_blow), or None if the
    account has never blown. Used by the re-baseline rule below. Never raises."""
    try:
        p = Path(db_path) if db_path else (
            Path(__file__).resolve().parent.parent.parent / "data" / "analytics.db")
        if not p.exists():
            return None
        conn = sqlite3.connect(str(p))
        row = conn.execute("SELECT MAX(blow_timestamp) FROM account_blows").fetchone()
        conn.close()
        ts = (row[0] or "") if row else ""
        return ts[:10] or None
    except Exception:
        logger.debug("latest_blow_date failed", exc_info=True)
        return None


def apply_blow_rebaseline(
    daily_pnl_by_date: dict[str, float],
    starting_equity: float,
    db_path=None,
) -> tuple[dict[str, float], float, str | None]:
    """Asif's post-breach rule (2026-07-03): on a trailing-drawdown blow the account
    GOES BACK TO BASELINE — the trail restarts from the starting equity, and the
    pre-blow history lives in the POST-MORTEM record (data/postmortems/), not in
    the live trail.

    Returns ``(epoch_by_day, epoch_starting_equity, blow_date)``: the P&L map
    filtered to days STRICTLY AFTER the latest blow (day granularity — the blow
    day itself belongs to the old epoch; the engine closes all positions at the
    blow, so same-day-after-blow trades are rare and this is documented,
    testable behavior), with starting equity back at baseline. With no blows on
    record this is the identity — callers apply it unconditionally. ONE helper
    for all four surfaces (engine gate, dashboard /api/drawdown, brain advisory,
    instrument_states block) so the re-baseline can never diverge. Never raises."""
    try:
        blow_d = latest_blow_date(db_path)
        if not blow_d:
            return daily_pnl_by_date, starting_equity, None
        epoch = {d: v for d, v in daily_pnl_by_date.items() if d > blow_d}
        return epoch, starting_equity, blow_d
    except Exception:
        logger.debug("apply_blow_rebaseline failed", exc_info=True)
        return daily_pnl_by_date, starting_equity, None


def trailing_tracker_from_eod(
    daily_pnl_by_date: dict[str, float],
    starting_equity: float,
    max_drawdown: float,
    before_date: str | None = None,
) -> DrawdownTracker:
    """Reconstruct an EOD-trailing tracker from realized trade history.

    ``daily_pnl_by_date`` maps an ISO date (YYYY-MM-DD) to that day's realized
    P&L. Replays cumulative end-of-day equity in date order so the floor trails
    up on each EOD high; days on/after ``before_date`` (i.e. today) are skipped
    so the current intraday session can breach the floor but not yet raise it.

    This is the SINGLE source of truth for rebuilding the floor from history —
    used by both the live engine (breach gating) and the dashboard (display),
    so the two can never diverge (the bug that started all this was two separate
    drawdown implementations disagreeing).
    """
    tracker = DrawdownTracker(starting_equity=starting_equity, max_drawdown=max_drawdown)
    run = starting_equity
    for d in sorted(daily_pnl_by_date):
        run = round(run + daily_pnl_by_date[d], 2)
        if before_date and d >= before_date:
            continue
        try:
            tracker.update_eod(date.fromisoformat(d), run)
        except Exception:
            logger.debug("update_eod failed for %s", d, exc_info=True)
    return tracker
