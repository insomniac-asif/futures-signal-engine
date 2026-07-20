"""Blow Autopsy — learn what conditions cause account blows from backtest data.

Reconstructs blow events from the 107K-trade backtest DB by grouping trades
by date, computing running equity, and detecting -$2K drops from peak.

For every blow event, records:
- Which strategy(ies) caused the losses leading to the blow
- What session the losing trades occurred in
- How many consecutive losses preceded the blow
- Average time from first loss to blow

The resulting danger_score() function is used by the sim_engine to reduce
size or skip trades when current conditions match historical blow patterns.
"""

from __future__ import annotations

import logging
import sqlite3
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
_DEFAULT_DB = PROJECT_ROOT / "data" / "backtest_results.db"

# Blow threshold in dollars — mirrors Lucid's $2K EOD drawdown limit
BLOW_THRESHOLD_DOLLARS = 2000.0


class BlowAutopsy:
    """Analyze every blow event from the backtest to learn what conditions cause account blows.

    Usage:
        autopsy = BlowAutopsy()
        results = autopsy.analyze()
        score = autopsy.get_danger_score({
            "consecutive_losses": 3,
            "session": "NY_OPEN",
            "daily_pnl": -800,
            "cushion": 1200,
        })
    """

    def __init__(self, db_path: str | Path | None = None) -> None:
        """Load all trades and identify blow sequences.

        Args:
            db_path: Path to backtest_results.db. Defaults to data/backtest_results.db.
        """
        self.db_path = Path(db_path) if db_path else _DEFAULT_DB
        self._blow_patterns: list[dict[str, Any]] = []
        self._blow_sessions: dict[str, int] = defaultdict(int)
        self._blow_strategies: dict[str, int] = defaultdict(int)
        self._avg_losses_before_blow: float = 0.0
        self._analyzed: bool = False

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=10)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL")
        return conn

    def _load_trades(self) -> list[dict[str, Any]]:
        """Load all trades ordered by entry_time."""
        if not self.db_path.exists():
            logger.warning("BlowAutopsy: DB not found at %s", self.db_path)
            return []
        with self._connect() as conn:
            rows = conn.execute(
                """SELECT strategy, instrument, session, entry_time, exit_time,
                          pnl, is_winner, r_multiple
                   FROM backtest_trades
                   ORDER BY entry_time"""
            ).fetchall()
        return [dict(r) for r in rows]

    def analyze(self) -> dict[str, Any]:
        """Analyze all blow events.

        Reconstructs running equity per day, detects -$2K drops from the
        day's peak, and records what strategy/session context preceded each blow.

        Returns:
            dict with keys:
                blow_count, blow_causes, blow_sessions, blow_patterns,
                avg_losses_before_blow, danger_signals
        """
        trades = self._load_trades()
        if not trades:
            logger.warning("BlowAutopsy: no trades loaded — returning empty results")
            return self._empty_result()

        # Group trades by date (using entry_time prefix YYYY-MM-DD)
        by_date: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for t in trades:
            entry_time = t.get("entry_time", "")
            if entry_time:
                date_key = entry_time[:10]
                by_date[date_key].append(t)

        blow_count = 0
        total_losses_before = 0
        patterns: list[dict[str, Any]] = []

        for date_str, day_trades in sorted(by_date.items()):
            # Sort by entry_time within day
            day_trades.sort(key=lambda x: x.get("entry_time", ""))

            # Reconstruct running equity to detect -$2K drops from peak
            running_pnl = 0.0
            peak_pnl = 0.0
            consecutive_losses = 0
            blow_triggered = False
            pre_blow_strategies: list[str] = []
            pre_blow_sessions: list[str] = []
            first_loss_idx: int | None = None

            for idx, trade in enumerate(day_trades):
                pnl = float(trade.get("pnl", 0))
                strategy = trade.get("strategy", "UNKNOWN")
                session = trade.get("session", "UNKNOWN")

                running_pnl += pnl

                if pnl > 0:
                    consecutive_losses = 0
                else:
                    consecutive_losses += 1
                    if first_loss_idx is None:
                        first_loss_idx = idx

                if running_pnl > peak_pnl:
                    peak_pnl = running_pnl

                # Track pre-blow context
                pre_blow_strategies.append(strategy)
                pre_blow_sessions.append(session)

                # Detect blow: equity drops $2K from peak
                if peak_pnl - running_pnl >= BLOW_THRESHOLD_DOLLARS and not blow_triggered:
                    blow_triggered = True
                    blow_count += 1

                    # Count strategies / sessions that contributed losses
                    loss_trades = [t2 for t2 in day_trades[:idx + 1] if float(t2.get("pnl", 0)) < 0]
                    for lt in loss_trades:
                        self._blow_strategies[lt.get("strategy", "UNKNOWN")] += 1
                        self._blow_sessions[lt.get("session", "UNKNOWN")] += 1

                    total_losses_before += consecutive_losses

                    # Compute time from first loss to blow
                    time_to_blow_minutes = 0.0
                    if first_loss_idx is not None and first_loss_idx < len(day_trades):
                        try:
                            t0 = datetime.fromisoformat(day_trades[first_loss_idx]["entry_time"].replace("Z", "+00:00"))
                            t1 = datetime.fromisoformat(trade.get("exit_time", trade.get("entry_time", "")).replace("Z", "+00:00"))
                            time_to_blow_minutes = (t1 - t0).total_seconds() / 60.0
                        except Exception:
                            pass

                    # Identify dominant session at blow
                    session_counts: dict[str, int] = defaultdict(int)
                    for s in pre_blow_sessions[-10:]:
                        session_counts[s] += 1
                    dominant_session = max(session_counts, key=lambda k: session_counts[k]) if session_counts else "UNKNOWN"

                    # Identify dominant strategy at blow
                    strat_counts: dict[str, int] = defaultdict(int)
                    for s in pre_blow_strategies[-10:]:
                        strat_counts[s] += 1
                    dominant_strategy = max(strat_counts, key=lambda k: strat_counts[k]) if strat_counts else "UNKNOWN"

                    patterns.append({
                        "date": date_str,
                        "dominant_strategy": dominant_strategy,
                        "dominant_session": dominant_session,
                        "consecutive_losses_at_blow": consecutive_losses,
                        "time_to_blow_minutes": round(time_to_blow_minutes, 1),
                        "pnl_at_blow": round(running_pnl, 2),
                        "loss_count": len(loss_trades),
                    })

        self._blow_patterns = patterns
        self._avg_losses_before_blow = (total_losses_before / blow_count) if blow_count > 0 else 0.0
        self._analyzed = True

        # Build danger_signals: conditions that correlate strongly with blows
        danger_signals: list[str] = []
        if self._blow_strategies:
            top_strat = max(self._blow_strategies, key=lambda k: self._blow_strategies[k])
            danger_signals.append(f"Strategy '{top_strat}' appears in most blows ({self._blow_strategies[top_strat]})")
        if self._blow_sessions:
            top_session = max(self._blow_sessions, key=lambda k: self._blow_sessions[k])
            danger_signals.append(f"Session '{top_session}' is the highest-risk session for blows ({self._blow_sessions[top_session]})")
        if self._avg_losses_before_blow >= 3:
            danger_signals.append(f"Average of {self._avg_losses_before_blow:.1f} consecutive losses before blow — stop at 3")

        result = {
            "blow_count": blow_count,
            "blow_causes": dict(self._blow_strategies),
            "blow_sessions": dict(self._blow_sessions),
            "blow_patterns": patterns,
            "avg_losses_before_blow": round(self._avg_losses_before_blow, 2),
            "danger_signals": danger_signals,
        }

        logger.info(
            "BlowAutopsy complete: %d blows across %d days, avg %.1f losses before blow",
            blow_count, len(by_date), self._avg_losses_before_blow,
        )
        return result

    def get_danger_score(self, current_state: dict[str, Any]) -> float:
        """Compute a 0-1 danger score from current trading state.

        Higher score = conditions match historical blow patterns.
        Used by sim_engine to reduce size or skip trades.

        Args:
            current_state: dict with keys:
                consecutive_losses (int): current consecutive loss count
                session (str): current session name (e.g. "NY_OPEN")
                daily_pnl (float): today's realized P&L in dollars
                cushion (float): remaining dollars before blow limit

        Returns:
            float in [0.0, 1.0]. >= 0.7 is high danger.
        """
        score = 0.0
        consecutive_losses = current_state.get("consecutive_losses", 0)
        session = current_state.get("session", "")
        daily_pnl = current_state.get("daily_pnl", 0.0)
        cushion = current_state.get("cushion", BLOW_THRESHOLD_DOLLARS)

        # Factor 1: consecutive losses (0-0.4)
        avg_losses = self._avg_losses_before_blow if self._avg_losses_before_blow > 0 else 3.0
        loss_ratio = min(1.0, consecutive_losses / max(1.0, avg_losses))
        score += loss_ratio * 0.40

        # Factor 2: session risk (0-0.25)
        if self._blow_sessions and session:
            total_blow_sessions = sum(self._blow_sessions.values())
            if total_blow_sessions > 0:
                session_risk = self._blow_sessions.get(session, 0) / total_blow_sessions
                score += session_risk * 0.25

        # Factor 3: cushion proximity (0-0.25)
        if cushion <= 0:
            score += 0.25
        else:
            cushion_pct = max(0.0, 1.0 - (cushion / BLOW_THRESHOLD_DOLLARS))
            score += cushion_pct * 0.25

        # Factor 4: daily P&L deterioration (0-0.10)
        if daily_pnl < -500:
            score += 0.10
        elif daily_pnl < -300:
            score += 0.06
        elif daily_pnl < -100:
            score += 0.03

        return round(min(1.0, score), 3)

    def _empty_result(self) -> dict[str, Any]:
        return {
            "blow_count": 0,
            "blow_causes": {},
            "blow_sessions": {},
            "blow_patterns": [],
            "avg_losses_before_blow": 0.0,
            "danger_signals": [],
        }


def main() -> None:
    """CLI entry point — run autopsy and print summary."""
    import json
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    autopsy = BlowAutopsy()
    results = autopsy.analyze()
    print("\n=== BLOW AUTOPSY RESULTS ===")
    print(f"Total blows detected:       {results['blow_count']}")
    print(f"Avg losses before blow:     {results['avg_losses_before_blow']}")
    print("\nTop blow-causing strategies:")
    for strat, count in sorted(results["blow_causes"].items(), key=lambda x: -x[1])[:5]:
        print(f"  {strat:<35} {count} blows")
    print("\nTop blow-causing sessions:")
    for sess, count in sorted(results["blow_sessions"].items(), key=lambda x: -x[1])[:5]:
        print(f"  {sess:<20} {count} blows")
    print("\nDanger signals:")
    for sig in results["danger_signals"]:
        print(f"  - {sig}")
    print("\nSample blow patterns (last 5):")
    for p in results["blow_patterns"][-5:]:
        print(f"  {p['date']} | {p['dominant_strategy']} | {p['dominant_session']} "
              f"| {p['consecutive_losses_at_blow']} consec losses | "
              f"time={p['time_to_blow_minutes']}min | pnl=${p['pnl_at_blow']:.0f}")

    # Test danger score
    print("\nDanger score examples:")
    test_states = [
        {"consecutive_losses": 0, "session": "NY_OPEN", "daily_pnl": 100, "cushion": 2000},
        {"consecutive_losses": 2, "session": "NY_OPEN", "daily_pnl": -200, "cushion": 1500},
        {"consecutive_losses": 3, "session": "NY_CLOSE", "daily_pnl": -600, "cushion": 800},
        {"consecutive_losses": 4, "session": "LONDON", "daily_pnl": -1200, "cushion": 400},
    ]
    for state in test_states:
        s = autopsy.get_danger_score(state)
        print(f"  losses={state['consecutive_losses']}, pnl=${state['daily_pnl']}, cushion=${state['cushion']} => danger={s:.3f}")


if __name__ == "__main__":
    main()
