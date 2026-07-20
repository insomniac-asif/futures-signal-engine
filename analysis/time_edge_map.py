"""Time-of-Day Edge Map — per-hour win rate and profit factor from 107K trades.

Builds a heatmap: hour × strategy × instrument → {wr, pf, trades}
Used by the brain to boost or suppress signals based on historical hourly edge.

Usage:
    from analysis.time_edge_map import TimeEdgeMap

    tem = TimeEdgeMap()
    heatmap = tem.build_heatmap()

    mult = tem.get_hour_multiplier(hour=10, strategy="FAIR_VALUE_GAP", instrument="ES")
    # Returns 0.5–1.5. Hours with no data return 1.0 (neutral).
"""

from __future__ import annotations

import logging
import sqlite3
from collections import defaultdict
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
_DEFAULT_DB = PROJECT_ROOT / "data" / "backtest_results.db"

# Minimum trades per cell before we trust the edge
MIN_TRADES_FOR_EDGE = 10

# Multiplier bounds
MULT_MIN = 0.5
MULT_MAX = 1.5
MULT_NEUTRAL = 1.0


class TimeEdgeMap:
    """Per-hour edge heatmap from historical backtest trades.

    Attributes:
        db_path: Path to backtest_results.db.
        _heatmap: Cached heatmap dict after calling build_heatmap().
    """

    def __init__(self, db_path: str | Path | None = None) -> None:
        """Load all trades.

        Args:
            db_path: Path to backtest_results.db. Defaults to data/backtest_results.db.
        """
        self.db_path = Path(db_path) if db_path else _DEFAULT_DB
        self._heatmap: dict[int, dict[str, dict[str, dict[str, Any]]]] | None = None

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=10)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL")
        return conn

    def _load_trades(self) -> list[dict[str, Any]]:
        """Load trades with entry_time, strategy, instrument, pnl."""
        if not self.db_path.exists():
            logger.warning("TimeEdgeMap: DB not found at %s", self.db_path)
            return []
        with self._connect() as conn:
            rows = conn.execute(
                """SELECT strategy, instrument, entry_time, pnl, is_winner
                   FROM backtest_trades
                   WHERE entry_time IS NOT NULL"""
            ).fetchall()
        return [dict(r) for r in rows]

    def _parse_hour_et(self, entry_time: str) -> int | None:
        """Parse hour (0-23 ET) from entry_time string.

        Accepts ISO format (2024-03-14T10:35:00) or space-separated.
        Assumes times are stored in ET (as the backtest engine uses ET throughout).

        Returns:
            Hour integer 0-23, or None if unparseable.
        """
        if not entry_time:
            return None
        try:
            # Handle both 'T' and space separator
            time_part = entry_time.replace("T", " ").split(" ")
            if len(time_part) >= 2:
                hour_str = time_part[1].split(":")[0]
                return int(hour_str)
            return None
        except (ValueError, IndexError):
            return None

    def build_heatmap(self) -> dict[int, dict[str, dict[str, dict[str, Any]]]]:
        """Build the per-hour × strategy × instrument edge heatmap.

        Returns:
            Nested dict:
            {
                hour (0-23): {
                    strategy_name: {
                        instrument: {
                            "wr": float,       # win rate 0-100
                            "pf": float,       # profit factor
                            "trades": int,     # total trades
                            "multiplier": float  # 0.5-1.5
                        }
                    }
                }
            }

            Hours with < MIN_TRADES_FOR_EDGE trades return multiplier=1.0.
        """
        trades = self._load_trades()
        if not trades:
            logger.warning("TimeEdgeMap: no trades — returning empty heatmap")
            self._heatmap = {}
            return {}

        # Accumulate: [hour][strategy][instrument] -> {wins, losses, gross_profit, gross_loss, trades}
        Accum = dict[str, Any]
        raw: dict[int, dict[str, dict[str, Accum]]] = defaultdict(
            lambda: defaultdict(lambda: defaultdict(lambda: {
                "trades": 0, "wins": 0, "gross_profit": 0.0, "gross_loss": 0.0
            }))
        )

        for t in trades:
            hour = self._parse_hour_et(t.get("entry_time", ""))
            if hour is None:
                continue
            strategy = t.get("strategy", "UNKNOWN") or "UNKNOWN"
            instrument = t.get("instrument", "UNKNOWN") or "UNKNOWN"
            pnl = float(t.get("pnl", 0))
            is_win = int(t.get("is_winner", 1 if pnl > 0 else 0))

            cell = raw[hour][strategy][instrument]
            cell["trades"] += 1
            if is_win:
                cell["wins"] += 1
                cell["gross_profit"] += pnl
            else:
                cell["gross_loss"] += abs(pnl)

        # Build final heatmap with computed metrics
        heatmap: dict[int, dict[str, dict[str, dict[str, Any]]]] = {}

        for hour in range(24):
            heatmap[hour] = {}
            hour_data = raw.get(hour, {})

            for strategy, inst_data in hour_data.items():
                heatmap[hour][strategy] = {}

                for instrument, cell in inst_data.items():
                    n = cell["trades"]
                    wins = cell["wins"]
                    gp = cell["gross_profit"]
                    gl = cell["gross_loss"]

                    wr = (wins / n * 100) if n > 0 else 0.0
                    pf = (gp / gl) if gl > 0 else (gp if gp > 0 else 0.0)
                    multiplier = self._compute_multiplier(wr, pf, n)

                    heatmap[hour][strategy][instrument] = {
                        "wr": round(wr, 2),
                        "pf": round(pf, 3),
                        "trades": n,
                        "multiplier": round(multiplier, 3),
                    }

        self._heatmap = heatmap
        total_cells = sum(
            len(instruments)
            for h in heatmap.values()
            for instruments in h.values()
        )
        logger.info(
            "TimeEdgeMap: heatmap built — %d hours × %d cells total, %d trades processed",
            len(heatmap), total_cells, len(trades),
        )
        return heatmap

    def _compute_multiplier(self, wr: float, pf: float, n: int) -> float:
        """Map win rate and profit factor to a 0.5-1.5 multiplier.

        Args:
            wr: Win rate 0-100.
            pf: Profit factor (gross profit / gross loss).
            n: Number of trades in this cell.

        Returns:
            Float multiplier in [MULT_MIN, MULT_MAX]. Returns 1.0 when n < MIN_TRADES_FOR_EDGE.
        """
        if n < MIN_TRADES_FOR_EDGE:
            return MULT_NEUTRAL

        # WR component: 0.0 (wr=0) to 1.0 (wr=100)
        wr_score = wr / 100.0

        # PF component: normalize PF to 0-1 range (cap at 3.0 = excellent)
        pf_score = min(1.0, pf / 3.0)

        # Combine: equal weight
        combined = (wr_score + pf_score) / 2.0

        # Map [0, 1] → [MULT_MIN, MULT_MAX]
        multiplier = MULT_MIN + combined * (MULT_MAX - MULT_MIN)
        return float(max(MULT_MIN, min(MULT_MAX, multiplier)))

    def get_hour_multiplier(self, hour: int, strategy: str, instrument: str) -> float:
        """Return scoring multiplier for this hour/strategy/instrument combination.

        Args:
            hour: Hour of day 0-23 (ET).
            strategy: Strategy name (e.g. "FAIR_VALUE_GAP", "ORB").
            instrument: Instrument code (e.g. "ES", "NQ", "GC").

        Returns:
            Float in [0.5, 1.5]. Returns 1.0 (neutral) when:
            - Heatmap not built yet (calls build_heatmap() automatically)
            - No data for this combination
            - Insufficient trades (< MIN_TRADES_FOR_EDGE)
        """
        if self._heatmap is None:
            self.build_heatmap()

        if not self._heatmap:
            return MULT_NEUTRAL

        hour_data = self._heatmap.get(hour, {})
        strat_data = hour_data.get(strategy, {})
        inst_data = strat_data.get(instrument, {})

        return inst_data.get("multiplier", MULT_NEUTRAL)

    def get_best_hours(
        self, strategy: str, instrument: str, top_n: int = 3
    ) -> list[dict[str, Any]]:
        """Return the top N hours for a strategy/instrument by multiplier.

        Args:
            strategy: Strategy name.
            instrument: Instrument code.
            top_n: Number of top hours to return.

        Returns:
            List of dicts sorted by multiplier descending:
            [{"hour": 10, "multiplier": 1.4, "wr": 68.0, "pf": 2.1, "trades": 45}, ...]
        """
        if self._heatmap is None:
            self.build_heatmap()

        results: list[dict[str, Any]] = []
        for hour in range(24):
            cell = self._heatmap.get(hour, {}).get(strategy, {}).get(instrument, {})
            if cell and cell.get("trades", 0) >= MIN_TRADES_FOR_EDGE:
                results.append({
                    "hour": hour,
                    "multiplier": cell["multiplier"],
                    "wr": cell["wr"],
                    "pf": cell["pf"],
                    "trades": cell["trades"],
                })

        results.sort(key=lambda x: x["multiplier"], reverse=True)
        return results[:top_n]

    def get_worst_hours(
        self, strategy: str, instrument: str, top_n: int = 3
    ) -> list[dict[str, Any]]:
        """Return the worst N hours for a strategy/instrument (death zones).

        Args:
            strategy: Strategy name.
            instrument: Instrument code.
            top_n: Number of worst hours to return.

        Returns:
            List of dicts sorted by multiplier ascending.
        """
        if self._heatmap is None:
            self.build_heatmap()

        results: list[dict[str, Any]] = []
        for hour in range(24):
            cell = self._heatmap.get(hour, {}).get(strategy, {}).get(instrument, {})
            if cell and cell.get("trades", 0) >= MIN_TRADES_FOR_EDGE:
                results.append({
                    "hour": hour,
                    "multiplier": cell["multiplier"],
                    "wr": cell["wr"],
                    "pf": cell["pf"],
                    "trades": cell["trades"],
                })

        results.sort(key=lambda x: x["multiplier"])
        return results[:top_n]


def main() -> None:
    """CLI entry point — build heatmap and print summary."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    tem = TimeEdgeMap()
    heatmap = tem.build_heatmap()

    if not heatmap:
        print("No heatmap data — DB likely empty or missing.")
        return

    print("\n=== TIME EDGE MAP SUMMARY ===")

    # Aggregate across all strategies/instruments per hour
    hour_summary: dict[int, dict[str, float]] = {}
    for hour in range(24):
        all_cells = []
        for strat_data in heatmap.get(hour, {}).values():
            for cell in strat_data.values():
                if cell.get("trades", 0) >= MIN_TRADES_FOR_EDGE:
                    all_cells.append(cell)
        if all_cells:
            avg_wr = sum(c["wr"] for c in all_cells) / len(all_cells)
            avg_pf = sum(c["pf"] for c in all_cells) / len(all_cells)
            avg_mult = sum(c["multiplier"] for c in all_cells) / len(all_cells)
            total_trades = sum(c["trades"] for c in all_cells)
            hour_summary[hour] = {
                "avg_wr": avg_wr, "avg_pf": avg_pf,
                "avg_mult": avg_mult, "trades": total_trades,
            }

    print(f"\n{'Hour':>4} {'WR%':>6} {'PF':>6} {'Mult':>6} {'Trades':>8} {'Quality':>10}")
    print("-" * 48)
    for hour in range(24):
        if hour in hour_summary:
            s = hour_summary[hour]
            quality = "PRIME" if s["avg_mult"] >= 1.2 else ("AVOID" if s["avg_mult"] <= 0.8 else "OK")
            print(f"  {hour:02d}   {s['avg_wr']:5.1f}  {s['avg_pf']:5.2f}  {s['avg_mult']:5.2f}  {s['trades']:7d}  {quality}")

    # Show best hours for ES strategies
    print("\n=== BEST HOURS BY STRATEGY (ES) ===")
    strategies_shown = set()
    for hour_data in heatmap.values():
        for strat in hour_data:
            strategies_shown.add(strat)

    for strat in sorted(list(strategies_shown))[:5]:
        best = tem.get_best_hours(strat, "ES", top_n=3)
        if best:
            hours_str = ", ".join(f"{b['hour']:02d}:00 (x{b['multiplier']:.2f})" for b in best)
            print(f"  {strat:<35} {hours_str}")

    # Test get_hour_multiplier
    print("\nMultiplier lookup tests:")
    test_cases = [(9, "ES"), (10, "ES"), (14, "ES"), (2, "ES")]
    strats = list(strategies_shown)[:2] if strategies_shown else ["FAIR_VALUE_GAP"]
    for strat in strats:
        for hour, inst in test_cases:
            m = tem.get_hour_multiplier(hour, strat, inst)
            print(f"  hour={hour:02d} {strat:<30} {inst}  mult={m:.3f}")


if __name__ == "__main__":
    main()
