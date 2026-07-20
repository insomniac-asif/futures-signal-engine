"""ES/NQ Correlation Intelligence — learn ES-NQ dynamics from 15.5yr of data.

Computes rolling correlations, finds breakdown events, measures lead-lag
relationships, and tracks divergence outcomes.

The brain uses get_current_state() to know whether to treat ES and NQ as
the same market (high correlation) or independently (decoupling).

Usage:
    from analysis.correlation_intelligence import CorrelationIntelligence

    ci = CorrelationIntelligence()
    results = ci.analyze()

    # At runtime with recent bars:
    state = ci.get_current_state(es_returns, nq_returns)
    # Returns: {'correlation': 0.91, 'state': 'COUPLED', 'leader': 'ES'}
"""

from __future__ import annotations

import logging
import sqlite3
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
_DEFAULT_MARKET_DB = PROJECT_ROOT / "data" / "market_data.db"
_BACKTEST_DB = PROJECT_ROOT / "data" / "backtest_results.db"

# Rolling window for correlation (20 bars = ~100 min on 5m data)
ROLLING_WINDOW = 20

# Correlation thresholds
COUPLED_THRESHOLD = 0.85      # >= this = instruments move together
DECOUPLING_THRESHOLD = 0.70   # 0.70-0.85 = partial decoupling
DIVERGED_THRESHOLD = 0.70     # < this = diverged, trade independently

# Maximum lag bars to test for lead-lag detection
MAX_LAG = 5


class CorrelationIntelligence:
    """Learn ES/NQ dynamics from historical 5-minute data.

    Attributes:
        db_path: Path to market_data.db containing ES/NQ OHLCV data.
        _stats: Cached analysis results after calling analyze().
    """

    def __init__(self, db_path: str | Path | None = None) -> None:
        """Initialize with path to market data DB.

        Args:
            db_path: Path to market_data.db. Falls back to backtest_results.db
                     if market_data.db not found (for backtest context data).
        """
        candidate = Path(db_path) if db_path else _DEFAULT_MARKET_DB
        if not candidate.exists():
            candidate = _BACKTEST_DB
        self.db_path = candidate
        self._stats: dict[str, Any] | None = None

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=10)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL")
        return conn

    def _load_prices(self) -> tuple[pd.Series, pd.Series]:
        """Load ES and NQ close prices from the DB.

        Tries market_data table first, then falls back to deriving from
        backtest_trades entry/exit prices as a proxy.

        Returns:
            Tuple of (es_close, nq_close) as pd.Series indexed by timestamp.
        """
        if not self.db_path.exists():
            logger.warning("CorrelationIntelligence: DB not found at %s", self.db_path)
            return pd.Series(dtype=float), pd.Series(dtype=float)

        with self._connect() as conn:
            # Try market_data table (standard schema)
            tables = [r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()]

            es_prices: pd.Series = pd.Series(dtype=float)
            nq_prices: pd.Series = pd.Series(dtype=float)

            if "market_data" in tables:
                for symbol, target in [("ES", "es"), ("NQ", "nq")]:
                    rows = conn.execute(
                        "SELECT timestamp, close FROM market_data WHERE symbol=? ORDER BY timestamp",
                        (symbol,),
                    ).fetchall()
                    if rows:
                        idx = [r["timestamp"] for r in rows]
                        vals = [float(r["close"]) for r in rows]
                        if target == "es":
                            es_prices = pd.Series(vals, index=idx, name="ES")
                        else:
                            nq_prices = pd.Series(vals, index=idx, name="NQ")

            elif "ohlcv" in tables:
                for symbol, target in [("ES", "es"), ("NQ", "nq")]:
                    rows = conn.execute(
                        "SELECT ts, close FROM ohlcv WHERE symbol=? ORDER BY ts",
                        (symbol,),
                    ).fetchall()
                    if rows:
                        idx = [r[0] for r in rows]
                        vals = [float(r[1]) for r in rows]
                        if target == "es":
                            es_prices = pd.Series(vals, index=idx, name="ES")
                        else:
                            nq_prices = pd.Series(vals, index=idx, name="NQ")

            # Fallback: reconstruct from backtest_trades entry prices
            if (es_prices.empty or nq_prices.empty) and "backtest_trades" in tables:
                logger.info("CorrelationIntelligence: falling back to backtest_trades entry prices")
                for symbol, target in [("ES", "es"), ("NQ", "nq")]:
                    rows = conn.execute(
                        """SELECT entry_time as ts, entry_price as close
                           FROM backtest_trades
                           WHERE instrument=?
                           ORDER BY entry_time""",
                        (symbol,),
                    ).fetchall()
                    if rows:
                        idx = [r["ts"] for r in rows]
                        vals = [float(r["close"]) for r in rows]
                        if target == "es":
                            es_prices = pd.Series(vals, index=idx, name="ES")
                        else:
                            nq_prices = pd.Series(vals, index=idx, name="NQ")

        return es_prices, nq_prices

    def analyze(self) -> dict[str, Any]:
        """Compute ES/NQ correlation statistics from historical data.

        Returns:
            dict with keys:
                - rolling_mean_corr: mean 20-bar rolling correlation
                - rolling_std_corr: std dev of rolling correlations
                - breakdown_count: number of times correlation drops below 0.70
                - breakdown_pct: fraction of time in decoupled/diverged state
                - lead_lag: dict with leader, lag_bars, avg_lead_corr
                - divergence_outcomes: dict describing what happens after divergence
                - conditional_probs: dict of P(outcome | condition)
        """
        es_prices, nq_prices = self._load_prices()

        if es_prices.empty or nq_prices.empty:
            logger.warning("CorrelationIntelligence: insufficient price data — returning neutral stats")
            return self._neutral_result()

        # Align on common index
        combined = pd.DataFrame({"ES": es_prices, "NQ": nq_prices}).dropna()
        if len(combined) < ROLLING_WINDOW * 2:
            logger.warning("CorrelationIntelligence: only %d bars — need %d minimum",
                           len(combined), ROLLING_WINDOW * 2)
            return self._neutral_result()

        # Compute log returns
        es_ret = np.log(combined["ES"] / combined["ES"].shift(1)).dropna()
        nq_ret = np.log(combined["NQ"] / combined["NQ"].shift(1)).dropna()

        # Align returns
        ret_df = pd.DataFrame({"ES": es_ret, "NQ": nq_ret}).dropna()

        # ── Rolling 20-bar correlation ────────────────────────────
        rolling_corr = ret_df["ES"].rolling(ROLLING_WINDOW).corr(ret_df["NQ"]).dropna()

        rolling_mean = float(rolling_corr.mean())
        rolling_std = float(rolling_corr.std())

        # Breakdown events: correlation < DIVERGED_THRESHOLD
        breakdown_mask = rolling_corr < DIVERGED_THRESHOLD
        breakdown_count = int(breakdown_mask.sum())
        breakdown_pct = float(breakdown_count / len(rolling_corr)) if len(rolling_corr) > 0 else 0.0

        # ── Lead-lag analysis ─────────────────────────────────────
        # Test cross-correlation at lags 1 to MAX_LAG
        # Positive lag = ES leads NQ (ES return at t predicts NQ return at t+lag)
        best_lag = 0
        best_lag_corr = rolling_mean
        lag_corrs_es_leads: list[float] = []
        lag_corrs_nq_leads: list[float] = []

        for lag in range(1, MAX_LAG + 1):
            # ES leads NQ
            es_lead_corr = float(ret_df["ES"].corr(ret_df["NQ"].shift(-lag)))
            lag_corrs_es_leads.append(es_lead_corr)
            # NQ leads ES
            nq_lead_corr = float(ret_df["NQ"].corr(ret_df["ES"].shift(-lag)))
            lag_corrs_nq_leads.append(nq_lead_corr)

        avg_es_lead = float(np.mean(lag_corrs_es_leads)) if lag_corrs_es_leads else 0.0
        avg_nq_lead = float(np.mean(lag_corrs_nq_leads)) if lag_corrs_nq_leads else 0.0

        if avg_es_lead > avg_nq_lead + 0.02:
            leader = "ES"
            best_lag = int(np.argmax(lag_corrs_es_leads)) + 1
            best_lag_corr = float(np.max(lag_corrs_es_leads))
        elif avg_nq_lead > avg_es_lead + 0.02:
            leader = "NQ"
            best_lag = int(np.argmax(lag_corrs_nq_leads)) + 1
            best_lag_corr = float(np.max(lag_corrs_nq_leads))
        else:
            leader = "NONE"
            best_lag = 0
            best_lag_corr = rolling_mean

        lead_lag = {
            "leader": leader,
            "lag_bars": best_lag,
            "avg_lead_corr": round(best_lag_corr, 4),
            "es_lead_avg": round(avg_es_lead, 4),
            "nq_lead_avg": round(avg_nq_lead, 4),
        }

        # ── Divergence outcomes ───────────────────────────────────
        # After correlation drops below DIVERGED_THRESHOLD, what happens
        # within the next 5 / 10 / 20 bars?
        convergence_5: list[float] = []
        convergence_20: list[float] = []

        corr_values = rolling_corr.values
        for i in range(len(corr_values)):
            if corr_values[i] < DIVERGED_THRESHOLD:
                # Check if correlation recovers within 5 bars
                end5 = min(i + 6, len(corr_values))
                end20 = min(i + 21, len(corr_values))
                future5 = corr_values[i + 1:end5]
                future20 = corr_values[i + 1:end20]
                if len(future5) > 0:
                    convergence_5.append(1.0 if float(np.max(future5)) >= COUPLED_THRESHOLD else 0.0)
                if len(future20) > 0:
                    convergence_20.append(1.0 if float(np.max(future20)) >= COUPLED_THRESHOLD else 0.0)

        prob_converge_5 = float(np.mean(convergence_5)) if convergence_5 else 0.5
        prob_converge_20 = float(np.mean(convergence_20)) if convergence_20 else 0.7

        divergence_outcomes = {
            "prob_converge_within_5_bars": round(prob_converge_5, 3),
            "prob_converge_within_20_bars": round(prob_converge_20, 3),
            "n_divergence_events": breakdown_count,
        }

        # ── Conditional probabilities ─────────────────────────────
        conditional_probs = {
            "P(coupled | rolling_mean)": round(1.0 - breakdown_pct, 3),
            "P(divergence_resolves | 5_bars)": round(prob_converge_5, 3),
            "P(divergence_resolves | 20_bars)": round(prob_converge_20, 3),
        }

        result = {
            "rolling_mean_corr": round(rolling_mean, 4),
            "rolling_std_corr": round(rolling_std, 4),
            "breakdown_count": breakdown_count,
            "breakdown_pct": round(breakdown_pct, 4),
            "lead_lag": lead_lag,
            "divergence_outcomes": divergence_outcomes,
            "conditional_probs": conditional_probs,
            "n_bars_analyzed": len(ret_df),
        }

        self._stats = result
        logger.info(
            "CorrelationIntelligence: mean_corr=%.3f, breakdowns=%d (%.1f%%), leader=%s",
            rolling_mean, breakdown_count, breakdown_pct * 100, leader,
        )
        return result

    def get_current_state(
        self,
        es_returns: list[float] | np.ndarray,
        nq_returns: list[float] | np.ndarray,
    ) -> dict[str, Any]:
        """Compute current correlation state from recent bar data.

        Args:
            es_returns: Recent ES log returns (last 20+ bars preferred).
            nq_returns: Recent NQ log returns (same length as es_returns).

        Returns:
            dict with keys:
                correlation (float): current rolling correlation
                state (str): 'COUPLED' | 'DECOUPLING' | 'DIVERGED'
                leader (str): 'ES' | 'NQ' | 'NONE'
        """
        es_arr = np.asarray(es_returns, dtype=float)
        nq_arr = np.asarray(nq_returns, dtype=float)

        # Use last ROLLING_WINDOW bars
        n = min(len(es_arr), len(nq_arr), ROLLING_WINDOW)
        if n < 4:
            return {"correlation": 0.9, "state": "COUPLED", "leader": "NONE"}

        es_window = es_arr[-n:]
        nq_window = nq_arr[-n:]

        # Correlation
        if np.std(es_window) < 1e-10 or np.std(nq_window) < 1e-10:
            corr = 1.0
        else:
            corr = float(np.corrcoef(es_window, nq_window)[0, 1])
            if np.isnan(corr):
                corr = 0.9

        # State classification
        if corr >= COUPLED_THRESHOLD:
            state = "COUPLED"
        elif corr >= DECOUPLING_THRESHOLD:
            state = "DECOUPLING"
        else:
            state = "DIVERGED"

        # Lead-lag from historical stats (use cached result if available)
        leader = "NONE"
        if self._stats and self._stats.get("lead_lag"):
            historical_leader = self._stats["lead_lag"].get("leader", "NONE")
            # Only declare a leader if correlation is still reasonable
            if corr >= DECOUPLING_THRESHOLD:
                leader = historical_leader

        return {
            "correlation": round(corr, 4),
            "state": state,
            "leader": leader,
        }

    def _neutral_result(self) -> dict[str, Any]:
        """Return neutral statistics when data is insufficient."""
        return {
            "rolling_mean_corr": 0.90,
            "rolling_std_corr": 0.05,
            "breakdown_count": 0,
            "breakdown_pct": 0.0,
            "lead_lag": {"leader": "NONE", "lag_bars": 0, "avg_lead_corr": 0.90,
                         "es_lead_avg": 0.90, "nq_lead_avg": 0.90},
            "divergence_outcomes": {
                "prob_converge_within_5_bars": 0.6,
                "prob_converge_within_20_bars": 0.8,
                "n_divergence_events": 0,
            },
            "conditional_probs": {
                "P(coupled | rolling_mean)": 0.95,
                "P(divergence_resolves | 5_bars)": 0.60,
                "P(divergence_resolves | 20_bars)": 0.80,
            },
            "n_bars_analyzed": 0,
        }


def main() -> None:
    """CLI entry point — run analysis and print summary."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    ci = CorrelationIntelligence()
    results = ci.analyze()

    print("\n=== ES/NQ CORRELATION INTELLIGENCE ===")
    print(f"Bars analyzed:        {results['n_bars_analyzed']:,}")
    print(f"Mean rolling corr:    {results['rolling_mean_corr']:.4f}")
    print(f"Corr std dev:         {results['rolling_std_corr']:.4f}")
    print(f"Breakdown events:     {results['breakdown_count']} ({results['breakdown_pct'] * 100:.1f}% of time)")

    ll = results["lead_lag"]
    print(f"\nLead-lag:")
    print(f"  Leader:             {ll['leader']}")
    print(f"  Lag bars:           {ll['lag_bars']}")
    print(f"  Best lead corr:     {ll['avg_lead_corr']:.4f}")

    do = results["divergence_outcomes"]
    print(f"\nDivergence outcomes:")
    print(f"  P(converge 5 bars):  {do['prob_converge_within_5_bars']:.3f}")
    print(f"  P(converge 20 bars): {do['prob_converge_within_20_bars']:.3f}")

    print("\nCurrent state test (synthetic data):")
    rng = np.random.default_rng(42)
    es_ret = rng.normal(0, 0.001, 25).tolist()
    nq_ret_coupled = [r * 0.95 + rng.normal(0, 0.0002) for r in es_ret]
    nq_ret_diverged = rng.normal(0, 0.001, 25).tolist()

    state_coupled = ci.get_current_state(es_ret, nq_ret_coupled)
    state_diverged = ci.get_current_state(es_ret, nq_ret_diverged)
    print(f"  Coupled scenario:  corr={state_coupled['correlation']:.3f} state={state_coupled['state']}")
    print(f"  Diverged scenario: corr={state_diverged['correlation']:.3f} state={state_diverged['state']}")


if __name__ == "__main__":
    main()
