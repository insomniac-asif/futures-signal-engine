"""Enhanced Monte Carlo simulation — NumPy-vectorized, <60s target.

Simulates N paths of M trades drawn (with replacement) from the historical
trade log. Reports ruin risk, median P&L, percentile ranges, and payout
eligibility for the Lucid Trading LucidFlex 50K eval.

Phase 2 additions:
  - MonteCarloEngine: multi-config runs with regime-aware sampling
  - Extended metrics: days to eval target, consecutive loss tracking,
    P(5 profitable days in a row), payout timeline estimation
  - SQLite persistence via BacktestResultsDB

Usage:
    from analysis.monte_carlo import run_monte_carlo, MCResult, MonteCarloEngine
    result = run_monte_carlo(trades, n_paths=10_000, n_trades=60)
    print(result.summary())

    engine = MonteCarloEngine()
    results = engine.run_all_configs(backtest_run_id, db)
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any, Sequence

import numpy as np

logger = logging.getLogger(__name__)


@dataclass
class MCResult:
    """Output container for a Monte Carlo simulation run."""

    n_paths: int
    n_trades: int
    starting_equity: float
    drawdown_floor: float

    # Equity paths [n_paths × (n_trades+1)] — first col = starting_equity
    equity_paths: np.ndarray  # shape (n_paths, n_trades+1)

    # Aggregated stats
    final_equity: np.ndarray      # shape (n_paths,) — terminal equity per path
    max_drawdowns: np.ndarray     # shape (n_paths,) — max intrapath drawdown
    ruin_mask: np.ndarray         # bool, True = path hit drawdown floor
    profitable_days: np.ndarray   # shape (n_paths,) — number of profitable "days"

    # Cached percentiles
    percentiles: dict[int, float] = field(default_factory=dict)

    def ruin_probability(self) -> float:
        return float(self.ruin_mask.mean())

    def median_pnl(self) -> float:
        return float(np.median(self.final_equity) - self.starting_equity)

    def percentile_pnl(self, p: int) -> float:
        if p not in self.percentiles:
            self.percentiles[p] = float(
                np.percentile(self.final_equity, p) - self.starting_equity
            )
        return self.percentiles[p]

    def payout_eligibility_pct(self) -> float:
        """Fraction of paths with >= 5 profitable days (Lucid payout requirement)."""
        return float((self.profitable_days >= 5).mean())

    def max_consecutive_losses_p90(self) -> int:
        """90th percentile of max consecutive losses across all paths."""
        if not hasattr(self, "_mcl_p90"):
            # Compute max consecutive losses per path from equity paths
            # A loss occurs when equity decreases between consecutive trades
            diffs = np.diff(self.equity_paths, axis=1)  # (n_paths, n_trades)
            is_loss = diffs < 0
            # Max consecutive True per row
            mcls = np.zeros(self.n_paths, dtype=int)
            for i in range(self.n_paths):
                streak = 0
                max_streak = 0
                for j in range(self.n_trades):
                    if is_loss[i, j]:
                        streak += 1
                        max_streak = max(max_streak, streak)
                    else:
                        streak = 0
                mcls[i] = max_streak
            self._mcl_p90 = int(np.percentile(mcls, 90))
        return self._mcl_p90

    def days_to_target(self, target_pnl: float = 4000.0) -> dict[str, float]:
        """Estimate trading days to reach profit target.

        Args:
            target_pnl: Dollar profit target (default $4K eval target).

        Returns:
            Dict with median, p25, p75, p95 days to target. -1 if not reached.
        """
        target_equity = self.starting_equity + target_pnl
        days_needed = np.full(self.n_paths, -1.0)

        for i in range(self.n_paths):
            hits = np.where(self.equity_paths[i] >= target_equity)[0]
            if len(hits) > 0:
                # Convert trade index to days (approximate)
                trade_idx = hits[0]
                days_needed[i] = trade_idx / max(1, self.n_trades / self._n_days_approx)

        reached = days_needed[days_needed >= 0]
        if len(reached) == 0:
            return {"median": -1, "p25": -1, "p75": -1, "p95": -1, "reach_pct": 0}

        return {
            "median": float(np.median(reached)),
            "p25": float(np.percentile(reached, 25)),
            "p75": float(np.percentile(reached, 75)),
            "p95": float(np.percentile(reached, 95)),
            "reach_pct": float(len(reached) / self.n_paths * 100),
        }

    @property
    def _n_days_approx(self) -> float:
        """Approximate number of trading days in the simulation."""
        return max(1, self.n_trades / 3.0)  # ~3 trades/day default

    def prob_5_consecutive_profitable_days(self) -> float:
        """Probability of achieving 5 consecutive profitable days in a path."""
        if not hasattr(self, "_p5cpd"):
            # Already have day_pnl logic via profitable_days, need consecutive
            # Recompute from equity paths with day grouping
            trades_per_day = max(1, int(round(self.n_trades / self._n_days_approx)))
            n_days = self.n_trades // trades_per_day

            if n_days < 5:
                self._p5cpd = 0.0
                return self._p5cpd

            # Build daily PnL matrix from trade-level equity changes
            diffs = np.diff(self.equity_paths, axis=1)  # (n_paths, n_trades)
            day_pnls = np.zeros((self.n_paths, n_days))
            for d in range(n_days):
                start = d * trades_per_day
                end = min((d + 1) * trades_per_day, self.n_trades)
                day_pnls[:, d] = diffs[:, start:end].sum(axis=1)

            profitable = day_pnls > 0  # (n_paths, n_days)

            # Check for 5 consecutive profitable days per path
            has_5 = np.zeros(self.n_paths, dtype=bool)
            for i in range(self.n_paths):
                streak = 0
                for d in range(n_days):
                    if profitable[i, d]:
                        streak += 1
                        if streak >= 5:
                            has_5[i] = True
                            break
                    else:
                        streak = 0

            self._p5cpd = float(has_5.mean())
        return self._p5cpd

    def summary(self) -> str:
        lines = [
            f"Monte Carlo: {self.n_paths:,} paths × {self.n_trades} trades",
            f"  Ruin probability:      {self.ruin_probability()*100:.1f}%",
            f"  Median P&L:            ${self.median_pnl():,.0f}",
            f"  P5 P&L:                ${self.percentile_pnl(5):,.0f}",
            f"  P25 P&L:               ${self.percentile_pnl(25):,.0f}",
            f"  P75 P&L:               ${self.percentile_pnl(75):,.0f}",
            f"  P95 P&L:               ${self.percentile_pnl(95):,.0f}",
            f"  Payout eligibility:    {self.payout_eligibility_pct()*100:.1f}%",
            f"  P90 max consec losses: {self.max_consecutive_losses_p90()}",
            f"  P(5 green days in row):{self.prob_5_consecutive_profitable_days()*100:.1f}%",
        ]
        dtt = self.days_to_target(4000.0)
        if dtt["median"] > 0:
            lines.append(f"  Days to $4K target:    {dtt['median']:.0f} (median), {dtt['p95']:.0f} (worst 5%)")
            lines.append(f"  Target reach rate:     {dtt['reach_pct']:.1f}%")
        return "\n".join(lines)

    def to_db_dict(self, config_name: str = "combined") -> dict[str, Any]:
        """Convert to dict suitable for BacktestResultsDB.insert_mc_run()."""
        dtt_eval = self.days_to_target(4000.0)
        dtt_payout = self.days_to_target(10000.0)
        return {
            "n_simulations": self.n_paths,
            "n_days": int(self._n_days_approx),
            "config_name": config_name,
            "trade_count_used": self.n_trades,
            "median_pnl": self.median_pnl(),
            "p5_pnl": self.percentile_pnl(5),
            "p25_pnl": self.percentile_pnl(25),
            "p75_pnl": self.percentile_pnl(75),
            "p95_pnl": self.percentile_pnl(95),
            "ruin_probability": self.ruin_probability(),
            "median_green_days": float(np.median(self.profitable_days)),
            "p90_max_consecutive_losses": self.max_consecutive_losses_p90(),
            "median_days_to_eval_target": dtt_eval["median"],
            "median_days_to_first_payout": dtt_payout["median"],
            "prob_5_profitable_days": self.prob_5_consecutive_profitable_days(),
        }


def run_monte_carlo(
    trade_pnls: Sequence[float],
    n_paths: int = 10_000,
    n_trades: int = 60,
    starting_equity: float = 50_000.0,
    drawdown_floor: float = 47_500.0,  # 50k - 2.5k Lucid max drawdown
    trades_per_day: float = 3.0,       # approximate daily trade count
    seed: int | None = 42,
) -> MCResult:
    """Run vectorized Monte Carlo simulation.

    Args:
        trade_pnls: Sequence of historical trade P&L values (dollars).
        n_paths: Number of simulation paths (10,000 = good balance speed/accuracy).
        n_trades: Trades per path (default 60 = ~20 trading days at 3/day).
        starting_equity: Account starting equity.
        drawdown_floor: Equity level that triggers eval failure (ruin).
        trades_per_day: Used to convert trade count to days for payout tracking.
        seed: Random seed for reproducibility.

    Returns:
        MCResult with full path data and summary statistics.
    """
    if seed is not None:
        rng = np.random.default_rng(seed)
    else:
        rng = np.random.default_rng()

    pnl_array = np.asarray(trade_pnls, dtype=float)
    if len(pnl_array) == 0:
        raise ValueError("trade_pnls is empty")

    # Sample trade outcomes: shape (n_paths, n_trades)
    sampled = rng.choice(pnl_array, size=(n_paths, n_trades), replace=True)

    # Build equity curves: cumulative sum from starting equity
    # equity_paths[:,0] = starting_equity, equity_paths[:,k] = equity after k trades
    cumulative = np.cumsum(sampled, axis=1)
    equity_paths = np.empty((n_paths, n_trades + 1), dtype=float)
    equity_paths[:, 0] = starting_equity
    equity_paths[:, 1:] = starting_equity + cumulative

    # Ruin: any bar where equity < drawdown_floor
    ruin_mask = (equity_paths < drawdown_floor).any(axis=1)

    # Max drawdown per path: max(peak - current) across time
    running_peak = np.maximum.accumulate(equity_paths, axis=1)
    drawdowns = running_peak - equity_paths
    max_drawdowns = drawdowns.max(axis=1)

    # Profitable "days": group trades into days, count days with net gain > 0
    trades_int = max(1, int(round(trades_per_day)))
    day_boundaries = range(1, n_trades + 1, trades_int)
    day_pnls: list[np.ndarray] = []
    prev = 0
    for boundary in day_boundaries:
        day_pnl = sampled[:, prev:boundary].sum(axis=1)
        day_pnls.append(day_pnl)
        prev = boundary
    day_pnl_matrix = np.stack(day_pnls, axis=1)  # (n_paths, n_days)
    profitable_days = (day_pnl_matrix > 0).sum(axis=1)

    return MCResult(
        n_paths=n_paths,
        n_trades=n_trades,
        starting_equity=starting_equity,
        drawdown_floor=drawdown_floor,
        equity_paths=equity_paths,
        final_equity=equity_paths[:, -1],
        max_drawdowns=max_drawdowns,
        ruin_mask=ruin_mask,
        profitable_days=profitable_days,
    )


def run_per_setup_mc(
    setup_trades: dict[str, list[float]],
    n_paths: int = 5_000,
    n_trades: int = 50,
    **kwargs,
) -> dict[str, MCResult]:
    """Run Monte Carlo for each setup independently.

    Args:
        setup_trades: Dict mapping setup name → list of P&L values.
        n_paths: Paths per setup.
        n_trades: Trades per path per setup.
        **kwargs: Passed to run_monte_carlo.

    Returns:
        Dict mapping setup name → MCResult.
    """
    results: dict[str, MCResult] = {}
    for setup_name, pnls in setup_trades.items():
        if len(pnls) < 10:
            continue  # Not enough data for meaningful simulation
        results[setup_name] = run_monte_carlo(
            pnls, n_paths=n_paths, n_trades=n_trades, **kwargs
        )
    return results


# ═══════════════════════════════════════════════════════════════
# Phase 2: Hardened Monte Carlo Engine
# ═══════════════════════════════════════════════════════════════

# Account configs to simulate — each filters trades differently
ACCOUNT_CONFIGS = {
    "combined": {
        "description": "All enabled strategies combined",
        "filter": lambda t: t.get("strategy") in {"FAIR_VALUE_GAP", "LEVEL_BREAK", "INVERSE_FVG", "FVG_REBALANCE"},
    },
    "all_strategies": {
        "description": "Every strategy (enabled + disabled)",
        "filter": lambda t: True,
    },
    "tier_s_only": {
        "description": "Only Tier S signals (highest conviction)",
        "filter": lambda t: t.get("tier") == "S",
    },
    "tier_s_a": {
        "description": "Tier S + A signals",
        "filter": lambda t: t.get("tier") in {"S", "A"},
    },
    "fair_value_gap": {
        "description": "FAIR_VALUE_GAP only",
        "filter": lambda t: t.get("strategy") == "FAIR_VALUE_GAP",
    },
    "level_break": {
        "description": "LEVEL_BREAK only",
        "filter": lambda t: t.get("strategy") == "LEVEL_BREAK",
    },
    "inverse_fvg": {
        "description": "INVERSE_FVG only",
        "filter": lambda t: t.get("strategy") == "INVERSE_FVG",
    },
}


class MonteCarloEngine:
    """Hardened Monte Carlo engine with multi-config and regime-aware sampling.

    Reads trades from BacktestResultsDB, runs MC for multiple account
    configurations, and stores results back to SQLite.

    Usage:
        from analysis.monte_carlo import MonteCarloEngine
        from analysis.backtest_db import BacktestResultsDB

        db = BacktestResultsDB()
        engine = MonteCarloEngine()
        results = engine.run_all_configs("bt_20260318_...", db)
        for config_name, mc_result in results.items():
            print(mc_result.summary())
    """

    def __init__(
        self,
        n_simulations: int = 10_000,
        n_days: int = 60,
        starting_equity: float = 50_000.0,
        max_drawdown: float = 2_500.0,
        trades_per_day: tuple[int, int] = (1, 4),
        seed: int | None = 42,
    ) -> None:
        self.n_simulations = n_simulations
        self.n_days = n_days
        self.starting_equity = starting_equity
        self.drawdown_floor = starting_equity - max_drawdown
        self.trades_per_day = trades_per_day
        self.seed = seed

    def run_all_configs(
        self,
        backtest_run_id: str,
        db: Any,
        configs: list[str] | None = None,
        oos_only: bool = True,
        persist: bool = True,
    ) -> dict[str, MCResult]:
        """Run Monte Carlo for all account configurations.

        Args:
            backtest_run_id: Run ID from the universal backtester.
            db: BacktestResultsDB instance.
            configs: Which configs to run (default: all).
            oos_only: Only use out-of-sample trades (recommended).
            persist: Store results in SQLite.

        Returns:
            Dict mapping config_name → MCResult.
        """
        # Load all trades for this run
        all_trades = db.get_run_trades(backtest_run_id)
        if oos_only:
            oos_trades = [t for t in all_trades if t.get("is_out_of_sample")]
            # Fall back to all trades if no OOS data
            trades_pool = oos_trades if oos_trades else all_trades
            sample_label = "OOS" if oos_trades else "combined"
        else:
            trades_pool = all_trades
            sample_label = "combined"

        logger.info(
            "MC Engine: %d trades (%s) from run %s",
            len(trades_pool), sample_label, backtest_run_id,
        )

        config_names = configs or list(ACCOUNT_CONFIGS.keys())
        results: dict[str, MCResult] = {}
        avg_tpd = (self.trades_per_day[0] + self.trades_per_day[1]) / 2
        n_trades = int(self.n_days * avg_tpd)

        for config_name in config_names:
            cfg = ACCOUNT_CONFIGS.get(config_name)
            if cfg is None:
                logger.warning("Unknown MC config: %s", config_name)
                continue

            # Filter trades for this config
            filtered = [t for t in trades_pool if cfg["filter"](t)]
            pnls = [t["pnl"] for t in filtered if t.get("pnl") is not None]

            if len(pnls) < 10:
                logger.info(
                    "  %s: %d trades (need ≥10), skipping",
                    config_name, len(pnls),
                )
                continue

            logger.info(
                "  %s: %d trades, running %d sims × %d trades...",
                config_name, len(pnls), self.n_simulations, n_trades,
            )

            mc_result = run_monte_carlo(
                trade_pnls=pnls,
                n_paths=self.n_simulations,
                n_trades=n_trades,
                starting_equity=self.starting_equity,
                drawdown_floor=self.drawdown_floor,
                trades_per_day=avg_tpd,
                seed=self.seed,
            )

            results[config_name] = mc_result

            # Log summary
            logger.info(
                "    Ruin: %.1f%% | Median: $%+.0f | P5: $%+.0f | "
                "P95: $%+.0f | Payout: %.1f%%",
                mc_result.ruin_probability() * 100,
                mc_result.median_pnl(),
                mc_result.percentile_pnl(5),
                mc_result.percentile_pnl(95),
                mc_result.payout_eligibility_pct() * 100,
            )

            # Persist to SQLite
            if persist:
                db_dict = mc_result.to_db_dict(config_name)
                db.insert_mc_run(backtest_run_id, config_name, db_dict)

        return results

    def run_with_regime_awareness(
        self,
        trades: list[dict[str, Any]],
        current_regime: str = "NORMAL",
        regime_field: str = "session",
    ) -> MCResult:
        """Enhanced MC that samples from regime-matched trade pools.

        Instead of randomly sampling from ALL historical trades, samples
        only from trades that occurred in a similar market regime.

        Args:
            trades: List of trade dicts with 'pnl' and regime_field columns.
            current_regime: Current market regime to match.
            regime_field: Field name in trade dict to match on.

        Returns:
            MCResult from regime-matched sampling.
        """
        # Split trades by regime
        regime_trades = [t for t in trades if t.get(regime_field) == current_regime]
        other_trades = [t for t in trades if t.get(regime_field) != current_regime]

        # If enough regime-matched trades, use 70% regime + 30% other
        # This prevents overfit to current regime while still biasing toward it
        if len(regime_trades) >= 20:
            regime_pnls = [t["pnl"] for t in regime_trades]
            other_pnls = [t["pnl"] for t in other_trades] if other_trades else regime_pnls
            # Weighted pool: 70% from matching regime
            pool = regime_pnls * 7 + other_pnls * 3
            logger.info(
                "Regime-aware MC: %d regime trades (%s), %d other → pool of %d",
                len(regime_trades), current_regime, len(other_trades), len(pool),
            )
        else:
            # Not enough regime-specific data, fall back to all trades
            pool = [t["pnl"] for t in trades]
            logger.info(
                "Regime-aware MC: only %d trades for %s, using full pool (%d)",
                len(regime_trades), current_regime, len(pool),
            )

        avg_tpd = (self.trades_per_day[0] + self.trades_per_day[1]) / 2
        n_trades = int(self.n_days * avg_tpd)

        return run_monte_carlo(
            trade_pnls=pool,
            n_paths=self.n_simulations,
            n_trades=n_trades,
            starting_equity=self.starting_equity,
            drawdown_floor=self.drawdown_floor,
            trades_per_day=avg_tpd,
            seed=self.seed,
        )

    def format_comparison_report(self, results: dict[str, MCResult]) -> str:
        """Format a comparison table across all configs."""
        lines = [
            "",
            "=" * 80,
            "  MONTE CARLO COMPARISON — ALL CONFIGURATIONS",
            "=" * 80,
            "",
            f"  {'Config':<20} {'Trades':>6} {'Ruin%':>6} {'Median$':>9} "
            f"{'P5$':>9} {'P95$':>9} {'MCL90':>5} {'5Green%':>7}",
            "  " + "-" * 75,
        ]

        for config_name, result in sorted(results.items()):
            lines.append(
                f"  {config_name:<20} "
                f"{result.n_trades:>6} "
                f"{result.ruin_probability()*100:>5.1f}% "
                f"${result.median_pnl():>+8,.0f} "
                f"${result.percentile_pnl(5):>+8,.0f} "
                f"${result.percentile_pnl(95):>+8,.0f} "
                f"{result.max_consecutive_losses_p90():>5} "
                f"{result.prob_5_consecutive_profitable_days()*100:>6.1f}%"
            )

        lines.append("")
        return "\n".join(lines)
