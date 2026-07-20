"""Bayesian win rate estimation using Beta conjugate prior.

For each setup, maintains a Beta posterior over the true win rate.
As new trades arrive, the posterior is updated with a single multiplication
(conjugate update: Beta(α, β) + win → Beta(α+1, β), + loss → Beta(α, β+1)).

Usage:
    from analysis.bayesian import BayesianWinRate, estimate_all_setups
    bwr = BayesianWinRate(prior_alpha=2.0, prior_beta=3.0)
    bwr.update(won=True)
    bwr.update(won=False)
    print(bwr.posterior_mean(), bwr.credible_interval())
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
from scipy import stats


@dataclass
class BayesianWinRate:
    """Beta-binomial Bayesian estimator for win rate.

    Prior: Beta(alpha, beta).
      - alpha=2, beta=3 encodes a weak prior of ~40% win rate with low confidence.
      - alpha=1, beta=1 is a uniform (uninformative) prior.

    After n_wins wins and n_losses losses, posterior is:
      Beta(alpha + n_wins, beta + n_losses)
    """

    prior_alpha: float = 2.0
    prior_beta: float = 3.0
    setup_name: str = ""

    _n_wins: int = field(default=0, init=False, repr=False)
    _n_losses: int = field(default=0, init=False, repr=False)

    @property
    def alpha(self) -> float:
        return self.prior_alpha + self._n_wins

    @property
    def beta(self) -> float:
        return self.prior_beta + self._n_losses

    @property
    def n_trades(self) -> int:
        return self._n_wins + self._n_losses

    def update(self, won: bool) -> None:
        """Update posterior with a new trade outcome."""
        if won:
            self._n_wins += 1
        else:
            self._n_losses += 1

    def update_batch(self, wins: int, losses: int) -> None:
        """Batch update from aggregated counts."""
        self._n_wins += wins
        self._n_losses += losses

    def posterior_mean(self) -> float:
        """E[p] = alpha / (alpha + beta)."""
        return self.alpha / (self.alpha + self.beta)

    def posterior_mode(self) -> float:
        """Mode = (alpha - 1) / (alpha + beta - 2). Returns 0 if alpha < 1."""
        if self.alpha < 1 or self.beta < 1:
            return 0.0
        return (self.alpha - 1) / (self.alpha + self.beta - 2)

    def credible_interval(self, width: float = 0.95) -> tuple[float, float]:
        """Highest density credible interval at given width (default 95%)."""
        lo = (1 - width) / 2
        hi = 1 - lo
        dist = stats.beta(self.alpha, self.beta)
        return (float(dist.ppf(lo)), float(dist.ppf(hi)))

    def probability_above(self, threshold: float) -> float:
        """P(true win rate > threshold)."""
        return float(1 - stats.beta.cdf(threshold, self.alpha, self.beta))

    def probability_above_breakeven(self, rr: float) -> float:
        """P(win rate > breakeven given R:R ratio).

        Breakeven WR = 1 / (1 + R:R)
        """
        breakeven = 1.0 / (1.0 + rr)
        return self.probability_above(breakeven)

    def posterior_samples(self, n: int = 10_000) -> np.ndarray:
        """Draw samples from the posterior Beta distribution."""
        return np.random.default_rng(42).beta(self.alpha, self.beta, size=n)

    def summary(self) -> dict[str, Any]:
        ci = self.credible_interval()
        return {
            "setup": self.setup_name,
            "n_trades": self.n_trades,
            "n_wins": self._n_wins,
            "n_losses": self._n_losses,
            "posterior_mean": round(self.posterior_mean(), 4),
            "posterior_mode": round(self.posterior_mode(), 4),
            "ci_95_lo": round(ci[0], 4),
            "ci_95_hi": round(ci[1], 4),
            "prob_above_50pct": round(self.probability_above(0.50), 4),
            "prob_above_40pct": round(self.probability_above(0.40), 4),
        }


def estimate_all_setups(
    setup_results: dict[str, dict[str, Any]],
    prior_alpha: float = 2.0,
    prior_beta: float = 3.0,
) -> dict[str, BayesianWinRate]:
    """Build Bayesian win rate estimators for all setups.

    Args:
        setup_results: Dict mapping setup_name → {"wins": int, "losses": int}.
        prior_alpha: Prior successes (default 2 → weak 40% prior).
        prior_beta: Prior failures.

    Returns:
        Dict mapping setup_name → BayesianWinRate with posterior updated.
    """
    estimators: dict[str, BayesianWinRate] = {}
    for name, stats_dict in setup_results.items():
        bwr = BayesianWinRate(
            prior_alpha=prior_alpha,
            prior_beta=prior_beta,
            setup_name=name,
        )
        bwr.update_batch(
            wins=int(stats_dict.get("wins", 0)),
            losses=int(stats_dict.get("losses", 0)),
        )
        estimators[name] = bwr
    return estimators


def format_bayesian_report(estimators: dict[str, BayesianWinRate]) -> str:
    """Return a markdown table of Bayesian estimates for all setups."""
    lines = [
        "## Bayesian Win Rate Estimates (Beta Conjugate Prior)",
        "",
        "Prior: Beta(2, 3) — weak 40% WR prior, low confidence.",
        "",
        "| Setup | Trades | Freq WR | Posterior Mean | 95% CI | P(WR>40%) | P(WR>50%) |",
        "|-------|--------|---------|----------------|--------|-----------|-----------|",
    ]
    for name, bwr in sorted(estimators.items(), key=lambda x: -x[1].posterior_mean()):
        ci = bwr.credible_interval()
        freq_wr = bwr._n_wins / bwr.n_trades if bwr.n_trades > 0 else 0
        lines.append(
            f"| {name} | {bwr.n_trades} | {freq_wr*100:.1f}% | "
            f"{bwr.posterior_mean()*100:.1f}% | "
            f"{ci[0]*100:.1f}%–{ci[1]*100:.1f}% | "
            f"{bwr.probability_above(0.40)*100:.1f}% | "
            f"{bwr.probability_above(0.50)*100:.1f}% |"
        )
    return "\n".join(lines)


# ═══════════════════════════════════════════════════════════════
# Phase 3: Full Bayesian estimation engine with slicing & persistence
# ═══════════════════════════════════════════════════════════════

import logging
import math
from typing import Any

logger = logging.getLogger(__name__)


def estimate_from_backtest(
    backtest_run_id: str,
    db: Any,
    prior_alpha: float = 2.0,
    prior_beta: float = 3.0,
    oos_only: bool = True,
    persist: bool = True,
) -> dict[str, BayesianWinRate]:
    """Run Bayesian estimation on every strategy/instrument/session slice.

    Reads trades from BacktestResultsDB, computes posteriors for each
    slice, and optionally persists to the bayesian_estimates table.

    Args:
        backtest_run_id: Run ID from universal backtester.
        db: BacktestResultsDB instance.
        prior_alpha: Beta prior alpha (default 2 = weak 40% WR prior).
        prior_beta: Beta prior beta.
        oos_only: Only use out-of-sample trades.
        persist: Store results in SQLite.

    Returns:
        Dict mapping slice_key → BayesianWinRate estimator.
    """
    all_trades = db.get_run_trades(backtest_run_id)
    if oos_only:
        trades = [t for t in all_trades if t.get("is_out_of_sample")]
        if not trades:
            trades = all_trades  # fall back
    else:
        trades = all_trades

    logger.info("Bayesian estimation: %d trades from run %s", len(trades), backtest_run_id)

    estimators: dict[str, BayesianWinRate] = {}

    # Slice dimensions
    strategies = sorted(set(t["strategy"] for t in trades))
    instruments = sorted(set(t["instrument"] for t in trades))
    sessions = sorted(set(t.get("session", "") for t in trades if t.get("session")))

    # ── Per-strategy (all instruments, all sessions) ─────────
    for strat in strategies:
        strat_trades = [t for t in trades if t["strategy"] == strat]
        wins = sum(1 for t in strat_trades if t["pnl"] > 0)
        losses = len(strat_trades) - wins
        bwr = BayesianWinRate(prior_alpha=prior_alpha, prior_beta=prior_beta,
                              setup_name=strat)
        bwr.update_batch(wins, losses)
        key = strat
        estimators[key] = bwr

        if persist:
            _persist_estimate(db, backtest_run_id, bwr, strat, None, None)

    # ── Per-strategy × per-instrument ────────────────────────
    for strat in strategies:
        for inst in instruments:
            slice_trades = [t for t in trades
                           if t["strategy"] == strat and t["instrument"] == inst]
            if len(slice_trades) < 5:
                continue
            wins = sum(1 for t in slice_trades if t["pnl"] > 0)
            losses = len(slice_trades) - wins
            bwr = BayesianWinRate(prior_alpha=prior_alpha, prior_beta=prior_beta,
                                  setup_name=f"{strat}_{inst}")
            bwr.update_batch(wins, losses)
            key = f"{strat}_{inst}"
            estimators[key] = bwr

            if persist:
                _persist_estimate(db, backtest_run_id, bwr, strat, inst, None)

    # ── Per-strategy × per-instrument × per-session ──────────
    for strat in strategies:
        for inst in instruments:
            for sess in sessions:
                if not sess:
                    continue
                slice_trades = [
                    t for t in trades
                    if t["strategy"] == strat
                    and t["instrument"] == inst
                    and t.get("session") == sess
                ]
                if len(slice_trades) < 5:
                    continue
                wins = sum(1 for t in slice_trades if t["pnl"] > 0)
                losses = len(slice_trades) - wins
                bwr = BayesianWinRate(
                    prior_alpha=prior_alpha, prior_beta=prior_beta,
                    setup_name=f"{strat}_{inst}_{sess}",
                )
                bwr.update_batch(wins, losses)
                key = f"{strat}_{inst}_{sess}"
                estimators[key] = bwr

                if persist:
                    _persist_estimate(db, backtest_run_id, bwr, strat, inst, sess)

    logger.info("Bayesian: %d estimates computed", len(estimators))
    return estimators


def estimate_with_recency_weighting(
    trades: list[dict[str, Any]],
    half_life_days: int = 30,
    prior_alpha: float = 2.0,
    prior_beta: float = 3.0,
) -> BayesianWinRate:
    """Bayesian estimation with exponential recency weighting.

    Recent trades get more weight. A trade from half_life_days ago
    gets 50% weight, 2×half_life gets 25%, etc.

    Args:
        trades: List of trade dicts with 'pnl' and 'entry_time' fields.
        half_life_days: Half-life in calendar days for exponential decay.
        prior_alpha: Beta prior alpha.
        prior_beta: Beta prior beta.

    Returns:
        BayesianWinRate with weighted updates.
    """
    import pandas as pd

    if not trades:
        return BayesianWinRate(prior_alpha=prior_alpha, prior_beta=prior_beta)

    # Parse timestamps and compute weights
    now = pd.Timestamp.now(tz="US/Eastern")
    decay = math.log(2) / max(1, half_life_days)

    weighted_wins = 0.0
    weighted_losses = 0.0

    for t in trades:
        try:
            ts = pd.Timestamp(t["entry_time"])
            if ts.tzinfo is None:
                ts = ts.tz_localize("UTC").tz_convert("US/Eastern")
            days_ago = max(0, (now - ts).total_seconds() / 86400)
        except Exception:
            days_ago = half_life_days  # default to half weight

        weight = math.exp(-decay * days_ago)

        if t.get("pnl", 0) > 0:
            weighted_wins += weight
        else:
            weighted_losses += weight

    # Round to nearest integer for Beta update (conservative)
    bwr = BayesianWinRate(prior_alpha=prior_alpha, prior_beta=prior_beta,
                          setup_name="recency_weighted")
    bwr.update_batch(int(round(weighted_wins)), int(round(weighted_losses)))
    return bwr


def _persist_estimate(
    db: Any,
    backtest_run_id: str,
    bwr: BayesianWinRate,
    strategy: str,
    instrument: str | None,
    session: str | None,
) -> None:
    """Store a single Bayesian estimate in the DB."""
    ci90 = bwr.credible_interval(0.90)
    ci95 = bwr.credible_interval(0.95)
    freq_wr = bwr._n_wins / bwr.n_trades if bwr.n_trades > 0 else 0

    db.insert_bayesian_estimate(backtest_run_id, {
        "strategy": strategy,
        "instrument": instrument,
        "session": session,
        "n_trades": bwr.n_trades,
        "observed_wr": freq_wr,
        "posterior_mean": bwr.posterior_mean(),
        "ci90_lower": ci90[0],
        "ci90_upper": ci90[1],
        "ci95_lower": ci95[0],
        "ci95_upper": ci95[1],
        "prob_above_50": bwr.probability_above(0.50),
        "prob_above_60": bwr.probability_above(0.60),
    })


def format_full_bayesian_report(estimators: dict[str, BayesianWinRate]) -> str:
    """Format a comprehensive Bayesian report for all slices."""
    lines = [
        "",
        "=" * 80,
        "  BAYESIAN WIN RATE ESTIMATES",
        "=" * 80,
        "",
        f"  {'Slice':<35} {'N':>4} {'Freq WR':>7} {'Post Mean':>9} "
        f"{'90% CI':>14} {'P(>50%)':>7}",
        "  " + "-" * 78,
    ]

    for key in sorted(estimators.keys()):
        bwr = estimators[key]
        if bwr.n_trades < 5:
            continue
        ci = bwr.credible_interval(0.90)
        freq_wr = bwr._n_wins / bwr.n_trades if bwr.n_trades > 0 else 0
        lines.append(
            f"  {key:<35} {bwr.n_trades:>4} "
            f"{freq_wr*100:>6.1f}% "
            f"{bwr.posterior_mean()*100:>8.1f}% "
            f"{ci[0]*100:>5.1f}-{ci[1]*100:>5.1f}% "
            f"{bwr.probability_above(0.50)*100:>6.1f}%"
        )

    lines.append("")
    return "\n".join(lines)
