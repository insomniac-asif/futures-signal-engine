"""Bayesian win rate updating — live results update backtest priors.

Uses Beta distribution: starts with backtest WR as prior, updates with
every live trade result. After ~100 live trades, live data dominates.

This replaces static tier_lookup WR with adaptive estimates.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
STATE_PATH = PROJECT_ROOT / "data" / "bayesian_wr_state.json"


class BayesianWinRate:
    """Bayesian win rate estimator using Beta distribution."""

    def __init__(self, backtest_wr: float, backtest_trades: int):
        """
        Args:
            backtest_wr: Win rate from backtest (0.0 to 1.0)
            backtest_trades: Number of trades in backtest
        """
        # Weight backtest at 30% — live data takes over after ~100 trades
        prior_weight = max(backtest_trades * 0.3, 5)
        self.alpha = backtest_wr * prior_weight  # pseudo wins
        self.beta = (1 - backtest_wr) * prior_weight  # pseudo losses
        self.live_wins = 0
        self.live_losses = 0

    def update(self, won: bool) -> None:
        """Update with a live trade result."""
        if won:
            self.alpha += 1
            self.live_wins += 1
        else:
            self.beta += 1
            self.live_losses += 1

    def get_wr(self) -> float:
        """Expected win rate (mean of Beta distribution)."""
        total = self.alpha + self.beta
        if total <= 0:
            return 0.5
        return self.alpha / total

    def get_confidence_interval(self, percentile: float = 0.9) -> tuple[float, float]:
        """Confidence interval for the true win rate."""
        try:
            from scipy import stats
            dist = stats.beta(max(self.alpha, 0.5), max(self.beta, 0.5))
            low = float(dist.ppf((1 - percentile) / 2))
            high = float(dist.ppf(1 - (1 - percentile) / 2))
            return (round(low, 4), round(high, 4))
        except Exception:
            wr = self.get_wr()
            return (max(0, wr - 0.1), min(1, wr + 0.1))

    def get_effective_sample_size(self) -> float:
        """Total effective observations (prior + live)."""
        return self.alpha + self.beta

    def get_live_stats(self) -> dict[str, Any]:
        """Live-only statistics."""
        total_live = self.live_wins + self.live_losses
        return {
            "live_trades": total_live,
            "live_wins": self.live_wins,
            "live_losses": self.live_losses,
            "live_wr": self.live_wins / total_live if total_live > 0 else None,
        }

    def to_dict(self) -> dict:
        return {
            "alpha": self.alpha, "beta": self.beta,
            "live_wins": self.live_wins, "live_losses": self.live_losses,
        }

    @classmethod
    def from_dict(cls, data: dict, backtest_wr: float = 0.5, backtest_trades: int = 10) -> "BayesianWinRate":
        obj = cls(backtest_wr, backtest_trades)
        obj.alpha = data.get("alpha", obj.alpha)
        obj.beta = data.get("beta", obj.beta)
        obj.live_wins = data.get("live_wins", 0)
        obj.live_losses = data.get("live_losses", 0)
        return obj


class BayesianWinRateManager:
    """Manages Bayesian WR estimators for all strategy+instrument combos."""

    def __init__(self):
        self._estimators: dict[str, BayesianWinRate] = {}
        self._load_state()

    def _key(self, strategy: str, instrument: str) -> str:
        return f"{strategy}|{instrument}"

    def get_or_create(self, strategy: str, instrument: str,
                      backtest_wr: float = 0.5, backtest_trades: int = 10) -> BayesianWinRate:
        """Get or create estimator for a strategy+instrument combo."""
        key = self._key(strategy, instrument)
        if key not in self._estimators:
            self._estimators[key] = BayesianWinRate(backtest_wr, backtest_trades)
        return self._estimators[key]

    def update(self, strategy: str, instrument: str, won: bool) -> float:
        """Update with a trade result. Returns new WR estimate."""
        key = self._key(strategy, instrument)
        if key not in self._estimators:
            # Create with neutral prior if we don't have backtest data
            self._estimators[key] = BayesianWinRate(0.5, 10)
        self._estimators[key].update(won)
        self._save_state()
        return self._estimators[key].get_wr()

    def get_wr(self, strategy: str, instrument: str) -> float:
        """Get current WR estimate. Returns 0.5 if no data."""
        key = self._key(strategy, instrument)
        if key in self._estimators:
            return self._estimators[key].get_wr()
        return 0.5

    def get_all_stats(self) -> dict[str, dict]:
        """Get stats for all estimators."""
        result = {}
        for key, est in self._estimators.items():
            result[key] = {
                "wr": round(est.get_wr(), 4),
                "ci_90": est.get_confidence_interval(0.9),
                "effective_n": round(est.get_effective_sample_size(), 1),
                **est.get_live_stats(),
            }
        return result

    def _save_state(self) -> None:
        try:
            STATE_PATH.parent.mkdir(parents=True, exist_ok=True)
            data = {k: v.to_dict() for k, v in self._estimators.items()}
            STATE_PATH.write_text(json.dumps(data, indent=2))
        except Exception:
            logger.debug("Failed to save Bayesian WR state", exc_info=True)

    def _load_state(self) -> None:
        try:
            if STATE_PATH.exists():
                data = json.loads(STATE_PATH.read_text())
                for key, state in data.items():
                    self._estimators[key] = BayesianWinRate.from_dict(state)
                logger.info("Loaded Bayesian WR state: %d estimators", len(self._estimators))
        except Exception:
            logger.debug("Failed to load Bayesian WR state", exc_info=True)

    def initialize_from_tier_lookup(self) -> int:
        """Bootstrap estimators from the static tier_lookup data."""
        try:
            from src.signals.tier_lookup import TIER_LOOKUP
            count = 0
            for key, data in TIER_LOOKUP.items():
                parts = key.split("|")
                if len(parts) >= 3 and "*" not in parts[1] and "*" not in parts[2]:
                    strategy = parts[0]
                    instrument = parts[2]
                    combo_key = self._key(strategy, instrument)
                    if combo_key not in self._estimators:
                        wr = data["wr"] / 100.0
                        trades = data["trades"]
                        self._estimators[combo_key] = BayesianWinRate(wr, trades)
                        count += 1
            self._save_state()
            logger.info("Initialized %d Bayesian WR estimators from tier_lookup", count)
            return count
        except Exception:
            logger.debug("Failed to initialize from tier_lookup", exc_info=True)
            return 0
