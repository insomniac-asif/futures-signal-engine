"""Kelly criterion position sizing — optimal risk per trade.

f* = (p * b - q) / b
Uses half-Kelly for safety. Adapts to Bayesian WR (live-updated).
"""

from __future__ import annotations

import logging
from typing import Any

logger = logging.getLogger(__name__)


class KellySizer:
    """Calculate optimal position size using Kelly criterion."""

    def __init__(self, max_risk_pct: float = 0.02, min_risk_pct: float = 0.005):
        """
        Args:
            max_risk_pct: Maximum risk per trade as fraction (default 2%)
            min_risk_pct: Minimum risk per trade as fraction (default 0.5%)
        """
        self.max_risk_pct = max_risk_pct
        self.min_risk_pct = min_risk_pct

    def calculate(self, win_rate: float, avg_win: float, avg_loss: float,
                  account_balance: float) -> dict[str, Any]:
        """Calculate optimal position size.

        Args:
            win_rate: Probability of winning (0.0 to 1.0) — use Bayesian WR
            avg_win: Average winning trade in dollars
            avg_loss: Average losing trade in dollars (positive number)
            account_balance: Current account balance

        Returns:
            Dict with Kelly fraction, risk dollars, and explanation.
        """
        if avg_loss <= 0 or win_rate <= 0 or account_balance <= 0:
            return self._default(account_balance)

        p = min(max(win_rate, 0.01), 0.99)  # clamp
        q = 1 - p
        b = avg_win / avg_loss  # payoff ratio

        # Full Kelly
        full_kelly = (p * b - q) / b

        # Half Kelly for safety
        half_kelly = full_kelly / 2

        # Clamp to min/max bounds
        risk_fraction = min(max(half_kelly, self.min_risk_pct), self.max_risk_pct)

        # If Kelly is negative, the edge isn't there — use minimum
        if full_kelly <= 0:
            risk_fraction = self.min_risk_pct
            explanation = (
                f"Kelly is negative ({full_kelly:.1%}) — no mathematical edge at "
                f"{p:.0%} WR with {b:.1f}x payoff. Using minimum size."
            )
        else:
            explanation = (
                f"Half-Kelly: {half_kelly:.1%} of account. "
                f"Based on {p:.0%} WR and {b:.1f}x win/loss ratio. "
                f"{'Capped at max ' + f'{self.max_risk_pct:.0%}' if half_kelly > self.max_risk_pct else ''}"
                f"{'Floored at min ' + f'{self.min_risk_pct:.0%}' if half_kelly < self.min_risk_pct else ''}"
            ).strip()

        risk_dollars = round(account_balance * risk_fraction, 2)

        return {
            "full_kelly": round(full_kelly, 4),
            "half_kelly": round(half_kelly, 4),
            "risk_fraction": round(risk_fraction, 4),
            "risk_dollars": risk_dollars,
            "win_rate": round(p, 4),
            "payoff_ratio": round(b, 2),
            "has_edge": full_kelly > 0,
            "explanation": explanation,
        }

    def _default(self, balance: float) -> dict[str, Any]:
        risk = round(balance * self.min_risk_pct, 2)
        return {
            "full_kelly": 0.0,
            "half_kelly": 0.0,
            "risk_fraction": self.min_risk_pct,
            "risk_dollars": risk,
            "win_rate": 0.0,
            "payoff_ratio": 0.0,
            "has_edge": False,
            "explanation": "Insufficient data for Kelly calculation. Using minimum size.",
        }

    def calculate_for_signal(self, strategy: str, instrument: str,
                             account_balance: float,
                             bayesian_manager=None) -> dict[str, Any]:
        """Calculate using Bayesian WR and historical avg win/loss.

        Args:
            strategy: e.g. "LEVEL_BREAK"
            instrument: e.g. "ES"
            account_balance: Current balance
            bayesian_manager: BayesianWinRateManager instance

        Returns:
            Kelly sizing dict.
        """
        # Get Bayesian WR
        wr = 0.5
        if bayesian_manager:
            wr = bayesian_manager.get_wr(strategy, instrument)

        # Get avg win/loss from tier_lookup
        avg_win = 55.0  # defaults from backtest
        avg_loss = 21.0
        try:
            from src.signals.tier_lookup import TIER_LOOKUP
            # Find the best match
            for key_pattern in [
                f"{strategy}|*|{instrument}|*",
                f"{strategy}|*|*|*",
            ]:
                if key_pattern in TIER_LOOKUP:
                    data = TIER_LOOKUP[key_pattern]
                    trades = data.get("trades", 0)
                    wins = data.get("wins", 0)
                    wr_bt = data.get("wr", 50) / 100
                    if trades > 0 and wins > 0:
                        # Approximate avg win/loss from PF
                        # PF = (wr * avg_win) / ((1-wr) * avg_loss)
                        # Use standard estimates from backtest
                        pass
                    break
        except Exception:
            pass

        # Use backtest averages by strategy
        strategy_avgs = {
            "LEVEL_BREAK": (55, 21),
            "LEVEL_REJECTION": (283, 38),
            "OR_FAILURE": (80, 30),
            "FVG_REBALANCE": (48, 35),
            "EMA_PULLBACK": (56, 45),
        }
        if strategy in strategy_avgs:
            avg_win, avg_loss = strategy_avgs[strategy]

        return self.calculate(wr, avg_win, avg_loss, account_balance)
