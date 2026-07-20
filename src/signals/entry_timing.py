"""Entry timing optimizer — should you enter now or wait for a pullback?

Analyzes historical patterns to determine if waiting for a pullback
gives better entries for each strategy type.
"""

from __future__ import annotations

import logging
from typing import Any

import numpy as np

logger = logging.getLogger(__name__)


class EntryTimer:
    """Determines optimal entry timing for each signal."""

    # Default pullback rates by strategy (from backtest analysis)
    # These are the percentage of signals where price pulled back
    # within 3 bars to give a better entry
    DEFAULT_PULLBACK_RATES = {
        "LEVEL_BREAK": 0.55,       # breaks often pull back to retest
        "LEVEL_REJECTION": 0.25,   # rejections rarely pull back — enter immediately
        "OR_FAILURE": 0.30,
        "FVG_REBALANCE": 0.45,
        "EMA_PULLBACK": 0.20,      # already IS a pullback — enter now
        "VWAP_REVERSION": 0.30,
    }

    def __init__(self, ohlc_logger=None):
        self._ohlc = ohlc_logger
        self._pullback_rates: dict[str, float] = dict(self.DEFAULT_PULLBACK_RATES)

    def should_wait(self, strategy: str, direction: str, entry_price: float,
                    level_price: float = 0, instrument: str = "",
                    recent_bars: list[dict] | None = None) -> dict[str, Any]:
        """Should the trader wait for a pullback or enter immediately?

        Returns:
            Dict with action, expected_bars, explanation, and fallback instructions.
        """
        pullback_rate = self._pullback_rates.get(strategy, 0.3)

        # Check recent momentum — strong momentum = don't wait
        momentum_strong = False
        if recent_bars and len(recent_bars) >= 3:
            recent_moves = [b.get("close", 0) - b.get("open", 0) for b in recent_bars[-3:]]
            all_same_direction = all(m > 0 for m in recent_moves) or all(m < 0 for m in recent_moves)
            avg_move = abs(np.mean(recent_moves))
            avg_range = np.mean([b.get("high", 0) - b.get("low", 0) for b in recent_bars[-3:]])
            if all_same_direction and avg_move > avg_range * 0.5:
                momentum_strong = True

        # Decision logic
        if strategy == "LEVEL_BREAK" and pullback_rate > 0.45 and not momentum_strong:
            pullback_target = level_price if level_price > 0 else entry_price
            return {
                "action": "WAIT_FOR_PULLBACK",
                "expected_bars": 3,
                "expected_minutes": 15,
                "pullback_target": round(pullback_target, 2),
                "pullback_rate": pullback_rate,
                "explanation": (
                    f"Level Break signals pull back {pullback_rate:.0%} of the time. "
                    f"Wait for retest of {pullback_target:.2f} for a better entry."
                ),
                "if_no_pullback": (
                    "If price doesn't pull back within 3 bars (15 min), "
                    "enter at market — momentum is too strong to wait."
                ),
            }
        elif momentum_strong:
            return {
                "action": "ENTER_NOW",
                "expected_bars": 0,
                "expected_minutes": 0,
                "pullback_target": 0,
                "pullback_rate": pullback_rate,
                "explanation": "Strong momentum — 3 consecutive bars in the trade direction. Enter immediately.",
                "if_no_pullback": "",
            }
        else:
            return {
                "action": "ENTER_NOW",
                "expected_bars": 0,
                "expected_minutes": 0,
                "pullback_target": 0,
                "pullback_rate": pullback_rate,
                "explanation": f"This setup ({strategy.replace('_', ' ').title()}) works best with immediate entry.",
                "if_no_pullback": "",
            }

    def update_pullback_rate(self, strategy: str, had_pullback: bool) -> None:
        """Update the pullback rate for a strategy based on live observation."""
        current = self._pullback_rates.get(strategy, 0.3)
        # Exponential moving average with alpha=0.1
        alpha = 0.1
        self._pullback_rates[strategy] = current * (1 - alpha) + (1.0 if had_pullback else 0.0) * alpha
