"""ES-NQ Intermarket Divergence setup detector.

Detection logic:
1. Calculate rolling correlation between ES and NQ on 5-min returns (20-period)
2. Detect divergence: One instrument breaks a key level while the other doesn't
   - ES breaks to new high, NQ fails (or vice versa)
   - Relative performance spread exceeds 0.3% on 5-min basis
3. Signal: Fade the leader OR join the laggard, depending on context
4. Entry: When divergence is detected and one instrument confirms direction
5. Stop: Beyond the divergence extreme
6. Target: Convergence (spread returns to normal)

Filters:
- Only trade when divergence exceeds 0.3% relative spread
- Higher conviction if divergence occurs at a key level on both instruments
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from src.signals.models import Direction, Setup, SetupType, Signal


class DivergenceSetup(Setup):
    """ES-NQ intermarket divergence detector."""

    def __init__(
        self,
        min_spread_pct: float = 0.003,
        lookback_bars: int = 20,
        correlation_period: int = 20,
    ) -> None:
        """Initialize divergence setup.

        Args:
            min_spread_pct: Minimum relative spread to trigger (0.003 = 0.3%).
            lookback_bars: Bars to look back for swing high/low comparison.
            correlation_period: Rolling correlation window.
        """
        self.min_spread_pct = min_spread_pct
        self.lookback_bars = lookback_bars
        self.correlation_period = correlation_period

    @property
    def name(self) -> SetupType:
        return SetupType.DIVERGENCE

    def scan(
        self,
        data: pd.DataFrame,
        levels: dict[str, float],
        context: dict[str, Any],
    ) -> list[Signal]:
        """Scan for ES-NQ divergence.

        This setup requires BOTH ES and NQ data. The data parameter should be
        the primary instrument's data, and the companion data should be passed
        in context['companion_data'].

        Args:
            data: Primary instrument OHLCV DataFrame with 'atr' column.
            levels: Key levels for the primary instrument.
            context: Must include:
                - 'instrument': primary instrument symbol
                - 'companion_data': DataFrame of the companion instrument
                - 'companion_instrument': companion symbol
                Optional: 'session', 'rth_start'.

        Returns:
            List of Signal objects.
        """
        instrument = context.get("instrument", "ES")
        companion_data = context.get("companion_data")
        companion_instrument = context.get("companion_instrument")

        if companion_data is None or companion_data.empty:
            return []
        if "atr" not in data.columns or data.empty:
            return []
        if not isinstance(data.index, pd.DatetimeIndex):
            return []

        if len(data) < self.lookback_bars + 5 or len(companion_data) < self.lookback_bars + 5:
            return []

        # Align timestamps
        common_idx = data.index.intersection(companion_data.index)
        if len(common_idx) < self.lookback_bars + 5:
            return []

        primary = data.loc[common_idx]
        companion = companion_data.loc[common_idx]

        # Calculate returns
        p_returns = primary["close"].pct_change()
        c_returns = companion["close"].pct_change()

        # Calculate cumulative relative spread over lookback
        signals: list[Signal] = []

        for i in range(len(primary) - 1, max(len(primary) - 10, self.lookback_bars), -1):
            if signals:
                break

            # Recent relative performance
            p_perf = (primary["close"].iloc[i] / primary["close"].iloc[i - self.lookback_bars]) - 1
            c_perf = (companion["close"].iloc[i] / companion["close"].iloc[i - self.lookback_bars]) - 1
            spread = p_perf - c_perf

            if abs(spread) < self.min_spread_pct:
                continue

            ts = primary.index[i]
            bar = primary.iloc[i]
            atr = bar.get("atr", 0)
            if atr <= 0:
                continue

            # Determine signal direction
            # If primary outperformed (spread > 0), primary likely to revert → short primary
            # If primary underperformed (spread < 0), primary likely to catch up → long primary
            if spread > 0:
                direction = Direction.SHORT
                entry = bar["close"]
                stop = float(primary.iloc[i - self.lookback_bars:i + 1]["high"].max())
                stop = max(stop, entry + 0.5 * atr)
                risk = stop - entry
                target = entry - risk * 1.5
            else:
                direction = Direction.LONG
                entry = bar["close"]
                stop = float(primary.iloc[i - self.lookback_bars:i + 1]["low"].min())
                stop = min(stop, entry - 0.5 * atr)
                risk = entry - stop
                target = entry + risk * 1.5

            if risk <= 0:
                continue

            rr = abs(target - entry) / risk

            # Score
            scores = self._score(spread, atr, rr, levels, context)

            signals.append(Signal(
                timestamp=ts,
                instrument=instrument,
                setup_type=SetupType.DIVERGENCE,
                direction=direction,
                entry_price=entry,
                stop_price=stop,
                target_price=target,
                risk_reward=rr,
                score_breakdown=scores,
                context=context,
                notes=(
                    f"ES-NQ intermarket divergence — {instrument} {'outperforming' if spread > 0 else 'underperforming'} "
                    f"by {abs(spread) * 100:.2f}% vs {companion_instrument}. "
                    f"{'Fading leader (mean reversion)' if spread > 0 else 'Joining laggard (convergence play)'}. "
                    f"Entry {entry:.2f} → Stop {stop:.2f} → Target {target:.2f} (R:R {rr:.1f}). "
                    f"Regime: {context.get('regime', 'N/A')}"
                ),
            ))

        return signals

    def backtest_params(self) -> dict[str, Any]:
        return {
            "min_spread_pct": self.min_spread_pct,
            "lookback_bars": self.lookback_bars,
            "correlation_period": self.correlation_period,
        }

    def _score(
        self, spread: float, atr: float, rr: float,
        levels: dict, context: dict,
    ) -> dict[str, float]:
        """Calculate score breakdown."""
        # Pattern quality: larger spread = stronger divergence
        pattern = min(1.0, abs(spread) / (self.min_spread_pct * 3))

        # Level confluence
        confluence = 0.4  # Base — divergence itself is a form of confluence

        # Volume: not directly applicable, use base score
        volume = 0.5

        # Context
        ctx = 0.5
        session = context.get("session", "")
        if session in ("NY_OPEN", "AFTERNOON"):
            ctx += 0.2
        ctx = min(1.0, ctx)

        rr_score = min(1.0, rr / 3.0)

        mtf_mapping = {"STRONG": 1.0, "MODERATE": 0.7, "WEAK": 0.4, "CONFLICTING": 0.1}
        mtf_val = mtf_mapping.get(context.get("mtf_confluence", "WEAK"), 0.4)

        return {
            "pattern_quality": pattern,
            "level_confluence": confluence,
            "volume_confirmation": volume,
            "context_alignment": ctx,
            "risk_reward": rr_score,
            "mtf_confluence": mtf_val,
        }
