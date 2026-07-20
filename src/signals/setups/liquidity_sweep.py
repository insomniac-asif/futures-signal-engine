"""Liquidity Sweep Reversal Setup.

Entry: After a confirmed liquidity sweep (price hunts stops, reverses back).
Filters: sweep must hit a known pool or key level, volume spike, FVG/OB nearby.
Confirmation: close back inside the swept level within 1-3 bars.
Stop: beyond the sweep wick + 0.3 ATR.
Target: nearest opposing liquidity pool or FVG.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from src.signals.models import Direction, Setup, SetupType, Signal, clamp_scan_start_to_today


class LiquiditySweepSetup(Setup):
    """Liquidity sweep reversal detector."""

    def __init__(
        self,
        stop_buffer_atr: float = 0.3,
        min_rr: float = 1.0,  # Loosened from 1.5 — let TheBrain filter on quality
        scan_window: int = 50,
    ) -> None:
        self.stop_buffer_atr = stop_buffer_atr
        self.min_rr = min_rr
        self.scan_window = scan_window

    @property
    def name(self) -> SetupType:
        return SetupType.LIQUIDITY_SWEEP

    def scan(
        self,
        data: pd.DataFrame,
        levels: dict[str, float],
        context: dict[str, Any],
    ) -> list[Signal]:
        """Scan for liquidity sweep reversal setups."""
        instrument = context.get("instrument", "ES")

        # Use all session data (futures trade 23h/day)
        required = {"liq_sweep_detected", "liq_sweep_direction", "liq_sweep_level", "atr"}
        if not required.issubset(data.columns) or data.empty:
            return []
        if not isinstance(data.index, pd.DatetimeIndex):
            return []

        scan_data = data
        if len(scan_data) < 3:
            return []

        # Compute rolling average volume for scoring
        rolling_avg_vol = data["volume"].rolling(20, min_periods=5).mean()

        signals: list[Signal] = []

        scan_start = max(0, len(scan_data) - self.scan_window)
        scan_start = clamp_scan_start_to_today(scan_data, scan_start)

        for i in range(scan_start, len(scan_data)):
            if signals:
                break

            bar = scan_data.iloc[i]
            ts = scan_data.index[i]

            if not bar.get("liq_sweep_detected", False):
                continue

            atr_val = bar.get("atr", 0)
            if atr_val <= 0:
                continue

            sweep_dir = bar.get("liq_sweep_direction", "")
            swept_level = bar.get("liq_sweep_level", np.nan)
            if np.isnan(swept_level):
                continue

            entry = bar["close"]

            if sweep_dir == "BULLISH":
                # Swept lows and reversed up → long
                stop = bar["low"] - self.stop_buffer_atr * atr_val
                risk = entry - stop
                if risk <= 0:
                    continue
                target = self._find_target_above(bar, levels, atr_val, entry, risk)
                rr = (target - entry) / risk
                if rr < self.min_rr:
                    continue
                direction = Direction.LONG

            elif sweep_dir == "BEARISH":
                # Swept highs and reversed down → short
                stop = bar["high"] + self.stop_buffer_atr * atr_val
                risk = stop - entry
                if risk <= 0:
                    continue
                target = self._find_target_below(bar, levels, atr_val, entry, risk)
                rr = (entry - target) / risk
                if rr < self.min_rr:
                    continue
                direction = Direction.SHORT
            else:
                continue

            avg_vol = rolling_avg_vol.get(ts, bar["volume"])
            if np.isnan(avg_vol) or avg_vol <= 0:
                avg_vol = bar["volume"]
            scores = self._score(bar, atr_val, rr, levels, context, avg_vol)

            signals.append(Signal(
                timestamp=ts, instrument=instrument,
                setup_type=SetupType.LIQUIDITY_SWEEP,
                direction=direction,
                entry_price=entry, stop_price=stop, target_price=target,
                risk_reward=rr,
                score_breakdown=scores,
                context=context,
                notes=(
                    f"Liquidity sweep {sweep_dir.lower()} — price swept {'below' if sweep_dir == 'bullish' else 'above'} "
                    f"liquidity at {swept_level:.2f} then reversed. "
                    f"Entry {entry:.2f} → Stop {stop:.2f} → Target {target:.2f} (R:R {rr:.1f}). "
                    f"Regime: {context.get('regime', 'N/A')}"
                ),
            ))

        return signals

    def backtest_params(self) -> dict[str, Any]:
        return {
            "stop_buffer_atr": self.stop_buffer_atr,
            "min_rr": self.min_rr,
        }

    def _find_target_above(self, bar, levels, atr, entry, risk):
        candidates = []
        for key in ("pdh", "onh", "or_high"):
            val = levels.get(key)
            if val is not None and val > entry + 0.5 * atr:
                candidates.append(val)
        # Use nearest pool distance if available
        pool_dist = bar.get("liq_nearest_pool_above", np.nan)
        if not np.isnan(pool_dist) and pool_dist > 0:
            candidates.append(entry + pool_dist)
        if candidates:
            return min(candidates)
        return entry + risk * self.min_rr

    def _find_target_below(self, bar, levels, atr, entry, risk):
        candidates = []
        for key in ("pdl", "onl", "or_low"):
            val = levels.get(key)
            if val is not None and val < entry - 0.5 * atr:
                candidates.append(val)
        pool_dist = bar.get("liq_nearest_pool_below", np.nan)
        if not np.isnan(pool_dist) and pool_dist > 0:
            candidates.append(entry - pool_dist)
        if candidates:
            return max(candidates)
        return entry - risk * self.min_rr

    def _score(self, bar, atr, rr, levels, context, avg_vol: float):
        # Pattern: volume spike magnitude
        vol_ratio = bar["volume"] / avg_vol if avg_vol > 0 else 1.0
        pattern = min(1.0, vol_ratio / 2.0)

        confluence = self._level_confluence(bar.get("liq_sweep_level", bar["close"]), levels, atr)
        volume = min(1.0, vol_ratio / 2.0)
        ctx = 0.5
        session = context.get("session", "")
        if session in ("NY_OPEN", "AFTERNOON"):
            ctx += 0.2
        ctx = min(1.0, ctx)
        rr_score = min(1.0, rr / 3.0)
        mtf = {"STRONG": 1.0, "MODERATE": 0.7, "WEAK": 0.4, "CONFLICTING": 0.1}.get(
            context.get("mtf_confluence", "WEAK"), 0.4)

        return {
            "pattern_quality": pattern, "level_confluence": confluence,
            "volume_confirmation": volume, "context_alignment": ctx,
            "risk_reward": rr_score, "mtf_confluence": mtf,
        }

    def _level_confluence(self, price, levels, atr):
        if atr <= 0:
            return 0.3
        count = sum(1 for k in ("pdh", "pdl", "pdc", "onh", "onl")
                    if levels.get(k) is not None and abs(price - levels[k]) <= 0.5 * atr)
        return min(1.0, 0.3 + count * 0.2)
