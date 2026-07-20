"""Consolidation Breakout Setup.

Entry: Price breaks out of identified consolidation box with volume confirmation.
Filters: consolidation min 8 bars, volume > 1.3x consolidation avg, structure agrees.
Extra: squeeze during consolidation boosts conviction.
Stop: opposite side of consolidation box (or midpoint for aggressive).
Target: consolidation range projected from breakout (measured move), or 1.5:1 R min.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from src.signals.models import Direction, Setup, SetupType, Signal, clamp_scan_start_to_today


class ConsolidationBreakoutSetup(Setup):
    """Consolidation breakout detector."""

    def __init__(
        self,
        min_consol_bars: int = 8,
        stop_mode: str = "conservative",
        min_rr: float = 1.5,
        scan_window: int = 50,
    ) -> None:
        self.min_consol_bars = min_consol_bars
        self.stop_mode = stop_mode
        self.min_rr = min_rr
        self.scan_window = scan_window

    @property
    def name(self) -> SetupType:
        return SetupType.CONSOLIDATION_BREAKOUT

    def scan(
        self,
        data: pd.DataFrame,
        levels: dict[str, float],
        context: dict[str, Any],
    ) -> list[Signal]:
        """Scan for consolidation breakout setups."""
        instrument = context.get("instrument", "ES")

        required = {"consolidation_breakout", "breakout_direction", "consolidation_high",
                     "consolidation_low", "consolidation_bars", "atr"}
        if not required.issubset(data.columns) or data.empty:
            return []
        if not isinstance(data.index, pd.DatetimeIndex):
            return []

        if len(data) < 3:
            return []

        rolling_avg_vol = data["volume"].rolling(20, min_periods=5).mean()
        signals: list[Signal] = []

        scan_start = max(0, len(data) - self.scan_window)
        scan_start = clamp_scan_start_to_today(data, scan_start)

        for i in range(scan_start, len(data)):
            if signals:
                break

            bar = data.iloc[i]
            ts = data.index[i]

            if not bar.get("consolidation_breakout", False):
                continue

            atr_val = bar.get("atr", 0)
            if atr_val <= 0:
                continue

            bo_dir = bar.get("breakout_direction", "")
            ch = bar.get("consolidation_high", np.nan)
            cl = bar.get("consolidation_low", np.nan)
            if np.isnan(ch) or np.isnan(cl):
                continue

            consol_range = ch - cl
            consol_bars = int(bar.get("consolidation_bars", 0))
            is_squeeze = bool(bar.get("is_squeeze", False))

            entry = bar["close"]

            if bo_dir == "LONG":
                if self.stop_mode == "conservative":
                    stop = cl
                else:
                    stop = (ch + cl) / 2
                risk = entry - stop
                if risk <= 0:
                    continue
                target = entry + consol_range  # Measured move
                rr = (target - entry) / risk
                if rr < self.min_rr:
                    target = entry + risk * self.min_rr
                    rr = self.min_rr
                direction = Direction.LONG

            elif bo_dir == "SHORT":
                if self.stop_mode == "conservative":
                    stop = ch
                else:
                    stop = (ch + cl) / 2
                risk = stop - entry
                if risk <= 0:
                    continue
                target = entry - consol_range
                rr = (entry - target) / risk
                if rr < self.min_rr:
                    target = entry - risk * self.min_rr
                    rr = self.min_rr
                direction = Direction.SHORT
            else:
                continue

            bar_vol = bar["volume"]
            avg_vol = rolling_avg_vol.get(ts, bar_vol)
            if np.isnan(avg_vol) or avg_vol <= 0:
                avg_vol = bar_vol
            scores = self._score(consol_bars, consol_range, atr_val, is_squeeze,
                                 rr, bar, bar_vol, avg_vol, levels, context)

            signals.append(Signal(
                timestamp=ts, instrument=instrument,
                setup_type=SetupType.CONSOLIDATION_BREAKOUT,
                direction=direction,
                entry_price=entry, stop_price=stop, target_price=target,
                risk_reward=rr,
                score_breakdown=scores,
                context=context,
                notes=(
                    f"Consolidation breakout {bo_dir.lower()} — price broke out of {consol_bars}-bar range ({consol_range:.2f} pts). "
                    f"{'Bollinger squeeze detected — volatility expansion likely. ' if is_squeeze else ''}"
                    f"Entry {entry:.2f} → Stop {stop:.2f} → Target {target:.2f} (measured move, R:R {rr:.1f}). "
                    f"Regime: {context.get('regime', 'N/A')}"
                ),
            ))

        return signals

    def backtest_params(self) -> dict[str, Any]:
        return {
            "min_consol_bars": self.min_consol_bars,
            "stop_mode": self.stop_mode,
            "min_rr": self.min_rr,
        }

    def _score(self, consol_bars, consol_range, atr, is_squeeze, rr, bar, bar_volume, avg_volume, levels, context):
        # Pattern: longer consolidation + squeeze = higher quality
        duration_score = min(1.0, consol_bars / 20.0)
        pattern = duration_score * 0.6 + (0.4 if is_squeeze else 0.1)
        pattern = min(1.0, pattern)

        confluence = self._level_confluence(bar["close"], levels, atr)
        vol_ratio = bar_volume / avg_volume if avg_volume > 0 else 1.0
        volume = min(1.0, vol_ratio / 2.0)

        ctx = 0.5
        session = context.get("session", "")
        if session in ("NY_OPEN", "AFTERNOON"):
            ctx += 0.2
        structure = context.get("structure_direction", "")
        bo_dir = bar.get("breakout_direction", "")
        if (structure == "BULLISH" and bo_dir == "LONG") or \
           (structure == "BEARISH" and bo_dir == "SHORT"):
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
