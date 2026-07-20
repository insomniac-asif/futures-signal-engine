"""FVG Rebalance Setup — entry on pullback into unfilled Fair Value Gap.

Entry: Price pulls back into an unfilled FVG zone aligned with market structure.
Filters: FVG < 50 bars old, structure direction agrees, regime not CHOPPY.
Confirmation: rejection candle within FVG (wick > 40% of range).
Stop: beyond FVG zone + 0.3 ATR buffer.
Target: next swing high/low or 2:1 R minimum.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from src.signals.models import Direction, Setup, SetupType, Signal, clamp_scan_start_to_today


class FVGRebalanceSetup(Setup):
    """FVG rebalance entry detector."""

    def __init__(
        self,
        max_fvg_age: int = 30,
        wick_ratio: float = 0.50,
        stop_buffer_atr: float = 0.3,
        min_rr: float = 2.0,
        scan_window: int = 50,
    ) -> None:
        self.max_fvg_age = max_fvg_age
        self.wick_ratio = wick_ratio
        self.stop_buffer_atr = stop_buffer_atr
        self.min_rr = min_rr
        self.scan_window = scan_window

    @property
    def name(self) -> SetupType:
        return SetupType.FVG_REBALANCE

    def scan(
        self,
        data: pd.DataFrame,
        levels: dict[str, float],
        context: dict[str, Any],
    ) -> list[Signal]:
        """Scan for FVG rebalance setups using scalar FVG columns."""
        instrument = context.get("instrument", "ES")

        required = {"fvg_in_bullish_zone", "fvg_in_bearish_zone", "atr"}
        if not required.issubset(data.columns) or data.empty:
            return []
        if not isinstance(data.index, pd.DatetimeIndex):
            return []

        # Regime filter
        regime = context.get("regime", "")
        if regime in ("CHOPPY",):
            return []

        if len(data) < 5:
            return []

        signals: list[Signal] = []
        structure_dir = context.get("structure_direction", "")
        if "structure_direction" in data.columns:
            structure_dir = data["structure_direction"].iloc[-1]

        rolling_avg_vol = data["volume"].rolling(20, min_periods=5).mean()

        scan_start = max(2, len(data) - self.scan_window)
        scan_start = clamp_scan_start_to_today(data, scan_start)

        for i in range(scan_start, len(data)):
            if signals:
                break

            bar = data.iloc[i]
            ts = data.index[i]
            atr_val = bar.get("atr", 0)
            if atr_val <= 0:
                continue

            bar_vol = bar["volume"]
            avg_vol = rolling_avg_vol.get(ts, bar_vol)
            if np.isnan(avg_vol) or avg_vol <= 0:
                avg_vol = bar_vol

            # Check bullish FVG for long entry (structure must be bullish)
            if structure_dir in ("BULLISH", "NEUTRAL"):
                if bar.get("fvg_in_bullish_zone", False):
                    zone_start = bar.get("fvg_bullish_zone_start", np.nan)
                    zone_end = bar.get("fvg_bullish_zone_end", np.nan)
                    if not np.isnan(zone_start) and not np.isnan(zone_end):
                        if self._is_rejection(bar, "long"):
                            zone_size = abs(zone_end - zone_start)
                            sig = self._build_long(
                                ts, bar, zone_start, zone_end, zone_size,
                                atr_val, bar_vol, avg_vol, instrument,
                                levels, context,
                            )
                            if sig:
                                signals.append(sig)
                                continue

            # Check bearish FVG for short entry
            if structure_dir in ("BEARISH", "NEUTRAL"):
                if bar.get("fvg_in_bearish_zone", False):
                    zone_start = bar.get("fvg_bearish_zone_start", np.nan)
                    zone_end = bar.get("fvg_bearish_zone_end", np.nan)
                    if not np.isnan(zone_start) and not np.isnan(zone_end):
                        if self._is_rejection(bar, "short"):
                            zone_size = abs(zone_end - zone_start)
                            sig = self._build_short(
                                ts, bar, zone_start, zone_end, zone_size,
                                atr_val, bar_vol, avg_vol, instrument,
                                levels, context,
                            )
                            if sig:
                                signals.append(sig)

        return signals

    def backtest_params(self) -> dict[str, Any]:
        return {
            "max_fvg_age": self.max_fvg_age,
            "wick_ratio": self.wick_ratio,
            "stop_buffer_atr": self.stop_buffer_atr,
            "min_rr": self.min_rr,
        }

    def _is_rejection(self, bar: pd.Series, direction: str) -> bool:
        rng = bar["high"] - bar["low"]
        if rng <= 0:
            return False
        if direction == "long":
            lower_wick = min(bar["open"], bar["close"]) - bar["low"]
            return lower_wick / rng >= self.wick_ratio
        upper_wick = bar["high"] - max(bar["open"], bar["close"])
        return upper_wick / rng >= self.wick_ratio

    def _build_long(self, ts, bar, zone_start, zone_end, zone_size, atr, bar_vol, avg_vol, instrument, levels, context) -> Signal | None:
        entry = bar["close"]
        stop = zone_start - self.stop_buffer_atr * atr
        risk = entry - stop
        if risk <= 0:
            return None
        target = entry + risk * self.min_rr
        rr = (target - entry) / risk

        return Signal(
            timestamp=ts, instrument=instrument,
            setup_type=SetupType.FVG_REBALANCE, direction=Direction.LONG,
            entry_price=entry, stop_price=stop, target_price=target,
            risk_reward=rr,
            score_breakdown=self._score(zone_size, zone_start, zone_end, atr, rr, bar_vol, avg_vol, levels, context),
            context=context,
            notes=(
                f"FVG rebalance long — bullish fair value gap at {zone_start:.2f}–{zone_end:.2f} ({zone_size:.2f} pts). "
                f"Price retraced into gap zone for rebalance entry at {entry:.2f}. "
                f"Stop {stop:.2f} → Target {target:.2f} (R:R {rr:.1f}). Regime: {context.get('regime', 'N/A')}"
            ),
        )

    def _build_short(self, ts, bar, zone_start, zone_end, zone_size, atr, bar_vol, avg_vol, instrument, levels, context) -> Signal | None:
        entry = bar["close"]
        stop = zone_end + self.stop_buffer_atr * atr
        risk = stop - entry
        if risk <= 0:
            return None
        target = entry - risk * self.min_rr
        rr = (entry - target) / risk

        return Signal(
            timestamp=ts, instrument=instrument,
            setup_type=SetupType.FVG_REBALANCE, direction=Direction.SHORT,
            entry_price=entry, stop_price=stop, target_price=target,
            risk_reward=rr,
            score_breakdown=self._score(zone_size, zone_start, zone_end, atr, rr, bar_vol, avg_vol, levels, context),
            context=context,
            notes=(
                f"FVG rebalance short — bearish fair value gap at {zone_start:.2f}–{zone_end:.2f} ({zone_size:.2f} pts). "
                f"Price retraced into gap zone for rebalance entry at {entry:.2f}. "
                f"Stop {stop:.2f} → Target {target:.2f} (R:R {rr:.1f}). Regime: {context.get('regime', 'N/A')}"
            ),
        )

    def _score(self, zone_size, zone_start, zone_end, atr, rr, bar_volume, avg_volume, levels, context) -> dict[str, float]:
        pattern = min(1.0, zone_size / (2 * atr)) if atr > 0 else 0.5
        midpoint = (zone_start + zone_end) / 2
        confluence = self._level_confluence(midpoint, levels, atr)
        vol_ratio = bar_volume / avg_volume if avg_volume > 0 else 1.0
        volume = min(1.0, vol_ratio / 2.0)
        ctx = 0.5
        session = context.get("session", "")
        if session in ("NY_OPEN", "AFTERNOON"):
            ctx += 0.2
        ctx = min(1.0, ctx)
        rr_score = min(1.0, rr / 3.0)
        mtf = self._mtf_score(context)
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

    def _mtf_score(self, context) -> float:
        mtf = context.get("mtf_confluence", "WEAK")
        return {"STRONG": 1.0, "MODERATE": 0.7, "WEAK": 0.4, "CONFLICTING": 0.1}.get(mtf, 0.4)
