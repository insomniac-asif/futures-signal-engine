"""EMA Pullback in Trend setup detector.

Detection logic:
1. Establish trend: Price above 21 EMA AND 9 EMA above 21 EMA (uptrend, reverse for down)
2. Pullback: Price retraces to touch or cross the 9 EMA (shallow) or 21 EMA (deep)
3. Reclaim: First candle that closes back above the EMA with body > 50% of range
4. Volume: Reclaim candle volume > pullback candle average volume
5. Entry: Close of reclaim candle
6. Stop: Below pullback low (or below the EMA that was tested)
7. Target: Previous swing high/low, or 1.5:1 R

Filters:
- Must be in TRENDING regime (skip in RANGE or CHOP)
- Pullback should be 3-8 candles (< 3 is noise, > 8 means trend weakening)
- Skip if pullback penetrates the 50 EMA — trend structure breaking down
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from src.signals.models import Direction, Regime, Setup, SetupType, Signal


class EMAPullbackSetup(Setup):
    """EMA pullback in trend detector."""

    def __init__(
        self,
        min_pullback_bars: int = 3,
        max_pullback_bars: int = 8,
        body_ratio: float = 0.50,
        target_rr: float = 1.5,
    ) -> None:
        """Initialize EMA pullback setup.

        Args:
            min_pullback_bars: Minimum bars in the pullback (< this is noise).
            max_pullback_bars: Maximum bars in the pullback (> this means weakening).
            body_ratio: Reclaim candle body must be > this fraction of range.
            target_rr: Default R:R for target calculation.
        """
        self.min_pullback_bars = min_pullback_bars
        self.max_pullback_bars = max_pullback_bars
        self.body_ratio = body_ratio
        self.target_rr = target_rr

    @property
    def name(self) -> SetupType:
        return SetupType.EMA_PULLBACK

    def scan(
        self,
        data: pd.DataFrame,
        levels: dict[str, float],
        context: dict[str, Any],
    ) -> list[Signal]:
        """Scan for EMA pullback setups.

        Args:
            data: OHLCV DataFrame with 'ema_9', 'ema_21', 'ema_50', 'atr' columns.
            levels: Key levels dict.
            context: Must include 'instrument'. Optional: 'regime', 'session', 'rth_start'.

        Returns:
            List of Signal objects.
        """
        instrument = context.get("instrument", "ES")

        required = {"ema_9", "ema_21", "ema_50", "atr"}
        if not required.issubset(data.columns) or data.empty:
            return []
        if not isinstance(data.index, pd.DatetimeIndex):
            return []

        # Regime filter: only trade in trending
        regime = context.get("regime")
        if regime is None and "regime" in data.columns:
            regime = data["regime"].iloc[-1]
        if regime in (Regime.RANGING.value, Regime.CHOPPY.value,
                      Regime.RANGING, Regime.CHOPPY):
            return []

        if len(data) < 15:
            return []

        signals: list[Signal] = []

        # Check for uptrend pullback
        sig = self._scan_direction(data, Direction.LONG, instrument, levels, context)
        if sig:
            signals.append(sig)

        # Check for downtrend pullback
        sig = self._scan_direction(data, Direction.SHORT, instrument, levels, context)
        if sig:
            signals.append(sig)

        return signals

    def backtest_params(self) -> dict[str, Any]:
        return {
            "min_pullback_bars": self.min_pullback_bars,
            "max_pullback_bars": self.max_pullback_bars,
            "body_ratio": self.body_ratio,
            "target_rr": self.target_rr,
        }

    def _scan_direction(
        self, data: pd.DataFrame, direction: Direction,
        instrument: str, levels: dict, context: dict,
    ) -> Signal | None:
        """Scan for pullback in one direction."""
        n = len(data)

        for i in range(n - 1, max(n - 20, self.max_pullback_bars + 5), -1):
            bar = data.iloc[i]
            atr = bar.get("atr", 0)
            if atr <= 0:
                continue

            if direction == Direction.LONG:
                trend_ok = self._is_uptrend(data, i)
            else:
                trend_ok = self._is_downtrend(data, i)

            if not trend_ok:
                continue

            # Find pullback
            pullback = self._find_pullback(data, i, direction)
            if pullback is None:
                continue

            pb_start, pb_end, pb_bars = pullback

            # Check pullback didn't break 50 EMA
            if self._broke_50_ema(data, pb_start, pb_end, direction):
                continue

            # Check reclaim candle (bar at index i)
            if not self._is_reclaim(bar, direction):
                continue

            # Volume check: reclaim candle volume > pullback average
            pb_avg_vol = data.iloc[pb_start:pb_end + 1]["volume"].mean()
            if bar["volume"] < pb_avg_vol:
                continue

            # Build signal
            entry = bar["close"]

            if direction == Direction.LONG:
                pb_low = data.iloc[pb_start:pb_end + 1]["low"].min()
                stop = min(float(pb_low), float(bar.get("ema_21", pb_low)))
                risk = entry - stop
                if risk <= 0:
                    continue
                target = entry + risk * self.target_rr
            else:
                pb_high = data.iloc[pb_start:pb_end + 1]["high"].max()
                stop = max(float(pb_high), float(bar.get("ema_21", pb_high)))
                risk = stop - entry
                if risk <= 0:
                    continue
                target = entry - risk * self.target_rr

            rr = self.target_rr
            scores = self._score(bar, data, pb_bars, atr, rr, levels, context)

            return Signal(
                timestamp=data.index[i],
                instrument=instrument,
                setup_type=SetupType.EMA_PULLBACK,
                direction=direction,
                entry_price=entry,
                stop_price=stop,
                target_price=target,
                risk_reward=rr,
                score_breakdown=scores,
                context=context,
                notes=(
                    f"EMA pullback {'long' if direction == Direction.LONG else 'short'} — "
                    f"{pb_bars}-bar pullback to {'9' if bar['close'] > bar.get('ema_21', 0) else '21'} EMA "
                    f"(9 EMA: {bar.get('ema_9', 0):.2f}, 21 EMA: {bar.get('ema_21', 0):.2f}). "
                    f"Reclaim candle closed at {entry:.2f} with volume confirmation. "
                    f"Entry {entry:.2f} → Stop {stop:.2f} → Target {target:.2f} (R:R {rr:.1f}). "
                    f"Regime: {context.get('regime', 'N/A')}"
                ),
            )

        return None

    def _is_uptrend(self, data: pd.DataFrame, idx: int) -> bool:
        """Check if uptrend is established at the given index."""
        bar = data.iloc[idx]
        return (
            bar["close"] > bar["ema_21"]
            and bar["ema_9"] > bar["ema_21"]
        )

    def _is_downtrend(self, data: pd.DataFrame, idx: int) -> bool:
        """Check if downtrend is established at the given index."""
        bar = data.iloc[idx]
        return (
            bar["close"] < bar["ema_21"]
            and bar["ema_9"] < bar["ema_21"]
        )

    def _find_pullback(
        self, data: pd.DataFrame, reclaim_idx: int, direction: Direction,
    ) -> tuple[int, int, int] | None:
        """Find a pullback ending just before the reclaim bar.

        Returns:
            (start_idx, end_idx, num_bars) or None if no valid pullback.
        """
        # Look backwards from reclaim bar to find pullback
        end_idx = reclaim_idx - 1
        if end_idx < 0:
            return None

        start_idx = end_idx
        for j in range(end_idx, max(end_idx - self.max_pullback_bars - 1, 0), -1):
            bar = data.iloc[j]
            if direction == Direction.LONG:
                # Pullback = bars where price dipped toward/below 9 EMA
                if bar["low"] <= bar["ema_9"]:
                    start_idx = j
                elif bar["close"] > bar["ema_9"] * 1.002:
                    break  # Price was clearly above 9 EMA — pullback started after this
            else:
                if bar["high"] >= bar["ema_9"]:
                    start_idx = j
                elif bar["close"] < bar["ema_9"] * 0.998:
                    break

        pb_bars = end_idx - start_idx + 1
        if pb_bars < self.min_pullback_bars or pb_bars > self.max_pullback_bars:
            return None

        return start_idx, end_idx, pb_bars

    def _broke_50_ema(
        self, data: pd.DataFrame, start: int, end: int, direction: Direction,
    ) -> bool:
        """Check if pullback broke through the 50 EMA (trend structure broken)."""
        for j in range(start, end + 1):
            bar = data.iloc[j]
            if direction == Direction.LONG and bar["close"] < bar["ema_50"]:
                return True
            if direction == Direction.SHORT and bar["close"] > bar["ema_50"]:
                return True
        return False

    def _is_reclaim(self, bar: pd.Series, direction: Direction) -> bool:
        """Check if bar is a valid reclaim candle."""
        candle_range = bar["high"] - bar["low"]
        if candle_range <= 0:
            return False

        body = abs(bar["close"] - bar["open"])
        if body / candle_range < self.body_ratio:
            return False

        if direction == Direction.LONG:
            return bar["close"] > bar["open"] and bar["close"] > bar["ema_9"]
        else:
            return bar["close"] < bar["open"] and bar["close"] < bar["ema_9"]

    def _score(
        self, bar, data, pb_bars, atr, rr, levels, context,
    ) -> dict[str, float]:
        """Calculate score breakdown."""
        # Pattern: cleaner pullback (fewer bars, strong reclaim) scores higher
        pattern = 0.5
        if self.min_pullback_bars <= pb_bars <= 5:
            pattern += 0.2  # Sweet spot
        body_ratio = abs(bar["close"] - bar["open"]) / (bar["high"] - bar["low"])
        pattern = min(1.0, pattern + body_ratio * 0.3)

        # Confluence
        confluence = self._level_confluence(bar["close"], levels, atr)

        # Volume
        vol_score = 0.5  # Already passed volume check to get here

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
            "volume_confirmation": vol_score,
            "context_alignment": ctx,
            "risk_reward": rr_score,
            "mtf_confluence": mtf_val,
        }

    def _level_confluence(self, price: float, levels: dict, atr: float) -> float:
        """Score level confluence near entry."""
        if atr <= 0:
            return 0.3
        threshold = 0.5 * atr
        count = 0
        for key in ("pdh", "pdl", "pdc", "onh", "onl"):
            val = levels.get(key)
            if val is not None and abs(price - val) <= threshold:
                count += 1
        return min(1.0, 0.3 + count * 0.2)
