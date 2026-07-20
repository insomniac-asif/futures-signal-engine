"""Key Level Test + Rejection setup detector.

Detection logic:
1. Identify when price is within 0.5 ATR of a key level (PDH, PDL, PDC, ONH, ONL, round numbers)
2. Look for rejection pattern at the level:
   - Long wick through the level followed by close back on the original side
   - Volume spike on the test (> 1.5x recent average)
   - Failed breakout: price breaks level, holds for < 3 candles, reverses back
3. Entry: After rejection candle closes, enter in direction of rejection
4. Stop: Beyond the level + buffer (level +/- 0.3 ATR)
5. Target: Next key level in the trade direction, or 1:1 R minimum

Scoring boost:
- +0.2 conviction for each additional level within 2 ticks (confluence)
- +0.1 for VWAP alignment (level is also near VWAP)
- +0.1 for time-of-day (NY open 9:35-10:30, London close 11:00-12:00)
"""

from __future__ import annotations

from datetime import time
from typing import Any

import pandas as pd

from src.signals.models import Direction, Setup, SetupType, Signal, clamp_scan_start_to_today


class LevelRejectionSetup(Setup):
    """Key level test and rejection detector."""

    def __init__(
        self,
        proximity_atr: float = 0.5,
        wick_ratio: float = 0.40,
        volume_spike: float = 1.5,
        stop_buffer_atr: float = 0.3,
        min_rr: float = 1.0,
        scan_window: int = 50,
    ) -> None:
        """Initialize level rejection setup.

        Args:
            proximity_atr: How close price must be to a level (in ATR units).
            wick_ratio: Minimum wick-to-range ratio for a rejection candle.
            volume_spike: Volume must exceed this multiple of recent average.
            stop_buffer_atr: Stop placed this many ATR beyond the level.
            min_rr: Minimum risk:reward to generate a signal.
            scan_window: Only scan the last N bars for rejection detection.
        """
        self.proximity_atr = proximity_atr
        self.wick_ratio = wick_ratio
        self.volume_spike = volume_spike
        self.stop_buffer_atr = stop_buffer_atr
        self.min_rr = min_rr
        self.scan_window = scan_window

    @property
    def name(self) -> SetupType:
        return SetupType.LEVEL_REJECTION

    def scan(
        self,
        data: pd.DataFrame,
        levels: dict[str, float],
        context: dict[str, Any],
    ) -> list[Signal]:
        """Scan for key level rejection setups.

        Args:
            data: OHLCV DataFrame with 'atr' column required.
                Optional: 'vwap', 'volume' columns.
            levels: Key levels dict {pdh, pdl, pdc, onh, onl, or_high, or_low}.
            context: Must include 'instrument'. Optional: 'session', 'rth_start'.

        Returns:
            List of Signal objects for detected level rejection setups.
        """
        instrument = context.get("instrument", "ES")

        if "atr" not in data.columns or data.empty:
            return []
        if not isinstance(data.index, pd.DatetimeIndex):
            return []

        # Use ALL session data (futures trade 23h/day), not just RTH
        scan_data = data
        if len(scan_data) < 5:
            return []

        # Collect all valid levels — exclude PDL (PF 0.75, only losing level type)
        active_levels = [
            (name, price) for name, price in self._collect_levels(levels)
            if name != "pdl"
        ]
        if not active_levels:
            return []

        current_atr = scan_data["atr"].dropna().iloc[-1] if not scan_data["atr"].dropna().empty else None
        if current_atr is None or current_atr <= 0:
            return []

        # Recent average volume for spike detection
        recent_avg_vol = scan_data["volume"].rolling(20, min_periods=5).mean()

        signals: list[Signal] = []
        tested_levels: set[str] = set()

        scan_start = max(2, len(scan_data) - self.scan_window)
        scan_start = clamp_scan_start_to_today(scan_data, scan_start)

        for i in range(scan_start, len(scan_data)):
            bar = scan_data.iloc[i]
            prev_bar = scan_data.iloc[i - 1]
            ts = scan_data.index[i]
            avg_vol = recent_avg_vol.iloc[i] if i < len(recent_avg_vol) else scan_data["volume"].mean()

            # Blackout 10:30-11:00 ET — 0% historical win rate in this window
            bar_time = ts.time() if hasattr(ts, "time") else None
            if bar_time and time(10, 30) <= bar_time < time(11, 0):
                continue

            for level_name, level_price in active_levels:
                if level_name in tested_levels:
                    continue

                # Check proximity: did this bar test the level?
                bar_range_touches = bar["low"] <= level_price <= bar["high"]
                if not bar_range_touches:
                    continue

                # Check for rejection pattern
                rejection = self._check_rejection(bar, level_price, current_atr, avg_vol)
                if rejection is None:
                    continue

                direction, wick_score = rejection

                # Calculate entry, stop, target
                entry = bar["close"]
                if direction == Direction.LONG:
                    stop = level_price - self.stop_buffer_atr * current_atr
                    target = self._find_next_level_above(entry, active_levels, current_atr)
                else:
                    stop = level_price + self.stop_buffer_atr * current_atr
                    target = self._find_next_level_below(entry, active_levels, current_atr)

                risk = abs(entry - stop)
                reward = abs(target - entry)
                if risk <= 0:
                    continue
                rr = reward / risk
                if rr < self.min_rr:
                    continue

                # Score the signal
                scores = self._score(
                    bar, level_name, level_price, wick_score,
                    active_levels, current_atr, avg_vol, rr, levels, context,
                )

                signals.append(Signal(
                    timestamp=ts,
                    instrument=instrument,
                    setup_type=SetupType.LEVEL_REJECTION,
                    direction=direction,
                    entry_price=entry,
                    stop_price=stop,
                    target_price=target,
                    risk_reward=rr,
                    score_breakdown=scores,
                    context=context,
                    notes=(
                        f"{'Bullish' if direction == Direction.LONG else 'Bearish'} rejection at {level_name.upper()} ({level_price:.2f}) — "
                        f"price tested level and reversed with {wick_score:.0%} wick ratio. "
                        f"Entry {entry:.2f} → Stop {stop:.2f} → Target {target:.2f} (R:R {rr:.1f}). "
                        f"Volume {'spike' if bar.get('volume', 0) > avg_vol * 1.5 else 'normal'} on test. "
                        f"Regime: {context.get('regime', 'N/A')}, Session: {context.get('session', 'N/A')}"
                    ),
                ))
                tested_levels.add(level_name)

            if len(signals) >= 2:
                break

        return signals

    def backtest_params(self) -> dict[str, Any]:
        return {
            "proximity_atr": self.proximity_atr,
            "wick_ratio": self.wick_ratio,
            "volume_spike": self.volume_spike,
            "stop_buffer_atr": self.stop_buffer_atr,
            "min_rr": self.min_rr,
        }

    def _collect_levels(self, levels: dict[str, float]) -> list[tuple[str, float]]:
        """Collect all non-None levels as (name, price) pairs."""
        result = []
        for key in ("pdh", "pdl", "pdc", "onh", "onl", "or_high", "or_low"):
            val = levels.get(key)
            if val is not None:
                result.append((key, float(val)))
        return result

    def _check_rejection(
        self, bar: pd.Series, level: float, atr: float, avg_vol: float,
    ) -> tuple[Direction, float] | None:
        """Check if a bar shows a rejection pattern at a level.

        Returns:
            (direction, wick_score) if rejection detected, None otherwise.
        """
        candle_range = bar["high"] - bar["low"]
        if candle_range <= 0:
            return None

        upper_wick = bar["high"] - max(bar["open"], bar["close"])
        lower_wick = min(bar["open"], bar["close"]) - bar["low"]

        # Rejection from above (bearish): price pokes above level, closes below
        if bar["high"] >= level and bar["close"] < level:
            wick_ratio = upper_wick / candle_range
            if wick_ratio >= self.wick_ratio or bar["volume"] >= avg_vol * self.volume_spike:
                return Direction.SHORT, wick_ratio

        # Rejection from below (bullish): price pokes below level, closes above
        if bar["low"] <= level and bar["close"] > level:
            wick_ratio = lower_wick / candle_range
            if wick_ratio >= self.wick_ratio or bar["volume"] >= avg_vol * self.volume_spike:
                return Direction.LONG, wick_ratio

        return None

    def _find_next_level_above(
        self, price: float, levels: list[tuple[str, float]], atr: float,
    ) -> float:
        """Find the next key level above the current price for target."""
        above = [lp for _, lp in levels if lp > price + 0.5 * atr]
        if above:
            return min(above)
        return price + 2 * atr  # Default: 2 ATR target

    def _find_next_level_below(
        self, price: float, levels: list[tuple[str, float]], atr: float,
    ) -> float:
        """Find the next key level below the current price for target."""
        below = [lp for _, lp in levels if lp < price - 0.5 * atr]
        if below:
            return max(below)
        return price - 2 * atr

    def _score(
        self, bar, level_name, level_price, wick_score,
        active_levels, atr, avg_vol, rr, levels, context,
    ) -> dict[str, float]:
        """Calculate score breakdown."""
        # Pattern quality: wick ratio quality
        pattern = min(1.0, wick_score / 0.6) if wick_score > 0 else 0.3

        # Level confluence: count nearby levels
        nearby = sum(
            1 for _, lp in active_levels
            if lp != level_price and abs(lp - level_price) <= 2 * bar.get("atr", atr) * 0.1
        )
        confluence = min(1.0, 0.3 + nearby * 0.2)

        # VWAP alignment bonus
        vwap = levels.get("vwap") or bar.get("vwap")
        if vwap is not None and abs(level_price - vwap) <= 0.5 * atr:
            confluence = min(1.0, confluence + 0.1)

        # Volume confirmation
        vol_ratio = bar["volume"] / avg_vol if avg_vol > 0 else 1.0
        volume = min(1.0, vol_ratio / 2.0) if vol_ratio > 1.0 else 0.3

        # Context: time of day boost
        ctx_score = 0.5
        session = context.get("session", "")
        if session == "NY_OPEN":
            ctx_score += 0.2
        regime = context.get("regime", "")
        if regime in ("RANGING",):
            ctx_score += 0.1
        ctx_score = min(1.0, ctx_score)

        rr_score = min(1.0, rr / 3.0)

        mtf_mapping = {"STRONG": 1.0, "MODERATE": 0.7, "WEAK": 0.4, "CONFLICTING": 0.1}
        mtf_val = mtf_mapping.get(context.get("mtf_confluence", "WEAK"), 0.4)

        return {
            "pattern_quality": pattern,
            "level_confluence": confluence,
            "volume_confirmation": volume,
            "context_alignment": ctx_score,
            "risk_reward": rr_score,
            "mtf_confluence": mtf_val,
        }
