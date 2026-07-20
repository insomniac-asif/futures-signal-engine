"""Opening Range Breakout (ORB) setup detector.

Detection logic:
1. Define opening range: High and low of first N minutes of RTH
2. After OR period closes, monitor for break above OR high or below OR low
3. Entry trigger: Close above OR high (long) or close below OR low (short)
4. Volume filter: Breakout candle volume must be > 1.2x average volume of OR candles
5. Stop: Opposite side of OR (conservative) or OR midpoint (aggressive)
6. Target: 1x OR range from breakout point (T1), 2x OR range (T2)
"""

from __future__ import annotations

from datetime import datetime, time
from typing import Any

import pandas as pd

from src.signals.models import Direction, Setup, SetupType, Signal


class ORBSetup(Setup):
    """Opening Range Breakout detector."""

    def __init__(
        self,
        or_minutes: int = 15,
        volume_mult: float = 1.2,
        stop_mode: str = "conservative",
        max_or_atr_ratio: float = 2.0,
        min_overnight_range_ratio: float = 0.3,
    ) -> None:
        """Initialize ORB setup.

        Args:
            or_minutes: Opening range duration in minutes from RTH open.
            volume_mult: Breakout candle volume must exceed OR avg volume by this multiple.
            stop_mode: "conservative" (opposite side of OR) or "aggressive" (OR midpoint).
            max_or_atr_ratio: Skip if OR range > this * ATR (too wide).
            min_overnight_range_ratio: Skip if overnight range < this * avg daily range.
        """
        self.or_minutes = or_minutes
        self.volume_mult = volume_mult
        self.stop_mode = stop_mode
        self.max_or_atr_ratio = max_or_atr_ratio
        self.min_overnight_range_ratio = min_overnight_range_ratio

    @property
    def name(self) -> SetupType:
        return SetupType.ORB

    def scan(
        self,
        data: pd.DataFrame,
        levels: dict[str, float],
        context: dict[str, Any],
    ) -> list[Signal]:
        """Scan for ORB setups in today's data.

        Args:
            data: OHLCV DataFrame with tz-aware DatetimeIndex. Must contain
                'atr' column. Should span at least the OR period + subsequent bars.
            levels: Key levels dict with 'or_high' and 'or_low' if pre-computed.
                If not provided, OR is calculated from the data.
            context: Must include 'instrument' (str). Optional: 'session' (str),
                'calendar_events' (list), 'rth_start' (str).

        Returns:
            List of Signal objects for detected ORB setups.
        """
        instrument = context.get("instrument", "ES")
        rth_start_str = context.get("rth_start", "09:30")
        rth_start = time(*[int(x) for x in rth_start_str.split(":")])

        # Filter to today's data starting at RTH
        if data.empty or not isinstance(data.index, pd.DatetimeIndex):
            return []
        today_data = data[data.index.time >= rth_start]
        if today_data.empty:
            return []

        # Get OR high/low
        or_high = levels.get("or_high")
        or_low = levels.get("or_low")

        if or_high is None or or_low is None:
            or_high, or_low = self._calculate_or(today_data, rth_start)
            if or_high is None:
                return []

        or_range = or_high - or_low
        if or_range <= 0:
            return []

        or_midpoint = (or_high + or_low) / 2

        # Filter: OR range too wide relative to ATR
        if "atr" in data.columns:
            current_atr = data["atr"].dropna().iloc[-1] if not data["atr"].dropna().empty else None
            if current_atr and or_range > self.max_or_atr_ratio * current_atr:
                return []
        else:
            current_atr = None

        # Get OR bars for volume average
        or_end_time = self._or_end_time(rth_start)
        or_bars = today_data[today_data.index.time < or_end_time]
        if or_bars.empty:
            return []
        or_avg_volume = or_bars["volume"].mean()

        # Scan post-OR bars for breakouts
        post_or = today_data[today_data.index.time >= or_end_time]
        signals: list[Signal] = []
        breakout_detected = {"long": False, "short": False}

        for ts, bar in post_or.iterrows():
            # Long breakout: close above OR high
            if not breakout_detected["long"] and bar["close"] > or_high:
                if bar["volume"] >= or_avg_volume * self.volume_mult:
                    stop = or_low if self.stop_mode == "conservative" else or_midpoint
                    target = bar["close"] + or_range
                    risk = bar["close"] - stop
                    if risk > 0:
                        rr = (target - bar["close"]) / risk
                        signals.append(self._build_signal(
                            timestamp=ts,
                            instrument=instrument,
                            direction=Direction.LONG,
                            entry=bar["close"],
                            stop=stop,
                            target=target,
                            rr=rr,
                            or_high=or_high,
                            or_low=or_low,
                            or_range=or_range,
                            volume_ratio=bar["volume"] / or_avg_volume,
                            levels=levels,
                            context=context,
                            atr=current_atr,
                        ))
                        breakout_detected["long"] = True

            # Short breakout: close below OR low
            if not breakout_detected["short"] and bar["close"] < or_low:
                if bar["volume"] >= or_avg_volume * self.volume_mult:
                    stop = or_high if self.stop_mode == "conservative" else or_midpoint
                    target = bar["close"] - or_range
                    risk = stop - bar["close"]
                    if risk > 0:
                        rr = (bar["close"] - target) / risk
                        signals.append(self._build_signal(
                            timestamp=ts,
                            instrument=instrument,
                            direction=Direction.SHORT,
                            entry=bar["close"],
                            stop=stop,
                            target=target,
                            rr=rr,
                            or_high=or_high,
                            or_low=or_low,
                            or_range=or_range,
                            volume_ratio=bar["volume"] / or_avg_volume,
                            levels=levels,
                            context=context,
                            atr=current_atr,
                        ))
                        breakout_detected["short"] = True

            if breakout_detected["long"] and breakout_detected["short"]:
                break

        return signals

    def backtest_params(self) -> dict[str, Any]:
        return {
            "or_minutes": self.or_minutes,
            "volume_mult": self.volume_mult,
            "stop_mode": self.stop_mode,
            "max_or_atr_ratio": self.max_or_atr_ratio,
        }

    def _calculate_or(
        self, today_data: pd.DataFrame, rth_start: time
    ) -> tuple[float | None, float | None]:
        """Calculate OR high/low from today's RTH data."""
        or_end = self._or_end_time(rth_start)
        or_bars = today_data[
            (today_data.index.time >= rth_start) & (today_data.index.time < or_end)
        ]
        if or_bars.empty:
            return None, None
        return float(or_bars["high"].max()), float(or_bars["low"].min())

    def _or_end_time(self, rth_start: time) -> time:
        """Calculate OR end time."""
        start_minutes = rth_start.hour * 60 + rth_start.minute
        end_minutes = start_minutes + self.or_minutes
        return time(end_minutes // 60, end_minutes % 60)

    def _build_signal(
        self,
        timestamp: datetime,
        instrument: str,
        direction: Direction,
        entry: float,
        stop: float,
        target: float,
        rr: float,
        or_high: float,
        or_low: float,
        or_range: float,
        volume_ratio: float,
        levels: dict[str, float],
        context: dict[str, Any],
        atr: float | None,
    ) -> Signal:
        """Build a Signal object with score breakdown."""
        # Pattern quality: based on how clean the breakout is
        pattern_score = min(1.0, volume_ratio / 2.0)

        # Level confluence: does the OR level align with other key levels?
        confluence_score = self._level_confluence(
            or_high if direction == Direction.LONG else or_low,
            levels,
            atr,
        )

        # Volume confirmation
        volume_score = min(1.0, (volume_ratio - 1.0) / 1.0) if volume_ratio > 1.0 else 0.0

        # Context alignment
        context_score = self._context_score(context)

        # Risk/reward
        rr_score = min(1.0, rr / 3.0)

        gap_direction = context.get("gap_direction")
        is_gap_and_go = (
            (gap_direction == "up" and direction == Direction.LONG)
            or (gap_direction == "down" and direction == Direction.SHORT)
        )

        dir_str = "long" if direction == Direction.LONG else "short"
        or_level = or_high if direction == Direction.LONG else or_low
        regime = context.get("regime", "unknown")
        session = context.get("session", "")

        notes_parts = [
            f"ORB {dir_str} breakout — price broke {'above' if direction == Direction.LONG else 'below'} OR {'high' if direction == Direction.LONG else 'low'} at {or_level:.2f}",
            f"OR range: {or_range:.2f} pts ({or_low:.2f}–{or_high:.2f})",
            f"Volume {volume_ratio:.1f}x avg on breakout candle",
            f"Entry {entry:.2f} → Stop {stop:.2f} → Target {target:.2f} (R:R {rr:.1f})",
        ]
        if atr:
            notes_parts.append(f"OR range is {or_range/atr:.1f}x ATR")
        if regime:
            notes_parts.append(f"Regime: {regime}")
        if session:
            notes_parts.append(f"Session: {session}")
        if is_gap_and_go:
            notes_parts.append("Gap-and-go confirmation (gap + OR break in same direction)")
            pattern_score = min(1.0, pattern_score + 0.2)

        return Signal(
            timestamp=timestamp,
            instrument=instrument,
            setup_type=SetupType.ORB,
            direction=direction,
            entry_price=entry,
            stop_price=stop,
            target_price=target,
            risk_reward=rr,
            score_breakdown={
                "pattern_quality": pattern_score,
                "level_confluence": confluence_score,
                "volume_confirmation": volume_score,
                "context_alignment": context_score,
                "risk_reward": rr_score,
                "mtf_confluence": self._mtf_score(context),
            },
            context=context,
            notes=". ".join(notes_parts),
        )

    def _mtf_score(self, context: dict[str, Any]) -> float:
        """Map multi-timeframe confluence from context to a 0-1 score."""
        mapping = {"STRONG": 1.0, "MODERATE": 0.7, "WEAK": 0.4, "CONFLICTING": 0.1}
        return mapping.get(context.get("mtf_confluence", "WEAK"), 0.4)

    def _level_confluence(
        self, price: float, levels: dict[str, float], atr: float | None
    ) -> float:
        """Score how many key levels are near the breakout price."""
        if atr is None or atr <= 0:
            return 0.5
        threshold = 0.5 * atr
        confluent = 0
        for key in ("pdh", "pdl", "pdc", "onh", "onl"):
            level = levels.get(key)
            if level is not None and abs(price - level) <= threshold:
                confluent += 1
        return min(1.0, confluent * 0.25)

    def _context_score(self, context: dict[str, Any]) -> float:
        """Score contextual factors."""
        score = 0.5  # Base score
        session = context.get("session", "")
        if session == "NY_OPEN":
            score += 0.2
        regime = context.get("regime", "")
        if regime in ("TRENDING",):
            score += 0.2
        calendar_events = context.get("calendar_events", [])
        if not calendar_events:
            score += 0.1  # No news is good for ORB
        return min(1.0, score)
