"""VWAP Reversion setup detector.

Detection logic:
1. Calculate distance from current price to VWAP in ATR units
2. Trigger when price is > 1.5 ATR from VWAP AND shows reversal candle:
   - Reversal candle: wick > 50% of candle range, close in opposite direction of extension
   - OR: Two consecutive candles closing back toward VWAP after extension
3. Entry: Close of reversal candle
4. Stop: Beyond the extreme of the extension (swing high/low)
5. Target: VWAP (conservative), VWAP +/- 0.5 ATR overshoot (aggressive)

CRITICAL filter: Only trade in RANGE or MEAN_REVERTING regime.
In TRENDING regime, VWAP is support/resistance, NOT a magnet. Skip.
"""

from __future__ import annotations

from typing import Any

import pandas as pd

from src.signals.models import Direction, Regime, Setup, SetupType, Signal, clamp_scan_start_to_today


class VWAPReversionSetup(Setup):
    """VWAP mean reversion detector."""

    def __init__(
        self,
        min_atr_distance: float = 1.5,
        wick_ratio: float = 0.50,
        target_mode: str = "conservative",
        min_bars_after_open: int = 3,
        scan_window: int = 50,
    ) -> None:
        """Initialize VWAP reversion setup.

        Args:
            min_atr_distance: Minimum distance from VWAP in ATR units to trigger.
            wick_ratio: Minimum wick-to-range ratio for reversal candle.
            target_mode: "conservative" (VWAP touch) or "aggressive" (VWAP overshoot).
            min_bars_after_open: Skip first N bars of RTH (opening drive can persist).
            scan_window: Only scan the last N bars for reversion setups.
        """
        self.min_atr_distance = min_atr_distance
        self.wick_ratio = wick_ratio
        self.target_mode = target_mode
        self.min_bars_after_open = min_bars_after_open
        self.scan_window = scan_window

    @property
    def name(self) -> SetupType:
        return SetupType.VWAP_REVERSION

    def scan(
        self,
        data: pd.DataFrame,
        levels: dict[str, float],
        context: dict[str, Any],
    ) -> list[Signal]:
        """Scan for VWAP reversion setups.

        Args:
            data: OHLCV DataFrame with 'vwap', 'atr' columns required.
                Optional: 'regime' column for filtering.
            levels: Key levels dict.
            context: Must include 'instrument'. Optional: 'regime', 'session',
                'rth_start', 'calendar_events'.

        Returns:
            List of Signal objects for detected VWAP reversion setups.
        """
        instrument = context.get("instrument", "ES")

        # Require VWAP and ATR columns
        if "vwap" not in data.columns or "atr" not in data.columns:
            return []

        # Regime filter: skip in TRENDING
        regime = context.get("regime")
        if regime is None and "regime" in data.columns:
            regime = data["regime"].iloc[-1]
        if regime == Regime.TRENDING.value or regime == Regime.TRENDING:
            return []

        # Skip first N bars of session to let VWAP stabilize
        if len(data) <= self.min_bars_after_open:
            return []
        scan_data = data.iloc[self.min_bars_after_open:]

        signals: list[Signal] = []
        signal_found = False

        scan_start = max(1, len(scan_data) - self.scan_window)
        scan_start = clamp_scan_start_to_today(scan_data, scan_start)

        for i in range(scan_start, len(scan_data)):
            if signal_found:
                break

            bar = scan_data.iloc[i]
            prev_bar = scan_data.iloc[i - 1]
            ts = scan_data.index[i]

            vwap = bar.get("vwap")
            atr_val = bar.get("atr")
            if vwap is None or atr_val is None or atr_val <= 0:
                continue

            distance = (bar["close"] - vwap) / atr_val

            # Check if extended above VWAP (short reversion)
            if distance >= self.min_atr_distance:
                if self._is_reversal_candle(bar, direction="short"):
                    sig = self._build_short_reversion(
                        ts, bar, prev_bar, scan_data.iloc[:i+1],
                        vwap, atr_val, instrument, levels, context,
                    )
                    if sig:
                        signals.append(sig)
                        signal_found = True

            # Check if extended below VWAP (long reversion)
            elif distance <= -self.min_atr_distance:
                if self._is_reversal_candle(bar, direction="long"):
                    sig = self._build_long_reversion(
                        ts, bar, prev_bar, scan_data.iloc[:i+1],
                        vwap, atr_val, instrument, levels, context,
                    )
                    if sig:
                        signals.append(sig)
                        signal_found = True

        return signals

    def backtest_params(self) -> dict[str, Any]:
        return {
            "min_atr_distance": self.min_atr_distance,
            "wick_ratio": self.wick_ratio,
            "target_mode": self.target_mode,
            "min_bars_after_open": self.min_bars_after_open,
        }

    def _is_reversal_candle(self, bar: pd.Series, direction: str) -> bool:
        """Check if bar is a reversal candle.

        Args:
            bar: OHLCV bar.
            direction: "long" (bullish reversal) or "short" (bearish reversal).

        Returns:
            True if bar qualifies as a reversal candle.
        """
        candle_range = bar["high"] - bar["low"]
        if candle_range <= 0:
            return False

        if direction == "short":
            # Bearish reversal: long upper wick, close below open
            upper_wick = bar["high"] - max(bar["open"], bar["close"])
            return (
                upper_wick / candle_range >= self.wick_ratio
                or bar["close"] < bar["open"]
            )
        else:
            # Bullish reversal: long lower wick, close above open
            lower_wick = min(bar["open"], bar["close"]) - bar["low"]
            return (
                lower_wick / candle_range >= self.wick_ratio
                or bar["close"] > bar["open"]
            )

    def _find_swing_extreme(
        self, data: pd.DataFrame, direction: str, lookback: int = 5
    ) -> float:
        """Find the swing high/low for stop placement.

        Args:
            data: Recent bars.
            direction: "long" (find swing low) or "short" (find swing high).
            lookback: Number of bars to look back.

        Returns:
            Swing extreme price.
        """
        recent = data.iloc[-lookback:]
        if direction == "short":
            return float(recent["high"].max())
        else:
            return float(recent["low"].min())

    def _volume_declining(self, data: pd.DataFrame, lookback: int = 5) -> bool:
        """Check if volume is declining on the extension (exhaustion signal).

        Args:
            data: Recent bars during the extension.
            lookback: Number of bars to check.

        Returns:
            True if volume trend is declining.
        """
        if len(data) < lookback:
            return False
        recent_vol = data["volume"].iloc[-lookback:]
        # Simple: last bar volume < average of preceding bars
        return recent_vol.iloc[-1] < recent_vol.iloc[:-1].mean()

    def _build_short_reversion(
        self,
        ts, bar, prev_bar, recent_data,
        vwap, atr_val, instrument, levels, context,
    ) -> Signal | None:
        """Build a short (fade extended above VWAP) signal."""
        entry = bar["close"]
        stop = self._find_swing_extreme(recent_data, "short")
        stop = max(stop, entry + 0.3 * atr_val)  # Minimum buffer

        if self.target_mode == "conservative":
            target = vwap
        else:
            target = vwap - 0.5 * atr_val

        risk = stop - entry
        if risk <= 0:
            return None
        reward = entry - target
        if reward <= 0:
            return None
        rr = reward / risk

        scores = self._score_signal(
            bar, recent_data, vwap, atr_val, rr, levels, context
        )

        distance_atr = (entry - vwap) / atr_val
        vol_declining = self._volume_declining(recent_data)

        return Signal(
            timestamp=ts,
            instrument=instrument,
            setup_type=SetupType.VWAP_REVERSION,
            direction=Direction.SHORT,
            entry_price=entry,
            stop_price=stop,
            target_price=target,
            risk_reward=rr,
            score_breakdown=scores,
            context=context,
            notes=(
                f"VWAP reversion short — price extended {distance_atr:.1f} ATR above VWAP ({vwap:.2f}). "
                f"{'Volume declining on extension (exhaustion signal)' if vol_declining else 'Volume still active — watch for continuation'}. "
                f"Entry {entry:.2f} → Stop {stop:.2f} → Target VWAP at {vwap:.2f} (R:R {rr:.1f}). "
                f"Regime: {context.get('regime', 'N/A')}"
            ),
        )

    def _build_long_reversion(
        self,
        ts, bar, prev_bar, recent_data,
        vwap, atr_val, instrument, levels, context,
    ) -> Signal | None:
        """Build a long (fade extended below VWAP) signal."""
        entry = bar["close"]
        stop = self._find_swing_extreme(recent_data, "long")
        stop = min(stop, entry - 0.3 * atr_val)  # Minimum buffer

        if self.target_mode == "conservative":
            target = vwap
        else:
            target = vwap + 0.5 * atr_val

        risk = entry - stop
        if risk <= 0:
            return None
        reward = target - entry
        if reward <= 0:
            return None
        rr = reward / risk

        scores = self._score_signal(
            bar, recent_data, vwap, atr_val, rr, levels, context
        )

        distance_atr = (vwap - entry) / atr_val
        vol_declining = self._volume_declining(recent_data)

        return Signal(
            timestamp=ts,
            instrument=instrument,
            setup_type=SetupType.VWAP_REVERSION,
            direction=Direction.LONG,
            entry_price=entry,
            stop_price=stop,
            target_price=target,
            risk_reward=rr,
            score_breakdown=scores,
            context=context,
            notes=(
                f"VWAP reversion long — price extended {distance_atr:.1f} ATR below VWAP ({vwap:.2f}). "
                f"{'Volume declining on extension (exhaustion signal)' if vol_declining else 'Volume still active — watch for continuation'}. "
                f"Entry {entry:.2f} → Stop {stop:.2f} → Target VWAP at {vwap:.2f} (R:R {rr:.1f}). "
                f"Regime: {context.get('regime', 'N/A')}"
            ),
        )

    def _score_signal(
        self, bar, recent_data, vwap, atr_val, rr, levels, context
    ) -> dict[str, float]:
        """Calculate score breakdown for a VWAP reversion signal."""
        candle_range = bar["high"] - bar["low"]
        if candle_range > 0:
            upper_wick = bar["high"] - max(bar["open"], bar["close"])
            lower_wick = min(bar["open"], bar["close"]) - bar["low"]
            max_wick_ratio = max(upper_wick, lower_wick) / candle_range
        else:
            max_wick_ratio = 0

        # Pattern quality: wick ratio + how extended from VWAP
        distance_atr = abs(bar["close"] - vwap) / atr_val
        pattern_score = min(1.0, max_wick_ratio * 0.6 + min(distance_atr / 3.0, 0.4))

        # Level confluence
        confluence_score = self._level_confluence(bar["close"], levels, atr_val)

        # Volume confirmation: declining volume on extension = exhaustion
        vol_score = 0.6 if self._volume_declining(recent_data) else 0.3

        # Context
        ctx_score = 0.5
        regime = context.get("regime", "")
        if regime in (Regime.RANGING.value, "RANGING"):
            ctx_score += 0.3
        session = context.get("session", "")
        if session in ("NY_OPEN", "AFTERNOON"):
            ctx_score += 0.1
        ctx_score = min(1.0, ctx_score)

        # Risk/reward
        rr_score = min(1.0, rr / 3.0)

        mtf_mapping = {"STRONG": 1.0, "MODERATE": 0.7, "WEAK": 0.4, "CONFLICTING": 0.1}
        mtf_val = mtf_mapping.get(context.get("mtf_confluence", "WEAK"), 0.4)

        return {
            "pattern_quality": pattern_score,
            "level_confluence": confluence_score,
            "volume_confirmation": vol_score,
            "context_alignment": ctx_score,
            "risk_reward": rr_score,
            "mtf_confluence": mtf_val,
        }

    def _level_confluence(
        self, price: float, levels: dict[str, float], atr: float
    ) -> float:
        """Score level confluence near the entry price."""
        if atr <= 0:
            return 0.5
        threshold = 0.5 * atr
        confluent = 0
        for key in ("pdh", "pdl", "pdc", "onh", "onl", "or_high", "or_low"):
            level = levels.get(key)
            if level is not None and abs(price - level) <= threshold:
                confluent += 1
        # VWAP itself is always confluent for this setup
        return min(1.0, (confluent + 1) * 0.2)
